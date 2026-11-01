package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

const (
	opAdapterNew = "llm-new"
	opGenerate   = "llm-generate"
)

// generationTemperature is always requested. The in-tree client itself
// omits the field on the wire for its reasoning-model families, which is
// the pinned wire shape; the adapter adds no second omission predicate
// that could fight the client's.
const generationTemperature = 1.0

// schemaAppendFormat wraps the serialized schema appended to the final
// prompt message; the bytes mirror the pinned Python client's append
// literal.
const schemaAppendFormat = "\n\nRespond with a JSON object in the following format:\n\n%s"

// errEmptyResponse and errJSONDecode are the content-level retryable
// classes (upstream EmptyResponseError / JSONDecodeError): a valid 200
// body can carry empty or unparseable content. Typed, errors.Is-matched;
// the retry executor around the single attempt matches them.
var (
	errEmptyResponse = errors.New("llm: empty response content")
	errJSONDecode    = errors.New("llm: response content failed JSON decode")
)

// fenceStartRe and fenceEndRe strip one wrapping markdown code fence
// (```json ... ```), mirroring the pinned generic client's strip.
var (
	fenceStartRe = regexp.MustCompile("^```[a-zA-Z0-9_-]*[ \t]*\r?\n?")
	fenceEndRe   = regexp.MustCompile("\r?\n?```[ \t]*$")
)

// Doer is the HTTP round-trip seam this package defines; *http.Client
// satisfies it. The adapter hands it to the generation client unchanged;
// status-preserving wrapping and retries land on this seam with the
// transport-hardening pass.
type Doer interface {
	Do(req *http.Request) (*http.Response, error)
}

// AdapterConfig names both tier models, carries the extraction-language
// instruction (appended to message 0; callers source the string from the
// prompts package constant; empty appends nothing, the documented
// disabled state), and supplies the Doer. BaseURL and APIKey name the
// generation endpoint explicitly so the adapter never inherits endpoint
// or credentials from the process environment.
type AdapterConfig struct {
	DefaultModel        string
	SmallModel          string
	LanguageInstruction string
	BaseURL             string // absolute, e.g. https://api.example.com/v1
	APIKey              string // sent as the bearer token
	Doer                Doer   // nil means the default langchaingo path
}

type adapter struct {
	gen           *openai.LLM
	defaultModel  string
	smallModel    string
	languageInstr string
	retry         *retryPolicy
}

var _ LLMClient = (*adapter)(nil)

// NewAdapter validates cfg and returns the bundled langchaingo-backed
// LLMClient. Token, model and base URL are always passed explicitly, so
// environment values the in-tree constructor reads as defaults are
// always overridden and cannot reach the wire.
func NewAdapter(cfg AdapterConfig) (LLMClient, error) {
	if cfg.DefaultModel == "" {
		return nil, grapherr.NewValidationError(opAdapterNew, "DefaultModel is empty: the default-tier model name is required; pass the model serving full-size extraction calls")
	}
	if cfg.SmallModel == "" {
		return nil, grapherr.NewValidationError(opAdapterNew, "SmallModel is empty: the small-tier model name is required; pass the model serving attribute, summary and timestamp calls")
	}
	if cfg.APIKey == "" {
		return nil, grapherr.NewValidationError(opAdapterNew, "APIKey is empty: the generation endpoint requires a bearer token; pass the key (any non-empty value for local endpoints that ignore auth)")
	}
	if u, err := url.Parse(cfg.BaseURL); err != nil || !u.IsAbs() {
		return nil, grapherr.NewValidationError(opAdapterNew, fmt.Sprintf("BaseURL %q is not an absolute URL: pass a full URL with scheme and host, e.g. https://api.example.com/v1", cfg.BaseURL))
	}
	// A nil Doer keeps the generation client's default transport. Both
	// paths route through the status-preserving wrapper so a non-2xx
	// response surfaces as a typed error with its body closed instead
	// of a decoded-away message string.
	doer := cfg.Doer
	if doer == nil {
		doer = http.DefaultClient
	}
	opts := []openai.Option{
		openai.WithToken(cfg.APIKey),
		openai.WithModel(cfg.DefaultModel),
		openai.WithBaseURL(cfg.BaseURL),
		openai.WithHTTPClient(NewStatusDoer(doer)),
	}
	gen, err := openai.New(opts...)
	if err != nil {
		return nil, grapherr.QueryError(opAdapterNew, fmt.Errorf("constructing the generation client failed: %w", err))
	}
	return &adapter{
		gen:           gen,
		defaultModel:  cfg.DefaultModel,
		smallModel:    cfg.SmallModel,
		languageInstr: cfg.LanguageInstruction,
		retry:         newRetryPolicy(),
	}, nil
}

// Generate runs one structured call: message preparation happens once
// (schema append, language instruction, input cleanup), then a single
// generation attempt, then top-level schema validation once. It returns
// the fence-stripped JSON text for the caller's parser.
func (a *adapter) Generate(ctx context.Context, tier Tier, messages []Message, schema *Schema) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", grapherr.NewCancelledError(opGenerate, err)
	}
	if schema == nil || len(schema.Properties) == 0 {
		return "", grapherr.NewValidationError(opGenerate, "the response schema is missing or has no properties: a structured call needs at least one property; pass a schema describing the expected response shape")
	}
	if len(messages) == 0 {
		return "", grapherr.NewValidationError(opGenerate, "no prompt messages: pass at least one system or user message")
	}
	serialized, err := schema.Serialize()
	if err != nil {
		return "", grapherr.NewValidationError(opGenerate, fmt.Sprintf("serializing response schema %q failed: %v; fix the schema values and call again", schema.Name, err))
	}
	msgs := a.prepMessages(messages, serialized)
	// One attempt = request + content read + fence strip + JSON decode.
	// The retry executor wraps exactly this call; schema conformance
	// below runs once, after the attempt path concludes.
	model := a.modelForTier(tier)
	raw, err := a.retry.Run(ctx, func(ctx context.Context) (string, error) {
		return a.attempt(ctx, model, msgs)
	})
	if err != nil {
		// Cancellation wins over the wrapped failure so callers see the
		// ctx error, not a retryable transport error.
		if ctxErr := ctx.Err(); ctxErr != nil {
			return "", grapherr.NewCancelledError(opGenerate, ctxErr)
		}
		return "", err
	}
	if err := schema.Validate(raw); err != nil {
		return "", err
	}
	return raw, nil
}

// modelForTier resolves the tier to a configured model name. Anything
// other than TierSmall uses the default model, mirroring the pinned
// size-to-model resolution inside the client.
func (a *adapter) modelForTier(tier Tier) string {
	if tier == TierSmall {
		return a.smallModel
	}
	return a.defaultModel
}

// prepMessages applies the pinned mutation order once per call: the
// serialized schema is appended to the FINAL message, the
// extraction-language instruction to message 0 (on single-message calls
// the instruction therefore follows the schema text), and input cleanup
// runs on every message last. Unknown roles are dropped during
// conversion, as upstream drops roles it cannot map.
func (a *adapter) prepMessages(messages []Message, serializedSchema string) []llms.MessageContent {
	texts := make([]string, len(messages))
	for i, m := range messages {
		texts[i] = m.Text
	}
	texts[len(texts)-1] = fmt.Sprintf("%s%s", texts[len(texts)-1], fmt.Sprintf(schemaAppendFormat, serializedSchema))
	if a.languageInstr != "" {
		texts[0] = fmt.Sprintf("%s%s", texts[0], a.languageInstr)
	}
	for i := range texts {
		texts[i] = CleanInput(texts[i])
	}
	out := make([]llms.MessageContent, 0, len(messages))
	for i, m := range messages {
		var role llms.ChatMessageType
		switch m.Role {
		case RoleSystem:
			role = llms.ChatMessageTypeSystem
		case RoleUser:
			role = llms.ChatMessageTypeHuman
		default:
			continue
		}
		out = append(out, llms.MessageContent{
			Role:  role,
			Parts: []llms.ContentPart{llms.TextContent{Text: texts[i]}},
		})
	}
	return out
}

// attempt is exactly one generation attempt: the request, the content
// read, the code-fence strip and the JSON decode. Empty and undecodable
// content are transient server classes, not schema violations, and
// share the single retry budget the transport-hardening pass adds
// around this unit. max_tokens is deliberately not set; the adapter
// replaces the pinned client surface and leaves the field to the
// endpoint default.
func (a *adapter) attempt(ctx context.Context, model string, msgs []llms.MessageContent) (string, error) {
	resp, err := a.gen.GenerateContent(ctx, msgs,
		llms.WithModel(model),
		llms.WithTemperature(generationTemperature),
		llms.WithJSONMode(),
	)
	if err != nil {
		if errors.Is(err, openai.ErrEmptyResponse) {
			return "", grapherr.NewTransportError(opGenerate, errEmptyResponse)
		}
		if se, ok := errors.AsType[*StatusError](err); ok {
			// A status under 500 (429 included) means the server
			// rejected the request itself; whether 429 earns another
			// attempt is the retry executor's decision, not the kind.
			if se.StatusCode >= 500 {
				return "", grapherr.NewTransportError(opGenerate, se)
			}
			return "", grapherr.QueryError(opGenerate, se)
		}
		// Connection and timeout classes arrive here as sanitized
		// strings; they stay transport-kind so a caller may retry.
		return "", grapherr.NewTransportError(opGenerate, fmt.Errorf("the generation endpoint call failed: %w", err))
	}
	content := resp.Choices[0].Content
	if content == "" {
		return "", grapherr.NewTransportError(opGenerate, errEmptyResponse)
	}
	stripped := stripCodeFences(content)
	var decoded any
	if err := json.Unmarshal([]byte(stripped), &decoded); err != nil {
		return "", grapherr.NewTransportError(opGenerate, fmt.Errorf("%w: %v; the model returned content that is not JSON (trailing prose or truncated output), request it again", errJSONDecode, err))
	}
	return stripped, nil
}

// stripCodeFences removes one wrapping markdown code fence from a JSON
// payload; a no-op when there is no fence.
func stripCodeFences(text string) string {
	stripped := strings.TrimSpace(text)
	if strings.HasPrefix(stripped, "```") {
		stripped = fenceStartRe.ReplaceAllString(stripped, "")
		stripped = fenceEndRe.ReplaceAllString(stripped, "")
	}
	return strings.TrimSpace(stripped)
}

// CleanInput removes the input-shape noise the pinned client strips
// from every message before sending: undecodable UTF-8 bytes, zero-width
// and byte-order marks, and control characters other than newline,
// carriage return and tab. This function is the single runtime owner of
// the behavior; the prompts package's cleanup helper delegates here.
func CleanInput(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && size == 1 {
			i++ // undecodable byte, dropped like the utf-8 ignore codec
			continue
		}
		i += size
		if isZeroWidth(r) || (r < 32 && r != '\n' && r != '\r' && r != '\t') {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

func isZeroWidth(r rune) bool {
	switch r {
	case '\u200b', '\u200c', '\u200d', '\ufeff', '\u2060':
		return true
	}
	return false
}
