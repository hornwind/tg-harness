package graphwire

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"net/http"
	"regexp"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	opAdapterNew = "llm-new"
	opGenerate   = "llm-generate"

	// generationTemperature is always requested (FR-8 parity with the
	// pinned reference client); the in-tree client omits the field itself
	// for its reasoning-model families.
	generationTemperature = 1.0

	// maxAttempts is the total attempt budget: one initial try plus three
	// retries, shared by HTTP-level and content-level failures (FR-9).
	maxAttempts = 4

	minBackoff        = 5 * time.Second
	maxBackoff        = 120 * time.Second
	backoffMultiplier = 10 * time.Second
)

// schemaAppendFormat is the framing appended, with the serialized schema,
// to the final message in the fallback branch. The literal mirrors the
// pinned reference client byte-for-byte (pkg/graphmemory/llm/adapter.go).
const schemaAppendFormat = "\n\nRespond with a JSON object in the following format:\n\n%s"

// errEmptyResponse and errJSONDecode are the content-level retryable
// classes (FR-9): a valid 200 body can carry empty or unparseable
// content. Typed, errors.Is-matched by the retry loop.
var (
	errEmptyResponse = errors.New("llm: empty response content")
	errJSONDecode    = errors.New("llm: response content failed JSON decode")
)

// fenceStartRe and fenceEndRe strip one wrapping markdown code fence
// (```json ... ```); duplicated from the pinned reference client
// (pkg/graphmemory/llm/adapter.go).
var (
	fenceStartRe = regexp.MustCompile("^```[a-zA-Z0-9_-]*[ \t]*\r?\n?")
	fenceEndRe   = regexp.MustCompile("\r?\n?```[ \t]*$")
)

// poolSubmitter is the narrow seam over the shared AgentPool: tests
// substitute fakes, production passes *agentpool.AgentPool.
type poolSubmitter interface {
	Submit(ctx context.Context, task *agentpool.AgentTask) error
}

// BackendLookup resolves a configured backend name; *core.BackendRegistry
// satisfies it. Narrow interface so tests need no global registry.
type BackendLookup interface {
	GetBackend(name string) (*core.Backend, error)
}

// llmWaitFunc mirrors llm.WaitFunc: it sleeps for d, returning early with
// the ctx error when the context finishes first.
type llmWaitFunc func(ctx context.Context, d time.Duration) error

// LLMAdapterConfig carries tier-to-backend-name resolution and the
// injected seams. Backends keys are llm.TierDefault / llm.TierSmall.
type LLMAdapterConfig struct {
	Registry            BackendLookup // *core.BackendRegistry satisfies this
	Pool                poolSubmitter // *agentpool.AgentPool satisfies this
	Backends            map[llm.Tier]string
	LanguageInstruction string          // optional; empty appends nothing
	Logger              *logging.Logger // optional audit logging; nil = silent
	Wait                llmWaitFunc     // nil = real sleep; tests inject
	Rand                func() float64  // nil = real rand; tests inject
}

// LLMAdapter implements llm.LLMClient on top of the backend registry and
// the shared AgentPool. It is the single retry owner: each model attempt
// is one single-shot pool task; backoff and classification run outside
// pool slots.
type LLMAdapter struct {
	registry      BackendLookup
	pool          poolSubmitter
	backends      map[llm.Tier]string
	languageInstr string
	logger        *logging.Logger
	wait          llmWaitFunc
	rand          func() float64
}

var _ llm.LLMClient = (*LLMAdapter)(nil)

// NewLLMAdapter validates cfg and returns the pool-backed LLMClient.
// Both tier names must resolve to non-empty backend names and the pool
// and registry seams must be present; everything else is optional.
func NewLLMAdapter(cfg LLMAdapterConfig) (*LLMAdapter, error) {
	if cfg.Registry == nil {
		return nil, grapherr.NewValidationError(opAdapterNew, "Registry is nil: pass the backend registry so graphmemory tiers can resolve their configured backend names")
	}
	if cfg.Pool == nil {
		return nil, grapherr.NewValidationError(opAdapterNew, "Pool is nil: pass the shared AgentPool so every model attempt runs as a single-shot pool task")
	}
	if name := cfg.Backends[llm.TierDefault]; name == "" {
		return nil, grapherr.NewValidationError(opAdapterNew, "Backends has no default-tier backend name: pass a non-empty registry name under llm.TierDefault")
	}
	if name := cfg.Backends[llm.TierSmall]; name == "" {
		return nil, grapherr.NewValidationError(opAdapterNew, "Backends has no small-tier backend name: pass a non-empty registry name under llm.TierSmall")
	}
	wait := cfg.Wait
	if wait == nil {
		wait = sleepFor
	}
	randFn := cfg.Rand
	if randFn == nil {
		randFn = rand.Float64
	}
	return &LLMAdapter{
		registry:      cfg.Registry,
		pool:          cfg.Pool,
		backends:      cfg.Backends,
		languageInstr: cfg.LanguageInstruction,
		logger:        cfg.Logger,
		wait:          wait,
		rand:          randFn,
	}, nil
}

// Generate runs one structured call (FR-3..FR-9): validate and serialize
// the schema, resolve the tier's backend, prepare a copy of the caller's
// messages, run the bounded retry loop over single-shot pool tasks, and
// validate the final decoded JSON against the schema exactly once.
func (a *LLMAdapter) Generate(ctx context.Context, tier llm.Tier, messages []llm.Message, schema *llm.Schema) (string, error) {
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
	backend, err := a.resolveBackend(tier)
	if err != nil {
		return "", err
	}
	payload, err := formatPayload(backend, schema.Name, serialized)
	if err != nil {
		return "", grapherr.NewValidationError(opGenerate, fmt.Sprintf("building the response-format payload for schema %q failed: %v; fix the schema values and call again", schema.Name, err))
	}
	framing := ""
	if !backend.SupportsJSONSchemaResponseFormat() {
		framing = fmt.Sprintf(schemaAppendFormat, serialized)
	}
	prepared := prepMessages(messages, framing, a.languageInstr)
	raw, err := a.retryRun(ctx, backend, prepared, payload)
	if err != nil {
		// Cancellation wins over the wrapped failure so callers see the
		// ctx error, not a retryable transport error.
		if ctxErr := ctx.Err(); ctxErr != nil {
			return "", grapherr.NewCancelledError(opGenerate, ctxErr)
		}
		return "", err
	}
	if verr := schema.Validate(raw); verr != nil {
		return "", verr
	}
	return raw, nil
}

// resolveBackend maps the tier to its configured backend name and then to
// a registry backend. A missing name or registry entry is terminal: no
// purpose-selected or default-backend fallback exists (FR-3).
func (a *LLMAdapter) resolveBackend(tier llm.Tier) (*core.Backend, error) {
	name := a.backends[tier]
	if name == "" {
		a.logResolution(tier, name)
		return nil, grapherr.QueryError(opGenerate, fmt.Errorf("graphmemory tier %d has no backend name configured: set Backends for the tier; no fallback backend is selected automatically", tier))
	}
	backend, err := a.registry.GetBackend(name)
	if err != nil {
		a.logResolution(tier, name)
		return nil, grapherr.QueryError(opGenerate, fmt.Errorf("backend %q is not registered: register the backend or fix the graphmemory tier configuration; cause: %w", name, err))
	}
	return backend, nil
}

// formatPayload selects and builds the single per-call response-format
// payload (FR-6): the native json_schema wrapper when the backend opted
// in, otherwise the explicit json_object fallback. Built once per call,
// so the retry loop reuses the same bytes.
func formatPayload(backend *core.Backend, schemaName, serialized string) (json.RawMessage, error) {
	if backend.SupportsJSONSchemaResponseFormat() {
		return nativeFormatPayload(schemaName, serialized)
	}
	return fallbackFormatPayload()
}

// nativeFormatPayload embeds the serialized schema verbatim as the raw
// JSON value of the per-call json_schema response format (FR-6/FR-7):
// the bytes are never round-tripped through the vendored recursive
// property type.
func nativeFormatPayload(schemaName, serialized string) (json.RawMessage, error) {
	return json.Marshal(map[string]any{
		"type": "json_schema",
		"json_schema": map[string]any{
			"name":   schemaName,
			"strict": false,
			"schema": json.RawMessage(serialized),
		},
	})
}

// fallbackFormatPayload is the explicit per-call json_object format sent
// when the backend did not opt into native json_schema (FR-6); the
// schema then travels as prompt framing instead.
func fallbackFormatPayload() (json.RawMessage, error) {
	return json.Marshal(map[string]any{"type": "json_object"})
}

// prepMessages copies the caller's messages and applies the preparation
// order pinned in the reference client (FR-8): the schema framing
// (fallback branch only, empty otherwise) on the final message, the
// language instruction on message 0, then CleanInput on every message
// last. The caller's slice is never mutated; unknown roles are dropped
// during conversion.
func prepMessages(messages []llm.Message, framing, languageInstr string) []llms.MessageContent {
	texts := make([]string, len(messages))
	for i, m := range messages {
		texts[i] = m.Text
	}
	if framing != "" {
		texts[len(texts)-1] = fmt.Sprintf("%s%s", texts[len(texts)-1], framing)
	}
	if languageInstr != "" {
		texts[0] = fmt.Sprintf("%s%s", texts[0], languageInstr)
	}
	for i := range texts {
		texts[i] = llm.CleanInput(texts[i])
	}
	out := make([]llms.MessageContent, 0, len(messages))
	for i, m := range messages {
		var role llms.ChatMessageType
		switch m.Role {
		case llm.RoleSystem:
			role = llms.ChatMessageTypeSystem
		case llm.RoleUser:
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

// attemptResult carries one attempt's outcome from the pool completion
// callback back to the waiting adapter.
type attemptResult struct {
	resp *llms.ContentResponse
	err  error
}

// retryRun owns the bounded retry loop OUTSIDE pool slots (FR-9): at
// most four total attempts, retrying only HTTP 429, HTTP 5xx, empty
// content and JSON-decode failures, with randomized exponential waits
// clamped to 5-120 s. Cancellation is checked before and after every
// attempt and while waiting; it is terminal and prevents another
// attempt.
func (a *LLMAdapter) retryRun(ctx context.Context, backend *core.Backend, prepared []llms.MessageContent, payload json.RawMessage) (string, error) {
	var lastErr error
	for i := range maxAttempts {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return "", grapherr.NewCancelledError(opGenerate, ctxErr)
		}
		raw, err := a.attemptOnce(ctx, backend, prepared, payload)
		if err == nil {
			return raw, nil
		}
		lastErr = err
		if ctxErr := ctx.Err(); ctxErr != nil {
			return "", grapherr.NewCancelledError(opGenerate, ctxErr)
		}
		if !isRetryable(err) {
			return "", err
		}
		if i == maxAttempts-1 {
			break
		}
		if ctxErr := a.wait(ctx, a.backoffDuration(i)); ctxErr != nil {
			return "", grapherr.NewCancelledError(opGenerate, ctxErr)
		}
	}
	a.logExhaustion(backend.GetName(), lastErr)
	return "", fmt.Errorf("generation failed after %d attempts: %w", maxAttempts, lastErr)
}

// attemptOnce runs exactly one model attempt as a single-shot pool task:
// submit the private shim, wait for its completion callback (draining it
// even after caller cancellation), then extract and decode the content.
func (a *LLMAdapter) attemptOnce(ctx context.Context, backend *core.Backend, prepared []llms.MessageContent, payload json.RawMessage) (string, error) {
	ch := make(chan attemptResult, 1)
	history := []llms.MessageContent{}
	task := &agentpool.AgentTask{
		Agent:   &attemptShim{backend: backend, prepared: prepared},
		History: &history,
		LLMOptions: []llms.CallOption{
			llms.WithTemperature(generationTemperature),
			llms.WithThinkingMode(backend.GetThinkingMode()),
			openai.WithRawResponseFormat(payload),
		},
		OnComplete: func(result *agentpool.AgentResult) {
			// Buffered channel of capacity one, called exactly once:
			// the send never blocks, so the pool worker never stalls.
			r := attemptResult{err: result.Error}
			if result.Response != nil {
				r.resp = result.Response
			}
			ch <- r
		},
	}
	if err := a.pool.Submit(ctx, task); err != nil {
		// A dead caller context wins over the pool sentinel (FR-5).
		if ctxErr := ctx.Err(); ctxErr != nil {
			return "", grapherr.NewCancelledError(opGenerate, ctxErr)
		}
		return "", grapherr.QueryError(opGenerate, fmt.Errorf("the agent pool did not accept the generation task: %w; the attempt never ran and is not retried; check pool capacity or lifecycle and call again", err))
	}
	var res attemptResult
	select {
	case res = <-ch:
	case <-ctx.Done():
		// Caller cancellation never abandons an accepted task: the
		// callback always fires, so drain it before returning (FR-5).
		res = <-ch
	}
	if res.err != nil {
		return "", res.err
	}
	return decodeContent(res.resp)
}

// attemptShim is the private single-shot agent submitted to the pool for
// each model attempt (FR-4). Execute performs exactly one
// GenerateContent call on the resolved backend: no agent loop, no tools,
// no history mutation.
//
// The shim runs ONLY as a pool task. GraphMemory orchestration must
// invoke the adapter from OUTSIDE the shared pool: this adapter blocks
// waiting for the pool callback, so running it inside a pool worker of
// the same bounded pool can deadlock (FR-4/FR-17 integration gate).
type attemptShim struct {
	backend  *core.Backend
	prepared []llms.MessageContent
}

// Execute checks the task context first: a task canceled while queued
// makes zero model calls (FR-5). After the single call it samples the
// task context immediately and returns that cancellation if present: the
// pool cancels the task context as cleanup even after success, so
// nothing may read the context after Execute returns. The boundary
// sample also wins over any sanitized provider error (FR-16). A backend
// panic is recovered as a terminal Query failure so the pool always
// reaches exactly one completion callback.
func (s *attemptShim) Execute(ctx context.Context, _ *[]llms.MessageContent, opts ...llms.CallOption) (resp *llms.ContentResponse, err error) {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return nil, grapherr.NewCancelledError(opGenerate, ctxErr)
	}
	defer func() {
		if r := recover(); r != nil {
			resp = nil
			err = grapherr.QueryError(opGenerate, fmt.Errorf("the model call panicked: %v; the attempt is terminal; retry the whole operation", r))
		}
	}()
	resp, err = s.backend.GetLLM().GenerateContent(ctx, s.prepared, opts...)
	if ctxErr := ctx.Err(); ctxErr != nil {
		return nil, grapherr.NewCancelledError(opGenerate, ctxErr)
	}
	if err != nil {
		return nil, mapProviderError(err)
	}
	return resp, nil
}

// mapProviderError classifies a GenerateContent failure structurally,
// never by parsing error text (FR-16): 5xx statuses and transport
// failures are Transport, every other status and unmatched failure is
// Query.
func mapProviderError(err error) error {
	if se, ok := errors.AsType[*openai.APIStatusError](err); ok {
		if se.StatusCode >= 500 {
			return grapherr.NewTransportError(opGenerate, err)
		}
		return grapherr.QueryError(opGenerate, err)
	}
	if _, ok := errors.AsType[*openai.TransportError](err); ok {
		return grapherr.NewTransportError(opGenerate, err)
	}
	if errors.Is(err, openai.ErrEmptyResponse) {
		return grapherr.NewTransportError(opGenerate, errEmptyResponse)
	}
	return grapherr.QueryError(opGenerate, err)
}

// decodeContent extracts the attempt's content, strips one wrapping
// code fence and decodes the JSON. Empty and undecodable content are the
// retryable content classes (FR-9).
func decodeContent(resp *llms.ContentResponse) (string, error) {
	if resp == nil || len(resp.Choices) == 0 || resp.Choices[0].Content == "" {
		return "", grapherr.NewTransportError(opGenerate, errEmptyResponse)
	}
	stripped := stripCodeFences(resp.Choices[0].Content)
	var decoded any
	if err := json.Unmarshal([]byte(stripped), &decoded); err != nil {
		return "", grapherr.NewTransportError(opGenerate, fmt.Errorf("%w: %v; the model returned content that is not JSON (trailing prose or truncated output), request it again", errJSONDecode, err))
	}
	return stripped, nil
}

// isRetryable reports whether a failed attempt belongs to a transient
// class worth spending the remaining budget on (FR-9): HTTP 429, HTTP
// 5xx, empty content, undecodable content. Connection and timeout
// classes stay terminal, mirroring the pinned reference client's table.
func isRetryable(err error) bool {
	if errors.Is(err, errEmptyResponse) || errors.Is(err, errJSONDecode) {
		return true
	}
	if se, ok := errors.AsType[*openai.APIStatusError](err); ok {
		return se.StatusCode == http.StatusTooManyRequests || se.StatusCode >= 500
	}
	return false
}

// backoffDuration computes the wait after the n-th failed attempt
// (zero-based): the multiplier doubled n times, clamped to
// [minBackoff, maxBackoff]; the wait is uniform random in [base/2,
// base], so a sample always lands inside the clamp bounds even at the
// Rand endpoints 0 and 1.
func (a *LLMAdapter) backoffDuration(n int) time.Duration {
	base := min(backoffMultiplier, maxBackoff)
	for range n {
		if base > maxBackoff/2 {
			base = maxBackoff
			break
		}
		base *= 2
	}
	base = max(base, minBackoff)
	half := base / 2
	return half + time.Duration(a.rand()*float64(half))
}

// sleepFor blocks for d unless ctx finishes first; the default Wait seam.
func sleepFor(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

// stripCodeFences removes one wrapping markdown code fence from a JSON
// payload; a no-op when there is no fence. Duplicated from the pinned
// reference client (pkg/graphmemory/llm/adapter.go).
func stripCodeFences(text string) string {
	stripped := strings.TrimSpace(text)
	if strings.HasPrefix(stripped, "```") {
		stripped = fenceStartRe.ReplaceAllString(stripped, "")
		stripped = fenceEndRe.ReplaceAllString(stripped, "")
	}
	return strings.TrimSpace(stripped)
}

// logResolution emits the audit-log record for a tier-resolution failure
// (spec Security Assessment); nil Logger means silent. Never logs prompt
// text or schema bodies.
func (a *LLMAdapter) logResolution(tier llm.Tier, name string) {
	if a.logger != nil {
		a.logger.
			WithString("component", "graphwire").
			WithInt("tier", int(tier)).
			WithString("backend", name).
			Warn("graphmemory tier resolution failed: backend not configured or not registered")
	}
}

// logExhaustion emits the audit-log record for retry exhaustion; nil
// Logger means silent.
func (a *LLMAdapter) logExhaustion(backendName string, err error) {
	if a.logger != nil {
		a.logger.
			WithString("component", "graphwire").
			WithString("backend", backendName).
			WithError(err).
			Error("graphmemory generation failed: retry budget exhausted")
	}
}
