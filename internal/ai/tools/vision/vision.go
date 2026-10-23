// Package vision implements the vision_analyze tool for image analysis via a
// vision-capable LLM subagent. See doc.go for build/runtime prerequisites.
package vision

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/h2non/bimg"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	cstool "github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// imagesDir is the scoped image directory; the tool only reads files under here
// (FR-5/SEC-1). Package var per spec Decision 7 (no config; auditable in one
// place). It is a var so scoping unit tests can override it with a t.TempDir().
var imagesDir = "./images"

// vision_analyze result vocabulary for metrics.ToolCallsTotal. The universal
// error value comes from metrics; the single success value marks a Call that
// returned the vision model's text answer.
const (
	resultAnalyzed metrics.ToolResult = "analyzed"
)

// langChainTool is the local compile-time mirror of the tools.LangChainTool
// interface (internal/ai/tools/langchain_integration.go:189). Defined locally
// rather than imported to avoid an import cycle: the parent tools package will
// import vision once TASK-005 registers the tool. TASK-005's
// `entityTools := []LangChainTool{...vision.NewVisionTool(ua, timeout)}` is the
// authoritative build-time check; this local assertion gives earlier feedback.
type langChainTool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]interface{}) error
	HasRequestScopedState() bool
}

// Compile-time interface verification.
var _ langChainTool = (*visionTool)(nil)

// visionTool implements the vision_analyze tool. It is stateless per call;
// the fetch fields below are immutable configuration set at construction, not
// per-call data.
type visionTool struct {
	// fetchUserAgent is the User-Agent header sent when downloading an image
	// from a URL.
	fetchUserAgent string
	// fetchTimeout caps a single URL-download attempt. It is distinct from
	// defaultVisionTimeout, which caps the vision-LLM call.
	fetchTimeout time.Duration
}

// NewVisionTool creates a new vision_analyze tool instance. fetchUserAgent is
// the User-Agent header sent when downloading an image from a URL;
// fetchTimeout caps a single download attempt and is distinct from the
// vision-LLM call timeout.
func NewVisionTool(fetchUserAgent string, fetchTimeout time.Duration) *visionTool {
	return &visionTool{
		fetchUserAgent: fetchUserAgent,
		fetchTimeout:   fetchTimeout,
	}
}

// Name returns the tool name (FR-1).
func (t *visionTool) Name() string {
	return "vision_analyze"
}

// Description returns the tool description for AI understanding.
// A raw string literal cannot be used because the text contains backticks;
// this is one continuous double-quoted string literal (no concatenation,
// per .claude/rules/no-string-concatenation.md).
func (t *visionTool) Description() string {
	return "Analyze an image with the vision model and return a text description/analysis. Provide exactly one image source: `image_path` for a local image whose path appears in a `<list_of_images>` block (for example `./images/tg_...`), or `image_url` for an http(s) image URL. Pass the user's question; if the user sent the image with no question, pass 'describe this image'. Only files under `./images` can be read via `image_path`."
}

// GetOpenAISchema returns the OpenAI function-calling schema.
func (t *visionTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"image_path": map[string]interface{}{
						"type":        "string",
						"description": "A local file path under ./images (e.g. ./images/tg_...). The path from the <list_of_images> block. Provide exactly one of image_path or image_url.",
					},
					"image_url": map[string]interface{}{
						"type":        "string",
						"description": "An http(s) URL of the image to analyze (e.g. https://example.com/photo.jpg). Provide exactly one of image_path or image_url.",
					},
					"question": map[string]interface{}{
						"type":        "string",
						"description": "The analysis question or task. If the user sent no question, pass 'describe this image'.",
					},
				},
				"required": []string{"question"},
			},
		},
	}
}

// HasRequestScopedState returns false: the vision tool carries no per-request
// state (each Call is self-contained).
func (t *visionTool) HasRequestScopedState() bool {
	return false
}

// visionInput holds the parsed tool parameters. The manual empty checks in
// ValidateParameters mirror the sibling tools (e.g. memorygraph.SearchEntitiesTool);
// SEC-3 input validation is satisfied without importing go-playground/validator
// for two string fields.
type visionInput struct {
	ImagePath string `json:"image_path"`
	ImageURL  string `json:"image_url"`
	Question  string `json:"question"`
}

// ValidateParameters validates the tool parameters. It follows the manual-check
// pattern used by sibling tools: nil map check, source-presence rule, type
// assertions, non-empty checks. Every error is actionable and self-contained.
// The exactly-one-of image source rule is enforced here rather than at the
// schema level because JSON Schema cannot express it unconditionally.
func (t *visionTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("vision_analyze parameters cannot be nil: provide 'question' and exactly one of 'image_path' or 'image_url'")
	}

	// Exactly one image source: image_path (local) or image_url (http(s)).
	// Empty or whitespace-only values count as absent.
	imagePathStr, err := optionalString(params, "image_path")
	if err != nil {
		return err
	}
	imageURLStr, err := optionalString(params, "image_url")
	if err != nil {
		return err
	}
	hasPath := strings.TrimSpace(imagePathStr) != ""
	hasURL := strings.TrimSpace(imageURLStr) != ""
	if hasPath == hasURL {
		return fmt.Errorf("vision_analyze requires exactly one image source: provide either 'image_path' (a path under %q) or 'image_url' (an http(s) URL), not both and not neither", imagesDir)
	}

	// question: required, must be a non-empty string.
	question, exists := params["question"]
	if !exists {
		return fmt.Errorf("vision_analyze requires a 'question' parameter (the analysis question or task)")
	}
	questionStr, ok := question.(string)
	if !ok {
		return fmt.Errorf("vision_analyze 'question' must be a string, got %T", question)
	}
	if strings.TrimSpace(questionStr) == "" {
		return fmt.Errorf("vision_analyze 'question' cannot be empty: provide the analysis question (or 'describe this image' if the user sent no question)")
	}

	return nil
}

// optionalString extracts a string parameter that may be absent; a present
// non-string value is a type error.
func optionalString(params map[string]any, key string) (string, error) {
	v, exists := params[key]
	if !exists {
		return "", nil
	}
	s, ok := v.(string)
	if !ok {
		return "", fmt.Errorf("vision_analyze %q must be a string, got %T", key, v)
	}
	return s, nil
}

// scopeImagePath resolves imagePath and the images directory to absolute paths,
// resolves symlinks on both, and confirms the resolved imagePath is inside the
// resolved images directory (FR-5/SEC-1). Returns the resolved
// (symlink-evaluated) absolute path on success, or an actionable error if the
// path escapes the allowed directory.
//
// Security note: EvalSymlinks is applied to BOTH the directory and the target
// path, so a symlink inside ./images that points outside is resolved to its
// real target before the containment check, causing rejection. The caller MUST
// read using the returned resolvedPath (not the original input) to close the
// check-to-read race as tightly as possible. A residual TOCTOU is accepted by
// the v1 threat model (the model controls the path, not an external attacker
// with filesystem access); see spec "Security Considerations".
func scopeImagePath(imagePath string) (string, error) {
	// Resolve the images directory to an absolute, symlink-evaluated path.
	absDir, err := filepath.Abs(imagesDir)
	if err != nil {
		return "", fmt.Errorf(
			"vision_analyze could not resolve the image directory %q to an absolute path: %s. Report this to the operator.",
			imagesDir, err.Error(),
		)
	}
	// EvalSymlinks requires the path to exist; if the directory is absent the
	// scope base is the absolute path (a missing dir means no file can be in
	// scope anyway, and the read step will surface a clear not-found error).
	resolvedDir, err := filepath.EvalSymlinks(absDir)
	if err != nil {
		resolvedDir = absDir
	}

	// Resolve the requested path to absolute, then symlink-evaluated.
	absPath, err := filepath.Abs(imagePath)
	if err != nil {
		return "", fmt.Errorf(
			"vision_analyze could not resolve image_path %q to an absolute path: %s. Check the path and try again.",
			imagePath, err.Error(),
		)
	}
	// EvalSymlinks on the target: if the file does not exist yet, scope-check
	// the unresolved absolute path (the read step will report the missing
	// file with an actionable error). If it exists and is a symlink, it is
	// resolved to the real target so an escape via symlink is caught here.
	resolvedPath, err := filepath.EvalSymlinks(absPath)
	if err != nil {
		resolvedPath = absPath
	}

	// Containment check: filepath.Rel direction matters. Rel(dir, path) returns
	// a path relative to dir; if path is outside dir, the result starts with "..".
	rel, err := filepath.Rel(resolvedDir, resolvedPath)
	if err != nil {
		return "", fmt.Errorf(
			"vision_analyze can only read files under %q. The path %q could not be checked against that directory. Use a path from the <list_of_images> block (e.g. ./images/tg_...).",
			imagesDir, imagePath,
		)
	}
	if rel == ".." || strings.HasPrefix(rel, fmt.Sprintf("..%c", filepath.Separator)) {
		return "", fmt.Errorf(
			"vision_analyze can only read files under the %q directory for security. The path %q resolves outside that directory and was rejected. Use a path from the <list_of_images> block (e.g. ./images/tg_...).",
			imagesDir, imagePath,
		)
	}
	return resolvedPath, nil
}

// supportedImageMIME reports whether a bimg type name is one of the formats v1
// supports (Decision Q9: JPEG, PNG, WebP). GIF and others are out of scope
// because the resize/re-encode path only handles these three.
func supportedImageMIME(bimgType string) (mime string, ok bool) {
	switch bimgType {
	case "jpeg", "jpg":
		return "image/jpeg", true
	case "png":
		return "image/png", true
	case "webp":
		return "image/webp", true
	default:
		return "", false
	}
}

// validateImage decodes the bytes via bimg and confirms the format is supported
// (FR-5 / Decision Q9). Supported: JPEG, PNG, WebP. GIF and unknown/non-image
// inputs are rejected with an actionable error. A successful decode + supported
// type returns the detected MIME. Size() is used as the decode-forcing call
// (consistent with resize.go); it reads dimensions, which requires a full decode.
func validateImage(imgBytes []byte) (mime string, err error) {
	img := bimg.NewImage(imgBytes)

	// Force a decode to confirm the bytes are a real image. Size() reads
	// dimensions, which requires parsing the image header/data.
	if _, err = img.Size(); err != nil {
		return "", fmt.Errorf(
			"the file is not a valid or decodable image (bimg decode failed). Supported formats are JPEG, PNG, and WebP. Original error: %s",
			err.Error(),
		)
	}

	bimgType := img.Type()
	mime, ok := supportedImageMIME(bimgType)
	if !ok {
		return "", fmt.Errorf(
			"the image format %q is not supported. vision_analyze supports JPEG, PNG, and WebP only (GIF and other formats are rejected). Convert the image to a supported format and try again.",
			bimgType,
		)
	}
	return mime, nil
}

// Call executes the vision_analyze tool (Algorithm C).
//
// Steps 1-4 (TASK-003): validate parameters, scope the path (SEC-1), read the
// file, and validate the image (format + decodability).
// Steps 5-9 (TASK-004): resize via PrepareImage, resolve the vision LLM via
// GetBackendByPurpose(ModelPurposeVision), call the vision subagent, and return
// the text answer.
func (t *visionTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	log := logging.GetLogger().WithString("component", "vision_analyze")

	// Step 1: parse and validate parameters.
	var in visionInput
	if err := json.Unmarshal([]byte(input), &in); err != nil {
		return "", fmt.Errorf(
			"vision_analyze received invalid parameters (expected JSON with string 'question' and exactly one of string 'image_path' or string 'image_url'): %s",
			err.Error(),
		)
	}
	if err := t.ValidateParameters(paramsMap(in)); err != nil {
		return "", err
	}

	// Steps 2-3: obtain image bytes from the supplied source. The URL branch
	// downloads into memory and never touches the filesystem; the local branch
	// scopes the path under the images directory and reads the file.
	var imgBytes []byte
	var fetchedContentType string
	if strings.TrimSpace(in.ImageURL) != "" {
		imageURL := strings.TrimSpace(in.ImageURL)
		var ferr error
		imgBytes, fetchedContentType, ferr = fetchImageFromURL(imageURL, t.fetchUserAgent, t.fetchTimeout)
		if ferr != nil {
			return "", ferr
		}
		log.WithString("host", fetchURLHost(imageURL)).WithInt("bytes", len(imgBytes)).Debug("image fetched from URL")
	} else {
		// Scope the path (SEC-1 security boundary).
		resolvedPath, err := scopeImagePath(in.ImagePath)
		if err != nil {
			return "", err
		}
		log.WithString("resolvedPath", resolvedPath).Debug("image path scoped to allowed directory")

		// Read the file bytes using the RESOLVED path (closes the TOCTOU window
		// as tightly as possible: the scope check and read use the same
		// symlink-evaluated path).
		imgBytes, err = os.ReadFile(resolvedPath)
		if err != nil {
			if os.IsNotExist(err) {
				return "", fmt.Errorf(
					"the image file %q was not found (resolved to %q). Check the path (it must be under %q) and try again.",
					in.ImagePath, resolvedPath, imagesDir,
				)
			}
			return "", fmt.Errorf(
				"failed to read the image file %q: %s. Check file permissions and try again.",
				in.ImagePath, err.Error(),
			)
		}
	}

	// Step 4: validate the image (bimg decode + supported format). Decode is
	// authoritative; the observed Content-Type enriches only the URL-branch
	// failure message, never the data URL.
	mime, err := validateImage(imgBytes)
	if err != nil {
		if fetchedContentType != "" {
			// URL source: the decode failure is authoritative, but the observed
			// Content-Type tells the model "server returned text/html" vs "corrupt
			// image". The truncation hint is conditional on the body being close
			// to the download cap: the fetcher already rejects bodies at/above
			// the cap, so a successful fetch is strictly below it - the hint only
			// fires for a near-cap body, where silent truncation is a live
			// possibility.
			nearCap := len(imgBytes) >= maxDownloadBytes*9/10
			truncHint := ""
			if nearCap {
				truncHint = " The download was close to the size cap, so the bytes may be truncated."
			}
			return "", fmt.Errorf(
				"the image downloaded from the URL could not be decoded (server Content-Type: %q).%s Otherwise the URL likely does not serve a supported image (JPEG, PNG, WebP). %s",
				fetchedContentType, truncHint, err.Error(),
			)
		}
		return "", err
	}
	log.WithString("mime", mime).WithInt("bytes", len(imgBytes)).Debug("image validated")

	// Step 5: resize if > 2Mpx (TASK-002's PrepareImage).
	payloadBytes, payloadMime, err := PrepareImage(ctx, imgBytes)
	if err != nil {
		return "", err
	}
	// PrepareImage returns the re-encoded mime when it resizes; otherwise the original.
	mime = payloadMime

	// Step 6: resolve the vision LLM via the standard backend registry (Decision 3).
	backend, err := resolveVisionBackend()
	if err != nil {
		// resolveVisionBackend surfaces actionable errors: registry failure, or
		// the silent GetBackendByPurpose fallback to a non-vision default backend
		// (the MANDATORY purpose check at the seam). No %w: the message is self-contained.
		return "", err
	}
	llm := backend.GetLLM() // *openai.LLM, satisfies llms.Model
	if llm == nil {
		// Defensive: resolveVisionBackend confirmed the backend is registered
		// with purpose 'vision', but the backend may still have no model wired
		// up (misconfiguration). Fail closed with an actionable message rather
		// than passing nil to lightweight.New and panicking deep in the agent.
		return "", fmt.Errorf(
			"vision_analyze backend resolved but has no LLM configured; register a vision-purpose backend with a valid model and retry.",
		)
	}

	// Step 7: build the vision message and call the vision LLM via the standard subagent.
	// Message shape (Algorithm C "Subagent call construction"): a single human-turn
	// message whose Parts hold BOTH the text prompt and the base64 data-URL image part.
	prompt := fmt.Sprintf(
		`Fully describe and explain everything about this image, then answer the following question: %s`,
		in.Question,
	)
	dataURL := fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(payloadBytes))

	history := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeHuman,
			Parts: []llms.ContentPart{
				llms.TextContent{Text: prompt},
				llms.ImageURLContent{Detail: visionImageDetail, URL: dataURL},
			},
		},
	}

	// The vision request carries exactly one tool: the status schema from the
	// registered adapter. Long vision loops need context-utilization warnings,
	// but vision must not gain general tool capabilities. WithReturnThinking(true)
	// is REQUIRED for reasoning-model safety (DeepSeek/o1 reject without it); see
	// .claude/rules/tool-calls-history.md.
	statusTool := cstool.New()
	llmOpts := []llms.CallOption{
		llms.WithThinkingBudget(8000),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(backend.GetThinkingMode()),
		llms.WithTools([]llms.Tool{statusTool.GetOpenAISchema()}),
	}

	// Create the lightweight agent with a minimal executor that runs only the
	// status tool by delegating to the stateless adapter; any other tool name
	// is rejected with an actionable error. The shared loop binds a fresh
	// tracker per Execute using the capacity below, so each vision execution
	// reports its own utilization and never inherits caller state.
	agentLogger := logging.GetLogger().WithString("component", "vision-subagent")
	agent := lightweight.New(llm, &statusOnlyExecutor{adapter: statusTool},
		lightweight.WithMaxIterations(10),
		lightweight.WithLogger(agentLogger),
		lightweight.WithContextCapacity(int64(backend.GetContextLength())),
	)

	// Step 8: extract the answer via the standard agent pool.
	result, err := submitVisionTask(ctx, agent, &history, llmOpts)
	if err != nil {
		// submitVisionTask is a thin pass-through seam; translate its error into an
		// actionable message here so every error path (including a mocked seam) is
		// self-contained per .claude/rules/tool-error-messages.md.
		return "", fmt.Errorf(
			"the vision model call failed during submission: %s. Retry the request or try a different image.",
			err.Error(),
		)
	}
	if result.Error != nil {
		return "", fmt.Errorf(
			"the vision model returned an error during analysis: %s. The image may be unsupported by the provider or the model may be unavailable. Retry or try a different image.",
			result.Error.Error(),
		)
	}
	if result.Response == nil || len(result.Response.Choices) == 0 {
		return "", fmt.Errorf(
			"the vision model returned no response. Retry the request or try a different image.",
		)
	}
	answer := result.Response.Choices[0].Content
	if answer == "" {
		return "", fmt.Errorf(
			"the vision model returned an empty analysis. Retry the request or rephrase the question.",
		)
	}

	// Step 9: return the text answer (no image bytes enter conversation history).
	log.WithInt("answerLength", len(answer)).Info("vision analysis completed")
	callResult = resultAnalyzed
	return answer, nil
}

// defaultVisionTimeout caps the vision LLM call duration. Package var per
// Decision 7; aligned with delegatetask.defaultTimeout (20m) for consistency with
// the sibling subagent tool.
var defaultVisionTimeout = 20 * time.Minute

// visionImageDetail is the detail level sent to the vision provider ("auto"
// lets the provider choose fidelity). Package var so tests can override.
// The langchaingo fork models this as a plain string (no const exported).
var visionImageDetail = "auto"

// visionBackend is the minimal backend surface Call needs. Defined locally so
// tests can inject a fake without depending on *core.Backend's full API. The
// GetLLM return type is llms.Model (the lightweight-agent constructor's input),
// which *core.Backend satisfies via its *openai.LLM (an llms.Model implementation).
type visionBackend interface {
	GetLLM() llms.Model
	GetPurpose() models.ModelPurpose
	GetThinkingMode() llms.ThinkingMode
	GetContextLength() int
}

// statusOnlyExecutor is the vision subagent's entire tool surface: it
// executes only the status tool, delegating to the stateless adapter's Call
// with the execution-bound context (the adapter reports the execution's own
// tracker and advances its watermark on success). Any other tool name is
// rejected with a self-contained, actionable error.
type statusOnlyExecutor struct {
	adapter *cstool.Tool
}

func (e *statusOnlyExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	if tc.FunctionCall == nil {
		return nil, fmt.Errorf(
			"vision executor supports only the %s tool; the call carries no function. Retry with a valid function call",
			contextstatus.ToolName,
		)
	}
	if tc.FunctionCall.Name != contextstatus.ToolName {
		return nil, fmt.Errorf(
			"vision executor supports only the %s tool; %q is not available in this execution. Ask the user instead or answer from the image directly",
			contextstatus.ToolName, tc.FunctionCall.Name,
		)
	}
	return e.adapter.Call(ctx, tc.FunctionCall.Arguments)
}

// visionBackendAdapter wraps a *core.Backend so it satisfies visionBackend
// (translating *openai.LLM to llms.Model). *core.Backend.GetLLM returns
// *openai.LLM directly, so without this adapter the interface would not be
// satisfied; the adapter is a one-line indirection that makes the seam mockable.
type visionBackendAdapter struct{ b *core.Backend }

func (a visionBackendAdapter) GetLLM() llms.Model                 { return a.b.GetLLM() }
func (a visionBackendAdapter) GetPurpose() models.ModelPurpose    { return a.b.GetPurpose() }
func (a visionBackendAdapter) GetThinkingMode() llms.ThinkingMode { return a.b.GetThinkingMode() }
func (a visionBackendAdapter) GetContextLength() int              { return a.b.GetContextLength() }

// resolveVisionBackend resolves the vision-purpose backend via the standard
// registry. It is a package-level seam (var) so tests can inject a fake backend
// without touching the project's global singleton registry.
//
// GetBackendByPurpose silently falls back to the "default" backend when no
// vision-purpose backend is registered (internal/ai/core/registry.go:347-361),
// so the purpose check here is the MANDATORY "no vision model configured" gate
// (Option A per TASK-004; accessor Backend.GetPurpose at registry.go:98).
var resolveVisionBackend = func() (visionBackend, error) {
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeVision)
	if err != nil {
		// Defensive: GetBackendByPurpose currently never returns an error (it
		// falls back), but this branch future-proofs against a registry change.
		return nil, fmt.Errorf(
			"failed to resolve the vision model: %s. Ensure a backend with purpose 'vision' is registered in config.",
			err.Error(),
		)
	}
	if backend.GetPurpose() != models.ModelPurposeVision {
		return nil, fmt.Errorf(
			"no vision model is configured: the resolved backend is not registered with purpose 'vision'. Register a backend with 'purpose: vision' in config and retry.",
		)
	}
	return visionBackendAdapter{b: backend}, nil
}

// submitVisionTask builds the AgentTask, resolves the agent pool, and submits
// synchronously with the vision timeout. It is a package-level seam so tests
// can inject a fake submission (capturing history/llmOpts) without the global
// agentpool singleton. It is a thin pass-through: actionable error translation
// is Call's responsibility (so every path, mocked or real, is consistently
// surfaced). The only exception is pool-nil, which cannot be expressed by the
// caller and is therefore reported here.
var submitVisionTask = func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		return nil, fmt.Errorf(
			"the agent pool is not initialized; the vision model could not be called. Report this to the operator.",
		)
	}

	task := &agentpool.AgentTask{
		Agent:      agent,
		History:    history,
		LLMOptions: llmOpts,
	}

	ctx, cancel := context.WithTimeout(ctx, defaultVisionTimeout)
	defer cancel()

	return pool.SubmitSync(ctx, task)
}

// paramsMap converts a visionInput into the map shape ValidateParameters expects.
// Used by Call to feed parsed values back through the same validation path.
func paramsMap(in visionInput) map[string]interface{} {
	return map[string]interface{}{
		"image_path": in.ImagePath,
		"image_url":  in.ImageURL,
		"question":   in.Question,
	}
}
