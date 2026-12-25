package vision

import (
	"context"
	"encoding/base64"
	"fmt"
	"time"

	"github.com/h2non/bimg"
	"github.com/hornwind/tg-harness/internal/ai/core"
	cstool "github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// InvalidImageError identifies image decoding or unsupported-format failures.
// Adapters can add source-specific recovery advice without relabeling model errors.
type InvalidImageError struct{ err error }

func (e *InvalidImageError) Error() string { return e.err.Error() }
func (e *InvalidImageError) Unwrap() error { return e.err }

// Analyze prepares image bytes and runs the configured vision agent through the
// shared agent pool. Prompt is the complete instruction supplied by the caller.
func Analyze(ctx context.Context, imgBytes []byte, prompt string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("image analysis canceled before starting: %w", err)
	}
	log := logging.GetLogger().WithString("component", "vision")
	mime, err := ValidateImage(imgBytes)
	if err != nil {
		return "", &InvalidImageError{err: err}
	}
	log.WithString("mime", mime).WithInt("bytes", len(imgBytes)).Debug("image validated")
	payloadBytes, mime, err := PrepareImage(ctx, imgBytes)
	if err != nil {
		return "", err
	}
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
			"the vision backend resolved but has no LLM configured; register a vision-purpose backend with a valid model and retry")
	}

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

	result, err := submitVisionTask(ctx, agent, &history, llmOpts)
	if err != nil {
		// submitVisionTask is a thin pass-through seam; translate its error into an
		// actionable message here so every error path (including a mocked seam) is
		// self-contained per .claude/rules/tool-error-messages.md.
		return "", fmt.Errorf(
			"the vision model call failed during submission: %s. Retry the request or try a different image", err.Error(),
		)
	}
	if result == nil {
		return "", fmt.Errorf("the vision model returned no response. Retry the request or try a different image")
	}
	if result.Error != nil {
		return "", fmt.Errorf(
			"the vision model returned an error during analysis: %s. The image may be unsupported by the provider or the model may be unavailable. Retry or try a different image", result.Error.Error(),
		)
	}
	if result.Response == nil || len(result.Response.Choices) == 0 {
		return "", fmt.Errorf(
			"the vision model returned no response. Retry the request or try a different image")
	}
	answer := result.Response.Choices[0].Content
	if answer == "" {
		return "", fmt.Errorf(
			"the vision model returned an empty analysis. Retry the request or rephrase the question")
	}

	log.WithInt("answerLength", len(answer)).Info("vision analysis completed")
	return answer, nil
}

// supportedImageMIME reports the MIME type for a supported format name and
// rejects everything outside the JPEG, PNG, and WebP allowlist; this is distinct
// from the lenient resize mapping in resize.go, which maps unknown types to a
// generic MIME type. It returns ok=false for unsupported formats.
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

// ValidateImage checks that bimg can read the image dimensions and format.
func ValidateImage(imgBytes []byte) (mime string, err error) {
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
			"the image format %q is not supported. image analysis supports JPEG, PNG, and WebP only (GIF and other formats are rejected). Convert the image to a supported format and try again", bimgType,
		)
	}
	return mime, nil
}

// defaultVisionTimeout caps the vision LLM call duration.
var defaultVisionTimeout = 20 * time.Minute

// visionImageDetail is the detail level sent to the vision provider ("auto"
// lets the provider choose fidelity). Package var so tests can override.
// The langchaingo fork models this as a plain string (no const exported).
var visionImageDetail = "auto"

// visionBackend is the minimal backend surface Analyze needs. Defined locally so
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
// GetBackendByPurpose silently falls back to the default backend, so the
// returned purpose must be checked before using it for image analysis.
var resolveVisionBackend = func() (visionBackend, error) {
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeVision)
	if err != nil {
		// Defensive: GetBackendByPurpose currently never returns an error (it
		// falls back), but this branch future-proofs against a registry change.
		return nil, fmt.Errorf(
			"failed to resolve the vision model: %s. Ensure a backend with purpose 'vision' is registered in config", err.Error(),
		)
	}
	if backend.GetPurpose() != models.ModelPurposeVision {
		return nil, fmt.Errorf(
			"no vision model is configured: the resolved backend is not registered with purpose 'vision'. Register a backend with 'purpose: vision' in config and retry")
	}
	return visionBackendAdapter{b: backend}, nil
}

// submitVisionTask builds the AgentTask, resolves the agent pool, and submits
// synchronously with the vision timeout. It is a package-level seam so tests
// can inject a fake submission (capturing history/llmOpts) without the global
// agentpool singleton. It is a thin pass-through: actionable error translation
// is Analyze's responsibility (so every path, mocked or real, is consistently
// surfaced). The only exception is pool-nil, which cannot be expressed by the
// caller and is therefore reported here.
var submitVisionTask = func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		return nil, fmt.Errorf(
			"the agent pool is not initialized; the vision model could not be called. Report this to the operator")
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
