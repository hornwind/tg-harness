// Package imageagent implements the main-facing image_generation tool and the
// background image agent run that it starts. The main tool validates the
// request structurally, reserves the chat's generation slot, starts the run,
// and returns acceptance immediately; the run prepares reference images,
// executes the image agent through the shared agent pool, and reports outcomes
// through history-only tool notices.
package imageagent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
	"github.com/hornwind/tg-harness/internal/ai/tools/sequentialthinking"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	toolName          = "image_generation"
	maxReferences     = 4
	acceptanceMessage = "Image generation request accepted. The images will be generated in the background and delivered to this chat when ready."
)

// RawGenerator is the raw image-generation tool surface the image agent drives
// under its held gate lease. *imagegeneration.ImageGenerationTool satisfies it.
type RawGenerator interface {
	AcquireGateLease(chatID int64) (*imagegeneration.GateLease, error)
	ReleaseGateLease(lease *imagegeneration.GateLease)
	CallWithGateLease(ctx context.Context, lease *imagegeneration.GateLease, input string, onAccepted func()) (string, error)
	GetOpenAISchema() llms.Tool
}

// TaskSubmitter submits one agent pass to the shared agent pool.
// *agentpool.AgentPool satisfies it.
type TaskSubmitter interface {
	Submit(ctx context.Context, task *agentpool.AgentTask) error
}

var (
	_ RawGenerator  = (*imagegeneration.ImageGenerationTool)(nil)
	_ TaskSubmitter = (*agentpool.AgentPool)(nil)
)

// VisionBackend is the minimal backend surface the image-agent runtime uses.
type VisionBackend interface {
	GetLLM() llms.Model
	GetPurpose() models.ModelPurpose
	GetThinkingMode() llms.ThinkingMode
	GetContextLength() int
}

// BackendResolver resolves the backend used by the image agent. Production
// uses the strict vision-purpose registry lookup.
type BackendResolver func() (VisionBackend, error)

// Config carries the dependencies the image-agent tool needs from the wiring
// layer. Nil optional fields fall back to production defaults.
type Config struct {
	RawTool         RawGenerator
	FetchUserAgent  string
	FetchTimeout    time.Duration
	Pool            TaskSubmitter
	QueueSource     imagegeneration.ChatQueueSource
	PromptResolver  PromptResolver
	BackendResolver BackendResolver
}

// ImageGenerationTool implements the main-facing image_generation tool. It is
// stateless per request: structural validation, backend resolution, gate lease
// acquisition, and background run start happen synchronously; all reference
// preparation and model work run in the background.
type ImageGenerationTool struct {
	raw             RawGenerator
	fetchUserAgent  string
	fetchTimeout    time.Duration
	pool            TaskSubmitter
	queues          imagegeneration.ChatQueueSource
	promptResolver  PromptResolver
	backendResolver BackendResolver
	sequential      agentTool
	contextStatus   agentTool
}

// agentTool is the minimal tool surface the agent executor invokes for the
// runtime-owned tools.
type agentTool interface {
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
}

// langChainTool mirrors the tools.LangChainTool interface locally so this
// package does not import the parent tools package and create an import cycle
// at registration time.
type langChainTool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]interface{}) error
	HasRequestScopedState() bool
}

var _ langChainTool = (*ImageGenerationTool)(nil)

// NewImageGenerationTool creates the main-facing image_generation tool. The
// runtime owns one long-lived sequential-thinking instance and one stateless
// context-status adapter for the tool's lifetime.
func NewImageGenerationTool(cfg Config) *ImageGenerationTool {
	if cfg.Pool == nil {
		cfg.Pool = agentpool.GetManager().Pool()
	}
	if cfg.QueueSource == nil {
		cfg.QueueSource = queuepool.GetQueuePool()
	}
	return &ImageGenerationTool{
		raw:             cfg.RawTool,
		fetchUserAgent:  cfg.FetchUserAgent,
		fetchTimeout:    cfg.FetchTimeout,
		pool:            cfg.Pool,
		queues:          cfg.QueueSource,
		promptResolver:  cfg.PromptResolver,
		backendResolver: cfg.BackendResolver,
		sequential:      sequentialthinking.NewSequentialThinkingTool(),
		contextStatus:   contextstatus.New(),
	}
}

// Name returns the main-facing tool name.
func (t *ImageGenerationTool) Name() string { return toolName }

// Description tells the main model how to supply a drawing request and
// optional reference images; it exposes no raw generation parameters.
func (t *ImageGenerationTool) Description() string {
	return "Generate images from the user's drawing request. Pass the user's request as `prompt` and optionally add up to four `references` images to guide the result; each reference has either `image_path` for a local image listed in `<list_of_images>` under `./images`, or `image_url` for an http/https URL. The request is accepted immediately and runs asynchronously; the generated images are delivered to the chat when ready. Do not pass raw generation parameters; express every desired detail in `prompt`."
}

// GetOpenAISchema returns the OpenAI function schema with a required prompt and
// an optional references array of at most four single-source items.
func (t *ImageGenerationTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        toolName,
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"prompt": map[string]any{
						"type":        "string",
						"minLength":   1,
						"description": "The user's drawing request. Describe the subject, style, composition, lighting, and any desired details.",
					},
					"references": map[string]any{
						"type":        "array",
						"maxItems":    maxReferences,
						"description": "Optional reference images that guide the drawing request, up to four. Each item supplies exactly one of image_path or image_url.",
						"items": map[string]any{
							"type":        "object",
							"description": "A reference image source; provide exactly one of image_path or image_url.",
							"properties": map[string]any{
								"image_path": map[string]any{
									"type":        "string",
									"description": "A local image path under ./images, taken from the <list_of_images> block (for example ./images/tg_...).",
								},
								"image_url": map[string]any{
									"type":        "string",
									"description": "An absolute http or https URL of a reference image.",
								},
							},
						},
					},
				},
				"required": []string{"prompt"},
			},
		},
	}
}

// ValidateParameters checks the main tool parameters structurally without file
// or network I/O.
func (t *ImageGenerationTool) ValidateParameters(params map[string]interface{}) error {
	_, err := parseGenerationRequest(params)
	return err
}

// HasRequestScopedState returns false: the tool keeps no per-request state on
// the registry; each run owns its own state.
func (t *ImageGenerationTool) HasRequestScopedState() bool { return false }

// Call implements the LangChainTool interface. It validates the request
// structurally, resolves the strict vision backend, acquires the per-chat gate
// lease, starts the detached background run, and returns acceptance without
// performing reference I/O.
func (t *ImageGenerationTool) Call(ctx context.Context, input string) (string, error) {
	var params map[string]any
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf(
			"image_generation received invalid JSON arguments: expected a JSON object with a non-empty string 'prompt' and an optional 'references' array; parse error: %s",
			err.Error(),
		)
	}
	if params == nil {
		return "", fmt.Errorf("image_generation arguments must be a JSON object with a non-empty string 'prompt' and an optional 'references' array, got null")
	}
	req, err := parseGenerationRequest(params)
	if err != nil {
		return "", err
	}

	requestID, ok := requeststate.GetRequestIDFromContext(ctx)
	if !ok {
		return "", fmt.Errorf("image_generation failed: the request context has no request identifier; request an image from a normal chat turn instead of a background task")
	}
	chatID, ok := requeststate.GetChatIDFromRequestID(requestID)
	if !ok {
		return "", fmt.Errorf("image_generation failed: the request context identifier %q does not contain a chat identifier; request an image from a normal chat turn", requestID)
	}

	if t.raw == nil {
		return "", fmt.Errorf("image_generation is not configured: the raw image generation tool is unavailable. Report this to the operator")
	}

	backend, err := resolveStrictVisionBackend(t.backendResolver)
	if err != nil {
		return "", err
	}

	lease, err := t.raw.AcquireGateLease(chatID)
	if err != nil {
		logging.GetLogger().WithString("component", "imageagent").
			WithInt64("chat_id", chatID).
			WithError(err).
			Warn("image generation gate busy")
		return "", err
	}

	runRequestID := requeststate.GenerateRequestID(chatID)
	for runRequestID == requestID {
		runRequestID = requeststate.GenerateRequestID(chatID)
	}
	runCtx, cancel := context.WithTimeout(
		requeststate.SetRequestIDInContext(context.Background(), runRequestID),
		runTimeout,
	)
	run := t.newRun(runCtx, cancel, chatID, runRequestID, req, backend, lease)
	startRun(run)

	logging.GetLogger().WithString("component", "imageagent").
		WithInt64("chat_id", chatID).
		WithString("run_request_id", runRequestID).
		WithInt("reference_count", len(req.references)).
		WithInt("prompt_length", utf8.RuneCountInString(req.prompt)).
		Info("image agent request accepted")
	return acceptanceMessage, nil
}

// generationRequest is the structurally validated main-tool input.
type generationRequest struct {
	prompt     string
	references []referenceSpec
}

// referenceSpec is one validated reference descriptor; exactly one of path or
// url is set.
type referenceSpec struct {
	position int
	path     string
	url      string
}

func parseGenerationRequest(params map[string]any) (generationRequest, error) {
	var req generationRequest
	if params == nil {
		return req, fmt.Errorf("image_generation requires a JSON object with a non-empty string 'prompt' and an optional 'references' array; parameters cannot be null")
	}

	rawPrompt, exists := params["prompt"]
	if !exists {
		return req, fmt.Errorf("image_generation is missing the required 'prompt' parameter: pass the user's drawing request as a non-empty string")
	}
	prompt, ok := rawPrompt.(string)
	if !ok {
		return req, fmt.Errorf("image_generation 'prompt' must be a string, got %T; pass the user's drawing request as text", rawPrompt)
	}
	prompt = strings.TrimSpace(prompt)
	if prompt == "" {
		return req, fmt.Errorf("image_generation 'prompt' must not be empty: pass the user's drawing request as a non-empty string")
	}
	req.prompt = prompt

	if legacy := presentLegacyParams(params); len(legacy) > 0 {
		return req, fmt.Errorf(
			"image_generation does not accept raw generation parameters (%s); describe the desired shape, image count, and exclusions in 'prompt' instead",
			strings.Join(legacy, ", "),
		)
	}

	refs, err := parseReferenceSpecs(params["references"])
	if err != nil {
		return req, err
	}
	req.references = refs
	return req, nil
}

func presentLegacyParams(params map[string]any) []string {
	var present []string
	for _, name := range []string{"aspect_ratio", "n", "negative_prompt"} {
		if _, exists := params[name]; exists {
			present = append(present, name)
		}
	}
	return present
}

func parseReferenceSpecs(raw any) ([]referenceSpec, error) {
	if raw == nil {
		return nil, nil
	}
	items, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf(
			"image_generation 'references' must be an array of objects with 'image_path' or 'image_url', got %T; omit it or pass an array of up to %d references",
			raw, maxReferences,
		)
	}
	if len(items) == 0 {
		return nil, nil
	}
	if len(items) > maxReferences {
		return nil, fmt.Errorf(
			"image_generation 'references' accepts at most %d items, got %d; pass at most %d reference images",
			maxReferences, len(items), maxReferences,
		)
	}
	refs := make([]referenceSpec, 0, len(items))
	for position, item := range items {
		ref, err := parseReferenceSpec(position, item)
		if err != nil {
			return nil, err
		}
		refs = append(refs, ref)
	}
	return refs, nil
}

func parseReferenceSpec(position int, item any) (referenceSpec, error) {
	obj, ok := item.(map[string]any)
	if !ok {
		return referenceSpec{}, fmt.Errorf(
			"references[%d] must be an object with exactly one of 'image_path' or 'image_url', got %T; fix or remove this reference",
			position, item,
		)
	}

	rawPath, hasPath := obj["image_path"]
	rawURL, hasURL := obj["image_url"]
	if hasPath && hasURL {
		return referenceSpec{}, fmt.Errorf("references[%d] supplies both 'image_path' and 'image_url'; provide exactly one source and remove the other", position)
	}
	if !hasPath && !hasURL {
		return referenceSpec{}, fmt.Errorf("references[%d] supplies neither 'image_path' nor 'image_url'; provide exactly one source (a path under ./images or an http/https URL)", position)
	}

	if hasPath {
		path, ok := rawPath.(string)
		if !ok {
			return referenceSpec{}, fmt.Errorf(
				"references[%d].image_path must be a string, got %T; use a local image path under ./images from <list_of_images>",
				position, rawPath,
			)
		}
		path = strings.TrimSpace(path)
		if path == "" {
			return referenceSpec{}, fmt.Errorf("references[%d].image_path must not be empty; use a local image path under ./images from <list_of_images> or remove this reference", position)
		}
		return referenceSpec{position: position, path: path}, nil
	}

	rawURLStr, ok := rawURL.(string)
	if !ok {
		return referenceSpec{}, fmt.Errorf(
			"references[%d].image_url must be a string, got %T; provide an absolute http:// or https:// URL or remove this reference",
			position, rawURL,
		)
	}
	rawURLStr = strings.TrimSpace(rawURLStr)
	if rawURLStr == "" {
		return referenceSpec{}, fmt.Errorf("references[%d].image_url must not be empty; provide an absolute http:// or https:// URL or remove this reference", position)
	}
	parsed, err := url.Parse(rawURLStr)
	if err != nil || !parsed.IsAbs() || !isHTTPURL(parsed) || parsed.Hostname() == "" {
		return referenceSpec{}, fmt.Errorf("references[%d].image_url must be an absolute http:// or https:// URL with a host; fix the URL or remove this reference", position)
	}
	return referenceSpec{position: position, url: rawURLStr}, nil
}

func isHTTPURL(u *url.URL) bool {
	scheme := strings.ToLower(u.Scheme)
	return scheme == "http" || scheme == "https"
}

// visionBackendAdapter adapts *core.Backend to the local interface so the
// backend seam is mockable in tests.
type visionBackendAdapter struct{ b *core.Backend }

func (a visionBackendAdapter) GetLLM() llms.Model {
	if llm := a.b.GetLLM(); llm != nil {
		return llm
	}
	return nil
}
func (a visionBackendAdapter) GetPurpose() models.ModelPurpose    { return a.b.GetPurpose() }
func (a visionBackendAdapter) GetThinkingMode() llms.ThinkingMode { return a.b.GetThinkingMode() }
func (a visionBackendAdapter) GetContextLength() int              { return a.b.GetContextLength() }

// resolveVisionBackend resolves a backend by vision purpose. It is a package
// seam so tests can inject a fake backend without the global registry.
var resolveVisionBackend = func() (VisionBackend, error) {
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeVision)
	if err != nil {
		return nil, err
	}
	if backend == nil {
		return nil, fmt.Errorf("no vision-purpose backend was resolved")
	}
	return visionBackendAdapter{b: backend}, nil
}

// resolveStrictVisionBackend enforces that the resolved backend is genuinely a
// vision-purpose backend with an LLM because GetBackendByPurpose silently
// falls back to a default backend.
func resolveStrictVisionBackend(resolver BackendResolver) (VisionBackend, error) {
	resolve := resolveVisionBackend
	if resolver != nil {
		resolve = resolver
	}
	backend, err := resolve()
	if err != nil {
		return nil, fmt.Errorf(
			"failed to resolve the vision model: %s. Ensure a backend with purpose 'vision' is registered in config",
			err.Error(),
		)
	}
	if backend == nil {
		return nil, fmt.Errorf("no vision model is configured: no vision-purpose backend was resolved. Register a backend with 'purpose: vision' in config and retry")
	}
	if backend.GetPurpose() != models.ModelPurposeVision {
		return nil, fmt.Errorf("no vision model is configured: the resolved backend is not registered with purpose 'vision'. Register a backend with 'purpose: vision' in config and retry")
	}
	if backend.GetLLM() == nil {
		return nil, fmt.Errorf("the vision backend resolved but has no LLM configured; register a vision-purpose backend with a valid model and retry")
	}
	return backend, nil
}

// startRun lets validation tests observe runs without launching goroutines.
var startRun = func(r *runState) {
	go r.execute()
}
