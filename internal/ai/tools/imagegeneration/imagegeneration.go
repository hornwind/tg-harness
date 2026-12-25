// Package imagegeneration provides the private raw image_generation_tool for
// text-to-image generation through a configured provider. The tool is not
// registered in the process-wide tool registry: only the image agent in
// internal/ai/tools/imageagent invokes it through the gate-held path, while the
// main conversation uses the agent-facing image_generation tool there.
//
// The tool implements the LangChainTool interface, enabling it to be used in
// LangChain-based AI workflows with OpenAI function calling support.
//
// Usage:
//
//	tool := imagegeneration.NewImageGenerationTool(cfg.ImageGeneration, "/tmp/images")
//	params := map[string]interface{}{
//	    "prompt": "a sunset over mountains",
//	    "aspect_ratio": "16:9",
//	}
//	paramsJSON, _ := json.Marshal(params)
//	result, err := tool.Call(ctx, string(paramsJSON))
package imagegeneration

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	// ImageGeneratorIdentity is the assistant identity attached to success and
	// failure messages. It is repeated in notice text because context building
	// drops stored username metadata.
	ImageGeneratorIdentity = "image_generator"

	// rawToolName is the private raw tool identity exposed only to the image
	// agent's executor.
	rawToolName = "image_generation_tool"

	// acceptanceMessage is returned before the detached generation starts.
	acceptanceMessage = "Image generation request accepted. The requested images are being generated and will be delivered shortly."

	// MaxNoticeRunes bounds a failure notice before it enters chat history.
	MaxNoticeRunes = 1000

	// MaxNoticeDetailRunes bounds provider detail inside a notice so the saved
	// paths and regeneration warning are never truncated away.
	MaxNoticeDetailRunes = 300

	// maxFilenameAttempts bounds exclusive-creation retries per image.
	maxFilenameAttempts = 5
)

// ImageGenerationParams is the validated parameter set for one invocation.
type ImageGenerationParams struct {
	Prompt         string
	NegativePrompt string
	AspectRatio    string
	Count          int
}

// ImageGenerationTool implements the tools.LangChainTool interface for image generation.
// It wraps the ImageGenClient to provide a tool interface that can be used
// in LangChain-based AI workflows.
//
// The tool is stateless per request: it accepts the call immediately, runs the
// generation in a detached background operation, and uses a token-guarded
// per-chat gate lease to allow at most one active pipeline per conversation.
type ImageGenerationTool struct {
	client    ImageGenClientInterface
	imagesDir string
	model     string
	schema    llms.Tool
	gate      *chatGate
	queues    ChatQueueSource
	log       *logging.Logger

	// now returns the current time in Unix nanoseconds. It is a field so tests
	// can deterministically exercise exclusive-creation collisions.
	now func() int64
}

// NewImageGenerationTool creates a new ImageGenerationTool from the nested
// provider configuration and images directory.
//
// Parameters:
//   - cfg: Provider settings (endpoint, API key, model, prompt-extension flag)
//   - imagesDir: Directory path where generated images will be saved. If empty string is provided,
//     DefaultImagesDir will be used. The directory will be created if it does not exist.
//
// Returns:
//   - *ImageGenerationTool: A configured tool instance ready for use
//
// The constructor creates the images directory using os.MkdirAll with permissions 0755.
// If the directory creation fails, a panic occurs since a working images directory is essential.
func NewImageGenerationTool(cfg config.ImageGenerationConfig, imagesDir string) *ImageGenerationTool {
	if imagesDir == "" {
		imagesDir = DefaultImagesDir
	}

	if err := os.MkdirAll(imagesDir, 0755); err != nil {
		panic(fmt.Sprintf("failed to create images directory %s: %v", imagesDir, err))
	}

	return &ImageGenerationTool{
		client:    newProviderClient(cfg),
		imagesDir: imagesDir,
		model:     cfg.Model,
		schema:    buildSchema(cfg.Model),
		gate:      newChatGate(),
		queues:    defaultChatQueueSource(),
		log:       logging.GetLogger(),
		now:       func() int64 { return time.Now().UnixNano() },
	}
}

// Close performs cleanup for the tool and its underlying client.
func (t *ImageGenerationTool) Close() {
	if t.client != nil {
		t.client.Close()
	}
}

// Name returns the private raw tool name for image-agent execution.
func (t *ImageGenerationTool) Name() string {
	return rawToolName
}

// Description returns the tool description built for the configured model.
func (t *ImageGenerationTool) Description() string {
	return t.schema.Function.Description
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
// The schema is built once at construction; a model change requires a restart.
func (t *ImageGenerationTool) GetOpenAISchema() llms.Tool {
	return t.schema
}

// buildSchema builds the parameter schema for the configured model. The
// negative prompt is exposed only for models that accept it.
func buildSchema(model string) llms.Tool {
	properties := map[string]any{
		"prompt": map[string]any{
			"type":        "string",
			"description": "Text description of the image to generate. Be descriptive and specific about subject, style, composition, lighting, and mood.",
			"minLength":   1,
		},
		"aspect_ratio": map[string]any{
			"type":        "string",
			"description": fmt.Sprintf("Aspect ratio for the generated image. Defaults to %s, which lets the provider choose the dimensions.", DefaultAspectRatio),
			"enum":        AllowedAspectRatios,
			"default":     DefaultAspectRatio,
		},
		"n": map[string]any{
			"type":        "integer",
			"description": fmt.Sprintf("Number of images to generate, from %d to %d. Defaults to %d.", MinImageCount, MaxImageCount, DefaultImageCount),
			"minimum":     MinImageCount,
			"maximum":     MaxImageCount,
			"default":     DefaultImageCount,
		},
	}
	if supportsNegativePrompt(model) {
		properties["negative_prompt"] = map[string]any{
			"type":        "string",
			"description": "Elements to avoid in the generated image (for example: blurry, low quality, watermark). Optional.",
		}
	}
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        rawToolName,
			Description: buildDescription(model),
			Parameters: map[string]any{
				"type":       "object",
				"properties": properties,
				"required":   []string{"prompt"},
			},
		},
	}
}

// buildDescription describes the provider generically and states the defaults,
// count range, and the negative-prompt behavior of the configured model.
func buildDescription(model string) string {
	var b strings.Builder
	b.WriteString("Generate images from a text prompt using the configured text-to-image provider. ")
	b.WriteString("The request is accepted immediately; generation runs asynchronously and delivers image files when complete. ")
	b.WriteString("The prompt parameter (required) describes the image to generate. ")
	fmt.Fprintf(&b, "The aspect_ratio parameter defaults to %q and accepts one of: %s. ", DefaultAspectRatio, strings.Join(AllowedAspectRatios, ", "))
	fmt.Fprintf(&b, "The n parameter requests %d to %d images and defaults to %d. ", MinImageCount, MaxImageCount, DefaultImageCount)
	if supportsNegativePrompt(model) {
		b.WriteString("The optional negative_prompt parameter lists elements to avoid. ")
	} else {
		fmt.Fprintf(&b, "The configured model %q does not support negative_prompt; do not supply that parameter. ", model)
	}
	b.WriteString("Craft a detailed, concrete prompt covering subject, style, composition, lighting, and mood.")
	return b.String()
}

// ValidateParameters validates the input parameters for the tool.
func (t *ImageGenerationTool) ValidateParameters(params map[string]interface{}) error {
	_, err := t.parseParameters(params)
	return err
}

// parseParameters type-checks and validates the argument object, returning the
// normalized descriptor used to build the provider request.
func (t *ImageGenerationTool) parseParameters(params map[string]interface{}) (ImageGenerationParams, error) {
	var parsed ImageGenerationParams
	if params == nil {
		return parsed, fmt.Errorf("parameter validation failed: %w: pass a JSON object containing a non-empty prompt", ErrInvalidPrompt)
	}

	rawPrompt, exists := params["prompt"]
	if !exists {
		return parsed, fmt.Errorf("parameter validation failed: %w: the prompt field is required; describe the image to generate", ErrInvalidPrompt)
	}
	prompt, ok := rawPrompt.(string)
	if !ok {
		return parsed, fmt.Errorf("parameter validation failed: %w: the prompt field must be a string, got %T", ErrInvalidPrompt, rawPrompt)
	}
	if prompt == "" {
		return parsed, fmt.Errorf("parameter validation failed: %w: the prompt field must not be empty; describe the image to generate", ErrInvalidPrompt)
	}
	parsed.Prompt = prompt

	negativePrompt := ""
	if rawNegative, exists := params["negative_prompt"]; exists {
		negative, ok := rawNegative.(string)
		if !ok {
			return parsed, fmt.Errorf("parameter validation failed: the negative_prompt field must be a string, got %T", rawNegative)
		}
		if !supportsNegativePrompt(t.model) {
			return parsed, fmt.Errorf("parameter validation failed: the configured model %q does not support negative_prompt; remove the negative_prompt field and retry", t.model)
		}
		negativePrompt = negative
	}
	parsed.NegativePrompt = negativePrompt

	if combined := utf8.RuneCountInString(prompt) + utf8.RuneCountInString(negativePrompt); combined > MaxCombinedPromptLength {
		return parsed, fmt.Errorf(
			"parameter validation failed: prompt and negative_prompt contain %d characters combined, which exceeds the %d-character limit; shorten the prompt and retry",
			combined, MaxCombinedPromptLength,
		)
	}

	aspectRatio := DefaultAspectRatio
	if rawRatio, exists := params["aspect_ratio"]; exists {
		ratio, ok := rawRatio.(string)
		if !ok {
			return parsed, fmt.Errorf("parameter validation failed: %w: the aspect_ratio field must be a string, got %T", ErrInvalidAspectRatio, rawRatio)
		}
		if ratio != "" {
			aspectRatio = ratio
		}
	}
	if !slices.Contains(AllowedAspectRatios, aspectRatio) {
		return parsed, fmt.Errorf(
			"parameter validation failed: %w: %q is not supported; use one of: %s",
			ErrInvalidAspectRatio, aspectRatio, strings.Join(AllowedAspectRatios, ", "),
		)
	}
	parsed.AspectRatio = aspectRatio

	count := DefaultImageCount
	if rawCount, exists := params["n"]; exists {
		parsedCount, err := parseImageCount(rawCount)
		if err != nil {
			return parsed, err
		}
		count = parsedCount
	}
	parsed.Count = count

	return parsed, nil
}

// parseImageCount normalizes and range-checks the image count. JSON numbers
// arrive as float64; direct map callers may pass int or int64.
func parseImageCount(value any) (int, error) {
	var count float64
	switch v := value.(type) {
	case float64:
		count = v
	case int:
		count = float64(v)
	case int64:
		count = float64(v)
	default:
		return 0, fmt.Errorf(
			"parameter validation failed: n must be an integer between %d and %d, got %T; omit n to use the default of %d",
			MinImageCount, MaxImageCount, value, DefaultImageCount,
		)
	}
	if math.Trunc(count) != count {
		return 0, fmt.Errorf(
			"parameter validation failed: n must be a whole number between %d and %d, got %v; omit n to use the default of %d",
			MinImageCount, MaxImageCount, count, DefaultImageCount,
		)
	}
	if count < MinImageCount || count > MaxImageCount {
		return 0, fmt.Errorf(
			"parameter validation failed: n must be between %d and %d, got %v; omit n to use the default of %d",
			MinImageCount, MaxImageCount, count, DefaultImageCount,
		)
	}
	return int(count), nil
}

// gateToken identifies the current owner of one chat's generation gate.
type gateToken uint64

// GateLease is an opaque ownership handle for one chat's generation gate.
// Its fields are unexported; only the gate issues and rotates ownership. A
// zero-value lease is never owned.
type GateLease struct {
	chatID int64
	token  gateToken
}

// chatGate tracks at most one active pipeline per chat. Entries exist only
// while a pipeline holds the gate, so the map cannot grow with idle chats.
type chatGate struct {
	mu       sync.Mutex
	held     map[int64]gateToken
	sequence atomic.Uint64
}

func newChatGate() *chatGate {
	return &chatGate{held: make(map[int64]gateToken)}
}

// nextTokenLocked returns a fresh token unique for the gate's lifetime so a
// stale lease can never match a later owner.
func (g *chatGate) nextTokenLocked() gateToken {
	return gateToken(g.sequence.Add(1))
}

// acquire installs a fresh owner token unless the chat is already held.
func (g *chatGate) acquire(chatID int64) *GateLease {
	g.mu.Lock()
	defer g.mu.Unlock()
	if _, held := g.held[chatID]; held {
		return nil
	}
	lease := &GateLease{chatID: chatID, token: g.nextTokenLocked()}
	g.held[chatID] = lease.token
	return lease
}

// owns reports whether lease still matches the chat's current owner token.
func (g *chatGate) owns(lease *GateLease) bool {
	if lease == nil || lease.token == 0 {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.held[lease.chatID] == lease.token
}

// release deletes the chat's entry only when lease matches the current owner
// token; stale, duplicate, and post-transfer releases are no-ops.
func (g *chatGate) release(lease *GateLease) {
	if lease == nil || lease.token == 0 {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.held[lease.chatID] == lease.token {
		delete(g.held, lease.chatID)
	}
}

// transferLocked rotates the owner token for chatID and returns the new lease
// for the detached generation. The caller must hold g.mu.
func (g *chatGate) transferLocked(chatID int64, lease *GateLease) (*GateLease, bool) {
	if lease == nil || lease.token == 0 || lease.chatID != chatID || g.held[chatID] != lease.token {
		return nil, false
	}
	next := &GateLease{chatID: chatID, token: g.nextTokenLocked()}
	g.held[chatID] = next.token
	return next, true
}

// AcquireGateLease reserves the chat's generation gate for a new pipeline and
// returns an ownership lease with a fresh token. A busy chat returns an error
// wrapping ErrGenerationInProgress without starting any work.
func (t *ImageGenerationTool) AcquireGateLease(chatID int64) (*GateLease, error) {
	lease := t.gate.acquire(chatID)
	if lease == nil {
		return nil, fmt.Errorf("%w: wait for the current image generation in this chat to finish, then retry", ErrGenerationInProgress)
	}
	return lease, nil
}

// ReleaseGateLease frees the chat's gate only when lease still holds the
// current owner token. Stale, duplicate, non-owning, and post-transfer
// releases are no-ops.
func (t *ImageGenerationTool) ReleaseGateLease(lease *GateLease) {
	t.gate.release(lease)
}

// leaseNotHeldError explains that the caller's lease no longer owns the gate.
func leaseNotHeldError() error {
	return fmt.Errorf("image generation failed: this request no longer owns the chat generation lease (it was transferred to an active generation or released); wait for the current image generation in this chat to finish before retrying")
}

// parseCallInput parses and validates the tool arguments, then derives the
// request and chat identifiers from the context. Validation errors precede any
// gate interaction.
func (t *ImageGenerationTool) parseCallInput(ctx context.Context, input string) (ImageGenerationParams, string, int64, error) {
	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return ImageGenerationParams{}, "", 0, fmt.Errorf("failed to parse image_generation_tool arguments as JSON: %v; pass a JSON object with a non-empty prompt field", err)
	}

	parsed, err := t.parseParameters(params)
	if err != nil {
		return ImageGenerationParams{}, "", 0, err
	}

	requestID, ok := requeststate.GetRequestIDFromContext(ctx)
	if !ok {
		return ImageGenerationParams{}, "", 0, fmt.Errorf("image generation failed: the request context has no request identifier; request an image from a normal chat turn instead of a background task")
	}
	chatID, ok := requeststate.GetChatIDFromRequestID(requestID)
	if !ok {
		return ImageGenerationParams{}, "", 0, fmt.Errorf("image generation failed: the request context identifier %q does not contain a chat identifier; request an image from a normal chat turn", requestID)
	}
	return parsed, requestID, chatID, nil
}

// Call implements the tools.LangChainTool interface. It validates the input,
// derives the chat, acquires a fresh gate lease, hands ownership to the
// detached generation, and returns the acceptance text without waiting for the
// provider.
func (t *ImageGenerationTool) Call(ctx context.Context, input string) (string, error) {
	parsed, requestID, chatID, err := t.parseCallInput(ctx, input)
	if err != nil {
		return "", err
	}

	lease, err := t.AcquireGateLease(chatID)
	if err != nil {
		return "", err
	}

	message, err := t.transferAndStart(context.WithoutCancel(ctx), chatID, requestID, parsed, lease, nil)
	if err != nil {
		t.ReleaseGateLease(lease)
		return "", err
	}
	return message, nil
}

// CallWithGateLease validates input and starts a generation under a gate lease
// the caller already holds. Argument, context, and lease errors return without
// touching the lease or starting generation.
//
// On acceptance, one gate-lock critical section verifies ownership, rotates
// the owner token to a fresh generation token, invokes onAccepted, and starts
// the detached generation, which releases the rotated token on every exit
// path. onAccepted runs while the gate lock is held and must not re-enter the
// gate or block; it may be nil.
func (t *ImageGenerationTool) CallWithGateLease(ctx context.Context, lease *GateLease, input string, onAccepted func()) (string, error) {
	parsed, requestID, chatID, err := t.parseCallInput(ctx, input)
	if err != nil {
		return "", err
	}
	if lease == nil {
		return "", fmt.Errorf("image generation failed: no chat generation lease was provided; request the image through the image run instead of calling the generation tool directly")
	}
	if lease.token == 0 {
		return "", leaseNotHeldError()
	}
	if chatID != lease.chatID {
		return "", fmt.Errorf("image generation failed: the request chat %d does not match the chat %d of the held generation lease; request the image from the image run for this chat", chatID, lease.chatID)
	}
	if !t.gate.owns(lease) {
		return "", leaseNotHeldError()
	}

	return t.transferAndStart(ctx, chatID, requestID, parsed, lease, onAccepted)
}

// transferAndStart atomically verifies lease ownership, rotates the owner
// token to a fresh generation token, records acceptance through onAccepted,
// and starts the detached generation in one gate-lock critical section.
func (t *ImageGenerationTool) transferAndStart(ctx context.Context, chatID int64, requestID string, parsed ImageGenerationParams, lease *GateLease, onAccepted func()) (string, error) {
	req := GenerationRequest(parsed)
	started := time.Now()

	t.gate.mu.Lock()
	defer t.gate.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("image generation could not start because the request ended: %w. Ask the user to retry from a new chat turn", err)
	}
	generationLease, ok := t.gate.transferLocked(chatID, lease)
	if !ok {
		return "", leaseNotHeldError()
	}
	if onAccepted != nil {
		onAccepted()
	}

	t.log.WithInt64("chat_id", chatID).
		WithString("request_id", requestID).
		WithString("model", t.model).
		WithInt("image_count", req.Count).
		WithString("aspect_ratio", req.AspectRatio).
		WithInt("prompt_length", utf8.RuneCountInString(req.Prompt)).
		Info("Image generation accepted")

	go t.generate(chatID, requestID, req, started, generationLease)

	return acceptanceMessage, nil
}

// failureReport carries the observable outcome of a failed background
// generation for the audit log and the history notice.
type failureReport struct {
	outcome           ProviderOutcome
	providerStatus    int
	providerRequestID string
	detail            string
	savedPaths        []string
}

// generate runs one detached generation attempt and releases the per-chat gate
// with its rotated generation token on every exit path.
func (t *ImageGenerationTool) generate(chatID int64, requestID string, req GenerationRequest, started time.Time, lease *GateLease) {
	defer t.ReleaseGateLease(lease)

	ctx, cancel := context.WithTimeout(context.Background(), DefaultGenerateTimeout)
	defer cancel()

	result, err := t.client.Generate(ctx, req)
	if err != nil {
		t.fail(chatID, requestID, req, time.Since(started), failureFromError(err))
		return
	}

	savedPaths, rejected, saveFailures := t.saveImages(chatID, result.Images)
	if rejected > 0 || saveFailures > 0 {
		t.log.WithInt64("chat_id", chatID).
			WithString("request_id", requestID).
			WithInt("saved_images", len(savedPaths)).
			WithInt("rejected_images", rejected).
			WithInt("failed_saves", saveFailures).
			Warn("Some generated images could not be saved")
	}
	if len(savedPaths) == 0 {
		t.fail(chatID, requestID, req, time.Since(started), failureReport{
			outcome:           OutcomeBilledUndelivered,
			providerRequestID: result.ProviderRequestID,
			detail: fmt.Sprintf(
				"the provider returned %d image(s), but none could be saved: %d invalid and %d failed to write",
				result.ProviderImageCount, rejected, saveFailures,
			),
		})
		return
	}

	if result.ProviderImageCount < req.Count {
		t.log.WithInt64("chat_id", chatID).
			WithString("request_id", requestID).
			WithString("provider_request_id", result.ProviderRequestID).
			WithInt("requested_images", req.Count).
			WithInt("returned_images", result.ProviderImageCount).
			WithInt("delivered_images", len(savedPaths)).
			Warn("Image generation provider returned fewer images than requested")
	}

	if err := enqueueImageDelivery(t.queues, chatID, savedPaths, req.Prompt); err != nil {
		detail := "the generated images were saved but could not be queued for delivery"
		if errors.Is(err, queue.ErrQueueIsFull) {
			detail = "the chat output queue is full; the images were saved but not delivered and remain on disk for manual recovery"
		}
		t.fail(chatID, requestID, req, time.Since(started), failureReport{
			outcome:           OutcomeBilledUndelivered,
			providerRequestID: result.ProviderRequestID,
			detail:            detail,
			savedPaths:        savedPaths,
		})
		return
	}

	t.log.WithInt64("chat_id", chatID).
		WithString("request_id", requestID).
		WithString("provider_request_id", result.ProviderRequestID).
		WithString("model", t.model).
		WithInt("image_count", req.Count).
		WithString("aspect_ratio", req.AspectRatio).
		WithInt64("duration_ms", time.Since(started).Milliseconds()).
		WithString("outcome", "delivered").
		WithInt("prompt_length", utf8.RuneCountInString(req.Prompt)).
		WithInt("delivered_count", len(savedPaths)).
		Info("Image generation completed")
}

// failureFromError maps an adapter error to its outcome class. Unexpected
// errors are treated as an unknown outcome; their text is not copied into
// history.
func failureFromError(err error) failureReport {
	providerErr, ok := errors.AsType[*ProviderError](err)
	if !ok {
		return failureReport{
			outcome: OutcomeUnknown,
			detail:  "the generation failed before an outcome could be classified; the request may have been billed; check before retrying",
		}
	}
	return failureReport{
		outcome:           providerErr.Outcome,
		providerStatus:    providerErr.StatusCode,
		providerRequestID: providerErr.RequestID,
		detail:            providerErr.Message,
	}
}

// fail writes one audit log entry joining the chat, internal request, and
// provider request identifiers, then offers one assistant-role tool notice.
func (t *ImageGenerationTool) fail(chatID int64, requestID string, req GenerationRequest, duration time.Duration, report failureReport) {
	log := t.log.WithInt64("chat_id", chatID).
		WithString("request_id", requestID).
		WithString("provider_request_id", report.providerRequestID).
		WithInt("provider_status", report.providerStatus).
		WithString("model", t.model).
		WithInt("image_count", req.Count).
		WithString("aspect_ratio", req.AspectRatio).
		WithInt64("duration_ms", duration.Milliseconds()).
		WithString("outcome", string(report.outcome)).
		WithInt("prompt_length", utf8.RuneCountInString(req.Prompt))
	if report.detail != "" {
		log = log.WithString("detail", report.detail)
	}
	log.Error("Image generation failed")

	if err := EnqueueToolNotice(t.queues, chatID, buildNoticeText(report)); err != nil {
		t.log.WithInt64("chat_id", chatID).
			WithString("request_id", requestID).
			WithError(err).
			Error("Failed to enqueue image generation failure notice")
	}
}

// buildNoticeText builds the assistant-role history notice: generator
// identity, outcome class, retry guidance, provider detail, and saved paths.
func buildNoticeText(report failureReport) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s: image generation failed (%s). ", ImageGeneratorIdentity, report.outcome)
	switch report.outcome {
	case OutcomeRejected:
		b.WriteString("The provider rejected the request before generation; adjust the prompt, model, or settings and retry.")
	case OutcomeRateLimited:
		b.WriteString("The provider rate limited the request and no retry was attempted; wait before trying again.")
	case OutcomeBilledUndelivered:
		b.WriteString("No image was delivered and the request may already be billed; check before regenerating.")
	default:
		b.WriteString("The outcome is unknown and the request may still be processing or billed; check before retrying.")
	}
	if len(report.savedPaths) > 0 {
		fmt.Fprintf(&b, " Saved files: %s. Regenerating may duplicate a billed request.", strings.Join(report.savedPaths, ", "))
	}
	if report.detail != "" {
		fmt.Fprintf(&b, " Detail: %s", TruncateRunes(report.detail, MaxNoticeDetailRunes))
	}
	return TruncateRunes(b.String(), MaxNoticeRunes)
}

// TruncateRunes bounds text to a number of Unicode code points, appending
// "..." when the text is longer than limit.
func TruncateRunes(text string, limit int) string {
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return fmt.Sprintf("%s...", string(runes[:limit]))
}

// saveImages validates and writes every payload, reporting rejected payloads
// and file-write failures separately from saved paths.
func (t *ImageGenerationTool) saveImages(chatID int64, payloads [][]byte) (savedPaths []string, rejected, failed int) {
	if err := os.MkdirAll(t.imagesDir, 0755); err != nil {
		t.log.WithString("path", t.imagesDir).
			WithError(err).
			Error("Failed to create images directory")
		return nil, 0, len(payloads)
	}

	for index, payload := range payloads {
		ext, ok := detectImageExtension(payload)
		if !ok {
			rejected++
			t.log.WithInt64("chat_id", chatID).
				WithInt("index", index).
				WithInt("size", len(payload)).
				Warn("Rejected generated image with an empty, oversized, or unsupported payload")
			continue
		}
		filePath, err := t.writeImageFile(chatID, index, ext, payload)
		if err != nil {
			failed++
			t.log.WithInt64("chat_id", chatID).
				WithInt("index", index).
				WithString("path", t.imagesDir).
				WithError(err).
				Error("Failed to save generated image")
			continue
		}
		savedPaths = append(savedPaths, filePath)
	}
	return savedPaths, rejected, failed
}

// detectImageExtension chooses the file extension from the payload signature.
// Empty and oversized payloads are rejected before any file work.
func detectImageExtension(data []byte) (string, bool) {
	if len(data) == 0 || len(data) > MaxDecodedImageBytes {
		return "", false
	}
	switch {
	case bytes.HasPrefix(data, pngSignature):
		return ".png", true
	case bytes.HasPrefix(data, jpegSignature):
		return ".jpg", true
	case len(data) >= 12 && string(data[:4]) == "RIFF" && string(data[8:12]) == "WEBP":
		return ".webp", true
	}
	return "", false
}

var (
	pngSignature  = []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}
	jpegSignature = []byte{0xFF, 0xD8, 0xFF}
)

// writeImageFile creates the file exclusively and writes the payload. A name
// collision retries with a fresh timestamp; it never overwrites.
func (t *ImageGenerationTool) writeImageFile(chatID int64, index int, ext string, data []byte) (string, error) {
	timestamp := t.now()
	for attempt := 0; attempt < maxFilenameAttempts; attempt++ {
		filePath := filepath.Join(t.imagesDir, imageFilename(chatID, timestamp, index, ext))
		file, err := os.OpenFile(filePath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
		if errors.Is(err, fs.ErrExist) {
			timestamp = t.now()
			continue
		}
		if err != nil {
			return "", fmt.Errorf("failed to create image file: %w", err)
		}
		_, writeErr := file.Write(data)
		closeErr := file.Close()
		if writeErr != nil {
			_ = os.Remove(filePath)
			return "", fmt.Errorf("failed to write image file: %w", writeErr)
		}
		if closeErr != nil {
			_ = os.Remove(filePath)
			return "", fmt.Errorf("failed to close image file: %w", closeErr)
		}
		return filePath, nil
	}
	return "", fmt.Errorf("could not create a unique image file after %d attempts", maxFilenameAttempts)
}

// imageFilename builds a chat-scoped name that distinguishes concurrent chats
// completing in the same nanosecond and images within one invocation.
func imageFilename(chatID int64, timestamp int64, index int, ext string) string {
	return fmt.Sprintf("img_%d_%d_%d%s", chatID, timestamp, index, ext)
}

// HasRequestScopedState returns false to indicate this tool is stateless and does not
// require per-request lifecycle management.
func (t *ImageGenerationTool) HasRequestScopedState() bool {
	return false
}
