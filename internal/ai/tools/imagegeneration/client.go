package imagegeneration

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	"github.com/openai/openai-go/v4/packages/param"
)

// GenerationRequest describes one provider image-generation request.
type GenerationRequest struct {
	Prompt         string
	NegativePrompt string
	AspectRatio    string // "" or "auto" omits the provider size field

	// Count is the requested image count. Zero selects DefaultImageCount;
	// negative values pass through to the provider request unchanged.
	Count int
}

// GenerationResult carries the decoded image payloads and provider metadata.
type GenerationResult struct {
	Images            [][]byte
	ProviderRequestID string

	// ProviderImageCount is the number of elements the provider returned,
	// including defective ones. It is not the number of usable images.
	ProviderImageCount int
}

// ImageGenClientInterface is the narrow boundary the tool depends on. The
// SDK stays inside the adapter; the tool never sees SDK types.
type ImageGenClientInterface interface {
	Generate(ctx context.Context, req GenerationRequest) (GenerationResult, error)
	Close()
}

// ImageGenClient is the production adapter around the official OpenAI SDK.
type ImageGenClient struct {
	service      openai.ImageService
	httpClient   *http.Client
	model        string
	apiKey       string
	promptExtend bool
}

// NewClient builds the adapter from the nested provider configuration. It
// constructs the image service with explicit options and makes no network
// call, so no ambient OPENAI_* variable can influence the client.
func NewClient(cfg config.ImageGenerationConfig) *ImageGenClient {
	// The adapter owns the transport: it must not impose a response-header
	// timeout, because image generation can wait a long time for headers.
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.ResponseHeaderTimeout = 0
	return newClient(cfg, &http.Client{Transport: transport})
}

// newClient is the test seam for supplying an adapter-owned HTTP client,
// for example one that trusts a test TLS certificate.
func newClient(cfg config.ImageGenerationConfig, httpClient *http.Client) *ImageGenClient {
	service := openai.NewImageService(
		option.WithBaseURL(cfg.Endpoint),
		option.WithAPIKey(cfg.APIKey),
		option.WithHTTPClient(httpClient),
		option.WithMaxRetries(0),
		option.WithRequestTimeout(DefaultGenerateTimeout),
	)
	return &ImageGenClient{
		service:      service,
		httpClient:   httpClient,
		model:        cfg.Model,
		apiKey:       cfg.APIKey,
		promptExtend: cfg.PromptExtend,
	}
}

// Close closes idle connections held by the adapter-owned HTTP client.
func (c *ImageGenClient) Close() {
	c.httpClient.CloseIdleConnections()
}

// Generate performs exactly one provider request and decodes the base64 image
// payloads. It never retries; every failure is translated into an actionable
// ProviderError classified by outcome.
func (c *ImageGenClient) Generate(ctx context.Context, req GenerationRequest) (GenerationResult, error) {
	var rawResp *http.Response
	res, err := c.service.Generate(ctx, c.buildRequest(req), option.WithResponseInto(&rawResp))
	if err != nil {
		return GenerationResult{}, c.providerError(err, rawResp)
	}

	result := GenerationResult{ProviderImageCount: len(res.Data)}
	if rawResp != nil {
		result.ProviderRequestID = rawResp.Header.Get("x-request-id")
	}

	images := decodeImages(res.Data)
	if len(images) == 0 {
		return GenerationResult{}, c.undeliveredError(result, rawResp)
	}
	result.Images = images
	return result, nil
}

// buildRequest maps the request descriptor onto the provider wire request.
// The size is present only for explicit ratios; prompt_extend is always sent;
// negative_prompt is sent only when non-empty and supported by the model.
func (c *ImageGenClient) buildRequest(req GenerationRequest) openai.ImageGenerateParams {
	count := int64(req.Count)
	if count == 0 {
		count = DefaultImageCount
	}
	body := openai.ImageGenerateParams{
		Prompt:         req.Prompt,
		Model:          c.model,
		N:              param.NewOpt(count),
		ResponseFormat: openai.ImageGenerateParamsResponseFormatB64JSON,
	}
	if size, ok := sizeForAspectRatio(req.AspectRatio); ok {
		body.Size = openai.ImageGenerateParamsSize(size)
	}
	extras := map[string]any{"prompt_extend": c.promptExtend}
	if req.NegativePrompt != "" && supportsNegativePrompt(c.model) {
		extras["negative_prompt"] = req.NegativePrompt
	}
	body.SetExtraFields(extras)
	return body
}

// decodeImages decodes every returned payload independently. A defective
// element is skipped so valid images survive; the caller decides whether the
// invocation delivered anything.
func decodeImages(items []openai.Image) (images [][]byte) {
	for _, item := range items {
		if item.B64JSON == "" {
			continue
		}
		// DecodedLen is an upper bound of the decoded size; reject before
		// allocating, then enforce the exact cap on the decoded bytes.
		if base64.StdEncoding.DecodedLen(len(item.B64JSON)) > MaxDecodedImageBytes+2 {
			continue
		}
		decoded, err := base64.StdEncoding.DecodeString(item.B64JSON)
		if err != nil || len(decoded) > MaxDecodedImageBytes {
			continue
		}
		images = append(images, decoded)
	}
	return images
}

// undeliveredError reports a provider response that yielded no usable image.
// The provider may already have billed the request, so the outcome warns
// against blind regeneration.
func (c *ImageGenClient) undeliveredError(result GenerationResult, rawResp *http.Response) *ProviderError {
	message := fmt.Sprintf(
		"image generation provider returned %d image(s) but none were usable: the request may already be billed; check before regenerating",
		result.ProviderImageCount,
	)
	if result.ProviderImageCount == 0 {
		message = "image generation provider returned no images: the request may already be billed; check before regenerating"
	}
	status := 0
	if rawResp != nil {
		status = rawResp.StatusCode
	}
	return &ProviderError{
		Outcome:    OutcomeBilledUndelivered,
		StatusCode: status,
		RequestID:  result.ProviderRequestID,
		Message:    message,
	}
}

// providerError classifies a failed provider call. Every 4xx except 429 is
// rejected, 429 is rate limited, and timeouts, network failures, transport
// rejections, and 5xx are unknown because the request may have been processed.
func (c *ImageGenClient) providerError(err error, rawResp *http.Response) *ProviderError {
	status := 0
	requestID := ""
	if apiErr, ok := errors.AsType[*openai.Error](err); ok {
		status = apiErr.StatusCode
		if apiErr.Response != nil {
			requestID = apiErr.Response.Header.Get("x-request-id")
		}
	}
	if rawResp != nil {
		if status == 0 {
			status = rawResp.StatusCode
		}
		if requestID == "" {
			requestID = rawResp.Header.Get("x-request-id")
		}
	}

	outcome := OutcomeUnknown
	switch {
	case status == http.StatusTooManyRequests:
		outcome = OutcomeRateLimited
	case status >= 400 && status < 500:
		outcome = OutcomeRejected
	case status >= 200 && status < 300:
		// The provider answered but the response body could not be read or
		// decoded; the request may already have been billed.
		outcome = OutcomeBilledUndelivered
	}

	return &ProviderError{
		Outcome:    outcome,
		StatusCode: status,
		RequestID:  requestID,
		Message:    c.failureMessage(outcome, status, err),
	}
}

// failureMessage builds a short, secret-free, actionable message with retry
// guidance that distinguishes a known rejection from an unknown outcome.
func (c *ImageGenClient) failureMessage(outcome ProviderOutcome, status int, err error) string {
	detail := sanitizeProviderDetail(c.apiKey, providerErrorText(err))
	// The SDK refuses to send credentials over plain HTTP unless its loopback
	// development option is enabled, which this adapter never sets.
	return providerFailureMessage(outcome, status, detail, transportHints{
		timedOut:     isTimeout(err),
		httpsRefusal: strings.Contains(err.Error(), "authenticated requests require HTTPS"),
	})
}

// transportHints carries transport-level signals that are not part of the
// provider outcome. The OpenAI SDK can refuse credentials over plain HTTP;
// the native adapter never produces that signal.
type transportHints struct {
	timedOut     bool
	httpsRefusal bool
}

// providerFailureMessage builds a provider failure message from an already
// classified outcome and sanitized detail.
func providerFailureMessage(outcome ProviderOutcome, status int, detail string, hints transportHints) string {
	switch outcome {
	case OutcomeRejected:
		if status == http.StatusUnauthorized || status == http.StatusForbidden {
			return fmt.Sprintf("image generation request was rejected by the provider (HTTP %d): the configured API key was refused; check the provider credentials%s", status, detail)
		}
		return fmt.Sprintf("image generation request was rejected by the provider (HTTP %d): the request was refused before generation; adjust the prompt, model, or settings and retry%s", status, detail)
	case OutcomeRateLimited:
		return fmt.Sprintf("image generation request was rate limited by the provider (HTTP 429): wait before retrying%s", detail)
	case OutcomeBilledUndelivered:
		return fmt.Sprintf("image generation provider answered (HTTP %d) but the response was unusable: the request may already be billed; check before regenerating", status)
	}
	if status >= 500 {
		return fmt.Sprintf("image generation provider failed (HTTP %d): the outcome is unknown and the request may still be processed or billed; check before retrying%s", status, detail)
	}
	if hints.timedOut {
		return fmt.Sprintf("image generation request timed out: the outcome is unknown and the request may still be processing or billed; check before retrying%s", detail)
	}
	if hints.httpsRefusal {
		return "image generation request was not sent: the provider SDK requires an HTTPS endpoint when an API key is configured. Use an https endpoint or leave api_key empty for a local provider"
	}
	if status != 0 {
		return fmt.Sprintf("image generation request failed after the provider answered (HTTP %d): the outcome is unknown and the request may still be processed or billed; check before retrying%s", status, detail)
	}
	return fmt.Sprintf("image generation request failed before a response was received: the outcome is unknown and the request may still be processed or billed; check before retrying%s", detail)
}

// sanitizeProviderDetail returns a capped, single-line provider message with
// the configured API key scrubbed, prefixed for use after a status clause.
// It never includes raw response bodies.
func sanitizeProviderDetail(apiKey, text string) string {
	text = strings.Join(strings.Fields(text), " ")
	if apiKey != "" {
		text = strings.ReplaceAll(text, apiKey, "[redacted]")
	}
	if runes := []rune(text); len(runes) > 200 {
		text = fmt.Sprintf("%s...", string(runes[:200]))
	}
	if text == "" {
		return ""
	}
	return fmt.Sprintf("; provider message: %s", text)
}

// providerErrorText extracts the provider's message when the SDK exposes one.
func providerErrorText(err error) string {
	if apiErr, ok := errors.AsType[*openai.Error](err); ok && apiErr.Message != "" {
		return apiErr.Message
	}
	return err.Error()
}

// timeoutError is implemented by transport errors that report a timeout.
type timeoutError interface {
	error
	Timeout() bool
}

// isTimeout reports whether the failure is a deadline or transport timeout.
func isTimeout(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	timeoutErr, ok := errors.AsType[timeoutError](err)
	return ok && timeoutErr.Timeout()
}
