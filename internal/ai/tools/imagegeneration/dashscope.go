package imagegeneration

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/hornwind/tg-harness/pkg/config"
)

const (
	dashScopeResponseFormatB64JSON = "b64_json"
	dashScopeBase64Marker          = ";base64,"
	maxDashScopeErrorBodyBytes     = 64 << 10

	// maxDashScopeResponseBytes caps the 2xx body before JSON decoding: four
	// 32 MiB images in base64 are about 171 MiB, so 192 MiB leaves slack.
	maxDashScopeResponseBytes = 192 << 20
)

// dashScopeClient is the native DashScope transport. The tool depends on
// ImageGenClientInterface, so provider types stay inside this adapter.
type dashScopeClient struct {
	httpClient   *http.Client
	endpoint     string
	model        string
	apiKey       string
	promptExtend bool
}

// NewDashScopeClient builds the adapter from the nested provider
// configuration. The interface return keeps the unexported concrete type out
// of callers; the in-package test seam exposes it for tests.
func NewDashScopeClient(cfg config.ImageGenerationConfig) ImageGenClientInterface {
	// The adapter owns the transport: it must not impose a response-header
	// timeout, because image generation can wait a long time for headers.
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.ResponseHeaderTimeout = 0
	return newDashScopeClient(cfg, &http.Client{Transport: transport, Timeout: DefaultGenerateTimeout})
}

// newDashScopeClient is the test seam for supplying an adapter-owned HTTP
// client, for example one that trusts a test TLS certificate.
func newDashScopeClient(cfg config.ImageGenerationConfig, httpClient *http.Client) *dashScopeClient {
	return &dashScopeClient{
		httpClient:   httpClient,
		endpoint:     cfg.Endpoint,
		model:        cfg.Model,
		apiKey:       cfg.APIKey,
		promptExtend: cfg.PromptExtend,
	}
}

// Close closes idle connections held by the adapter-owned HTTP client.
func (c *dashScopeClient) Close() {
	c.httpClient.CloseIdleConnections()
}

type dashScopeRequest struct {
	Model      string              `json:"model"`
	Input      dashScopeInput      `json:"input"`
	Parameters dashScopeParameters `json:"parameters"`
}

type dashScopeInput struct {
	Messages []dashScopeMessage `json:"messages"`
}

type dashScopeMessage struct {
	Role    string             `json:"role"`
	Content []dashScopeContent `json:"content"`
}

type dashScopeContent struct {
	Text string `json:"text"`
}

type dashScopeParameters struct {
	NegativePrompt string `json:"negative_prompt,omitempty"`
	PromptExtend   bool   `json:"prompt_extend"`
	Size           string `json:"size,omitempty"`
	N              int    `json:"n"`
	ResponseFormat string `json:"response_format"`
}

type dashScopeResponse struct {
	RequestID string `json:"request_id"`
	Output    struct {
		Choices []dashScopeChoice `json:"choices"`
	} `json:"output"`
}

type dashScopeChoice struct {
	Message struct {
		Content []dashScopeImageContent `json:"content"`
	} `json:"message"`
}

type dashScopeImageContent struct {
	Image string `json:"image"`
}

type dashScopeError struct {
	RequestID string `json:"request_id"`
	Code      string `json:"code"`
	Message   string `json:"message"`
}

// Generate performs exactly one synchronous DashScope request and decodes the
// returned base64 Data URLs. It never retries and never follows provider URLs.
func (c *dashScopeClient) Generate(ctx context.Context, req GenerationRequest) (GenerationResult, error) {
	count := req.Count
	if count == 0 {
		count = DefaultImageCount
	}

	payload, err := json.Marshal(c.buildRequest(req, count))
	if err != nil {
		return GenerationResult{}, &ProviderError{
			Outcome: OutcomeUnknown,
			Message: fmt.Sprintf("image generation request could not be prepared: %v; check the prompt and retry", err),
		}
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(payload))
	if err != nil {
		return GenerationResult{}, &ProviderError{
			Outcome: OutcomeUnknown,
			Message: fmt.Sprintf("image generation request could not be built: %v; check image_generation.endpoint", err),
		}
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		httpReq.Header.Set("Authorization", fmt.Sprintf("Bearer %s", c.apiKey))
	}

	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return GenerationResult{}, c.networkError(err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return GenerationResult{}, c.httpError(resp)
	}

	var decoded dashScopeResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxDashScopeResponseBytes)).Decode(&decoded); err != nil {
		return GenerationResult{}, c.unusableResponseError(resp.StatusCode, decoded.RequestID)
	}

	result := GenerationResult{ProviderRequestID: decoded.RequestID}
	values := make([]string, 0, len(decoded.Output.Choices))
	for _, choice := range decoded.Output.Choices {
		for _, content := range choice.Message.Content {
			if content.Image != "" {
				values = append(values, content.Image)
			}
		}
	}
	result.ProviderImageCount = len(values)
	result.Images = decodeDashScopeImages(values)
	if len(result.Images) == 0 {
		return GenerationResult{}, c.undeliveredError(result, values, resp.StatusCode)
	}
	return result, nil
}

// buildRequest maps the request descriptor onto the DashScope wire request.
// The size is present only for explicit ratios; prompt_extend is always sent;
// negative_prompt is sent only when non-empty and supported by the model.
func (c *dashScopeClient) buildRequest(req GenerationRequest, count int) dashScopeRequest {
	params := dashScopeParameters{
		PromptExtend:   c.promptExtend,
		N:              count,
		ResponseFormat: dashScopeResponseFormatB64JSON,
	}
	if req.NegativePrompt != "" && supportsNegativePrompt(c.model) {
		params.NegativePrompt = req.NegativePrompt
	}
	if size, ok := sizeForAspectRatio(req.AspectRatio); ok {
		params.Size = strings.ReplaceAll(size, "x", "*")
	}
	return dashScopeRequest{
		Model: c.model,
		Input: dashScopeInput{Messages: []dashScopeMessage{{
			Role:    "user",
			Content: []dashScopeContent{{Text: req.Prompt}},
		}}},
		Parameters: params,
	}
}

// decodeDashScopeImages decodes every returned Data URL independently. A
// defective element is skipped so valid images survive; the caller decides
// whether the invocation delivered anything.
func decodeDashScopeImages(values []string) (images [][]byte) {
	for _, value := range values {
		if !strings.HasPrefix(value, "data:") {
			continue
		}
		_, encoded, ok := strings.Cut(value, dashScopeBase64Marker)
		if !ok {
			continue
		}
		// DecodedLen is an upper bound of the decoded size; reject before
		// allocating, then enforce the exact cap on the decoded bytes.
		if base64.StdEncoding.DecodedLen(len(encoded)) > MaxDecodedImageBytes+2 {
			continue
		}
		decoded, err := base64.StdEncoding.DecodeString(encoded)
		if err != nil || len(decoded) == 0 || len(decoded) > MaxDecodedImageBytes {
			continue
		}
		images = append(images, decoded)
	}
	return images
}

// unusableResponseError reports a 2xx response whose body could not be
// decoded. The provider may already have billed the request.
func (c *dashScopeClient) unusableResponseError(status int, requestID string) *ProviderError {
	return &ProviderError{
		Outcome:    OutcomeBilledUndelivered,
		StatusCode: status,
		RequestID:  requestID,
		Message:    providerFailureMessage(OutcomeBilledUndelivered, status, "", transportHints{}),
	}
}

// undeliveredError reports a provider response that yielded no usable image.
// The provider may already have billed the request, so the outcome warns
// against blind regeneration.
func (c *dashScopeClient) undeliveredError(result GenerationResult, values []string, status int) *ProviderError {
	message := fmt.Sprintf(
		"image generation provider returned %d image(s) but none were usable: the request may already be billed; check before regenerating",
		result.ProviderImageCount,
	)
	switch {
	case result.ProviderImageCount == 0:
		message = "image generation provider returned no images: the request may already be billed; check before regenerating"
	case allDashScopeURLs(values):
		message = fmt.Sprintf(
			"image generation provider returned image URLs instead of base64 data: the configured model %q may not support response_format=b64_json; use qwen-image-3.0, qwen-image-3.0-pro, qwen-image-2.1-pro, or qwen-image-2.1-turbo",
			c.model,
		)
	}
	return &ProviderError{
		Outcome:    OutcomeBilledUndelivered,
		StatusCode: status,
		RequestID:  result.ProviderRequestID,
		Message:    message,
	}
}

// allDashScopeURLs reports whether every returned image value is a provider
// URL rather than a Data URL.
func allDashScopeURLs(values []string) bool {
	if len(values) == 0 {
		return false
	}
	for _, value := range values {
		if !strings.HasPrefix(value, "http://") && !strings.HasPrefix(value, "https://") {
			return false
		}
	}
	return true
}

// httpError classifies a non-2xx provider response. Every 4xx except 429 is
// rejected; 429 is rate limited; everything else is an unknown outcome because
// the request may have been processed.
func (c *dashScopeClient) httpError(resp *http.Response) *ProviderError {
	body, _ := io.ReadAll(io.LimitReader(resp.Body, maxDashScopeErrorBodyBytes))
	var env dashScopeError
	_ = json.Unmarshal(body, &env)
	detail := sanitizeProviderDetail(c.apiKey, joinDashScopeCodeMessage(env.Code, env.Message))

	outcome := OutcomeUnknown
	switch {
	case resp.StatusCode == http.StatusTooManyRequests:
		outcome = OutcomeRateLimited
	case resp.StatusCode >= 400 && resp.StatusCode < 500:
		outcome = OutcomeRejected
	}
	return &ProviderError{
		Outcome:    outcome,
		StatusCode: resp.StatusCode,
		RequestID:  env.RequestID,
		Message:    providerFailureMessage(outcome, resp.StatusCode, detail, transportHints{}),
	}
}

// joinDashScopeCodeMessage combines the stable error code with the specific
// provider message when both are present.
func joinDashScopeCodeMessage(code, message string) string {
	switch {
	case code != "" && message != "":
		return fmt.Sprintf("%s: %s", code, message)
	case code != "":
		return code
	default:
		return message
	}
}

// networkError classifies a transport failure. The request may have reached
// the provider, so the outcome is unknown.
func (c *dashScopeClient) networkError(err error) *ProviderError {
	return &ProviderError{
		Outcome: OutcomeUnknown,
		Message: providerFailureMessage(
			OutcomeUnknown,
			0,
			sanitizeProviderDetail(c.apiKey, err.Error()),
			transportHints{timedOut: isTimeout(err)},
		),
	}
}
