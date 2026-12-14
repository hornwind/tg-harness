package imagegeneration

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testDashScopeConfig returns a DashScope provider configuration whose
// endpoint is the full generation URL.
func testDashScopeConfig(endpoint, apiKey string) config.ImageGenerationConfig {
	return config.ImageGenerationConfig{
		Enabled:  true,
		Type:     config.ImageGenerationTypeDashScope,
		Endpoint: endpoint,
		APIKey:   apiKey,
		Model:    "qwen-image-3.0",
	}
}

// dashScopeTestEndpoint returns the full generation URL for a fake server.
func dashScopeTestEndpoint(tsURL string) string {
	return fmt.Sprintf("%s/api/v1/services/aigc/multimodal-generation/generation", tsURL)
}

// newTLSDashScopeClient builds the adapter against a TLS fake server and
// trusts the server's test certificate through the server-provided client.
func newTLSDashScopeClient(t *testing.T, ts *httptest.Server, apiKey string) *dashScopeClient {
	t.Helper()
	return newDashScopeClient(testDashScopeConfig(dashScopeTestEndpoint(ts.URL), apiKey), ts.Client())
}

// dashScopeDataURI builds the Data URL form the provider returns for b64_json.
func dashScopeDataURI(text string) string {
	return fmt.Sprintf("data:image/png;base64,%s", base64Text(text))
}

// dashScopeSuccessBody builds a response with one choice per image, matching
// the documented "one element per generated image" shape.
func dashScopeSuccessBody(t *testing.T, requestID string, images ...string) string {
	t.Helper()
	type content struct {
		Image string `json:"image"`
	}
	type message struct {
		Content []content `json:"content"`
	}
	type choice struct {
		Message message `json:"message"`
	}
	body := struct {
		RequestID string `json:"request_id"`
		Output    struct {
			Choices []choice `json:"choices"`
		} `json:"output"`
	}{RequestID: requestID}
	for _, image := range images {
		body.Output.Choices = append(body.Output.Choices, choice{
			Message: message{Content: []content{{Image: image}}},
		})
	}
	encoded, err := json.Marshal(body)
	require.NoError(t, err)
	return string(encoded)
}

// dashScopeSingleChoiceBody builds a response with one choice and one content
// item per image, covering the alternate grouping.
func dashScopeSingleChoiceBody(t *testing.T, requestID string, images ...string) string {
	t.Helper()
	content := make([]map[string]string, 0, len(images))
	for _, image := range images {
		content = append(content, map[string]string{"image": image})
	}
	body := map[string]any{
		"request_id": requestID,
		"output": map[string]any{
			"choices": []any{
				map[string]any{"message": map[string]any{"content": content}},
			},
		},
	}
	encoded, err := json.Marshal(body)
	require.NoError(t, err)
	return string(encoded)
}

// writeDashScopeError writes the DashScope error envelope.
func writeDashScopeError(w http.ResponseWriter, status int, requestID, code, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = fmt.Fprintf(w, `{"request_id":%q,"code":%q,"message":%q}`, requestID, code, message)
}

// TestDashScopeGenerate_WireContract freezes the provider request shape and
// the decoded result.
func TestDashScopeGenerate_WireContract(t *testing.T) {
	type captured struct {
		method string
		path   string
		header http.Header
		body   map[string]any
	}
	requests := make(chan captured, 1)
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests <- captured{method: r.Method, path: r.URL.Path, header: r.Header.Clone(), body: readRequest(t, r)}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req-ds-wire", dashScopeDataURI("first"))))
	}))
	defer ts.Close()

	cfg := testDashScopeConfig(dashScopeTestEndpoint(ts.URL), "configured-key")
	cfg.PromptExtend = true
	client := newDashScopeClient(cfg, ts.Client())
	defer client.Close()

	result, err := client.Generate(context.Background(), GenerationRequest{
		Prompt:         "a lighthouse at dusk",
		NegativePrompt: "blurry",
		AspectRatio:    "16:9",
		Count:          2,
	})
	require.NoError(t, err)

	req := <-requests
	assert.Equal(t, http.MethodPost, req.method)
	assert.Equal(t, "/api/v1/services/aigc/multimodal-generation/generation", req.path)
	assert.Equal(t, "Bearer configured-key", req.header.Get("Authorization"))
	assert.Equal(t, "application/json", req.header.Get("Content-Type"))

	assert.Equal(t, "qwen-image-3.0", req.body["model"])
	input, ok := req.body["input"].(map[string]any)
	require.True(t, ok)
	messages, ok := input["messages"].([]any)
	require.True(t, ok)
	require.Len(t, messages, 1)
	message, ok := messages[0].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "user", message["role"])
	content, ok := message["content"].([]any)
	require.True(t, ok)
	require.Len(t, content, 1)
	text, ok := content[0].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "a lighthouse at dusk", text["text"])

	params, ok := req.body["parameters"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, true, params["prompt_extend"])
	assert.Equal(t, "blurry", params["negative_prompt"])
	assert.Equal(t, "1344*768", params["size"])
	assert.Equal(t, float64(2), params["n"])
	assert.Equal(t, "b64_json", params["response_format"])

	assert.Equal(t, [][]byte{[]byte("first")}, result.Images)
	assert.Equal(t, 1, result.ProviderImageCount)
	assert.Equal(t, "req-ds-wire", result.ProviderRequestID)
}

// TestDashScopeGenerate_PromptExtend pins that the configured value is always
// sent, including false.
func TestDashScopeGenerate_PromptExtend(t *testing.T) {
	requests := make(chan map[string]any, 1)
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests <- readRequest(t, r)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req", dashScopeDataURI("image"))))
	}))
	defer ts.Close()

	for _, value := range []bool{false, true} {
		t.Run(fmt.Sprintf("value=%t", value), func(t *testing.T) {
			cfg := testDashScopeConfig(dashScopeTestEndpoint(ts.URL), "test-key")
			cfg.PromptExtend = value
			client := newDashScopeClient(cfg, ts.Client())
			defer client.Close()

			_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
			require.NoError(t, err)

			params, ok := (<-requests)["parameters"].(map[string]any)
			require.True(t, ok)
			got, present := params["prompt_extend"]
			assert.True(t, present, "prompt_extend is always sent")
			assert.Equal(t, value, got)
		})
	}
}

// TestDashScopeGenerate_NegativePromptCapability pins the exact-match model
// rule and the non-empty requirement.
func TestDashScopeGenerate_NegativePromptCapability(t *testing.T) {
	requests := make(chan map[string]any, 1)
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests <- readRequest(t, r)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req", dashScopeDataURI("image"))))
	}))
	defer ts.Close()

	tests := []struct {
		name     string
		model    string
		negative string
		wantSent bool
	}{
		{name: "3.0 supports", model: "qwen-image-3.0", negative: "blurry", wantSent: true},
		{name: "3.0-pro supports", model: "qwen-image-3.0-pro", negative: "blurry", wantSent: true},
		{name: "2.1-pro hides", model: "qwen-image-2.1-pro", negative: "blurry", wantSent: false},
		{name: "2.1-turbo hides", model: "qwen-image-2.1-turbo", negative: "blurry", wantSent: false},
		{name: "unknown model keeps", model: "generic-image-model", negative: "blurry", wantSent: true},
		{name: "empty negative not sent", model: "qwen-image-3.0", negative: "", wantSent: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := testDashScopeConfig(dashScopeTestEndpoint(ts.URL), "test-key")
			cfg.Model = tt.model
			client := newDashScopeClient(cfg, ts.Client())
			defer client.Close()

			_, err := client.Generate(context.Background(), GenerationRequest{
				Prompt:         "p",
				NegativePrompt: tt.negative,
				Count:          1,
			})
			require.NoError(t, err)

			params, ok := (<-requests)["parameters"].(map[string]any)
			require.True(t, ok)
			negative, present := params["negative_prompt"]
			assert.Equal(t, tt.wantSent, present)
			if tt.wantSent {
				assert.Equal(t, tt.negative, negative)
			}
		})
	}
}

// TestDashScopeGenerate_AspectRatioSize pins the provider-specific size
// spelling and the omission for auto and empty selectors.
func TestDashScopeGenerate_AspectRatioSize(t *testing.T) {
	requests := make(chan map[string]any, 1)
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests <- readRequest(t, r)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req", dashScopeDataURI("image"))))
	}))
	defer ts.Close()

	client := newDashScopeClient(testDashScopeConfig(dashScopeTestEndpoint(ts.URL), "test-key"), ts.Client())
	defer client.Close()

	tests := []struct {
		ratio    string
		wantSize string
		wantSet  bool
	}{
		{ratio: "auto"},
		{ratio: ""},
		{ratio: "1:1", wantSize: "1024*1024", wantSet: true},
		{ratio: "4:3", wantSize: "1152*864", wantSet: true},
		{ratio: "3:2", wantSize: "1248*832", wantSet: true},
		{ratio: "16:9", wantSize: "1344*768", wantSet: true},
		{ratio: "21:9", wantSize: "1792*768", wantSet: true},
		{ratio: "4:5", wantSize: "896*1120", wantSet: true},
		{ratio: "9:16", wantSize: "768*1344", wantSet: true},
	}
	for _, tt := range tests {
		t.Run(tt.ratio, func(t *testing.T) {
			_, err := client.Generate(context.Background(), GenerationRequest{
				Prompt:      "p",
				AspectRatio: tt.ratio,
				Count:       1,
			})
			require.NoError(t, err)

			params, ok := (<-requests)["parameters"].(map[string]any)
			require.True(t, ok)
			size, present := params["size"]
			assert.Equal(t, tt.wantSet, present, "size presence for ratio %q", tt.ratio)
			if tt.wantSet {
				assert.Equal(t, tt.wantSize, size)
			}
		})
	}
}

// TestDashScopeGenerate_Count pins the zero-value default and explicit counts.
func TestDashScopeGenerate_Count(t *testing.T) {
	requests := make(chan map[string]any, 1)
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests <- readRequest(t, r)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req", dashScopeDataURI("image"))))
	}))
	defer ts.Close()

	client := newDashScopeClient(testDashScopeConfig(dashScopeTestEndpoint(ts.URL), "test-key"), ts.Client())
	defer client.Close()

	tests := []struct {
		name  string
		count int
		want  float64
	}{
		{name: "zero defaults", count: 0, want: 1},
		{name: "explicit", count: 2, want: 2},
		{name: "max", count: 4, want: 4},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: tt.count})
			require.NoError(t, err)

			params, ok := (<-requests)["parameters"].(map[string]any)
			require.True(t, ok)
			assert.Equal(t, tt.want, params["n"])
		})
	}
}

// TestDashScopeGenerate_MultipleImages covers both documented groupings.
func TestDashScopeGenerate_MultipleImages(t *testing.T) {
	t.Run("one choice per image", func(t *testing.T) {
		ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req-multi", dashScopeDataURI("first"), dashScopeDataURI("second"))))
		}))
		defer ts.Close()

		client := newTLSDashScopeClient(t, ts, "test-key")
		defer client.Close()

		result, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 2})
		require.NoError(t, err)
		assert.Equal(t, [][]byte{[]byte("first"), []byte("second")}, result.Images)
		assert.Equal(t, 2, result.ProviderImageCount)
		assert.Equal(t, "req-multi", result.ProviderRequestID)
	})

	t.Run("one choice with multiple content items", func(t *testing.T) {
		ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(dashScopeSingleChoiceBody(t, "req-grouped", dashScopeDataURI("first"), dashScopeDataURI("second"))))
		}))
		defer ts.Close()

		client := newTLSDashScopeClient(t, ts, "test-key")
		defer client.Close()

		result, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 2})
		require.NoError(t, err)
		assert.Equal(t, [][]byte{[]byte("first"), []byte("second")}, result.Images)
		assert.Equal(t, 2, result.ProviderImageCount)
		assert.Equal(t, "req-grouped", result.ProviderRequestID)
	})
}

// TestDashScopeGenerate_PerImageDefectsKeepValidImages verifies empty,
// malformed, and URL values are skipped individually while valid images
// survive, and provider URLs are never downloaded.
func TestDashScopeGenerate_PerImageDefectsKeepValidImages(t *testing.T) {
	var requests atomic.Int64
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req-defects",
			dashScopeDataURI("first"),
			"https://example.com/provider-url.png",
			"data:image/png;base64,%%%not-base64%%%",
			"data:image/png;base64,",
			dashScopeDataURI("second"),
		)))
	}))
	defer ts.Close()

	client := newTLSDashScopeClient(t, ts, "test-key")
	defer client.Close()

	result, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 5})
	require.NoError(t, err)
	assert.Equal(t, [][]byte{[]byte("first"), []byte("second")}, result.Images)
	assert.Equal(t, 5, result.ProviderImageCount)
	assert.Equal(t, int64(1), requests.Load(), "provider URLs must not be downloaded")
}

// TestDecodeDashScopeImages_RejectsOversizedPayload verifies the decoded-size
// cap rejects one image without discarding another.
func TestDecodeDashScopeImages_RejectsOversizedPayload(t *testing.T) {
	oversized := fmt.Sprintf(
		"data:image/png;base64,%s",
		strings.Repeat("A", base64.StdEncoding.EncodedLen(MaxDecodedImageBytes+1)),
	)
	valid := dashScopeDataURI("small")

	images := decodeDashScopeImages([]string{oversized, valid})

	require.Len(t, images, 1)
	assert.Equal(t, []byte("small"), images[0])
}

// TestDashScopeGenerate_NoImagesIsBilledUndelivered covers an empty provider
// result.
func TestDashScopeGenerate_NoImagesIsBilledUndelivered(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req-empty")))
	}))
	defer ts.Close()

	client := newTLSDashScopeClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeBilledUndelivered, providerErr.Outcome)
	assert.Equal(t, http.StatusOK, providerErr.StatusCode)
	assert.Equal(t, "req-empty", providerErr.RequestID)
	assert.Contains(t, providerErr.Message, "no images")
	assert.Contains(t, providerErr.Message, "billed")
}

// TestDashScopeGenerate_URLResponseIsBilledUndelivered verifies a model that
// ignores b64_json gets actionable guidance instead of a download.
func TestDashScopeGenerate_URLResponseIsBilledUndelivered(t *testing.T) {
	var requests atomic.Int64
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req-url", "https://example.com/provider.png")))
	}))
	defer ts.Close()

	client := newTLSDashScopeClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeBilledUndelivered, providerErr.Outcome)
	assert.Equal(t, http.StatusOK, providerErr.StatusCode)
	assert.Equal(t, "req-url", providerErr.RequestID)
	assert.Contains(t, providerErr.Message, "response_format=b64_json")
	assert.Contains(t, providerErr.Message, "qwen-image-3.0")
	assert.Contains(t, providerErr.Message, "qwen-image-2.1-turbo")
	assert.Equal(t, int64(1), requests.Load(), "the adapter must not download provider URLs")
}

// TestDashScopeGenerate_MalformedResponseIsBilledUndelivered covers a 2xx
// response whose body cannot be decoded.
func TestDashScopeGenerate_MalformedResponseIsBilledUndelivered(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"output": [`))
	}))
	defer ts.Close()

	client := newTLSDashScopeClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeBilledUndelivered, providerErr.Outcome)
	assert.Equal(t, http.StatusOK, providerErr.StatusCode)
	assert.Empty(t, providerErr.RequestID, "a fully unparseable body has no request ID")
	assert.Contains(t, providerErr.Message, "response was unusable")
	assert.Contains(t, providerErr.Message, "billed")
}

// TestDashScopeGenerate_PartialDecodePreservesRequestID verifies the provider
// request ID survives a type error later in the body.
func TestDashScopeGenerate_PartialDecodePreservesRequestID(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"request_id":"req-partial","output":{"choices":[{"message":{"content":[{"image":42}]}}]}}`))
	}))
	defer ts.Close()

	client := newTLSDashScopeClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeBilledUndelivered, providerErr.Outcome)
	assert.Equal(t, http.StatusOK, providerErr.StatusCode)
	assert.Equal(t, "req-partial", providerErr.RequestID)
	assert.Contains(t, providerErr.Message, "response was unusable")
}

// TestDashScopeGenerate_ErrorClassification pins the outcome classes, the
// preserved status and request ID, the code: message detail, and redaction.
func TestDashScopeGenerate_ErrorClassification(t *testing.T) {
	tests := []struct {
		status  int
		outcome ProviderOutcome
	}{
		{status: http.StatusBadRequest, outcome: OutcomeRejected},
		{status: http.StatusUnauthorized, outcome: OutcomeRejected},
		{status: http.StatusForbidden, outcome: OutcomeRejected},
		{status: http.StatusUnprocessableEntity, outcome: OutcomeRejected},
		{status: http.StatusTooManyRequests, outcome: OutcomeRateLimited},
		{status: http.StatusInternalServerError, outcome: OutcomeUnknown},
		{status: http.StatusServiceUnavailable, outcome: OutcomeUnknown},
	}
	for _, tt := range tests {
		t.Run(http.StatusText(tt.status), func(t *testing.T) {
			requestID := fmt.Sprintf("req-%d", tt.status)
			ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				writeDashScopeError(w, tt.status, requestID, "InvalidParameter", "provider rejected key super-secret-key")
			}))
			defer ts.Close()

			client := newTLSDashScopeClient(t, ts, "super-secret-key")
			defer client.Close()

			_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
			var providerErr *ProviderError
			require.True(t, errors.As(err, &providerErr))
			assert.Equal(t, tt.outcome, providerErr.Outcome)
			assert.Equal(t, tt.status, providerErr.StatusCode)
			assert.Equal(t, requestID, providerErr.RequestID)
			assert.Contains(t, providerErr.Message, "InvalidParameter: provider rejected key")
			assert.Contains(t, providerErr.Message, "[redacted]")
			assert.NotContains(t, providerErr.Message, "super-secret-key")
			if tt.status == http.StatusUnauthorized || tt.status == http.StatusForbidden {
				assert.Contains(t, providerErr.Message, "configured API key was refused")
			}
		})
	}
}

// TestDashScopeGenerate_ErrorBodyParseFailureUsesStatus verifies a non-JSON
// error body falls back to the status-based message.
func TestDashScopeGenerate_ErrorBodyParseFailureUsesStatus(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte("not json"))
	}))
	defer ts.Close()

	client := newTLSDashScopeClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeRejected, providerErr.Outcome)
	assert.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
	assert.Empty(t, providerErr.RequestID)
	assert.NotContains(t, providerErr.Message, "provider message")
}

// TestDashScopeGenerate_DetailIsCapped verifies the shared 200-rune detail cap.
func TestDashScopeGenerate_DetailIsCapped(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		writeDashScopeError(w, http.StatusBadRequest, "req-cap", "InvalidParameter", fmt.Sprintf("%sTAIL", strings.Repeat("a", 210)))
	}))
	defer ts.Close()

	client := newTLSDashScopeClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Contains(t, providerErr.Message, "...")
	assert.NotContains(t, providerErr.Message, "TAIL")
	assert.NotContains(t, providerErr.Message, strings.Repeat("a", 201))
}

// TestDashScopeGenerate_TimeoutIsUnknown verifies a deadline is reported as an
// unknown outcome rather than a promise that nothing was billed.
func TestDashScopeGenerate_TimeoutIsUnknown(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(200 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req-slow", dashScopeDataURI("image"))))
	}))
	defer ts.Close()

	client := newTLSDashScopeClient(t, ts, "test-key")
	defer client.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	_, err := client.Generate(ctx, GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeUnknown, providerErr.Outcome)
	assert.Contains(t, providerErr.Message, "timed out")
	assert.Contains(t, providerErr.Message, "outcome is unknown")
}

// TestDashScopeGenerate_NetworkFailureIsUnknown verifies an unreachable
// provider is classified as an unknown outcome with retry guidance.
func TestDashScopeGenerate_NetworkFailureIsUnknown(t *testing.T) {
	client := NewDashScopeClient(testDashScopeConfig(dashScopeTestEndpoint("https://127.0.0.1:1"), "test-key"))
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeUnknown, providerErr.Outcome)
	assert.Contains(t, providerErr.Message, "before a response was received")
	assert.Contains(t, providerErr.Message, "outcome is unknown")
}

// TestDashScopeGenerate_InvalidEndpointIsUnknown verifies a malformed URL
// fails when the request is built, with configuration guidance.
func TestDashScopeGenerate_InvalidEndpointIsUnknown(t *testing.T) {
	client := newDashScopeClient(testDashScopeConfig("https://[::1", "test-key"), http.DefaultClient)

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeUnknown, providerErr.Outcome)
	assert.Contains(t, providerErr.Message, "image_generation.endpoint")
}

// TestDashScopeGenerate_EmptyAPIKeySendsNoAuthorization covers the adapter's
// credential branch for a directly constructed empty-key client.
func TestDashScopeGenerate_EmptyAPIKeySendsNoAuthorization(t *testing.T) {
	headers := make(chan http.Header, 1)
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		headers <- r.Header.Clone()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(dashScopeSuccessBody(t, "req", dashScopeDataURI("image"))))
	}))
	defer ts.Close()

	client := newDashScopeClient(testDashScopeConfig(dashScopeTestEndpoint(ts.URL), ""), ts.Client())
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	require.NoError(t, err)
	assert.Empty(t, (<-headers).Get("Authorization"))
}

// TestNewDashScopeClient_OwnsTransportWithoutResponseHeaderTimeout pins the
// transport policy.
func TestNewDashScopeClient_OwnsTransportWithoutResponseHeaderTimeout(t *testing.T) {
	client, ok := NewDashScopeClient(testDashScopeConfig("https://api.example.com/api/v1", "test-key")).(*dashScopeClient)
	require.True(t, ok)
	defer client.Close()

	require.NotNil(t, client.httpClient)
	assert.NotSame(t, http.DefaultClient, client.httpClient, "the adapter must own its client")
	transport, ok := client.httpClient.Transport.(*http.Transport)
	require.True(t, ok, "the adapter must own a concrete transport")
	assert.Zero(t, transport.ResponseHeaderTimeout, "image generation must not cap the response-header wait")
	assert.Equal(t, DefaultGenerateTimeout, client.httpClient.Timeout, "the adapter must enforce the per-request deadline")
	assert.GreaterOrEqual(t, maxDashScopeResponseBytes, MaxImageCount*base64.StdEncoding.EncodedLen(MaxDecodedImageBytes), "the body cap must admit the largest legitimate response")
}

// TestDashScopeClose_ClosesIdleConnections verifies the adapter cleanup
// operation.
func TestDashScopeClose_ClosesIdleConnections(t *testing.T) {
	transport := &closeTrackingTransport{Transport: http.DefaultTransport.(*http.Transport).Clone()}
	client := newDashScopeClient(testDashScopeConfig("https://api.example.com/api/v1", "test-key"), &http.Client{Transport: transport})

	client.Close()

	assert.True(t, transport.closed.Load(), "Close must close the adapter-owned transport's idle connections")
}

// TestJoinDashScopeCodeMessage pins the detail composition rules.
func TestJoinDashScopeCodeMessage(t *testing.T) {
	tests := []struct {
		name    string
		code    string
		message string
		want    string
	}{
		{name: "both", code: "InvalidParameter", message: "bad size", want: "InvalidParameter: bad size"},
		{name: "code only", code: "InvalidParameter", want: "InvalidParameter"},
		{name: "message only", message: "bad size", want: "bad size"},
		{name: "neither"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, joinDashScopeCodeMessage(tt.code, tt.message))
		})
	}
}
