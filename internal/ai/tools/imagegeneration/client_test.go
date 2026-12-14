package imagegeneration

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/openai/openai-go/v4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testClientConfig returns a provider configuration aimed at endpoint.
func testClientConfig(endpoint, apiKey string) config.ImageGenerationConfig {
	return config.ImageGenerationConfig{
		Enabled:  true,
		Endpoint: endpoint,
		APIKey:   apiKey,
		Model:    "qwen-image-3.0",
	}
}

// newTLSClient builds the adapter against a TLS fake server and trusts the
// server's test certificate through the server-provided HTTP client.
func newTLSClient(t *testing.T, ts *httptest.Server, apiKey string) *ImageGenClient {
	t.Helper()
	return newClient(testClientConfig(fmt.Sprintf("%s/v1", ts.URL), apiKey), ts.Client())
}

// base64Text is a readable base64 payload for the fake provider responses.
func base64Text(text string) string {
	return base64.StdEncoding.EncodeToString([]byte(text))
}

// imagesBody builds an OpenAI-compatible image response with the payloads.
func imagesBody(payloads ...string) string {
	data := make([]map[string]string, 0, len(payloads))
	for _, payload := range payloads {
		data = append(data, map[string]string{"b64_json": payload})
	}
	body, err := json.Marshal(map[string]any{"data": data})
	if err != nil {
		panic(err)
	}
	return string(body)
}

// writeProviderError writes an OpenAI-compatible error response.
func writeProviderError(w http.ResponseWriter, status int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("x-request-id", "req_error_1")
	w.WriteHeader(status)
	_, _ = fmt.Fprintf(w, `{"error":{"message":%q,"type":"invalid_request_error"}}`, message)
}

// readRequest decodes the JSON request body captured by a fake server.
func readRequest(t *testing.T, r *http.Request) map[string]any {
	t.Helper()
	body, err := io.ReadAll(r.Body)
	require.NoError(t, err)
	var decoded map[string]any
	require.NoError(t, json.Unmarshal(body, &decoded))
	return decoded
}

// TestNewClient_OwnsTransportWithoutResponseHeaderTimeout pins the transport
// policy: the adapter owns its client, never the SDK default, and the
// transport imposes no response-header timeout.
func TestNewClient_OwnsTransportWithoutResponseHeaderTimeout(t *testing.T) {
	client := NewClient(testClientConfig("https://api.example.com/v1", "test-key"))
	defer client.Close()

	require.NotNil(t, client.httpClient)
	assert.NotSame(t, http.DefaultClient, client.httpClient, "the SDK default client must not be used")
	transport, ok := client.httpClient.Transport.(*http.Transport)
	require.True(t, ok, "the adapter must own a concrete transport")
	assert.Zero(t, transport.ResponseHeaderTimeout, "image generation must not cap the response-header wait")
}

type closeTrackingTransport struct {
	*http.Transport
	closed atomic.Bool
}

func (t *closeTrackingTransport) CloseIdleConnections() {
	t.closed.Store(true)
	t.Transport.CloseIdleConnections()
}

// TestClose_ClosesIdleConnections verifies the adapter cleanup operation.
func TestClose_ClosesIdleConnections(t *testing.T) {
	transport := &closeTrackingTransport{Transport: http.DefaultTransport.(*http.Transport).Clone()}
	client := newClient(testClientConfig("https://api.example.com/v1", "test-key"), &http.Client{Transport: transport})

	client.Close()

	assert.True(t, transport.closed.Load(), "Close must close the adapter-owned transport's idle connections")
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// TestGenerate_UsesAdapterOwnedHTTPClient proves provider requests go through
// the adapter-supplied client rather than a default one.
func TestGenerate_UsesAdapterOwnedHTTPClient(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(imagesBody(base64Text("image"))))
	}))
	defer ts.Close()

	var used atomic.Bool
	client := newClient(testClientConfig(fmt.Sprintf("%s/v1", ts.URL), ""), &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			used.Store(true)
			return http.DefaultTransport.RoundTrip(r)
		}),
	})

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	require.NoError(t, err)
	assert.True(t, used.Load(), "the request must use the adapter-owned HTTP client")
}

// TestGenerate_WireContract freezes the provider request shape. SDK field
// order is not a stable contract, so the decoded object is compared field by
// field; every field and value is pinned.
func TestGenerate_WireContract(t *testing.T) {
	// Ambient variables only affect the ambient client constructor, which
	// the adapter never calls; they must not appear on the wire.
	t.Setenv("OPENAI_API_KEY", "ambient-key")
	t.Setenv("OPENAI_BASE_URL", "https://ambient.example.com/v1")
	t.Setenv("OPENAI_ORG_ID", "org-ambient")
	t.Setenv("OPENAI_PROJECT_ID", "project-ambient")
	t.Setenv("OPENAI_CUSTOM_HEADERS", `{"X-Ambient-Header":"ambient"}`)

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
		w.Header().Set("x-request-id", "req_wire_1")
		_, _ = w.Write([]byte(imagesBody(base64Text("first"), base64Text("second"))))
	}))
	defer ts.Close()

	cfg := config.ImageGenerationConfig{
		Enabled:      true,
		Endpoint:     fmt.Sprintf("%s/v1", ts.URL),
		APIKey:       "configured-key",
		Model:        "qwen-image-3.0",
		PromptExtend: true,
	}
	client := newClient(cfg, ts.Client())
	defer client.Close()

	result, err := client.Generate(context.Background(), GenerationRequest{
		Prompt:         "a sunset over mountains",
		NegativePrompt: "blurry",
		AspectRatio:    "16:9",
		Count:          2,
	})
	require.NoError(t, err)

	req := <-requests
	assert.Equal(t, http.MethodPost, req.method)
	assert.Equal(t, "/v1/images/generations", req.path)
	assert.Equal(t, "Bearer configured-key", req.header.Get("Authorization"))
	assert.Empty(t, req.header.Get("OpenAI-Organization"), "no ambient organization header")
	assert.Empty(t, req.header.Get("OpenAI-Project"), "no ambient project header")
	assert.Empty(t, req.header.Get("X-Ambient-Header"), "no ambient custom header")
	assert.Equal(t, "1800", req.header.Get("X-Stainless-Timeout"), "the 30-minute request deadline is applied")

	want := map[string]any{
		"model":           "qwen-image-3.0",
		"prompt":          "a sunset over mountains",
		"n":               float64(2),
		"response_format": "b64_json",
		"size":            "1344x768",
		"prompt_extend":   true,
		"negative_prompt": "blurry",
	}
	assert.Equal(t, want, req.body)

	assert.Equal(t, [][]byte{[]byte("first"), []byte("second")}, result.Images)
	assert.Equal(t, 2, result.ProviderImageCount)
	assert.Equal(t, "req_wire_1", result.ProviderRequestID)
}

// TestGenerate_PromptExtendFalseIsSent pins that the configured false value
// is still sent: the provider default is the opposite of the configured
// default, so the field is always present.
func TestGenerate_PromptExtendFalseIsSent(t *testing.T) {
	requests := make(chan map[string]any, 1)
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests <- readRequest(t, r)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(imagesBody(base64Text("image"))))
	}))
	defer ts.Close()

	cfg := testClientConfig(fmt.Sprintf("%s/v1", ts.URL), "test-key")
	require.False(t, cfg.PromptExtend, "the fixture relies on the zero-value false")
	client := newClient(cfg, ts.Client())
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	require.NoError(t, err)

	value, present := (<-requests)["prompt_extend"]
	assert.True(t, present, "prompt_extend is always sent")
	assert.Equal(t, false, value)
}

// TestGenerate_AspectRatioSize pins the explicit size map and the omission
// for auto and empty selectors.
func TestGenerate_AspectRatioSize(t *testing.T) {
	tests := []struct {
		ratio    string
		wantSize string
		wantSet  bool
	}{
		{ratio: "auto"},
		{ratio: ""},
		{ratio: "1:1", wantSize: "1024x1024", wantSet: true},
		{ratio: "4:3", wantSize: "1152x864", wantSet: true},
		{ratio: "3:2", wantSize: "1248x832", wantSet: true},
		{ratio: "16:9", wantSize: "1344x768", wantSet: true},
		{ratio: "21:9", wantSize: "1792x768", wantSet: true},
		{ratio: "4:5", wantSize: "896x1120", wantSet: true},
		{ratio: "9:16", wantSize: "768x1344", wantSet: true},
	}
	for _, tt := range tests {
		t.Run(tt.ratio, func(t *testing.T) {
			requests := make(chan map[string]any, 1)
			ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests <- readRequest(t, r)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(imagesBody(base64Text("image"))))
			}))
			defer ts.Close()

			client := newTLSClient(t, ts, "test-key")
			defer client.Close()

			_, err := client.Generate(context.Background(), GenerationRequest{
				Prompt:      "p",
				AspectRatio: tt.ratio,
				Count:       1,
			})
			require.NoError(t, err)

			size, present := (<-requests)["size"]
			assert.Equal(t, tt.wantSet, present, "size presence for ratio %q", tt.ratio)
			if tt.wantSet {
				assert.Equal(t, tt.wantSize, size)
			}
		})
	}
}

// TestGenerate_NegativePromptCapability pins the exact-match model rule and
// the non-empty requirement.
func TestGenerate_NegativePromptCapability(t *testing.T) {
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
			requests := make(chan map[string]any, 1)
			ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests <- readRequest(t, r)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(imagesBody(base64Text("image"))))
			}))
			defer ts.Close()

			cfg := testClientConfig(fmt.Sprintf("%s/v1", ts.URL), "test-key")
			cfg.Model = tt.model
			client := newClient(cfg, ts.Client())
			defer client.Close()

			_, err := client.Generate(context.Background(), GenerationRequest{
				Prompt:         "p",
				NegativePrompt: tt.negative,
				Count:          1,
			})
			require.NoError(t, err)

			negative, present := (<-requests)["negative_prompt"]
			assert.Equal(t, tt.wantSent, present)
			if tt.wantSent {
				assert.Equal(t, tt.negative, negative)
			}
		})
	}
}

// TestGenerate_EmptyAPIKeySendsNoAuthorization covers the supported plain
// HTTP local case: an empty key is accepted and no ambient OPENAI_* variable
// supplies credentials or headers.
func TestGenerate_EmptyAPIKeySendsNoAuthorization(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "ambient-key")
	t.Setenv("OPENAI_BASE_URL", "https://ambient.example.com/v1")
	t.Setenv("OPENAI_ORG_ID", "org-ambient")
	t.Setenv("OPENAI_PROJECT_ID", "project-ambient")
	t.Setenv("OPENAI_CUSTOM_HEADERS", `{"X-Ambient-Header":"ambient"}`)

	headers := make(chan http.Header, 1)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		headers <- r.Header.Clone()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(imagesBody(base64Text("image"))))
	}))
	defer ts.Close()

	client := NewClient(testClientConfig(fmt.Sprintf("%s/v1", ts.URL), ""))
	defer client.Close()

	result, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	require.NoError(t, err)
	got := <-headers
	assert.Empty(t, got.Get("Authorization"), "an empty configured API key must produce no Authorization header")
	assert.Empty(t, got.Get("OpenAI-Organization"), "no ambient organization header")
	assert.Empty(t, got.Get("OpenAI-Project"), "no ambient project header")
	assert.Empty(t, got.Get("X-Ambient-Header"), "no ambient custom header")
	assert.Len(t, result.Images, 1)
}

// TestGenerate_HTTPWithAPIKeyIsRejectedBeforeDispatch verifies the SDK's
// credential-transport policy is not bypassed and is classified as unknown.
func TestGenerate_HTTPWithAPIKeyIsRejectedBeforeDispatch(t *testing.T) {
	var requests atomic.Int64
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(imagesBody(base64Text("image"))))
	}))
	defer ts.Close()

	client := NewClient(testClientConfig(fmt.Sprintf("%s/v1", ts.URL), "secret-key"))
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeUnknown, providerErr.Outcome)
	assert.Contains(t, providerErr.Message, "requires an HTTPS endpoint")
	assert.Equal(t, int64(0), requests.Load(), "the request must not reach the provider")
}

// TestGenerate_ZeroRetriesOnRateLimit pins that a retryable status yields
// exactly one request.
func TestGenerate_ZeroRetriesOnRateLimit(t *testing.T) {
	var requests atomic.Int64
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		writeProviderError(w, http.StatusTooManyRequests, "rate limited")
	}))
	defer ts.Close()

	client := newTLSClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeRateLimited, providerErr.Outcome)
	assert.Equal(t, http.StatusTooManyRequests, providerErr.StatusCode)
	assert.Equal(t, int64(1), requests.Load(), "no automatic retry may occur")
}

// TestGenerate_ErrorClassification pins the outcome classes, the preserved
// status and request ID, key scrubbing, and retry guidance.
func TestGenerate_ErrorClassification(t *testing.T) {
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
			ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				writeProviderError(w, tt.status, "provider rejected key super-secret-key")
			}))
			defer ts.Close()

			client := newTLSClient(t, ts, "super-secret-key")
			defer client.Close()

			_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
			var providerErr *ProviderError
			require.True(t, errors.As(err, &providerErr))
			assert.Equal(t, tt.outcome, providerErr.Outcome)
			assert.Equal(t, tt.status, providerErr.StatusCode)
			assert.Equal(t, "req_error_1", providerErr.RequestID)
			assert.Contains(t, providerErr.Message, "provider rejected key")
			assert.Contains(t, providerErr.Message, "[redacted]", "the configured API key must be scrubbed")
			assert.NotContains(t, providerErr.Message, "super-secret-key")
		})
	}
}

// TestGenerate_NetworkFailureIsUnknown verifies an unreachable provider is
// classified as an unknown outcome with retry guidance.
func TestGenerate_NetworkFailureIsUnknown(t *testing.T) {
	client := NewClient(testClientConfig("https://127.0.0.1:1/v1", "test-key"))
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeUnknown, providerErr.Outcome)
	assert.Contains(t, providerErr.Message, "outcome is unknown")
}

// TestGenerate_TimeoutIsUnknown verifies a deadline is reported as an unknown
// outcome rather than a promise that nothing was billed.
func TestGenerate_TimeoutIsUnknown(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(200 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(imagesBody(base64Text("image"))))
	}))
	defer ts.Close()

	client := newTLSClient(t, ts, "test-key")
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

// TestGenerate_NoImagesIsBilledUndelivered covers an empty provider result.
func TestGenerate_NoImagesIsBilledUndelivered(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("x-request-id", "req_empty_1")
		_, _ = w.Write([]byte(imagesBody()))
	}))
	defer ts.Close()

	client := newTLSClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeBilledUndelivered, providerErr.Outcome)
	assert.Equal(t, http.StatusOK, providerErr.StatusCode)
	assert.Equal(t, "req_empty_1", providerErr.RequestID)
	assert.Contains(t, providerErr.Message, "no images")
	assert.Contains(t, providerErr.Message, "billed")
}

// TestGenerate_UnusableResponseIsBilledUndelivered covers a provider that
// answered with a 2xx status but a body the adapter cannot use. The request
// may already be billed, and the message must not claim no response arrived.
func TestGenerate_UnusableResponseIsBilledUndelivered(t *testing.T) {
	tests := []struct {
		name        string
		contentType string
		body        string
	}{
		{name: "non-json body", contentType: "text/html", body: "<html>not an image response</html>"},
		{name: "malformed json body", contentType: "application/json", body: `{"data": [`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", tt.contentType)
				w.Header().Set("x-request-id", "req_unusable_1")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(tt.body))
			}))
			defer ts.Close()

			client := newTLSClient(t, ts, "test-key")
			defer client.Close()

			_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
			var providerErr *ProviderError
			require.True(t, errors.As(err, &providerErr))
			assert.Equal(t, OutcomeBilledUndelivered, providerErr.Outcome)
			assert.Equal(t, http.StatusOK, providerErr.StatusCode)
			assert.Equal(t, "req_unusable_1", providerErr.RequestID)
			assert.Contains(t, providerErr.Message, "response was unusable")
			assert.Contains(t, providerErr.Message, "billed")
			assert.NotContains(t, providerErr.Message, "before a response was received")
		})
	}
}

// TestGenerate_PerImageDefectsKeepValidImages verifies empty and malformed
// payloads are rejected individually while valid images survive in order.
func TestGenerate_PerImageDefectsKeepValidImages(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(imagesBody(
			base64Text("first"),
			"",
			"%%% not base64 %%%",
			base64Text("second"),
		)))
	}))
	defer ts.Close()

	client := newTLSClient(t, ts, "test-key")
	defer client.Close()

	result, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	require.NoError(t, err)
	assert.Equal(t, [][]byte{[]byte("first"), []byte("second")}, result.Images)
	assert.Equal(t, 4, result.ProviderImageCount)
}

// TestGenerate_AllImagesDefectiveIsBilledUndelivered covers the case where the
// provider returned elements but none is usable.
func TestGenerate_AllImagesDefectiveIsBilledUndelivered(t *testing.T) {
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(imagesBody("", "not-base64")))
	}))
	defer ts.Close()

	client := newTLSClient(t, ts, "test-key")
	defer client.Close()

	_, err := client.Generate(context.Background(), GenerationRequest{Prompt: "p", Count: 1})
	var providerErr *ProviderError
	require.True(t, errors.As(err, &providerErr))
	assert.Equal(t, OutcomeBilledUndelivered, providerErr.Outcome)
	assert.Contains(t, providerErr.Message, "none were usable")
}

// TestDecodeImages_RejectsOversizedPayload verifies the decoded-size cap
// rejects one image without discarding another.
func TestDecodeImages_RejectsOversizedPayload(t *testing.T) {
	oversized := strings.Repeat("A", base64.StdEncoding.EncodedLen(MaxDecodedImageBytes+1))
	valid := base64Text("small")

	images := decodeImages([]openai.Image{
		{B64JSON: oversized},
		{B64JSON: valid},
	})

	require.Len(t, images, 1)
	assert.Equal(t, []byte("small"), images[0])
}
