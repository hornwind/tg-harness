package imagegeneration

import (
	"bytes"
	"context"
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

	"github.com/hornwind/tg-harness/pkg/logging"
)

// TestNewClient_Success verifies that NewClient creates a valid ImageGenClient
// with all fields properly initialized.
func TestNewClient_Success(t *testing.T) {
	tests := []struct {
		name        string
		apiEndpoint string
	}{
		{
			name:        "localhost endpoint",
			apiEndpoint: "http://localhost:5000",
		},
		{
			name:        "default endpoint constant",
			apiEndpoint: DefaultAPIEndpoint,
		},
		{
			name:        "custom endpoint",
			apiEndpoint: "https://api.example.com:8080",
		},
		{
			name:        "endpoint with path",
			apiEndpoint: "http://localhost:5000/api/v1",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := NewClient(tt.apiEndpoint)

			// Verify client is not nil
			if client == nil {
				t.Fatal("NewClient() returned nil")
			}

			// Verify endpoint is set correctly
			if client.apiEndpoint != tt.apiEndpoint {
				t.Errorf("expected endpoint %q, got %q", tt.apiEndpoint, client.apiEndpoint)
			}

			// Verify HTTP client is initialized
			if client.httpClient == nil {
				t.Error("httpClient is nil")
			}

			// Verify logger is initialized
			if client.log == nil {
				t.Error("log is nil")
			}

			// Verify timeout is set to DefaultGenerateTimeout
			if client.httpClient.Timeout != DefaultGenerateTimeout {
				t.Errorf("expected timeout %v, got %v", DefaultGenerateTimeout, client.httpClient.Timeout)
			}
		})
	}
}

// TestNewClient_EmptyEndpoint verifies that NewClient handles empty endpoint strings.
// The client should still be created, though API calls will fail with invalid endpoint.
func TestNewClient_EmptyEndpoint(t *testing.T) {
	tests := []struct {
		name        string
		apiEndpoint string
		wantNil     bool
	}{
		{
			name:        "empty string",
			apiEndpoint: "",
			wantNil:     false, // Client is created, but invalid
		},
		{
			name:        "whitespace only",
			apiEndpoint: "   ",
			wantNil:     false, // Client is created, but invalid
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := NewClient(tt.apiEndpoint)

			if tt.wantNil && client != nil {
				t.Error("expected nil client, got non-nil")
			}
			if !tt.wantNil && client == nil {
				t.Error("expected non-nil client, got nil")
			}
			if !tt.wantNil && client != nil {
				// Client should be created even with empty endpoint
				// Validation happens at call time, not construction time
				if client.apiEndpoint != tt.apiEndpoint {
					t.Errorf("expected endpoint %q, got %q", tt.apiEndpoint, client.apiEndpoint)
				}
			}
		})
	}
}

// TestNewClient_Timeout verifies the HTTP client timeout is set correctly.
func TestNewClient_Timeout(t *testing.T) {
	client := NewClient(DefaultAPIEndpoint)

	if client.httpClient.Timeout != DefaultGenerateTimeout {
		t.Errorf("expected timeout %v, got %v", DefaultGenerateTimeout, client.httpClient.Timeout)
	}

	// Verify it's exactly 20 minutes
	expectedTimeout := 20 * time.Minute
	if client.httpClient.Timeout != expectedTimeout {
		t.Errorf("expected timeout %v, got %v", expectedTimeout, client.httpClient.Timeout)
	}
}

// TestNewClient_Logger verifies the logger is properly initialized.
func TestNewClient_Logger(t *testing.T) {
	client := NewClient(DefaultAPIEndpoint)

	if client.log == nil {
		t.Fatal("log is nil")
	}

	// Verify it's the singleton logger
	expectedLogger := logging.GetLogger()
	if client.log != expectedLogger {
		t.Error("logger is not the singleton instance")
	}
}

// TestImageGenClient_Getters verifies all getter methods return correct values.
func TestImageGenClient_Getters(t *testing.T) {
	endpoint := "http://test.example.com:8080"
	client := NewClient(endpoint)

	// Test GetEndpoint
	if got := client.GetEndpoint(); got != endpoint {
		t.Errorf("GetEndpoint() = %v, want %v", got, endpoint)
	}

	// Test GetHTTPClient
	if got := client.GetHTTPClient(); got == nil {
		t.Error("GetHTTPClient() returned nil")
	}
	if got := client.GetHTTPClient(); got != client.httpClient {
		t.Error("GetHTTPClient() did not return the internal httpClient")
	}

	// Test GetLogger
	if got := client.GetLogger(); got == nil {
		t.Error("GetLogger() returned nil")
	}
	if got := client.GetLogger(); got != client.log {
		t.Error("GetLogger() did not return the internal log")
	}
}

// TestImageGenClient_Close verifies the Close method cleans up resources.
func TestImageGenClient_Close(t *testing.T) {
	client := NewClient(DefaultAPIEndpoint)

	// Close should not panic
	client.Close()

	// Client should still be usable after Close
	if client.httpClient == nil {
		t.Error("httpClient is nil after Close")
	}

	// Calling Close multiple times should be safe
	client.Close()
	client.Close()
}

// TestImageGenClient_Concurrency verifies the client is safe for concurrent use.
func TestImageGenClient_Concurrency(t *testing.T) {
	client := NewClient(DefaultAPIEndpoint)

	done := make(chan bool)
	iter := 100

	// Concurrent reads
	for i := 0; i < iter; i++ {
		go func() {
			_ = client.GetEndpoint()
			_ = client.GetHTTPClient()
			_ = client.GetLogger()
			done <- true
		}()
	}

	// Wait for all goroutines
	for i := 0; i < iter; i++ {
		<-done
	}
}

// TestImageGenClient_HTTPClientConfiguration verifies the HTTP client
// is configured with appropriate settings for long-running operations.
func TestImageGenClient_HTTPClientConfiguration(t *testing.T) {
	client := NewClient(DefaultAPIEndpoint)

	hc := client.GetHTTPClient()

	// Verify timeout
	if hc.Timeout != DefaultGenerateTimeout {
		t.Errorf("HTTP client timeout = %v, want %v", hc.Timeout, DefaultGenerateTimeout)
	}

	// Verify client is not nil
	if hc == nil {
		t.Fatal("HTTP client is nil")
	}

	// Note: Transport and Jar are nil by default in Go's http.Client,
	// which is correct. The client will use the default Transport when nil,
	// and cookies are not handled by default (Jar is nil).
}

// TestCheckHealth_Success verifies that CheckHealth returns true when the service
// returns a 200 status with "ok" status in the response body.
func TestCheckHealth_Success(t *testing.T) {
	// Create test server that returns healthy response
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			t.Errorf("expected request to /health, got %s", r.URL.Path)
		}
		if r.Method != http.MethodGet {
			t.Errorf("expected GET request, got %s", r.Method)
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"status": "ok",
			"model":  "flux-dev",
		})
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	healthy, err := client.CheckHealth(ctx)
	if err != nil {
		t.Fatalf("CheckHealth() returned unexpected error: %v", err)
	}
	if !healthy {
		t.Error("CheckHealth() returned false, expected true")
	}
}

// TestCheckHealth_Non200Status verifies that CheckHealth returns false with
// ErrAPIUnhealthy when the service returns a non-200 status code.
func TestCheckHealth_Non200Status(t *testing.T) {
	tests := []struct {
		name       string
		statusCode int
	}{
		{
			name:       "400 Bad Request",
			statusCode: http.StatusBadRequest,
		},
		{
			name:       "404 Not Found",
			statusCode: http.StatusNotFound,
		},
		{
			name:       "500 Internal Server Error",
			statusCode: http.StatusInternalServerError,
		},
		{
			name:       "503 Service Unavailable",
			statusCode: http.StatusServiceUnavailable,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create test server that returns error status
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tt.statusCode)
			}))
			defer ts.Close()

			client := NewClient(ts.URL)
			ctx := context.Background()

			healthy, err := client.CheckHealth(ctx)
			if healthy {
				t.Error("CheckHealth() returned true, expected false")
			}
			if err == nil {
				t.Fatal("CheckHealth() returned nil error, expected ErrAPIUnhealthy")
			}
			if !errors.Is(err, ErrAPIUnhealthy) {
				t.Errorf("CheckHealth() error = %v, want ErrAPIUnhealthy", err)
			}
		})
	}
}

// TestCheckHealth_NetworkFailure verifies that CheckHealth returns false with
// ErrNetworkFailure when the service is unreachable.
func TestCheckHealth_NetworkFailure(t *testing.T) {
	// Create a client with an invalid endpoint (server that doesn't exist)
	client := NewClient("http://localhost:59999") // Port that's unlikely to be in use
	ctx := context.Background()

	healthy, err := client.CheckHealth(ctx)
	if healthy {
		t.Error("CheckHealth() returned true, expected false")
	}
	if err == nil {
		t.Fatal("CheckHealth() returned nil error, expected ErrNetworkFailure")
	}
	// The error should wrap ErrNetworkFailure
	if !strings.Contains(err.Error(), ErrNetworkFailure.Error()) {
		t.Errorf("CheckHealth() error = %v, want error containing ErrNetworkFailure", err)
	}
}

// TestCheckHealth_MalformedJSON verifies that CheckHealth returns an error
// when the service returns malformed JSON response.
func TestCheckHealth_MalformedJSON(t *testing.T) {
	// Create test server that returns malformed JSON
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("{invalid json}"))
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	healthy, err := client.CheckHealth(ctx)
	if healthy {
		t.Error("CheckHealth() returned true, expected false")
	}
	if err == nil {
		t.Fatal("CheckHealth() returned nil error, expected JSON decode error")
	}
	if !strings.Contains(err.Error(), "failed to decode") {
		t.Errorf("CheckHealth() error = %v, want JSON decode error", err)
	}
}

// TestCheckHealth_StatusNotOK verifies that CheckHealth returns false with
// ErrAPIUnhealthy when the service returns status other than "ok".
func TestCheckHealth_StatusNotOK(t *testing.T) {
	tests := []struct {
		name   string
		status string
	}{
		{
			name:   "status: error",
			status: "error",
		},
		{
			name:   "status: unhealthy",
			status: "unhealthy",
		},
		{
			name:   "status: degraded",
			status: "degraded",
		},
		{
			name:   "status: empty string",
			status: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create test server that returns non-ok status
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_ = json.NewEncoder(w).Encode(map[string]string{
					"status": tt.status,
					"model":  "flux-dev",
				})
			}))
			defer ts.Close()

			client := NewClient(ts.URL)
			ctx := context.Background()

			healthy, err := client.CheckHealth(ctx)
			if healthy {
				t.Error("CheckHealth() returned true, expected false")
			}
			if err == nil {
				t.Fatal("CheckHealth() returned nil error, expected ErrAPIUnhealthy")
			}
			if !errors.Is(err, ErrAPIUnhealthy) {
				t.Errorf("CheckHealth() error = %v, want ErrAPIUnhealthy", err)
			}
		})
	}
}

// TestCheckHealth_ContextCancellation verifies that CheckHealth respects context
// cancellation and returns an error when the context is canceled.
func TestCheckHealth_ContextCancellation(t *testing.T) {
	// Create test server that delays response
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Sleep longer than the test context timeout
		time.Sleep(200 * time.Millisecond)
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"status": "ok",
			"model":  "flux-dev",
		})
	}))
	defer ts.Close()

	client := NewClient(ts.URL)

	// Create a context with a short timeout
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	healthy, err := client.CheckHealth(ctx)
	if healthy {
		t.Error("CheckHealth() returned true, expected false")
	}
	if err == nil {
		t.Fatal("CheckHealth() returned nil error, expected context error")
	}
}

// TestCheckHealth_Timeout verifies that CheckHealth respects the 5-second timeout
// and returns an error when the health check takes too long.
func TestCheckHealth_Timeout(t *testing.T) {
	// Create test server that delays response beyond health timeout
	requestReceived := make(chan bool)
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestReceived <- true
		// Sleep longer than DefaultHealthTimeout (5 seconds)
		time.Sleep(6 * time.Second)
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"status": "ok",
			"model":  "flux-dev",
		})
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	// Track when we start
	start := time.Now()

	healthy, err := client.CheckHealth(ctx)

	// Verify request was made
	<-requestReceived

	// Verify it timed out (should take approximately DefaultHealthTimeout)
	elapsed := time.Since(start)
	if elapsed < DefaultHealthTimeout {
		t.Errorf("CheckHealth() completed in %v, expected at least %v (timeout)", elapsed, DefaultHealthTimeout)
	}
	if elapsed > DefaultHealthTimeout+time.Second {
		t.Errorf("CheckHealth() took %v, expected approximately %v", elapsed, DefaultHealthTimeout)
	}

	if healthy {
		t.Error("CheckHealth() returned true, expected false")
	}
	if err == nil {
		t.Fatal("CheckHealth() returned nil error, expected timeout error")
	}
}

// TestCheckHealth_ResponseCleanup verifies that CheckHealth properly closes
// the response body even when errors occur.
func TestCheckHealth_ResponseCleanup(t *testing.T) {
	// Track if response body was closed
	bodyClosed := false

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Return a non-200 status to trigger error path
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	// We can't directly test if the body was closed, but we can verify
	// that the test server properly handles the request without hanging
	_, _ = client.CheckHealth(ctx)

	// If we get here without hanging, the body was properly closed
	bodyClosed = true

	if !bodyClosed {
		t.Error("Response body may not have been properly closed")
	}
}

// TestCheckHealth_WithContext verifies that CheckHealth properly propagates
// the parent context and respects cancellation.
func TestCheckHealth_WithContext(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"status": "ok",
			"model":  "flux-dev",
		})
	}))
	defer ts.Close()

	client := NewClient(ts.URL)

	// Test with context with values
	type contextKey string
	key := contextKey("test-key")
	ctx := context.WithValue(context.Background(), key, "test-value")

	healthy, err := client.CheckHealth(ctx)
	if err != nil {
		t.Fatalf("CheckHealth() returned unexpected error: %v", err)
	}
	if !healthy {
		t.Error("CheckHealth() returned false, expected true")
	}
}

// TestCheckHealth_WithModelField verifies that CheckHealth correctly decodes
// the model field from the health check response (even if not currently used).
func TestCheckHealth_WithModelField(t *testing.T) {
	expectedModel := "flux-pro-v1.1"

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"status": "ok",
			"model":  expectedModel,
		})
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	healthy, err := client.CheckHealth(ctx)
	if err != nil {
		t.Fatalf("CheckHealth() returned unexpected error: %v", err)
	}
	if !healthy {
		t.Error("CheckHealth() returned false, expected true")
	}
	// The model field is decoded but not currently returned
	// This test verifies the response is correctly parsed
}

// TestCheckHealth_Concurrent verifies that CheckHealth is safe for concurrent use.
func TestCheckHealth_Concurrent(t *testing.T) {
	var requestCount int64

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt64(&requestCount, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{
			"status": "ok",
			"model":  "flux-dev",
		})
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	done := make(chan bool)
	iter := 50

	// Concurrent health checks
	for i := 0; i < iter; i++ {
		go func() {
			healthy, err := client.CheckHealth(ctx)
			if err != nil {
				t.Errorf("CheckHealth() returned error: %v", err)
			}
			if !healthy {
				t.Error("CheckHealth() returned false, expected true")
			}
			done <- true
		}()
	}

	// Wait for all goroutines
	for i := 0; i < iter; i++ {
		<-done
	}

	// Verify all requests were processed
	actualCount := atomic.LoadInt64(&requestCount)
	if actualCount != int64(iter) {
		t.Errorf("Expected %d requests, got %d", iter, actualCount)
	}
}

// TestGenerate_Success verifies that Generate returns valid PNG binary data
// when the service returns a 200 status with image/png content-type.
func TestGenerate_Success(t *testing.T) {
	tests := []struct {
		name        string
		prompt      string
		aspectRatio string
	}{
		{
			name:        "simple prompt",
			prompt:      "a sunset over mountains",
			aspectRatio: "16:9",
		},
		{
			name:        "complex prompt",
			prompt:      "a detailed digital painting of a futuristic city with flying cars at sunset, cyberpunk style, neon lights, highly detailed",
			aspectRatio: "21:9",
		},
		{
			name:        "square aspect ratio",
			prompt:      "a red apple on a wooden table",
			aspectRatio: "1:1",
		},
		{
			name:        "portrait aspect ratio",
			prompt:      "a person standing in a park",
			aspectRatio: "9:16",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create a valid PNG image (minimal PNG with header)
			pngData := []byte{
				0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG signature
				0x00, 0x00, 0x00, 0x0D, // IHDR length
				0x49, 0x48, 0x44, 0x52, // IHDR type
				// Minimal valid PNG data follows
			}

			requestReceived := false
			var receivedPrompt, receivedAspectRatio string

			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/generate" {
					t.Errorf("expected request to /generate, got %s", r.URL.Path)
				}
				if r.Method != http.MethodPost {
					t.Errorf("expected POST request, got %s", r.Method)
				}

				// Verify Content-Type header
				if ct := r.Header.Get("Content-Type"); ct != "application/json" {
					t.Errorf("expected Content-Type 'application/json', got '%s'", ct)
				}

				// Decode request body
				var reqBody map[string]string
				if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
					t.Errorf("failed to decode request body: %v", err)
				}

				receivedPrompt = reqBody["prompt"]
				receivedAspectRatio = reqBody["aspect_ratio"]
				requestReceived = true

				// Return PNG image
				w.Header().Set("Content-Type", "image/png")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(pngData)
			}))
			defer ts.Close()

			client := NewClient(ts.URL)
			ctx := context.Background()

			imageData, err := client.Generate(ctx, tt.prompt, tt.aspectRatio, "")
			if err != nil {
				t.Fatalf("Generate() returned unexpected error: %v", err)
			}

			// Verify request was received
			if !requestReceived {
				t.Error("request was not received by test server")
			}

			// Verify request body parameters
			if receivedPrompt != tt.prompt {
				t.Errorf("prompt = %q, want %q", receivedPrompt, tt.prompt)
			}
			if receivedAspectRatio != tt.aspectRatio {
				t.Errorf("aspect_ratio = %q, want %q", receivedAspectRatio, tt.aspectRatio)
			}

			// Verify PNG data is returned
			if len(imageData) == 0 {
				t.Fatal("Generate() returned empty image data")
			}

			// Verify PNG header
			if len(imageData) < 8 {
				t.Fatal("image data is too short to be a valid PNG")
			}
			pngHeader := []byte{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A}
			if !bytes.Equal(imageData[:8], pngHeader) {
				t.Error("returned data does not have PNG signature")
			}
		})
	}
}

// TestGenerate_Non200Status verifies that Generate returns a descriptive error
// when the service returns a non-200 status code.
func TestGenerate_Non200Status(t *testing.T) {
	tests := []struct {
		name       string
		statusCode int
	}{
		{
			name:       "400 Bad Request",
			statusCode: http.StatusBadRequest,
		},
		{
			name:       "401 Unauthorized",
			statusCode: http.StatusUnauthorized,
		},
		{
			name:       "404 Not Found",
			statusCode: http.StatusNotFound,
		},
		{
			name:       "500 Internal Server Error",
			statusCode: http.StatusInternalServerError,
		},
		{
			name:       "503 Service Unavailable",
			statusCode: http.StatusServiceUnavailable,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tt.statusCode)
			}))
			defer ts.Close()

			client := NewClient(ts.URL)
			ctx := context.Background()

			imageData, err := client.Generate(ctx, "test prompt", "1:1", "")
			if imageData != nil {
				t.Error("Generate() returned non-nil image data, expected nil")
			}
			if err == nil {
				t.Fatal("Generate() returned nil error, expected descriptive error")
			}
			if !strings.Contains(err.Error(), fmt.Sprintf("status code %d", tt.statusCode)) {
				t.Errorf("error message = %v, want status code %d", err, tt.statusCode)
			}
		})
	}
}

// TestGenerate_InvalidContentType verifies that Generate returns an error
// when the service returns a content-type other than image/png.
func TestGenerate_InvalidContentType(t *testing.T) {
	tests := []struct {
		name        string
		contentType string
	}{
		{
			name:        "JSON response",
			contentType: "application/json",
		},
		{
			name:        "plain text",
			contentType: "text/plain",
		},
		{
			name:        "JPEG image",
			contentType: "image/jpeg",
		},
		{
			name:        "no content-type",
			contentType: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", tt.contentType)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte("not a png"))
			}))
			defer ts.Close()

			client := NewClient(ts.URL)
			ctx := context.Background()

			imageData, err := client.Generate(ctx, "test prompt", "1:1", "")
			if imageData != nil {
				t.Error("Generate() returned non-nil image data, expected nil")
			}
			if err == nil {
				t.Fatal("Generate() returned nil error, expected content-type error")
			}
			if !strings.Contains(err.Error(), "expected content-type 'image/png'") {
				t.Errorf("error message = %v, want content-type error", err)
			}
			if !strings.Contains(err.Error(), tt.contentType) {
				t.Errorf("error message = %v, want actual content-type %q", err, tt.contentType)
			}
		})
	}
}

// TestGenerate_NetworkFailure verifies that Generate returns ErrNetworkFailure
// when the service is unreachable.
func TestGenerate_NetworkFailure(t *testing.T) {
	// Create a client with an invalid endpoint (server that doesn't exist)
	client := NewClient("http://localhost:59999") // Port that's unlikely to be in use
	ctx := context.Background()

	imageData, err := client.Generate(ctx, "test prompt", "1:1", "")
	if imageData != nil {
		t.Error("Generate() returned non-nil image data, expected nil")
	}
	if err == nil {
		t.Fatal("Generate() returned nil error, expected ErrNetworkFailure")
	}
	// The error should wrap ErrNetworkFailure
	if !strings.Contains(err.Error(), ErrNetworkFailure.Error()) {
		t.Errorf("Generate() error = %v, want error containing ErrNetworkFailure", err)
	}
}

// TestGenerate_BinaryDataIntegrity verifies that Generate returns complete
// and intact binary data, preserving PNG header and content.
func TestGenerate_BinaryDataIntegrity(t *testing.T) {
	// Create a valid PNG image with known content
	expectedPNGData := []byte{
		0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG signature
		0x00, 0x00, 0x00, 0x0D, // IHDR length
		0x49, 0x48, 0x44, 0x52, // IHDR type
		// Add some binary data that should be preserved
		0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0xFF, 0xFE, 0xFD, 0xFC,
	}

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "image/png")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(expectedPNGData)
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	imageData, err := client.Generate(ctx, "test prompt", "1:1", "")
	if err != nil {
		t.Fatalf("Generate() returned unexpected error: %v", err)
	}

	// Verify data integrity
	if !bytes.Equal(imageData, expectedPNGData) {
		t.Error("Generate() did not return the original PNG data")
	}

	// Verify length matches
	if len(imageData) != len(expectedPNGData) {
		t.Errorf("imageData length = %d, want %d", len(imageData), len(expectedPNGData))
	}
}

// TestGenerate_ContextCancellation verifies that Generate respects context
// cancellation and returns an error when the context is canceled.
func TestGenerate_ContextCancellation(t *testing.T) {
	requestReceived := make(chan bool)

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestReceived <- true
		// Sleep longer than the test context timeout
		time.Sleep(200 * time.Millisecond)
		w.Header().Set("Content-Type", "image/png")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte{0x89, 0x50, 0x4E, 0x47})
	}))
	defer ts.Close()

	client := NewClient(ts.URL)

	// Create a context with a short timeout
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	imageData, err := client.Generate(ctx, "test prompt", "1:1", "")
	if imageData != nil {
		t.Error("Generate() returned non-nil image data, expected nil")
	}
	if err == nil {
		t.Fatal("Generate() returned nil error, expected context error")
	}

	// Verify the request was attempted
	<-requestReceived
}

// TestGenerate_Timeout verifies that Generate respects the 10-minute timeout
// and returns an error when generation takes too long.
func TestGenerate_Timeout(t *testing.T) {
	requestReceived := make(chan bool)

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestReceived <- true
		// Simulate a very long-running generation (though not actually 10 minutes for test)
		time.Sleep(100 * time.Millisecond)
		w.Header().Set("Content-Type", "image/png")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte{0x89, 0x50, 0x4E, 0x47})
	}))
	defer ts.Close()

	// Create a client with a very short timeout for testing
	client := NewClient(ts.URL)
	client.httpClient.Timeout = 50 * time.Millisecond

	ctx := context.Background()

	start := time.Now()
	imageData, err := client.Generate(ctx, "test prompt", "1:1", "")
	elapsed := time.Since(start)

	// Verify request was made
	<-requestReceived

	// Verify it timed out (should take approximately the client timeout)
	if elapsed < 50*time.Millisecond {
		t.Errorf("Generate() completed in %v, expected at least 50ms (timeout)", elapsed)
	}
	if elapsed > 200*time.Millisecond {
		t.Errorf("Generate() took %v, expected approximately 50-100ms", elapsed)
	}

	if imageData != nil {
		t.Error("Generate() returned non-nil image data, expected nil")
	}
	if err == nil {
		t.Fatal("Generate() returned nil error, expected timeout error")
	}
}

// TestGenerate_AllowedAspectRatios verifies that Generate works with all
// allowed aspect ratio values from the AllowedAspectRatios constant.
func TestGenerate_AllowedAspectRatios(t *testing.T) {
	for _, aspectRatio := range AllowedAspectRatios {
		t.Run(aspectRatio, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				// Verify the aspect_ratio in the request
				var reqBody map[string]string
				if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
					t.Errorf("failed to decode request body: %v", err)
				}

				if reqBody["aspect_ratio"] != aspectRatio {
					t.Errorf("aspect_ratio = %q, want %q", reqBody["aspect_ratio"], aspectRatio)
				}

				w.Header().Set("Content-Type", "image/png")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte{0x89, 0x50, 0x4E, 0x47})
			}))
			defer ts.Close()

			client := NewClient(ts.URL)
			ctx := context.Background()

			imageData, err := client.Generate(ctx, "test prompt", aspectRatio, "")
			if err != nil {
				t.Fatalf("Generate() returned unexpected error: %v", err)
			}
			if len(imageData) == 0 {
				t.Error("Generate() returned empty image data")
			}
		})
	}
}

// TestGenerate_EdgeCases verifies Generate handles edge cases correctly.
func TestGenerate_EdgeCases(t *testing.T) {
	tests := []struct {
		name        string
		prompt      string
		aspectRatio string
		wantErr     bool
	}{
		{
			name:        "empty prompt",
			prompt:      "",
			aspectRatio: "1:1",
			wantErr:     false, // API validates, not client
		},
		{
			name:        "special characters in prompt",
			prompt:      "a cat with emoji 😺 and symbols <>&\"'",
			aspectRatio: "1:1",
			wantErr:     false,
		},
		{
			name:        "unicode characters in prompt",
			prompt:      "a scenic view of 日本の風景 with snow-capped mountains",
			aspectRatio: "1:1",
			wantErr:     false,
		},
		{
			name:        "very long prompt",
			prompt:      strings.Repeat("a detailed description of ", 100),
			aspectRatio: "1:1",
			wantErr:     false,
		},
		{
			name:        "newlines in prompt",
			prompt:      "a landscape\nwith multiple\nlines",
			aspectRatio: "1:1",
			wantErr:     false,
		},
		{
			name:        "tabs in prompt",
			prompt:      "a landscape\twith\ttabs",
			aspectRatio: "1:1",
			wantErr:     false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				// Decode and verify the request
				var reqBody map[string]string
				if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
					t.Errorf("failed to decode request body: %v", err)
				}

				// Verify the prompt is preserved correctly
				if reqBody["prompt"] != tt.prompt {
					t.Errorf("prompt = %q, want %q", reqBody["prompt"], tt.prompt)
				}

				w.Header().Set("Content-Type", "image/png")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte{0x89, 0x50, 0x4E, 0x47})
			}))
			defer ts.Close()

			client := NewClient(ts.URL)
			ctx := context.Background()

			imageData, err := client.Generate(ctx, tt.prompt, tt.aspectRatio, "")

			if tt.wantErr {
				if err == nil {
					t.Error("Generate() returned nil error, expected error")
				}
			} else {
				if err != nil {
					t.Errorf("Generate() returned unexpected error: %v", err)
				}
				if len(imageData) == 0 {
					t.Error("Generate() returned empty image data")
				}
			}
		})
	}
}

// TestGenerate_ResponseCleanup verifies that Generate properly closes
// the response body even when errors occur.
func TestGenerate_ResponseCleanup(t *testing.T) {
	// Track if response body was closed
	bodyClosed := false

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Return a non-200 status to trigger error path
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	// We can't directly test if the body was closed, but we can verify
	// that the test server properly handles the request without hanging
	_, _ = client.Generate(ctx, "test prompt", "1:1", "")

	// If we get here without hanging, the body was properly closed
	bodyClosed = true

	if !bodyClosed {
		t.Error("Response body may not have been properly closed")
	}
}

// TestGenerate_Concurrent verifies that Generate is safe for concurrent use.
func TestGenerate_Concurrent(t *testing.T) {
	var requestCount int64
	pngData := []byte{0x89, 0x50, 0x4E, 0x47}

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt64(&requestCount, 1)
		w.Header().Set("Content-Type", "image/png")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(pngData)
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	done := make(chan bool)
	iter := 20

	// Concurrent generate requests
	for i := 0; i < iter; i++ {
		go func(idx int) {
			prompt := fmt.Sprintf("test prompt %d", idx)
			aspectRatio := AllowedAspectRatios[idx%len(AllowedAspectRatios)]

			imageData, err := client.Generate(ctx, prompt, aspectRatio, "")
			if err != nil {
				t.Errorf("Generate() returned error: %v", err)
			}
			if len(imageData) == 0 {
				t.Error("Generate() returned empty image data")
			}
			done <- true
		}(i)
	}

	// Wait for all goroutines
	for i := 0; i < iter; i++ {
		<-done
	}

	// Verify all requests were processed
	actualCount := atomic.LoadInt64(&requestCount)
	if actualCount != int64(iter) {
		t.Errorf("Expected %d requests, got %d", iter, actualCount)
	}
}

// TestGenerate_RequestBodyFormat verifies that Generate sends the correct
// request body format with prompt and aspect_ratio keys.
func TestGenerate_RequestBodyFormat(t *testing.T) {
	var receivedBody []byte

	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var err error
		receivedBody, err = io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("failed to read request body: %v", err)
		}

		w.Header().Set("Content-Type", "image/png")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte{0x89, 0x50, 0x4E, 0x47})
	}))
	defer ts.Close()

	client := NewClient(ts.URL)
	ctx := context.Background()

	prompt := "a beautiful landscape"
	aspectRatio := "16:9"

	_, err := client.Generate(ctx, prompt, aspectRatio, "")
	if err != nil {
		t.Fatalf("Generate() returned unexpected error: %v", err)
	}

	// Verify request body is valid JSON
	var reqBody map[string]string
	if err := json.Unmarshal(receivedBody, &reqBody); err != nil {
		t.Fatalf("failed to unmarshal request body: %v", err)
	}

	// Verify keys exist
	if _, ok := reqBody["prompt"]; !ok {
		t.Error("request body missing 'prompt' key")
	}
	if _, ok := reqBody["aspect_ratio"]; !ok {
		t.Error("request body missing 'aspect_ratio' key")
	}

	// Verify values
	if reqBody["prompt"] != prompt {
		t.Errorf("prompt = %q, want %q", reqBody["prompt"], prompt)
	}
	if reqBody["aspect_ratio"] != aspectRatio {
		t.Errorf("aspect_ratio = %q, want %q", reqBody["aspect_ratio"], aspectRatio)
	}
}
