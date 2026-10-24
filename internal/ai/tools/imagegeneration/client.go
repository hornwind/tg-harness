package imagegeneration

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// ImageGenClient is the HTTP client for interacting with the image generation API.
// It encapsulates the API endpoint, HTTP client configuration, and logger.
type ImageGenClient struct {
	apiEndpoint string
	httpClient  *http.Client
	log         *logging.Logger
}

// NewClient creates a new ImageGenClient instance with the specified API endpoint.
// The HTTP client is configured with a 10-minute timeout for image generation operations.
// The logger is initialized using the logging singleton.
//
// Parameters:
//   - apiEndpoint: The base URL of the image generation API service
//
// Returns:
//   - *ImageGenClient: A configured client instance ready for API operations
//
// Example:
//
//	client := imagegeneration.NewClient("http://localhost:5000")
//	defer client.Close()
func NewClient(apiEndpoint string) *ImageGenClient {
	return &ImageGenClient{
		apiEndpoint: apiEndpoint,
		httpClient: &http.Client{
			Timeout: DefaultGenerateTimeout,
		},
		log: logging.GetLogger(),
	}
}

// Close performs any necessary cleanup for the client.
// Currently a no-op but provided for interface compatibility and future extensibility.
func (c *ImageGenClient) Close() {
	// Close idle connections if needed in the future
	c.httpClient.CloseIdleConnections()
}

// GetEndpoint returns the API endpoint URL configured for this client.
func (c *ImageGenClient) GetEndpoint() string {
	return c.apiEndpoint
}

// GetHTTPClient returns the underlying HTTP client.
func (c *ImageGenClient) GetHTTPClient() *http.Client {
	return c.httpClient
}

// GetLogger returns the logger instance used by this client.
func (c *ImageGenClient) GetLogger() *logging.Logger {
	return c.log
}

// CheckHealth performs a health check on the image generation API service.
// It sends a GET request to the /health endpoint and validates the response.
//
// The method enforces a 5-second timeout to prevent blocking on unresponsive services.
// Network failures return ErrNetworkFailure, non-200 status codes return ErrAPIUnhealthy.
//
// Parameters:
//   - ctx: Context for cancellation and timeout control
//
// Returns:
//   - bool: true if the service is healthy (status "ok"), false otherwise
//   - error: ErrNetworkFailure on connection errors, ErrAPIUnhealthy on non-200 responses,
//     or JSON decoding errors
//
// Example:
//
//	ctx := context.Background()
//	healthy, err := client.CheckHealth(ctx)
//	if err != nil {
//	    log.Printf("Health check failed: %v", err)
//	    return
//	}
func (c *ImageGenClient) CheckHealth(ctx context.Context) (bool, error) {
	// Create a context with timeout for the health check
	timeoutCtx, cancel := context.WithTimeout(ctx, DefaultHealthTimeout)
	defer cancel()

	// Create the health check request
	healthURL := c.apiEndpoint + "/health"
	req, err := http.NewRequestWithContext(timeoutCtx, http.MethodGet, healthURL, nil)
	if err != nil {
		c.log.WithError(err).Error("Failed to create health check request")
		return false, fmt.Errorf("failed to create health check request: %w", ErrNetworkFailure)
	}

	// Execute the request
	resp, err := c.httpClient.Do(req)
	if err != nil {
		c.log.WithError(err).Error("Health check network request failed")
		return false, fmt.Errorf("health check request failed: %w", ErrNetworkFailure)
	}
	defer func() { _ = resp.Body.Close() }()

	// Validate HTTP status code
	if resp.StatusCode != http.StatusOK {
		c.log.WithInt("status_code", resp.StatusCode).Error("Health check returned non-200 status")
		return false, ErrAPIUnhealthy
	}

	// Decode JSON response
	var healthResp struct {
		Status string `json:"status"`
		Model  string `json:"model"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&healthResp); err != nil {
		c.log.WithError(err).Error("Failed to decode health check response")
		return false, fmt.Errorf("failed to decode health response: %w", err)
	}

	// Check if status is "ok"
	if healthResp.Status != "ok" {
		c.log.WithString("status", healthResp.Status).Warn("Health check status not ok")
		return false, ErrAPIUnhealthy
	}

	// Log successful health check
	c.log.WithString("status", healthResp.Status).WithString("model", healthResp.Model).Info("Health check passed")
	return true, nil
}

// Generate generates an image based on the provided prompt and aspect ratio.
// It sends a POST request to the /generate endpoint and returns the binary image data.
//
// The method enforces a 10-minute timeout to accommodate long-running image generation operations.
// Network failures return ErrNetworkFailure, non-200 status codes return descriptive errors,
// and invalid content-type returns an error with expected vs actual content-type.
//
// Parameters:
//   - ctx: Context for cancellation and timeout control
//   - prompt: The text prompt describing the image to generate
//   - aspectRatio: The aspect ratio for the generated image (e.g., "1:1", "16:9")
//
// Returns:
//   - []byte: Binary PNG image data on success
//   - error: ErrNetworkFailure on connection errors, descriptive error on validation failures,
//     or context cancellation/timeout errors
//
// Example:
//
//	ctx := context.Background()
//	imageData, err := client.Generate(ctx, "a sunset over mountains", "16:9")
//	if err != nil {
//	    log.Printf("Image generation failed: %v", err)
//	    return
//	}
//	// Save imageData to file or use in response
func (c *ImageGenClient) Generate(ctx context.Context, prompt, aspectRatio, negativePrompt string) ([]byte, error) {
	// Log the generation request
	c.log.WithString("prompt", prompt).WithString("aspect_ratio", aspectRatio).Info("Initiating image generation request")

	// Create a context with timeout for the generation
	timeoutCtx, cancel := context.WithTimeout(ctx, DefaultGenerateTimeout)
	defer cancel()

	// Create request body with prompt and aspect_ratio
	reqBody := map[string]string{
		"prompt":       prompt,
		"aspect_ratio": aspectRatio,
	}
	if negativePrompt != "" {
		reqBody["negative_prompt"] = negativePrompt
	}

	// Marshal request body to JSON
	jsonBody, err := json.Marshal(reqBody)
	if err != nil {
		c.log.WithError(err).Error("Failed to marshal request body")
		return nil, fmt.Errorf("failed to marshal request body: %w", err)
	}

	// Create the generate request
	generateURL := c.apiEndpoint + "/generate"
	req, err := http.NewRequestWithContext(timeoutCtx, http.MethodPost, generateURL, bytes.NewReader(jsonBody))
	if err != nil {
		c.log.WithError(err).Error("Failed to create generate request")
		return nil, fmt.Errorf("failed to create generate request: %w", ErrNetworkFailure)
	}

	// Set Content-Type header
	req.Header.Set("Content-Type", "application/json")

	// Execute the request
	resp, err := c.httpClient.Do(req)
	if err != nil {
		c.log.WithError(err).Error("Generate network request failed")
		return nil, fmt.Errorf("generate request failed: %w", ErrNetworkFailure)
	}
	defer func() { _ = resp.Body.Close() }()

	// Validate HTTP status code
	if resp.StatusCode != http.StatusOK {
		c.log.WithInt("status_code", resp.StatusCode).Error("Generate returned non-200 status")
		return nil, fmt.Errorf("image generation failed with status code %d", resp.StatusCode)
	}

	// Verify Content-Type header
	contentType := resp.Header.Get("Content-Type")
	if contentType != "image/png" {
		c.log.WithString("content_type", contentType).Error("Generate returned invalid content-type")
		return nil, fmt.Errorf("expected content-type 'image/png', got '%s'", contentType)
	}

	// Read and return binary image data
	imageData, err := io.ReadAll(resp.Body)
	if err != nil {
		c.log.WithError(err).Error("Failed to read image data")
		return nil, fmt.Errorf("failed to read image data: %w", err)
	}

	// Log successful generation
	c.log.WithInt("image_size_bytes", len(imageData)).Info("Image generation completed successfully")

	return imageData, nil
}
