package core

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
)

const (
	// DefaultHTTPClientTimeout is the default timeout for HTTP health check requests
	DefaultHTTPClientTimeout = 10 * time.Second

	// DefaultHealthCheckInterval is the default interval between periodic health checks
	DefaultHealthCheckInterval = 30 * time.Second

	// DefaultShutdownTimeout is the maximum time to wait for graceful shutdown
	DefaultShutdownTimeout = 5 * time.Second
)

var (
	// Global health checker instance
	globalHealthChecker *HealthChecker

	// once ensures singleton initialization is thread-safe
	once sync.Once
)

// HealthChecker manages periodic health checks for AI backends
// It runs as a singleton service that monitors backend availability

// TODO (future subtasks): Implement performHealthChecks() for actual health check logic
type HealthChecker struct {
	registry      *BackendRegistry // Reference to global backend registry
	httpClient    *http.Client     // HTTP client for health check requests
	ctx           atomic.Value     // Stores context.Context for atomic access
	cancel        atomic.Value     // Stores context.CancelFunc for atomic access
	mu            sync.RWMutex     // Protects running state
	running       bool             // Current running status
	checkInterval time.Duration    // Interval between health checks
	stopChan      atomic.Value     // Stores chan struct{} for atomic access
	wg            sync.WaitGroup   // Waits for goroutine exit
}

// GetHealthChecker returns the singleton HealthChecker instance
// It uses sync.Once to ensure thread-safe lazy initialization.
// The HealthChecker is created with default settings on first call.
func GetHealthChecker() *HealthChecker {
	once.Do(func() {
		ctx, cancel := context.WithCancel(context.Background())
		stopCh := make(chan struct{})

		globalHealthChecker = &HealthChecker{
			registry:      GetBackendRegistry(),
			httpClient:    &http.Client{Timeout: DefaultHTTPClientTimeout},
			running:       false,
			checkInterval: DefaultHealthCheckInterval,
		}
		// Initialize atomic values
		globalHealthChecker.ctx.Store(ctx)
		globalHealthChecker.cancel.Store(cancel)
		globalHealthChecker.stopChan.Store(stopCh)
		log.Info("global health checker singleton created")
	})
	return globalHealthChecker
}

// IsRunning returns the current running status of the health checker (thread-safe)
func (hc *HealthChecker) IsRunning() bool {
	hc.mu.RLock()
	defer hc.mu.RUnlock()
	return hc.running
}

// GetCheckInterval returns the configured check interval
func (hc *HealthChecker) GetCheckInterval() time.Duration {
	hc.mu.RLock()
	defer hc.mu.RUnlock()
	return hc.checkInterval
}

// GetRegistry returns the backend registry reference
func (hc *HealthChecker) GetRegistry() *BackendRegistry {
	return hc.registry
}

// GetHTTPClient returns the HTTP client used for health checks
func (hc *HealthChecker) GetHTTPClient() *http.Client {
	return hc.httpClient
}

// GetContext returns the context associated with the health checker
func (hc *HealthChecker) GetContext() context.Context {
	return hc.ctx.Load().(context.Context)
}

// HealthCheckConfigValue holds the parsed health check configuration values
type HealthCheckConfigValue struct {
	Enabled  bool
	Interval time.Duration
}

// GetConfig reads health check configuration from the global config.
//
// This method retrieves the health check configuration from config.GetConfig()
// and returns the parsed values. If the configuration is not initialized or
// the health check config is nil, it returns default values.
//
// Returns:
//   - HealthCheckConfigValue containing enabled status and interval duration
//   - error if interval parsing fails
func (hc *HealthChecker) GetConfig() (HealthCheckConfigValue, error) {
	cfg := config.GetConfig()
	if cfg == nil {
		// Config not initialized, return defaults
		log.Debug("config not initialized, using default health check values")
		return HealthCheckConfigValue{
			Enabled:  false,
			Interval: 60 * time.Second,
		}, nil
	}

	// Read health check configuration from config
	hcConfig := cfg.HealthCheck

	// Parse interval with default of 60 seconds
	interval, err := hcConfig.GetInterval()
	if err != nil {
		log.WithError(err).Warn("failed to parse health check interval, using default")
		interval = 60 * time.Second
	}

	return HealthCheckConfigValue{
		Enabled:  hcConfig.Enabled,
		Interval: interval,
	}, nil
}

// IsEnabled reads the health check configuration and returns if health checks are enabled.
//
// This is a convenience method that only returns the enabled status from
// the configuration. Returns false if config is not initialized.
func (hc *HealthChecker) IsEnabled() bool {
	cfg := config.GetConfig()
	if cfg == nil {
		return false
	}
	return cfg.HealthCheck.Enabled
}

// StartWithConfig starts the health checker using configuration from the global config.
//
// This method reads the health check configuration from config.GetConfig() and
// starts the health checker with the configured interval. If health checks are
// disabled in the config, it returns nil without starting.
//
// Returns an error if:
//   - The health checker is already running
//   - Configuration parsing fails
func (hc *HealthChecker) StartWithConfig() error {
	cfgVal, err := hc.GetConfig()
	if err != nil {
		return fmt.Errorf("failed to get health check config: %w", err)
	}

	if !cfgVal.Enabled {
		log.Info("health checks are disabled in configuration, not starting")
		return nil
	}

	return hc.Start(cfgVal.Interval)
}

// Start begins the periodic health checking goroutine.
//
// The health checker runs a single goroutine that performs health checks on all
// registered backends at the specified interval. The goroutine can be stopped
// by calling Stop() or by canceling the context.
//
// Parameters:
//   - checkInterval: Duration between health check cycles
//
// Returns an error if the health checker is already running.
//
// Thread-safe: Uses mutex lock to ensure only one goroutine is active.
func (hc *HealthChecker) Start(checkInterval time.Duration) error {
	hc.mu.Lock()
	defer hc.mu.Unlock()

	// Check if already running
	if hc.running {
		log.Warn("health checker is already running")
		return fmt.Errorf("health checker is already running")
	}

	// Update the check interval
	hc.checkInterval = checkInterval

	// Create new context and stopChan for this goroutine
	ctx, cancel := context.WithCancel(context.Background())
	stopCh := make(chan struct{})
	hc.ctx.Store(ctx)
	hc.cancel.Store(cancel)
	hc.stopChan.Store(stopCh)

	// Set running flag
	hc.running = true

	// Add to waitgroup before starting goroutine
	hc.wg.Add(1)

	// Start the health check goroutine
	go hc.run()

	log.Infof("health checker started with interval %v", checkInterval)
	return nil
}

// run is the main health check loop executed by the goroutine.
//
// It uses a ticker to trigger periodic health checks and supports graceful
// shutdown through context cancellation or stopChan signaling.
//
// This pattern follows the consumer.go implementation (lines 123-177).
func (hc *HealthChecker) run() {
	defer hc.wg.Done()

	// Load context and stopChan atomically
	ctx := hc.ctx.Load().(context.Context)
	stopCh := hc.stopChan.Load().(chan struct{})

	// Create ticker for periodic health checks
	ticker := time.NewTicker(hc.checkInterval)
	defer ticker.Stop()

	log.Debugf("health check goroutine started with ticker interval %v", hc.checkInterval)

	for {
		select {
		case <-ticker.C:
			// Perform health checks on all registered backends
			hc.performHealthChecks()

		case <-ctx.Done():
			log.Debugf("health checker context canceled, stopping goroutine")
			return

		case <-stopCh:
			log.Debugf("health checker received stop signal, stopping goroutine")
			return
		}
	}
}

// performHealthChecks executes health checks on all registered backends.
//
// This method is called on each ticker cycle. It iterates through all
// registered backends and performs HTTP health checks on each one.
// Failed health checks are logged but don't stop the checking of other backends.
func (hc *HealthChecker) performHealthChecks() {
	backends := hc.registry.ListBackends()
	if len(backends) == 0 {
		log.Debug("no backends registered for health check")
		return
	}

	log.Debugf("performing health checks on %d backends: %v", len(backends), backends)

	for _, name := range backends {
		if name == "default" {
			// Skip default backend
			continue
		}
		if err := hc.checkBackend(name); err != nil {
			// Log the error but continue checking other backends
			log.WithError(err).WithString("backend", name).
				Warn("health check failed for backend")
		}
	}
}

// Stop gracefully shuts down the health checker goroutine.
//
// This method signals the goroutine to stop via context cancellation and
// stopChan, then waits for the goroutine to exit with a timeout. It
// ensures clean shutdown and proper resource cleanup.
//
// Returns an error if:
//   - The health checker is not running
//   - Shutdown times out (goroutine doesn't exit within DefaultShutdownTimeout)
//
// Thread-safe: Uses mutex lock to ensure safe concurrent access.
func (hc *HealthChecker) Stop() error {
	hc.mu.Lock()

	// Check if running
	if !hc.running {
		hc.mu.Unlock()
		log.Warn("health checker is not running")
		return fmt.Errorf("health checker is not running")
	}

	// Load cancel function and stopChan atomically before unlocking
	cancelFunc := hc.cancel.Load().(context.CancelFunc)
	stopCh := hc.stopChan.Load().(chan struct{})

	// Signal goroutine to stop via multiple channels for safety
	cancelFunc() // Cancel the context

	// Safely close stopChan (may already be closed from concurrent call)
	select {
	case <-stopCh:
		// Already closed
	default:
		close(stopCh)
	}

	// Release the lock before waiting to avoid deadlock
	// The running flag prevents new Start() calls while we're shutting down
	hc.mu.Unlock()

	// Wait for goroutine to exit with timeout
	done := make(chan struct{})
	go func() {
		hc.wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		// Goroutine exited cleanly
		log.Debug("health checker goroutine exited cleanly")
	case <-time.After(DefaultShutdownTimeout):
		// Shutdown timeout
		log.Warn("health checker shutdown timed out")
		return fmt.Errorf("health checker shutdown timed out after %v", DefaultShutdownTimeout)
	}

	// Now acquire lock again to update running flag
	hc.mu.Lock()
	defer hc.mu.Unlock()

	// Set running flag to false
	hc.running = false

	// Create new stopChan and context for potential future Start() calls
	// We do this after the goroutine has exited to avoid race conditions
	newCtx, newCancel := context.WithCancel(context.Background())
	newStopCh := make(chan struct{})
	hc.ctx.Store(newCtx)
	hc.cancel.Store(newCancel)
	hc.stopChan.Store(newStopCh)

	log.Info("health checker stopped successfully")
	return nil
}

// maskAPIKey masks an API key for secure logging.
// It preserves the first 4 and last 4 characters for identification purposes,
// replacing the middle characters with asterisks.
// If the key is 8 characters or less, it returns "****".
//
// Examples:
//   - "sk-1234567890abcdef" -> "sk-1****cdef"
//   - "abcd1234" -> "****"
func maskAPIKey(key string) string {
	if len(key) <= 8 {
		return "****"
	}
	return key[:4] + "****" + key[len(key)-4:]
}

// Constants for exponential backoff calculation
const (
	// InitialBackoffDelay is the starting delay for exponential backoff
	InitialBackoffDelay = 1 * time.Second
	// MaxBackoffDelay is the maximum delay cap for exponential backoff
	MaxBackoffDelay = 30 * time.Second
	// MaxRetryAttempts is the maximum number of retry attempts
	MaxRetryAttempts = 3
)

// calculateBackoffDelay calculates exponential backoff delay based on consecutive failures.
// The formula is: min(InitialBackoffDelay * 2^failures, MaxBackoffDelay)
func calculateBackoffDelay(failures int) time.Duration {
	if failures <= 0 {
		return 0
	}

	// Calculate exponential delay: initialDelay * 2^failures
	delay := InitialBackoffDelay * time.Duration(1<<uint(failures))

	// Cap at maximum delay
	if delay > MaxBackoffDelay {
		delay = MaxBackoffDelay
	}

	return delay
}

// ModelsResponse represents the expected JSON response from a /models endpoint
type ModelsResponse struct {
	Object string `json:"object"`
	Data   []any  `json:"data"`
}

// Custom error types for health check failures

// HealthCheckError is the base interface for all health check error types.
type HealthCheckError interface {
	error
	IsHealthCheckError() bool
	Type() string
	Retryable() bool
}

// ValidationError indicates a URL or configuration validation failure.
type ValidationError struct {
	Message string
	Err     error
}

func (e *ValidationError) Error() string {
	if e.Err != nil {
		return fmt.Sprintf("validation error: %s: %v", e.Message, e.Err)
	}
	return fmt.Sprintf("validation error: %s", e.Message)
}

func (e *ValidationError) Unwrap() error            { return e.Err }
func (e *ValidationError) IsHealthCheckError() bool { return true }
func (e *ValidationError) Type() string             { return "ValidationError" }
func (e *ValidationError) Retryable() bool          { return false }

// TimeoutError indicates a request timeout occurred.
type TimeoutError struct {
	Message string
	Err     error
}

func (e *TimeoutError) Error() string {
	if e.Err != nil {
		return fmt.Sprintf("timeout error: %s: %v", e.Message, e.Err)
	}
	return fmt.Sprintf("timeout error: %s", e.Message)
}

func (e *TimeoutError) Unwrap() error            { return e.Err }
func (e *TimeoutError) IsHealthCheckError() bool { return true }
func (e *TimeoutError) Type() string             { return "TimeoutError" }
func (e *TimeoutError) Retryable() bool          { return true }

// NetworkError indicates a network-level failure (connection refused, DNS failure, etc.).
type NetworkError struct {
	Message string
	Err     error
}

func (e *NetworkError) Error() string {
	if e.Err != nil {
		return fmt.Sprintf("network error: %s: %v", e.Message, e.Err)
	}
	return fmt.Sprintf("network error: %s", e.Message)
}

func (e *NetworkError) Unwrap() error            { return e.Err }
func (e *NetworkError) IsHealthCheckError() bool { return true }
func (e *NetworkError) Type() string             { return "NetworkError" }
func (e *NetworkError) Retryable() bool          { return true }

// AuthenticationError indicates an authentication failure (401, 403 status codes).
type AuthenticationError struct {
	Message    string
	StatusCode int
}

func (e *AuthenticationError) Error() string {
	return fmt.Sprintf("authentication error: %s (status %d)", e.Message, e.StatusCode)
}

func (e *AuthenticationError) IsHealthCheckError() bool { return true }
func (e *AuthenticationError) Type() string             { return "AuthenticationError" }
func (e *AuthenticationError) Retryable() bool          { return false }

// ParseError indicates a JSON parsing or response validation failure.
type ParseError struct {
	Message string
	Err     error
}

func (e *ParseError) Error() string {
	if e.Err != nil {
		return fmt.Sprintf("parse error: %s: %v", e.Message, e.Err)
	}
	return fmt.Sprintf("parse error: %s", e.Message)
}

func (e *ParseError) Unwrap() error            { return e.Err }
func (e *ParseError) IsHealthCheckError() bool { return true }
func (e *ParseError) Type() string             { return "ParseError" }
func (e *ParseError) Retryable() bool          { return false }

// IsTimeoutError checks if an error is a TimeoutError or wraps one.
func IsTimeoutError(err error) bool {
	var timeoutErr *TimeoutError
	return errors.As(err, &timeoutErr)
}

// IsNetworkError checks if an error is a NetworkError or wraps one.
func IsNetworkError(err error) bool {
	var netErr *NetworkError
	return errors.As(err, &netErr)
}

// IsAuthenticationError checks if an error is an AuthenticationError or wraps one.
func IsAuthenticationError(err error) bool {
	var authErr *AuthenticationError
	return errors.As(err, &authErr)
}

// IsValidationError checks if an error is a ValidationError or wraps one.
func IsValidationError(err error) bool {
	var valErr *ValidationError
	return errors.As(err, &valErr)
}

// IsParseError checks if an error is a ParseError or wraps one.
func IsParseError(err error) bool {
	var parseErr *ParseError
	return errors.As(err, &parseErr)
}

// IsRetryableError checks if an error is retryable (network or timeout errors).
func IsRetryableError(err error) bool {
	var healthErr HealthCheckError
	if errors.As(err, &healthErr) {
		return healthErr.Retryable()
	}
	return false
}

// validateBackendURL validates a backend URL for health checks.
//
// This function parses and validates the backend URL to ensure it is properly
// formatted for health check requests. It validates the scheme (must be http or https),
// ensures the hostname is not empty, and handles edge cases like trailing slashes
// and existing paths.
//
// Parameters:
//   - backendURL: The URL string to validate
//
// Returns an error if:
//   - The URL cannot be parsed
//   - The scheme is not http or https
//   - The hostname is empty
//   - The URL contains invalid characters
func validateBackendURL(backendURL string) error {
	if backendURL == "" {
		return fmt.Errorf("backend URL is empty")
	}

	// Parse the URL
	parsedURL, err := url.Parse(backendURL)
	if err != nil {
		// url.Parse rejects invalid host characters (e.g. spaces) with a message
		// like: parse "...": invalid character " " in host name. Translate that
		// into an actionable, LLM-legible message naming the cause.
		if strings.Contains(err.Error(), "invalid character") {
			return fmt.Errorf(
				"backend URL contains invalid characters in host name (%q); remove any spaces or illegal characters and try again. URL: %s",
				err.Error(), backendURL,
			)
		}
		return fmt.Errorf(
			"failed to parse backend URL %q: %w. Check that the URL is well-formed (scheme, host, path) and try again",
			backendURL, err,
		)
	}

	// Validate scheme (must be http or https)
	if parsedURL.Scheme == "" {
		return fmt.Errorf("backend URL missing scheme (http/https): %s", backendURL)
	}
	if parsedURL.Scheme != "http" && parsedURL.Scheme != "https" {
		return fmt.Errorf("backend URL has unsupported scheme '%s', must be http or https: %s", parsedURL.Scheme, backendURL)
	}

	// Validate hostname
	if parsedURL.Host == "" {
		return fmt.Errorf("backend URL missing host: %s", backendURL)
	}

	// Check for invalid characters in host (basic validation)
	if strings.ContainsAny(parsedURL.Host, " \t\n\r") {
		return fmt.Errorf("backend URL contains invalid characters in host: %s", backendURL)
	}

	return nil
}

// checkBackend performs an HTTP health check on a single backend.
//
// This method retrieves the backend from the registry and makes an HTTP GET
// request to the backend's health check URL (typically the /models endpoint).
// It sets appropriate headers including Authorization if an API key is configured,
// adds custom headers from the global configuration, validates the JSON response,
// and implements exponential backoff for consecutive failures.
//
// The health check uses exponential backoff with retry logic for transient failures.
// A successful response (HTTP 200 with valid JSON) marks the backend as available;
// any error or non-200 status marks it as unavailable.
//
// Parameters:
//   - backendName: The name of the backend to check
//
// Returns an error if:
//   - The backend cannot be retrieved from the registry
//   - The health check URL is not configured
//   - All HTTP request attempts fail
//
// Thread-safe: Uses thread-safe backend methods for status updates.
func (hc *HealthChecker) checkBackend(backendName string) error {
	// Retrieve backend from registry
	backend, err := hc.registry.GetBackend(backendName)
	if err != nil {
		log.WithError(err).WithString("backend", backendName).Error("failed to retrieve backend for health check")
		return &ValidationError{Message: fmt.Sprintf("failed to retrieve backend %s", backendName), Err: err}
	}

	// Get health check URL from backend
	healthCheckURL := backend.GetHealthStatus().HealthCheckURL
	if healthCheckURL == "" {
		log.WithString("backend", backendName).Warn("backend has no health check URL configured")
		return &ValidationError{Message: fmt.Sprintf("backend %s has no health check URL", backendName)}
	}

	// Validate the backend URL before making request
	if err := validateBackendURL(healthCheckURL); err != nil {
		log.WithError(err).WithString("backend", backendName).WithString("url", healthCheckURL).Warn("backend URL validation failed")
		return &ValidationError{Message: "backend URL validation failed", Err: err}
	}

	// Get consecutive failures for exponential backoff
	consecutiveFailures := backend.GetConsecutiveFailures()

	// Calculate backoff delay if there are previous failures
	backoffDelay := calculateBackoffDelay(consecutiveFailures)
	if backoffDelay > 0 {
		log.WithString("backend", backendName).
			WithInt64("backoffDelay", backoffDelay.Milliseconds()).
			WithInt("consecutiveFailures", consecutiveFailures).
			Debugf("applying exponential backoff for backend %s", backendName)
		select {
		case <-time.After(backoffDelay):
		case <-hc.GetContext().Done():
			return &TimeoutError{Message: "health check canceled during backoff"}
		}
	}

	// Create HTTP request
	req, err := http.NewRequestWithContext(hc.GetContext(), http.MethodGet, healthCheckURL, nil)
	if err != nil {
		log.WithError(err).WithString("backend", backendName).Error("failed to create health check request")
		return &ValidationError{Message: "failed to create HTTP request", Err: err}
	}

	// Set Content-Type header
	req.Header.Set("Content-Type", "application/json")

	// Set Authorization header if API key is configured
	apiKey := backend.GetAPIKey()
	if apiKey != "" {
		// Check if the apiKey already looks like a Bearer token
		if strings.HasPrefix(apiKey, "Bearer ") {
			req.Header.Set("Authorization", apiKey)
			log.Debugf("health check for backend %s using Bearer token: %s", backendName, maskAPIKey(apiKey))
		} else {
			req.Header.Set("Authorization", "Bearer "+apiKey)
			log.Debugf("health check for backend %s using API key: %s", backendName, maskAPIKey(apiKey))
		}
	} else {
		log.Debugf("health check for backend %s without API key", backendName)
	}

	// Add custom headers from global configuration
	cfg := config.GetConfig()
	if cfg != nil && len(cfg.HealthCheck.Headers) > 0 {
		customHeadersAdded := 0
		for key, value := range cfg.HealthCheck.Headers {
			// Skip Authorization as it's already handled above
			if strings.EqualFold(key, "Authorization") {
				continue
			}
			req.Header.Set(key, value)
			customHeadersAdded++
		}
		if customHeadersAdded > 0 {
			log.WithString("backend", backendName).
				WithInt("customHeaders", customHeadersAdded).
				Debugf("added custom headers for backend %s", backendName)
		}
	}

	// Execute HTTP request with timeout
	startTime := time.Now()
	resp, err := hc.httpClient.Do(req)
	if err != nil {
		// Health check failed - update backend status
		backend.SetBackendAvailability(false)
		backend.UpdateHealthStatus(false)

		// Categorize the error type
		errMsg := fmt.Sprintf("health check request failed for backend %s", backendName)
		if ctxErr := hc.GetContext().Err(); ctxErr != nil {
			log.WithError(err).WithString("backend", backendName).
				WithInt64("duration", time.Since(startTime).Milliseconds()).
				WithString("errorType", "TimeoutError").
				Warn(errMsg)
			return &TimeoutError{Message: errMsg, Err: err}
		}

		log.WithError(err).WithString("backend", backendName).
			WithInt64("duration", time.Since(startTime).Milliseconds()).
			WithString("errorType", "NetworkError").
			Warn(errMsg)
		return &NetworkError{Message: errMsg, Err: err}
	}
	defer func() {
		if err := resp.Body.Close(); err != nil {
			log.WithError(err).WithString("backend", backendName).Warn("failed to close health check response")
		}
	}()

	// Check response status code
	duration := time.Since(startTime)
	if resp.StatusCode == http.StatusOK {
		// Try to parse and validate JSON response (if body exists)
		var modelsResp ModelsResponse
		decodeErr := json.NewDecoder(resp.Body).Decode(&modelsResp)

		// If JSON decoding succeeds, validate the response structure
		if decodeErr == nil {
			// JSON was successfully decoded - backend is healthy
			backend.SetBackendAvailability(true)
			backend.UpdateHealthStatus(true)
			log.WithString("backend", backendName).
				WithInt("status", resp.StatusCode).
				WithInt64("duration", duration.Milliseconds()).
				WithString("responseType", modelsResp.Object).
				Infof("health check passed for backend %s", backendName)
			return nil
		}

		// Check if response body was empty (EOF error with no other content)
		// In this case, we accept the 200 OK as a valid health check
		if decodeErr == io.EOF || decodeErr.Error() == "EOF" {
			// Empty body is acceptable - 200 OK is sufficient
			backend.SetBackendAvailability(true)
			backend.UpdateHealthStatus(true)
			log.WithString("backend", backendName).
				WithInt("status", resp.StatusCode).
				WithInt64("duration", duration.Milliseconds()).
				Debugf("health check passed for backend %s (empty response body)", backendName)
			return nil
		}

		// Invalid JSON response with actual content - backend may be unhealthy
		backend.SetBackendAvailability(false)
		backend.UpdateHealthStatus(false)
		log.WithError(decodeErr).WithString("backend", backendName).
			WithInt("status", resp.StatusCode).
			WithInt64("duration", duration.Milliseconds()).
			WithString("errorType", "ParseError").
			Warnf("health check passed but JSON validation failed for backend %s", backendName)
		return &ParseError{Message: "health check JSON validation failed", Err: decodeErr}
	}

	// Health check failed with non-200 status - check for authentication errors
	backend.SetBackendAvailability(false)
	backend.UpdateHealthStatus(false)

	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		log.WithString("backend", backendName).
			WithInt("status", resp.StatusCode).
			WithInt64("duration", duration.Milliseconds()).
			WithString("errorType", "AuthenticationError").
			Warnf("health check authentication failed for backend %s", backendName)
		return &AuthenticationError{
			Message:    fmt.Sprintf("authentication failed for backend %s", backendName),
			StatusCode: resp.StatusCode,
		}
	}

	log.WithString("backend", backendName).
		WithInt("status", resp.StatusCode).
		WithInt64("duration", duration.Milliseconds()).
		Warnf("health check failed for backend %s with status %d", backendName, resp.StatusCode)
	return &NetworkError{Message: fmt.Sprintf("health check failed with status %d", resp.StatusCode)}
}
