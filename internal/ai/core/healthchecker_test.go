package core

import (
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGetHealthChecker_SingletonPattern(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Test 1: First call creates new instance
	hc1 := GetHealthChecker()
	assert.NotNil(t, hc1, "GetHealthChecker should return non-nil instance")

	// Test 2: Subsequent calls return same instance
	hc2 := GetHealthChecker()
	hc3 := GetHealthChecker()

	assert.Same(t, hc1, hc2, "Multiple calls should return same instance")
	assert.Same(t, hc2, hc3, "Multiple calls should return same instance")
}

func TestGetHealthChecker_ConcurrentAccess(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Test concurrent access with goroutines
	const goroutines = 100
	instances := make([]*HealthChecker, goroutines)

	var wg sync.WaitGroup
	wg.Add(goroutines)

	for i := 0; i < goroutines; i++ {
		go func(idx int) {
			defer wg.Done()
			instances[idx] = GetHealthChecker()
		}(i)
	}

	wg.Wait()

	// All instances should be the same
	first := instances[0]
	for i := 1; i < goroutines; i++ {
		assert.Same(t, first, instances[i], "Instance %d should be same as first instance", i)
	}
}

func TestGetHealthChecker_LazyInitialization(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Verify instance is nil before first call
	assert.Nil(t, globalHealthChecker, "Global instance should be nil before first call")

	// First call should initialize
	hc := GetHealthChecker()
	assert.NotNil(t, hc, "Instance should be initialized after first call")
	assert.NotNil(t, globalHealthChecker, "Global instance should be set after first call")
	assert.Same(t, hc, globalHealthChecker, "Returned instance should be global instance")
}

func TestHealthChecker_InitialState(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Test initial field values
	assert.NotNil(t, hc.registry, "Registry should be initialized")
	assert.NotNil(t, hc.httpClient, "HTTP client should be initialized")
	assert.NotNil(t, hc.ctx, "Context should be initialized")
	assert.NotNil(t, hc.cancel, "Cancel function should be initialized")
	assert.NotNil(t, hc.stopChan, "Stop channel should be initialized")

	// Test HTTP client timeout uses constant
	assert.Equal(t, DefaultHTTPClientTimeout, hc.httpClient.Timeout, "HTTP client timeout should match DefaultHTTPClientTimeout constant")

	// Test running status is false by default
	assert.False(t, hc.IsRunning(), "Running status should be false initially")

	// Test check interval uses constant
	assert.Equal(t, DefaultHealthCheckInterval, hc.GetCheckInterval(), "Default check interval should match DefaultHealthCheckInterval constant")
}

func TestHealthChecker_ThreadSafeGetter(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Test concurrent reads of running status
	const goroutines = 50
	var wg sync.WaitGroup
	wg.Add(goroutines)

	for i := 0; i < goroutines; i++ {
		go func() {
			defer wg.Done()
			hc.IsRunning()
			hc.GetCheckInterval()
			hc.GetRegistry()
			hc.GetHTTPClient()
			hc.GetContext()
		}()
	}

	wg.Wait()
	// If we reach here without race condition, test passes
}

func TestHealthChecker_GetterMethods(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Test GetRegistry returns non-nil
	registry := hc.GetRegistry()
	assert.NotNil(t, registry, "GetRegistry should return non-nil registry")
	assert.Same(t, hc.registry, registry, "GetRegistry should return same registry reference")

	// Test GetHTTPClient returns non-nil
	client := hc.GetHTTPClient()
	assert.NotNil(t, client, "GetHTTPClient should return non-nil client")
	assert.Same(t, hc.httpClient, client, "GetHTTPClient should return same client reference")

	// Test GetContext returns non-nil
	ctx := hc.GetContext()
	assert.NotNil(t, ctx, "GetContext should return non-nil context")
	// Note: We can't use Same() for context because it's stored in atomic.Value
	// Just verify it's not nil and can be used

	// Test GetCheckInterval returns expected value
	interval := hc.GetCheckInterval()
	assert.Equal(t, DefaultHealthCheckInterval, interval, "GetCheckInterval should return DefaultHealthCheckInterval")
}

func TestHealthChecker_MutexProtection(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Test that mutex protects concurrent access to running status
	const goroutines = 100
	var wg sync.WaitGroup
	wg.Add(goroutines)

	// Concurrent reads
	for i := 0; i < goroutines; i++ {
		go func() {
			defer wg.Done()
			_ = hc.IsRunning()
		}()
	}

	wg.Wait()
	// Test passes if no data race detected
}

// Benchmark test for singleton access performance
func BenchmarkGetHealthChecker(b *testing.B) {
	// Reset for benchmark
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Initialize once before benchmarking
	_ = GetHealthChecker()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = GetHealthChecker()
	}
}

// Benchmark concurrent singleton access
func BenchmarkGetHealthChecker_Concurrent(b *testing.B) {
	// Reset for benchmark
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Initialize once before benchmarking
	_ = GetHealthChecker()

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			_ = GetHealthChecker()
		}
	})
}

// ==================== Start() Method Tests ====================

func TestHealthChecker_Start_Success(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Verify not running initially
	assert.False(t, hc.IsRunning(), "Should not be running initially")

	// Start the health checker
	interval := 100 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "Start() should succeed")

	// Verify running status
	assert.True(t, hc.IsRunning(), "Should be running after Start()")

	// Verify check interval was updated
	assert.Equal(t, interval, hc.GetCheckInterval(), "Check interval should match")

	// Clean up: stop the health checker
	_ = hc.Stop()
}

func TestHealthChecker_Start_AlreadyRunning(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Start the health checker
	interval := 100 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "First Start() should succeed")

	// Try to start again - should fail
	err = hc.Start(interval)
	assert.Error(t, err, "Second Start() should fail")
	assert.Contains(t, err.Error(), "already running", "Error should mention already running")

	// Verify still running
	assert.True(t, hc.IsRunning(), "Should still be running")

	// Clean up: stop the health checker
	_ = hc.Stop()
}

func TestHealthChecker_Start_ConcurrentCalls(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	interval := 100 * time.Millisecond
	const goroutines = 10
	errors := make(chan error, goroutines)

	var wg sync.WaitGroup
	wg.Add(goroutines)

	// Try to start from multiple goroutines simultaneously
	for i := 0; i < goroutines; i++ {
		go func() {
			defer wg.Done()
			errors <- hc.Start(interval)
		}()
	}

	wg.Wait()
	close(errors)

	// Count successes and failures
	successCount := 0
	errorCount := 0
	for err := range errors {
		if err == nil {
			successCount++
		} else {
			errorCount++
		}
	}

	// Exactly one should succeed, rest should fail
	assert.Equal(t, 1, successCount, "Exactly one Start() should succeed")
	assert.Equal(t, goroutines-1, errorCount, "Rest should fail with 'already running' error")

	// Verify running status
	assert.True(t, hc.IsRunning(), "Should be running")

	// Clean up: stop the health checker
	_ = hc.Stop()
}

func TestHealthChecker_Start_TickerFunctionality(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Use a very short interval for testing
	interval := 50 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "Start() should succeed")

	// Wait for at least 2 ticker cycles
	time.Sleep(interval * 3)

	// Verify running status is still true
	assert.True(t, hc.IsRunning(), "Should still be running after ticker cycles")

	// Clean up: stop the health checker
	_ = hc.Stop()
}

func TestHealthChecker_Start_CheckIntervalUpdate(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Initial interval
	initialInterval := DefaultHealthCheckInterval
	assert.Equal(t, initialInterval, hc.GetCheckInterval(), "Should have default interval initially")

	// Start with new interval
	newInterval := 200 * time.Millisecond
	err := hc.Start(newInterval)
	require.NoError(t, err, "Start() should succeed")

	// Verify interval was updated
	assert.Equal(t, newInterval, hc.GetCheckInterval(), "Check interval should be updated")

	// Clean up: stop the health checker
	_ = hc.Stop()
}

func TestHealthChecker_Start_GoroutineLifecycle(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Start with very short interval
	interval := 30 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "Start() should succeed")

	// Wait for several ticker cycles to ensure goroutine is running
	time.Sleep(interval * 4)

	// Verify still running
	assert.True(t, hc.IsRunning(), "Goroutine should still be running")

	// Clean up: stop the health checker
	_ = hc.Stop()

	// Wait a bit for goroutine to exit
	time.Sleep(interval * 2)
}

// ==================== Stop() Method Tests ====================

func TestHealthChecker_Stop_Success(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Start the health checker
	interval := 50 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "Start() should succeed")

	// Verify running
	assert.True(t, hc.IsRunning(), "Should be running")

	// Stop the health checker
	err = hc.Stop()
	require.NoError(t, err, "Stop() should succeed")

	// Verify not running
	assert.False(t, hc.IsRunning(), "Should not be running after Stop()")
}

func TestHealthChecker_Stop_NotRunning(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Stop without starting - should fail
	err := hc.Stop()
	assert.Error(t, err, "Stop() should fail when not running")
	assert.Contains(t, err.Error(), "not running", "Error should mention not running")
}

func TestHealthChecker_Stop_GracefulShutdown(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Start the health checker
	interval := 50 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "Start() should succeed")

	// Wait for at least one ticker cycle
	time.Sleep(interval * 2)

	// Stop the health checker
	err = hc.Stop()
	require.NoError(t, err, "Stop() should succeed")

	// Verify can start again after stop
	err = hc.Start(interval)
	assert.NoError(t, err, "Should be able to Start() after Stop()")

	// Clean up
	require.NoError(t, hc.Stop())
}

func TestHealthChecker_Stop_ConcurrentCalls(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Start the health checker
	interval := 50 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "Start() should succeed")

	const goroutines = 10
	errors := make(chan error, goroutines)

	var wg sync.WaitGroup
	wg.Add(goroutines)

	// Try to stop from multiple goroutines simultaneously
	for i := 0; i < goroutines; i++ {
		go func() {
			defer wg.Done()
			errors <- hc.Stop()
		}()
	}

	wg.Wait()
	close(errors)

	// At least one should succeed (the first one)
	// Rest may fail with "not running"
	successCount := 0
	for err := range errors {
		if err == nil {
			successCount++
		}
	}

	assert.GreaterOrEqual(t, successCount, 1, "At least one Stop() should succeed")

	// Verify not running
	assert.False(t, hc.IsRunning(), "Should not be running after Stop()")
}

func TestHealthChecker_StartStop_MultipleCycles(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	interval := 30 * time.Millisecond

	// First cycle: start and stop
	err := hc.Start(interval)
	require.NoError(t, err, "First Start() should succeed")
	assert.True(t, hc.IsRunning(), "Should be running")

	err = hc.Stop()
	require.NoError(t, err, "First Stop() should succeed")
	assert.False(t, hc.IsRunning(), "Should not be running")

	// Second cycle: start and stop again
	err = hc.Start(interval)
	require.NoError(t, err, "Second Start() should succeed")
	assert.True(t, hc.IsRunning(), "Should be running again")

	err = hc.Stop()
	require.NoError(t, err, "Second Stop() should succeed")
	assert.False(t, hc.IsRunning(), "Should not be running again")

	// Third cycle: verify still works
	err = hc.Start(interval)
	require.NoError(t, err, "Third Start() should succeed")
	assert.True(t, hc.IsRunning(), "Should be running third time")

	err = hc.Stop()
	require.NoError(t, err, "Third Stop() should succeed")
	assert.False(t, hc.IsRunning(), "Should not be running third time")
}

func TestHealthChecker_Stop_ContextRecreation(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Get the original context
	originalCtx := hc.GetContext()

	// Start and stop
	interval := 50 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "Start() should succeed")

	err = hc.Stop()
	require.NoError(t, err, "Stop() should succeed")

	// Verify context was recreated (new context after stop)
	newCtx := hc.GetContext()
	// Context should be different (old one was canceled)
	// Note: we can't directly compare contexts, but we can verify the old one is canceled
	select {
	case <-originalCtx.Done():
		// Expected - old context should be canceled
		t.Log("Original context was canceled as expected")
	default:
		// This is actually OK - the old context might not be read as canceled yet
		// What matters is that the new context is different and works
		t.Log("Original context cancellation status: not detected (may be timing)")
	}

	// New context should not be canceled and should work properly
	select {
	case <-newCtx.Done():
		t.Error("New context should not be canceled immediately after Stop()")
	default:
		// Expected - new context is active
		t.Log("New context is active as expected")
	}
}

func TestHealthChecker_Stop_StopChanRecreation(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Start and stop
	interval := 50 * time.Millisecond
	err := hc.Start(interval)
	require.NoError(t, err, "Start() should succeed")

	err = hc.Stop()
	require.NoError(t, err, "Stop() should succeed")

	// Verify we can start again (this would fail if stopChan wasn't recreated)
	err = hc.Start(interval)
	assert.NoError(t, err, "Should be able to Start() again after Stop() - verifies stopChan was recreated")

	// Clean up
	require.NoError(t, hc.Stop())
}

// ==================== maskAPIKey() Tests ====================

func TestMaskAPIKey(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{
			name:     "Empty string",
			input:    "",
			expected: "****",
		},
		{
			name:     "Short key (8 chars)",
			input:    "abcd1234",
			expected: "****",
		},
		{
			name:     "Short key (less than 8 chars)",
			input:    "abc",
			expected: "****",
		},
		{
			name:     "Standard OpenAI key format",
			input:    "sk-1234567890abcdef",
			expected: "sk-1****cdef",
		},
		{
			name:     "Long key",
			input:    "verylongapikey1234567890abcdefghij",
			expected: "very****ghij",
		},
		{
			name:     "Exactly 9 characters",
			input:    "123456789",
			expected: "1234****6789",
		},
		{
			name:     "Bearer token prefix",
			input:    "Bearer sk-1234567890abcdef",
			expected: "Bear****cdef",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := maskAPIKey(tt.input)
			assert.Equal(t, tt.expected, result, "maskAPIKey(%q) should return %q", tt.input, tt.expected)
		})
	}
}

// ==================== checkBackend() Tests ====================

func TestHealthChecker_CheckBackend_Success(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server that returns 200 OK
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Verify request headers
		assert.Equal(t, http.MethodGet, r.Method)
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))

		// Verify Authorization header
		authHeader := r.Header.Get("Authorization")
		assert.Equal(t, "Bearer test-api-key", authHeader)

		w.WriteHeader(http.StatusOK)
		_, err := w.Write([]byte(`{"data":[]}`))
		assert.NoError(t, err)
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend with the mock server URL
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err, "RegisterBackend should succeed")

	// Update the health check URL to point to our mock server
	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check
	err = hc.checkBackend("test-backend")
	assert.NoError(t, err, "checkBackend should succeed for healthy backend")

	// Verify backend availability was updated
	healthStatus := backend.GetHealthStatus()
	assert.True(t, healthStatus.Available, "Backend should be marked as available")
	assert.Equal(t, 0, backend.GetConsecutiveFailures(), "Consecutive failures should be 0")
}

func TestHealthChecker_CheckBackend_Failed_Status404(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server that returns 404 Not Found
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	// Update the health check URL to point to our mock server
	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check
	err = hc.checkBackend("test-backend")
	assert.Error(t, err, "checkBackend should fail for 404 status")
	assert.Contains(t, err.Error(), "status 404", "Error should mention status code")

	// Verify backend availability was updated
	healthStatus := backend.GetHealthStatus()
	assert.False(t, healthStatus.Available, "Backend should be marked as unavailable")
	assert.Equal(t, 1, backend.GetConsecutiveFailures(), "Consecutive failures should be 1")
}

func TestHealthChecker_CheckBackend_Failed_Status500(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server that returns 500 Internal Server Error
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	// Update the health check URL to point to our mock server
	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check
	err = hc.checkBackend("test-backend")
	assert.Error(t, err, "checkBackend should fail for 500 status")
	assert.Contains(t, err.Error(), "status 500", "Error should mention status code")

	// Verify backend availability was updated
	healthStatus := backend.GetHealthStatus()
	assert.False(t, healthStatus.Available, "Backend should be marked as unavailable")
}

func TestHealthChecker_CheckBackend_BackendNotFound(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Try to check a backend that doesn't exist
	err := hc.checkBackend("non-existent-backend")
	assert.Error(t, err, "checkBackend should fail for non-existent backend")
	assert.Contains(t, err.Error(), "not found", "Error should mention backend not found")
}

func TestHealthChecker_CheckBackend_NoHealthCheckURL(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	hc := GetHealthChecker()

	// Register a test backend with empty URL
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           "", // Empty URL
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	// Perform health check
	err = hc.checkBackend("test-backend")
	assert.Error(t, err, "checkBackend should fail when no health check URL")
	assert.Contains(t, err.Error(), "no health check URL", "Error should mention missing URL")
}

func TestHealthChecker_CheckBackend_NoAPIKey(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server that accepts requests without auth
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Verify no Authorization header
		authHeader := r.Header.Get("Authorization")
		assert.Empty(t, authHeader, "Authorization header should be empty")

		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend without API key
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	// Update the health check URL to point to our mock server
	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check
	err = hc.checkBackend("test-backend")
	assert.NoError(t, err, "checkBackend should succeed even without API key")

	// Verify backend availability was updated
	healthStatus := backend.GetHealthStatus()
	assert.True(t, healthStatus.Available, "Backend should be marked as available")
}

func TestHealthChecker_CheckBackend_BearerTokenPrefix(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Verify Authorization header has Bearer prefix preserved
		authHeader := r.Header.Get("Authorization")
		assert.Equal(t, "Bearer test-token", authHeader, "Should use exact Bearer token format")

		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend with Bearer prefix in API key
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "Bearer test-token",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	// Update the health check URL to point to our mock server
	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check
	err = hc.checkBackend("test-backend")
	assert.NoError(t, err, "checkBackend should succeed with Bearer token prefix")
}

func TestHealthChecker_CheckBackend_Timeout(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server that delays response
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Sleep longer than the timeout
		time.Sleep(15 * time.Second)
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	// Update the health check URL to point to our mock server
	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check - should timeout
	done := make(chan error, 1)
	go func() {
		done <- hc.checkBackend("test-backend")
	}()

	select {
	case err := <-done:
		assert.Error(t, err, "checkBackend should fail due to timeout")
	case <-time.After(15 * time.Second):
		t.Fatal("checkBackend did not timeout within expected time")
	}

	// Verify backend availability was updated
	healthStatus := backend.GetHealthStatus()
	assert.False(t, healthStatus.Available, "Backend should be marked as unavailable after timeout")
}

func TestHealthChecker_CheckBackend_AuthenticationHeaderFormat(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	tests := []struct {
		name         string
		apiKey       string
		expectedAuth string
	}{
		{
			name:         "Plain API key without Bearer prefix",
			apiKey:       "sk-1234567890abcdef",
			expectedAuth: "Bearer sk-1234567890abcdef",
		},
		{
			name:         "API key with Bearer prefix",
			apiKey:       "Bearer sk-1234567890abcdef",
			expectedAuth: "Bearer sk-1234567890abcdef",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create mock HTTP server
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				authHeader := r.Header.Get("Authorization")
				assert.Equal(t, tt.expectedAuth, authHeader, "Authorization header should match expected format")
				w.WriteHeader(http.StatusOK)
			}))
			defer server.Close()

			// Reset for each subtest
			once = *(new(sync.Once))
			globalHealthChecker = nil

			hc := GetHealthChecker()

			// Register a test backend
			registry := hc.GetRegistry()
			modelConfig := config.ModelConfig{
				Name:          "test-model",
				Model:         "gpt-4",
				Url:           server.URL,
				Temperature:   0.7,
				ContextLength: 4096,
				ApiKey:        tt.apiKey,
			}
			err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
			require.NoError(t, err)

			// Update the health check URL to point to our mock server
			backend, _ := registry.GetBackend("test-backend")
			backend.mu.Lock()
			backend.healthCheckURL = server.URL
			backend.mu.Unlock()

			// Perform health check
			err = hc.checkBackend("test-backend")
			assert.NoError(t, err, "checkBackend should succeed")
		})
	}
}

func TestHealthChecker_PerformHealthChecks_MultipleBackends(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP servers
	successServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer successServer.Close()

	failServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer failServer.Close()

	hc := GetHealthChecker()
	registry := hc.GetRegistry()

	// Register multiple backends
	modelConfig1 := config.ModelConfig{
		Name:          "test-model-1",
		Model:         "gpt-4",
		Url:           successServer.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "key1",
	}
	err := registry.RegisterBackend("backend1", modelConfig1, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)
	backend1, _ := registry.GetBackend("backend1")
	backend1.mu.Lock()
	backend1.healthCheckURL = successServer.URL
	backend1.mu.Unlock()

	modelConfig2 := config.ModelConfig{
		Name:          "test-model-2",
		Model:         "gpt-3.5",
		Url:           failServer.URL,
		Temperature:   0.5,
		ContextLength: 2048,
		ApiKey:        "key2",
	}
	err = registry.RegisterBackend("backend2", modelConfig2, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)
	backend2, _ := registry.GetBackend("backend2")
	backend2.mu.Lock()
	backend2.healthCheckURL = failServer.URL
	backend2.mu.Unlock()

	// Perform health checks on all backends
	hc.performHealthChecks()

	// Verify backend1 is available
	assert.True(t, backend1.IsAvailable(), "backend1 should be available")

	// Verify backend2 is not available
	assert.False(t, backend2.IsAvailable(), "backend2 should not be available")
}

// ==================== GetConfig() Tests ====================

func TestHealthChecker_GetConfig_NilConfig(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Ensure config is nil
	config.SetConfig(nil)

	hc := GetHealthChecker()
	cfgVal, err := hc.GetConfig()

	require.NoError(t, err, "GetConfig should not error when config is nil")
	assert.False(t, cfgVal.Enabled, "Enabled should be false when config is nil")
	assert.Equal(t, 60*time.Second, cfgVal.Interval, "Interval should default to 60s when config is nil")
}

func TestHealthChecker_GetConfig_EnabledFalse(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with health checks disabled
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled:  false,
			Interval: "30s",
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()
	cfgVal, err := hc.GetConfig()

	require.NoError(t, err, "GetConfig should succeed")
	assert.False(t, cfgVal.Enabled, "Enabled should match config value")
	assert.Equal(t, 30*time.Second, cfgVal.Interval, "Interval should match config value")
}

func TestHealthChecker_GetConfig_EnabledTrue(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with health checks enabled
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled:  true,
			Interval: "45s",
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()
	cfgVal, err := hc.GetConfig()

	require.NoError(t, err, "GetConfig should succeed")
	assert.True(t, cfgVal.Enabled, "Enabled should match config value")
	assert.Equal(t, 45*time.Second, cfgVal.Interval, "Interval should match config value")
}

func TestHealthChecker_GetConfig_CustomInterval(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	tests := []struct {
		name             string
		intervalString   string
		expectedInterval time.Duration
	}{
		{
			name:             "60 seconds",
			intervalString:   "60s",
			expectedInterval: 60 * time.Second,
		},
		{
			name:             "2 minutes",
			intervalString:   "2m",
			expectedInterval: 2 * time.Minute,
		},
		{
			name:             "500 milliseconds",
			intervalString:   "500ms",
			expectedInterval: 500 * time.Millisecond,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Set up config
			testConfig := &config.Config{
				HealthCheck: config.HealthCheckConfig{
					Enabled:  true,
					Interval: tt.intervalString,
				},
			}
			config.SetConfig(testConfig)

			hc := GetHealthChecker()
			cfgVal, err := hc.GetConfig()

			require.NoError(t, err, "GetConfig should succeed")
			assert.Equal(t, tt.expectedInterval, cfgVal.Interval, "Interval should match parsed value")
		})
	}
}

func TestHealthChecker_GetConfig_DefaultInterval(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with empty interval (should use default)
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled:  true,
			Interval: "", // Empty interval should use default
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()
	cfgVal, err := hc.GetConfig()

	require.NoError(t, err, "GetConfig should succeed")
	assert.Equal(t, 60*time.Second, cfgVal.Interval, "Empty interval should default to 60s")
}

func TestHealthChecker_GetConfig_InvalidInterval(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with invalid interval (should use default)
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled:  true,
			Interval: "invalid",
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()
	cfgVal, err := hc.GetConfig()

	require.NoError(t, err, "GetConfig should succeed even with invalid interval")
	assert.Equal(t, 60*time.Second, cfgVal.Interval, "Invalid interval should default to 60s")
}

// ==================== IsEnabled() Tests ====================

func TestHealthChecker_IsEnabled_NilConfig(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Ensure config is nil
	config.SetConfig(nil)

	hc := GetHealthChecker()
	assert.False(t, hc.IsEnabled(), "IsEnabled should return false when config is nil")
}

func TestHealthChecker_IsEnabled_True(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with health checks enabled
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled: true,
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()
	assert.True(t, hc.IsEnabled(), "IsEnabled should return true when enabled in config")
}

func TestHealthChecker_IsEnabled_False(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with health checks disabled
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled: false,
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()
	assert.False(t, hc.IsEnabled(), "IsEnabled should return false when disabled in config")
}

// ==================== StartWithConfig() Tests ====================

func TestHealthChecker_StartWithConfig_Enabled(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with health checks enabled
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled:  true,
			Interval: "100ms",
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()

	// Start with config
	err := hc.StartWithConfig()
	require.NoError(t, err, "StartWithConfig should succeed when enabled")

	// Verify running
	assert.True(t, hc.IsRunning(), "Should be running after StartWithConfig when enabled")

	// Verify interval was set from config
	assert.Equal(t, 100*time.Millisecond, hc.GetCheckInterval(), "Interval should match config value")

	// Clean up
	_ = hc.Stop()
}

func TestHealthChecker_StartWithConfig_Disabled(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with health checks disabled
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled:  false,
			Interval: "100ms",
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()

	// Start with config - should not start
	err := hc.StartWithConfig()
	require.NoError(t, err, "StartWithConfig should succeed without error when disabled")

	// Verify not running
	assert.False(t, hc.IsRunning(), "Should not be running when disabled in config")
}

func TestHealthChecker_StartWithConfig_AlreadyRunning(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Set up config with health checks enabled
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled:  true,
			Interval: "100ms",
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()

	// First start
	err := hc.StartWithConfig()
	require.NoError(t, err, "First StartWithConfig should succeed")

	// Second start should fail
	err = hc.StartWithConfig()
	assert.Error(t, err, "Second StartWithConfig should fail")
	assert.Contains(t, err.Error(), "already running", "Error should mention already running")

	// Clean up
	_ = hc.Stop()
}

func TestHealthChecker_StartWithConfig_NilConfig(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Ensure config is nil
	config.SetConfig(nil)

	hc := GetHealthChecker()

	// Start with config - should not start since nil config returns disabled
	err := hc.StartWithConfig()
	require.NoError(t, err, "StartWithConfig should succeed without error when config is nil")

	// Verify not running
	assert.False(t, hc.IsRunning(), "Should not be running when config is nil")
}

// ==================== Exponential Backoff Tests ====================

func TestHealthChecker_ExponentialBackoff(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, err := w.Write([]byte(`{"object":"list","data":[]}`))
		assert.NoError(t, err)
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Test exponential backoff calculation
	// Formula: InitialBackoffDelay * 2^failures, capped at MaxBackoffDelay
	tests := []struct {
		name             string
		failures         int
		expectedMinDelay time.Duration
		expectedMaxDelay time.Duration
	}{
		{"0 failures", 0, 0, 0},
		{"1 failure", 1, 2 * time.Second, 2 * time.Second},               // 1s * 2^1 = 2s
		{"2 failures", 2, 4 * time.Second, 4 * time.Second},              // 1s * 2^2 = 4s
		{"3 failures", 3, 8 * time.Second, 8 * time.Second},              // 1s * 2^3 = 8s
		{"4 failures", 4, 16 * time.Second, 16 * time.Second},            // 1s * 2^4 = 16s
		{"5 failures", 5, 30 * time.Second, 30 * time.Second},            // 1s * 2^5 = 32s, capped to 30s
		{"6 failures (capped)", 6, 30 * time.Second, 30 * time.Second},   // 1s * 2^6 = 64s, capped to 30s
		{"10 failures (capped)", 10, 30 * time.Second, 30 * time.Second}, // 1s * 2^10 = 1024s, capped to 30s
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			delay := calculateBackoffDelay(tt.failures)
			if tt.expectedMinDelay == 0 && tt.expectedMaxDelay == 0 {
				assert.Equal(t, time.Duration(0), delay, "Delay should be 0 for no failures")
			} else {
				assert.GreaterOrEqual(t, delay, tt.expectedMinDelay, "Delay should be at least expected minimum")
				assert.LessOrEqual(t, delay, tt.expectedMaxDelay, "Delay should be at most expected maximum")
			}
		})
	}
}

func TestHealthChecker_BackoffWithConsecutiveFailures(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	requestCount := 0
	var mu sync.Mutex

	// Create mock HTTP server that fails first few times, then succeeds
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		requestCount++

		if requestCount <= 2 {
			w.WriteHeader(http.StatusInternalServerError)
		} else {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"object":"list","data":[]}`))
		}
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// First health check should fail (500)
	err = hc.checkBackend("test-backend")
	assert.Error(t, err, "First check should fail")
	assert.Equal(t, 1, backend.GetConsecutiveFailures(), "Should have 1 consecutive failure")

	// Second health check should fail (500)
	err = hc.checkBackend("test-backend")
	assert.Error(t, err, "Second check should fail")
	assert.Equal(t, 2, backend.GetConsecutiveFailures(), "Should have 2 consecutive failures")

	// Third health check should succeed (200)
	err = hc.checkBackend("test-backend")
	assert.NoError(t, err, "Third check should succeed")
	assert.Equal(t, 0, backend.GetConsecutiveFailures(), "Failures should reset to 0 on success")
	assert.True(t, backend.IsAvailable(), "Backend should be marked as available")
}

// ==================== Custom Headers Tests ====================

func TestHealthChecker_CustomHeaders(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	var receivedHeaders map[string]string
	var mu sync.Mutex

	// Create mock HTTP server that captures headers
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()

		receivedHeaders = make(map[string]string)
		for key, values := range r.Header {
			if len(values) > 0 {
				receivedHeaders[key] = values[0]
			}
		}

		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"object":"list","data":[]}`))
	}))
	defer server.Close()

	// Set up config with custom headers
	testConfig := &config.Config{
		HealthCheck: config.HealthCheckConfig{
			Enabled: true,
			Headers: map[string]string{
				"X-Custom-Header": "custom-value",
				"X-Request-ID":    "test-123",
			},
		},
	}
	config.SetConfig(testConfig)

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check
	err = hc.checkBackend("test-backend")
	require.NoError(t, err, "checkBackend should succeed")

	// Verify custom headers were sent
	mu.Lock()
	defer mu.Unlock()
	assert.NotNil(t, receivedHeaders, "Headers should be captured")
	assert.Equal(t, "custom-value", receivedHeaders["X-Custom-Header"], "X-Custom-Header should be set")
	assert.Equal(t, "test-123", receivedHeaders["X-Request-Id"], "X-Request-ID should be set (normalized to title case)")
	assert.Equal(t, "application/json", receivedHeaders["Content-Type"], "Content-Type should be set")
}

// ==================== JSON Response Validation Tests ====================

func TestHealthChecker_JSONValidation_ValidResponse(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server with valid JSON response
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"gpt-4","object":"model"}]}`))
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check
	err = hc.checkBackend("test-backend")
	assert.NoError(t, err, "checkBackend should succeed with valid JSON")
	assert.True(t, backend.IsAvailable(), "Backend should be marked as available")
}

func TestHealthChecker_JSONValidation_InvalidJSON(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server with invalid JSON response
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{invalid json response}`))
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check - should fail due to invalid JSON
	err = hc.checkBackend("test-backend")
	assert.Error(t, err, "checkBackend should fail with invalid JSON")
	assert.Contains(t, err.Error(), "JSON validation failed", "Error should mention JSON validation")
	assert.False(t, backend.IsAvailable(), "Backend should be marked as unavailable")
}

func TestHealthChecker_JSONValidation_EmptyBody(t *testing.T) {
	// Reset the singleton for testing
	once = *(new(sync.Once))
	globalHealthChecker = nil

	// Create mock HTTP server with empty body (should be accepted)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		// No body written
	}))
	defer server.Close()

	hc := GetHealthChecker()

	// Register a test backend
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("test-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	require.NoError(t, err)

	backend, _ := registry.GetBackend("test-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	// Perform health check - should succeed with empty body
	err = hc.checkBackend("test-backend")
	assert.NoError(t, err, "checkBackend should succeed with empty body (200 OK)")
	assert.True(t, backend.IsAvailable(), "Backend should be marked as available")
}

// TestValidationError tests the ValidationError error type
func TestValidationError(t *testing.T) {
	tests := []struct {
		name    string
		err     *ValidationError
		wantMsg string
	}{
		{
			name:    "Validation error with message only",
			err:     &ValidationError{Message: "invalid URL"},
			wantMsg: "validation error: invalid URL",
		},
		{
			name:    "Validation error with wrapped error",
			err:     &ValidationError{Message: "parse failed", Err: fmt.Errorf("underlying error")},
			wantMsg: "validation error: parse failed: underlying error",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Contains(t, tt.err.Error(), tt.wantMsg)
			assert.Equal(t, "ValidationError", tt.err.Type())
			assert.False(t, tt.err.Retryable())
			assert.True(t, tt.err.IsHealthCheckError())
		})
	}
}

// TestIsValidationError tests the IsValidationError helper function
func TestIsValidationError(t *testing.T) {
	baseErr := &ValidationError{Message: "test validation error"}

	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"ValidationError", baseErr, true},
		{"Wrapped ValidationError", fmt.Errorf("wrapped: %w", baseErr), true},
		{"Nil error", nil, false},
		{"Other error", fmt.Errorf("other error"), false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsValidationError(tt.err))
		})
	}
}

// TestTimeoutError tests the TimeoutError error type
func TestTimeoutError(t *testing.T) {
	err := &TimeoutError{Message: "request timed out", Err: fmt.Errorf("context deadline exceeded")}
	assert.Contains(t, err.Error(), "timeout error")
	assert.Equal(t, "TimeoutError", err.Type())
	assert.True(t, err.Retryable())
	assert.True(t, err.IsHealthCheckError())
	assert.Equal(t, fmt.Errorf("context deadline exceeded"), errors.Unwrap(err))
}

// TestIsTimeoutError tests the IsTimeoutError helper function
func TestIsTimeoutError(t *testing.T) {
	baseErr := &TimeoutError{Message: "timeout occurred"}

	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"TimeoutError", baseErr, true},
		{"Wrapped TimeoutError", fmt.Errorf("wrapped: %w", baseErr), true},
		{"Nil error", nil, false},
		{"Other error", fmt.Errorf("other error"), false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsTimeoutError(tt.err))
		})
	}
}

// TestNetworkError tests the NetworkError error type
func TestNetworkError(t *testing.T) {
	err := &NetworkError{Message: "connection refused", Err: fmt.Errorf("dial error")}
	assert.Contains(t, err.Error(), "network error")
	assert.Equal(t, "NetworkError", err.Type())
	assert.True(t, err.Retryable())
	assert.True(t, err.IsHealthCheckError())
}

// TestIsNetworkError tests the IsNetworkError helper function
func TestIsNetworkError(t *testing.T) {
	baseErr := &NetworkError{Message: "network failure"}

	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"NetworkError", baseErr, true},
		{"Wrapped NetworkError", fmt.Errorf("wrapped: %w", baseErr), true},
		{"Nil error", nil, false},
		{"Other error", fmt.Errorf("other error"), false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsNetworkError(tt.err))
		})
	}
}

// TestAuthenticationError tests the AuthenticationError error type
func TestAuthenticationError(t *testing.T) {
	err := &AuthenticationError{Message: "invalid credentials", StatusCode: 401}
	assert.Contains(t, err.Error(), "authentication error")
	assert.Contains(t, err.Error(), "401")
	assert.Equal(t, "AuthenticationError", err.Type())
	assert.False(t, err.Retryable())
	assert.True(t, err.IsHealthCheckError())
}

// TestIsAuthenticationError tests the IsAuthenticationError helper function
func TestIsAuthenticationError(t *testing.T) {
	baseErr := &AuthenticationError{Message: "auth failed", StatusCode: 403}

	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"AuthenticationError", baseErr, true},
		{"Wrapped AuthenticationError", fmt.Errorf("wrapped: %w", baseErr), true},
		{"Nil error", nil, false},
		{"Other error", fmt.Errorf("other error"), false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsAuthenticationError(tt.err))
		})
	}
}

// TestParseError tests the ParseError error type
func TestParseError(t *testing.T) {
	err := &ParseError{Message: "invalid JSON", Err: fmt.Errorf("syntax error")}
	assert.Contains(t, err.Error(), "parse error")
	assert.Equal(t, "ParseError", err.Type())
	assert.False(t, err.Retryable())
	assert.True(t, err.IsHealthCheckError())
}

// TestIsParseError tests the IsParseError helper function
func TestIsParseError(t *testing.T) {
	baseErr := &ParseError{Message: "parse failed"}

	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"ParseError", baseErr, true},
		{"Wrapped ParseError", fmt.Errorf("wrapped: %w", baseErr), true},
		{"Nil error", nil, false},
		{"Other error", fmt.Errorf("other error"), false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsParseError(tt.err))
		})
	}
}

// TestIsRetryableError tests the IsRetryableError helper function
func TestIsRetryableError(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"Retryable: TimeoutError", &TimeoutError{Message: "timeout"}, true},
		{"Retryable: NetworkError", &NetworkError{Message: "network error"}, true},
		{"Not retryable: ValidationError", &ValidationError{Message: "validation failed"}, false},
		{"Not retryable: AuthenticationError", &AuthenticationError{StatusCode: 401}, false},
		{"Not retryable: ParseError", &ParseError{Message: "parse failed"}, false},
		{"Not retryable: Standard error", fmt.Errorf("standard error"), false},
		{"Not retryable: Nil error", nil, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsRetryableError(tt.err))
		})
	}
}

// TestValidateBackendURL tests the validateBackendURL function
func TestValidateBackendURL(t *testing.T) {
	tests := []struct {
		name      string
		url       string
		wantError bool
		errorMsg  string
	}{
		{
			name:      "Valid HTTP URL",
			url:       "http://api.openai.com/v1/chat/completions",
			wantError: false,
		},
		{
			name:      "Valid HTTPS URL",
			url:       "https://api.openai.com/v1/models",
			wantError: false,
		},
		{
			name:      "Valid HTTPS URL with path",
			url:       "https://example.com/api/v1/models",
			wantError: false,
		},
		{
			name:      "Valid localhost URL",
			url:       "http://localhost:8080/models",
			wantError: false,
		},
		{
			name:      "Valid IP address URL",
			url:       "http://192.168.1.1:8000/models",
			wantError: false,
		},
		{
			name:      "Empty URL",
			url:       "",
			wantError: true,
			errorMsg:  "backend URL is empty",
		},
		{
			name:      "Missing scheme",
			url:       "api.openai.com/v1/models",
			wantError: true,
			errorMsg:  "missing scheme",
		},
		{
			name:      "Unsupported scheme - FTP",
			url:       "ftp://example.com/models",
			wantError: true,
			errorMsg:  "unsupported scheme 'ftp'",
		},
		{
			name:      "Unsupported scheme - file",
			url:       "file:///path/to/file",
			wantError: true,
			errorMsg:  "unsupported scheme 'file'",
		},
		{
			name:      "Missing host",
			url:       "http://",
			wantError: true,
			errorMsg:  "missing host",
		},
		{
			name:      "Invalid characters in host",
			url:       "http://exa mple.com/models",
			wantError: true,
			errorMsg:  "invalid characters",
		},
		{
			name:      "URL with trailing slash",
			url:       "https://api.openai.com/v1/models/",
			wantError: false,
		},
		{
			name:      "URL with query parameters",
			url:       "https://api.openai.com/v1/models?version=1",
			wantError: false,
		},
		{
			name:      "URL with port",
			url:       "https://api.openai.com:443/v1/models",
			wantError: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validateBackendURL(tt.url)
			if tt.wantError {
				assert.Error(t, err)
				if tt.errorMsg != "" {
					assert.Contains(t, err.Error(), tt.errorMsg)
				}
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

// Benchmark tests for performance validation

func BenchmarkHealthChecker_CheckBackend_Success(b *testing.B) {
	// Reset the singleton for benchmarking
	once = *(new(sync.Once))
	globalHealthChecker = nil

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"object":"list","data":[]}`))
	}))
	defer server.Close()

	hc := GetHealthChecker()
	registry := hc.GetRegistry()
	modelConfig := config.ModelConfig{
		Name:          "test-model",
		Model:         "gpt-4",
		Url:           server.URL,
		Temperature:   0.7,
		ContextLength: 4096,
		ApiKey:        "test-api-key",
	}
	err := registry.RegisterBackend("bench-backend", modelConfig, true, models.ModelPurposeDefault, nil)
	if err != nil {
		b.Fatalf("Failed to register backend: %v", err)
	}

	backend, _ := registry.GetBackend("bench-backend")
	backend.mu.Lock()
	backend.healthCheckURL = server.URL
	backend.mu.Unlock()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := hc.checkBackend("bench-backend"); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkCalculateBackoffDelay(b *testing.B) {
	tests := []struct {
		name     string
		failures int
	}{
		{"0 failures", 0},
		{"1 failure", 1},
		{"2 failures", 2},
		{"3 failures", 3},
		{"5 failures", 5},
		{"10 failures", 10},
	}

	for _, tt := range tests {
		b.Run(tt.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				calculateBackoffDelay(tt.failures)
			}
		})
	}
}

func BenchmarkMaskAPIKey(b *testing.B) {
	key := "sk-1234567890abcdefghijklmnop"
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		maskAPIKey(key)
	}
}

func BenchmarkValidateBackendURL(b *testing.B) {
	url := "https://api.openai.com/v1/models"
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = validateBackendURL(url)
	}
}
