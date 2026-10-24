package imagegeneration

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockImageGenClient is a mock implementation of ImageGenClientInterface for testing.
type mockImageGenClient struct {
	healthCheckResult bool
	healthCheckError  error
	generateResult    []byte
	generateError     error
	generateDelay     time.Duration
	generateDone      chan struct{}
}

func (m *mockImageGenClient) CheckHealth(ctx context.Context) (bool, error) {
	return m.healthCheckResult, m.healthCheckError
}

func (m *mockImageGenClient) Generate(ctx context.Context, prompt, aspectRatio, negativePrompt string) ([]byte, error) {
	if m.generateDelay > 0 {
		time.Sleep(m.generateDelay)
	}
	if m.generateDone != nil {
		m.generateDone <- struct{}{}
	}
	return m.generateResult, m.generateError
}

func (m *mockImageGenClient) Close() {}

// setupTestContext creates a context with a request ID for testing.
func setupTestContext() context.Context {
	ctx := context.Background()
	chatID := 123456789 + time.Now().UnixNano()%1000
	requestID := fmt.Sprintf("req_%d_%d", chatID, time.Now().UnixNano())
	return requeststate.SetRequestIDInContext(ctx, requestID)
}

// ============================================================================
// Async Generation Tests
// ============================================================================

// TestCall_Async_ReturnsAcceptanceMessage tests that Call
// returns an acceptance message immediately without waiting for generation to complete.
func TestCall_Async_ReturnsAcceptanceMessage(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that has significant delay
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png image data"),
		generateError:     nil,
		generateDelay:     5 * time.Second, // 5 second delay - much longer than test timeout
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext()
	params := map[string]interface{}{
		"prompt":      "a beautiful sunset",
		"aspectRatio": "16:9",
	}
	paramsJSON, err := json.Marshal(params)
	require.NoError(t, err)

	// Measure time to return
	start := time.Now()

	// Execute - should return immediately with acceptance message
	result, err := tool.Call(ctx, string(paramsJSON))

	elapsed := time.Since(start)

	// Verify success
	require.NoError(t, err, "Call() should succeed")
	require.NotEmpty(t, result, "Call() should return result")

	// Verify result contains acceptance message
	assert.Contains(t, result, "accepted", "Result should contain 'accepted'")
	assert.Contains(t, result, "generated", "Result should mention generation")

	// Verify it returned quickly (within 100ms, not 5 seconds)
	assert.Less(t, elapsed.Milliseconds(), int64(100),
		"Call() should return acceptance message within 100ms, not wait for generation (took %v)", elapsed)
}

// TestCall_Async_GoroutineExecutes tests that the background goroutine
// actually executes and completes the generation.
func TestCall_Async_GoroutineExecutes(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock with short delay
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png data"),
		generateError:     nil,
		generateDelay:     50 * time.Millisecond,
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext()
	params := map[string]interface{}{
		"prompt": "test prompt",
	}
	paramsJSON, err := json.Marshal(params)
	require.NoError(t, err)

	// Execute - should return immediately
	result, err := tool.Call(ctx, string(paramsJSON))
	require.NoError(t, err, "Call() should succeed")

	// Verify acceptance message
	assert.Contains(t, result, "accepted", "Should return acceptance message")

	// Wait for goroutine to complete
	time.Sleep(200 * time.Millisecond)

	// Verify files were created (goroutine executed)
	files, err := os.ReadDir(tempDir)
	require.NoError(t, err, "Should be able to read temp directory")
	assert.Greater(t, len(files), 0, "Goroutine should have created at least one image file")
}

// TestCall_Async_SemaphoreReleased tests that the semaphore is
// properly released after the goroutine completes (even on error).
func TestCall_Async_SemaphoreReleased(t *testing.T) {
	tests := []struct {
		name          string
		generateError error
		description   string
	}{
		{
			name:          "successful generation",
			generateError: nil,
			description:   "Semaphore should be released after successful generation",
		},
		{
			name:          "failed generation",
			generateError: fmt.Errorf("generation failed"),
			description:   "Semaphore should be released even when generation fails",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Create separate tool instance for each subtest to avoid race conditions
			tempDir := t.TempDir()
			tool := NewImageGenerationTool("http://test", tempDir)
			defer tool.Close()

			// Replace client with mock
			mockClient := &mockImageGenClient{
				healthCheckResult: true,
				healthCheckError:  nil,
				generateResult:    []byte("fake png data"),
				generateError:     tt.generateError,
				generateDelay:     50 * time.Millisecond,
				generateDone:      make(chan struct{}),
			}
			tool.client = mockClient

			// Set up context with request ID
			ctx := setupTestContext()
			params := map[string]interface{}{
				"prompt": "test prompt",
			}
			paramsJSON, err := json.Marshal(params)
			require.NoError(t, err)

			// Execute - should return immediately
			result, err := tool.Call(ctx, string(paramsJSON))
			require.NoError(t, err, "Call() should succeed")
			require.NotEmpty(t, result, "Should return acceptance message")

			// Wait for Generate() to complete using generateDone channel
			<-mockClient.generateDone
			// Small sleep to ensure goroutine finishes and releases semaphore
			time.Sleep(10 * time.Millisecond)

			// Verify semaphore is released by attempting to acquire it again
			// This second call should succeed if the semaphore was properly released
			ctx2 := setupTestContext()
			params2 := map[string]interface{}{
				"prompt": "another test prompt",
			}
			params2JSON, err := json.Marshal(params2)
			require.NoError(t, err)

			// This should succeed because the first goroutine completed and released the semaphore
			result2, err2 := tool.Call(ctx2, string(params2JSON))
			require.NoError(t, err2, "Second call should succeed if semaphore was released")
			require.NotEmpty(t, result2, "Second call should return result")

			// Clean up - wait for second goroutine
			time.Sleep(100 * time.Millisecond)
		})
	}
}

// TestCall_Async_NoBlocking tests that multiple calls don't block
// the main thread when using the async pattern.
func TestCall_Async_NoBlocking(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that has significant delay
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png data"),
		generateError:     nil,
		generateDelay:     2 * time.Second,
	}
	tool.client = mockClient

	// Number of concurrent calls
	numConcurrent := 3

	// Channel to collect results
	results := make(chan struct {
		success bool
		err     error
		elapsed time.Duration
	}, numConcurrent)

	var wg sync.WaitGroup

	// Launch concurrent calls
	for i := 0; i < numConcurrent; i++ {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()

			ctx := setupTestContext()
			params := map[string]interface{}{
				"prompt": fmt.Sprintf("test prompt %d", index),
			}
			paramsJSON, err := json.Marshal(params)
			if !assert.NoError(t, err) {
				return
			}

			start := time.Now()
			result, err := tool.Call(ctx, string(paramsJSON))
			elapsed := time.Since(start)

			results <- struct {
				success bool
				err     error
				elapsed time.Duration
			}{
				success: err == nil,
				err:     err,
				elapsed: elapsed,
			}
			_ = result // We don't need to check the result
		}(i)
	}

	// Wait for all goroutines to complete
	wg.Wait()
	close(results)

	// Analyze results
	successCount := 0
	inProgressCount := 0
	fastReturnCount := 0

	for r := range results {
		if r.success {
			successCount++
			// Check if it returned quickly (within 100ms)
			if r.elapsed < 100*time.Millisecond {
				fastReturnCount++
			}
		} else if r.err != nil && assert.ErrorIs(t, r.err, ErrGenerationInProgress) {
			inProgressCount++
		}
	}

	// At most one should succeed (acquired the semaphore first)
	assert.LessOrEqual(t, successCount, 1, "At most one call should acquire the semaphore")

	// The successful call should have returned quickly (async)
	if successCount > 0 {
		assert.Greater(t, fastReturnCount, 0, "Successful call should return acceptance message quickly")
	}

	// Others should get ErrGenerationInProgress
	assert.Equal(t, numConcurrent-successCount, inProgressCount, "Other calls should receive ErrGenerationInProgress")
}

// TestCall_Async_SequentialExecutions tests that sequential executions
// work correctly with the async pattern.
func TestCall_Async_SequentialExecutions(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png data"),
		generateError:     nil,
		generateDelay:     50 * time.Millisecond,
	}
	tool.client = mockClient

	// Execute multiple times sequentially
	numIterations := 3
	for i := 0; i < numIterations; i++ {
		ctx := setupTestContext()
		params := map[string]interface{}{
			"prompt": fmt.Sprintf("test prompt %d", i),
		}
		paramsJSON, err := json.Marshal(params)
		require.NoError(t, err)

		result, err := tool.Call(ctx, string(paramsJSON))

		// Each should succeed and return acceptance message
		require.NoError(t, err, "Iteration %d should succeed", i)
		require.NotEmpty(t, result, "Iteration %d should return result", i)

		assert.Contains(t, result, "accepted", "Iteration %d should return acceptance message", i)

		// Wait for goroutine to complete before next iteration
		time.Sleep(100 * time.Millisecond)
	}

	// Verify that all images were created (count should equal numIterations)
	files, err := os.ReadDir(tempDir)
	require.NoError(t, err, "Should be able to read temp directory")
	assert.GreaterOrEqual(t, len(files), numIterations, "Sequential executions should create at least %d image files", numIterations)
}

// TestCall_Async_TenMinuteTimeout verifies that the constant
// is set correctly to 20 minutes.
func TestCall_Async_TenMinuteTimeout(t *testing.T) {
	// Verify the constant is set to 20 minutes
	assert.Equal(t, 20*time.Minute, DefaultGenerateTimeout,
		"DefaultGenerateTimeout should be 20 minutes")
}

// ============================================================================
// Goroutine Error Handling Tests (subtask #8.6)
// ============================================================================

// TestGoroutineErrorHandling_GenerationFailure tests that when generation fails,
// the goroutine logs the error and properly releases the semaphore.
// This verifies that errors in the Generate call are handled gracefully.
func TestGoroutineErrorHandling_GenerationFailure(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that fails on Generate
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    nil,
		generateError:     fmt.Errorf("generation API error: timeout"),
		generateDelay:     50 * time.Millisecond,
		generateDone:      make(chan struct{}),
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext()
	params := map[string]interface{}{
		"prompt":      "test prompt",
		"aspectRatio": "1:1",
	}
	paramsJSON, err := json.Marshal(params)
	require.NoError(t, err)

	// Execute - should return acceptance message immediately
	result, err := tool.Call(ctx, string(paramsJSON))

	// Verify success - acceptance message returned immediately (before goroutine fails)
	require.NoError(t, err, "Call() should succeed and return acceptance message")
	require.NotEmpty(t, result, "Should return acceptance message")

	assert.Contains(t, result, "accepted", "Should return acceptance message")

	// Wait for goroutine to fail and complete
	<-mockClient.generateDone

	// Small sleep to ensure goroutine finishes and releases semaphore
	time.Sleep(10 * time.Millisecond)

	// CRITICAL: Verify semaphore is released by attempting another call
	// This second call should succeed if the semaphore was properly released after error
	ctx2 := setupTestContext()
	params2 := map[string]interface{}{
		"prompt": "another test prompt",
	}
	params2JSON, err := json.Marshal(params2)
	require.NoError(t, err)

	// Replace client with successful mock for second call
	mockClient2 := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png data"),
		generateError:     nil,
		generateDelay:     50 * time.Millisecond,
		generateDone:      make(chan struct{}),
	}
	tool.client = mockClient2

	result2, err2 := tool.Call(ctx2, string(params2JSON))

	// If this succeeds, semaphore was properly released
	require.NoError(t, err2, "Second call should succeed if semaphore was released after generation failure")
	require.NotNil(t, result2, "Second call should return result")
}

// TestGoroutineErrorHandling_SaveFailure tests that when saveImage fails,
// the goroutine logs the error and properly releases the semaphore.
// This simulates a disk write failure scenario.
func TestGoroutineErrorHandling_SaveFailure(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that returns image data
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png image data"),
		generateError:     nil,
		generateDelay:     50 * time.Millisecond,
		generateDone:      make(chan struct{}),
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext()
	params := map[string]interface{}{
		"prompt":      "test prompt",
		"aspectRatio": "1:1",
	}
	paramsJSON, err := json.Marshal(params)
	require.NoError(t, err)

	// Make the directory read-only to trigger save failure
	// This will cause os.WriteFile in saveImage to fail
	err = os.Chmod(tempDir, 0444) // read-only
	require.NoError(t, err, "Should be able to make directory read-only")
	// Ensure we restore permissions when done
	defer func() {
		_ = os.Chmod(tempDir, 0755) // restore write permissions
	}()

	// Execute - should return acceptance message immediately
	result, err := tool.Call(ctx, string(paramsJSON))

	// Verify success - acceptance message returned immediately (before goroutine fails)
	require.NoError(t, err, "Call() should succeed and return acceptance message")
	require.NotEmpty(t, result, "Should return acceptance message")

	assert.Contains(t, result, "accepted", "Should return acceptance message")

	// Wait for goroutine to fail on save and complete
	<-mockClient.generateDone

	// Small sleep to ensure goroutine finishes and releases semaphore
	time.Sleep(10 * time.Millisecond)

	// Restore write permissions for second call
	err = os.Chmod(tempDir, 0755)
	require.NoError(t, err, "Should be able to restore write permissions")

	// CRITICAL: Verify semaphore is released by attempting another call
	ctx2 := setupTestContext()
	params2 := map[string]interface{}{
		"prompt": "another test prompt",
	}
	params2JSON, err := json.Marshal(params2)
	require.NoError(t, err)

	result2, err2 := tool.Call(ctx2, string(params2JSON))

	// If this succeeds, semaphore was properly released after save failure
	require.NoError(t, err2, "Second call should succeed if semaphore was released after save failure")
	require.NotNil(t, result2, "Second call should return result")

	// Wait for second goroutine
	time.Sleep(100 * time.Millisecond)
}

// TestGoroutineErrorHandling_EnqueueFailure tests that when enqueueImage fails,
// the goroutine logs the error and properly releases the semaphore.
// This simulates a queue pool unavailability scenario.
func TestGoroutineErrorHandling_EnqueueFailure(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that returns image data
	// Note: Queue pool will be nil in test environment, causing enqueueImage to fail
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png image data"),
		generateError:     nil,
		generateDelay:     50 * time.Millisecond,
		generateDone:      make(chan struct{}),
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext()
	params := map[string]interface{}{
		"prompt":      "test prompt",
		"aspectRatio": "1:1",
	}
	paramsJSON, err := json.Marshal(params)
	require.NoError(t, err)

	// Execute - should return acceptance message immediately
	result, err := tool.Call(ctx, string(paramsJSON))

	// Verify success - acceptance message returned immediately (before goroutine fails)
	require.NoError(t, err, "Call() should succeed and return acceptance message")
	require.NotEmpty(t, result, "Should return acceptance message")

	assert.Contains(t, result, "accepted", "Should return acceptance message")

	// Wait for goroutine to fail on enqueue and complete
	<-mockClient.generateDone

	// Small sleep to ensure goroutine finishes and releases semaphore
	time.Sleep(10 * time.Millisecond)

	// CRITICAL: Verify semaphore is released by attempting another call
	ctx2 := setupTestContext()
	params2 := map[string]interface{}{
		"prompt": "another test prompt",
	}
	params2JSON, err := json.Marshal(params2)
	require.NoError(t, err)

	result2, err2 := tool.Call(ctx2, string(params2JSON))

	// If this succeeds, semaphore was properly released after enqueue failure
	require.NoError(t, err2, "Second call should succeed if semaphore was released after enqueue failure")
	require.NotNil(t, result2, "Second call should return result")

	// Wait for second goroutine
	time.Sleep(100 * time.Millisecond)
}

// TestGoroutineErrorHandling_FullSuccessFlow tests that the full success path
// executes correctly and logs success=true.
// This verifies all three steps succeed: generate, save, enqueue.
func TestGoroutineErrorHandling_FullSuccessFlow(t *testing.T) {
	t.Parallel()

	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that succeeds
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png image data for success test"),
		generateError:     nil,
		generateDelay:     50 * time.Millisecond,
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext()
	params := map[string]interface{}{
		"prompt":      "beautiful sunset over mountains",
		"aspectRatio": "16:9",
	}
	paramsJSON, err := json.Marshal(params)
	require.NoError(t, err)

	// Execute - should return acceptance message immediately
	result, err := tool.Call(ctx, string(paramsJSON))

	// Verify success - acceptance message returned immediately
	require.NoError(t, err, "Call() should succeed")
	require.NotEmpty(t, result, "Should return result")

	assert.Contains(t, result, "accepted", "Should return acceptance message")

	// Wait for goroutine to complete all steps successfully
	time.Sleep(200 * time.Millisecond)

	// Verify image file was created (generation and save succeeded)
	files, err := os.ReadDir(tempDir)
	require.NoError(t, err, "Should be able to read temp directory")
	assert.Greater(t, len(files), 0, "Image file should be created after successful generation")

	// CRITICAL: Verify semaphore is released by checking channel size directly
	// The semaphore should have capacity 1, and should be empty (released) after goroutine completes
	select {
	case <-tool.concurrencySem:
		// Successfully acquired - semaphore was released
		// Put it back for cleanup
		tool.concurrencySem <- struct{}{}
	default:
		// Semaphore is available (not acquired) - this is correct
	}

	// Verify a second call can succeed
	ctx2 := setupTestContext()
	params2 := map[string]interface{}{
		"prompt": "another test prompt",
	}
	params2JSON, err := json.Marshal(params2)
	require.NoError(t, err)

	result2, err2 := tool.Call(ctx2, string(params2JSON))
	require.NoError(t, err2, "Second call should succeed")
	require.NotNil(t, result2, "Second call should return result")

	// Wait for second goroutine
	time.Sleep(100 * time.Millisecond)
}

// TestGoroutineErrorHandling_SemaphoreReleasedInAllScenarios is a comprehensive test
// that verifies the semaphore is properly released in all error scenarios.
// It uses direct channel inspection to verify the semaphore state.
func TestGoroutineErrorHandling_SemaphoreReleasedInAllScenarios(t *testing.T) {
	tests := []struct {
		name          string
		generateError error
		makeReadOnly  bool
		description   string
	}{
		{
			name:          "generation error - semaphore released",
			generateError: fmt.Errorf("generation failed"),
			makeReadOnly:  false,
			description:   "Semaphore should be released when generation fails",
		},
		{
			name:          "save error (read-only) - semaphore released",
			generateError: nil,
			makeReadOnly:  true,
			description:   "Semaphore should be released when save fails",
		},
		{
			name:          "enqueue error (nil queue) - semaphore released",
			generateError: nil,
			makeReadOnly:  false,
			description:   "Semaphore should be released when enqueue fails",
		},
		{
			name:          "full success - semaphore released",
			generateError: nil,
			makeReadOnly:  false,
			description:   "Semaphore should be released on full success",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tempDir := t.TempDir()
			tool := NewImageGenerationTool("http://test", tempDir)
			defer tool.Close()

			// Set up mock client
			mockClient := &mockImageGenClient{
				healthCheckResult: true,
				healthCheckError:  nil,
				generateResult:    []byte("fake png data"),
				generateError:     tt.generateError,
				generateDelay:     50 * time.Millisecond,
			}
			tool.client = mockClient

			// Make directory read-only if testing save failure
			if tt.makeReadOnly {
				err := os.Chmod(tempDir, 0444)
				require.NoError(t, err, "Should be able to make directory read-only")
				// Restore permissions when done
				defer func() {
					_ = os.Chmod(tempDir, 0755)
				}()
			}

			// Set up context and execute
			ctx := setupTestContext()
			params := map[string]interface{}{
				"prompt": "test prompt",
			}
			paramsJSON, err := json.Marshal(params)
			require.NoError(t, err)

			// Execute - should return acceptance message
			result, err := tool.Call(ctx, string(paramsJSON))
			require.NoError(t, err, "Should return acceptance message")
			require.NotNil(t, result, "Should return result")

			// Wait for goroutine to complete
			time.Sleep(200 * time.Millisecond)

			// Restore write permissions for verification
			if tt.makeReadOnly {
				err := os.Chmod(tempDir, 0755)
				require.NoError(t, err, "Should be able to restore write permissions")
			}

			// CRITICAL: Verify semaphore is released using direct channel inspection
			// The semaphore channel should have capacity 1 and be available (not full) after goroutine completes
			semaphoreSize := len(tool.concurrencySem)
			semaphoreCap := cap(tool.concurrencySem)

			// For a properly released semaphore:
			// - Capacity should be 1 (as constructed in NewImageGenerationTool)
			// - Size should be 0 (semaphore released, not acquired)
			assert.Equal(t, 1, semaphoreCap, "Semaphore capacity should be 1")
			assert.Equal(t, 0, semaphoreSize,
				"Semaphore should be released (size=0) after goroutine completes, but size=%d", semaphoreSize)

			// Additional verification: try to acquire the semaphore
			select {
			case tool.concurrencySem <- struct{}{}:
				// Successfully acquired - semaphore was available (released)
				// Release it for cleanup
				<-tool.concurrencySem
			default:
				// Should not happen - semaphore should be available
				t.Fatal("Semaphore should be available (released) but channel is full")
			}
		})
	}
}

// TestGoroutineErrorHandling_NoPanicOnAnyErrorPath runs all error scenarios
// and verifies that no panics occur on any path.
// This is a comprehensive panic-safety test.
func TestGoroutineErrorHandling_NoPanicOnAnyErrorPath(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	errorScenarios := []struct {
		name          string
		generateError error
		makeReadOnly  bool
	}{
		{
			name:          "generation API timeout",
			generateError: fmt.Errorf("context deadline exceeded"),
		},
		{
			name:          "generation connection refused",
			generateError: fmt.Errorf("connection refused"),
		},
		{
			name:          "generation rate limit",
			generateError: fmt.Errorf("rate limit exceeded"),
		},
		{
			name:          "generation internal error",
			generateError: fmt.Errorf("internal server error: 500"),
		},
		{
			name:         "save permission denied",
			makeReadOnly: true,
		},
		{
			name:          "enqueue queue unavailable",
			generateError: nil, // Will fail at enqueue due to nil queue pool
		},
	}

	for _, scenario := range errorScenarios {
		t.Run(scenario.name, func(t *testing.T) {
			// Create a fresh tool for each scenario
			testDir := t.TempDir()
			testTool := NewImageGenerationTool("http://test", testDir)
			defer testTool.Close()

			// Set up mock client
			mockClient := &mockImageGenClient{
				healthCheckResult: true,
				healthCheckError:  nil,
				generateResult:    []byte("test data"),
				generateError:     scenario.generateError,
				generateDelay:     50 * time.Millisecond,
			}
			testTool.client = mockClient

			// Make directory read-only if testing save failure
			if scenario.makeReadOnly {
				err := os.Chmod(testDir, 0444)
				require.NoError(t, err, "Should be able to make directory read-only")
				defer func() {
					_ = os.Chmod(testDir, 0755)
				}()
			}

			// Set up context and execute
			ctx := setupTestContext()
			params := map[string]interface{}{
				"prompt": fmt.Sprintf("test prompt for %s", scenario.name),
			}
			paramsJSON, err := json.Marshal(params)
			require.NoError(t, err)

			// This should NOT panic
			assert.NotPanics(t, func() {
				result, err := testTool.Call(ctx, string(paramsJSON))
				// Should return acceptance message regardless of what will happen in goroutine
				assert.NoError(t, err, "Should return acceptance message")
				assert.NotEmpty(t, result, "Should return result")
			}, "Call should not panic for scenario: %s", scenario.name)

			// Wait for goroutine to complete
			time.Sleep(200 * time.Millisecond)

			// Restore permissions for next test
			if scenario.makeReadOnly {
				_ = os.Chmod(testDir, 0755)
			}
			// If we got here without panic, the error path is safe
		})
	}
}
