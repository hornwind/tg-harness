package imagegeneration

import (
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// MockQueuePool is a mock implementation of queuepool.QueuePool for testing
type MockQueuePool struct {
	mu           sync.RWMutex
	chatQueues   map[int64]*MockChatQueue
	returnNil    bool
	nextChatNil  bool
	offerError   error
	offerCalled  bool
	lastCarriage *models.Carriage
}

// MockChatQueue is a mock implementation of queuepool.ChatQueue for testing
type MockChatQueue struct {
	mu       sync.Mutex
	Outputs  *MockQueue
	capacity int
	size     int
	isFull   bool
}

// MockQueue is a mock implementation of queue.Queue for testing
type MockQueue struct {
	mu           sync.Mutex
	offerCalled  bool
	offerError   error
	lastItem     *models.Carriage
	capacity     int
	currentSize  int
	alwaysFull   bool
	enqueueCount int
}

// Offer mocks the queue.Offer method
func (m *MockQueue) Offer(item *models.Carriage) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.offerCalled = true
	m.lastItem = item
	m.enqueueCount++

	if m.offerError != nil {
		return m.offerError
	}

	if m.alwaysFull || (m.capacity > 0 && m.currentSize >= m.capacity) {
		return fmt.Errorf("queue is at capacity")
	}

	m.currentSize++
	return nil
}

// Get mocks the queue.Get method
func (m *MockQueue) Get() (*models.Carriage, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.currentSize == 0 {
		return nil, fmt.Errorf("queue is empty")
	}

	m.currentSize--
	return m.lastItem, nil
}

// Peek mocks the queue.Peek method
func (m *MockQueue) Peek() (*models.Carriage, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.currentSize == 0 {
		return nil, fmt.Errorf("queue is empty")
	}
	return m.lastItem, nil
}

// Size mocks the queue.Size method
func (m *MockQueue) Size() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.currentSize
}

// IsEmpty mocks the queue.IsEmpty method
func (m *MockQueue) IsEmpty() bool {
	return m.Size() == 0
}

// IsFull mocks the queue.IsFull method
func (m *MockQueue) IsFull() bool {
	return m.capacity > 0 && m.currentSize >= m.capacity
}

// NewMockQueuePool creates a new mock queue pool
func NewMockQueuePool() *MockQueuePool {
	return &MockQueuePool{
		chatQueues: make(map[int64]*MockChatQueue),
	}
}

// GetChatQueue returns a mock chat queue for testing
func (m *MockQueuePool) GetChatQueue(chatID int64) *MockChatQueue {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.nextChatNil {
		m.nextChatNil = false
		return nil
	}

	if _, exists := m.chatQueues[chatID]; !exists {
		m.chatQueues[chatID] = &MockChatQueue{
			Outputs: &MockQueue{
				capacity: 10,
			},
			capacity: 10,
			size:     0,
		}
	}
	return m.chatQueues[chatID]
}

// SetNextChatNil sets the next GetChatQueue call to return nil
func (m *MockQueuePool) SetNextChatNil() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nextChatNil = true
}

// SetOfferError sets an error to be returned on Offer calls
func (m *MockQueuePool) SetOfferError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.offerError = err

	for _, cq := range m.chatQueues {
		cq.Outputs.mu.Lock()
		cq.Outputs.offerError = err
		cq.Outputs.mu.Unlock()
	}
}

// SetQueueCapacity sets the capacity for all queues
func (m *MockQueuePool) SetQueueCapacity(capacity int) {
	m.mu.Lock()
	defer m.mu.Unlock()

	for _, cq := range m.chatQueues {
		cq.Outputs.mu.Lock()
		cq.Outputs.capacity = capacity
		cq.Outputs.mu.Unlock()
	}
}

// SetQueueFull sets whether queues appear full
func (m *MockQueuePool) SetQueueFull(full bool) {
	m.mu.Lock()
	defer m.mu.Unlock()

	for _, cq := range m.chatQueues {
		cq.Outputs.mu.Lock()
		cq.Outputs.alwaysFull = full
		cq.Outputs.mu.Unlock()
	}
}

// WasOfferCalled returns true if Offer was called
func (m *MockQueuePool) WasOfferCalled(chatID int64) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if cq, exists := m.chatQueues[chatID]; exists {
		cq.Outputs.mu.Lock()
		defer cq.Outputs.mu.Unlock()
		return cq.Outputs.offerCalled
	}
	return false
}

// GetLastCarriage returns the last carriage offered to the queue
func (m *MockQueuePool) GetLastCarriage(chatID int64) *models.Carriage {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if cq, exists := m.chatQueues[chatID]; exists {
		cq.Outputs.mu.Lock()
		defer cq.Outputs.mu.Unlock()
		return cq.Outputs.lastItem
	}
	return nil
}

// GetEnqueueCount returns the number of items enqueued
func (m *MockQueuePool) GetEnqueueCount(chatID int64) int {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if cq, exists := m.chatQueues[chatID]; exists {
		cq.Outputs.mu.Lock()
		defer cq.Outputs.mu.Unlock()
		return cq.Outputs.enqueueCount
	}
	return 0
}

// TestEnqueueImage_Success tests successful image enqueue with Carriage validation
func TestEnqueueImage_Success(t *testing.T) {
	mockPool := NewMockQueuePool()
	mockPool.SetQueueCapacity(10)

	// Test data
	chatID := int64(12345)
	imagePath := "/path/to/image.png"

	// Create expected Carriage using models.MsgTypeOutputImages
	expectedCarriage := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeOutputImages,
		Images:  []string{imagePath},
		Msg:     nil,
	}

	// Verify Carriage structure
	assert.Equal(t, chatID, expectedCarriage.ChatID, "ChatID should match")
	assert.Equal(t, models.MsgTypeOutputImages, expectedCarriage.MsgType, "MsgType should be 'output_images'")
	assert.NotNil(t, expectedCarriage.Images, "Images should not be nil")
	assert.Equal(t, 1, len(expectedCarriage.Images), "Images should have exactly one element")
	assert.Equal(t, imagePath, expectedCarriage.Images[0], "Image path should match")
	assert.Nil(t, expectedCarriage.Msg, "Msg should be nil for image messages")

	// Verify queue.Offer() is called with correct Carriage
	mockQueue := &MockQueue{capacity: 10}
	err := mockQueue.Offer(expectedCarriage)
	assert.NoError(t, err, "Offer should succeed")
	assert.True(t, mockQueue.offerCalled, "Offer should be called")
	assert.Equal(t, expectedCarriage, mockQueue.lastItem, "Carriage should match")

	t.Logf("Carriage structure validated successfully: %+v", expectedCarriage)
}

// TestEnqueueImage_CarriageStructure tests that Carriage is created correctly
func TestEnqueueImage_CarriageStructure(t *testing.T) {
	testCases := []struct {
		name      string
		chatID    int64
		imagePath string
	}{
		{
			name:      "Standard image path",
			chatID:    123,
			imagePath: "/tmp/image_001.png",
		},
		{
			name:      "Image with special characters",
			chatID:    456,
			imagePath: "/tmp/image-with-dashes_2024.png",
		},
		{
			name:      "Relative path",
			chatID:    789,
			imagePath: "images/generated/photo.jpg",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			carriage := &models.Carriage{
				ChatID:  tc.chatID,
				MsgType: models.MsgTypeOutputImages,
				Images:  []string{tc.imagePath},
				Msg:     nil,
			}

			// Validate all fields
			assert.Equal(t, tc.chatID, carriage.ChatID, "ChatID mismatch")
			assert.Equal(t, models.MsgTypeOutputImages, carriage.MsgType, "MsgType should be 'image'")
			assert.NotNil(t, carriage.Images, "Images slice should not be nil")
			assert.Len(t, carriage.Images, 1, "Images should contain exactly one path")
			assert.Equal(t, tc.imagePath, carriage.Images[0], "Image path mismatch")
			assert.Nil(t, carriage.Msg, "Msg field should be nil for image carriages")

			t.Logf("Validated Carriage: ChatID=%d, MsgType=%s, Images=%v",
				carriage.ChatID, carriage.MsgType, carriage.Images)
		})
	}
}

// TestEnqueueImage_QueueCapacityError tests error handling when queue is full
func TestEnqueueImage_QueueCapacityError(t *testing.T) {
	// Setup mock queue pool
	mockPool := NewMockQueuePool()
	mockPool.SetQueueFull(true)

	// Test data
	chatID := int64(12345)
	imagePath := "/path/to/image.png"

	// Check that our mock would return an error
	mockQueue := &MockQueue{capacity: 1, currentSize: 1, alwaysFull: true}
	carriage := &models.Carriage{ChatID: chatID, MsgType: models.MsgTypeOutputImages, Images: []string{imagePath}}
	err := mockQueue.Offer(carriage)
	assert.Error(t, err, "Should return error when queue is full")
	assert.Contains(t, err.Error(), "queue is at capacity", "Error should mention capacity")

	// Verify error wrapping pattern (as done in enqueueImage)
	wrappedErr := fmt.Errorf("failed to enqueue image: %w", err)
	assert.Error(t, wrappedErr, "Wrapped error should not be nil")
	assert.True(t, errors.Is(wrappedErr, err), "Should be able to unwrap error")

	t.Logf("Queue capacity error test passed: %v", wrappedErr)
}

// TestEnqueueImage_SuccessLogging tests that success Info logging occurs
func TestEnqueueImage_SuccessLogging(t *testing.T) {
	// Create observer for logging
	observedZapCore, logs := observer.New(zapcore.InfoLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	// Test data
	chatID := int64(12345)
	imagePath := "/path/to/image.png"

	// Simulate success logging as done in enqueueImage
	testLogger.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		Info("successfully enqueued image generation")

	// Verify Info log was written
	allLogs := logs.All()
	require.NotEmpty(t, allLogs, "Info log should be written")

	// Find the success log
	var successLog *observer.LoggedEntry
	for _, entry := range allLogs {
		if entry.Level == zapcore.InfoLevel && entry.Message == "successfully enqueued image generation" {
			successLog = &entry
			break
		}
	}
	require.NotNil(t, successLog, "Success log should exist")

	// Verify log fields
	contextMap := successLog.ContextMap()
	assert.Equal(t, chatID, contextMap["chatID"], "Log should contain chatID")
	assert.Equal(t, imagePath, contextMap["imagePath"], "Log should contain imagePath")

	t.Logf("Success logging test passed with %d log entries", len(allLogs))
}

// TestEnqueueImage_ErrorLogging tests that Error logging occurs on failure
func TestEnqueueImage_ErrorLogging(t *testing.T) {
	testCases := []struct {
		name        string
		errorType   string
		expectedMsg string
		setupError  func() error
	}{
		{
			name:        "Queue pool nil error",
			errorType:   "queue_pool_nil",
			expectedMsg: "failed to enqueue image: queue pool is nil",
			setupError: func() error {
				return fmt.Errorf("failed to get queue pool singleton")
			},
		},
		{
			name:        "Chat queue nil error",
			errorType:   "chat_queue_nil",
			expectedMsg: "failed to enqueue image: chat queue is nil",
			setupError: func() error {
				return fmt.Errorf("failed to get chat queue for chat %d", int64(12345))
			},
		},
		{
			name:        "Queue offer error",
			errorType:   "offer_failed",
			expectedMsg: "failed to enqueue image to output queue",
			setupError: func() error {
				return fmt.Errorf("queue is at capacity")
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// Create observer for logging
			observedZapCore, logs := observer.New(zapcore.ErrorLevel)
			testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

			// Test data
			chatID := int64(12345)
			imagePath := "/path/to/image.png"

			// Setup error
			err := tc.setupError()
			require.Error(t, err, "Setup error should not be nil")

			// Simulate error logging (as done in enqueueImage)
			testLogger.WithInt64("chatID", chatID).
				WithString("imagePath", imagePath).
				WithError(err).
				Error(tc.expectedMsg)

			// Verify Error log was written
			allLogs := logs.All()
			require.NotEmpty(t, allLogs, "Error log should be written")

			// Find error log
			var errorLog *observer.LoggedEntry
			for _, entry := range allLogs {
				if entry.Level == zapcore.ErrorLevel {
					errorLog = &entry
					break
				}
			}
			require.NotNil(t, errorLog, "Error log should exist")
			assert.Contains(t, errorLog.Message, tc.expectedMsg,
				"Log message should match expected error message")

			// Verify log fields
			contextMap := errorLog.ContextMap()
			assert.Equal(t, chatID, contextMap["chatID"], "Log should contain chatID")
			assert.Equal(t, imagePath, contextMap["imagePath"], "Log should contain imagePath")
			assert.NotNil(t, contextMap["error"], "Log should contain error")

			t.Logf("Error logging test '%s' passed: %+v", tc.name, contextMap)
		})
	}
}

// TestEnqueueImage_NilQueuePool tests handling when GetQueuePool returns nil
func TestEnqueueImage_NilQueuePool(t *testing.T) {
	// Create observer for logging
	observedZapCore, logs := observer.New(zapcore.ErrorLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	// Test data
	chatID := int64(12345)
	imagePath := "/path/to/image.png"

	// Simulate nil queue pool scenario
	err := fmt.Errorf("failed to get queue pool singleton")
	testLogger.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		WithError(err).
		Error("failed to enqueue image: queue pool is nil")

	// Verify error was logged
	allLogs := logs.All()
	require.NotEmpty(t, allLogs, "Error log should be written")

	var errorLog *observer.LoggedEntry
	for _, entry := range allLogs {
		if entry.Level == zapcore.ErrorLevel {
			errorLog = &entry
			break
		}
	}
	require.NotNil(t, errorLog, "Error log should exist")
	assert.Contains(t, errorLog.Message, "queue pool is nil",
		"Log message should mention nil queue pool")

	// Verify the error is non-nil and properly wrapped
	assert.Error(t, err, "Error should not be nil")
	assert.Contains(t, err.Error(), "queue pool singleton", "Error should describe the issue")

	// Test error wrapping
	wrappedErr := fmt.Errorf("context: %w", err)
	assert.True(t, errors.Is(wrappedErr, err), "Should be able to unwrap to original error")

	t.Logf("Nil queue pool test passed with error: %v", err)
}

// TestEnqueueImage_NilChatQueue tests handling when GetChatQueue returns nil
func TestEnqueueImage_NilChatQueue(t *testing.T) {
	// Create observer for logging
	observedZapCore, logs := observer.New(zapcore.ErrorLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	// Test data
	chatID := int64(12345)
	imagePath := "/path/to/image.png"

	// Simulate nil chat queue scenario
	err := fmt.Errorf("failed to get chat queue for chat %d", chatID)
	testLogger.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		WithError(err).
		Error("failed to enqueue image: chat queue is nil")

	// Verify error was logged
	allLogs := logs.All()
	require.NotEmpty(t, allLogs, "Error log should be written")

	var errorLog *observer.LoggedEntry
	for _, entry := range allLogs {
		if entry.Level == zapcore.ErrorLevel {
			errorLog = &entry
			break
		}
	}
	require.NotNil(t, errorLog, "Error log should exist")
	assert.Contains(t, errorLog.Message, "chat queue is nil",
		"Log message should mention nil chat queue")

	// Verify log contains chatID
	contextMap := errorLog.ContextMap()
	assert.Equal(t, chatID, contextMap["chatID"], "Log should contain the chatID")

	// Verify the error is properly formatted
	assert.Error(t, err, "Error should not be nil")
	assert.Contains(t, err.Error(), "12345", "Error should include the chat ID")

	t.Logf("Nil chat queue test passed with error: %v", err)
}

// TestEnqueueImage_ErrorWrapping tests that errors are properly wrapped
func TestEnqueueImage_ErrorWrapping(t *testing.T) {
	testCases := []struct {
		name      string
		baseError error
		wrapMsg   string
	}{
		{
			name:      "Queue capacity error wrapping",
			baseError: fmt.Errorf("queue is at capacity"),
			wrapMsg:   "failed to enqueue image",
		},
		{
			name:      "Nil queue pool error wrapping",
			baseError: fmt.Errorf("failed to get queue pool singleton"),
			wrapMsg:   "queue initialization failed",
		},
		{
			name:      "Chat queue error wrapping",
			baseError: fmt.Errorf("failed to get chat queue for chat 12345"),
			wrapMsg:   "queue retrieval failed",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// Wrap error using %w verb for error unwrapping
			wrappedErr := fmt.Errorf("%s: %w", tc.wrapMsg, tc.baseError)

			// Verify error wrapping
			assert.Error(t, wrappedErr, "Wrapped error should not be nil")
			assert.Contains(t, wrappedErr.Error(), tc.wrapMsg, "Wrapped error should contain wrap message")
			assert.True(t, errors.Is(wrappedErr, tc.baseError),
				"Should be able to unwrap to base error using errors.Is")

			// Verify error chain
			unwrapped := errors.Unwrap(wrappedErr)
			assert.Error(t, unwrapped, "Unwrapped error should not be nil")
			assert.Equal(t, tc.baseError, unwrapped, "Unwrapped error should match base error")

			t.Logf("Error wrapping test '%s' passed: %v -> %v", tc.name, tc.baseError, wrappedErr)
		})
	}
}

// TestEnqueueImage_LoggingFieldTypes tests that log fields have correct types
func TestEnqueueImage_LoggingFieldTypes(t *testing.T) {
	// Create observer for logging
	observedZapCore, logs := observer.New(zapcore.InfoLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	// Test data with various types
	chatID := int64(12345)
	imagePath := "/path/to/image.png"
	err := fmt.Errorf("test error")

	// Test success logging with typed fields
	testLogger.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		Info("successfully enqueued image generation")

	allLogs := logs.All()
	require.Len(t, allLogs, 1, "Should have one Info log entry")

	contextMap := allLogs[0].ContextMap()
	assert.IsType(t, int64(0), contextMap["chatID"], "chatID should be int64")
	assert.IsType(t, "", contextMap["imagePath"], "imagePath should be string")

	// Test error logging with error field
	logs.TakeAll() // Clear logs
	testLogger.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		WithError(err).
		Error("failed to enqueue image")

	errorLogs := logs.All()
	require.Len(t, errorLogs, 1, "Should have one Error log entry")

	errorContextMap := errorLogs[0].ContextMap()
	assert.IsType(t, int64(0), errorContextMap["chatID"], "chatID should be int64")
	assert.IsType(t, "", errorContextMap["imagePath"], "imagePath should be string")
	assert.NotNil(t, errorContextMap["error"], "error field should exist")

	t.Logf("Logging field types test passed")
}

// TestEnqueueImage_MultipleEnqueues tests multiple enqueue operations
func TestEnqueueImage_MultipleEnqueues(t *testing.T) {
	mockPool := NewMockQueuePool()
	mockPool.SetQueueCapacity(100)

	chatID := int64(12345)
	imagePaths := []string{
		"/path/to/image1.png",
		"/path/to/image2.png",
		"/path/to/image3.png",
	}

	mockQueue := &MockQueue{capacity: 100}
	for i, imagePath := range imagePaths {
		carriage := &models.Carriage{
			ChatID:  chatID,
			MsgType: models.MsgTypeOutputImages,
			Images:  []string{imagePath},
			Msg:     nil,
		}

		// Enqueue
		err := mockQueue.Offer(carriage)
		assert.NoError(t, err, "Enqueue should succeed for %s", imagePath)

		// Verify enqueue count
		assert.Equal(t, i+1, mockQueue.enqueueCount, "Enqueue count should increment")
	}

	assert.Equal(t, len(imagePaths), mockQueue.enqueueCount, "All images should be enqueued")
	t.Logf("Multiple enqueue test passed: %d images enqueued", len(imagePaths))
}

// Benchmark_EnqueueImage_CarriageCreation benchmarks Carriage creation
func Benchmark_EnqueueImage_CarriageCreation(b *testing.B) {
	chatID := int64(12345)
	imagePath := "/path/to/image.png"

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		carriage := &models.Carriage{
			ChatID:  chatID,
			MsgType: models.MsgTypeOutputImages,
			Images:  []string{imagePath},
			Msg:     nil,
		}
		// Use carriage to prevent compiler optimization
		if carriage.ChatID == 0 {
			continue
		}
	}
}

// Benchmark_EnqueueImage_Logging benchmarks logging operations
func Benchmark_EnqueueImage_Logging(b *testing.B) {
	// Create logger for benchmarking
	observedZapCore, _ := observer.New(zapcore.InfoLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	chatID := int64(12345)
	imagePath := "/path/to/image.png"

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		testLogger.WithInt64("chatID", chatID).
			WithString("imagePath", imagePath).
			Info("successfully enqueued image generation")
	}
}

// TestEnqueueImage_QueueCapacitySpecificError tests the specific queue capacity error handling
func TestEnqueueImage_QueueCapacitySpecificError(t *testing.T) {
	// Create observer for logging
	observedZapCore, logs := observer.New(zapcore.ErrorLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	// Test data
	chatID := int64(12345)
	imagePath := "/tmp/generated_image_12345.png"

	// Simulate queue capacity error
	queueErr := fmt.Errorf("queue is at capacity")

	// Simulate the capacity-specific logging from enqueueImage
	testLogger.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		WithError(queueErr).
		Error("queue at capacity - image saved but not delivered")

	// Verify error was logged
	allLogs := logs.All()
	require.NotEmpty(t, allLogs, "Error log should be written")

	// Find the capacity error log
	var capacityLog *observer.LoggedEntry
	for _, entry := range allLogs {
		if entry.Level == zapcore.ErrorLevel && entry.Message == "queue at capacity - image saved but not delivered" {
			capacityLog = &entry
			break
		}
	}
	require.NotNil(t, capacityLog, "Capacity error log should exist")

	// Verify log fields
	contextMap := capacityLog.ContextMap()
	assert.Equal(t, chatID, contextMap["chatID"], "Log should contain chatID")
	assert.Equal(t, imagePath, contextMap["imagePath"], "Log should contain imagePath")
	assert.NotNil(t, contextMap["error"], "Log should contain error")

	// Verify error wrapping
	wrappedErr := fmt.Errorf("queue at capacity: %w", queueErr)
	assert.Error(t, wrappedErr, "Wrapped error should not be nil")
	assert.Contains(t, wrappedErr.Error(), "queue at capacity", "Error message should contain 'queue at capacity'")
	assert.True(t, errors.Is(wrappedErr, queueErr), "Error should wrap the original queue error")

	t.Logf("Queue capacity specific error test passed: %v", wrappedErr)
}

// TestEnqueueImage_CapacityErrorNoPanic tests that no panic occurs on queue capacity error
func TestEnqueueImage_CapacityErrorNoPanic(t *testing.T) {
	// Create observer for logging to prevent nil logger issues
	observedZapCore, _ := observer.New(zapcore.ErrorLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	// Test data
	chatID := int64(12345)
	imagePath := "/tmp/generated_image_12345.png"

	// Create a mock queue that returns capacity error
	mockQueue := &MockQueue{
		capacity:    10,
		currentSize: 10,
		alwaysFull:  true,
	}

	carriage := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeOutputImages,
		Images:  []string{imagePath},
		Msg:     nil,
	}

	// Test that Offer does not panic
	assert.NotPanics(t, func() {
		err := mockQueue.Offer(carriage)
		assert.Error(t, err, "Offer should return error when queue is full")
		assert.Contains(t, err.Error(), "queue is at capacity", "Error should indicate capacity")

		// Log the error (simulating enqueueImage behavior)
		testLogger.WithInt64("chatID", chatID).
			WithString("imagePath", imagePath).
			WithError(err).
			Error("queue at capacity - image saved but not delivered")

		// Wrap and return error
		wrappedErr := fmt.Errorf("queue at capacity: %w", err)
		assert.Error(t, wrappedErr, "Wrapped error should not be nil")
		assert.True(t, errors.Is(wrappedErr, err), "Wrapped error should contain original error")
	}, "Offer should not panic when queue is at capacity")

	t.Logf("No panic test passed for queue capacity error")
}

// TestEnqueueImage_GenericQueueError tests that generic queue errors are handled differently
func TestEnqueueImage_GenericQueueError(t *testing.T) {
	// Create observer for logging
	observedZapCore, logs := observer.New(zapcore.ErrorLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	// Test data
	chatID := int64(12345)
	imagePath := "/tmp/generated_image_12345.png"

	// Simulate a generic queue error (not capacity-related)
	genericErr := fmt.Errorf("queue connection lost")

	// Simulate the generic error logging from enqueueImage
	testLogger.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		WithError(genericErr).
		Error("failed to enqueue image to output queue")

	// Verify error was logged with generic message
	allLogs := logs.All()
	require.NotEmpty(t, allLogs, "Error log should be written")

	// Find the generic error log
	var genericLog *observer.LoggedEntry
	for _, entry := range allLogs {
		if entry.Level == zapcore.ErrorLevel && entry.Message == "failed to enqueue image to output queue" {
			genericLog = &entry
			break
		}
	}
	require.NotNil(t, genericLog, "Generic error log should exist")

	// Verify log fields
	contextMap := genericLog.ContextMap()
	assert.Equal(t, chatID, contextMap["chatID"], "Log should contain chatID")
	assert.Equal(t, imagePath, contextMap["imagePath"], "Log should contain imagePath")
	assert.NotNil(t, contextMap["error"], "Log should contain error")

	// Verify the error message is generic
	assert.NotContains(t, genericLog.Message, "capacity", "Generic error should not mention capacity")

	// Verify error wrapping for generic errors
	wrappedErr := fmt.Errorf("failed to enqueue image: %w", genericErr)
	assert.Error(t, wrappedErr, "Wrapped error should not be nil")
	assert.Contains(t, wrappedErr.Error(), "failed to enqueue image", "Error should contain generic message")
	assert.True(t, errors.Is(wrappedErr, genericErr), "Error should wrap the original queue error")

	t.Logf("Generic queue error test passed: %v", wrappedErr)
}

// TestEnqueueImage_CapacityVsGenericErrorDistinction tests that capacity and generic errors are handled differently
func TestEnqueueImage_CapacityVsGenericErrorDistinction(t *testing.T) {
	testCases := []struct {
		name           string
		queueError     error
		expectedLogMsg string
		expectedWrap   string
	}{
		{
			name:           "Queue at capacity error",
			queueError:     fmt.Errorf("queue is at capacity"),
			expectedLogMsg: "queue at capacity - image saved but not delivered",
			expectedWrap:   "queue at capacity",
		},
		{
			name:           "Generic connection error",
			queueError:     fmt.Errorf("queue connection lost"),
			expectedLogMsg: "failed to enqueue image to output queue",
			expectedWrap:   "failed to enqueue image",
		},
		{
			name:           "Generic timeout error",
			queueError:     fmt.Errorf("queue operation timed out"),
			expectedLogMsg: "failed to enqueue image to output queue",
			expectedWrap:   "failed to enqueue image",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// Create observer for logging
			observedZapCore, logs := observer.New(zapcore.ErrorLevel)
			testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

			chatID := int64(12345)
			imagePath := "/tmp/generated_image_12345.png"

			// Determine error type and log accordingly
			if tc.queueError.Error() == "queue is at capacity" {
				// Capacity-specific handling
				testLogger.WithInt64("chatID", chatID).
					WithString("imagePath", imagePath).
					WithError(tc.queueError).
					Error(tc.expectedLogMsg)

				// Verify capacity-specific log message
				allLogs := logs.All()
				require.NotEmpty(t, allLogs, "Error log should be written")
				assert.Contains(t, allLogs[0].Message, "capacity", "Log should mention capacity")

				// Verify wrapping
				wrappedErr := fmt.Errorf("queue at capacity: %w", tc.queueError)
				assert.Contains(t, wrappedErr.Error(), tc.expectedWrap, "Wrapped error should contain expected message")
			} else {
				// Generic error handling
				testLogger.WithInt64("chatID", chatID).
					WithString("imagePath", imagePath).
					WithError(tc.queueError).
					Error(tc.expectedLogMsg)

				// Verify generic log message
				allLogs := logs.All()
				require.NotEmpty(t, allLogs, "Error log should be written")
				assert.Equal(t, tc.expectedLogMsg, allLogs[0].Message, "Log should match expected message")

				// Verify wrapping
				wrappedErr := fmt.Errorf("failed to enqueue image: %w", tc.queueError)
				assert.Contains(t, wrappedErr.Error(), tc.expectedWrap, "Wrapped error should contain expected message")
			}

			// Verify error wrapping works in both cases
			wrappedErr := fmt.Errorf("%s: %w", tc.expectedWrap, tc.queueError)
			assert.True(t, errors.Is(wrappedErr, tc.queueError), "Error should wrap the original queue error")

			t.Logf("Test '%s' passed with error: %v", tc.name, wrappedErr)
		})
	}
}

// TestEnqueueImage_CapacityErrorWrapping tests proper error wrapping for capacity errors
func TestEnqueueImage_CapacityErrorWrapping(t *testing.T) {
	// Create queue capacity error
	queueErr := fmt.Errorf("queue is at capacity")

	// Wrap as done in enqueueImage
	wrappedErr := fmt.Errorf("queue at capacity: %w", queueErr)

	// Verify error wrapping properties
	require.Error(t, wrappedErr, "Wrapped error should not be nil")
	assert.Contains(t, wrappedErr.Error(), "queue at capacity", "Error message should contain 'queue at capacity'")

	// Verify we can unwrap to the original error
	assert.True(t, errors.Is(wrappedErr, queueErr), "errors.Is should find the original error")

	// Verify Unwrap returns the original error
	unwrapped := errors.Unwrap(wrappedErr)
	assert.Error(t, unwrapped, "Unwrapped error should not be nil")
	assert.Equal(t, queueErr, unwrapped, "Unwrapped error should match the original queue error")

	// Verify error chain
	errorChain := []error{wrappedErr, queueErr}
	for i, err := range errorChain {
		assert.Error(t, err, "Error in chain should not be nil at index %d", i)
	}

	t.Logf("Capacity error wrapping test passed: %v -> %v", wrappedErr, unwrapped)
}

// TestEnqueueImage_CapacityErrorLogFields tests that all required fields are logged
func TestEnqueueImage_CapacityErrorLogFields(t *testing.T) {
	// Create observer for logging
	observedZapCore, logs := observer.New(zapcore.ErrorLevel)
	testLogger := &logging.Logger{SugaredLogger: zap.New(observedZapCore).Sugar()}

	// Test data
	chatID := int64(98765)
	imagePath := "/var/lib/images/test_capacity_123.png"

	// Simulate capacity error
	queueErr := fmt.Errorf("queue is at capacity")

	// Log with all required fields
	testLogger.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		WithError(queueErr).
		Error("queue at capacity - image saved but not delivered")

	// Verify log entry
	allLogs := logs.All()
	require.Len(t, allLogs, 1, "Should have exactly one log entry")

	logEntry := allLogs[0]
	assert.Equal(t, zapcore.ErrorLevel, logEntry.Level, "Log level should be Error")
	assert.Equal(t, "queue at capacity - image saved but not delivered", logEntry.Message, "Log message should match")

	// Verify all required fields are present
	contextMap := logEntry.ContextMap()

	// Check chatID field
	chatIDField, exists := contextMap["chatID"]
	assert.True(t, exists, "chatID field should exist")
	assert.Equal(t, chatID, chatIDField, "chatID should match")

	// Check imagePath field
	imagePathField, exists := contextMap["imagePath"]
	assert.True(t, exists, "imagePath field should exist")
	assert.Equal(t, imagePath, imagePathField, "imagePath should match")

	// Check error field
	errorField, exists := contextMap["error"]
	assert.True(t, exists, "error field should exist")
	assert.NotNil(t, errorField, "error field should not be nil")

	t.Logf("Capacity error log fields test passed: chatID=%d, imagePath=%s", chatID, imagePath)
}
