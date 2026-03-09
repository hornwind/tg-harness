package mocks

import (
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
)

// MockQueueIntegration provides a mock implementation of queue integration for testing
// Implements MockQueueIntegration interface from contracts/test-interfaces.md
type MockQueueIntegration struct {
	mu sync.RWMutex

	// Queue storage by chat ID
	queues     map[int64]*MockChatQueue
	capacities map[int64]int

	// Message tracking
	allSubmissions []MockQueueSubmission
	allRetrievals  []MockQueueRetrieval

	// Mock control
	nextError    error
	sendError    error
	receiveError error
	errorCount   int
	maxErrors    int
	alwaysFull   bool
	dropMessages bool
	autoProcess  bool
	processDelay time.Duration

	// Statistics
	totalSubmissions int64
	totalRetrievals  int64
	totalDropped     int64
}

// MockChatQueue represents a mock queue for a specific chat
type MockChatQueue struct {
	mu        sync.RWMutex
	ChatID    int64
	Messages  []*models.Carriage
	Capacity  int
	Dropped   int64
	Processed int64
}

// MockQueueSubmission represents a message submitted to the queue
type MockQueueSubmission struct {
	ChatID    int64
	Message   *models.Carriage
	Timestamp time.Time
	Error     error
	Accepted  bool
}

// MockQueueRetrieval represents a message retrieved from the queue
type MockQueueRetrieval struct {
	ChatID    int64
	Message   *models.Carriage
	Timestamp time.Time
	Error     error
	WaitTime  time.Duration
	QueueSize int
}

// NewMockQueueIntegration creates a new mock queue integration
func NewMockQueueIntegration() *MockQueueIntegration {
	return &MockQueueIntegration{
		queues:         make(map[int64]*MockChatQueue),
		capacities:     make(map[int64]int),
		allSubmissions: make([]MockQueueSubmission, 0),
		allRetrievals:  make([]MockQueueRetrieval, 0),
		autoProcess:    false,
		processDelay:   0,
	}
}

// SendMessageToQueue simulates sending a message to the queue
func (m *MockQueueIntegration) SendMessageToQueue(chatID int64, msg *models.Carriage) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	startTime := time.Now()

	if m.shouldError() {
		submission := MockQueueSubmission{
			ChatID:    chatID,
			Message:   msg,
			Timestamp: startTime,
			Error:     m.sendError,
			Accepted:  false,
		}
		m.allSubmissions = append(m.allSubmissions, submission)
		return m.sendError
	}

	// Get or create queue for chat
	queue, exists := m.queues[chatID]
	if !exists {
		capacity := m.capacities[chatID]
		if capacity == 0 {
			capacity = 10 // Default capacity
		}
		queue = &MockChatQueue{
			ChatID:   chatID,
			Messages: make([]*models.Carriage, 0),
			Capacity: capacity,
		}
		m.queues[chatID] = queue
	}

	// Check if queue is full
	if m.alwaysFull || len(queue.Messages) >= queue.Capacity {
		if m.dropMessages {
			queue.Dropped++
			m.totalDropped++
			submission := MockQueueSubmission{
				ChatID:    chatID,
				Message:   msg,
				Timestamp: startTime,
				Error:     &MockQueueError{Type: "queue_full", Message: "Queue is full"},
				Accepted:  false,
			}
			m.allSubmissions = append(m.allSubmissions, submission)
			return &MockQueueError{Type: "queue_full", Message: "Queue is full"}
		}
	}

	// Add message to queue
	queue.Messages = append(queue.Messages, msg)
	m.totalSubmissions++

	submission := MockQueueSubmission{
		ChatID:    chatID,
		Message:   msg,
		Timestamp: startTime,
		Error:     nil,
		Accepted:  true,
	}
	m.allSubmissions = append(m.allSubmissions, submission)

	// Auto-process if enabled
	if m.autoProcess {
		go m.autoProcessMessage(chatID, msg)
	}

	return nil
}

// ReceiveMessageFromQueue simulates receiving a message from the queue
func (m *MockQueueIntegration) ReceiveMessageFromQueue(chatID int64) (*models.Carriage, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	startTime := time.Now()

	if m.shouldError() {
		retrieval := MockQueueRetrieval{
			ChatID:    chatID,
			Message:   nil,
			Timestamp: startTime,
			Error:     m.receiveError,
			WaitTime:  0,
			QueueSize: m.getQueueSize(chatID),
		}
		m.allRetrievals = append(m.allRetrievals, retrieval)
		return nil, m.receiveError
	}

	queue, exists := m.queues[chatID]
	if !exists || len(queue.Messages) == 0 {
		retrieval := MockQueueRetrieval{
			ChatID:    chatID,
			Message:   nil,
			Timestamp: startTime,
			Error:     &MockQueueError{Type: "queue_empty", Message: "Queue is empty"},
			WaitTime:  0,
			QueueSize: 0,
		}
		m.allRetrievals = append(m.allRetrievals, retrieval)
		return nil, &MockQueueError{Type: "queue_empty", Message: "Queue is empty"}
	}

	// Remove and return first message
	msg := queue.Messages[0]
	queue.Messages = queue.Messages[1:]
	queue.Processed++
	m.totalRetrievals++

	retrieval := MockQueueRetrieval{
		ChatID:    chatID,
		Message:   msg,
		Timestamp: startTime,
		Error:     nil,
		WaitTime:  time.Since(startTime),
		QueueSize: len(queue.Messages),
	}
	m.allRetrievals = append(m.allRetrievals, retrieval)

	return msg, nil
}

// GetQueueSize returns the current queue size for a chat
func (m *MockQueueIntegration) GetQueueSize(chatID int64) int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.getQueueSize(chatID)
}

func (m *MockQueueIntegration) getQueueSize(chatID int64) int {
	if queue, exists := m.queues[chatID]; exists {
		return len(queue.Messages)
	}
	return 0
}

// IsQueueEmpty returns whether the queue is empty for a chat
func (m *MockQueueIntegration) IsQueueEmpty(chatID int64) bool {
	return m.GetQueueSize(chatID) == 0
}

// Mock control methods

// SetQueueCapacity sets the capacity for a specific chat queue
func (m *MockQueueIntegration) SetQueueCapacity(chatID int64, capacity int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.capacities[chatID] = capacity

	if queue, exists := m.queues[chatID]; exists {
		queue.Capacity = capacity
	}
}

// SetNextError sets the next error to return
func (m *MockQueueIntegration) SetNextError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.nextError = err
}

// SetSendError sets error for send operations
func (m *MockQueueIntegration) SetSendError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.sendError = err
}

// SetReceiveError sets error for receive operations
func (m *MockQueueIntegration) SetReceiveError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.receiveError = err
}

// SetErrorCount sets the number of times to return an error
func (m *MockQueueIntegration) SetErrorCount(count int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.maxErrors = count
	m.errorCount = 0
}

// SetAlwaysFull configures the queue to always appear full
func (m *MockQueueIntegration) SetAlwaysFull(alwaysFull bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.alwaysFull = alwaysFull
}

// SetDropMessages configures whether to drop messages when queue is full
func (m *MockQueueIntegration) SetDropMessages(drop bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.dropMessages = drop
}

// SetAutoProcess configures automatic message processing
func (m *MockQueueIntegration) SetAutoProcess(enabled bool, delay time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.autoProcess = enabled
	m.processDelay = delay
}

// shouldError determines if an error should be returned
func (m *MockQueueIntegration) shouldError() bool {
	if m.maxErrors > 0 && m.errorCount < m.maxErrors {
		m.errorCount++
		return true
	}
	return m.nextError != nil
}

// autoProcessMessage simulates automatic processing of a message
func (m *MockQueueIntegration) autoProcessMessage(chatID int64, msg *models.Carriage) {
	if m.processDelay > 0 {
		time.Sleep(m.processDelay)
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if queue, exists := m.queues[chatID]; exists {
		// Remove the message from queue (simulating processing)
		for i, queuedMsg := range queue.Messages {
			if queuedMsg == msg {
				queue.Messages = append(queue.Messages[:i], queue.Messages[i+1:]...)
				queue.Processed++
				break
			}
		}
	}
}

// Query methods

// GetSubmittedMessages returns all message submissions
func (m *MockQueueIntegration) GetSubmittedMessages() []MockQueueSubmission {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Return a copy to prevent external modification
	submissions := make([]MockQueueSubmission, len(m.allSubmissions))
	copy(submissions, m.allSubmissions)
	return submissions
}

// GetRetrievedMessages returns all message retrievals
func (m *MockQueueIntegration) GetRetrievedMessages() []MockQueueRetrieval {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Return a copy to prevent external modification
	retrievals := make([]MockQueueRetrieval, len(m.allRetrievals))
	copy(retrievals, m.allRetrievals)
	return retrievals
}

// GetQueueStatus returns detailed status for all queues
func (m *MockQueueIntegration) GetQueueStatus() map[int64]MockQueueStatus {
	m.mu.RLock()
	defer m.mu.RUnlock()

	status := make(map[int64]MockQueueStatus)
	for chatID, queue := range m.queues {
		status[chatID] = MockQueueStatus{
			ChatID:    chatID,
			Size:      len(queue.Messages),
			Capacity:  queue.Capacity,
			Processed: queue.Processed,
			Dropped:   queue.Dropped,
			IsFull:    len(queue.Messages) >= queue.Capacity,
			IsEmpty:   len(queue.Messages) == 0,
		}
	}
	return status
}

// GetStatistics returns overall queue statistics
func (m *MockQueueIntegration) GetStatistics() MockQueueStatistics {
	m.mu.RLock()
	defer m.mu.RUnlock()

	return MockQueueStatistics{
		TotalSubmissions: m.totalSubmissions,
		TotalRetrievals:  m.totalRetrievals,
		TotalDropped:     m.totalDropped,
		TotalQueues:      len(m.queues),
		ErrorCount:       m.errorCount,
	}
}

// Reset methods

// ClearSubmittedMessages clears all submitted message records
func (m *MockQueueIntegration) ClearSubmittedMessages() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.allSubmissions = m.allSubmissions[:0]
}

// ClearQueue clears all messages for a specific chat
func (m *MockQueueIntegration) ClearQueue(chatID int64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if queue, exists := m.queues[chatID]; exists {
		queue.Messages = queue.Messages[:0]
	}
}

// ClearAllQueues clears all messages from all queues
func (m *MockQueueIntegration) ClearAllQueues() {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, queue := range m.queues {
		queue.Messages = queue.Messages[:0]
	}
	m.allSubmissions = m.allSubmissions[:0]
	m.allRetrievals = m.allRetrievals[:0]
}

// Reset resets all mock state
func (m *MockQueueIntegration) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.queues = make(map[int64]*MockChatQueue)
	m.capacities = make(map[int64]int)
	m.allSubmissions = m.allSubmissions[:0]
	m.allRetrievals = m.allRetrievals[:0]
	m.nextError = nil
	m.sendError = nil
	m.receiveError = nil
	m.errorCount = 0
	m.maxErrors = 0
	m.alwaysFull = false
	m.dropMessages = false
	m.autoProcess = false
	m.processDelay = 0
	m.totalSubmissions = 0
	m.totalRetrievals = 0
	m.totalDropped = 0
}

// Assertion methods

// AssertMessageQueued asserts that a specific message was queued
func (m *MockQueueIntegration) AssertMessageQueued(chatID int64, msgText string) bool {
	submissions := m.GetSubmittedMessages()
	for _, submission := range submissions {
		if submission.ChatID == chatID &&
			submission.Accepted &&
			submission.Message != nil &&
			submission.Message.Msg != nil &&
			submission.Message.Msg.Text == msgText {
			return true
		}
	}
	return false
}

// AssertQueueSize asserts that a queue has a specific size
func (m *MockQueueIntegration) AssertQueueSize(chatID int64, expectedSize int) bool {
	return m.GetQueueSize(chatID) == expectedSize
}

// MockQueueError represents a mock queue error
type MockQueueError struct {
	Type    string
	Message string
}

func (e *MockQueueError) Error() string {
	return e.Message
}

// MockQueueStatus represents the status of a queue
type MockQueueStatus struct {
	ChatID    int64
	Size      int
	Capacity  int
	Processed int64
	Dropped   int64
	IsFull    bool
	IsEmpty   bool
}

// MockQueueStatistics represents overall queue statistics
type MockQueueStatistics struct {
	TotalSubmissions int64
	TotalRetrievals  int64
	TotalDropped     int64
	TotalQueues      int
	ErrorCount       int
}

// MockQueueFactory provides factory methods for creating test queue systems
type MockQueueFactory struct{}

// NewMockQueueFactory creates a new mock queue factory
func NewMockQueueFactory() *MockQueueFactory {
	return &MockQueueFactory{}
}

// CreateSimpleQueue creates a simple mock queue
func (f *MockQueueFactory) CreateSimpleQueue() *MockQueueIntegration {
	return NewMockQueueIntegration()
}

// CreateCapacityQueue creates a mock queue with specific capacity
func (f *MockQueueFactory) CreateCapacityQueue(chatID int64, capacity int) *MockQueueIntegration {
	queue := NewMockQueueIntegration()
	queue.SetQueueCapacity(chatID, capacity)
	return queue
}

// CreateErrorQueue creates a mock queue that returns errors
func (f *MockQueueFactory) CreateErrorQueue(err error) *MockQueueIntegration {
	queue := NewMockQueueIntegration()
	queue.SetSendError(err)
	return queue
}

// CreateFullQueue creates a mock queue that always appears full
func (f *MockQueueFactory) CreateFullQueue() *MockQueueIntegration {
	queue := NewMockQueueIntegration()
	queue.SetAlwaysFull(true)
	queue.SetDropMessages(true)
	return queue
}

// CreateAutoProcessQueue creates a mock queue with auto-processing
func (f *MockQueueFactory) CreateAutoProcessQueue(delay time.Duration) *MockQueueIntegration {
	queue := NewMockQueueIntegration()
	queue.SetAutoProcess(true, delay)
	return queue
}
