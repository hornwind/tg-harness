package mocks

import (
	"context"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
)

// MockOpenAIBackend provides a mock implementation of OpenAI backend for testing
// Implements MockOpenAIBackend interface from contracts/test-interfaces.md
type MockOpenAIBackend struct {
	mu sync.RWMutex

	// Response configuration
	responses     []string
	currentIndex  int
	loopResponses bool

	// Error configuration
	errors         []error
	errorIndex     int
	delay          time.Duration
	timeoutEnabled bool

	// Configuration settings
	model       string
	maxTokens   int
	temperature float64

	// Call tracking
	callHistory []MockAICall
	totalCalls  int
	errorCount  int

	// Mock behavior
	autoAdvance bool
	returnEmpty bool
	returnError bool
}

// MockAICall represents a call to the AI backend
type MockAICall struct {
	Messages    []models.Message
	Metadata    map[string]interface{}
	Context     context.Context
	Response    *models.Carriage
	Error       error
	Duration    time.Duration
	Timestamp   time.Time
	Model       string
	MaxTokens   int
	Temperature float64
}

// NewMockOpenAIBackend creates a new mock OpenAI backend
func NewMockOpenAIBackend() *MockOpenAIBackend {
	return &MockOpenAIBackend{
		responses:     make([]string, 0),
		errors:        make([]error, 0),
		callHistory:   make([]MockAICall, 0),
		model:         "gpt-3.5-turbo",
		maxTokens:     1000,
		temperature:   0.7,
		autoAdvance:   true,
		loopResponses: true,
	}
}

// ChatCompletion simulates OpenAI chat completion API call
func (m *MockOpenAIBackend) ChatCompletion(ctx context.Context, messages []models.Message, metadata map[string]interface{}) (*models.Carriage, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	startTime := time.Now()
	call := MockAICall{
		Messages:    messages,
		Metadata:    metadata,
		Context:     ctx,
		Timestamp:   startTime,
		Model:       m.model,
		MaxTokens:   m.maxTokens,
		Temperature: m.temperature,
	}

	// Simulate delay if configured
	if m.delay > 0 {
		select {
		case <-ctx.Done():
			call.Error = ctx.Err()
			call.Duration = time.Since(startTime)
			m.callHistory = append(m.callHistory, call)
			m.totalCalls++
			return nil, ctx.Err()
		case <-time.After(m.delay):
		}
	}

	// Handle timeout simulation
	if m.timeoutEnabled {
		select {
		case <-ctx.Done():
			call.Error = ctx.Err()
			call.Duration = time.Since(startTime)
			m.callHistory = append(m.callHistory, call)
			m.totalCalls++
			return nil, ctx.Err()
		default:
			// Continue with normal processing
		}
	}

	// Check for error response
	if m.returnError || len(m.errors) > 0 {
		var err error
		if len(m.errors) > 0 {
			err = m.errors[m.errorIndex]
			m.errorIndex = (m.errorIndex + 1) % len(m.errors)
		} else {
			err = &MockOpenAIError{Message: "Mock OpenAI error"}
		}

		call.Error = err
		call.Duration = time.Since(startTime)
		m.callHistory = append(m.callHistory, call)
		m.totalCalls++
		m.errorCount++

		return nil, err
	}

	// Handle empty response
	if m.returnEmpty || len(m.responses) == 0 {
		call.Duration = time.Since(startTime)
		m.callHistory = append(m.callHistory, call)
		m.totalCalls++

		return &models.Carriage{
			MsgType: "empty",
			ChatID:  extractChatID(messages),
			Msg:     &models.Message{Text: ""},
		}, nil
	}

	// Get response text
	responseText := m.responses[m.currentIndex]
	if m.autoAdvance {
		m.currentIndex = (m.currentIndex + 1) % len(m.responses)
	}

	// Create response carriage
	response := &models.Carriage{
		MsgType: "response",
		ChatID:  extractChatID(messages),
		Msg: &models.Message{
			ID:       999,
			Text:     responseText,
			Username: "openai",
		},
	}

	call.Response = response
	call.Duration = time.Since(startTime)
	m.callHistory = append(m.callHistory, call)
	m.totalCalls++

	return response, nil
}

// Configuration methods

// SetModel sets the model name for responses
func (m *MockOpenAIBackend) SetModel(model string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.model = model
}

// SetMaxTokens sets the maximum tokens for responses
func (m *MockOpenAIBackend) SetMaxTokens(tokens int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.maxTokens = tokens
}

// SetTemperature sets the temperature parameter
func (m *MockOpenAIBackend) SetTemperature(temp float64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.temperature = temp
}

// Mock control methods

// SetResponse sets a single response to return
func (m *MockOpenAIBackend) SetResponse(response string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.responses = []string{response}
	m.currentIndex = 0
}

// SetResponses sets multiple responses to return in sequence
func (m *MockOpenAIBackend) SetResponses(responses []string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.responses = responses
	m.currentIndex = 0
}

// AddResponse adds a response to the response queue
func (m *MockOpenAIBackend) AddResponse(response string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.responses = append(m.responses, response)
}

// SetError sets an error to return for all calls
func (m *MockOpenAIBackend) SetError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.returnError = true
	if err != nil {
		m.errors = []error{err}
	}
}

// SetErrors sets multiple errors to return in sequence
func (m *MockOpenAIBackend) SetErrors(errors []error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errors = errors
	m.errorIndex = 0
	m.returnError = true
}

// SetDelay sets a delay to simulate API response time
func (m *MockOpenAIBackend) SetDelay(delay time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.delay = delay
}

// SetTimeout enables timeout simulation
func (m *MockOpenAIBackend) SetTimeout(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.timeoutEnabled = enabled
}

// SetAutoAdvance controls whether to automatically advance through responses
func (m *MockOpenAIBackend) SetAutoAdvance(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.autoAdvance = enabled
}

// SetLoopResponses controls whether to loop responses when reaching the end
func (m *MockOpenAIBackend) SetLoopResponses(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.loopResponses = enabled
}

// SetReturnEmpty configures whether to return empty responses
func (m *MockOpenAIBackend) SetReturnEmpty(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.returnEmpty = enabled
}

// Query methods

// GetCallHistory returns the history of all API calls
func (m *MockOpenAIBackend) GetCallHistory() []MockAICall {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Return a copy to prevent external modification
	history := make([]MockAICall, len(m.callHistory))
	copy(history, m.callHistory)
	return history
}

// GetTotalCalls returns the total number of calls made
func (m *MockOpenAIBackend) GetTotalCalls() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.totalCalls
}

// GetErrorCount returns the number of errors returned
func (m *MockOpenAIBackend) GetErrorCount() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.errorCount
}

// GetCurrentResponse returns the current response text
func (m *MockOpenAIBackend) GetCurrentResponse() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if len(m.responses) == 0 {
		return ""
	}
	return m.responses[m.currentIndex]
}

// GetConfig returns the current configuration
func (m *MockOpenAIBackend) GetConfig() (model string, maxTokens int, temperature float64) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.model, m.maxTokens, m.temperature
}

// Reset methods

// ClearCallHistory clears the call history
func (m *MockOpenAIBackend) ClearCallHistory() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.callHistory = m.callHistory[:0]
	m.totalCalls = 0
	m.errorCount = 0
}

// ClearResponses clears all configured responses
func (m *MockOpenAIBackend) ClearResponses() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.responses = m.responses[:0]
	m.currentIndex = 0
}

// ClearErrors clears all configured errors
func (m *MockOpenAIBackend) ClearErrors() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errors = m.errors[:0]
	m.errorIndex = 0
	m.returnError = false
}

// Reset resets all mock state
func (m *MockOpenAIBackend) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.responses = m.responses[:0]
	m.currentIndex = 0
	m.errors = m.errors[:0]
	m.errorIndex = 0
	m.callHistory = m.callHistory[:0]
	m.totalCalls = 0
	m.errorCount = 0
	m.returnError = false
	m.returnEmpty = false
	m.delay = 0
	m.timeoutEnabled = false
	m.autoAdvance = true
	m.loopResponses = true
}

// Utility methods

// AssertCallCount asserts that a specific number of calls were made
func (m *MockOpenAIBackend) AssertCallCount(expected int) bool {
	return m.GetTotalCalls() == expected
}

// AssertErrorCount asserts that a specific number of errors occurred
func (m *MockOpenAIBackend) AssertErrorCount(expected int) bool {
	return m.GetErrorCount() == expected
}

// AssertLastCallContains asserts that the last call contains specific text
func (m *MockOpenAIBackend) AssertLastCallContains(text string) bool {
	history := m.GetCallHistory()
	if len(history) == 0 {
		return false
	}

	lastCall := history[len(history)-1]
	if lastCall.Response == nil || lastCall.Response.Msg == nil {
		return false
	}

	return contains(lastCall.Response.Msg.Text, text)
}

// MockOpenAIError represents a mock OpenAI API error
type MockOpenAIError struct {
	Message    string
	Type       string
	StatusCode int
	Retryable  bool
}

func (e *MockOpenAIError) Error() string {
	return e.Message
}

// Helper functions

func extractChatID(messages []models.Message) int64 {
	// Since models.Message doesn't have Chat field, we'll return a default
	// In real implementation, this would come from the context
	return 12345
}

func contains(s, substr string) bool {
	return len(s) >= len(substr) && (s == substr || len(substr) == 0 ||
		(len(s) > len(substr) && findSubstring(s, substr)))
}

func findSubstring(s, substr string) bool {
	for i := 0; i <= len(s)-len(substr); i++ {
		if s[i:i+len(substr)] == substr {
			return true
		}
	}
	return false
}

// MockOpenAIBackendFactory provides factory methods for creating test AI backends
type MockOpenAIBackendFactory struct{}

// NewMockOpenAIBackendFactory creates a new mock AI backend factory
func NewMockOpenAIBackendFactory() *MockOpenAIBackendFactory {
	return &MockOpenAIBackendFactory{}
}

// CreateSimpleBackend creates a backend with a single response
func (f *MockOpenAIBackendFactory) CreateSimpleBackend(response string) *MockOpenAIBackend {
	backend := NewMockOpenAIBackend()
	backend.SetResponse(response)
	return backend
}

// CreateErrorBackend creates a backend that always returns an error
func (f *MockOpenAIBackendFactory) CreateErrorBackend(err error) *MockOpenAIBackend {
	backend := NewMockOpenAIBackend()
	backend.SetError(err)
	return backend
}

// CreateDelayedBackend creates a backend with response delay
func (f *MockOpenAIBackendFactory) CreateDelayedBackend(response string, delay time.Duration) *MockOpenAIBackend {
	backend := NewMockOpenAIBackend()
	backend.SetResponse(response)
	backend.SetDelay(delay)
	return backend
}

// CreateSequenceBackend creates a backend with multiple responses
func (f *MockOpenAIBackendFactory) CreateSequenceBackend(responses []string) *MockOpenAIBackend {
	backend := NewMockOpenAIBackend()
	backend.SetResponses(responses)
	return backend
}

// CreateTimeoutBackend creates a backend that simulates timeouts
func (f *MockOpenAIBackendFactory) CreateTimeoutBackend(delay time.Duration) *MockOpenAIBackend {
	backend := NewMockOpenAIBackend()
	backend.SetTimeout(true)
	backend.SetDelay(delay)
	return backend
}
