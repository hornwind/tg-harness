package contextcompaction

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockContextCompactor is a mock implementation of the ContextCompactor interface for testing.
type mockContextCompactor struct {
	mu             sync.Mutex
	calls          []int64
	shouldError    bool
	errorMessage   string
	validateCalls  bool
	expectedChatID int64
}

// newMockContextCompactor creates a new mock context compactor with configurable behavior.
func newMockContextCompactor() *mockContextCompactor {
	return &mockContextCompactor{
		calls:        make([]int64, 0),
		shouldError:  false,
		errorMessage: "",
	}
}

// withError configures the mock to return an error.
func (m *mockContextCompactor) withError(msg string) *mockContextCompactor {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.shouldError = true
	m.errorMessage = msg
	return m
}

// withValidation configures the mock to validate expected chatID.
func (m *mockContextCompactor) withValidation(chatID int64) *mockContextCompactor {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.validateCalls = true
	m.expectedChatID = chatID
	return m
}

// CompactContextWithPinnedMemory implements the ContextCompactor interface.
func (m *mockContextCompactor) CompactContextWithPinnedMemory(ctx context.Context, chatID int64, memory string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.calls = append(m.calls, chatID)

	if m.validateCalls && chatID != m.expectedChatID {
		return fmt.Errorf("unexpected chatID: got %d, want %d", chatID, m.expectedChatID)
	}

	if m.shouldError {
		return errors.New(m.errorMessage)
	}

	return nil
}

// getCallCount returns the number of calls made to the mock.
func (m *mockContextCompactor) getCallCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.calls)
}

// getLastCall returns the most recent chatID passed to the mock.
func (m *mockContextCompactor) getLastCall() (int64, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.calls) == 0 {
		return 0, false
	}
	return m.calls[len(m.calls)-1], true
}

// getCalls returns all chatIDs passed to the mock.
func (m *mockContextCompactor) getCalls() []int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	calls := make([]int64, len(m.calls))
	copy(calls, m.calls)
	return calls
}

// reset clears all recorded calls.
func (m *mockContextCompactor) reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = make([]int64, 0)
}

func TestContextCompactionTool_Name(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)
	assert.Equal(t, "context_compaction", tool.Name())
}

func TestContextCompactionTool_Description(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)
	assert.Contains(t, tool.Description(), "compaction")
	assert.Contains(t, tool.Description(), "context")
}

func TestContextCompactionTool_GetOpenAISchema(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, "context_compaction", schema.Function.Name)
	assert.Contains(t, schema.Function.Description, "compaction")

	params, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])

	properties, ok := params["properties"].(map[string]interface{})
	require.True(t, ok)
	assert.Contains(t, properties, "memoryBlock")

	// Verify that memoryBlock is in required array (required parameter)
	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Contains(t, required, "memoryBlock", "memoryBlock should be required")
}

func TestContextCompactionTool_Call_MissingChatID(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)
	ctx := context.Background()

	args := map[string]any{
		"memoryBlock": "keep recent messages",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.Contains(t, err.Error(), "chat ID not found in context")
}

func TestContextCompactionTool_Call_WithChatID(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)

	// Create context with request ID
	chatID := int64(12345)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	args := map[string]any{
		"memoryBlock": "keep recent messages",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	// Call should succeed with the mock compactor
	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)

	// Result should be a plain string message
	assert.Contains(t, result, "compacted context")
	assert.Contains(t, result, "next user message")
	assert.Equal(t, 1, mockCompactor.getCallCount(), "compactor should be called once")

	lastCall, ok := mockCompactor.getLastCall()
	assert.True(t, ok)
	assert.Equal(t, chatID, lastCall)
}

func TestContextCompactionTool_Call_WithoutMemory(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)

	// Create context with request ID
	chatID := int64(54321)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	// Call without memory - should use default
	args := map[string]any{}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "compacted context")
	assert.Equal(t, 1, mockCompactor.getCallCount())

	lastCall, ok := mockCompactor.getLastCall()
	assert.True(t, ok)
	assert.Equal(t, chatID, lastCall)
}

func TestContextCompactionTool_Call_WithEmptyMemory(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)

	// Create context with request ID
	chatID := int64(98765)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	// Empty string should be treated as missing, use default
	args := map[string]any{
		"memoryBlock": "",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "compacted context")
	assert.Equal(t, 1, mockCompactor.getCallCount())

	lastCall, ok := mockCompactor.getLastCall()
	assert.True(t, ok)
	assert.Equal(t, chatID, lastCall)
}

func TestContextCompactionTool_Call_NilCompactor(t *testing.T) {
	// Create tool with nil compactor
	tool := NewContextCompactionTool(nil)

	// Create context with request ID
	chatID := int64(11111)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	args := map[string]any{
		"memoryBlock": "test",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.Contains(t, err.Error(), "compactor not initialized")
}

func TestContextCompactionTool_Call_CompactorError(t *testing.T) {
	mockCompactor := newMockContextCompactor().withError("compaction failed")
	tool := NewContextCompactionTool(mockCompactor)

	// Create context with request ID
	chatID := int64(22222)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	args := map[string]any{
		"memoryBlock": "test",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.Contains(t, err.Error(), "context compaction failed")
}

func TestContextCompactionTool_Call_CanceledContext(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)

	// Create a canceled context
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // Cancel immediately

	args := map[string]any{
		"memoryBlock": "test",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	// The error should be related to context cancellation
}

func TestContextCompactionTool_Call_VariousMemoryTypes(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)

	// Create context with request ID
	chatID := int64(33333)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	testCases := []struct {
		name        string
		memory      any
		expectCall  bool
		expectError bool
	}{
		{
			name:        "string memory",
			memory:      "keep recent messages",
			expectCall:  true,
			expectError: false,
		},
		{
			name:        "empty string memory",
			memory:      "",
			expectCall:  true, // Should use default
			expectError: false,
		},
		{
			name:        "non-string memory",
			memory:      12345,
			expectCall:  false, // Validation should reject non-strings
			expectError: true,
		},
		{
			name:        "unicode memory",
			memory:      "preserve unicode: 你好 🎯",
			expectCall:  true,
			expectError: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			mockCompactor.reset()

			args := map[string]any{
				"memoryBlock": tc.memory,
			}
			inputJSON, err := json.Marshal(args)
			require.NoError(t, err)

			result, err := tool.Call(ctx, string(inputJSON))

			if tc.expectError {
				assert.Error(t, err)
				assert.Empty(t, result)
			} else {
				assert.NoError(t, err)
				assert.NotEmpty(t, result)

				if tc.expectCall {
					assert.Equal(t, 1, mockCompactor.getCallCount())
				}
			}
		})
	}
}

func TestContextCompactionTool_GetChatIDExtraction(t *testing.T) {
	// Verify that chat ID extraction works correctly
	chatID := int64(987654321)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	// Extract chatID from context
	extractedChatID, exists := requeststate.GetChatIDFromContext(ctx)
	require.True(t, exists, "chat ID should exist in context")
	assert.Equal(t, chatID, extractedChatID, "extracted chat ID should match original")
}

func TestContextCompactionTool_IntegrationWithToolInterface(t *testing.T) {
	// Test that the tool implements the Tool interface correctly
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)

	// Verify Tool interface implementation
	assert.Equal(t, "context_compaction", tool.Name())
	assert.NotEmpty(t, tool.Description())

	schema := tool.GetOpenAISchema()
	assert.Equal(t, "function", schema.Type)
	assert.NotNil(t, schema.Function)
}

func TestContextCompactionTool_RequestIDFormat(t *testing.T) {
	// Verify that request ID format is correct for chat ID extraction
	chatID := int64(12345)
	requestID := requeststate.GenerateRequestID(chatID)

	// Request ID format should be "req_<chatID>_<timestamp>"
	assert.Contains(t, requestID, "req_", "request ID should have prefix")
	// Extract chatID back
	extractedChatID, exists := requeststate.GetChatIDFromRequestID(requestID)
	require.True(t, exists, "chat ID should be extractable from request ID")
	assert.Equal(t, chatID, extractedChatID, "extracted chat ID should match original")
}

func TestContextCompactionTool_HasRequestScopedState(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)
	assert.True(t, tool.HasRequestScopedState(), "context compaction tool has request-scoped state")
}

func TestContextCompactionTool_ConcurrentExecution(t *testing.T) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)
	ctx := context.Background()

	// Create context with request ID for concurrent execution
	chatID := int64(99999)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	// Since tools have no state, they should be safe for concurrent use
	done := make(chan bool, 10)

	for i := 0; i < 10; i++ {
		go func() {
			args := map[string]any{
				"memoryBlock": "concurrent test",
			}
			inputJSON, err := json.Marshal(args)
			require.NoError(t, err)
			_, _ = tool.Call(ctx, string(inputJSON))
			done <- true
		}()
	}

	// Wait for all goroutines to complete
	for i := 0; i < 10; i++ {
		<-done
	}

	// Verify all calls were recorded
	assert.Equal(t, 10, mockCompactor.getCallCount())
}

// BenchmarkContextCompactionToolCall benchmarks the Call method
func BenchmarkContextCompactionToolCall(b *testing.B) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)

	chatID := int64(12345)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	args := map[string]any{
		"memoryBlock": "keep recent messages",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(b, err)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = tool.Call(ctx, string(inputJSON))
	}
}

// BenchmarkContextCompactionToolGetOpenAISchema benchmarks the GetOpenAISchema method
func BenchmarkContextCompactionToolGetOpenAISchema(b *testing.B) {
	mockCompactor := newMockContextCompactor()
	tool := NewContextCompactionTool(mockCompactor)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tool.GetOpenAISchema()
	}
}

// --- metrics assertion matrix -----------------------------------------------

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, "context_compaction", result))
}

// sumContextCompactionCalls sums every tool_calls_total sample whose tool
// label is context_compaction, across all chat_id and result values.
func sumContextCompactionCalls(t *testing.T) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" && lp.GetValue() == "context_compaction" {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestContextCompactionTool_MetricIncrements drives every exit of the
// instrumented Call and asserts each invocation increments
// metrics.ToolCallsTotal exactly once with the exact expected label tuple.
// Every subtest uses before/after deltas because all subtests share the
// process-global registry; the per-tool whole-vector sum guards against
// double counting.
func TestContextCompactionTool_MetricIncrements(t *testing.T) {
	tool := NewContextCompactionTool(newMockContextCompactor())

	requestID := requeststate.GenerateRequestID(123456)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	t.Run("successful compaction", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "compacted")
		beforeAll := sumContextCompactionCalls(t)

		_, err := tool.Call(ctx, `{"memoryBlock": "keep recent messages"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "compacted"))
		assert.Equal(t, beforeAll+1, sumContextCompactionCalls(t), "exactly one increment per invocation")
	})

	t.Run("malformed JSON", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumContextCompactionCalls(t)

		_, err := tool.Call(ctx, `{invalid json`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumContextCompactionCalls(t), "exactly one increment per invocation")
	})

	t.Run("sentinel: chat-less context", func(t *testing.T) {
		beforeTuple := tupleValue("unknown", "error")
		beforeAll := sumContextCompactionCalls(t)

		_, err := tool.Call(context.Background(), `{"memoryBlock": "keep recent messages"}`)

		require.Error(t, err)
		assert.Contains(t, err.Error(), "chat ID not found in context")
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "error"))
		assert.Equal(t, beforeAll+1, sumContextCompactionCalls(t), "exactly one increment per invocation")
	})
}

// Strict structured-output mode also demands additionalProperties:false,
// which this schema does not declare. With Strict set, a provider that
// enforces the mode rejects the tool definition on every request, even when
// the tool is never called.
func TestContextCompactionTool_OpenAISchema_NotStrict(t *testing.T) {
	tool := NewContextCompactionTool(newMockContextCompactor())
	schema := tool.GetOpenAISchema()

	require.NotNil(t, schema.Function)
	assert.False(t, schema.Function.Strict)
}
