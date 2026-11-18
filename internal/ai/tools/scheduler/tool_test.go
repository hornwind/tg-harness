package scheduler

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/cron"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.bryk.io/pkg/ulid"
)

// mockContextBucket implements ContextBucket for testing.
type mockContextBucket struct {
	mu       sync.Mutex
	runs     []*cron.Run
	errOnRun int // Index of run that should error (-1 for no error)
}

func newMockContextBucket() *mockContextBucket {
	return &mockContextBucket{
		runs:     make([]*cron.Run, 0),
		errOnRun: -1,
	}
}

func (m *mockContextBucket) CreateRun(run *cron.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.errOnRun == len(m.runs) {
		return errors.New("mock create run error")
	}

	// Generate ID if not set (mimics real behavior)
	if run.ID == "" {
		id, _ := ulid.New()
		run.ID = id.String()
	}

	m.runs = append(m.runs, run)
	return nil
}

func (m *mockContextBucket) getLastRun() *cron.Run {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.runs) == 0 {
		return nil
	}
	return m.runs[len(m.runs)-1]
}

// mockRepository implements Repository for testing.
type mockRepository struct {
	mu      sync.Mutex
	buckets map[string]*mockContextBucket
}

func newMockRepository() *mockRepository {
	return &mockRepository{
		buckets: make(map[string]*mockContextBucket),
	}
}

func (m *mockRepository) GetCtxBucket(bucketName string) (ContextBucket, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if bucket, exists := m.buckets[bucketName]; exists {
		return bucket, nil
	}

	bucket := newMockContextBucket()
	m.buckets[bucketName] = bucket
	return bucket, nil
}

func (m *mockRepository) getBucket(bucketName string) *mockContextBucket {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.buckets[bucketName]
}

// Helper to create context with chatID
func contextWithChatID(chatID int64) context.Context {
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

func TestTool_Name(t *testing.T) {
	tool := NewTool(nil, nil)
	assert.Equal(t, "schedule_reminder", tool.Name())
}

func TestTool_Description(t *testing.T) {
	tool := NewTool(nil, nil)
	assert.Contains(t, tool.Description(), "Schedule a reminder")
	assert.Contains(t, tool.Description(), "delay")
}

func TestTool_HasRequestScopedState(t *testing.T) {
	tool := NewTool(nil, nil)
	assert.False(t, tool.HasRequestScopedState())
}

func TestTool_OpenAISchema(t *testing.T) {
	tool := NewTool(nil, nil)
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, "schedule_reminder", schema.Function.Name)
	assert.Contains(t, schema.Function.Description, "Schedule a reminder")

	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])

	properties, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	assert.Contains(t, properties, "delay")
	assert.Contains(t, properties, "message")
	assert.Contains(t, properties, "run_as_subagent")

	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Contains(t, required, "delay")
	assert.Contains(t, required, "message")
}

func TestTool_DelayParsing(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected time.Duration
		hasError bool
	}{
		{"seconds", "30s", 30 * time.Second, false},
		{"minutes", "5m", 5 * time.Minute, false},
		{"hours", "2h", 2 * time.Hour, false},
		{"combined", "1h30m", 90 * time.Minute, false},
		{"one day", "1d", 24 * time.Hour, false},
		{"seven days", "7d", 168 * time.Hour, false},
		{"thirty days", "30d", 720 * time.Hour, false},
		{"invalid", "xyz", 0, true},
		{"empty", "", 0, true},
		{"number only", "5", 0, true},
		{"decimal days", "1.5d", 0, true},
		{"negative", "-5m", -5 * time.Minute, false}, // Parsing succeeds, validation fails
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := parseDuration(tt.input)
			if tt.hasError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.expected, result)
			}
		})
	}
}

func TestTool_Validation_NegativeDuration(t *testing.T) {
	err := validateDuration(-5 * time.Minute)
	assert.Error(t, err)
	assert.True(t, errors.Is(err, ErrNegativeDuration))
}

func TestTool_Validation_ZeroDuration(t *testing.T) {
	err := validateDuration(0)
	assert.Error(t, err)
	assert.True(t, errors.Is(err, ErrNegativeDuration))
}

func TestTool_Validation_TooLarge(t *testing.T) {
	err := validateDuration(10000 * time.Hour)
	assert.Error(t, err)
	assert.True(t, errors.Is(err, ErrDurationTooLarge))
}

func TestTool_Validation_MaxAllowed(t *testing.T) {
	err := validateDuration(8760 * time.Hour) // Exactly 1 year
	assert.NoError(t, err)
}

func TestTool_RunAsSubagent_Default(t *testing.T) {
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	tool := NewTool(repo, triggerCh)

	chatID := int64(12345)
	ctx := contextWithChatID(chatID)

	args := map[string]any{
		"delay":   "1h",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "Reminder scheduled")

	bucket := repo.getBucket(fmt.Sprintf("%d", chatID))
	require.NotNil(t, bucket)
	run := bucket.getLastRun()
	require.NotNil(t, run)
	assert.False(t, run.RunAsSubagent)
}

func TestTool_RunAsSubagent_True(t *testing.T) {
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	tool := NewTool(repo, triggerCh)

	chatID := int64(12345)
	ctx := contextWithChatID(chatID)

	args := map[string]any{
		"delay":           "1h",
		"message":         "test reminder",
		"run_as_subagent": true,
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "Reminder scheduled")

	bucket := repo.getBucket(fmt.Sprintf("%d", chatID))
	require.NotNil(t, bucket)
	run := bucket.getLastRun()
	require.NotNil(t, run)
	assert.True(t, run.RunAsSubagent)
}

func TestTool_ChatIDFromContext(t *testing.T) {
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	tool := NewTool(repo, triggerCh)

	chatID := int64(9998887777)
	ctx := contextWithChatID(chatID)

	args := map[string]any{
		"delay":   "30m",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "Reminder scheduled")

	bucket := repo.getBucket(fmt.Sprintf("%d", chatID))
	require.NotNil(t, bucket)
	run := bucket.getLastRun()
	require.NotNil(t, run)
	assert.Equal(t, chatID, run.ChatID)
}

func TestTool_MissingChatID(t *testing.T) {
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	tool := NewTool(repo, triggerCh)

	ctx := context.Background() // No chatID in context

	args := map[string]any{
		"delay":   "30m",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.Contains(t, err.Error(), "chat ID not found in context")
}

func TestTool_ControllerNotification(t *testing.T) {
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	tool := NewTool(repo, triggerCh)

	chatID := int64(12345)
	ctx := contextWithChatID(chatID)

	args := map[string]any{
		"delay":   "1h",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "Reminder scheduled")

	// Verify notification was sent
	select {
	case <-triggerCh:
		// Success - notification received
	default:
		t.Error("Expected notification on trigger channel")
	}
}

func TestTool_ControllerNotification_NonBlocking(t *testing.T) {
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	tool := NewTool(repo, triggerCh)

	chatID := int64(12345)
	ctx := contextWithChatID(chatID)

	// Pre-fill the channel to test non-blocking behavior
	triggerCh <- struct{}{}

	args := map[string]any{
		"delay":   "1h",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	// Should not block even though channel is full
	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "Reminder scheduled")
}

func TestTool_MissingDelay(t *testing.T) {
	repo := newMockRepository()
	tool := NewTool(repo, nil)

	ctx := contextWithChatID(12345)

	args := map[string]any{
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.True(t, errors.Is(err, ErrEmptyDelay))
}

func TestTool_EmptyDelay(t *testing.T) {
	repo := newMockRepository()
	tool := NewTool(repo, nil)

	ctx := contextWithChatID(12345)

	args := map[string]any{
		"delay":   "",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.True(t, errors.Is(err, ErrEmptyDelay))
}

func TestTool_MissingMessage(t *testing.T) {
	repo := newMockRepository()
	tool := NewTool(repo, nil)

	ctx := contextWithChatID(12345)

	args := map[string]any{
		"delay": "1h",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.True(t, errors.Is(err, ErrEmptyMessage))
}

func TestTool_InvalidDuration(t *testing.T) {
	repo := newMockRepository()
	tool := NewTool(repo, nil)

	ctx := contextWithChatID(12345)

	args := map[string]any{
		"delay":   "invalid",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.True(t, errors.Is(err, ErrInvalidDuration))
}

func TestTool_NegativeDuration(t *testing.T) {
	repo := newMockRepository()
	tool := NewTool(repo, nil)

	ctx := contextWithChatID(12345)

	args := map[string]any{
		"delay":   "-5m",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.True(t, errors.Is(err, ErrNegativeDuration))
}

func TestTool_DurationTooLarge(t *testing.T) {
	repo := newMockRepository()
	tool := NewTool(repo, nil)

	ctx := contextWithChatID(12345)

	args := map[string]any{
		"delay":   "9000h", // More than 8760h (1 year)
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
	assert.True(t, errors.Is(err, ErrDurationTooLarge))
}

func TestTool_CanceledContext(t *testing.T) {
	repo := newMockRepository()
	tool := NewTool(repo, nil)

	// Create context with chatID, then cancel it
	ctx := contextWithChatID(12345)
	ctx, cancel := context.WithCancel(ctx)
	cancel() // Cancel immediately

	args := map[string]any{
		"delay":   "1h",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	result, err := tool.Call(ctx, string(inputJSON))
	assert.Error(t, err)
	assert.Empty(t, result)
}

func TestTool_NilTriggerChannel(t *testing.T) {
	repo := newMockRepository()
	tool := NewTool(repo, nil) // nil trigger channel

	chatID := int64(12345)
	ctx := contextWithChatID(chatID)

	args := map[string]any{
		"delay":   "1h",
		"message": "test reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	// Should not panic with nil channel
	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "Reminder scheduled")
}

func TestTool_RunFields(t *testing.T) {
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	tool := NewTool(repo, triggerCh)

	chatID := int64(12345)
	ctx := contextWithChatID(chatID)

	testMessage := "Remember to check the weather"
	args := map[string]any{
		"delay":           "2h30m",
		"message":         testMessage,
		"run_as_subagent": true,
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	beforeCall := time.Now()
	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "Reminder scheduled")
	assert.Contains(t, result, "(run ID:")

	bucket := repo.getBucket(fmt.Sprintf("%d", chatID))
	require.NotNil(t, bucket)
	run := bucket.getLastRun()
	require.NotNil(t, run)

	// Verify all fields
	assert.Equal(t, "one-shot", run.JobName)
	assert.Equal(t, chatID, run.ChatID)
	assert.Equal(t, testMessage, run.Prompt)
	assert.Equal(t, cron.StatusPending, run.Status)
	assert.True(t, run.RunAsSubagent)
	assert.NotEmpty(t, run.ID) // ULID should be generated
	assert.True(t, run.ScheduledFor.After(beforeCall))
	assert.True(t, run.ScheduledFor.Before(beforeCall.Add(3*time.Hour)))
}

func TestTool_DayParsing(t *testing.T) {
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	tool := NewTool(repo, triggerCh)

	chatID := int64(12345)
	ctx := contextWithChatID(chatID)

	args := map[string]any{
		"delay":   "7d",
		"message": "weekly reminder",
	}
	inputJSON, err := json.Marshal(args)
	require.NoError(t, err)

	beforeCall := time.Now()
	result, err := tool.Call(ctx, string(inputJSON))
	assert.NoError(t, err)
	assert.Contains(t, result, "Reminder scheduled")

	bucket := repo.getBucket(fmt.Sprintf("%d", chatID))
	require.NotNil(t, bucket)
	run := bucket.getLastRun()
	require.NotNil(t, run)

	// Verify scheduled time is approximately 7 days from now
	expectedScheduled := beforeCall.Add(7 * 24 * time.Hour)
	assert.WithinDuration(t, expectedScheduled, run.ScheduledFor, time.Second)
}

// --- metrics assertion matrix -----------------------------------------------

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, "schedule_reminder", result))
}

// sumScheduleReminderCalls sums every tool_calls_total sample whose tool
// label is schedule_reminder, across all chat_id and result values.
func sumScheduleReminderCalls(t *testing.T) float64 {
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
				if lp.GetName() == "tool" && lp.GetValue() == "schedule_reminder" {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestScheduleReminderTool_MetricIncrements drives every exit of the
// instrumented Call and asserts each invocation increments
// metrics.ToolCallsTotal exactly once with the exact expected label tuple.
// Every subtest uses before/after deltas because all subtests share the
// process-global registry; the per-tool whole-vector sum guards against
// double counting.
func TestScheduleReminderTool_MetricIncrements(t *testing.T) {
	tool := NewTool(newMockRepository(), nil)
	ctx := contextWithChatID(123456)

	t.Run("valid input schedules", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "scheduled")
		beforeAll := sumScheduleReminderCalls(t)

		_, err := tool.Call(ctx, `{"delay": "1h", "message": "metric matrix reminder"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "scheduled"))
		assert.Equal(t, beforeAll+1, sumScheduleReminderCalls(t), "exactly one increment per invocation")
	})

	t.Run("malformed JSON", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumScheduleReminderCalls(t)

		_, err := tool.Call(ctx, `{invalid json`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumScheduleReminderCalls(t), "exactly one increment per invocation")
	})

	t.Run("sentinel: chat-less context", func(t *testing.T) {
		beforeTuple := tupleValue("unknown", "error")
		beforeAll := sumScheduleReminderCalls(t)

		_, err := tool.Call(context.Background(), `{"delay": "1h", "message": "metric matrix reminder"}`)

		require.Error(t, err)
		assert.Contains(t, err.Error(), "chat ID not found in context")
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "error"))
		assert.Equal(t, beforeAll+1, sumScheduleReminderCalls(t), "exactly one increment per invocation")
	})
}

// Strict structured-output mode requires "required" to list every property
// key, but run_as_subagent is deliberately optional. With Strict set, a
// provider that enforces the mode rejects the tool definition on every
// request, even when the tool is never called.
func TestTool_OpenAISchema_NotStrict(t *testing.T) {
	tool := NewTool(nil, nil)
	schema := tool.GetOpenAISchema()

	require.NotNil(t, schema.Function)
	assert.False(t, schema.Function.Strict)
}

// The model sees only the error string, so a rejected parameter must name
// that parameter, show what a valid value looks like, and say to retry.
func TestTool_MissingParameterErrorGuidance(t *testing.T) {
	tests := []struct {
		name         string
		args         map[string]any
		sentinel     error
		wantContains []string
	}{
		{
			name:         "missing delay",
			args:         map[string]any{"message": "test reminder"},
			sentinel:     ErrEmptyDelay,
			wantContains: []string{"delay", "30m", "retry"},
		},
		{
			name:         "empty delay",
			args:         map[string]any{"delay": "", "message": "test reminder"},
			sentinel:     ErrEmptyDelay,
			wantContains: []string{"delay", "30m", "retry"},
		},
		{
			name:         "missing message",
			args:         map[string]any{"delay": "1h"},
			sentinel:     ErrEmptyMessage,
			wantContains: []string{"message", "reminder text", "retry"},
		},
		{
			name:         "empty message",
			args:         map[string]any{"delay": "1h", "message": ""},
			sentinel:     ErrEmptyMessage,
			wantContains: []string{"message", "reminder text", "retry"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tool := NewTool(newMockRepository(), nil)
			inputJSON, err := json.Marshal(tt.args)
			require.NoError(t, err)

			result, err := tool.Call(contextWithChatID(12345), string(inputJSON))

			require.Error(t, err)
			assert.Empty(t, result)
			assert.ErrorIs(t, err, tt.sentinel)
			for _, want := range tt.wantContains {
				assert.Contains(t, err.Error(), want)
			}
		})
	}
}
