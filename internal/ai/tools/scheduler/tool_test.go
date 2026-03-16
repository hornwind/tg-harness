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
	inputJSON, _ := json.Marshal(args)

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
		"delay":            "1h",
		"message":          "test reminder",
		"run_as_subagent":  true,
	}
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	inputJSON, _ := json.Marshal(args)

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
	assert.True(t, run.ScheduledFor.Before(beforeCall.Add(3 * time.Hour)))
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
	inputJSON, _ := json.Marshal(args)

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
