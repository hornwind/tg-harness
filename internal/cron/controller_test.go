package cron

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

// ============================================================================
// Mock Implementations for Controller Testing
// ============================================================================

// mockControllerRepo implements models.Repository for controller testing
type mockControllerRepo struct {
	mu      sync.RWMutex
	buckets map[string]*mockControllerRunBucket
}

func newMockControllerRepo() *mockControllerRepo {
	return &mockControllerRepo{
		buckets: make(map[string]*mockControllerRunBucket),
	}
}

func (m *mockControllerRepo) GetBuckets() ([]string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var names []string
	for name := range m.buckets {
		names = append(names, name)
	}
	return names, nil
}

func (m *mockControllerRepo) GetRunBucket(bucketName string) (models.RunBucket, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.buckets[bucketName]; !exists {
		m.buckets[bucketName] = newMockControllerRunBucket()
	}
	return m.buckets[bucketName], nil
}

// Stub methods to satisfy models.Repository interface
func (m *mockControllerRepo) CreateBucket(string) error                        { return nil }
func (m *mockControllerRepo) DeleteBucket(string) error                        { return nil }
func (m *mockControllerRepo) InitContextBucket(string) error                   { return nil }
func (m *mockControllerRepo) GetCtxBucket(string) (models.ContextBucket, error) { return nil, nil }
func (m *mockControllerRepo) GetTgBuckets() ([]string, error)                  { return nil, nil }
func (m *mockControllerRepo) Close()                                           {}

// mockControllerRunBucket implements models.RunBucket for controller testing
type mockControllerRunBucket struct {
	mu         sync.RWMutex
	runs       map[string]*models.Run
	updateCall int
}

func newMockControllerRunBucket() *mockControllerRunBucket {
	return &mockControllerRunBucket{
		runs:       make(map[string]*models.Run),
		updateCall: 0,
	}
}

func (m *mockControllerRunBucket) CreateRun(run *models.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.runs[run.ID] = run
	return nil
}

func (m *mockControllerRunBucket) GetRun(runID string) (*models.Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	run, exists := m.runs[runID]
	if !exists {
		return nil, models.ErrRunNotFound
	}
	return run, nil
}

func (m *mockControllerRunBucket) UpdateRun(run *models.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.runs[run.ID]; !exists {
		return models.ErrRunNotFound
	}
	m.updateCall++
	m.runs[run.ID] = run
	return nil
}

func (m *mockControllerRunBucket) getUpdateCallCount() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.updateCall
}

func (m *mockControllerRunBucket) DeleteRun(runID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.runs[runID]; !exists {
		return models.ErrRunNotFound
	}
	delete(m.runs, runID)
	return nil
}

func (m *mockControllerRunBucket) ListAllRuns() ([]*models.Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var allRuns []*models.Run
	for _, run := range m.runs {
		allRuns = append(allRuns, run)
	}
	return allRuns, nil
}

func (m *mockControllerRunBucket) addRun(run *models.Run) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.runs[run.ID] = run
}

func (m *mockControllerRunBucket) getRun(id string) *models.Run {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.runs[id]
}

// mockBackendRegistry implements BackendRegistry
type mockBackendRegistry struct {
	backend *mockLLMBackend
	err     error
}

func (m *mockBackendRegistry) GetBackend(name string) (LLMBackend, error) {
	if m.err != nil {
		return nil, m.err
	}
	return m.backend, nil
}

// mockLLMBackend implements LLMBackend
type mockLLMBackend struct {
	llm LLM
}

func (m *mockLLMBackend) GetLLM() LLM {
	return m.llm
}

// mockLLM implements LLM
type mockLLM struct {
	resp *llms.ContentResponse
	err  error
}

func (m *mockLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	if m.err != nil {
		return nil, m.err
	}
	return m.resp, nil
}

func (m *mockLLM) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	if m.err != nil {
		return "", m.err
	}
	if m.resp != nil && len(m.resp.Choices) > 0 {
		return m.resp.Choices[0].Content, nil
	}
	return "", nil
}

// mockToolExecutor implements ToolExecutor
type mockToolExecutor struct {
	tools []llms.Tool
}

func (m *mockToolExecutor) GetToolSchemas() []llms.Tool {
	return m.tools
}

func (m *mockToolExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	return nil, nil
}

// mockResponseSender implements ResponseSender
type mockResponseSender struct {
	mu       sync.Mutex
	messages map[int64][]string
	err      error
}

func newMockResponseSender() *mockResponseSender {
	return &mockResponseSender{
		messages: make(map[int64][]string),
	}
}

func (m *mockResponseSender) SendResponse(chatID int64, message string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.err != nil {
		return m.err
	}
	m.messages[chatID] = append(m.messages[chatID], message)
	return nil
}

func (m *mockResponseSender) getMessages(chatID int64) []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]string(nil), m.messages[chatID]...)
}

// mockPromptSubmitter implements PromptSubmitter
type mockPromptSubmitter struct {
	mu      sync.Mutex
	prompts map[int64][]string
	err     error
}

func newMockPromptSubmitter() *mockPromptSubmitter {
	return &mockPromptSubmitter{
		prompts: make(map[int64][]string),
	}
}

func (m *mockPromptSubmitter) SubmitPrompt(chatID int64, prompt string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.err != nil {
		return m.err
	}
	m.prompts[chatID] = append(m.prompts[chatID], prompt)
	return nil
}

func (m *mockPromptSubmitter) getPrompts(chatID int64) []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]string(nil), m.prompts[chatID]...)
}

// mockAgentExecutor implements AgentExecutor
type mockAgentExecutor struct {
	mu        sync.Mutex
	submitted []*AgentTask
	err       error
}

func newMockAgentExecutor() *mockAgentExecutor {
	return &mockAgentExecutor{
		submitted: make([]*AgentTask, 0),
	}
}

func (m *mockAgentExecutor) Submit(ctx context.Context, task *AgentTask) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.err != nil {
		return m.err
	}
	m.submitted = append(m.submitted, task)
	return nil
}

func (m *mockAgentExecutor) getSubmittedTasks() []*AgentTask {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]*AgentTask(nil), m.submitted...)
}

// ============================================================================
// Unit Tests
// ============================================================================

// TestNewController_RequiredDependencies tests that all dependencies are validated
func TestNewController_RequiredDependencies(t *testing.T) {
	cfg := DefaultControllerConfig()
	triggerCh := make(chan struct{}, 1)

	tests := []struct {
		name       string
		repo       models.Repository
		triggerCh  chan struct{}
		registry   BackendRegistry
		toolExec   ToolExecutor
		respSender ResponseSender
		promptSub  PromptSubmitter
		agentExec  AgentExecutor
		wantErr    string
	}{
		{
			name:       "nil repository",
			repo:       nil,
			triggerCh:  triggerCh,
			registry:   &mockBackendRegistry{},
			toolExec:   &mockToolExecutor{},
			respSender: newMockResponseSender(),
			promptSub:  newMockPromptSubmitter(),
			agentExec:  newMockAgentExecutor(),
			wantErr:    "repository is required",
		},
		{
			name:       "nil trigger channel",
			repo:       newMockControllerRepo(),
			triggerCh:  nil,
			registry:   &mockBackendRegistry{},
			toolExec:   &mockToolExecutor{},
			respSender: newMockResponseSender(),
			promptSub:  newMockPromptSubmitter(),
			agentExec:  newMockAgentExecutor(),
			wantErr:    "trigger channel is required",
		},
		{
			name:       "nil backend registry",
			repo:       newMockControllerRepo(),
			triggerCh:  triggerCh,
			registry:   nil,
			toolExec:   &mockToolExecutor{},
			respSender: newMockResponseSender(),
			promptSub:  newMockPromptSubmitter(),
			agentExec:  newMockAgentExecutor(),
			wantErr:    "backend registry is required",
		},
		{
			name:       "nil tool executor",
			repo:       newMockControllerRepo(),
			triggerCh:  triggerCh,
			registry:   &mockBackendRegistry{},
			toolExec:   nil,
			respSender: newMockResponseSender(),
			promptSub:  newMockPromptSubmitter(),
			agentExec:  newMockAgentExecutor(),
			wantErr:    "tool executor is required",
		},
		{
			name:       "nil response sender",
			repo:       newMockControllerRepo(),
			triggerCh:  triggerCh,
			registry:   &mockBackendRegistry{},
			toolExec:   &mockToolExecutor{},
			respSender: nil,
			promptSub:  newMockPromptSubmitter(),
			agentExec:  newMockAgentExecutor(),
			wantErr:    "response sender is required",
		},
		{
			name:       "nil prompt submitter",
			repo:       newMockControllerRepo(),
			triggerCh:  triggerCh,
			registry:   &mockBackendRegistry{},
			toolExec:   &mockToolExecutor{},
			respSender: newMockResponseSender(),
			promptSub:  nil,
			agentExec:  newMockAgentExecutor(),
			wantErr:    "prompt submitter is required",
		},
		{
			name:       "nil agent executor",
			repo:       newMockControllerRepo(),
			triggerCh:  triggerCh,
			registry:   &mockBackendRegistry{},
			toolExec:   &mockToolExecutor{},
			respSender: newMockResponseSender(),
			promptSub:  newMockPromptSubmitter(),
			agentExec:  nil,
			wantErr:    "agent executor is required",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := NewController(
				cfg,
				tt.repo,
				tt.triggerCh,
				tt.registry,
				tt.toolExec,
				tt.respSender,
				tt.promptSub,
				tt.agentExec,
			)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}
}

// TestNewController_CreatesArchiveDir tests that archive directory is created
func TestNewController_CreatesArchiveDir(t *testing.T) {
	// Arrange
	tmpDir := t.TempDir()
	archiveDir := filepath.Join(tmpDir, "archives", "cron-runs")

	cfg := ControllerConfig{
		ControllerInterval: 30 * time.Second,
		ArchiveInterval:    5 * time.Minute,
		ArchiveAfter:       24 * time.Hour,
		ArchiveDir:         archiveDir,
	}

	// Act
	_, err := NewController(
		cfg,
		newMockControllerRepo(),
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		newMockPromptSubmitter(),
		newMockAgentExecutor(),
	)

	// Assert
	require.NoError(t, err)
	_, err = os.Stat(archiveDir)
	assert.NoError(t, err, "archive directory should exist")
}

// TestController_StartStop tests basic lifecycle
func TestController_StartStop(t *testing.T) {
	// Arrange
	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 100 * time.Millisecond
	cfg.ArchiveInterval = 100 * time.Millisecond

	ctrl, err := NewController(
		cfg,
		newMockControllerRepo(),
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		newMockPromptSubmitter(),
		newMockAgentExecutor(),
	)
	require.NoError(t, err)

	// Act
	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	assert.True(t, ctrl.IsRunning())

	// Let it run briefly
	time.Sleep(50 * time.Millisecond)

	ctrl.Stop()
	assert.False(t, ctrl.IsRunning())
}

// TestController_StartTwice tests that starting twice returns error
func TestController_StartTwice(t *testing.T) {
	// Arrange
	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 1 * time.Second

	ctrl, err := NewController(
		cfg,
		newMockControllerRepo(),
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		newMockPromptSubmitter(),
		newMockAgentExecutor(),
	)
	require.NoError(t, err)

	// Act
	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	err = ctrl.Start(context.Background())

	// Assert
	require.Error(t, err)
	assert.Contains(t, err.Error(), "already running")
}

// TestController_StopIdempotent tests that Stop is idempotent
func TestController_StopIdempotent(t *testing.T) {
	// Arrange
	cfg := DefaultControllerConfig()
	ctrl, err := NewController(
		cfg,
		newMockControllerRepo(),
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		newMockPromptSubmitter(),
		newMockAgentExecutor(),
	)
	require.NoError(t, err)

	err = ctrl.Start(context.Background())
	require.NoError(t, err)

	// Act - call Stop multiple times
	ctrl.Stop()
	ctrl.Stop() // Should not panic
	ctrl.Stop()

	// Assert
	assert.False(t, ctrl.IsRunning())
}

// TestController_ReconcileProcessesPendingRuns tests that reconcile processes pending runs
func TestController_ReconcileProcessesPendingRuns(t *testing.T) {
	// Arrange
	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 10 * time.Second // Long interval, we'll trigger manually

	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-123")
	bucket := runBucket.(*mockControllerRunBucket)

	// Add a pending run
	run := &Run{
		ID:            "run-1",
		ChatID:        123,
		JobName:       "test-job",
		Status:        StatusPending,
		Prompt:        "Test prompt",
		RunAsSubagent: false,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	}
	bucket.addRun(run)

	promptSubmitter := newMockPromptSubmitter()

	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		promptSubmitter,
		newMockAgentExecutor(),
	)
	require.NoError(t, err)

	// Act
	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	// Trigger reconcile manually
	ctrl.reconcile()

	// Wait for async goroutine to complete with polling
	var updatedRun *Run
	for i := range 20 {
		time.Sleep(50 * time.Millisecond)
		updatedRun = bucket.getRun("run-1")
		if updatedRun.Status == StatusSubmitted {
			break
		}
		_ = i // Avoid unused variable error
	}

	// Assert
	prompts := promptSubmitter.getPrompts(123)
	assert.Len(t, prompts, 1)
	assert.Equal(t, "Test prompt", prompts[0])

	// Verify run status changed to submitted (not completed)
	assert.Equal(t, StatusSubmitted, updatedRun.Status, "Expected status to be submitted after goroutine completes")
}

// TestController_SubagentFlow tests subagent execution flow
func TestController_SubagentFlow(t *testing.T) {
	// Arrange
	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 10 * time.Second

	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-456")
	bucket := runBucket.(*mockControllerRunBucket)

	// Add a pending run with RunAsSubagent=true
	run := &Run{
		ID:            "run-subagent-1",
		ChatID:        456,
		JobName:       "subagent-job",
		Status:        StatusPending,
		Prompt:        "Execute with tools",
		RunAsSubagent: true,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	}
	bucket.addRun(run)

	agentExecutor := newMockAgentExecutor()
	backend := &mockLLMBackend{llm: &mockLLM{}}

	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{backend: backend},
		&mockToolExecutor{tools: []llms.Tool{}},
		newMockResponseSender(),
		newMockPromptSubmitter(),
		agentExecutor,
	)
	require.NoError(t, err)

	// Act
	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	// Trigger reconcile
	ctrl.reconcile()

	// Wait for async processing
	time.Sleep(100 * time.Millisecond)

	// Assert
	tasks := agentExecutor.getSubmittedTasks()
	assert.Len(t, tasks, 1)
	assert.Equal(t, "run-subagent-1", tasks[0].ID)

	// Verify run status is running (submitted to pool)
	updatedRun := bucket.getRun("run-subagent-1")
	assert.Equal(t, StatusRunning, updatedRun.Status)
}

// TestController_DirectMessageFlow_PromptSubmitError tests error handling in direct flow
func TestController_DirectMessageFlow_PromptSubmitError(t *testing.T) {
	// Arrange
	cfg := DefaultControllerConfig()

	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-789")
	bucket := runBucket.(*mockControllerRunBucket)

	run := &Run{
		ID:            "run-direct-err",
		ChatID:        789,
		JobName:       "direct-job",
		Status:        StatusPending,
		Prompt:        "Test prompt",
		RunAsSubagent: false,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	}
	bucket.addRun(run)

	promptSubmitter := newMockPromptSubmitter()
	promptSubmitter.err = errors.New("queue error")

	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		promptSubmitter,
		newMockAgentExecutor(),
	)
	require.NoError(t, err)

	// Act
	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	ctrl.reconcile()

	// Wait for async goroutine to complete
	time.Sleep(100 * time.Millisecond)

	// Assert
	updatedRun := bucket.getRun("run-direct-err")
	assert.Equal(t, StatusFailed, updatedRun.Status)
	assert.Contains(t, updatedRun.Error, "failed to submit prompt")
}

// TestController_ArchiveOldRuns tests archival of old runs
func TestController_ArchiveOldRuns(t *testing.T) {
	// Arrange
	tmpDir := t.TempDir()
	archiveDir := filepath.Join(tmpDir, "archives")

	cfg := ControllerConfig{
		ControllerInterval: 10 * time.Second,
		ArchiveInterval:    10 * time.Second,
		ArchiveAfter:       1 * time.Hour,
		ArchiveDir:         archiveDir,
	}

	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-archive")
	bucket := runBucket.(*mockControllerRunBucket)

	// Add a completed run older than ArchiveAfter
	oldTime := time.Now().Add(-2 * time.Hour)
	run := &Run{
		ID:            "run-old",
		ChatID:        999,
		JobName:       "old-job",
		Status:        StatusCompleted,
		Prompt:        "Old prompt",
		Result:        "Old result",
		ScheduledFor:  oldTime,
		CreatedAt:     oldTime,
		CompletedAt:   &oldTime,
	}
	bucket.addRun(run)

	// Add a recent completed run (should not be archived)
	recentTime := time.Now().Add(-30 * time.Minute)
	recentRun := &Run{
		ID:            "run-recent",
		ChatID:        999,
		JobName:       "recent-job",
		Status:        StatusCompleted,
		Prompt:        "Recent prompt",
		Result:        "Recent result",
		ScheduledFor:  recentTime,
		CreatedAt:     recentTime,
		CompletedAt:   &recentTime,
	}
	bucket.addRun(recentRun)

	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		newMockPromptSubmitter(),
		newMockAgentExecutor(),
	)
	require.NoError(t, err)

	// Act
	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	ctrl.archiveOldRuns()

	// Assert
	// Old run should be deleted
	assert.Nil(t, bucket.getRun("run-old"))

	// Recent run should still exist
	assert.NotNil(t, bucket.getRun("run-recent"))

	// Archive file should exist and contain the old run
	files, _ := filepath.Glob(filepath.Join(archiveDir, "*.jsonl"))
	require.Len(t, files, 1)

	// Verify file content
	content, err := os.ReadFile(files[0])
	require.NoError(t, err)
	assert.Contains(t, string(content), "run-old")
	assert.NotContains(t, string(content), "run-recent")
}

// TestController_TriggerChannel tests that trigger channel wakes up controller
func TestController_TriggerChannel(t *testing.T) {
	// Arrange
	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 10 * time.Second // Long interval

	triggerCh := make(chan struct{}, 1)
	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-trigger")
	bucket := runBucket.(*mockControllerRunBucket)

	run := &Run{
		ID:            "run-trigger",
		ChatID:        111,
		JobName:       "trigger-job",
		Status:        StatusPending,
		Prompt:        "Trigger test",
		RunAsSubagent: false,
		ScheduledFor:  time.Now().Add(-1 * time.Minute),
		CreatedAt:     time.Now().Add(-1 * time.Minute),
	}
	bucket.addRun(run)

	promptSubmitter := newMockPromptSubmitter()

	ctrl, err := NewController(
		cfg,
		repo,
		triggerCh,
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		promptSubmitter,
		newMockAgentExecutor(),
	)
	require.NoError(t, err)

	// Act
	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	// Trigger via channel
	triggerCh <- struct{}{}

	// Wait for processing
	time.Sleep(100 * time.Millisecond)

	// Assert
	prompts := promptSubmitter.getPrompts(111)
	assert.Len(t, prompts, 1)
}

// TestExtractResponseText tests the helper function
func TestExtractResponseText(t *testing.T) {
	tests := []struct {
		name     string
		resp     *llms.ContentResponse
		expected string
	}{
		{
			name:     "nil response",
			resp:     nil,
			expected: "",
		},
		{
			name:     "empty choices",
			resp:     &llms.ContentResponse{Choices: []*llms.ContentChoice{}},
			expected: "",
		},
		{
			name: "single choice with content",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{Content: "Hello, world!"},
				},
			},
			expected: "Hello, world!",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := extractResponseText(tt.resp)
			assert.Equal(t, tt.expected, result)
		})
	}
}

// TestController_RecoveryPass tests that recovery finds zombie runs in running state
// and marks them as failed
func TestController_RecoveryPass(t *testing.T) {
	// Arrange
	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 10 * time.Second

	repo := newMockControllerRepo()

	// Add a zombie run in running state (simulating unclean shutdown)
	bucket1, _ := repo.GetRunBucket("chat-1")
	b1 := bucket1.(*mockControllerRunBucket)
	zombieRun := &Run{
		ID:            "zombie-run-1",
		ChatID:        1,
		JobName:       "zombie-job",
		Status:        StatusRunning,
		Prompt:        "Zombie prompt",
		RunAsSubagent: false,
		ScheduledFor:  time.Now().Add(-2 * time.Hour),
		CreatedAt:     time.Now().Add(-2 * time.Hour),
	}
	b1.addRun(zombieRun)

	// Add a pending run (should not be affected)
	pendingRun := &Run{
		ID:            "pending-run-1",
		ChatID:        1,
		JobName:       "pending-job",
		Status:        StatusPending,
		Prompt:        "Pending prompt",
		RunAsSubagent: false,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	}
	b1.addRun(pendingRun)

	// Add another zombie run in a different bucket
	bucket2, _ := repo.GetRunBucket("chat-2")
	b2 := bucket2.(*mockControllerRunBucket)
	zombieRun2 := &Run{
		ID:            "zombie-run-2",
		ChatID:        2,
		JobName:       "zombie-job-2",
		Status:        StatusRunning,
		Prompt:        "Zombie prompt 2",
		RunAsSubagent: true,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	}
	b2.addRun(zombieRun2)

	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		newMockResponseSender(),
		newMockPromptSubmitter(),
		newMockAgentExecutor(),
	)
	require.NoError(t, err)

	// Act - Start triggers recovery
	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	// Wait briefly for startup
	time.Sleep(50 * time.Millisecond)

	// Assert - Zombie runs should be marked as failed
	recoveredRun1 := b1.getRun("zombie-run-1")
	assert.Equal(t, StatusFailed, recoveredRun1.Status)
	assert.Contains(t, recoveredRun1.Error, "interrupted by restart")

	recoveredRun2 := b2.getRun("zombie-run-2")
	assert.Equal(t, StatusFailed, recoveredRun2.Status)
	assert.Contains(t, recoveredRun2.Error, "interrupted by restart")

	// Pending run should remain pending
	unchangedRun := b1.getRun("pending-run-1")
	assert.Equal(t, StatusPending, unchangedRun.Status)
}

// TestController_SubmittedRunsAreArchivable tests that StatusSubmitted runs are included in filterArchivableRuns
func TestController_SubmittedRunsAreArchivable(t *testing.T) {
	// Arrange
	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-submitted")
	bucket := runBucket.(*mockControllerRunBucket)

	// Add a submitted run older than threshold
	oldTime := time.Now().Add(-2 * time.Hour)
	submittedRun := &models.Run{
		ID:            "run-submitted-old",
		ChatID:        123,
		JobName:       "submitted-job",
		Status:        models.StatusSubmitted,
		Prompt:        "Test prompt",
		Result:        "prompt submitted to queue",
		ScheduledFor:  oldTime,
		CreatedAt:     oldTime,
		CompletedAt:   &oldTime, // Submitted runs have CompletedAt set
	}
	bucket.addRun(submittedRun)

	// Add a recent submitted run (should not be archived yet)
	recentTime := time.Now().Add(-30 * time.Minute)
	recentSubmittedRun := &models.Run{
		ID:            "run-submitted-recent",
		ChatID:        123,
		JobName:       "recent-submitted-job",
		Status:        models.StatusSubmitted,
		Prompt:        "Recent prompt",
		Result:        "prompt submitted to queue",
		ScheduledFor:  recentTime,
		CreatedAt:     recentTime,
		CompletedAt:   &recentTime,
	}
	bucket.addRun(recentSubmittedRun)

	// Add a pending run (should not be archived)
	pendingRun := &models.Run{
		ID:            "run-pending",
		ChatID:        123,
		JobName:       "pending-job",
		Status:        models.StatusPending,
		Prompt:        "Pending prompt",
		ScheduledFor:  oldTime,
		CreatedAt:     oldTime,
	}
	bucket.addRun(pendingRun)

	// Act - get all runs and filter in memory
	threshold := time.Now().Add(-1 * time.Hour)
	allRuns, err := bucket.ListAllRuns()
	require.NoError(t, err)

	// Use the filter helper function
	archivableRuns := filterArchivableRuns(allRuns, threshold)

	// Assert
	require.Len(t, archivableRuns, 1)
	assert.Equal(t, "run-submitted-old", archivableRuns[0].ID)
	assert.Equal(t, StatusSubmitted, archivableRuns[0].Status)

	// Verify the old submitted run is included in archivable list
	// and recent submitted run and pending run are excluded
	var foundOld, foundRecent, foundPending bool
	for _, run := range archivableRuns {
		if run.ID == "run-submitted-old" {
			foundOld = true
		}
		if run.ID == "run-submitted-recent" {
			foundRecent = true
		}
		if run.ID == "run-pending" {
			foundPending = true
		}
	}
	assert.True(t, foundOld, "old submitted run should be archivable")
	assert.False(t, foundRecent, "recent submitted run should not be archivable yet")
	assert.False(t, foundPending, "pending run should not be archivable")
}
