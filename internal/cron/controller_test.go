package cron

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// ============================================================================
// Mock Implementations for Controller Testing
// ============================================================================

// mockControllerRepo implements models.Repository for controller testing
type mockControllerRepo struct {
	mu         sync.RWMutex
	buckets    map[string]*mockControllerRunBucket
	ctxBuckets map[string]*testContextBucket
	ctxBkt     models.ContextBucket
	ctxErr     error
}

func newMockControllerRepo() *mockControllerRepo {
	return &mockControllerRepo{
		buckets:    make(map[string]*mockControllerRunBucket),
		ctxBuckets: make(map[string]*testContextBucket),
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
func (m *mockControllerRepo) CreateBucket(string) error       { return nil }
func (m *mockControllerRepo) DeleteBucket(string) error       { return nil }
func (m *mockControllerRepo) InitContextBucket(string) error  { return nil }
func (m *mockControllerRepo) GetTgBuckets() ([]string, error) { return nil, nil }
func (m *mockControllerRepo) Close()                          {}

func (m *mockControllerRepo) GetCtxBucket(bucketName string) (models.ContextBucket, error) {
	if m.ctxErr != nil {
		return nil, m.ctxErr
	}
	if m.ctxBkt != nil {
		return m.ctxBkt, nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if bucket, exists := m.ctxBuckets[bucketName]; exists {
		return bucket, nil
	}
	m.ctxBuckets[bucketName] = newTestContextBucket()
	return m.ctxBuckets[bucketName], nil
}

func (m *mockControllerRepo) setCtxBucket(bkt models.ContextBucket) {
	m.ctxBkt = bkt
}

func (m *mockControllerRepo) setCtxBucketError(err error) {
	m.ctxErr = err
}

// mockControllerRunBucket implements models.RunBucket for controller testing
type mockControllerRunBucket struct {
	mu sync.RWMutex
	// Stored values stay independent of the controller's mutable run until
	// UpdateRun publishes them, matching the serialized repository boundary.
	runs       map[string]models.Run
	updateCall int
}

func newMockControllerRunBucket() *mockControllerRunBucket {
	return &mockControllerRunBucket{
		runs:       make(map[string]models.Run),
		updateCall: 0,
	}
}

func (m *mockControllerRunBucket) CreateRun(run *models.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.runs[run.ID] = *run
	return nil
}

func (m *mockControllerRunBucket) GetRun(runID string) (*models.Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	run, exists := m.runs[runID]
	if !exists {
		return nil, models.ErrRunNotFound
	}
	return &run, nil
}

func (m *mockControllerRunBucket) UpdateRun(run *models.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.runs[run.ID]; !exists {
		return models.ErrRunNotFound
	}
	m.updateCall++
	m.runs[run.ID] = *run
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
		allRuns = append(allRuns, &run)
	}
	return allRuns, nil
}

func (m *mockControllerRunBucket) addRun(run *models.Run) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.runs[run.ID] = *run
}

func (m *mockControllerRunBucket) getRun(id string) *models.Run {
	m.mu.RLock()
	defer m.mu.RUnlock()
	run, exists := m.runs[id]
	if !exists {
		return nil
	}
	return &run
}

// mockBackendRegistry implements BackendRegistry
type mockBackendRegistry struct {
	backend      *mockLLMBackend
	err          error
	coreRegistry *core.BackendRegistry
	byPurpose    map[models.ModelPurpose]*mockLLMBackend
	requested    []core.AgentBackendOptions
}

func (m *mockBackendRegistry) ResolveAgentBackend(opts core.AgentBackendOptions) (LLMBackend, error) {
	m.requested = append(m.requested, opts)
	if m.err != nil {
		return nil, m.err
	}
	if backend := m.byPurpose[opts.FilePurpose]; backend != nil {
		return backend, nil
	}
	if m.backend == nil {
		return nil, errors.New("backend default not found")
	}
	return m.backend, nil
}

func (m *mockBackendRegistry) CoreRegistry() *core.BackendRegistry {
	return m.coreRegistry
}

// mockLLMBackend implements LLMBackend
type mockLLMBackend struct {
	llm           LLM
	contextLength int
	name          string
	maxTokens     int
	coreBackend   *core.Backend
}

func (m *mockLLMBackend) ChatOrigin() messagestorage.Origin {
	return messagestorage.Origin{API: "openai_chat", Backend: "test", Model: "test-model"}
}

func (m *mockLLMBackend) GetLLM() LLM {
	return m.llm
}

// ContextLength reports the configured fake capacity; zero leaves
// percentage checking disabled.
func (m *mockLLMBackend) ContextLength() int {
	return m.contextLength
}

// GetThinkingMode reports a fixed non-default mode so option pins can tell
// a backend-derived value from any hardcoded literal.
func (m *mockLLMBackend) GetThinkingMode() llms.ThinkingMode {
	return llms.ThinkingModeLow
}

func (m *mockLLMBackend) GetName() string { return m.name }

func (m *mockLLMBackend) GetMaxTokens() int { return m.maxTokens }

func (m *mockLLMBackend) CoreBackend() *core.Backend { return m.coreBackend }

// mockLLM implements LLM
type mockLLM struct {
	resp *llms.ContentResponse
	err  error
	// responses is a script consumed in order by GenerateContent when set;
	// the last entry repeats once the script is exhausted. When empty the
	// fixed resp above is returned as before.
	responses []*llms.ContentResponse
	next      int
	// capturedOpts records the option set of every GenerateContent call so
	// request-level assertions can materialize what the leaf actually sent.
	capturedOpts [][]llms.CallOption
	// capturedMessages records a detached slice of each request's messages so
	// compaction assertions can inspect what the model actually received.
	capturedMessages [][]llms.MessageContent
	calls            int
}

func (m *mockLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	m.calls++
	m.capturedOpts = append(m.capturedOpts, opts)
	m.capturedMessages = append(m.capturedMessages, append([]llms.MessageContent(nil), messages...))
	if m.err != nil {
		return nil, m.err
	}
	if len(m.responses) > 0 {
		if m.next >= len(m.responses) {
			m.next = len(m.responses) - 1
		}
		scripted := m.responses[m.next]
		m.next++
		return scripted, nil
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
	tools            []llms.Tool
	calls            []llms.ToolCall
	filteredExcludes []string
	result           any
	results          []any
}

func (m *mockToolExecutor) GetToolSchemas() []llms.Tool {
	return m.tools
}

// GetFilteredToolSchemas records the caller's exclusion input and returns
// the fixture minus exactly those names.
func (m *mockToolExecutor) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	m.filteredExcludes = slices.Clone(excludeTools)
	excluded := make(map[string]bool, len(excludeTools))
	for _, name := range excludeTools {
		excluded[name] = true
	}
	return slices.DeleteFunc(slices.Clone(m.tools), func(tool llms.Tool) bool {
		return tool.Function != nil && excluded[tool.Function.Name]
	})
}

func (m *mockToolExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	m.calls = append(m.calls, tc)
	if len(m.results) > 0 {
		index := len(m.calls) - 1
		if index >= len(m.results) {
			index = len(m.results) - 1
		}
		return m.results[index], nil
	}
	if m.result != nil {
		return m.result, nil
	}
	return "", nil
}

// mockResponseSender implements ResponseSender
type mockResponseSender struct {
	mu        sync.Mutex
	messages  map[int64][]string
	sentTypes map[int64][]models.MsgType
	err       error
}

func newMockResponseSender() *mockResponseSender {
	return &mockResponseSender{
		messages:  make(map[int64][]string),
		sentTypes: make(map[int64][]models.MsgType),
	}
}

func (m *mockResponseSender) SendResponse(chatID int64, message string, msgType models.MsgType) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.err != nil {
		return m.err
	}
	m.messages[chatID] = append(m.messages[chatID], message)
	m.sentTypes[chatID] = append(m.sentTypes[chatID], msgType)
	return nil
}

func (m *mockResponseSender) getMessages(chatID int64) []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]string(nil), m.messages[chatID]...)
}

func (m *mockResponseSender) getSentTypes(chatID int64) []models.MsgType {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]models.MsgType(nil), m.sentTypes[chatID]...)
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
	pool      *agentpool.AgentPool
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

func (m *mockAgentExecutor) Pool() *agentpool.AgentPool {
	return m.pool
}

func (m *mockAgentExecutor) getSubmittedTasks() []*AgentTask {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]*AgentTask(nil), m.submitted...)
}

// mockAgentResolver implements AgentResolver for tests.
type mockAgentResolver struct{}

func newMockAgentResolver() *mockAgentResolver {
	return &mockAgentResolver{}
}

func (m *mockAgentResolver) GetAgent(name string) (*agents.Agent, error) {
	return nil, fmt.Errorf("agent not found: %s", name)
}

// mockContextBucket implements models.ContextBucket for context building tests.
type mockContextBucket struct {
	data     map[string][]byte
	messages []*models.Message
	getErr   error
	ctxErr   error
}

func newMockContextBucket() *mockContextBucket {
	return &mockContextBucket{
		data: make(map[string][]byte),
	}
}

func (m *mockContextBucket) CreateNestedBucket(string) error              { return nil }
func (m *mockContextBucket) StoreMessages(string, []models.Message) error { return nil }
func (m *mockContextBucket) GetCurrentContext(string) ([]*models.Message, error) {
	if m.ctxErr != nil {
		return nil, m.ctxErr
	}
	return m.messages, nil
}
func (m *mockContextBucket) StoreAndSwitchContext(string, []*models.Message) error { return nil }

// GetLastMessage mirrors the real bucket: a nil message with a nil error
// when the context is empty.
func (m *mockContextBucket) GetLastMessage(string) (*models.Message, error) { return nil, nil } //nolint:nilnil
func (m *mockContextBucket) ShrinkTo(string, int) error                     { return nil }
func (m *mockContextBucket) Set(string, []byte) error                       { return nil }
func (m *mockContextBucket) Get(key string) ([]byte, error) {
	if m.getErr != nil {
		return nil, m.getErr
	}
	val, ok := m.data[key]
	if !ok {
		return nil, nil
	}
	return val, nil
}

func (m *mockContextBucket) setData(key string, value []byte) {
	m.data[key] = value
}

// testContextBucket is an in-memory ContextBucket whose StoreMessages and
// StoreAndSwitchContext actually retain messages, matching the semantics the
// ctxbuild Manager relies on. The mockContextBucket above has no-op store
// methods and cannot back a real Build.
type testContextBucket struct {
	mu       sync.RWMutex
	messages map[string][]*models.Message
	data     map[string][]byte
}

func newTestContextBucket() *testContextBucket {
	return &testContextBucket{
		messages: make(map[string][]*models.Message),
		data:     make(map[string][]byte),
	}
}

func (b *testContextBucket) CreateNestedBucket(bucketName string) error { return nil }

func (b *testContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	for i := range messages {
		msgCopy := messages[i]
		b.messages[prefix] = append(b.messages[prefix], &msgCopy)
	}
	return nil
}

func (b *testContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if msgs, exists := b.messages[prefix]; exists {
		result := make([]*models.Message, len(msgs))
		copy(result, msgs)
		return result, nil
	}
	return []*models.Message{}, nil
}

func (b *testContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.messages[prefix] = make([]*models.Message, len(ctxMsgs))
	copy(b.messages[prefix], ctxMsgs)
	return nil
}

func (b *testContextBucket) GetLastMessage(prefix string) (*models.Message, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if msgs, exists := b.messages[prefix]; exists && len(msgs) > 0 {
		return msgs[len(msgs)-1], nil
	}
	return nil, fmt.Errorf("no messages found for prefix %q", prefix)
}

func (b *testContextBucket) ShrinkTo(prefix string, keepLastN int) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if msgs, exists := b.messages[prefix]; exists && len(msgs) > keepLastN {
		b.messages[prefix] = msgs[len(msgs)-keepLastN:]
	}
	return nil
}

func (b *testContextBucket) Set(key string, value []byte) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.data[key] = value
	return nil
}

func (b *testContextBucket) Get(key string) ([]byte, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if value, exists := b.data[key]; exists {
		return value, nil
	}
	return nil, fmt.Errorf("key not found: %s", key)
}

var _ models.ContextBucket = (*testContextBucket)(nil)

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
				newMockAgentResolver(),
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
		newMockAgentResolver(),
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
		newMockAgentResolver(),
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
		newMockAgentResolver(),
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
		newMockAgentResolver(),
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
		newMockAgentResolver(),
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
	setupTestConfig(t)
	seedSkills(t, map[string]string{})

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
		newMockAgentResolver(),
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

// TestProcessSubagentFlow_GuardedExecutor verifies through the real
// controller construction path that a leaf tool call to an excluded tool
// name is rejected by the guard: the rejection arrives as tool-role error
// content and never reaches the executor.
func TestProcessSubagentFlow_GuardedExecutor(t *testing.T) {
	// Arrange
	setupTestConfig(t)
	seedSkills(t, map[string]string{})

	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 10 * time.Second

	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-456")
	bucket := runBucket.(*mockControllerRunBucket)

	run := &Run{
		ID:            "run-guarded-1",
		ChatID:        456,
		JobName:       "subagent-job",
		Status:        StatusPending,
		Prompt:        "Try delegating the work",
		RunAsSubagent: true,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	}
	bucket.addRun(run)

	agentExecutor := newMockAgentExecutor()
	scripted := &mockLLM{responses: []*llms.ContentResponse{
		{
			Choices: []*llms.ContentChoice{
				{
					ToolCalls: []llms.ToolCall{
						{
							ID:           "call-guard-1",
							FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: "{}"},
						},
					},
				},
			},
		},
		{
			Choices: []*llms.ContentChoice{
				{Content: "done without delegation"},
			},
		},
	}}
	backend := &mockLLMBackend{llm: scripted}
	executor := &mockToolExecutor{tools: []llms.Tool{}}

	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{backend: backend},
		executor,
		newMockResponseSender(),
		newMockPromptSubmitter(),
		agentExecutor,
		newMockAgentResolver(),
	)
	require.NoError(t, err)

	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	ctrl.reconcile()
	time.Sleep(100 * time.Millisecond)

	tasks := agentExecutor.getSubmittedTasks()
	require.Len(t, tasks, 1)

	// Act: run the leaf the same way the agent pool would.
	finalResp, err := tasks[0].Agent.Execute(context.Background(), tasks[0].History, tasks[0].LLMOptions...)
	require.NoError(t, err)
	require.NotNil(t, finalResp)
	require.Len(t, finalResp.Choices, 1)
	assert.Equal(t, "done without delegation", finalResp.Choices[0].Content)

	// Assert: the guard's rejection is present as tool-role content.
	var rejection string
	for _, msg := range *tasks[0].History {
		if msg.Role != llms.ChatMessageTypeTool {
			continue
		}
		for _, part := range msg.Parts {
			if toolResp, ok := part.(llms.ToolCallResponse); ok {
				rejection = toolResp.Content
			}
		}
	}
	assert.Contains(t, rejection, "delegate_task")
	assert.Contains(t, rejection, "not available inside a subagent session")
	assert.Contains(t, rejection, "continue")
	assert.Empty(t, executor.calls, "guarded call must never reach the tool executor")
}

// finalTextResponse builds a single-choice plain-text response for mock
// scripts.
func finalTextResponse(text string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: text}},
	}
}

// seededCronTools is the deterministic tool fixture: a fixed set in
// ascending Function.Name order mixing excluded and allowed names,
// mirroring the registry's name-sorted emission. Cron sends the fixture
// minus the shared exclusion list on both branches, matching the execution
// guard that rejects the same names.
func seededCronTools() []llms.Tool {
	names := []string{
		"add_memory",
		"add_triplet",
		"agent",
		"aletheia_solve",
		"attach_files",
		"context_compaction",
		"delegate_task",
		"delete_entity_edge",
		"delete_entity_node",
		"delete_episode",
		"get_episode_entities",
		"get_episodes",
		"get_weather",
		"image_generation",
		"orchestrator_status",
		"orchestrator_stop",
		"read_file",
		"search_memory_facts",
		"search_nodes",
	}
	tools := make([]llms.Tool, 0, len(names))
	for _, name := range names {
		tools = append(tools, llms.Tool{Type: "function", Function: &llms.FunctionDefinition{Name: name}})
	}
	return tools
}

// materializeCronOptions applies an option set to a fresh holder so opaque
// CallOption functions become comparable fields.
func materializeCronOptions(opts []llms.CallOption) *llms.CallOptions {
	holder := &llms.CallOptions{}
	for _, opt := range opts {
		opt(holder)
	}
	return holder
}

// cronToolNames maps a tools array to its function names, preserving order.
func cronToolNames(tools []llms.Tool) []string {
	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		names = append(names, tool.Function.Name)
	}
	return names
}

// TestProcessSubagentFlow_ForkRequestMatchesMainPath pins the fork run's
// outgoing request as it leaves the controller: the tools array filtered by
// the shared exclusion list (names, count, order), the backend resolved by
// name "default", and the field-level option set. The recorded task carries
// the production-built agent and options, so driving its Execute exercises
// the real construction wiring end to end against the capturing mock LLM.
// Interleave thinking is deliberately not compared: the openai provider
// never reads it.
func TestProcessSubagentFlow_ForkRequestMatchesMainPath(t *testing.T) {
	// Arrange
	setupTestConfig(t)
	seedSkills(t, map[string]string{})

	repo := newMockControllerRepo()
	seedHistory(t, repo, "123", &models.Message{Role: "user", Text: "history-marker"})

	runBucket, _ := repo.GetRunBucket("chat-123")
	bucket := runBucket.(*mockControllerRunBucket)
	bucket.addRun(&Run{
		ID:            "run-parity",
		ChatID:        123,
		JobName:       "parity-job",
		Status:        StatusPending,
		Prompt:        "do it",
		RunAsSubagent: true,
		ForkContext:   true,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	})

	tools := seededCronTools()
	executor := &mockToolExecutor{tools: tools}
	llm := &mockLLM{resp: finalTextResponse("done")}
	backend := &mockLLMBackend{llm: llm}
	registry := &mockBackendRegistry{backend: backend}

	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 10 * time.Second

	agentExecutor := newMockAgentExecutor()
	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		registry,
		executor,
		newMockResponseSender(),
		newMockPromptSubmitter(),
		agentExecutor,
		newMockAgentResolver(),
	)
	require.NoError(t, err)

	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	ctrl.reconcile()

	var tasks []*AgentTask
	for range 20 {
		time.Sleep(50 * time.Millisecond)
		tasks = agentExecutor.getSubmittedTasks()
		if len(tasks) == 1 {
			break
		}
	}
	require.Len(t, tasks, 1)

	// Act: drive the leaf the way the agent pool would.
	_, err = tasks[0].Agent.Execute(context.Background(), tasks[0].History, tasks[0].LLMOptions...)
	require.NoError(t, err)
	require.NotEmpty(t, llm.capturedOpts)

	// (a) tools: names, count, order — the seeded array minus the shared
	// exclusion list the controller asks the executor to withhold, so a
	// tool the execution guard would always reject never reaches the cron
	// prompt.
	holder := materializeCronOptions(llm.capturedOpts[0])
	assert.Equal(t, []string{"get_weather", "read_file"}, cronToolNames(holder.Tools))
	assert.Equal(t, lightweight.SubagentExcludedTools, executor.filteredExcludes,
		"the controller must filter with the shared exclusion list")
	for _, name := range []string{
		"add_memory",
		"search_nodes",
		"search_memory_facts",
		"get_episodes",
		"delete_entity_edge",
		"get_episode_entities",
		"delete_episode",
		"add_triplet",
		"delete_entity_node",
	} {
		assert.NotContains(t, cronToolNames(holder.Tools), name)
	}

	// (b) A fork requests only the terminal named default.
	assert.Equal(t, []core.AgentBackendOptions{{}}, registry.requested)
	assert.Same(t, llm, backend.GetLLM())

	// (c) options field-level.
	gotCfg := llms.GetThinkingConfig(holder)
	require.NotNil(t, gotCfg, "options must construct thinking explicitly")
	assert.Equal(t, llms.ThinkingModeLow, gotCfg.Mode)
	assert.Equal(t, 16384, gotCfg.BudgetTokens)
	assert.True(t, gotCfg.ReturnThinking)
}

func TestScheduledSubagentBackendFollowsEffectiveMode(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"cron-routing-skill": "skill marker"})

	for _, tc := range []struct {
		name      string
		fork      bool
		purpose   models.ModelPurpose
		want      string
		clientErr error
	}{
		{name: "isolated uses file", purpose: "cron-specialist", want: "specialist"},
		{name: "isolated misses to default", purpose: "unknown", want: "default"},
		{name: "fork retains default and history", fork: true, purpose: "cron-specialist", want: "default"},
		{name: "selected client failure", purpose: "cron-specialist", want: "specialist", clientErr: errors.New("generation refused")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			repo := newMockControllerRepo()
			seedHistory(t, repo, "74", &models.Message{Role: "user", Text: "inherited chat marker"})
			runBucket, err := repo.GetRunBucket("74")
			require.NoError(t, err)
			run := &models.Run{
				ID: "cron-routing", ChatID: 74, Status: models.StatusRunning,
				Prompt: "run prompt marker", Agent: "cron-routing", RunAsSubagent: true, ForkContext: tc.fork,
			}
			runBucket.(*mockControllerRunBucket).addRun(run)
			resolver := newConfigurableAgentResolver()
			resolver.content[run.Agent] = "agent prompt marker"
			resolver.skills[run.Agent] = []string{"cron-routing-skill"}
			resolver.purposes[run.Agent] = tc.purpose
			defaultClient := &mockLLM{resp: finalTextResponse("default")}
			customClient := &mockLLM{resp: finalTextResponse("specialist"), err: tc.clientErr}
			registry := &mockBackendRegistry{
				backend: &mockLLMBackend{llm: defaultClient, name: "default", contextLength: 16000},
				byPurpose: map[models.ModelPurpose]*mockLLMBackend{
					"cron-specialist": {llm: customClient, name: "cron-specialist", contextLength: 8000},
				},
			}
			executor := newMockAgentExecutor()
			ctrl := newTestController(t, repo, newMockResponseSender())
			ctrl.ctx = t.Context()
			ctrl.agentResolver = resolver
			ctrl.agentExecutor = executor
			ctrl.backendRegistry = registry

			ctrl.processSubagentFlow(run, runBucket)

			wantPurpose := tc.purpose
			if tc.fork {
				wantPurpose = ""
			}
			assert.Equal(t, []core.AgentBackendOptions{{AgentName: run.Agent, FilePurpose: wantPurpose}}, registry.requested)
			tasks := executor.getSubmittedTasks()
			require.Len(t, tasks, 1)
			resp, err := tasks[0].Agent.Execute(t.Context(), tasks[0].History, tasks[0].LLMOptions...)
			client, skipped := defaultClient, customClient
			if tc.want == "specialist" {
				client, skipped = customClient, defaultClient
			}
			if tc.clientErr != nil {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
				assert.Equal(t, tc.want, extractResponseText(resp))
			}
			assert.Zero(t, skipped.calls)
			require.Len(t, client.capturedMessages, 1)
			history := cronLayoutText(client.capturedMessages[0])
			assert.Equal(t, tc.fork, strings.Contains(history, "inherited chat marker"))
			assert.Contains(t, history, "agent prompt marker")
			assert.Contains(t, history, "skill marker")
			assert.Contains(t, history, "run prompt marker")
			assert.NotContains(t, history, "cron-specialist")
		})
	}
}

func newScheduledCompactionCallbackFixture(
	t *testing.T,
	executor *mockAgentExecutor,
) (*models.Run, *mockControllerRunBucket, *mockResponseSender) {
	t.Helper()
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	archiveDir := filepath.Join(t.TempDir(), "compaction-callback")
	enableScheduledLeafCompaction(t, archiveDir, "CALLBACK-CLEANUP-PROMPT")

	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("4646")
	require.NoError(t, err)
	bucket := runBucket.(*mockControllerRunBucket)
	backend := &mockLLMBackend{
		llm:           &mockLLM{},
		contextLength: 20000,
		name:          "cron-callback",
	}
	registry := &mockBackendRegistry{
		backend:      backend,
		coreRegistry: core.GetBackendRegistry(),
	}
	sender := newMockResponseSender()
	ctrl := newScheduledCompactionController(
		t, repo, registry, &mockToolExecutor{tools: cronCompactionTools()},
		sender, executor, newMockAgentResolver(),
	)
	run := &models.Run{
		ID:            "run-callback",
		ChatID:        4646,
		JobName:       "callback-job",
		Status:        models.StatusRunning,
		Prompt:        "callback prompt",
		RunAsSubagent: true,
	}
	bucket.addRun(run)
	ctrl.processSubagentFlow(run, runBucket)
	return run, bucket, sender
}

func newLocalCronPool(t *testing.T) *agentpool.AgentPool {
	t.Helper()
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	t.Cleanup(pool.StopAndWait)
	return pool
}

// TestProcessSubagentFlow_CompactionCallbackRunsOnce verifies the scheduled
// completion callback handles only the first result, clearing the inline
// binding first and never publishing a later duplicate result.
func TestProcessSubagentFlow_CompactionCallbackRunsOnce(t *testing.T) {
	executor := &mockAgentExecutor{pool: newLocalCronPool(t)}
	run, bucket, sender := newScheduledCompactionCallbackFixture(t, executor)
	tasks := executor.getSubmittedTasks()
	require.Len(t, tasks, 1)

	tasks[0].OnComplete(&AgentResult{
		TaskID:   tasks[0].ID,
		Response: finalTextResponse("only once"),
	})
	tasks[0].OnComplete(&AgentResult{
		TaskID: tasks[0].ID,
		Error:  errors.New("late duplicate result"),
	})
	assert.Equal(t, 1, bucket.getUpdateCallCount(),
		"a duplicate completion callback must not publish twice")
	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusCompleted, updated.Status)
	assert.Equal(t, "only once", updated.Result)
	assert.Equal(t, []string{"only once"}, sender.getMessages(4646))
}

// TestProcessSubagentFlow_CompactionPreservesGuard verifies the subagent
// execution guard still rejects excluded tools when scheduled compaction is
// enabled.
func TestProcessSubagentFlow_CompactionPreservesGuard(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	archiveDir := filepath.Join(t.TempDir(), "compaction-guard")
	enableScheduledLeafCompaction(t, archiveDir, "GUARD-CLEANUP")

	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("4747")
	require.NoError(t, err)
	run := &models.Run{
		ID:            "run-guard-compact",
		ChatID:        4747,
		JobName:       "guard-compact-job",
		Status:        models.StatusRunning,
		Prompt:        "try delegation with compaction enabled",
		RunAsSubagent: true,
	}
	bucket := runBucket.(*mockControllerRunBucket)
	bucket.addRun(run)

	scripted := &mockLLM{responses: []*llms.ContentResponse{
		{
			Choices: []*llms.ContentChoice{{
				ToolCalls: []llms.ToolCall{{
					ID:           "guard-compact-call",
					FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: "{}"},
				}},
			}},
		},
		finalTextResponse("guard held"),
	}}
	backend := &mockLLMBackend{
		llm:           scripted,
		contextLength: 20000,
		name:          "cron-guard",
	}
	registry := &mockBackendRegistry{
		backend:      backend,
		coreRegistry: core.GetBackendRegistry(),
	}
	toolExecutor := &mockToolExecutor{tools: cronCompactionTools()}
	executor := &mockAgentExecutor{pool: newLocalCronPool(t)}
	ctrl := newScheduledCompactionController(
		t, repo, registry, toolExecutor, newMockResponseSender(),
		executor, newMockAgentResolver(),
	)

	ctrl.processSubagentFlow(run, runBucket)

	tasks := executor.getSubmittedTasks()
	require.Len(t, tasks, 1)

	finalResp, err := tasks[0].Agent.Execute(t.Context(), tasks[0].History, tasks[0].LLMOptions...)
	require.NoError(t, err)
	require.NotNil(t, finalResp)
	require.Len(t, finalResp.Choices, 1)
	assert.Equal(t, "guard held", finalResp.Choices[0].Content)
	assert.Empty(t, toolExecutor.calls, "the guarded call must never reach the tool executor")
}

func TestProcessSubagentFlow_CompactionForkBuildFailureStillFails(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	archiveDir := filepath.Join(t.TempDir(), "compaction-fork-failure")
	enableScheduledLeafCompaction(t, archiveDir, "FORK-FAILURE-CLEANUP")

	repo := newMockControllerRepo()
	repo.setCtxBucketError(errors.New("storage unavailable"))
	runBucket, err := repo.GetRunBucket("4849")
	require.NoError(t, err)
	run := &models.Run{
		ID:            "run-fork-failure-compact",
		ChatID:        4849,
		JobName:       "fork-failure-job",
		Status:        models.StatusRunning,
		Prompt:        "fork should fail",
		RunAsSubagent: true,
		ForkContext:   true,
	}
	bucket := runBucket.(*mockControllerRunBucket)
	bucket.addRun(run)
	backend := &mockLLMBackend{llm: &mockLLM{}, contextLength: 20000, name: "cron-fork-failure"}
	registry := &mockBackendRegistry{backend: backend, coreRegistry: core.GetBackendRegistry()}
	executor := &mockAgentExecutor{pool: newLocalCronPool(t)}
	sender := newMockResponseSender()
	ctrl := newScheduledCompactionController(
		t, repo, registry, &mockToolExecutor{tools: cronCompactionTools()},
		sender, executor, newMockAgentResolver(),
	)

	ctrl.processSubagentFlow(run, runBucket)

	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusFailed, updated.Status)
	assert.Contains(t, updated.Error, "4849")
	assert.Contains(t, updated.Error, "run-fork-failure-compact")
	assert.Empty(t, executor.getSubmittedTasks())
	assert.Empty(t, sender.getMessages(4849))
	_, statErr := os.Stat(archiveDir)
	assert.True(t, os.IsNotExist(statErr))
}

func TestProcessSubagentFlow_CompactionFailureCallbackMapping(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want string
	}{
		{
			name: "storm",
			err:  fmt.Errorf("process failed: %w", lightweight.ErrCompactionStorm),
			want: "scheduled subagent failed: compaction storm - repeated ineffective compaction aborted the session",
		},
		{
			name: "mandatory budget",
			err:  fmt.Errorf("process failed: %w", lightweight.ErrMandatoryBudgetExceeded),
			want: "scheduled subagent failed: mandatory session content exceeds the usable input budget after compaction; reduce the task or raise models[].context_length or lower orchestrator.compaction.generation_reserve",
		},
		{
			name: "storage",
			err:  fmt.Errorf("process failed: %w", lightweight.ErrCompactionStorageFailed),
			want: "scheduled subagent failed: session compaction could not publish required archive files; check orchestrator.compaction.archive_dir permissions and available disk space",
		},
		{
			name: "canceled",
			err:  fmt.Errorf("process failed: %w", lightweight.ErrContextCancelled),
			want: "scheduled subagent stopped: execution was canceled; no result was produced",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			executor := &mockAgentExecutor{pool: newLocalCronPool(t)}
			run, bucket, sender := newScheduledCompactionCallbackFixture(t, executor)
			tasks := executor.getSubmittedTasks()
			require.Len(t, tasks, 1)

			errorResult := &AgentResult{TaskID: tasks[0].ID, Error: tt.err}
			tasks[0].OnComplete(errorResult)
			tasks[0].OnComplete(errorResult)

			assert.Equal(t, 1, bucket.getUpdateCallCount())
			updated := bucket.getRun(run.ID)
			require.NotNil(t, updated)
			assert.Equal(t, models.StatusFailed, updated.Status)
			assert.Equal(t, tt.want, updated.Error)
			assert.Empty(t, sender.getMessages(4646),
				"a failed scheduled run must not publish a chat result")
		})
	}
}

func TestProcessSubagentFlow_CompactionQueueFullLeavesRunForRetry(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	archiveDir := filepath.Join(t.TempDir(), "compaction-queue-full")
	enableScheduledLeafCompaction(t, archiveDir, "QUEUE-FULL-CLEANUP")

	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("4747")
	require.NoError(t, err)
	bucket := runBucket.(*mockControllerRunBucket)
	run := &models.Run{
		ID:            "run-queue-full",
		ChatID:        4747,
		JobName:       "queue-full-job",
		Status:        models.StatusPending,
		Prompt:        "queue full prompt",
		RunAsSubagent: true,
	}
	require.NoError(t, run.MarkRunning())
	bucket.addRun(run)
	backend := &mockLLMBackend{llm: &mockLLM{}, contextLength: 20000, name: "cron-queue-full"}
	registry := &mockBackendRegistry{backend: backend, coreRegistry: core.GetBackendRegistry()}
	executor := &mockAgentExecutor{
		err:  ErrAgentPoolFull,
		pool: newLocalCronPool(t),
	}
	sender := newMockResponseSender()
	ctrl := newScheduledCompactionController(
		t, repo, registry, &mockToolExecutor{tools: cronCompactionTools()},
		sender, executor, newMockAgentResolver(),
	)

	ctrl.processSubagentFlow(run, runBucket)

	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusPending, updated.Status,
		"queue-full admission failure keeps the run for retry")
	assert.Empty(t, updated.Error)
	require.Nil(t, updated.StartedAt)
	require.Nil(t, updated.CompletedAt)
	require.Equal(t, 1, bucket.getUpdateCallCount())
	assert.Empty(t, sender.getMessages(4747))
	assert.Empty(t, executor.getSubmittedTasks())
	_, statErr := os.Stat(archiveDir)
	assert.True(t, os.IsNotExist(statErr),
		"queue-full leaves no archive storage behind")
	executor.err = nil
	ctrl.reconcile()
	require.Eventually(t, func() bool { return len(executor.getSubmittedTasks()) == 1 }, time.Second, time.Millisecond)
	task := executor.getSubmittedTasks()[0]
	require.Equal(t, run.ID, task.ID)
	task.OnComplete(&AgentResult{TaskID: task.ID})
	ctrl.reconcile()
	require.Equal(t, models.StatusCompleted, bucket.getRun(run.ID).Status)
	require.Len(t, executor.getSubmittedTasks(), 1)
}

func TestProcessSubagentFlow_CompactionSetupFailureMarksRunFailed(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	archiveDir := filepath.Join(t.TempDir(), "compaction-setup-failure")
	enableScheduledLeafCompaction(t, archiveDir, "SETUP-FAILURE-CLEANUP")

	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("4848")
	require.NoError(t, err)
	bucket := runBucket.(*mockControllerRunBucket)
	run := &models.Run{
		ID:            "run-setup-failure",
		ChatID:        4848,
		JobName:       "setup-failure-job",
		Status:        models.StatusRunning,
		Prompt:        "setup failure prompt",
		RunAsSubagent: true,
	}
	bucket.addRun(run)
	backend := &mockLLMBackend{llm: &mockLLM{}, contextLength: 20000, name: "cron-setup-failure"}
	registry := &mockBackendRegistry{backend: backend, coreRegistry: core.GetBackendRegistry()}
	executor := &mockAgentExecutor{} // nil pool makes session setup fail
	sender := newMockResponseSender()
	ctrl := newScheduledCompactionController(
		t, repo, registry, &mockToolExecutor{tools: cronCompactionTools()},
		sender, executor, newMockAgentResolver(),
	)

	ctrl.processSubagentFlow(run, runBucket)

	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusFailed, updated.Status)
	assert.Contains(t, updated.Error, "scheduled subagent compaction setup failed")
	assert.Contains(t, updated.Error, "agent pool")
	assert.Contains(t, updated.Error, "backend registry")
	assert.Equal(t, 1, bucket.getUpdateCallCount())
	assert.Empty(t, sender.getMessages(4848))
	assert.Empty(t, executor.getSubmittedTasks())
}

func TestProcessSubagentFlow_StoppedPoolMarksRunFailed(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	archiveDir := filepath.Join(t.TempDir(), "compaction-stopped-pool")
	enableScheduledLeafCompaction(t, archiveDir, "STOPPED-POOL-CLEANUP")

	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("4949")
	require.NoError(t, err)
	bucket := runBucket.(*mockControllerRunBucket)
	run := &models.Run{
		ID:            "run-stopped-pool",
		ChatID:        4949,
		JobName:       "stopped-pool-job",
		Status:        models.StatusRunning,
		Prompt:        "stopped pool prompt",
		RunAsSubagent: true,
	}
	bucket.addRun(run)
	backend := &mockLLMBackend{llm: &mockLLM{}, contextLength: 20000, name: "cron-stopped-pool"}
	registry := &mockBackendRegistry{backend: backend, coreRegistry: core.GetBackendRegistry()}
	executor := &mockAgentExecutor{
		err:  ErrAgentPoolStopped,
		pool: newLocalCronPool(t),
	}
	sender := newMockResponseSender()
	ctrl := newScheduledCompactionController(
		t, repo, registry, &mockToolExecutor{tools: cronCompactionTools()},
		sender, executor, newMockAgentResolver(),
	)

	ctrl.processSubagentFlow(run, runBucket)

	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusFailed, updated.Status)
	assert.Equal(t, "agent pool stopped", updated.Error)
	assert.Equal(t, 1, bucket.getUpdateCallCount())
	assert.Empty(t, sender.getMessages(4949))
}

func TestProcessDirectMessageFlow_LeafCompactionEnabledInert(t *testing.T) {
	setupTestConfig(t)
	archiveDir := filepath.Join(t.TempDir(), "compaction-direct-inert")
	enableScheduledLeafCompaction(t, archiveDir, "DIRECT-CLEANUP")
	config.GetConfig().Orchestrator.Compaction.Enabled = true

	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("5050")
	require.NoError(t, err)
	bucket := runBucket.(*mockControllerRunBucket)
	run := &models.Run{
		ID:            "run-direct-inert",
		ChatID:        5050,
		JobName:       "direct-job",
		Status:        models.StatusRunning,
		Prompt:        "ordinary cron prompt",
		RunAsSubagent: false,
	}
	bucket.addRun(run)
	registry := &mockBackendRegistry{err: errors.New("ordinary cron must not resolve an AI backend")}
	executor := newMockAgentExecutor()
	submitter := newMockPromptSubmitter()
	ctrl, err := NewController(
		DefaultControllerConfig(),
		repo,
		make(chan struct{}, 1),
		registry,
		&mockToolExecutor{},
		newMockResponseSender(),
		submitter,
		executor,
		newMockAgentResolver(),
	)
	require.NoError(t, err)

	ctrl.processDirectMessageFlow(run, runBucket)

	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusSubmitted, updated.Status)
	assert.Equal(t, []string{"ordinary cron prompt"}, submitter.getPrompts(5050))
	assert.Empty(t, registry.requested, "ordinary cron must not touch the backend registry")
	assert.Empty(t, executor.getSubmittedTasks(), "ordinary cron must not submit an agent task")
	_, statErr := os.Stat(archiveDir)
	assert.True(t, os.IsNotExist(statErr), "ordinary cron must not create compaction archives")
}

func TestNewScheduledCompactionIdentityIsUniqueAcrossRetries(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"cron-s1": "IDENTITY-SKILL-MARKER"})
	archiveDir := filepath.Join(t.TempDir(), "compaction-identity")
	enableScheduledLeafCompaction(t, archiveDir, "IDENTITY-CLEANUP-PROMPT")

	summaryName := "cron-identity-summary"
	workerName := "cron-identity-worker"
	_, _ = registerCronCompactionBackend(
		t, summaryName, 100000, 1000, models.ModelPurposeSummarization,
		cronSummaryHandler("IDENTITY-SUMMARY-MARKER"),
	)
	_, workerCore := registerCronCompactionBackend(
		t, workerName, 20000, 0, models.ModelPurposeAgent,
		cronSummaryHandler("IDENTITY-WORKER-MARKER"),
	)

	runTemplate := &models.Run{
		ID:            "same-run",
		ChatID:        99,
		JobName:       "identity-job",
		Status:        models.StatusRunning,
		Prompt:        "IDENTITY-TASK-MARKER",
		RunAsSubagent: true,
		ForkContext:   false,
	}
	firstIdentity := newScheduledCompactionIdentity(runTemplate)
	secondIdentity := newScheduledCompactionIdentity(runTemplate)
	assert.NotEqual(t, firstIdentity, secondIdentity)
	assert.True(t, strings.HasPrefix(firstIdentity, "cron_99_"))
	assert.True(t, strings.HasPrefix(secondIdentity, "cron_99_"))

	readArchiveTree := func(root string) map[string]string {
		t.Helper()
		files := cronFilesUnder(t, root)
		out := make(map[string]string, len(files))
		for _, path := range files {
			data, err := os.ReadFile(path)
			require.NoError(t, err)
			out[path] = string(data)
		}
		return out
	}
	archiveDirs := func() []string {
		t.Helper()
		entries, err := os.ReadDir(archiveDir)
		require.NoError(t, err)
		var dirs []string
		for _, entry := range entries {
			if entry.IsDir() {
				dirs = append(dirs, filepath.Join(archiveDir, entry.Name()))
			}
		}
		return dirs
	}

	var firstDir string
	var firstTree map[string]string
	for attempt := 1; attempt <= 2; attempt++ {
		repo := newMockControllerRepo()
		runBucket, err := repo.GetRunBucket("99")
		require.NoError(t, err)
		bucket := runBucket.(*mockControllerRunBucket)
		run := *runTemplate
		bucket.addRun(&run)

		llm := &mockLLM{responses: []*llms.ContentResponse{
			cronCompactionToolCallResponse(fmt.Sprintf("identity-call-%d-1", attempt)),
			cronCompactionToolCallResponse(fmt.Sprintf("identity-call-%d-2", attempt)),
			finalTextResponse(fmt.Sprintf("IDENTITY-FINAL-%d", attempt)),
		}}
		backend := &mockLLMBackend{
			llm:           llm,
			contextLength: 20000,
			name:          workerName,
			coreBackend:   workerCore,
		}
		registry := &mockBackendRegistry{
			backend:      backend,
			coreRegistry: core.GetBackendRegistry(),
		}
		tools := &mockToolExecutor{
			tools: cronCompactionTools(),
			results: []any{
				fmt.Sprintf("IDENTITY-FIRST-RESULT-%d-%s", attempt, strings.Repeat("r", 12000)),
				fmt.Sprintf("IDENTITY-SECOND-RESULT-%d-%s", attempt, strings.Repeat("s", 12000)),
			},
		}
		sender := newMockResponseSender()
		executor := newCronPoolExecutor(t)
		resolver := newConfigurableAgentResolver()
		resolver.content["cron-identity-agent"] = "IDENTITY-AGENT-MARKER"
		resolver.skills["cron-identity-agent"] = []string{"cron-s1"}
		run.Agent = "cron-identity-agent"
		ctrl := newScheduledCompactionController(
			t, repo, registry, tools, sender, executor, resolver,
		)

		ctrl.processSubagentFlow(&run, runBucket)
		executor.wait(t)

		updated := bucket.getRun(run.ID)
		require.NotNil(t, updated)
		assert.Equal(t, models.StatusCompleted, updated.Status, "attempt %d", attempt)
		assert.Equal(t, fmt.Sprintf("IDENTITY-FINAL-%d", attempt), updated.Result)
		assert.Equal(t, []string{fmt.Sprintf("IDENTITY-FINAL-%d", attempt)}, sender.getMessages(99))
		assert.Len(t, tools.calls, 2)
		require.Len(t, llm.capturedMessages, 3)
		assert.Contains(t, cronLayoutText(llm.capturedMessages[2]), "IDENTITY-SUMMARY-MARKER")
		assert.Equal(t, int64(1), executor.callbackCount())

		dirs := archiveDirs()
		require.Len(t, dirs, attempt, "each retry must publish into its own session directory")
		if attempt == 1 {
			firstDir = dirs[0]
			firstTree = readArchiveTree(firstDir)
			require.NotEmpty(t, firstTree)
			found := false
			for _, content := range firstTree {
				if strings.Contains(content, "IDENTITY-FIRST-RESULT-1") {
					found = true
					break
				}
			}
			assert.True(t, found, "first session archive must preserve the compacted tool result")
			continue
		}

		assert.Contains(t, dirs, firstDir)
		secondDir := dirs[0]
		if secondDir == firstDir {
			secondDir = dirs[1]
		}
		assert.NotEqual(t, firstDir, secondDir)
		secondTree := readArchiveTree(secondDir)
		require.NotEmpty(t, secondTree)
		found := false
		for _, content := range secondTree {
			if strings.Contains(content, "IDENTITY-FIRST-RESULT-2") {
				found = true
				break
			}
		}
		assert.True(t, found, "second session archive must preserve its compacted tool result")
		assert.Equal(t, firstTree, readArchiveTree(firstDir), "first session archive must not be overwritten")
	}
}

func TestScheduledToolsetCanReadFiles(t *testing.T) {
	assert.False(t, scheduledToolsetCanReadFiles(nil))
	assert.False(t, scheduledToolsetCanReadFiles([]llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{Name: "get_weather"}},
		{Type: "function", Function: nil},
	}))
	assert.True(t, scheduledToolsetCanReadFiles([]llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{Name: "read_file"}},
	}))
	assert.True(t, scheduledToolsetCanReadFiles([]llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{Name: "mcp_filesystem_read_file"}},
	}))
}

// TestProcessSubagentFlow_GuardAllowsNonExcludedTool proves the guard's
// passthrough half through the same production wiring: a leaf call to an
// allowed name reaches the executor and the run completes without any
// rejection content.
func TestProcessSubagentFlow_GuardAllowsNonExcludedTool(t *testing.T) {
	// Arrange
	setupTestConfig(t)
	seedSkills(t, map[string]string{})

	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-123")
	bucket := runBucket.(*mockControllerRunBucket)
	bucket.addRun(&Run{
		ID:            "run-allowed-1",
		ChatID:        123,
		JobName:       "subagent-job",
		Status:        StatusPending,
		Prompt:        "use the allowed tool",
		RunAsSubagent: true,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	})

	scripted := &mockLLM{responses: []*llms.ContentResponse{
		{
			Choices: []*llms.ContentChoice{
				{
					ToolCalls: []llms.ToolCall{
						{
							ID:           "call-allowed-1",
							FunctionCall: &llms.FunctionCall{Name: "read_file", Arguments: "{}"},
						},
					},
				},
			},
		},
		finalTextResponse("done with the allowed tool"),
	}}
	backend := &mockLLMBackend{llm: scripted}
	executor := &mockToolExecutor{tools: seededCronTools()}

	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 10 * time.Second

	agentExecutor := newMockAgentExecutor()
	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{backend: backend},
		executor,
		newMockResponseSender(),
		newMockPromptSubmitter(),
		agentExecutor,
		newMockAgentResolver(),
	)
	require.NoError(t, err)

	err = ctrl.Start(context.Background())
	require.NoError(t, err)
	defer ctrl.Stop()

	ctrl.reconcile()

	var tasks []*AgentTask
	for range 20 {
		time.Sleep(50 * time.Millisecond)
		tasks = agentExecutor.getSubmittedTasks()
		if len(tasks) == 1 {
			break
		}
	}
	require.Len(t, tasks, 1)

	// Act
	finalResp, err := tasks[0].Agent.Execute(context.Background(), tasks[0].History, tasks[0].LLMOptions...)
	require.NoError(t, err)
	require.NotNil(t, finalResp)
	require.Len(t, finalResp.Choices, 1)
	assert.Equal(t, "done with the allowed tool", finalResp.Choices[0].Content)

	// Assert: the allowed call reached the executor, and no rejection
	// content appears anywhere in the produced history.
	require.Len(t, executor.calls, 1)
	assert.Equal(t, "read_file", executor.calls[0].FunctionCall.Name)
	for _, msg := range *tasks[0].History {
		for _, part := range msg.Parts {
			if toolResp, ok := part.(llms.ToolCallResponse); ok {
				assert.NotContains(t, toolResp.Content, "not available inside a subagent session")
			}
		}
	}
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
		newMockAgentResolver(),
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
		ID:           "run-old",
		ChatID:       999,
		JobName:      "old-job",
		Status:       StatusCompleted,
		Prompt:       "Old prompt",
		Result:       "Old result",
		ScheduledFor: oldTime,
		CreatedAt:    oldTime,
		CompletedAt:  &oldTime,
	}
	bucket.addRun(run)

	// Add a recent completed run (should not be archived)
	recentTime := time.Now().Add(-30 * time.Minute)
	recentRun := &Run{
		ID:           "run-recent",
		ChatID:       999,
		JobName:      "recent-job",
		Status:       StatusCompleted,
		Prompt:       "Recent prompt",
		Result:       "Recent result",
		ScheduledFor: recentTime,
		CreatedAt:    recentTime,
		CompletedAt:  &recentTime,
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
		newMockAgentResolver(),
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
		newMockAgentResolver(),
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
		newMockAgentResolver(),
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
		ID:           "run-submitted-old",
		ChatID:       123,
		JobName:      "submitted-job",
		Status:       models.StatusSubmitted,
		Prompt:       "Test prompt",
		Result:       "prompt submitted to queue",
		ScheduledFor: oldTime,
		CreatedAt:    oldTime,
		CompletedAt:  &oldTime, // Submitted runs have CompletedAt set
	}
	bucket.addRun(submittedRun)

	// Add a recent submitted run (should not be archived yet)
	recentTime := time.Now().Add(-30 * time.Minute)
	recentSubmittedRun := &models.Run{
		ID:           "run-submitted-recent",
		ChatID:       123,
		JobName:      "recent-submitted-job",
		Status:       models.StatusSubmitted,
		Prompt:       "Recent prompt",
		Result:       "prompt submitted to queue",
		ScheduledFor: recentTime,
		CreatedAt:    recentTime,
		CompletedAt:  &recentTime,
	}
	bucket.addRun(recentSubmittedRun)

	// Add a pending run (should not be archived)
	pendingRun := &models.Run{
		ID:           "run-pending",
		ChatID:       123,
		JobName:      "pending-job",
		Status:       models.StatusPending,
		Prompt:       "Pending prompt",
		ScheduledFor: oldTime,
		CreatedAt:    oldTime,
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

// configurableAgentResolver allows per-agent definition and error configuration.
type configurableAgentResolver struct {
	content  map[string]string
	skills   map[string][]string
	purposes map[string]models.ModelPurpose
	err      map[string]error
}

func newConfigurableAgentResolver() *configurableAgentResolver {
	return &configurableAgentResolver{
		content:  make(map[string]string),
		skills:   make(map[string][]string),
		purposes: make(map[string]models.ModelPurpose),
		err:      make(map[string]error),
	}
}

func (r *configurableAgentResolver) GetAgent(name string) (*agents.Agent, error) {
	if err := r.err[name]; err != nil {
		return nil, err
	}
	if content, ok := r.content[name]; ok {
		return &agents.Agent{
			AgentMeta: agents.AgentMeta{Name: name, Skills: r.skills[name], Model: r.purposes[name]},
			Content:   content,
		}, nil
	}
	return nil, fmt.Errorf("agent %q not found", name)
}

// newTestController creates a Controller with all mock dependencies for testing.
func newTestController(t *testing.T, repo *mockControllerRepo, sender *mockResponseSender) *Controller {
	t.Helper()
	cfg := DefaultControllerConfig()
	cfg.ArchiveDir = filepath.Join(t.TempDir(), "archive")
	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{},
		&mockToolExecutor{},
		sender,
		newMockPromptSubmitter(),
		newMockAgentExecutor(),
		newMockAgentResolver(),
	)
	require.NoError(t, err)
	return ctrl
}

// --- Fork-context fixture helpers (mirrors internal/ai/ctxwiring/ctxwiring_test.go) ---

// setupTestConfig installs a minimal global config with a real system prompt
// file on disk, restoring the previous config on cleanup.
func setupTestConfig(t *testing.T) {
	t.Helper()
	promptFile := filepath.Join(t.TempDir(), "prompt.txt")
	if err := os.WriteFile(promptFile, []byte("TEST-SYSTEM-PROMPT"), 0644); err != nil {
		t.Fatalf("write prompt file: %v", err)
	}
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: promptFile,
		CharacterName:            "test-bot",
	})
	t.Cleanup(func() { config.SetConfig(prev) })
}

// seedSkills points the skills singleton loader at a temp dir holding one
// skill per map entry (name -> body marker) and rescans. The loader's
// previous directory is restored on cleanup.
func seedSkills(t *testing.T, skillBodies map[string]string) {
	t.Helper()
	dir := t.TempDir()
	for name, body := range skillBodies {
		skillDir := filepath.Join(dir, name)
		if err := os.MkdirAll(skillDir, 0755); err != nil {
			t.Fatalf("mkdir skill %s: %v", name, err)
		}
		content := fmt.Sprintf("---\nname: %s\ndescription: test skill %s\n---\n\n%s\n", name, name, body)
		if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte(content), 0644); err != nil {
			t.Fatalf("write skill %s: %v", name, err)
		}
	}
	loader := skills.GetLoader()
	prevDir := loader.SkillsDir
	loader.SkillsDir = dir
	if err := loader.Scan(); err != nil {
		t.Fatalf("skill scan: %v", err)
	}
	t.Cleanup(func() {
		loader.SkillsDir = prevDir
		if err := loader.Scan(); err != nil {
			t.Errorf("restore skill scan: %v", err)
		}
	})
}

// seedHistory replaces the stored conversation history for chatID.
func seedHistory(t *testing.T, repo *mockControllerRepo, chatID string, msgs ...*models.Message) {
	t.Helper()
	bktRaw, err := repo.GetCtxBucket(chatID)
	if err != nil {
		t.Fatalf("GetCtxBucket: %v", err)
	}
	if err := bktRaw.StoreAndSwitchContext("", msgs); err != nil {
		t.Fatalf("StoreAndSwitchContext: %v", err)
	}
}

// msgText concatenates the text parts of a MessageContent.
func msgText(mc llms.MessageContent) string {
	var sb strings.Builder
	for _, part := range mc.Parts {
		if tp, ok := part.(llms.TextContent); ok {
			sb.WriteString(tp.Text)
		}
	}
	return sb.String()
}

// TestBuildForkedContext tests fork context construction through
// buildForkedContextWithLayout against the ctxbuild-backed path.
func TestBuildForkedContext(t *testing.T) {
	setupTestConfig(t)
	chatTarget := (&mockLLMBackend{}).ChatOrigin()

	t.Run("no agent named: prefix plus final human prompt", func(t *testing.T) {
		seedSkills(t, map[string]string{})
		repo := newMockControllerRepo()
		seedHistory(t, repo, "123", &models.Message{Role: "user", Text: "history-marker"})

		ctrl := &Controller{
			repo:          repo,
			agentResolver: newConfigurableAgentResolver(),
		}
		run := &models.Run{ID: "r1", ChatID: 123, Prompt: "do the thing", ForkContext: true}

		built, err := ctrl.buildForkedContextWithLayout(t.Context(), run, ctrl.loadScheduledAgent(run), ctxbuild.WithChatTarget(chatTarget))
		require.NoError(t, err)
		msgs := built.history
		require.NotEmpty(t, msgs)

		var flat strings.Builder
		for _, m := range msgs {
			fmt.Fprintf(&flat, "%s\n", msgText(m))
		}

		assert.Contains(t, flat.String(), "TEST-SYSTEM-PROMPT")
		assert.NotContains(t, flat.String(), "<loaded_skill name=", "no skill envelopes with empty skills dir")

		last := msgs[len(msgs)-1]
		assert.Equal(t, llms.ChatMessageTypeHuman, last.Role)
		assert.Equal(t, "do the thing", msgText(last))
	})

	t.Run("agent with skills: agent message then skill envelopes then human prompt", func(t *testing.T) {
		seedSkills(t, map[string]string{"s1": "SKILL-1-BODY", "s2": "SKILL-2-BODY"})
		repo := newMockControllerRepo()
		seedHistory(t, repo, "456", &models.Message{Role: "user", Text: "history"})

		resolver := newConfigurableAgentResolver()
		resolver.content["my-agent"] = "AGENT-CONTENT"
		resolver.skills["my-agent"] = []string{"s1", "s2"}
		ctrl := &Controller{
			repo:          repo,
			agentResolver: resolver,
		}
		run := &models.Run{ID: "r2", ChatID: 456, Agent: "my-agent", Prompt: "run it", ForkContext: true}

		built, err := ctrl.buildForkedContextWithLayout(t.Context(), run, ctrl.loadScheduledAgent(run), ctxbuild.WithChatTarget(chatTarget))
		require.NoError(t, err)
		msgs := built.history

		var agentIdx, s1Idx, s2Idx, humanIdx = -1, -1, -1, -1
		for i, m := range msgs {
			txt := msgText(m)
			if txt == "AGENT-CONTENT" {
				agentIdx = i
			}
			if strings.Contains(txt, `<loaded_skill name="s1">`) {
				s1Idx = i
			}
			if strings.Contains(txt, `<loaded_skill name="s2">`) {
				s2Idx = i
			}
			if m.Role == llms.ChatMessageTypeHuman && txt == "run it" {
				humanIdx = i
			}
		}
		require.NotEqual(t, -1, agentIdx, "agent message not found")
		require.NotEqual(t, -1, s1Idx, "s1 skill envelope not found")
		require.NotEqual(t, -1, s2Idx, "s2 skill envelope not found")
		require.NotEqual(t, -1, humanIdx, "human prompt not found")

		assert.Less(t, agentIdx, s1Idx, "agent must precede s1")
		assert.Less(t, agentIdx, s2Idx, "agent must precede s2")
		assert.Less(t, s1Idx, humanIdx, "s1 must precede human prompt")
		assert.Less(t, s2Idx, humanIdx, "s2 must precede human prompt")
	})

	t.Run("agent unresolvable: proceeds with prefix only", func(t *testing.T) {
		seedSkills(t, map[string]string{})
		repo := newMockControllerRepo()
		seedHistory(t, repo, "789", &models.Message{Role: "user", Text: "history"})

		ctrl := &Controller{
			repo:          repo,
			agentResolver: newConfigurableAgentResolver(),
		}
		run := &models.Run{ID: "r3", ChatID: 789, Agent: "ghost", Prompt: "test", ForkContext: true}

		built, err := ctrl.buildForkedContextWithLayout(t.Context(), run, ctrl.loadScheduledAgent(run), ctxbuild.WithChatTarget(chatTarget))
		require.NoError(t, err)
		msgs := built.history

		for _, m := range msgs {
			assert.NotEqual(t, "AGENT-CONTENT", msgText(m), "no agent content should be present")
		}

		last := msgs[len(msgs)-1]
		assert.Equal(t, llms.ChatMessageTypeHuman, last.Role)
		assert.Equal(t, "test", msgText(last))
	})

	t.Run("one skill fails to load: loaded skill present, missing skill absent", func(t *testing.T) {
		seedSkills(t, map[string]string{"s1": "SKILL-1-BODY"})
		repo := newMockControllerRepo()
		seedHistory(t, repo, "321", &models.Message{Role: "user", Text: "history"})

		resolver := newConfigurableAgentResolver()
		resolver.content["my-agent"] = "AGENT-CONTENT"
		resolver.skills["my-agent"] = []string{"s1", "missing-skill"}
		ctrl := &Controller{
			repo:          repo,
			agentResolver: resolver,
		}
		run := &models.Run{ID: "r4", ChatID: 321, Agent: "my-agent", Prompt: "go", ForkContext: true}

		built, err := ctrl.buildForkedContextWithLayout(t.Context(), run, ctrl.loadScheduledAgent(run), ctxbuild.WithChatTarget(chatTarget))
		require.NoError(t, err)
		msgs := built.history

		var flat strings.Builder
		for _, m := range msgs {
			fmt.Fprintf(&flat, "%s\n", msgText(m))
		}
		assert.Contains(t, flat.String(), `<loaded_skill name="s1">`)
		assert.NotContains(t, flat.String(), `<loaded_skill name="missing-skill">`)
	})

	t.Run("build failure: returns error naming the chat ID", func(t *testing.T) {
		seedSkills(t, map[string]string{})
		repo := newMockControllerRepo()
		repo.setCtxBucketError(errors.New("storage unavailable"))

		ctrl := &Controller{
			repo:          repo,
			agentResolver: newConfigurableAgentResolver(),
		}
		run := &models.Run{ID: "r5", ChatID: 999, Prompt: "test", ForkContext: true}

		_, err := ctrl.buildForkedContextWithLayout(t.Context(), run, ctrl.loadScheduledAgent(run), ctxbuild.WithChatTarget(chatTarget))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "999")
		assert.Contains(t, err.Error(), "r5")
	})
}

// TestProcessSubagentFlow_ForkBuildFailure verifies that a Build error in the
// fork path causes the run to fail and no AgentTask is submitted.
func TestProcessSubagentFlow_ForkBuildFailure(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})

	repo := newMockControllerRepo()
	repo.setCtxBucketError(errors.New("storage unavailable"))

	runBucket, _ := repo.GetRunBucket("999")
	bucket := runBucket.(*mockControllerRunBucket)
	run := &models.Run{
		ID:            "r5flow",
		ChatID:        999,
		Prompt:        "test",
		ForkContext:   true,
		RunAsSubagent: true,
		Status:        models.StatusRunning,
	}
	bucket.addRun(run)

	agentExecutor := newMockAgentExecutor()
	backend := &mockLLMBackend{llm: &mockLLM{}}
	ctrl, err := NewController(
		DefaultControllerConfig(),
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{backend: backend},
		&mockToolExecutor{},
		newMockResponseSender(),
		newMockPromptSubmitter(),
		agentExecutor,
		newConfigurableAgentResolver(),
	)
	require.NoError(t, err)
	ctrl.ctx, ctrl.cancel = context.WithCancel(t.Context())
	defer ctrl.cancel()

	ctrl.processSubagentFlow(run, runBucket)

	updatedRun := bucket.getRun("r5flow")
	assert.Equal(t, models.StatusFailed, updatedRun.Status)
	assert.Contains(t, updatedRun.Error, "999")
	assert.Empty(t, agentExecutor.getSubmittedTasks())
}

// TestSilentModeMsgType tests that sendResponseToChat uses correct MsgType based on silent flag.
func TestSilentModeMsgType(t *testing.T) {
	t.Run("silent true", func(t *testing.T) {
		sender := newMockResponseSender()
		repo := newMockControllerRepo()
		ctrl := newTestController(t, repo, sender)

		ctrl.sendResponseToChat(123, "silent message", true)

		types := sender.getSentTypes(123)
		require.Len(t, types, 1)
		assert.Equal(t, models.MsgTypeInternalThinking, types[0])
	})

	t.Run("silent false", func(t *testing.T) {
		sender := newMockResponseSender()
		repo := newMockControllerRepo()
		ctrl := newTestController(t, repo, sender)

		ctrl.sendResponseToChat(456, "visible message", false)

		types := sender.getSentTypes(456)
		require.Len(t, types, 1)
		assert.Equal(t, models.MsgTypeCron, types[0])
	})
}

// TestRunFieldPropagation tests JSON round-trip and backward compatibility for Run fields.
func TestRunFieldPropagation(t *testing.T) {
	t.Run("JSON round-trip", func(t *testing.T) {
		now := time.Now().Truncate(time.Millisecond)
		run := &models.Run{
			ID:            "run-test",
			ChatID:        123456,
			JobName:       "test-job",
			Status:        models.StatusPending,
			Prompt:        "test prompt",
			RunAsSubagent: true,
			Agent:         "research-agent",
			ForkContext:   true,
			Silent:        true,
			ScheduledFor:  now,
			CreatedAt:     now,
		}

		data, err := json.Marshal(run)
		require.NoError(t, err)

		var decoded models.Run
		require.NoError(t, json.Unmarshal(data, &decoded))

		assert.Equal(t, "research-agent", decoded.Agent)
		assert.Equal(t, true, decoded.ForkContext)
		assert.Equal(t, true, decoded.Silent)
		assert.Equal(t, "run-test", decoded.ID)
		assert.Equal(t, int64(123456), decoded.ChatID)
		assert.Equal(t, models.StatusPending, decoded.Status)
	})

	t.Run("backward compatibility", func(t *testing.T) {
		// Old JSON without agent, fork_context, silent fields
		oldJSON := `{
			"id": "run-old",
			"chat_id": 999,
			"job_name": "old-job",
			"status": "pending",
			"prompt": "old prompt",
			"run_as_subagent": false,
			"scheduled_for": "2025-01-01T00:00:00Z",
			"created_at": "2025-01-01T00:00:00Z"
		}`

		var run models.Run
		require.NoError(t, json.Unmarshal([]byte(oldJSON), &run))

		assert.Equal(t, "", run.Agent, "Agent should be empty when not in JSON")
		assert.False(t, run.ForkContext, "ForkContext should be false when not in JSON")
		assert.False(t, run.Silent, "Silent should be false when not in JSON")
	})

	t.Run("omitempty excludes zero fields", func(t *testing.T) {
		run := &models.Run{
			ID:            "run-minimal",
			ChatID:        111,
			JobName:       "minimal-job",
			Status:        models.StatusPending,
			Prompt:        "minimal prompt",
			RunAsSubagent: false,
			// Agent, ForkContext, Silent all zero
			ScheduledFor: time.Now(),
			CreatedAt:    time.Now(),
		}

		data, err := json.Marshal(run)
		require.NoError(t, err)
		s := string(data)

		// omitempty fields should not appear in JSON
		assert.False(t, strings.Contains(s, `"agent"`), "agent should be omitted when empty")
		assert.False(t, strings.Contains(s, `"fork_context"`), "fork_context should be omitted when false")
		assert.False(t, strings.Contains(s, `"silent"`), "silent should be omitted when false")
	})
}

// TestBuildIsolatedContext tests the non-fork subagent context build via
// resolveIsolatedSystemPrompt + ctxwiring BuildMinimal.
func TestBuildIsolatedContext(t *testing.T) {
	t.Run("no agent, reminder renders: exactly three messages [system, reminder, human]", func(t *testing.T) {
		setupTestConfig(t)
		seedSkills(t, map[string]string{"s1": "SKILL-1-BODY"})

		repo := newMockControllerRepo()
		cfg := config.GetConfig()
		ctrl := &Controller{
			repo:          repo,
			agentResolver: newConfigurableAgentResolver(),
			config:        ControllerConfig{MainSystemPromptFilePath: cfg.MainSystemPromptFilePath},
		}
		run := &models.Run{ID: "iso1", ChatID: 123, Prompt: "do the thing"}

		systemPrompt := ctrl.resolveIsolatedSystemPrompt(ctrl.loadScheduledAgent(run))
		mgr := ctxwiring.NewManager(repo, false, requeststate.ScopeCron)
		msgs := mgr.BuildMinimal(systemPrompt, run.Prompt)

		require.Len(t, msgs, 3)
		assert.Equal(t, llms.ChatMessageTypeSystem, msgs[0].Role)
		assert.Equal(t, "TEST-SYSTEM-PROMPT", msgText(msgs[0]))
		assert.Equal(t, llms.ChatMessageTypeSystem, msgs[1].Role)
		assert.Equal(t, llms.ChatMessageTypeHuman, msgs[2].Role)
		assert.Equal(t, "do the thing", msgText(msgs[2]))
	})

	// The 2-message case (empty reminder) is intentionally uncovered:
	// RenderSkillsReminder always emits a non-empty system-reminder envelope
	// (the template includes the skills path regardless of skill count), so
	// only an internal render error would suppress the reminder. That error
	// path lives inside ctxwiring and cannot be triggered from a fixture.

	t.Run("agent resolvable with skill: system prompt contains agent content and skill envelope", func(t *testing.T) {
		setupTestConfig(t)
		seedSkills(t, map[string]string{"s1": "SKILL-1-BODY"})

		repo := newMockControllerRepo()
		resolver := newConfigurableAgentResolver()
		resolver.content["my-agent"] = "AGENT-CONTENT"
		resolver.skills["my-agent"] = []string{"s1"}
		cfg := config.GetConfig()
		ctrl := &Controller{
			repo:          repo,
			agentResolver: resolver,
			config:        ControllerConfig{MainSystemPromptFilePath: cfg.MainSystemPromptFilePath},
		}
		run := &models.Run{ID: "iso3", ChatID: 456, Agent: "my-agent", Prompt: "run it"}

		systemPrompt := ctrl.resolveIsolatedSystemPrompt(ctrl.loadScheduledAgent(run))
		mgr := ctxwiring.NewManager(repo, false, requeststate.ScopeCron)
		msgs := mgr.BuildMinimal(systemPrompt, run.Prompt)

		require.NotEmpty(t, msgs)
		text := msgText(msgs[0])
		assert.Contains(t, text, "AGENT-CONTENT")
		assert.Contains(t, text, `<loaded_skill name="s1">`)
		assert.Contains(t, text, "SKILL-1-BODY")
	})

	t.Run("agent unresolvable: falls through to prompt file content", func(t *testing.T) {
		setupTestConfig(t)
		seedSkills(t, map[string]string{})

		repo := newMockControllerRepo()
		cfg := config.GetConfig()
		ctrl := &Controller{
			repo:          repo,
			agentResolver: newConfigurableAgentResolver(),
			config:        ControllerConfig{MainSystemPromptFilePath: cfg.MainSystemPromptFilePath},
		}
		run := &models.Run{ID: "iso4", ChatID: 789, Agent: "ghost", Prompt: "test"}

		systemPrompt := ctrl.resolveIsolatedSystemPrompt(ctrl.loadScheduledAgent(run))

		assert.Equal(t, "TEST-SYSTEM-PROMPT", systemPrompt)
	})

	t.Run("prompt file unreadable: uses last-resort default constant", func(t *testing.T) {
		seedSkills(t, map[string]string{})

		badPath := filepath.Join(t.TempDir(), "nonexistent.txt")
		prev := config.GetConfig()
		config.SetConfig(&config.Config{
			MainSystemPromptFilePath: badPath,
			CharacterName:            "test-bot",
		})
		t.Cleanup(func() { config.SetConfig(prev) })

		repo := newMockControllerRepo()
		ctrl := &Controller{
			repo:          repo,
			agentResolver: newConfigurableAgentResolver(),
			config:        ControllerConfig{MainSystemPromptFilePath: badPath},
		}
		run := &models.Run{ID: "iso5", ChatID: 999, Prompt: "fallback"}

		systemPrompt := ctrl.resolveIsolatedSystemPrompt(ctrl.loadScheduledAgent(run))
		mgr := ctxwiring.NewManager(repo, false, requeststate.ScopeCron)
		msgs := mgr.BuildMinimal(systemPrompt, run.Prompt)

		require.NotEmpty(t, msgs)
		assert.Equal(t, defaultSystemPrompt, msgText(msgs[0]))
	})
}

// -------------------- Subagent duration observation tests --------------------

// cronSubagentSampleCount reads the sample count of the
// subagent_duration_seconds histogram at the given label tuple. The
// before/after delta isolates the observation under test even though the
// collector lives on the global registry shared by all tests.
func cronSubagentSampleCount(t *testing.T, agentName, jobName string) uint64 {
	t.Helper()
	pb := &dto.Metric{}
	err := metrics.SubagentDurationSeconds.WithLabelValues("cron-test-worker", agentName, "true", jobName).(prometheus.Metric).Write(pb)
	require.NoError(t, err)
	return pb.GetHistogram().GetSampleCount()
}

func TestController_ObserveSubagentDuration_RecordsWithLabels(t *testing.T) {
	ctrl := newTestController(t, newMockControllerRepo(), newMockResponseSender())
	run := &models.Run{Agent: "my-agent", JobName: "daily-digest"}
	result := &AgentResult{Duration: 30 * time.Second}

	before := cronSubagentSampleCount(t, "my-agent", "daily-digest")
	ctrl.observeSubagentDuration(run, result, "cron-test-worker")
	after := cronSubagentSampleCount(t, "my-agent", "daily-digest")

	assert.Equal(t, uint64(1), after-before,
		"one observation expected for the cron label set")
}

func TestController_ObserveSubagentDuration_DefaultSentinels(t *testing.T) {
	ctrl := newTestController(t, newMockControllerRepo(), newMockResponseSender())
	run := &models.Run{Agent: "", JobName: ""}
	result := &AgentResult{Duration: 12 * time.Second}

	before := cronSubagentSampleCount(t, "general_purpose", "none")
	ctrl.observeSubagentDuration(run, result, "cron-test-worker")
	after := cronSubagentSampleCount(t, "general_purpose", "none")

	assert.Equal(t, uint64(1), after-before,
		"empty agent and job name must resolve to general_purpose and none")
}

func TestController_ObserveSubagentDuration_NilResultSkips(t *testing.T) {
	ctrl := newTestController(t, newMockControllerRepo(), newMockResponseSender())
	run := &models.Run{Agent: "nil-test", JobName: "none"}

	before := cronSubagentSampleCount(t, "nil-test", "none")
	ctrl.observeSubagentDuration(run, nil, "cron-test-worker")
	after := cronSubagentSampleCount(t, "nil-test", "none")

	assert.Equal(t, uint64(0), after-before,
		"nil result must not produce an observation")
}

func TestController_ObserveSubagentDuration_ZeroDurationSkips(t *testing.T) {
	ctrl := newTestController(t, newMockControllerRepo(), newMockResponseSender())
	run := &models.Run{Agent: "zero-dur", JobName: "none"}
	result := &AgentResult{Duration: 0}

	before := cronSubagentSampleCount(t, "zero-dur", "none")
	ctrl.observeSubagentDuration(run, result, "cron-test-worker")
	after := cronSubagentSampleCount(t, "zero-dur", "none")

	assert.Equal(t, uint64(0), after-before,
		"zero duration must not produce an observation")
}

func TestController_ObserveSubagentDuration_FailurePathObservesOnce(t *testing.T) {
	ctrl := newTestController(t, newMockControllerRepo(), newMockResponseSender())
	run := &models.Run{Agent: "failed-run", JobName: "failed-job"}
	result := &AgentResult{
		Duration: 15 * time.Second,
		Error:    errors.New("execution failed"),
	}

	before := cronSubagentSampleCount(t, "failed-run", "failed-job")
	ctrl.observeSubagentDuration(run, result, "cron-test-worker")
	after := cronSubagentSampleCount(t, "failed-run", "failed-job")

	assert.Equal(t, uint64(1), after-before,
		"failed runs with positive duration must be observed exactly once")
}

func (b *testContextBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	values := make(map[string][]byte, len(keys))
	for _, key := range keys {
		values[key] = append([]byte(nil), b.data[key]...)
	}
	return append([]*models.Message(nil), b.messages[""]...), values, "fixture", nil
}

func (b *testContextBucket) CommitCompactionState(_ []*models.Message, _ map[string][]byte, _ string, _ []*models.Message, _ map[string][]byte) error {
	return fmt.Errorf("this context fixture supports read-only builds")
}

func (m *mockContextBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	if m.ctxErr != nil {
		return nil, nil, "", m.ctxErr
	}
	if m.getErr != nil {
		return nil, nil, "", m.getErr
	}
	values := make(map[string][]byte, len(keys))
	for _, key := range keys {
		values[key] = append([]byte(nil), m.data[key]...)
	}
	return append([]*models.Message(nil), m.messages...), values, "fixture", nil
}

func (m *mockContextBucket) CommitCompactionState(_ []*models.Message, _ map[string][]byte, _ string, _ []*models.Message, _ map[string][]byte) error {
	return fmt.Errorf("this context fixture supports read-only builds")
}

func TestCronCausePreservesSafeStorageErrors(t *testing.T) {
	for _, cause := range []error{models.ErrRunNotFound, models.ErrBucketNotFound, os.ErrPermission, context.DeadlineExceeded} {
		require.Equal(t, cause.Error(), cronCause(fmt.Errorf("private run payload: %w", cause)))
	}
	require.NotContains(t, cronCause(errors.New("private run payload")), "private")
}
