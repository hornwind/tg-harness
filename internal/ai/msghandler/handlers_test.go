package msghandler

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// MockContextBucket implements models.ContextBucket for testing
type MockContextBucket struct {
	mu           sync.RWMutex
	messages     map[string][]*models.Message // prefix -> messages
	data         map[string][]byte            // key -> value
	incarnations map[string]string            // prefix -> incarnation token
	revision     uint64
	errorOnGet   bool
	errorOnStore bool
	errorOnSet   bool
	errorOnClear bool
}

func NewMockContextBucket() *MockContextBucket {
	return &MockContextBucket{
		messages:     make(map[string][]*models.Message),
		data:         make(map[string][]byte),
		incarnations: make(map[string]string),
	}
}

// mockIncarnationCounter backs unique incarnation tokens for the mock.
var mockIncarnationCounter atomic.Int64

// mockEnsureIncarnation assigns a stable token per prefix until the prefix's
// record set is recreated (mirroring the real bucket's rotation).
func (m *MockContextBucket) mockEnsureIncarnation(prefix string) string {
	if token, ok := m.incarnations[prefix]; ok {
		return token
	}
	token := fmt.Sprintf("mock-%d", mockIncarnationCounter.Add(1))
	m.incarnations[prefix] = token
	return token
}

func (m *MockContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	if m.errorOnStore {
		return fmt.Errorf("mock store error")
	}
	for _, message := range messages {
		if _, err := messagestorage.Encode(message); err != nil {
			return err
		}
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if m.messages == nil {
		m.messages = make(map[string][]*models.Message)
	}

	for _, msg := range messages {
		msgCopy := msg
		m.messages[prefix] = append(m.messages[prefix], &msgCopy)
	}
	m.revision++
	return nil
}

func (m *MockContextBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.errorOnGet {
		return nil, nil, "", fmt.Errorf("mock compaction read error")
	}
	history := make([]*models.Message, 0, len(m.messages[""]))
	for _, msg := range m.messages[""] {
		if msg == nil {
			history = append(history, nil)
			continue
		}
		copied := *msg
		if copied.StorageRecord != nil {
			copied.StorageRecord = bytes.Clone(copied.StorageRecord)
		}
		history = append(history, &copied)
	}
	values := make(map[string][]byte, len(keys))
	for _, key := range keys {
		value, ok := m.data[key]
		if !ok || value == nil {
			values[key] = nil
			continue
		}
		values[key] = bytes.Clone(value)
	}
	return history, values, fmt.Sprintf("%d", m.revision), nil
}

func (m *MockContextBucket) CommitCompactionState(expected []*models.Message, expectedValues map[string][]byte, revision string, tail []*models.Message, updates map[string][]byte) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.errorOnClear || m.errorOnSet {
		return fmt.Errorf("mock compaction commit error")
	}
	if revision != fmt.Sprintf("%d", m.revision) {
		return fmt.Errorf("stale compaction revision")
	}
	if !mockSameMessages(m.messages[""], expected) {
		return fmt.Errorf("stale compaction history")
	}
	for key, expectedValue := range expectedValues {
		current, ok := m.data[key]
		if expectedValue == nil {
			if ok && current != nil {
				return fmt.Errorf("stale compaction value for %s", key)
			}
			continue
		}
		if !ok || !bytes.Equal(current, expectedValue) {
			return fmt.Errorf("stale compaction value for %s", key)
		}
	}
	newMessages := make([]*models.Message, len(tail))
	for i, msg := range tail {
		if msg == nil {
			continue
		}
		copied := *msg
		if copied.StorageRecord != nil {
			copied.StorageRecord = bytes.Clone(copied.StorageRecord)
		}
		newMessages[i] = &copied
	}
	for key, value := range updates {
		if value == nil {
			m.data[key] = nil
			continue
		}
		m.data[key] = bytes.Clone(value)
	}
	m.messages[""] = newMessages
	m.revision++
	return nil
}

func mockSameMessages(current, expected []*models.Message) bool {
	if len(current) != len(expected) {
		return false
	}
	for i := range current {
		if current[i] == nil || expected[i] == nil {
			if current[i] != expected[i] {
				return false
			}
			continue
		}
		if !reflect.DeepEqual(*current[i], *expected[i]) {
			return false
		}
	}
	return true
}

func (m *MockContextBucket) CommitAccumulationTurn(messages []models.Message, key string, expected, committed []byte) error {
	if m.errorOnStore || m.errorOnSet {
		return fmt.Errorf("mock accumulation commit error")
	}
	for _, message := range messages {
		if _, err := messagestorage.Encode(message); err != nil {
			return err
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if key == "" || len(expected) == 0 {
		return fmt.Errorf("invalid accumulation turn commit")
	}
	if !bytes.Equal(m.data[key], expected) {
		return fmt.Errorf("accumulation intent is stale or missing")
	}
	for i := range messages {
		msgCopy := messages[i]
		m.messages[""] = append(m.messages[""], &msgCopy)
	}
	if m.data == nil {
		m.data = make(map[string][]byte)
	}
	m.data[key] = bytes.Clone(committed)
	m.revision++
	return nil
}

func (m *MockContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	if m.errorOnGet {
		return nil, fmt.Errorf("mock get error")
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if msgs, exists := m.messages[prefix]; exists {
		// Return a copy
		result := make([]*models.Message, len(msgs))
		copy(result, msgs)
		return result, nil
	}

	return []*models.Message{}, nil
}

func (m *MockContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	if m.errorOnClear {
		return fmt.Errorf("mock clear error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	m.messages[prefix] = make([]*models.Message, len(ctxMsgs))
	copy(m.messages[prefix], ctxMsgs)
	// Recreating the record set is a new incarnation: identities from the
	// previous set must never match the fresh one.
	m.incarnations[prefix] = fmt.Sprintf("mock-%d", mockIncarnationCounter.Add(1))
	m.revision++
	return nil
}

// GetCurrentContextWithKeys mirrors the real bucket's identity-bearing read:
// sequences follow slice order, one shared incarnation per record-set
// instance.
func (m *MockContextBucket) GetCurrentContextWithKeys(prefix string) ([]bboltstor.KeyedMessage, error) {
	if m.errorOnGet {
		return nil, fmt.Errorf("mock get error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	msgs := m.messages[prefix]
	incarnation := m.mockEnsureIncarnation(prefix)
	keyed := make([]bboltstor.KeyedMessage, 0, len(msgs))
	for i, msg := range msgs {
		msgCopy := *msg
		keyed = append(keyed, bboltstor.KeyedMessage{
			Identity: bboltstor.RecordIdentity{Incarnation: incarnation, Sequence: uint64(i + 1)},
			Msg:      &msgCopy,
		})
	}
	return keyed, nil
}

// GetCurrentContextWithNormalizedTimestamps mirrors the real bucket's
// durable normalization: a stored record with an empty timestamp receives
// the arrival time once, and the assignment persists in the mock's store.
func (m *MockContextBucket) GetCurrentContextWithNormalizedTimestamps(prefix string, arrival time.Time) ([]bboltstor.KeyedMessage, error) {
	if m.errorOnGet {
		return nil, fmt.Errorf("mock get error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	stamp := arrival.Format(time.RFC1123Z)
	msgs := m.messages[prefix]
	incarnation := m.mockEnsureIncarnation(prefix)
	keyed := make([]bboltstor.KeyedMessage, 0, len(msgs))
	for i, msg := range msgs {
		if msg.Timestamp == "" {
			msg.Timestamp = stamp
		}
		msgCopy := *msg
		keyed = append(keyed, bboltstor.KeyedMessage{
			Identity: bboltstor.RecordIdentity{Incarnation: incarnation, Sequence: uint64(i + 1)},
			Msg:      &msgCopy,
		})
	}
	return keyed, nil
}

// RemoveRecordsByIdentities mirrors the real bucket's identity-based
// removal: only identities matching the current incarnation are removed;
// missing and duplicate identities are no-ops.
func (m *MockContextBucket) RemoveRecordsByIdentities(prefix string, ids []bboltstor.RecordIdentity) error {
	if m.errorOnGet {
		return fmt.Errorf("mock get error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	incarnation := m.mockEnsureIncarnation(prefix)
	drop := make(map[uint64]struct{}, len(ids))
	for _, id := range ids {
		if id.Incarnation == incarnation {
			drop[id.Sequence] = struct{}{}
		}
	}
	msgs := m.messages[prefix]
	kept := make([]*models.Message, 0, len(msgs))
	for i, msg := range msgs {
		if _, ok := drop[uint64(i+1)]; ok {
			continue
		}
		kept = append(kept, msg)
	}
	m.messages[prefix] = kept
	m.revision++
	return nil
}

func (m *MockContextBucket) GetLastMessage(prefix string) (*models.Message, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if msgs, exists := m.messages[prefix]; exists && len(msgs) > 0 {
		return msgs[len(msgs)-1], nil
	}
	return nil, fmt.Errorf("no messages found")
}

func (m *MockContextBucket) ShrinkTo(prefix string, keepLastN int) error {
	if m.errorOnClear {
		return fmt.Errorf("mock shrink error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if msgs, exists := m.messages[prefix]; exists {
		if len(msgs) > keepLastN {
			m.messages[prefix] = msgs[len(msgs)-keepLastN:]
		} else {
			m.messages[prefix] = msgs
		}
	}
	m.revision++
	return nil
}

func (m *MockContextBucket) Set(key string, value []byte) error {
	if m.errorOnSet {
		return fmt.Errorf("mock set error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if m.data == nil {
		m.data = make(map[string][]byte)
	}

	m.data[key] = value
	m.revision++
	return nil
}

func (m *MockContextBucket) Get(key string) ([]byte, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Mirror the real bucket: a missing key reads back as an empty value,
	// not an error.
	if value, exists := m.data[key]; exists {
		return value, nil
	}
	return nil, nil
}

// CreateNestedBucket creates a nested bucket (mock implementation)
func (m *MockContextBucket) CreateNestedBucket(bucketName string) error {
	return nil
}

func (m *MockContextBucket) SetErrorOnGet(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnGet = enabled
}

// MockRunBucket implements models.RunBucket for testing
type MockRunBucket struct {
	mu   sync.RWMutex
	runs map[string]*models.Run
}

func NewMockRunBucket() *MockRunBucket {
	return &MockRunBucket{
		runs: make(map[string]*models.Run),
	}
}

func (m *MockRunBucket) CreateRun(run *models.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.runs[run.ID] = run
	return nil
}

func (m *MockRunBucket) GetRun(runID string) (*models.Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	run, exists := m.runs[runID]
	if !exists {
		return nil, models.ErrRunNotFound
	}
	return run, nil
}

func (m *MockRunBucket) UpdateRun(run *models.Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.runs[run.ID]; !exists {
		return models.ErrRunNotFound
	}
	m.runs[run.ID] = run
	return nil
}

func (m *MockRunBucket) DeleteRun(runID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, exists := m.runs[runID]; !exists {
		return models.ErrRunNotFound
	}
	delete(m.runs, runID)
	return nil
}

func (m *MockRunBucket) ListAllRuns() ([]*models.Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	runs := make([]*models.Run, 0, len(m.runs))
	for _, run := range m.runs {
		runs = append(runs, run)
	}
	return runs, nil
}

func (m *MockContextBucket) SetErrorOnStore(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnStore = enabled
}

func (m *MockContextBucket) SetErrorOnClear(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnClear = enabled
}

// MockRepository implements models.Repository for testing
type MockRepository struct {
	mu         sync.RWMutex
	buckets    map[string]*MockContextBucket
	runBuckets map[string]*MockRunBucket
	errorOnGet bool
}

func NewMockRepository() *MockRepository {
	return &MockRepository{
		buckets:    make(map[string]*MockContextBucket),
		runBuckets: make(map[string]*MockRunBucket),
	}
}

func (m *MockRepository) CreateBucket(bucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.buckets[bucketName] = NewMockContextBucket()
	return nil
}

func (m *MockRepository) DeleteBucket(bucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	delete(m.buckets, bucketName)
	return nil
}

func (m *MockRepository) InitContextBucket(ctxBucketName string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if _, exists := m.buckets[ctxBucketName]; !exists {
		m.buckets[ctxBucketName] = NewMockContextBucket()
	}
	return nil
}

func (m *MockRepository) GetCtxBucket(ctxBucketName string) (models.ContextBucket, error) {
	if m.errorOnGet {
		return nil, fmt.Errorf("mock repository error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if bucket, exists := m.buckets[ctxBucketName]; exists {
		return bucket, nil
	}

	// Auto-create if doesn't exist
	if _, exists := m.buckets[ctxBucketName]; !exists {
		m.buckets[ctxBucketName] = NewMockContextBucket()
	}
	return m.buckets[ctxBucketName], nil
}

func (m *MockRepository) GetBuckets() ([]string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	buckets := make([]string, 0, len(m.buckets))
	for name := range m.buckets {
		buckets = append(buckets, name)
	}
	return buckets, nil
}

func (m *MockRepository) GetTgBuckets() ([]string, error) {
	return m.GetBuckets()
}

func (m *MockRepository) GetRunBucket(ctxBucketName string) (models.RunBucket, error) {
	if m.errorOnGet {
		return nil, fmt.Errorf("mock repository error")
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if bucket, exists := m.runBuckets[ctxBucketName]; exists {
		return bucket, nil
	}

	// Auto-create if doesn't exist
	m.runBuckets[ctxBucketName] = NewMockRunBucket()
	return m.runBuckets[ctxBucketName], nil
}

func (m *MockRepository) Close() {
	// Mock implementation - nothing to close
}

func (m *MockRepository) SetErrorOnGet(enabled bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errorOnGet = enabled
}

// MockAIBackend implements a simple mock AI backend for testing
type MockAIBackend struct {
	responses []string
	errorMsg  string
	callCount int
}

func NewMockAIBackend(responses []string) *MockAIBackend {
	return &MockAIBackend{
		responses: responses,
	}
}

func (m *MockAIBackend) SetError(msg string) {
	m.errorMsg = msg
}

func (m *MockAIBackend) GenerateContent(ctx context.Context, messages []llms.MessageContent) (*llms.ContentResponse, error) {
	m.callCount++

	if m.errorMsg != "" {
		return nil, fmt.Errorf("mock AI error: %s", m.errorMsg)
	}

	response := ""
	if len(m.responses) > 0 {
		index := (m.callCount - 1) % len(m.responses)
		response = m.responses[index]
	} else {
		response = "Mock AI response"
	}

	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{
			{
				Content: response,
			},
		},
	}, nil
}

func (m *MockAIBackend) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	m.callCount++

	if m.errorMsg != "" {
		return "", fmt.Errorf("mock AI error: %s", m.errorMsg)
	}

	response := ""
	if len(m.responses) > 0 {
		index := (m.callCount - 1) % len(m.responses)
		response = m.responses[index]
	} else {
		response = "Mock AI response"
	}

	return response, nil
}

func (m *MockAIBackend) GetCallCount() int {
	return m.callCount
}

// TestHandlerContext provides testing environment for HandleReplyResponse
type TestHandlerContext struct {
	T          *testing.T
	Ctx        context.Context
	Config     *config.Config
	Repository *MockRepository
	Backend    *MockAIBackend
	Handler    *MessageHandler
	Cleanup    func()
}

// NewTestHandlerContext creates a new test context for HandleReplyResponse testing
func NewTestHandlerContext(t *testing.T) *TestHandlerContext {
	// Setup test environment
	tempDir := t.TempDir()

	// Create a test system prompt file
	systemPromptFile := filepath.Join(tempDir, "system_prompt.txt")
	err := os.WriteFile(systemPromptFile, []byte("You are a helpful AI assistant."), 0644)
	require.NoError(t, err)

	// Setup test configuration
	testConfig := &config.Config{
		MainSystemPromptFilePath: systemPromptFile,
		CharacterName:            "TestBot",
		LogLevel:                 "debug",
	}

	// Initialize global configuration
	config.SetConfig(testConfig)

	// Create test context
	ctx := context.Background()

	// Create mocks
	repo := NewMockRepository()
	backend := NewMockAIBackend([]string{"Test conversation summary"})

	// Create handler
	handler := NewMessageHandler(repo)

	// Setup cleanup function
	cleanup := func() {
		// Reset singleton
		handlerStorage = nil
		once = sync.Once{}

		// Reset configuration
		config.SetConfig(nil)
	}

	// Register cleanup
	t.Cleanup(cleanup)

	return &TestHandlerContext{
		T:          t,
		Ctx:        ctx,
		Config:     testConfig,
		Repository: repo,
		Backend:    backend,
		Handler:    handler,
		Cleanup:    cleanup,
	}
}

// CreateTestCarriage creates a test carriage for testing
func (tc *TestHandlerContext) CreateTestCarriage(chatID int64, msgType models.MsgType, username, text string) *models.Carriage {
	return &models.Carriage{
		MsgType:   msgType,
		ChatID:    chatID,
		Recipient: "test_recipient",
		Msg: &models.Message{
			ID:       1,
			Username: username,
			Role:     "user",
			Text:     text,
		},
	}
}

// SetupAccumulatedMessages sets up accumulated messages in the mock repository
func (tc *TestHandlerContext) SetupAccumulatedMessages(chatID int64, messages []*models.Message) error {
	bucketName := strconv.FormatInt(chatID, 10)

	// Ensure bucket exists
	err := tc.Repository.InitContextBucket(bucketName)
	if err != nil {
		return err
	}

	// Get context bucket
	ctxBkt, err := tc.Repository.GetCtxBucket(bucketName)
	if err != nil {
		return err
	}

	// Store accumulated messages
	return ctxBkt.StoreMessages("accumulation", []models.Message{
		{
			ID:       1,
			Username: "user1",
			Role:     "user",
			Text:     "Hello, how are you?",
		},
		{
			ID:       2,
			Username: "user2",
			Role:     "user",
			Text:     "I'm doing well, thanks!",
		},
	})
}

// SetupAIBackendMock is a placeholder for AI backend setup
func (tc *TestHandlerContext) SetupAIBackendMock() error {
	// For testing purposes, we'll skip the complex AI backend registration
	// and focus on testing the core HandleReplyResponse logic
	return nil
}

// TestHelperFunctions tests the helper functions
func TestHelperFunctions(t *testing.T) {
	testCtx := NewTestHandlerContext(t)

	t.Run("createEnhancedReplyMessage", func(t *testing.T) {
		// Test normal case
		originalMsg := &models.Message{
			ID:       1,
			Username: "testuser",
			Role:     "user",
			Text:     "Original message",
		}
		summary := "Conversation summary"

		enhancedMsg, err := testCtx.Handler.createEnhancedReplyMessage(originalMsg, summary)
		assert.NoError(t, err)
		assert.NotNil(t, enhancedMsg)
		assert.Equal(t, originalMsg.Username, enhancedMsg.Username)
		assert.Equal(t, originalMsg.Role, enhancedMsg.Role)
		assert.Equal(t, originalMsg.Text, enhancedMsg.Text)
		assert.Equal(t, summary, enhancedMsg.ReplyContext)
		assert.Equal(t, originalMsg.Instructions, enhancedMsg.Instructions)

		// Test empty summary case
		emptySummary := ""
		enhancedMsg2, err := testCtx.Handler.createEnhancedReplyMessage(originalMsg, emptySummary)
		assert.NoError(t, err)
		assert.Same(t, originalMsg, enhancedMsg2) // Should return original message

		// Test nil message case
		enhancedMsg3, err := testCtx.Handler.createEnhancedReplyMessage(nil, summary)
		assert.Error(t, err)
		assert.Nil(t, enhancedMsg3)
	})

	t.Run("cleanupAccumulationAfterResponse", func(t *testing.T) {
		chatID := int64(12345)
		bucketName := strconv.FormatInt(chatID, 10)

		// Setup bucket with data
		err := testCtx.Repository.InitContextBucket(bucketName)
		require.NoError(t, err)

		ctxBkt, err := testCtx.Repository.GetCtxBucket(bucketName)
		require.NoError(t, err)

		// Store some data
		testMsg := &models.Message{
			ID:       1,
			Username: "testuser",
			Role:     "user",
			Text:     "Test message",
		}
		err = ctxBkt.StoreMessages("accumulation", []models.Message{*testMsg})
		require.NoError(t, err)

		// Verify data exists
		messages, err := ctxBkt.GetCurrentContext("accumulation")
		require.NoError(t, err)
		assert.Len(t, messages, 1)

		// Test cleanup
		err = testCtx.Handler.CleanupAccumulation(testCtx.Ctx, chatID)
		require.NoError(t, err)

		// Verify cleanup happened
		messages, err = ctxBkt.GetCurrentContext("accumulation")
		require.NoError(t, err)
		assert.Len(t, messages, 0)
	})
}
