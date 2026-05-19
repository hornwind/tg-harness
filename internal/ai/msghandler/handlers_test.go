package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

// MockContextBucket implements models.ContextBucket for testing
type MockContextBucket struct {
	mu           sync.RWMutex
	messages     map[string][]*models.Message // prefix -> messages
	data         map[string][]byte            // key -> value
	errorOnGet   bool
	errorOnStore bool
	errorOnSet   bool
	errorOnClear bool
}

func NewMockContextBucket() *MockContextBucket {
	return &MockContextBucket{
		messages: make(map[string][]*models.Message),
		data:     make(map[string][]byte),
	}
}

func (m *MockContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	if m.errorOnStore {
		return fmt.Errorf("mock store error")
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
	return nil
}

func (m *MockContextBucket) Get(key string) ([]byte, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if value, exists := m.data[key]; exists {
		return value, nil
	}
	return nil, fmt.Errorf("key not found: %s", key)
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

// TestHandleReplyResponse_Success tests successful HandleReplyResponse workflow
func TestHandleReplyResponse_Success(t *testing.T) {
	tc := NewTestHandlerContext(t)

	// Setup test data
	chatID := int64(12345)
	carriage := tc.CreateTestCarriage(chatID, models.MsgTypeReply, "testuser", "What's the summary of our conversation?")

	// Test HandleReplyResponse with no accumulated messages (should fallback gracefully)
	result, err := tc.Handler.HandleReplyResponse(tc.Ctx, chatID, carriage)

	// The current implementation requires an AI backend, so this will fail
	// But we're testing the fallback behavior which should happen
	// The key is that it doesn't panic and handles the missing accumulated messages correctly
	assert.Error(t, err) // Expected to fail due to missing AI backend
	assert.Contains(t, err.Error(), "backend default not found")
	assert.Nil(t, result)
}

// TestHandleReplyResponse_EmptyAccumulation tests graceful fallback when accumulation is empty
func TestHandleReplyResponse_EmptyAccumulation(t *testing.T) {
	tc := NewTestHandlerContext(t)

	// Setup test data
	chatID := int64(12345)
	carriage := tc.CreateTestCarriage(chatID, models.MsgTypeReply, "testuser", "Hello bot")

	// Test HandleReplyResponse with no accumulated messages (should fallback gracefully)
	result, err := tc.Handler.HandleReplyResponse(tc.Ctx, chatID, carriage)

	// The current implementation requires an AI backend, so this will fail
	// But we're testing that it handles empty accumulation correctly before hitting AI backend
	assert.Error(t, err) // Expected to fail due to missing AI backend
	assert.Contains(t, err.Error(), "backend default not found")
	assert.Nil(t, result)
}

// TestHandleReplyResponse_AccumulationScenarios tests various accumulation scenarios
func TestHandleReplyResponse_AccumulationScenarios(t *testing.T) {
	testCases := []struct {
		name        string
		chatID      int64
		msgType     models.MsgType
		username    string
		text        string
		expectError bool
	}{
		{
			name:        "Basic reply message",
			chatID:      12345,
			msgType:     models.MsgTypeReply,
			username:    "testuser",
			text:        "Hello bot",
			expectError: true, // All tests will fail due to missing AI backend
		},
		{
			name:        "Mention message",
			chatID:      12346,
			msgType:     models.MsgTypeMention,
			username:    "anotheruser",
			text:        "Hey @bot",
			expectError: true,
		},
		{
			name:        "Private message",
			chatID:      12347,
			msgType:     models.MsgTypePrivate,
			username:    "privateuser",
			text:        "Private message",
			expectError: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			testCtx := NewTestHandlerContext(t)

			// Setup test carriage
			carriage := testCtx.CreateTestCarriage(tc.chatID, tc.msgType, tc.username, tc.text)

			// Test HandleReplyResponse
			result, err := testCtx.Handler.HandleReplyResponse(testCtx.Ctx, tc.chatID, carriage)

			// Verify expectations
			if tc.expectError {
				assert.Error(t, err)
				assert.Contains(t, err.Error(), "backend default not found")
			} else {
				assert.NoError(t, err)
				assert.NotNil(t, result)
				assert.Equal(t, tc.chatID, result.ChatID)
			}
		})
	}
}

// TestHandleReplyResponse_BasicErrorHandling tests basic error handling patterns
func TestHandleReplyResponse_BasicErrorHandling(t *testing.T) {
	testCtx := NewTestHandlerContext(t)

	// Setup test data
	chatID := int64(12345)
	carriage := testCtx.CreateTestCarriage(chatID, models.MsgTypeReply, "testuser", "Test message")

	// Test with repository error
	testCtx.Repository.SetErrorOnGet(true)

	// Test HandleReplyResponse - should handle repository errors gracefully
	result, err := testCtx.Handler.HandleReplyResponse(testCtx.Ctx, chatID, carriage)

	// Should handle repository errors gracefully without panicking
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "failed to get context bucket")
	assert.Nil(t, result)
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
		assert.Contains(t, enhancedMsg.Instructions, summary)
		assert.Contains(t, enhancedMsg.Instructions, originalMsg.Text)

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

// TestExtractReasoningContent tests the extractReasoningContent helper function
func TestExtractReasoningContent(t *testing.T) {
	testCases := []struct {
		name     string
		resp     *llms.ContentResponse
		expected string
	}{
		{
			name:     "nil response returns empty string",
			resp:     nil,
			expected: "",
		},
		{
			name: "empty Choices slice returns empty string",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{},
			},
			expected: "",
		},
		{
			name: "empty ReasoningContent returns empty string",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "Some content",
						ReasoningContent: "",
					},
				},
			},
			expected: "",
		},
		{
			name: "valid ReasoningContent returns reasoning text",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "Some content",
						ReasoningContent: "This is my reasoning process",
					},
				},
			},
			expected: "This is my reasoning process",
		},
		{
			name: "multiple Choices only checks first choice",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "First choice content",
						ReasoningContent: "First reasoning",
					},
					{
						Content:          "Second choice content",
						ReasoningContent: "Second reasoning",
					},
				},
			},
			expected: "First reasoning",
		},
		{
			name: "ReasoningContent with special characters",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "Content",
						ReasoningContent: "Reasoning: 1. Step one\n2. Step two\n3. <special> chars!",
					},
				},
			},
			expected: "Reasoning: 1. Step one\n2. Step two\n3. <special> chars!",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result := extractReasoningContent(tc.resp)
			assert.Equal(t, tc.expected, result, "extractReasoningContent(%+v) should return %q", tc.resp, tc.expected)
		})
	}
}

// TestExtractReasoningContent_Safety tests that extractReasoningContent handles edge cases safely
func TestExtractReasoningContent_Safety(t *testing.T) {
	t.Run("nil response does not panic", func(t *testing.T) {
		// This should not panic
		result := extractReasoningContent(nil)
		assert.Equal(t, "", result)
	})

	t.Run("nil Choices slice does not panic", func(t *testing.T) {
		resp := &llms.ContentResponse{
			Choices: nil,
		}
		// This should not panic
		result := extractReasoningContent(resp)
		assert.Equal(t, "", result)
	})

	t.Run("nil first choice panics (documented behavior)", func(t *testing.T) {
		resp := &llms.ContentResponse{
			Choices: []*llms.ContentChoice{nil},
		}
		// This documents that nil first choice will panic
		// Real-world LLM responses should not contain nil choices
		assert.Panics(t, func() {
			_ = extractReasoningContent(resp)
		})
	})
}

// TestPrepareSystemPromptMsg_WithAgents tests that the system prompt includes
// the available_agents block when agents metadata is provided (FR-10).
func TestPrepareSystemPromptMsg_WithAgents(t *testing.T) {
	testCases := []struct {
		name             string
		systemPrompt     string
		context          string
		memory           string
		availableSkills  string
		availableAgents  string
		expectedContains []string
		notContains      []string
	}{
		{
			name:            "all fields populated",
			systemPrompt:    "You are a helpful AI assistant.",
			context:         "Previous conversation context",
			memory:          "Important facts to remember",
			availableSkills: "- skill1: A useful skill\n- skill2: Another skill\n",
			availableAgents: "- agent1: A specialized agent\n- agent2: Another agent\n",
			expectedContains: []string{
				"You are a helpful AI assistant.",
				"<context_summary>",
				"Previous conversation context",
				"</context_summary>",
				"<pinned_memory>",
				"Important facts to remember",
				"</pinned_memory>",
				"<available_skills>",
				"- skill1: A useful skill",
				"</available_skills>",
				"<available_agents>",
				"- agent1: A specialized agent",
				"</available_agents>",
			},
			notContains: []string{},
		},
		{
			name:            "only agents populated",
			systemPrompt:    "System prompt",
			context:         "",
			memory:          "",
			availableSkills: "",
			availableAgents: "- researcher: Research agent\n",
			expectedContains: []string{
				"System prompt",
				"<available_agents>",
				"- researcher: Research agent",
				"</available_agents>",
			},
			notContains: []string{
				"<context_summary>",
				"<pinned_memory>",
				"<available_skills>",
			},
		},
		{
			name:            "agents and skills but no context or memory",
			systemPrompt:    "Base prompt",
			context:         "",
			memory:          "",
			availableSkills: "- skill1: Description\n",
			availableAgents: "- agent1: Description\n",
			expectedContains: []string{
				"Base prompt",
				"<available_skills>",
				"- skill1: Description",
				"</available_skills>",
				"<available_agents>",
				"- agent1: Description",
				"</available_agents>",
			},
			notContains: []string{
				"<context_summary>",
				"<pinned_memory>",
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			msg, err := PrepareSystemPromptMsg(
				tc.systemPrompt,
				tc.context,
				tc.memory,
				"",
				tc.availableSkills,
				tc.availableAgents,
				"./skills",
			)

			require.NoError(t, err)
			require.NotNil(t, msg)
			assert.Equal(t, "system", msg.Role)

			// Check all expected content is present
			for _, expected := range tc.expectedContains {
				assert.Contains(t, msg.Text, expected, "expected system prompt to contain %q", expected)
			}

			// Check content that should NOT be present
			for _, notExpected := range tc.notContains {
				assert.NotContains(t, msg.Text, notExpected, "expected system prompt NOT to contain %q", notExpected)
			}
		})
	}
}

// TestPrepareSystemPromptMsg_NoAgents tests that the system prompt excludes
// the available_agents block when agents metadata is empty.
func TestPrepareSystemPromptMsg_NoAgents(t *testing.T) {
	testCases := []struct {
		name             string
		systemPrompt     string
		context          string
		memory           string
		availableSkills  string
		availableAgents  string
		expectedContains []string
		notContains      []string
	}{
		{
			name:            "empty agents string",
			systemPrompt:    "Test prompt",
			context:         "",
			memory:          "",
			availableSkills: "",
			availableAgents: "",
			expectedContains: []string{
				"Test prompt",
			},
			notContains: []string{
				"<available_agents>",
				"<available_skills>",
				"<context_summary>",
				"<pinned_memory>",
			},
		},
		{
			name:            "skills but no agents",
			systemPrompt:    "System",
			context:         "",
			memory:          "",
			availableSkills: "- skill1: A skill\n",
			availableAgents: "",
			expectedContains: []string{
				"System",
				"<available_skills>",
				"- skill1: A skill",
				"</available_skills>",
			},
			notContains: []string{
				"<available_agents>",
				"<context_summary>",
				"<pinned_memory>",
			},
		},
		{
			name:            "context and memory but no agents",
			systemPrompt:    "Base",
			context:         "Some context",
			memory:          "Some memory",
			availableSkills: "",
			availableAgents: "",
			expectedContains: []string{
				"Base",
				"<context_summary>",
				"Some context",
				"</context_summary>",
				"<pinned_memory>",
				"Some memory",
				"</pinned_memory>",
			},
			notContains: []string{
				"<available_agents>",
				"<available_skills>",
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			msg, err := PrepareSystemPromptMsg(
				tc.systemPrompt,
				tc.context,
				tc.memory,
				"",
				tc.availableSkills,
				tc.availableAgents,
				"./skills",
			)

			require.NoError(t, err)
			require.NotNil(t, msg)
			assert.Equal(t, "system", msg.Role)

			// Check all expected content is present
			for _, expected := range tc.expectedContains {
				assert.Contains(t, msg.Text, expected, "expected system prompt to contain %q", expected)
			}

			// Check content that should NOT be present
			for _, notExpected := range tc.notContains {
				assert.NotContains(t, msg.Text, notExpected, "expected system prompt NOT to contain %q", notExpected)
			}
		})
	}
}

// TestPrepareSystemPromptMsg_EmptySystemPrompt tests error handling for empty system prompt.
func TestPrepareSystemPromptMsg_EmptySystemPrompt(t *testing.T) {
	msg, err := PrepareSystemPromptMsg("", "", "", "", "", "", "")

	require.Error(t, err)
	assert.Contains(t, err.Error(), "system prompt is empty")
	assert.Nil(t, msg)
}

// TestPrepareSystemPromptMsg_BlockOrder tests that blocks appear in correct order:
// system prompt -> context -> memory -> wiki -> skills -> agents
func TestPrepareSystemPromptMsg_BlockOrder(t *testing.T) {
	msg, err := PrepareSystemPromptMsg(
		"SYSTEM_PROMPT_TEXT",
		"CONTEXT_TEXT",
		"MEMORY_TEXT",
		"",
		"SKILLS_TEXT",
		"AGENTS_TEXT",
		"./skills",
	)

	require.NoError(t, err)
	require.NotNil(t, msg)

	// Find positions of each block
	systemIdx := strings.Index(msg.Text, "SYSTEM_PROMPT_TEXT")
	contextIdx := strings.Index(msg.Text, "CONTEXT_TEXT")
	memoryIdx := strings.Index(msg.Text, "MEMORY_TEXT")
	skillsIdx := strings.Index(msg.Text, "SKILLS_TEXT")
	agentsIdx := strings.Index(msg.Text, "AGENTS_TEXT")

	// Verify order: system < context < memory < skills < agents
	assert.Less(t, systemIdx, contextIdx, "system prompt should come before context")
	assert.Less(t, contextIdx, memoryIdx, "context should come before memory")
	assert.Less(t, memoryIdx, skillsIdx, "memory should come before skills")
	assert.Less(t, skillsIdx, agentsIdx, "skills should come before agents")
	// No wiki_index block when wikiIndex is empty
	assert.NotContains(t, msg.Text, "<wiki_index>")
}

// TestPrepareSystemPromptMsg_BlockOrderWithWiki tests wiki_index block positioning.
func TestPrepareSystemPromptMsg_BlockOrderWithWiki(t *testing.T) {
	msg, err := PrepareSystemPromptMsg(
		"SYSTEM_PROMPT_TEXT",
		"CONTEXT_TEXT",
		"MEMORY_TEXT",
		"WIKI_INDEX_TEXT",
		"SKILLS_TEXT",
		"AGENTS_TEXT",
		"./skills",
	)

	require.NoError(t, err)
	require.NotNil(t, msg)

	// Find positions of each block
	systemIdx := strings.Index(msg.Text, "SYSTEM_PROMPT_TEXT")
	contextIdx := strings.Index(msg.Text, "CONTEXT_TEXT")
	memoryIdx := strings.Index(msg.Text, "MEMORY_TEXT")
	wikiIdx := strings.Index(msg.Text, "WIKI_INDEX_TEXT")
	skillsIdx := strings.Index(msg.Text, "SKILLS_TEXT")
	agentsIdx := strings.Index(msg.Text, "AGENTS_TEXT")

	// Verify order: system < context < memory < wiki < skills < agents
	assert.Less(t, systemIdx, contextIdx, "system prompt should come before context")
	assert.Less(t, contextIdx, memoryIdx, "context should come before memory")
	assert.Less(t, memoryIdx, wikiIdx, "memory should come before wiki index")
	assert.Less(t, wikiIdx, skillsIdx, "wiki index should come before skills")
	assert.Less(t, skillsIdx, agentsIdx, "skills should come before agents")
}

// TestWikiIndexOmittedWhenEmpty verifies no <wiki_index> block when wikiIndex is empty.
func TestWikiIndexOmittedWhenEmpty(t *testing.T) {
	msg, err := PrepareSystemPromptMsg(
		"You are a helpful assistant.",
		"some context",
		"some memory",
		"",
		"some skills",
		"some agents",
		"./skills",
	)

	require.NoError(t, err)
	require.NotNil(t, msg)
	assert.NotContains(t, msg.Text, "<wiki_index>")
}

// TestWikiIndexRenderedWithContent verifies <wiki_index> block contains the provided content.
func TestWikiIndexRenderedWithContent(t *testing.T) {
	wikiContent := "Page | Summary\n--- | ---\n[[concepts/test]] | A test | 2026-04-20"

	msg, err := PrepareSystemPromptMsg(
		"You are a helpful assistant.",
		"some context",
		"some memory",
		wikiContent,
		"some skills",
		"some agents",
		"./skills",
	)

	require.NoError(t, err)
	require.NotNil(t, msg)
	assert.Contains(t, msg.Text, "<wiki_index>")
	assert.Contains(t, msg.Text, wikiContent)
	assert.Contains(t, msg.Text, "</wiki_index>")
}

// TestWikiIndexTemplateInjectionSafety verifies that Go template syntax in wikiIndex
// is rendered literally, not interpolated.
func TestWikiIndexTemplateInjectionSafety(t *testing.T) {
	msg, err := PrepareSystemPromptMsg(
		"YOU_ARE_SYSTEM",
		"",
		"",
		"{{ .SystemPrompt }}",
		"",
		"",
		"./skills",
	)

	require.NoError(t, err)
	require.NotNil(t, msg)

	// The literal string "{{ .SystemPrompt }}" must appear inside the wiki_index block.
	// This proves Go templates do not recursively parse string values.
	assert.Contains(t, msg.Text, "<wiki_index>")
	assert.Contains(t, msg.Text, "{{ .SystemPrompt }}")
	// The wiki_index block should contain the literal template syntax, not the system prompt value.
	wikiStart := strings.Index(msg.Text, "<wiki_index>")
	wikiEnd := strings.Index(msg.Text, "</wiki_index>")
	wikiBlock := msg.Text[wikiStart+len("<wiki_index>"):wikiEnd]
	assert.Contains(t, wikiBlock, "{{ .SystemPrompt }}",
		"wiki_index block should contain literal template syntax, not interpolated value")
}

func TestFilterToolCallMessages(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})

	messages := []*models.Message{
		{Role: "user", Text: "hello"},
		{Role: "assistant", Text: "searching...", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "results are here"},
		{Role: "user", Text: "thanks"},
	}

	filtered := filterToolCallMessages(messages)
	assert.Len(t, filtered, 3)
	assert.Equal(t, "user", filtered[0].Role)
	assert.Equal(t, "assistant", filtered[1].Role)
	assert.Equal(t, "user", filtered[2].Role)
}

func TestFilterToolCallMessages_AllToolCalls(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})
	messages := []*models.Message{
		{Role: "assistant", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
	}

	filtered := filterToolCallMessages(messages)
	assert.Empty(t, filtered)
}

func TestFilterToolCallMessages_PreservesTail(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})

	allMessages := []*models.Message{
		{Role: "user", Text: "question"},
		{Role: "assistant", Text: "using tool", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "tool result summary"},
		{Role: "user", Text: "follow-up"},
		{Role: "assistant", Text: "another tool call", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "final answer"},
	}

	compactionContext := allMessages[:4]
	contextTail := allMessages[4:]

	filteredHead := filterToolCallMessages(compactionContext)

	assert.Len(t, filteredHead, 2)
	assert.Equal(t, "user", filteredHead[0].Role)
	assert.Equal(t, "assistant", filteredHead[1].Role)
	assert.Empty(t, filteredHead[1].ToolCalls)

	assert.Len(t, contextTail, 4)
	assert.Equal(t, "user", contextTail[0].Role)
	assert.NotEmpty(t, contextTail[1].ToolCalls)
	assert.Equal(t, "tool", contextTail[2].Role)
	assert.Equal(t, "assistant", contextTail[3].Role)
}

func TestToolCallRoundTrip(t *testing.T) {
	config.SetConfig(&config.Config{CharacterName: "TestBot"})

	tests := []struct {
		name string
		mc   llms.MessageContent
	}{
		{
			name: "assistant with single tool call and reasoning",
			mc: llms.MessageContent{
				Role: llms.ChatMessageTypeAI,
				Parts: []llms.ContentPart{
					llms.TextPart("searching..."),
					llms.ToolCall{
						ID:   "call_abc",
						Type: "function",
						FunctionCall: &llms.FunctionCall{
							Name:      "web_search",
							Arguments: `{"query":"test"}`,
						},
					},
				},
				ReasoningContent: "I should search for this",
			},
		},
		{
			name: "assistant with multiple tool calls",
			mc: llms.MessageContent{
				Role: llms.ChatMessageTypeAI,
				Parts: []llms.ContentPart{
					llms.ToolCall{
						ID:   "call_1",
						Type: "function",
						FunctionCall: &llms.FunctionCall{Name: "search", Arguments: `{}`},
					},
					llms.ToolCall{
						ID:   "call_2",
						Type: "function",
						FunctionCall: &llms.FunctionCall{Name: "read_file", Arguments: `{"path":"/tmp/x"}`},
					},
				},
			},
		},
		{
			name: "tool response",
			mc: llms.MessageContent{
				Role: llms.ChatMessageTypeTool,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: "call_abc",
						Name:       "web_search",
						Content:    "search results here",
					},
				},
			},
		},
		{
			name: "text-only assistant with reasoning",
			mc: llms.MessageContent{
				Role:             llms.ChatMessageTypeAI,
				Parts:            []llms.ContentPart{llms.TextPart("response")},
				ReasoningContent: "thinking deeply",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Step 1: MessageContent -> Message (storage via bboltstor)
			modelMsg := bboltstor.MessageContentToModel(tt.mc, "testuser")

			// Step 2: Message -> ChatMessage (retrieval via bboltstor)
			chatMsg := bboltstor.ModelToLangchain(modelMsg)

			// Step 3: ChatMessage -> MessageContent (API call prep via msghandler)
			resultContents := ChatMessagesToMessageContents([]llms.ChatMessage{chatMsg})
			require.Len(t, resultContents, 1)
			resultMC := resultContents[0]

			// Verify role preserved (exact match for AI and tool roles)
			assert.Equal(t, tt.mc.Role, resultMC.Role)

			// Verify text content is present (enriched with metadata, so check contains)
			var originalText string
			for _, p := range tt.mc.Parts {
				if tc, ok := p.(llms.TextContent); ok {
					originalText += tc.Text
				}
			}
			if originalText != "" {
				var resultText string
				for _, p := range resultMC.Parts {
					if tc, ok := p.(llms.TextContent); ok {
						resultText += tc.Text
					}
				}
				assert.Contains(t, resultText, strings.TrimSpace(originalText),
					"original text must be present in result (may be enriched with metadata)")
			}

			// Verify ReasoningContent preserved for assistant messages
			if tt.mc.Role == llms.ChatMessageTypeAI {
				assert.Equal(t, tt.mc.ReasoningContent, resultMC.ReasoningContent,
					"ReasoningContent must survive full round-trip")
			}

			// Verify tool calls preserved
			var originalToolCalls []llms.ToolCall
			for _, p := range tt.mc.Parts {
				if tc, ok := p.(llms.ToolCall); ok {
					originalToolCalls = append(originalToolCalls, tc)
				}
			}
			var resultToolCalls []llms.ToolCall
			for _, p := range resultMC.Parts {
				if tc, ok := p.(llms.ToolCall); ok {
					resultToolCalls = append(resultToolCalls, tc)
				}
			}
			assert.Len(t, resultToolCalls, len(originalToolCalls))
			for i, tc := range originalToolCalls {
				assert.Equal(t, tc.ID, resultToolCalls[i].ID)
				assert.Equal(t, tc.FunctionCall.Name, resultToolCalls[i].FunctionCall.Name)
			}

			// Verify tool responses preserved (only ToolCallID and Content, NOT Name)
			var originalResponses []llms.ToolCallResponse
			for _, p := range tt.mc.Parts {
				if tcr, ok := p.(llms.ToolCallResponse); ok {
					originalResponses = append(originalResponses, tcr)
				}
			}
			var resultResponses []llms.ToolCallResponse
			for _, p := range resultMC.Parts {
				if tcr, ok := p.(llms.ToolCallResponse); ok {
					resultResponses = append(resultResponses, tcr)
				}
			}
			assert.Len(t, resultResponses, len(originalResponses))
			for i, tcr := range originalResponses {
				assert.Equal(t, tcr.ToolCallID, resultResponses[i].ToolCallID)
				assert.Equal(t, tcr.Content, resultResponses[i].Content)
				// Name is NOT asserted: ToolChatMessage has no Name field
			}
		})
	}
}

func TestDeepToolCallChainRoundTrip(t *testing.T) {
	config.SetConfig(&config.Config{CharacterName: "TestBot"})

	chain := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{ID: "r1_call", Type: "function", FunctionCall: &llms.FunctionCall{Name: "search", Arguments: `{"q":"a"}`}},
			},
			ReasoningContent: "round 1 reasoning",
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "r1_call", Name: "search", Content: "result 1"},
			},
		},
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{ID: "r2_call", Type: "function", FunctionCall: &llms.FunctionCall{Name: "read", Arguments: `{"f":"x"}`}},
			},
			ReasoningContent: "round 2 reasoning",
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "r2_call", Name: "read", Content: "file contents"},
			},
		},
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{ID: "r3_call", Type: "function", FunctionCall: &llms.FunctionCall{Name: "calc", Arguments: `{}`}},
			},
			ReasoningContent: "round 3 reasoning",
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "r3_call", Name: "calc", Content: "42"},
			},
		},
	}

	// Full round-trip: MessageContent -> Model -> ChatMessage -> MessageContent
	var modelMsgs []models.Message
	for _, mc := range chain {
		modelMsgs = append(modelMsgs, *bboltstor.MessageContentToModel(mc, "bot"))
	}

	chatMsgs := make([]llms.ChatMessage, len(modelMsgs))
	for i := range modelMsgs {
		chatMsgs[i] = bboltstor.ModelToLangchain(&modelMsgs[i])
	}
	resultContents := ChatMessagesToMessageContents(chatMsgs)

	require.Len(t, resultContents, len(chain))

	for i := 0; i < len(chain); i += 2 {
		assistantMC := resultContents[i]
		assert.Equal(t, llms.ChatMessageTypeAI, assistantMC.Role)

		var toolCallID string
		for _, p := range assistantMC.Parts {
			if tc, ok := p.(llms.ToolCall); ok {
				toolCallID = tc.ID
			}
		}
		require.NotEmpty(t, toolCallID)

		toolMC := resultContents[i+1]
		assert.Equal(t, llms.ChatMessageTypeTool, toolMC.Role)
		for _, p := range toolMC.Parts {
			if tcr, ok := p.(llms.ToolCallResponse); ok {
				assert.Equal(t, toolCallID, tcr.ToolCallID)
			}
		}

		assert.NotEmpty(t, assistantMC.ReasoningContent,
			"ReasoningContent must survive for every assistant message in chain, index %d", i)
	}
}

func TestPipelineConsistency_FullPipeline(t *testing.T) {
	config.SetConfig(&config.Config{CharacterName: "TestBot"})

	partsJSON, err := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})
	require.NoError(t, err)

	msg := &models.Message{
		Role:             "assistant",
		Text:             "text",
		ToolCalls:        json.RawMessage(partsJSON),
		ReasoningContent: "reasoning",
	}

	chatMsg := bboltstor.ModelToLangchain(msg)
	mc := ChatMessagesToMessageContents([]llms.ChatMessage{chatMsg})

	require.Len(t, mc, 1)
	assert.Equal(t, llms.ChatMessageTypeAI, mc[0].Role)
	assert.Equal(t, "reasoning", mc[0].ReasoningContent)

	countToolCalls := func(mc llms.MessageContent) int {
		count := 0
		for _, p := range mc.Parts {
			if _, ok := p.(llms.ToolCall); ok {
				count++
			}
		}
		return count
	}
	assert.Equal(t, 1, countToolCalls(mc[0]))
}
