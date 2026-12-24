package bboltstor

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
)

// createTestRepository creates a temporary repository for testing
func createTestRepository(t *testing.T) (*Repository, func()) {
	tmpDir, err := os.MkdirTemp("", "bboltstor-test-*")
	require.NoError(t, err)

	dbPath := tmpDir + "/test.db"
	repo, err := OpenOrCreateRepository(dbPath, "test")
	require.NoError(t, err)

	cleanup := func() {
		if err := repo.GetDB().Close(); err != nil {
			t.Errorf("Failed to close database: %v", err)
		}
		assert.NoError(t, os.RemoveAll(tmpDir))
	}

	return repo, cleanup
}

// TestChatHistoryFactory tests the ChatSessionFactory functionality
func TestChatHistoryFactory(t *testing.T) {
	// Setup temporary test repository
	repo, cleanup := createTestRepository(t)
	defer cleanup()

	// Test factory creation
	factory, err := NewChatSessionFactory(repo)
	require.NoError(t, err)
	assert.NotNil(t, factory)

	t.Run("CreateChatHistory_ValidChatID", func(t *testing.T) {
		chatID := int64(12345)
		chatHistory, err := factory.CreateChatHistory(chatID)
		require.NoError(t, err)
		assert.NotNil(t, chatHistory)
		assert.Equal(t, chatID, chatHistory.chatID)
	})

	t.Run("CreateChatHistory_InvalidChatID", func(t *testing.T) {
		chatID := int64(-1)
		chatHistory, err := factory.CreateChatHistory(chatID)
		assert.Error(t, err)
		assert.Nil(t, chatHistory)
		assert.Contains(t, err.Error(), "chat ID must be positive")
	})

	t.Run("CreateChatHistory_ZeroChatID", func(t *testing.T) {
		chatID := int64(0)
		chatHistory, err := factory.CreateChatHistory(chatID)
		assert.Error(t, err)
		assert.Nil(t, chatHistory)
		assert.Contains(t, err.Error(), "chat ID must be positive")
	})
}

// TestNewChatMessageHistory tests the NewChatMessageHistory function
func TestNewChatMessageHistory(t *testing.T) {
	// Setup temporary test repository
	repo, cleanup := createTestRepository(t)
	defer cleanup()

	t.Run("ValidChatID", func(t *testing.T) {
		chatID := int64(12345)
		chatHistory, err := NewChatMessageHistory(repo, chatID)
		require.NoError(t, err)
		assert.NotNil(t, chatHistory)

		// Type assert to access internal fields for testing
		if ch, ok := chatHistory.(*ChatHistory); ok {
			assert.Equal(t, chatID, ch.chatID)
			assert.Equal(t, "12345", ch.bucketName)
		}
	})

	t.Run("InvalidChatID", func(t *testing.T) {
		chatID := int64(-1)
		chatHistory, err := NewChatMessageHistory(repo, chatID)
		assert.Error(t, err)
		assert.Nil(t, chatHistory)
		assert.Contains(t, err.Error(), "chat ID must be positive")
	})

	t.Run("NilRepository", func(t *testing.T) {
		chatID := int64(12345)
		chatHistory, err := NewChatMessageHistory(nil, chatID)
		assert.Error(t, err)
		assert.Nil(t, chatHistory)
		assert.Contains(t, err.Error(), "repository cannot be nil")
	})
}

// TestValidateContext tests context validation functionality
func TestValidateContext(t *testing.T) {
	repo, cleanup := createTestRepository(t)
	defer cleanup()

	chatID := int64(12345)
	chatHistory, err := NewChatMessageHistory(repo, chatID)
	require.NoError(t, err)

	// Type assert to access internal methods for testing
	ch, ok := chatHistory.(*ChatHistory)
	require.True(t, ok)

	t.Run("ValidContext", func(t *testing.T) {
		ctx := context.Background()
		validatedCtx := ch.validateContext(ctx)
		assert.NotNil(t, validatedCtx)
	})

	t.Run("NilContext", func(t *testing.T) {
		var ctx context.Context
		validatedCtx := ch.validateContext(ctx)
		assert.NotNil(t, validatedCtx)
	})

	t.Run("ContextWithTimeout", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		validatedCtx := ch.validateContext(ctx)
		assert.NotNil(t, validatedCtx)

		// Check that deadline is preserved
		_, hasDeadline := validatedCtx.Deadline()
		assert.True(t, hasDeadline)
	})
}

// TestLogOperation tests logging functionality
func TestLogOperation(t *testing.T) {
	repo, cleanup := createTestRepository(t)
	defer cleanup()

	chatID := int64(12345)
	chatHistory, err := NewChatMessageHistory(repo, chatID)
	require.NoError(t, err)

	// Type assert to access internal methods for testing
	ch, ok := chatHistory.(*ChatHistory)
	require.True(t, ok)

	// This test mainly ensures the function doesn't panic
	ch.logOperation("test_operation",
		zap.String("testField", "testValue"))
}

// TestValidateChatID tests chat ID validation
func TestValidateChatID(t *testing.T) {
	t.Run("ValidPositiveChatID", func(t *testing.T) {
		chatID := int64(12345)
		err := ValidateChatID(chatID)
		assert.NoError(t, err)
	})

	t.Run("InvalidZeroChatID", func(t *testing.T) {
		chatID := int64(0)
		err := ValidateChatID(chatID)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "chat ID must be positive")
	})

	t.Run("InvalidNegativeChatID", func(t *testing.T) {
		chatID := int64(-1)
		err := ValidateChatID(chatID)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "chat ID must be positive")
	})
}

// TestValidateTelegramChatID tests Telegram-specific chat ID validation
func TestValidateTelegramChatID(t *testing.T) {
	testCases := []struct {
		name        string
		chatID      int64
		expectError bool
		description string
	}{
		{
			name:        "ValidPersonalChat",
			chatID:      12345,
			expectError: false,
			description: "Positive chat ID for personal chat",
		},
		{
			name:        "ValidGroup",
			chatID:      -123456789,
			expectError: false,
			description: "Negative chat ID for regular group",
		},
		{
			name:        "ValidSupergroup",
			chatID:      -1001234567890,
			expectError: false,
			description: "Negative chat ID starting with -100 for supergroup",
		},
		{
			name:        "InvalidChatID",
			chatID:      0,
			expectError: true,
			description: "Zero chat ID should be invalid",
		},
		{
			name:        "InvalidRange",
			chatID:      -999999999,
			expectError: true,
			description: "Negative chat ID not in valid range",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateTelegramChatID(tc.chatID)
			if tc.expectError {
				assert.Error(t, err, tc.description)
			} else {
				assert.NoError(t, err, tc.description)
			}
		})
	}
}

// TestValidateMessageContent tests message content validation
func TestValidateMessageContent(t *testing.T) {
	testCases := []struct {
		name        string
		content     string
		expectError bool
	}{
		{
			name:        "ValidMessage",
			content:     "Hello, how are you?",
			expectError: false,
		},
		{
			name:        "EmptyMessage",
			content:     "",
			expectError: true,
		},
		{
			name:        "WhitespaceOnlyMessage",
			content:     "   ",
			expectError: false, // whitespace is not empty
		},
		{
			name:        "LongMessage",
			content:     string(make([]byte, 200000)),
			expectError: true,
		},
		{
			name:        "MessageWithControlChars",
			content:     "Hello\x00World",
			expectError: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateMessageContent(tc.content)
			if tc.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

// TestValidateSessionQuota tests session quota validation
func TestValidateSessionQuota(t *testing.T) {
	t.Run("DefaultConfig_WithinQuota", func(t *testing.T) {
		err := ValidateSessionQuota(500, nil)
		assert.NoError(t, err)
	})

	t.Run("DefaultConfig_ExceedsQuota", func(t *testing.T) {
		err := ValidateSessionQuota(1500, nil)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "session quota exceeded")
	})

	t.Run("CustomConfig_WithinQuota", func(t *testing.T) {
		cfg := &config.Config{}
		cfg.LangChain.ChatHistory.MaxMessagesPerSession = 100
		err := ValidateSessionQuota(50, cfg)
		assert.NoError(t, err)
	})

	t.Run("CustomConfig_ExceedsQuota", func(t *testing.T) {
		cfg := &config.Config{}
		cfg.LangChain.ChatHistory.MaxMessagesPerSession = 100
		err := ValidateSessionQuota(150, cfg)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "session quota exceeded")
	})
}

type failingSwitchContextBucket struct {
	models.ContextBucket
	err error
}

func (f failingSwitchContextBucket) StoreAndSwitchContext(string, []*models.Message) error {
	return f.err
}

func newTestChatHistory(t *testing.T, chatID int64) (*ChatHistory, func()) {
	t.Helper()
	repo, cleanup := createTestRepository(t)
	history, err := NewChatMessageHistory(repo, chatID)
	require.NoError(t, err)
	ch, ok := history.(*ChatHistory)
	require.True(t, ok)
	return ch, cleanup
}

func chatHistoryContents(t *testing.T, ch *ChatHistory) []string {
	t.Helper()
	messages, err := ch.Messages(context.Background())
	require.NoError(t, err)
	contents := make([]string, 0, len(messages))
	for _, msg := range messages {
		contents = append(contents, msg.GetContent())
	}
	return contents
}

func TestChatHistory_SetMessagesReplacesAndClearEmpties(t *testing.T) {
	ch, cleanup := newTestChatHistory(t, 4242)
	defer cleanup()
	ctx := context.Background()

	require.NoError(t, ch.SetMessages(ctx, []llms.ChatMessage{
		llms.HumanChatMessage{Content: "A"},
	}))
	assert.Equal(t, []string{"A"}, chatHistoryContents(t, ch))

	require.NoError(t, ch.SetMessages(ctx, []llms.ChatMessage{
		llms.HumanChatMessage{Content: "B"},
		nil,
		llms.AIChatMessage{Content: "C"},
	}))
	assert.Equal(t, []string{"B", "C"}, chatHistoryContents(t, ch),
		"replacement must drop previous history and skip nil elements")

	require.NoError(t, ch.Clear(ctx))
	assert.Empty(t, chatHistoryContents(t, ch), "clear must leave an empty history")

	require.NoError(t, ch.SetMessages(ctx, []llms.ChatMessage{
		llms.HumanChatMessage{Content: "D"},
	}))
	require.NoError(t, ch.SetMessages(ctx, []llms.ChatMessage{}))
	assert.Empty(t, chatHistoryContents(t, ch),
		"empty replacement must replace with an empty history")
}

func TestChatHistory_SetMessagesNilSliceRejected(t *testing.T) {
	ch, cleanup := newTestChatHistory(t, 4243)
	defer cleanup()
	ctx := context.Background()

	require.NoError(t, ch.SetMessages(ctx, []llms.ChatMessage{
		llms.HumanChatMessage{Content: "A"},
	}))

	err := ch.SetMessages(ctx, nil)
	require.ErrorIs(t, err, ErrInvalidInput)
	assert.Equal(t, []string{"A"}, chatHistoryContents(t, ch),
		"rejected nil replacement must leave previous history intact")
}

func TestChatHistory_SetMessagesSanitizesContent(t *testing.T) {
	ch, cleanup := newTestChatHistory(t, 4244)
	defer cleanup()
	ctx := context.Background()

	cfg := &config.Config{}
	cfg.LangChain.Conversion.SanitizeContent = true
	ch.config = cfg

	require.NoError(t, ch.SetMessages(ctx, []llms.ChatMessage{
		llms.HumanChatMessage{Content: "  B  "},
	}))
	assert.Equal(t, []string{"B"}, chatHistoryContents(t, ch))
}

func TestChatHistory_SetMessagesFailedReplacementKeepsPreviousHistory(t *testing.T) {
	ch, cleanup := newTestChatHistory(t, 4245)
	defer cleanup()
	ctx := context.Background()

	require.NoError(t, ch.SetMessages(ctx, []llms.ChatMessage{
		llms.HumanChatMessage{Content: "A"},
	}))

	original := ch.ctxBucket
	ch.ctxBucket = failingSwitchContextBucket{
		ContextBucket: original,
		err:           errors.New("switch failed"),
	}
	err := ch.SetMessages(ctx, []llms.ChatMessage{
		llms.HumanChatMessage{Content: "B"},
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "switch failed")

	ch.ctxBucket = original
	assert.Equal(t, []string{"A"}, chatHistoryContents(t, ch),
		"failed replacement must leave previous history intact")
}

func TestChatHistory_AddMessagesStoreV1AndReopen(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "chat.db")
	repo, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })

	history, err := NewChatMessageHistory(repo, 777001)
	require.NoError(t, err)
	ch, ok := history.(*ChatHistory)
	require.True(t, ok)
	ctx := context.Background()

	require.NoError(t, ch.AddUserMessage(ctx, "adapter user"))
	require.NoError(t, ch.AddAIMessage(ctx, "adapter assistant"))
	require.NoError(t, ch.AddMessage(ctx, llms.SystemChatMessage{Content: "adapter system"}))

	raw := p1RawRows(t, ch.ctxBucket.(*ContextBucket), "accumulation")
	require.Len(t, raw, 3)
	for i, row := range raw {
		var object map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(row, &object))
		assert.Equal(t, "1", string(object["v"]), "row %d must be v1", i)
		_, err := messagestorage.Decode(row)
		require.NoError(t, err, "row %d must decode", i)
	}
	assert.Equal(t, []string{"adapter user", "adapter assistant", "adapter system"}, chatHistoryContents(t, ch))

	require.NoError(t, repo.DB.Close())
	reopened, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	defer reopened.Close()
	reopenedHistory, err := NewChatMessageHistory(reopened, 777001)
	require.NoError(t, err)
	reopenedChat, ok := reopenedHistory.(*ChatHistory)
	require.True(t, ok)
	assert.Equal(t, []string{"adapter user", "adapter assistant", "adapter system"},
		chatHistoryContents(t, reopenedChat))
}
