package bboltstor

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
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
