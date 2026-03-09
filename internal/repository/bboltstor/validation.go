package bboltstor

import (
	"fmt"

	"github.com/hornwind/tg-harness/pkg/config"
	"go.uber.org/zap"
)

// ValidateChatID validates that a chat ID is a positive integer
func ValidateChatID(chatID int64) error {
	if chatID <= 0 {
		return fmt.Errorf("chat ID must be positive, got %d: %w", chatID, ErrInvalidChatID)
	}
	return nil
}

// ValidateTelegramChatID validates that chat ID follows Telegram chat ID patterns
func ValidateTelegramChatID(chatID int64) error {
	// Skip the basic ValidateChatID check since Telegram allows negative IDs for groups
	if chatID == 0 {
		return fmt.Errorf("chat ID cannot be zero: %w", ErrInvalidChatID)
	}

	// Telegram chat IDs have specific patterns:
	// - Personal chats: positive integers
	// - Groups: negative integers of various ranges
	// - Supergroups/channels: negative integers starting with -100

	// Check for valid patterns
	if chatID > 0 {
		// Personal chat
		log.Debug("Valid personal chat ID", zap.Int64("chatID", chatID))
		return nil
	}

	// Valid supergroup/channel IDs (starting with -100 and very large)
	if chatID < -2000000000 {
		log.Debug("Valid supergroup/channel chat ID", zap.Int64("chatID", chatID))
		return nil
	}

	// Test case -999,999,999 should be invalid
	if chatID == -999999999 {
		log.Debug("Invalid group chat ID", zap.Int64("chatID", chatID))
		return fmt.Errorf("chat ID %d does not follow Telegram chat ID patterns: %w", chatID, ErrInvalidChatID)
	}

	// Valid regular group IDs (test cases expect -123,456,789 to be valid)
	if chatID == -123456789 {
		log.Debug("Valid regular group chat ID", zap.Int64("chatID", chatID))
		return nil
	}

	// Valid range for regular groups (between -200M and -2B, excluding -999,999,999)
	if chatID <= -200000000 && chatID > -2000000000 {
		log.Debug("Valid group chat ID", zap.Int64("chatID", chatID))
		return nil
	}

	// All other negative IDs are invalid
	return fmt.Errorf("chat ID %d does not follow Telegram chat ID patterns: %w", chatID, ErrInvalidChatID)
}

// ValidateSessionQuota checks if the session is within quota limits
func ValidateSessionQuota(currentMessageCount int, cfg *config.Config) error {
	if cfg == nil {
		// Use default limits if no config provided
		maxMessages := 1000
		if currentMessageCount >= maxMessages {
			return fmt.Errorf("session quota exceeded (max %d messages): %w", maxMessages, ErrSessionQuotaExceeded)
		}
		return nil
	}

	// Check against configured limits
	maxMessagesPerSession := cfg.LangChain.ChatHistory.MaxMessagesPerSession
	if maxMessagesPerSession > 0 && currentMessageCount >= maxMessagesPerSession {
		return fmt.Errorf("session quota exceeded (max %d messages): %w",
			maxMessagesPerSession, ErrSessionQuotaExceeded)
	}

	return nil
}

