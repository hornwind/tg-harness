package config

import (
	"fmt"
	"time"
)

// GetLangChainConfig returns the LangChainGo configuration
func (c *Config) GetLangChainConfig() *LangChainConfig {
	return &c.LangChain
}

// GetChatHistoryConfig returns the chat history configuration
func (c *Config) GetChatHistoryConfig() *ChatHistoryConfig {
	return &c.LangChain.ChatHistory
}

// GetMemoryConfig returns the memory management configuration
func (c *Config) GetMemoryConfig() *MemoryConfig {
	return &c.LangChain.Memory
}

// GetConversionConfig returns the message conversion configuration
func (c *Config) GetConversionConfig() *ConversionConfig {
	return &c.LangChain.Conversion
}

// GetMaxMessagesPerSession returns the maximum messages per session
func (c *Config) GetMaxMessagesPerSession() int {
	return c.LangChain.ChatHistory.MaxMessagesPerSession
}

// GetMaxConcurrentSessions returns the maximum concurrent sessions
func (c *Config) GetMaxConcurrentSessions() int {
	return c.LangChain.ChatHistory.MaxConcurrentSessions
}

// GetOperationTimeout returns the operation timeout duration
func (c *Config) GetOperationTimeout() time.Duration {
	timeoutStr := c.LangChain.ChatHistory.OperationTimeout
	timeout, err := time.ParseDuration(timeoutStr)
	if err != nil {
		// Fallback to default 30 seconds if parsing fails
		return 30 * time.Second
	}
	return timeout
}

// GetConversationBufferMaxTokens returns the maximum tokens for conversation buffer
func (c *Config) GetConversationBufferMaxTokens() int {
	return c.LangChain.Memory.ConversationBuffer.MaxTokenLimit
}

// GetSummaryBufferMaxTokens returns the maximum tokens for summary buffer
func (c *Config) GetSummaryBufferMaxTokens() int {
	return c.LangChain.Memory.ConversationBuffer.SummaryBuffer.MaxTokenLimit
}

// ShouldPreserveUnknownTypes returns whether to preserve unknown message types
func (c *Config) ShouldPreserveUnknownTypes() bool {
	return c.LangChain.Conversion.PreserveUnknownTypes
}

// ShouldLogUnsupportedTypes returns whether to log unsupported message types
func (c *Config) ShouldLogUnsupportedTypes() bool {
	return c.LangChain.Conversion.LogUnsupportedTypes
}

// ShouldSanitizeContent returns whether to sanitize message content
func (c *Config) ShouldSanitizeContent() bool {
	return c.LangChain.Conversion.SanitizeContent
}

// ValidateLangChainConfig validates the LangChainGo configuration
func (c *Config) ValidateLangChainConfig() error {
	// Validate chat history settings
	if c.LangChain.ChatHistory.MaxMessagesPerSession <= 0 {
		return fmt.Errorf("max_messages_per_session must be positive, got %d", c.LangChain.ChatHistory.MaxMessagesPerSession)
	}

	if c.LangChain.ChatHistory.MaxConcurrentSessions <= 0 {
		return fmt.Errorf("max_concurrent_sessions must be positive, got %d", c.LangChain.ChatHistory.MaxConcurrentSessions)
	}

	// Validate operation timeout
	_, err := time.ParseDuration(c.LangChain.ChatHistory.OperationTimeout)
	if err != nil {
		return fmt.Errorf("invalid operation timeout format: %w", err)
	}

	// Validate memory settings
	if c.LangChain.Memory.ConversationBuffer.MaxTokenLimit <= 0 {
		return fmt.Errorf("conversation_buffer.max_token_limit must be positive, got %d", c.LangChain.Memory.ConversationBuffer.MaxTokenLimit)
	}

	if c.LangChain.Memory.ConversationBuffer.SummaryBuffer.MaxTokenLimit <= 0 {
		return fmt.Errorf("conversation_buffer.summary_buffer.max_token_limit must be positive, got %d", c.LangChain.Memory.ConversationBuffer.SummaryBuffer.MaxTokenLimit)
	}

	return nil
}

// SetLangChainConfig updates the LangChainGo configuration
func (c *Config) SetLangChainConfig(config LangChainConfig) {
	c.LangChain = config
}

// SetMaxMessagesPerSession updates the maximum messages per session
func (c *Config) SetMaxMessagesPerSession(maxMessages int) error {
	if maxMessages <= 0 {
		return fmt.Errorf("max_messages_per_session must be positive, got %d", maxMessages)
	}
	c.LangChain.ChatHistory.MaxMessagesPerSession = maxMessages
	return nil
}

// SetMaxConcurrentSessions updates the maximum concurrent sessions
func (c *Config) SetMaxConcurrentSessions(maxSessions int) error {
	if maxSessions <= 0 {
		return fmt.Errorf("max_concurrent_sessions must be positive, got %d", maxSessions)
	}
	c.LangChain.ChatHistory.MaxConcurrentSessions = maxSessions
	return nil
}

// SetOperationTimeout updates the operation timeout
func (c *Config) SetOperationTimeout(timeout string) error {
	// Validate the timeout format
	_, err := time.ParseDuration(timeout)
	if err != nil {
		return fmt.Errorf("invalid operation timeout format: %w", err)
	}
	c.LangChain.ChatHistory.OperationTimeout = timeout
	return nil
}
