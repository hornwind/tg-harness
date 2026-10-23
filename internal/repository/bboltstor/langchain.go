package bboltstor

import (
	"context"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/schema"
	"go.uber.org/zap"
)

// ChatHistory implements LangChainGo's ChatMessageHistory interface
// using the existing bboltstor storage system
type ChatHistory struct {
	repo       models.Repository    // Existing repository interface
	chatID     int64                // Unique chat session identifier
	bucketName string               // BoltDB bucket name (direct chatID as string)
	ctxBucket  models.ContextBucket // Active context bucket reference
	config     *config.Config       // Configuration for validation and limits
}

// NewChatMessageHistory creates a new ChatHistory instance for the given chat ID
func NewChatMessageHistory(repo models.Repository, chatID int64) (schema.ChatMessageHistory, error) {
	if repo == nil {
		return nil, fmt.Errorf("repository cannot be nil")
	}
	if chatID <= 0 {
		return nil, fmt.Errorf("chat ID must be positive, got %d", chatID)
	}

	// Use direct chatID as bucket name (no chat_ prefix)
	bucketName := fmt.Sprintf("%d", chatID)

	// Initialize the chat session if it doesn't exist
	if err := repo.InitContextBucket(bucketName); err != nil {
		return nil, fmt.Errorf("failed to initialize chat bucket for ID %d: %w", chatID, err)
	}

	// Get the context bucket
	ctxBucket, err := repo.GetCtxBucket(bucketName)
	if err != nil {
		return nil, fmt.Errorf("failed to get context bucket for chat %d: %w", chatID, err)
	}

	return &ChatHistory{
		repo:       repo,
		chatID:     chatID,
		bucketName: bucketName,
		ctxBucket:  ctxBucket,
		config:     config.GetConfig(), // Get global config
	}, nil
}

// validateContext validates that the context is not nil and sets default timeout if needed
func (ch *ChatHistory) validateContext(ctx context.Context) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}

	// Set default timeout if no deadline is set
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, 30*time.Second)
		cancel() // Cancel is deferred to the caller's context
	}

	return ctx
}

// logOperation logs chat history operations with structured context
func (ch *ChatHistory) logOperation(operation string, fields ...zap.Field) {
	operationLog := log.With(
		zap.Int64("chatID", ch.chatID),
		zap.String("bucketName", ch.bucketName),
		zap.String("operation", operation),
	)
	for _, field := range fields {
		operationLog = operationLog.With(field)
	}
	operationLog.Info("Chat history operation")
}

// ChatSessionFactory is a factory for creating ChatHistory instances
type ChatSessionFactory struct {
	repo models.Repository
}

// NewChatSessionFactory creates a new ChatSessionFactory
func NewChatSessionFactory(repo models.Repository) (*ChatSessionFactory, error) {
	if repo == nil {
		return nil, fmt.Errorf("repository cannot be nil")
	}
	return &ChatSessionFactory{
		repo: repo,
	}, nil
}

// CreateChatHistory creates a new ChatHistory for the given chat ID
func (csf *ChatSessionFactory) CreateChatHistory(chatID int64) (*ChatHistory, error) {
	if chatID <= 0 {
		return nil, fmt.Errorf("chat ID must be positive, got %d", chatID)
	}

	chatHistory, err := NewChatMessageHistory(csf.repo, chatID)
	if err != nil {
		return nil, fmt.Errorf("failed to create chat history: %w", err)
	}

	// Type assert to return concrete type
	if ch, ok := chatHistory.(*ChatHistory); ok {
		return ch, nil
	}

	return nil, fmt.Errorf("failed to cast chat history to concrete type")
}

// GetExistingChatHistory gets an existing ChatHistory for the given chat ID
// Returns error if the chat session doesn't exist
func (csf *ChatSessionFactory) GetExistingChatHistory(chatID int64) (*ChatHistory, error) {
	if chatID <= 0 {
		return nil, fmt.Errorf("chat ID must be positive, got %d", chatID)
	}

	// Check if bucket exists
	bucketName := fmt.Sprintf("%d", chatID)
	ctxBucket, err := csf.repo.GetCtxBucket(bucketName)
	if err != nil {
		return nil, fmt.Errorf("chat session %d does not exist: %w", chatID, err)
	}

	return &ChatHistory{
		repo:       csf.repo,
		chatID:     chatID,
		bucketName: bucketName,
		ctxBucket:  ctxBucket,
		config:     config.GetConfig(), // Get global config
	}, nil
}

// enforceSessionQuota checks if adding a message would exceed session limits
func (ch *ChatHistory) enforceSessionQuota(_ context.Context) error {
	if ch.config == nil {
		// No quota enforcement if no config
		return nil
	}

	// Get current message count
	messages, err := ch.ctxBucket.GetCurrentContext("accumulation")
	if err != nil {
		return fmt.Errorf("failed to get current message count for quota check: %w", err)
	}

	// Check against configured limit
	maxMessages := ch.config.LangChain.ChatHistory.MaxMessagesPerSession
	if maxMessages > 0 && len(messages) >= maxMessages {
		return fmt.Errorf("session quota exceeded (max %d messages, current %d): %w",
			maxMessages, len(messages), ErrSessionQuotaExceeded)
	}

	return nil
}

// validateMessageSize checks if message content exceeds size limits
//
//lint:ignore U1000 This function is part of the API and may be used in the future
func (ch *ChatHistory) validateMessageSize(content string) error {
	if ch.config == nil {
		// No size validation if no config
		return nil
	}

	// Check against configured limits
	maxMessages := ch.config.LangChain.ChatHistory.MaxMessagesPerSession
	if maxMessages > 0 && len(content) > maxMessages {
		return fmt.Errorf("message content exceeds maximum size of %d characters: %w",
			maxMessages, ErrMaxMessagesExceeded)
	}

	// Additional size validation
	return ValidateMessageSize(content, ch.config)
}

// getSessionQuotaInfo returns current session quota information for logging
func (ch *ChatHistory) getSessionQuotaInfo() zap.Field {
	if ch.config == nil {
		return zap.String("sessionQuota", "no_config")
	}

	maxMessages := ch.config.LangChain.ChatHistory.MaxMessagesPerSession
	if maxMessages <= 0 {
		return zap.String("sessionQuota", "unlimited")
	}

	// Get current message count
	messages, err := ch.ctxBucket.GetCurrentContext("accumulation")
	if err != nil {
		return zap.String("sessionQuota", "error_counting")
	}

	return zap.Int("sessionQuota", len(messages))
}

// setConfig updates the configuration for this ChatHistory instance
func (ch *ChatHistory) setConfig(cfg *config.Config) { //nolint:U1000 // This function is part of the API and may be used in the future
	ch.config = cfg
}

// getConfig returns the current configuration
func (ch *ChatHistory) getConfig() *config.Config { //nolint:U1000 // This function is part of the API and may be used in the future
	return ch.config
}

// ============================================================================
// LangChainGo ChatMessageHistory Interface Implementation
// ============================================================================

// AddMessage adds a message to the chat history
func (ch *ChatHistory) AddMessage(ctx context.Context, message llms.ChatMessage) error {
	// Validate context
	ctx = ch.validateContext(ctx)

	// Log operation start
	ch.logOperation("AddMessage_start",
		zap.String("messageType", string(message.GetType())),
		zap.Int("contentLength", len(message.GetContent())))

	// Validate input
	if message == nil {
		err := fmt.Errorf("message cannot be nil: %w", ErrInvalidInput)
		ch.logOperation("AddMessage_error", zap.Error(err))
		return err
	}

	// Validate message content
	content := message.GetContent()
	if ch.config != nil && ch.config.LangChain.Conversion.SanitizeContent {
		content = SanitizeMessageContent(content)
	}

	if err := ValidateMessageContent(content); err != nil {
		ch.logOperation("AddMessage_error", zap.Error(err))
		return fmt.Errorf("invalid message content: %w", err)
	}

	// Check session quota
	if err := ch.enforceSessionQuota(ctx); err != nil {
		ch.logOperation("AddMessage_error", zap.Error(err))
		return err
	}

	// Convert LangChainGo message to internal format
	internalMessage := LangchainToModel(message, ch.chatID)
	if internalMessage == nil {
		err := fmt.Errorf("failed to convert message: %w", ErrConversionFailed)
		ch.logOperation("AddMessage_error", zap.Error(err))
		return err
	}

	// Apply sanitized content
	internalMessage.Text = content

	// Store the message using ContextBucket
	messages := []models.Message{*internalMessage}
	err := ch.ctxBucket.StoreMessages("accumulation", messages)
	if err != nil {
		ch.logOperation("AddMessage_error",
			zap.Error(err),
			zap.String("internalError", err.Error()))
		return fmt.Errorf("failed to store message: %w", err)
	}

	// Log successful operation
	ch.logOperation("AddMessage_success",
		zap.String("messageType", string(message.GetType())),
		zap.String("messageID", fmt.Sprintf("%d", internalMessage.ID)),
		ch.getSessionQuotaInfo())

	return nil
}

// Messages retrieves all messages from the chat history
func (ch *ChatHistory) Messages(ctx context.Context) ([]llms.ChatMessage, error) {
	// Validate context
	ctx = ch.validateContext(ctx)

	// Log operation start
	ch.logOperation("Messages_start")

	// Retrieve messages from current context
	internalMessages, err := ch.ctxBucket.GetCurrentContext("accumulation")
	if err != nil {
		ch.logOperation("Messages_error", zap.Error(err))
		return nil, fmt.Errorf("failed to retrieve messages: %w", err)
	}

	// Convert internal messages to LangChainGo format
	langchainMessages := ModelToLangchainBatch(internalMessages)
	if langchainMessages == nil {
		// Return empty slice instead of nil for consistency
		langchainMessages = []llms.ChatMessage{}
	}

	// Log successful operation
	ch.logOperation("Messages_success",
		zap.Int("messageCount", len(langchainMessages)),
		ch.getSessionQuotaInfo())

	return langchainMessages, nil
}

// AddUserMessage adds a user message to the chat history
func (ch *ChatHistory) AddUserMessage(ctx context.Context, message string) error {
	// Validate context
	ctx = ch.validateContext(ctx) //nolint:SA4019 // Assignment is intentional for context validation

	// Log operation start
	ch.logOperation("AddUserMessage_start", zap.Int("contentLength", len(message)))

	// Validate input
	if message == "" {
		err := fmt.Errorf("user message cannot be empty: %w", ErrInvalidInput)
		ch.logOperation("AddUserMessage_error", zap.Error(err))
		return err
	}

	// Create HumanChatMessage
	userMessage := llms.HumanChatMessage{Content: message}

	// Use AddMessage to store the message
	err := ch.AddMessage(ctx, userMessage)
	if err != nil {
		ch.logOperation("AddUserMessage_error", zap.Error(err))
		return fmt.Errorf("failed to add user message: %w", err)
	}

	// Log successful operation
	ch.logOperation("AddUserMessage_success")
	return nil
}

// AddAIMessage adds an AI message to the chat history
func (ch *ChatHistory) AddAIMessage(ctx context.Context, message string) error {
	// Validate context
	ctx = ch.validateContext(ctx)

	// Log operation start
	ch.logOperation("AddAIMessage_start", zap.Int("contentLength", len(message)))

	// Validate input
	if message == "" {
		err := fmt.Errorf("AI message cannot be empty: %w", ErrInvalidInput)
		ch.logOperation("AddAIMessage_error", zap.Error(err))
		return err
	}

	// Create AIChatMessage
	aiMessage := llms.AIChatMessage{Content: message}

	// Use AddMessage to store the message
	err := ch.AddMessage(ctx, aiMessage)
	if err != nil {
		ch.logOperation("AddAIMessage_error", zap.Error(err))
		return fmt.Errorf("failed to add AI message: %w", err)
	}

	// Log successful operation
	ch.logOperation("AddAIMessage_success")
	return nil
}

// Clear removes all messages from the chat history
func (ch *ChatHistory) Clear(ctx context.Context) error {
	// Validate context
	ctx = ch.validateContext(ctx)

	// Log operation start
	ch.logOperation("Clear_start")

	// Clear the current context bucket
	err := ch.ctxBucket.StoreMessages("accumulation", []models.Message{})
	if err != nil {
		ch.logOperation("Clear_error", zap.Error(err))
		return fmt.Errorf("failed to clear chat history: %w", err)
	}

	// Log successful operation
	ch.logOperation("Clear_success")
	return nil
}

// SetMessages replaces all messages in the chat history with the provided messages
func (ch *ChatHistory) SetMessages(ctx context.Context, messages []llms.ChatMessage) error {
	// Validate context
	ctx = ch.validateContext(ctx) //nolint:SA4019 // Assignment is intentional for context validation

	// Log operation start
	ch.logOperation("SetMessages_start", zap.Int("messageCount", len(messages)))

	// Validate input
	if messages == nil {
		err := fmt.Errorf("messages slice cannot be nil: %w", ErrInvalidInput)
		ch.logOperation("SetMessages_error", zap.Error(err))
		return err
	}

	// First clear existing messages
	if err := ch.Clear(ctx); err != nil {
		ch.logOperation("SetMessages_error", zap.Error(err))
		return fmt.Errorf("failed to clear existing messages: %w", err)
	}

	// Convert and add all new messages
	internalMessages := make([]models.Message, 0, len(messages))
	for i, msg := range messages {
		if msg == nil {
			ch.logOperation("SetMessages_warning",
				zap.String("warning", "skipping nil message"),
				zap.Int("index", i))
			continue
		}

		// Convert LangChainGo message to internal format
		internalMsg := LangchainToModel(msg, ch.chatID)
		if internalMsg == nil {
			err := fmt.Errorf("failed to convert message at index %d: %w", i, ErrConversionFailed)
			ch.logOperation("SetMessages_error", zap.Error(err), zap.Int("index", i))
			return err
		}

		// Apply content sanitization if configured
		content := msg.GetContent()
		if ch.config != nil && ch.config.LangChain.Conversion.SanitizeContent {
			content = SanitizeMessageContent(content)
		}
		internalMsg.Text = content

		internalMessages = append(internalMessages, *internalMsg)
	}

	// Store all messages at once
	if len(internalMessages) > 0 {
		err := ch.ctxBucket.StoreMessages("accumulation", internalMessages)
		if err != nil {
			ch.logOperation("SetMessages_error", zap.Error(err))
			return fmt.Errorf("failed to store messages: %w", err)
		}
	}

	// Log successful operation
	ch.logOperation("SetMessages_success",
		zap.Int("storedCount", len(internalMessages)),
		ch.getSessionQuotaInfo())

	return nil
}
