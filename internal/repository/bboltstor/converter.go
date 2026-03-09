package bboltstor

import (
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/tmc/langchaingo/llms"
)

// LangchainToModel converts a LangChainGo message to internal Message format
func LangchainToModel(msg llms.ChatMessage, chatID int64) *models.Message {
	if msg == nil {
		log.Error("Cannot convert nil LangChainGo message")
		return nil
	}

	msgType := msg.GetType()

	// Map LangChainGo message types to internal roles
	var role string
	switch msgType {
	case llms.ChatMessageTypeHuman:
		role = "user"
	case llms.ChatMessageTypeAI:
		role = "assistant"
	case llms.ChatMessageTypeSystem:
		role = "system"
	case llms.ChatMessageTypeTool:
		role = "tool"
	default:
		// For unknown types, preserve as system role but log the type
		log.Errorf("Unknown LangChainGo message type - type: %s, content: %s",
			string(msgType), msg.GetContent())
		role = "system"
	}

	// Create internal message with content and role
	message := &models.Message{
		Role: role,
		Text: msg.GetContent(),
		// Preserve existing field structure
		Username:     "", // Will be filled by calling code if needed
		Instructions: "", // Can be used for metadata in future extensions
		RelatedMsg:   "", // Can be used for threading in future extensions
	}

	// Handle GenericChatMessage with custom role
	if genericMsg, ok := msg.(llms.GenericChatMessage); ok {
		if genericMsg.Role != "" {
			message.Role = genericMsg.Role
		}
		if genericMsg.Name != "" {
			message.Username = genericMsg.Name
		}
	}

	log.Debugf("Converted LangChainGo to internal message - fromType: %s, toRole: %s, content: %s",
		string(msgType), message.Role, message.Text)

	return message
}

// ModelToLangchain converts an internal Message to LangChainGo format
func ModelToLangchain(msg *models.Message) llms.ChatMessage {

	// Handle empty message gracefully
	if msg.Text == "" {
		log.Warnf("Converting message with empty content - role: %s", msg.Role)
	}

	// Map internal roles to LangChainGo message types
	switch msg.Role {
	case "user":
		return llms.GenericChatMessage{
			Content: utils.MessageToStringWithMeta(*msg),
			Role:    msg.Role,
			Name:    msg.Username,
		}
	case "assistant":
		return llms.AIChatMessage{
			Content: utils.MessageToStringWithMeta(*msg),
		}
	case "system":
		return llms.SystemChatMessage{
			Content: utils.MessageToStringWithMeta(*msg),
		}
	case "tool":
		return llms.ToolChatMessage{
			Content: utils.MessageToStringWithMeta(*msg),
		}
	case "function":
		return llms.FunctionChatMessage{
			Content: utils.MessageToStringWithMeta(*msg),
		}
	default:
		log.Infof("Converting custom role to GenericChatMessage - role: %s, username: %s",
			msg.Role, msg.Username)
		// For custom/unknown roles, use GenericChatMessage
		return llms.GenericChatMessage{
			Content: utils.MessageToStringWithMeta(*msg),
			Role:    msg.Role,
			Name:    msg.Username,
		}
	}

	// log.Debugf("Converted internal message to LangChainGo - fromRole: %s, toType: %s",
	// 	msg.Role, string(langchainMsg.GetType()))
}

// ModelToLangchainBatch converts multiple internal messages to LangChainGo format
func ModelToLangchainBatch(messages []*models.Message) []llms.ChatMessage {
	if messages == nil {
		log.Error("Cannot convert nil message slice")
		return nil
	}

	langchainMessages := make([]llms.ChatMessage, 0, len(messages))

	for _, msg := range messages {
		// if msg == nil {
		// 	log.Warnf("Skipping nil message in batch conversion - index: %d", i)
		// 	continue
		// }

		langchainMsg := ModelToLangchain(msg)
		if langchainMsg != nil {
			langchainMessages = append(langchainMessages, langchainMsg)
		}
	}

	log.Debugf("Batch converted internal messages to LangChainGo - inputCount: %d, outputCount: %d",
		len(messages), len(langchainMessages))

	return langchainMessages
}

// SanitizeMessageContent sanitizes message content before storage
func SanitizeMessageContent(content string) string {
	if content == "" {
		return ""
	}

	// Remove excessive whitespace
	content = strings.TrimSpace(content)

	// Replace multiple consecutive newlines with single newline
	for strings.Contains(content, "\n\n\n") {
		content = strings.ReplaceAll(content, "\n\n\n", "\n\n")
	}

	// Truncate extremely long messages to prevent storage issues
	const maxMessageLength = 50000
	if len(content) > maxMessageLength {
		log.Warnf("Truncating extremely long message - originalLength: %d, maxLength: %d",
			len(content), maxMessageLength)
		content = content[:maxMessageLength] + "... [truncated]"
	}

	return content
}

// ValidateMessageSize validates message size against configuration limits
func ValidateMessageSize(content string, cfg *config.Config) error {
	if cfg == nil {
		// Use default limits if no config provided
		maxSize := 50000
		if len(content) > maxSize {
			return fmt.Errorf("message content exceeds maximum size of %d characters: %w", maxSize, ErrMaxMessagesExceeded)
		}
		return nil
	}

	// Check against configured limits
	maxMessagesPerSession := cfg.LangChain.ChatHistory.MaxMessagesPerSession
	if maxMessagesPerSession > 0 && len(content) > maxMessagesPerSession {
		return fmt.Errorf("message content exceeds configured maximum size of %d characters: %w",
			maxMessagesPerSession, ErrMaxMessagesExceeded)
	}

	return nil
}

// ValidateMessageContent validates message content before processing
func ValidateMessageContent(content string) error {
	if content == "" {
		return ErrEmptyMessage
	}

	// Check for content that might cause issues
	if strings.Contains(content, "\x00") {
		return fmt.Errorf("message contains null bytes")
	}

	// Additional validation can be added here
	return nil
}
