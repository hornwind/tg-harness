package bboltstor

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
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

// MessageContentToModel converts a langchaingo MessageContent to internal Message format.
// Text parts are concatenated verbatim into the Text field (no trimming) so the stored
// message replays byte-identical to what the model saw; non-text parts (ToolCall,
// ToolCallResponse) are serialized as JSON into ToolCalls. ReasoningContent is copied directly.
func MessageContentToModel(mc llms.MessageContent, username string) *models.Message {
	var role string
	switch mc.Role {
	case llms.ChatMessageTypeHuman:
		role = "user"
	case llms.ChatMessageTypeAI:
		role = "assistant"
	case llms.ChatMessageTypeSystem:
		role = "system"
	case llms.ChatMessageTypeTool:
		role = "tool"
	case llms.ChatMessageTypeFunction:
		role = "function"
	default:
		role = string(mc.Role)
	}

	var textParts []string
	var nonTextParts []llms.ContentPart

	for _, part := range mc.Parts {
		switch p := part.(type) {
		case llms.TextContent:
			textParts = append(textParts, p.Text)
		case llms.ToolCall:
			if p.FunctionCall != nil && p.FunctionCall.Arguments != "" && !json.Valid([]byte(p.FunctionCall.Arguments)) {
				log.Warnf("Model produced invalid tool-call arguments, neutralizing to empty JSON - toolName: %s, argumentsLength: %d",
					p.FunctionCall.Name, len(p.FunctionCall.Arguments))
				fc := *p.FunctionCall
				fc.Arguments = "{}"
				p.FunctionCall = &fc
			}
			nonTextParts = append(nonTextParts, p)
		case llms.ToolCallResponse:
			nonTextParts = append(nonTextParts, p)
		default:
			log.Debugf("Skipping non-storable content part type: %T", part)
		}
	}

	msg := &models.Message{
		Role:             role,
		Text:             strings.Join(textParts, ""),
		Username:         username,
		Timestamp:        time.Now().Format(time.RFC1123Z),
		ReasoningContent: mc.ReasoningContent,
	}

	if len(nonTextParts) > 0 {
		partsJSON, err := json.Marshal(nonTextParts)
		if err != nil {
			log.Errorf("Failed to marshal tool call parts: %v", err)
		} else {
			msg.ToolCalls = json.RawMessage(partsJSON)
		}
	}

	return msg
}

// ModelToLangchain converts an internal Message to LangChainGo format
func ModelToLangchain(msg *models.Message) llms.ChatMessage {
	if msg.Text == "" && len(msg.ToolCalls) == 0 {
		log.Warnf("Converting message with empty content - role: %s", msg.Role)
	}

	if len(msg.ToolCalls) > 0 {
		return modelToLangchainWithToolCalls(msg)
	}

	return modelToLangchainTextOnly(msg)
}

func modelToLangchainTextOnly(msg *models.Message) llms.ChatMessage {
	switch msg.Role {
	case "user":
		return llms.GenericChatMessage{
			Content: utils.MessageToStringWithMeta(*msg),
			Role:    msg.Role,
			Name:    msg.Username,
		}
	case "assistant":
		return llms.AIChatMessage{
			Content:          utils.MessageToStringWithMeta(*msg),
			ReasoningContent: msg.ReasoningContent,
		}
	case "system":
		// return llms.SystemChatMessage{
		// 	Content: utils.MessageToStringWithMeta(*msg),
		// }
		return llms.GenericChatMessage{
			Role:    "system",
			Content: utils.MessageToStringWithMeta(*msg),
			Name:    msg.Username,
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
		return llms.GenericChatMessage{
			Content: utils.MessageToStringWithMeta(*msg),
			Role:    msg.Role,
			Name:    msg.Username,
		}
	}
}

func modelToLangchainWithToolCalls(msg *models.Message) llms.ChatMessage {
	parts, err := unmarshalToolCalls(msg.ToolCalls)
	if err != nil {
		log.Errorf("Failed to unmarshal ToolCalls JSON for message (role: %s), falling back to text-only: %v",
			msg.Role, err)
		return modelToLangchainTextOnly(msg)
	}

	switch msg.Role {
	case "assistant":
		var toolCalls []llms.ToolCall
		for _, part := range parts {
			if tc, ok := part.(llms.ToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}

		return llms.AIChatMessage{
			Content:          utils.MessageToStringWithMeta(*msg),
			ToolCalls:        toolCalls,
			ReasoningContent: msg.ReasoningContent,
		}

	case "tool":
		for _, part := range parts {
			if tcr, ok := part.(llms.ToolCallResponse); ok {
				return llms.ToolChatMessage{
					Content: tcr.Content,
					ID:      tcr.ToolCallID,
				}
			}
		}
		log.Warnf("Tool message has ToolCalls data but no ToolCallResponse parts, falling back to text-only")
		return modelToLangchainTextOnly(msg)

	default:
		log.Warnf("Unexpected role with ToolCalls data: %s, falling back to text-only", msg.Role)
		return modelToLangchainTextOnly(msg)
	}
}

func unmarshalToolCalls(data json.RawMessage) ([]llms.ContentPart, error) {
	wrapped := fmt.Sprintf(`{"parts":%s}`, string(data))

	var mc llms.MessageContent
	if err := json.Unmarshal([]byte(wrapped), &mc); err != nil {
		return nil, fmt.Errorf("failed to unmarshal tool calls: %w", err)
	}
	return mc.Parts, nil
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
