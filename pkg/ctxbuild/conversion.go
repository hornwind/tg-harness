package ctxbuild

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/tmc/langchaingo/llms"
)

// ModelToChatMessage converts a single internal [*models.Message] to the
// corresponding [llms.ChatMessage]. The characterName parameter drives D8
// username-tag suppression in the rendered text. Returns nil for a nil input.
// ToolCall/ToolCallResponse pairing and ReasoningContent are preserved.
func ModelToChatMessage(msg *models.Message, characterName string) llms.ChatMessage {
	if msg == nil {
		return nil
	}

	if len(msg.ToolCalls) > 0 {
		return modelToChatMessageWithToolCalls(msg, characterName)
	}
	return modelToChatMessageTextOnly(msg, characterName)
}

// ModelToChatMessageBatch converts a slice of internal messages to ChatMessages.
// Returns nil for a nil or empty input.
func ModelToChatMessageBatch(messages []*models.Message, characterName string) []llms.ChatMessage {
	if len(messages) == 0 {
		return nil
	}
	out := make([]llms.ChatMessage, 0, len(messages))
	for _, m := range messages {
		cm := ModelToChatMessage(m, characterName)
		if cm != nil {
			out = append(out, cm)
		}
	}
	return out
}

// ChatMessageToMessageContent converts a single [llms.ChatMessage] to the
// [llms.MessageContent] form the LLM API expects. ToolCall pairing and
// ReasoningContent are preserved.
func ChatMessageToMessageContent(msg llms.ChatMessage) llms.MessageContent {
	if msg == nil {
		return llms.MessageContent{}
	}

	msgType := msg.GetType()

	// AI messages with tool calls: Parts = [TextContent?, ...ToolCalls].
	if aiMsg, ok := msg.(llms.AIChatMessage); ok && len(aiMsg.ToolCalls) > 0 {
		parts := make([]llms.ContentPart, 0, len(aiMsg.ToolCalls)+1)
		if aiMsg.Content != "" {
			parts = append(parts, llms.TextPart(aiMsg.Content))
		}
		for _, tc := range aiMsg.ToolCalls {
			parts = append(parts, tc)
		}
		mc := llms.MessageContent{Role: msgType, Parts: parts}
		if aiMsg.ReasoningContent != "" {
			mc.ReasoningContent = aiMsg.ReasoningContent
		}
		return mc
	}

	// AI messages without tool calls (may still carry ReasoningContent).
	if aiMsg, ok := msg.(llms.AIChatMessage); ok {
		mc := llms.MessageContent{
			Role:  msgType,
			Parts: []llms.ContentPart{llms.TextPart(aiMsg.Content)},
		}
		if aiMsg.ReasoningContent != "" {
			mc.ReasoningContent = aiMsg.ReasoningContent
		}
		return mc
	}

	// Tool messages: Parts = [ToolCallResponse{ToolCallID, Content}].
	if toolMsg, ok := msg.(llms.ToolChatMessage); ok {
		mc := llms.MessageContent{
			Role: msgType,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{
					ToolCallID: toolMsg.ID,
					Content:    toolMsg.Content,
				},
			},
		}
		return mc
	}

	// Function messages: Parts = [ToolCallResponse{randomHex8, content}].
	if msgType == llms.ChatMessageTypeFunction {
		mc := llms.MessageContent{
			Role: msgType,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{
					ToolCallID: randomHexID(8),
					Content:    msg.GetContent(),
				},
			},
		}
		return mc
	}

	// Default: text-only.
	return llms.MessageContent{
		Role:  msgType,
		Parts: []llms.ContentPart{llms.TextPart(msg.GetContent())},
	}
}

// ChatMessagesToMessageContents converts a slice of ChatMessages to MessageContents.
// Returns nil for a nil or empty input.
func ChatMessagesToMessageContents(messages []llms.ChatMessage) []llms.MessageContent {
	if len(messages) == 0 {
		return nil
	}
	out := make([]llms.MessageContent, 0, len(messages))
	for _, m := range messages {
		if m == nil {
			continue
		}
		out = append(out, ChatMessageToMessageContent(m))
	}
	return out
}

// MessageContentToModel converts a [llms.MessageContent] back to the internal
// [*models.Message]. Text parts are joined into Text; ToolCall and
// ToolCallResponse parts are serialized as JSON into ToolCalls. ReasoningContent
// is copied directly. Invalid JSON tool-call arguments are sanitized to "{}"
// (defends against malformed DeepSeek output). The username parameter is stored
// as-is.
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
			sanitizeToolCallArgs(&p)
			nonTextParts = append(nonTextParts, p)
		case llms.ToolCallResponse:
			nonTextParts = append(nonTextParts, p)
		}
	}

	msg := &models.Message{
		Role:             role,
		Text:             strings.TrimSpace(strings.Join(textParts, "")),
		Username:         username,
		Timestamp:        time.Now().Format(time.RFC1123Z),
		ReasoningContent: mc.ReasoningContent,
	}

	if len(nonTextParts) > 0 {
		partsJSON, err := json.Marshal(nonTextParts)
		if err != nil {
			// Self-contained error: actionable for callers and LLM agents.
			msg.Text = fmt.Sprintf("%s [internal error: failed to serialize tool-call parts: %s]", msg.Text, err)
		} else {
			msg.ToolCalls = json.RawMessage(partsJSON)
		}
	}

	return msg
}

// --- internal helpers ---

// modelToChatMessageTextOnly handles messages without ToolCalls data.
func modelToChatMessageTextOnly(msg *models.Message, characterName string) llms.ChatMessage {
	text := messageToText(*msg, characterName)
	switch msg.Role {
	case "user":
		return llms.GenericChatMessage{Content: text, Role: msg.Role, Name: msg.Username}
	case "system":
		return llms.GenericChatMessage{Content: text, Role: msg.Role, Name: msg.Username}
	case "assistant":
		return llms.AIChatMessage{Content: text, ReasoningContent: msg.ReasoningContent}
	case "tool":
		return llms.ToolChatMessage{Content: text}
	case "function":
		return llms.FunctionChatMessage{Content: text}
	default:
		return llms.GenericChatMessage{Content: text, Role: msg.Role, Name: msg.Username}
	}
}

// modelToChatMessageWithToolCalls handles messages carrying ToolCalls JSON.
func modelToChatMessageWithToolCalls(msg *models.Message, characterName string) llms.ChatMessage {
	parts, err := unmarshalToolCalls(msg.ToolCalls)
	if err != nil {
		// Fall back to text-only on corrupted ToolCalls data.
		return modelToChatMessageTextOnly(msg, characterName)
	}
	text := messageToText(*msg, characterName)

	switch msg.Role {
	case "assistant":
		var toolCalls []llms.ToolCall
		for _, part := range parts {
			if tc, ok := part.(llms.ToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}
		return llms.AIChatMessage{
			Content:          text,
			ToolCalls:        toolCalls,
			ReasoningContent: msg.ReasoningContent,
		}

	case "tool":
		for _, part := range parts {
			if tcr, ok := part.(llms.ToolCallResponse); ok {
				return llms.ToolChatMessage{Content: tcr.Content, ID: tcr.ToolCallID}
			}
		}
		return modelToChatMessageTextOnly(msg, characterName)

	default:
		return modelToChatMessageTextOnly(msg, characterName)
	}
}

// unmarshalToolCalls wraps the raw JSON in a MessageContent envelope to extract
// ContentPart slices. Returns an actionable, self-contained error on failure.
func unmarshalToolCalls(data json.RawMessage) ([]llms.ContentPart, error) {
	wrapped := fmt.Sprintf(`{"parts":%s}`, string(data))
	var mc llms.MessageContent
	if err := json.Unmarshal([]byte(wrapped), &mc); err != nil {
		return nil, fmt.Errorf(
			"failed to unmarshal tool-call data: the stored JSON is corrupted. The message will fall back to text-only. Cause: %s",
			err,
		)
	}
	return mc.Parts, nil
}

// sanitizeToolCallArgs neutralizes invalid JSON arguments on a ToolCall in
// place. If Arguments is non-empty but not valid JSON, it is replaced with "{}".
func sanitizeToolCallArgs(tc *llms.ToolCall) {
	if tc.FunctionCall == nil {
		return
	}
	args := tc.FunctionCall.Arguments
	if args == "" {
		return
	}
	if !json.Valid([]byte(args)) {
		fc := *tc.FunctionCall
		fc.Arguments = "{}"
		tc.FunctionCall = &fc
	}
}

// messageToText renders a Message to its text representation, suppressing the
// <username> tag when Username == characterName (D8). This replaces
// pkg/utils.MessageToStringWithMeta, which the module cannot import (it depends
// on pkg/config). The format mirrors MessageToStringWithMeta exactly for the
// non-suppressing case.
func messageToText(msg models.Message, characterName string) string {
	var b strings.Builder
	if msg.Role != "assistant" && strings.TrimSpace(msg.RelatedMsg) != "" {
		b.WriteString(fmt.Sprintf("<related_message>\n%s\n</related_message>\n", msg.RelatedMsg))
		b.WriteString("\n---\n")
	}
	if msg.Role != "assistant" && strings.TrimSpace(msg.Instructions) != "" {
		b.WriteString(fmt.Sprintf("<instructions>%s</instructions>\n", msg.Instructions))
	}
	// Assistant messages were sent to the model as raw text; stamping a
	// timestamp prefix on replay would mutate them between send-time and
	// replay-time. Stored timestamps on assistant messages remain available
	// to the summarizer, which reads the field directly.
	if msg.Role != "assistant" && strings.TrimSpace(msg.Timestamp) != "" {
		// if strings.TrimSpace(msg.Timestamp) != "" {
		b.WriteString(fmt.Sprintf("<timestamp>%s</timestamp>\n", msg.Timestamp))
	}
	if msg.Role != "assistant" && strings.TrimSpace(msg.Username) != "" && msg.Username != characterName {
		b.WriteString(fmt.Sprintf("<username>%s</username>\n", msg.Username))
	}
	if msg.Text != "" {
		b.WriteString(msg.Text)
	}
	return b.String()
}

// randomHexID returns a random hexadecimal string of the requested length.
func randomHexID(n int) string {
	b := make([]byte, (n+1)/2)
	if _, err := rand.Read(b); err != nil {
		// crypto/rand.Read should never fail on Linux; if it does, a stable
		// fallback is safer than panicking in a conversion path.
		return strings.Repeat("0", n)
	}
	return hex.EncodeToString(b)[:n]
}
