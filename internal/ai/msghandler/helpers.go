package msghandler

import (
	"encoding/hex"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// ChatMessagesToMessageContents converts []llms.ChatMessage to []llms.MessageContent
func ChatMessagesToMessageContents(messages []llms.ChatMessage) []llms.MessageContent {
	if messages == nil {
		log.Error("Cannot convert nil ChatMessage slice to MessageContent")
		return nil
	}

	messageContents := make([]llms.MessageContent, 0, len(messages))

	for _, msg := range messages {
		if msg == nil {
			log.Warn("Skipping nil ChatMessage in MessageContent conversion")
			continue
		}

		msgType := msg.GetType()

		// Handle AI messages with tool calls
		if aiMsg, ok := msg.(llms.AIChatMessage); ok && len(aiMsg.ToolCalls) > 0 {
			parts := []llms.ContentPart{}
			if aiMsg.Content != "" {
				parts = append(parts, llms.TextPart(aiMsg.Content))
			}
			for _, tc := range aiMsg.ToolCalls {
				parts = append(parts, tc)
			}
			mc := llms.MessageContent{
				Role:  msgType,
				Parts: parts,
			}
			if aiMsg.ReasoningContent != "" {
				mc.ReasoningContent = aiMsg.ReasoningContent
			}
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle AI messages without tool calls (may still have ReasoningContent)
		if aiMsg, ok := msg.(llms.AIChatMessage); ok {
			mc := llms.MessageContent{
				Role:  msgType,
				Parts: []llms.ContentPart{llms.TextPart(aiMsg.Content)},
			}
			if aiMsg.ReasoningContent != "" {
				mc.ReasoningContent = aiMsg.ReasoningContent
			}
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle tool messages with stored ID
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
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle function messages (existing behavior)
		if msgType == llms.ChatMessageTypeFunction {
			messageContent := llms.MessageContent{
				Role: msgType,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: RandStringBytesMaskImprSrc(8),
						Content:    msg.GetContent(),
					},
				},
			}
			messageContents = append(messageContents, messageContent)
			continue
		}

		// Default: text-only conversion
		content := msg.GetContent()
		if content == "" {
			log.Debugf("Converting message with empty content - type: %s", string(msgType))
		}
		messageContent := llms.MessageContent{
			Role:  msgType,
			Parts: []llms.ContentPart{llms.TextPart(content)},
		}
		messageContents = append(messageContents, messageContent)
	}

	log.Debugf("Batch converted ChatMessages to MessageContents - inputCount: %d, outputCount: %d",
		len(messages), len(messageContents))

	return messageContents
}

// extractReasoningContent safely extracts reasoning_content from LLM responses.
//
// This helper function extracts the reasoning content from an AI response during
// the tool calling loop. Each AI response may contain reasoning that must be
// captured and included in subsequent API calls.
//
// Parameters:
//   - resp: The LLM content response to extract reasoning from
//
// Returns:
//   - string: The reasoning content, or empty string if not available
//
// Safety Guarantees:
//   - Returns "" for nil response (no panic)
//   - Returns "" for empty Choices slice (no panic)
//   - Returns empty ReasoningContent field as-is
func extractReasoningContent(resp *llms.ContentResponse) string {
	if resp == nil {
		return ""
	}
	if len(resp.Choices) == 0 {
		return ""
	}
	return resp.Choices[0].ReasoningContent
}

// returns the length of the message in words
func MessageWords(msg string) int {
	return len(strings.Fields(msg))
}

// updateMessageHistory updates the message history with the assistant's
// response and requested tool calls.
func UpdateMessageHistory(messageHistory []llms.MessageContent, resp *llms.ContentResponse) []llms.MessageContent {
	respchoice := resp.Choices[0]
	parts := make([]string, 0, 1)
	if respchoice.Content != "" {
		parts = append(parts, respchoice.Content)
	}

	assistantResponse := llms.TextParts(llms.ChatMessageTypeAI, parts...)
	for _, tc := range respchoice.ToolCalls {
		assistantResponse.Parts = append(assistantResponse.Parts, tc)
	}
	return append(messageHistory, assistantResponse)
}

// RandStringBytesMaskImprSrc returns a random hexadecimal string of length n.
func RandStringBytesMaskImprSrc(n int) string {
	b := make([]byte, (n+1)/2) // can be simplified to n/2 if n is always even

	if _, err := randSrc.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)[:n]
}
