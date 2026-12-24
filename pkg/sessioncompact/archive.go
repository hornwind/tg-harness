package sessioncompact

import (
	"encoding/base64"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// renderTranscript renders messages as a plain-text transcript: a
// role-tagged line per message, then each content part (text bodies, tool
// calls with name and arguments, tool responses with name and content, and
// the remaining declared content types). This single renderer backs the
// markdown archive and the cleanup-call input, so both views always agree.
func renderTranscript(messages []llms.MessageContent) string {
	var sb strings.Builder
	appendTranscript(&sb, messages, 0)
	return sb.String()
}

// appendTranscript appends the transcript rendering of messages with message
// indices starting at startIndex.
func appendTranscript(sb *strings.Builder, messages []llms.MessageContent, startIndex int) {
	for i, msg := range messages {
		fmt.Fprintf(sb, "[%d] %s\n", startIndex+i, roleName(msg.Role))
		appendMessageBody(sb, msg)
		sb.WriteString("\n")
	}
}

// appendMessageBody appends the rendered content parts and separate reasoning
// field of one message without its role line or trailing blank line.
func appendMessageBody(sb *strings.Builder, msg llms.MessageContent) {
	for _, part := range msg.Parts {
		renderPart(sb, part)
	}
	if msg.ReasoningContent != "" {
		fmt.Fprintf(sb, "reasoning: %s\n", msg.ReasoningContent)
	}
}

func renderPart(sb *strings.Builder, part llms.ContentPart) {
	switch p := part.(type) {
	case nil:
		sb.WriteString("nil content part\n")
	case llms.TextContent:
		sb.WriteString(p.Text)
		sb.WriteString("\n")
	case llms.ImageURLContent:
		fmt.Fprintf(sb, "image url: %s\nimage detail: %s\n", p.URL, p.Detail)
	case llms.BinaryContent:
		fmt.Fprintf(sb, "binary content %s: %s\n", p.MIMEType, base64.StdEncoding.EncodeToString(p.Data))
	case llms.ToolCall:
		fmt.Fprintf(sb, "tool call %s(%s)\n", toolCallName(p), toolCallArgs(p))
	case llms.ToolCallResponse:
		fmt.Fprintf(sb, "tool response %s: %s\n", p.Name, p.Content)
	case llms.ThinkingContent:
		fmt.Fprintf(sb, "thinking: %s\n", p.Thinking)
		if p.Signature != "" {
			fmt.Fprintf(sb, "thinking signature: %s\n", p.Signature)
		}
	case llms.RedactedThinkingContent:
		fmt.Fprintf(sb, "redacted thinking: %s\n", p.Data)
	case llms.CachedContent:
		if p.CacheControl != nil {
			fmt.Fprintf(sb, "cache control: %s\n", p.CacheControl.Type)
		}
		renderPart(sb, p.ContentPart)
	default:
		fmt.Fprintf(sb, "unsupported content part: %T\n", part)
	}
}

// validateRenderableParts rejects unknown content part types before any
// removed material could be archived or summarized without its payload.
func validateRenderableParts(messages []llms.MessageContent) error {
	for i, msg := range messages {
		for j, part := range msg.Parts {
			if err := validateRenderablePart(part); err != nil {
				return fmt.Errorf("message %d part %d: %w", i, j, err)
			}
		}
	}
	return nil
}

func validateRenderablePart(part llms.ContentPart) error {
	switch p := part.(type) {
	case nil,
		llms.TextContent,
		llms.ImageURLContent,
		llms.BinaryContent,
		llms.ToolCall,
		llms.ToolCallResponse,
		llms.ThinkingContent,
		llms.RedactedThinkingContent:
		return nil
	case llms.CachedContent:
		return validateRenderablePart(p.ContentPart)
	default:
		return fmt.Errorf("unsupported content part type %T cannot be archived safely", part)
	}
}

// toolCallName and toolCallArgs extract the function-call fields defensively.
func toolCallName(tc llms.ToolCall) string {
	if tc.FunctionCall != nil {
		return tc.FunctionCall.Name
	}
	return ""
}

func toolCallArgs(tc llms.ToolCall) string {
	if tc.FunctionCall != nil {
		return tc.FunctionCall.Arguments
	}
	return ""
}

func roleName(role llms.ChatMessageType) string {
	switch role {
	case llms.ChatMessageTypeSystem:
		return "system"
	case llms.ChatMessageTypeAI:
		return "assistant"
	case llms.ChatMessageTypeHuman:
		return "human"
	case llms.ChatMessageTypeTool:
		return "tool"
	default:
		return string(role)
	}
}
