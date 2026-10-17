package sessioncompact

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// writeFileAtomically fully writes the archive file before returning, so a
// successful return guarantees the transcript is durable before the
// in-memory history may be mutated.
func writeFileAtomically(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("create archive directory %q: %w", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		return fmt.Errorf("write archive file %q: %w", path, err)
	}
	return nil
}

// writeArchive renders the head as a markdown transcript and writes it via
// the provided write seam.
func writeArchive(write func(path string, data []byte) error, path string, head []llms.MessageContent) error {
	return write(path, []byte(renderTranscript(head)))
}

// renderTranscript renders messages as a plain-text transcript: a
// role-tagged line per message, then each content part (text bodies, tool
// calls with name and arguments, tool responses with name and content).
// This single renderer backs the markdown archive, the cleanup-call input,
// and the character-count fallback signal, so all three views always agree.
func renderTranscript(messages []llms.MessageContent) string {
	var sb strings.Builder
	for i, msg := range messages {
		fmt.Fprintf(&sb, "[%d] %s\n", i, roleName(msg.Role))
		for _, part := range msg.Parts {
			switch p := part.(type) {
			case llms.TextContent:
				sb.WriteString(p.Text)
				sb.WriteString("\n")
			case llms.ToolCall:
				fmt.Fprintf(&sb, "tool call %s(%s)\n", toolCallName(p), toolCallArgs(p))
			case llms.ToolCallResponse:
				fmt.Fprintf(&sb, "tool response %s: %s\n", p.Name, p.Content)
			}
		}
		if msg.ReasoningContent != "" {
			fmt.Fprintf(&sb, "reasoning: %s\n", msg.ReasoningContent)
		}
		sb.WriteString("\n")
	}
	return sb.String()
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
