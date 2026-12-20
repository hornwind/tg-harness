package ctxbuild

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/tests/unit/factories"
)

// The send side appends tool-loop assistant text verbatim, with no
// <timestamp> prefix. Replaying a stored assistant message must therefore
// render the raw text alone on every replay path: text-only, with-tool-calls
// (the site where the real-world divergence lives), and the corrupted-JSON
// fallback. User-role rendering is a different contract and keeps its
// timestamp.
const replayStamp = "Thu, 21 Aug 26 10:00:00 +0000"

func TestModelToChatMessage_AssistantTimestampSuppressed(t *testing.T) {
	t.Parallel()

	t.Run("text-only assistant message", func(t *testing.T) {
		t.Parallel()
		msg := &models.Message{Role: "assistant", Text: "raw answer", Timestamp: replayStamp}
		cm := ModelToChatMessage(msg, "Bot")
		aiMsg, ok := cm.(llms.AIChatMessage)
		if !ok {
			t.Fatalf("expected AIChatMessage, got %T", cm)
		}
		if got := aiMsg.Content; got != "raw answer" {
			t.Fatalf("assistant replay must be raw text without timestamp prefix, got %q", got)
		}
	})

	t.Run("assistant message with tool calls is the primary divergence site", func(t *testing.T) {
		t.Parallel()
		factory := factories.NewMessageFactory()
		toolCalls := []llms.ToolCall{
			{ID: "tc_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: `{"city":"Berlin"}`}},
		}
		msg := factory.CreateAssistantToolCallMessage("let me check", toolCalls, "")
		msg.Timestamp = replayStamp
		cm := ModelToChatMessage(msg, "Bot")
		aiMsg, ok := cm.(llms.AIChatMessage)
		if !ok {
			t.Fatalf("expected AIChatMessage, got %T", cm)
		}
		if got := aiMsg.Content; got != "let me check" {
			t.Fatalf("assistant-with-tool-calls replay must be raw text without timestamp prefix, got %q", got)
		}
	})

	t.Run("corrupted tool calls fall back without timestamp", func(t *testing.T) {
		t.Parallel()
		msg := &models.Message{
			Role:      "assistant",
			Text:      "partial answer",
			Timestamp: replayStamp,
			ToolCalls: json.RawMessage(`{not valid json`),
		}
		cm := ModelToChatMessage(msg, "Bot")
		aiMsg, ok := cm.(llms.AIChatMessage)
		if !ok {
			t.Fatalf("expected AIChatMessage fallback, got %T", cm)
		}
		// Proves the corrupted payload really took the text-only fallback
		// rather than the tool-calls path.
		if len(aiMsg.ToolCalls) != 0 {
			t.Fatalf("corrupted tool calls must not produce ToolCalls, got %d", len(aiMsg.ToolCalls))
		}
		if got := aiMsg.Content; got != "partial answer" {
			t.Fatalf("corrupted-tool-calls fallback must render raw text without timestamp prefix, got %q", got)
		}
	})
}

// Control: user-role timestamps are not part of the change and must keep rendering.
func TestModelToChatMessage_UserTimestampStillRenders(t *testing.T) {
	t.Parallel()
	msg := &models.Message{Role: "user", Text: "question", Timestamp: replayStamp, Username: "alice"}
	cm := ModelToChatMessage(msg, "Bot")
	content := cm.GetContent()
	want := fmt.Sprintf("<timestamp>%s</timestamp>", replayStamp)
	if !strings.Contains(content, want) {
		t.Fatalf("user-role timestamp must still render on replay, got %q", content)
	}
}
