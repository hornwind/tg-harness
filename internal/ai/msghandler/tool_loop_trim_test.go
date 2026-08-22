package msghandler

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/tmc/langchaingo/llms"
)

// A tool-loop assistant message is appended to the outgoing history by the
// send side and later persisted through the storage converter, which trims
// the joined text parts. The send-side entry must carry the already-trimmed
// text so the stored replay is byte-identical to what the model saw.
func TestUpdateMessageHistoryPtr_TrimsToolLoopAssistantText(t *testing.T) {
	resp := &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			Content: "\n  padded answer  \n",
			ToolCalls: []llms.ToolCall{
				{ID: "tc_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: "{}"}},
			},
			ReasoningContent: "thinking",
		}},
	}

	history := make([]llms.MessageContent, 0, 1)
	updateMessageHistoryPtr(true, &history, resp)

	if len(history) != 1 {
		t.Fatalf("expected exactly one appended history entry, got %d", len(history))
	}
	entry := history[0]

	// The stored form is the byte-exact oracle: the storage converter trims
	// the joined text parts, so the send-side entry must already carry that
	// value.
	stored := bboltstor.MessageContentToModel(entry, "TestBot")
	if stored.Text != "padded answer" {
		t.Fatalf("storage converter trim produced %q; send side must match it exactly", stored.Text)
	}

	var textPart string
	for _, p := range entry.Parts {
		if tc, ok := p.(llms.TextContent); ok {
			textPart = tc.Text
		}
	}
	if textPart != stored.Text {
		t.Fatalf("send-side tool-loop text %q must be byte-equal to the stored (trimmed) text %q", textPart, stored.Text)
	}
}
