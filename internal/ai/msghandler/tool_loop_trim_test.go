package msghandler

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Storage fidelity policy: LLM answers are stored and replayed verbatim; only
// user/system messages may be augmented. The tool-loop assistant message
// appended to the outgoing history must carry the raw model text, and the
// storage converter must persist it unchanged, so the replayed request prefix
// stays byte-identical to what the model saw live.
func TestUpdateMessageHistoryPtr_ToolLoopAssistantTextStoredVerbatim(t *testing.T) {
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

	// The save path must not mutate assistant text: whitespace and all, the
	// stored form equals what the model produced.
	stored := bboltstor.MessageContentToModel(entry, "TestBot")
	if stored.Text != "\n  padded answer  \n" {
		t.Fatalf("storage converter must store assistant text verbatim; got %q", stored.Text)
	}

	var textPart string
	for _, p := range entry.Parts {
		if tc, ok := p.(llms.TextContent); ok {
			textPart = tc.Text
		}
	}
	if textPart != stored.Text {
		t.Fatalf("send-side tool-loop text %q must be byte-equal to the stored text %q", textPart, stored.Text)
	}
}
