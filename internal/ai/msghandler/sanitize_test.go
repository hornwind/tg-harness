package msghandler

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func TestSanitizeToolCallHistory_ReplacesInvalidArgs(t *testing.T) {
	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{
					ID:           "call_bad",
					Type:         "function",
					FunctionCall: fc("search", "{not json"),
				},
				llms.ToolCall{
					ID:           "call_good",
					Type:         "function",
					FunctionCall: fc("read", `{"path":"/tmp"}`),
				},
			},
			ReasoningContent: "reasoning",
		},
	}

	result := sanitizeToolCallHistory(msgs)
	require.Len(t, result, 1)

	parts := result[0].Parts
	require.Len(t, parts, 2)

	tcBad, ok := parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "{}", tcBad.FunctionCall.Arguments, "invalid arguments should be replaced with {}")

	tcGood, ok := parts[1].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, `{"path":"/tmp"}`, tcGood.FunctionCall.Arguments, "valid arguments must be unchanged")

	// ORIGINAL input slice must NOT be mutated.
	origTC, ok := msgs[0].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "{not json", origTC.FunctionCall.Arguments,
		"original input slice must retain the original invalid arguments")
}

func TestSanitizeToolCallHistory_EmptyAndValidUnchanged(t *testing.T) {
	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{
					ID:           "call_empty",
					Type:         "function",
					FunctionCall: fc("noop", ""),
				},
				llms.ToolCall{
					ID:           "call_valid",
					Type:         "function",
					FunctionCall: fc("read", `{"x":1}`),
				},
			},
			ReasoningContent: "reasoning",
		},
	}

	result := sanitizeToolCallHistory(msgs)
	require.Len(t, result, 1)

	parts := result[0].Parts
	require.Len(t, parts, 2)

	tcEmpty, ok := parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "", tcEmpty.FunctionCall.Arguments, "empty arguments must remain empty")

	tcValid, ok := parts[1].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, `{"x":1}`, tcValid.FunctionCall.Arguments, "valid arguments must be unchanged")
}

func TestSanitizeToolCallHistory_ToolResponsesAndTextUntouched(t *testing.T) {
	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.TextContent{Text: "thinking..."},
				llms.ToolCall{
					ID:           "call_1",
					Type:         "function",
					FunctionCall: fc("search", "{broken"),
				},
			},
			ReasoningContent: "reasoning",
		},
		toolMsg("call_1"),
	}

	result := sanitizeToolCallHistory(msgs)
	require.Len(t, result, 2)

	// Text part preserved.
	tc, ok := result[0].Parts[0].(llms.TextContent)
	require.True(t, ok)
	assert.Equal(t, "thinking...", tc.Text)

	// Tool call sanitized.
	tcall, ok := result[0].Parts[1].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "{}", tcall.FunctionCall.Arguments)

	// Tool response message untouched (role, parts preserved).
	assert.Equal(t, llms.ChatMessageTypeTool, result[1].Role)
	tcr, ok := result[1].Parts[0].(llms.ToolCallResponse)
	require.True(t, ok)
	assert.Equal(t, "call_1", tcr.ToolCallID)
	assert.Equal(t, "result", tcr.Content)
}

func TestSanitizeToolCallHistory_NilInput(t *testing.T) {
	result := sanitizeToolCallHistory(nil)
	assert.Nil(t, result)
}

func TestSanitizeToolCallHistory_EmptyInput(t *testing.T) {
	result := sanitizeToolCallHistory([]llms.MessageContent{})
	assert.Empty(t, result)
}

func TestSanitizeToolCallHistory_NoToolCalls(t *testing.T) {
	msgs := []llms.MessageContent{
		{
			Role:             llms.ChatMessageTypeAI,
			Parts:            []llms.ContentPart{llms.TextContent{Text: "hello"}},
			ReasoningContent: "thinking",
		},
	}

	result := sanitizeToolCallHistory(msgs)
	require.Len(t, result, 1)
	tc, ok := result[0].Parts[0].(llms.TextContent)
	require.True(t, ok)
	assert.Equal(t, "hello", tc.Text)
}
