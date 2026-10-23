package bboltstor

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// rawToolCall mirrors the serialized JSON shape of llms.ToolCall so we can
// inspect the arguments string persisted by MessageContentToModel.
type rawToolCall struct {
	Type     string          `json:"type"`
	ToolCall json.RawMessage `json:"tool_call"`
}

type rawToolCallInner struct {
	Function rawFunction `json:"function"`
}

type rawFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

func TestMessageContentToModel_InvalidArgumentsNeutralized(t *testing.T) {
	mc := llms.MessageContent{
		Role: llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{
			llms.ToolCall{
				ID:   "call_bad",
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      "web_search",
					Arguments: "{not json",
				},
			},
		},
		ReasoningContent: "thinking",
	}

	modelMsg := MessageContentToModel(mc, "bot")
	require.NotNil(t, modelMsg)
	assert.NotEmpty(t, modelMsg.ToolCalls, "ToolCalls must still be present")

	var calls []rawToolCall
	require.NoError(t, json.Unmarshal(modelMsg.ToolCalls, &calls))
	require.Len(t, calls, 1)

	var inner rawToolCallInner
	require.NoError(t, json.Unmarshal(calls[0].ToolCall, &inner))
	assert.Equal(t, "web_search", inner.Function.Name)
	assert.Equal(t, "{}", inner.Function.Arguments,
		"invalid arguments must be neutralized to {} before persistence")
}

func TestMessageContentToModel_ValidArgumentsPersistedVerbatim(t *testing.T) {
	mc := llms.MessageContent{
		Role: llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{
			llms.ToolCall{
				ID:   "call_ok",
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      "read_file",
					Arguments: `{"path":"/etc/hosts"}`,
				},
			},
		},
	}

	modelMsg := MessageContentToModel(mc, "bot")
	require.NotNil(t, modelMsg)

	var calls []rawToolCall
	require.NoError(t, json.Unmarshal(modelMsg.ToolCalls, &calls))
	require.Len(t, calls, 1)

	var inner rawToolCallInner
	require.NoError(t, json.Unmarshal(calls[0].ToolCall, &inner))
	assert.Equal(t, `{"path":"/etc/hosts"}`, inner.Function.Arguments,
		"valid arguments must be persisted verbatim")
}
