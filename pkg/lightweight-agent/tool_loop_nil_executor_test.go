package agent

import (
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func contentWithToolCallResponse(id, name, content string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			Content: content,
			ToolCalls: []llms.ToolCall{{
				ID:           id,
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
			}},
		}},
	}
}

func TestToolLoopNilExecutorRejectsToolCallResponse(t *testing.T) {
	t.Run("initial response through Execute", func(t *testing.T) {
		model := &recLLM{responses: []*llms.ContentResponse{
			toolCallResponse("call_1", "lookup"),
			textResponse("must not be requested"),
		}}
		history := BuildHistory("sys", "task", nil)
		before := append([]llms.MessageContent(nil), history...)

		resp, err := New(model, nil).Execute(t.Context(), &history)

		require.ErrorIs(t, err, ErrUnexpectedToolCalls)
		assert.Nil(t, resp)
		assert.Len(t, model.seen, 1, "the protocol error must not issue a continuation")
		assert.Equal(t, before, history, "history must stay unchanged")
	})

	t.Run("content with tool calls", func(t *testing.T) {
		model := &recLLM{responses: []*llms.ContentResponse{
			contentWithToolCallResponse("call_2", "lookup", "partial answer"),
			textResponse("must not be requested"),
		}}
		history := BuildHistory("sys", "task", nil)
		before := append([]llms.MessageContent(nil), history...)

		resp, err := New(model, nil).Execute(t.Context(), &history)

		require.ErrorIs(t, err, ErrUnexpectedToolCalls)
		assert.Nil(t, resp)
		assert.Len(t, model.seen, 1)
		assert.Equal(t, before, history)
	})

	t.Run("subsequent response at depth 1", func(t *testing.T) {
		model := &recLLM{responses: []*llms.ContentResponse{
			textResponse("must not be requested"),
		}}
		ag := New(model, nil)
		history := BuildHistory("sys", "task", nil)
		before := append([]llms.MessageContent(nil), history...)

		resp, err := ag.toolLoopWithSingleGeneration(
			t.Context(),
			&history,
			toolCallResponse("call_3", "lookup"),
			nil,
			1,
			len(history),
			nil,
		)

		require.ErrorIs(t, err, ErrUnexpectedToolCalls)
		assert.Nil(t, resp)
		assert.Empty(t, model.seen, "the recursive branch must reject before generating")
		assert.Equal(t, before, history)
	})
}

func TestToolLoopNilExecutorAllowsTerminalResponse(t *testing.T) {
	model := &recLLM{responses: []*llms.ContentResponse{
		textResponse("final answer"),
	}}
	history := BuildHistory("sys", "task", nil)

	resp, err := New(model, nil).Execute(t.Context(), &history)

	require.NoError(t, err)
	require.NotNil(t, resp)
	require.Len(t, resp.Choices, 1)
	assert.Equal(t, "final answer", resp.Choices[0].Content)
	assert.Len(t, model.seen, 1)
	require.Len(t, history, 3)
	assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)
}

func TestSingleGenerationPassthroughWithNilExecutorAndToolCalls(t *testing.T) {
	response := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		Content: "partial answer",
		ToolCalls: []llms.ToolCall{{
			ID:           "call_4",
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: "lookup", Arguments: "{}"},
		}},
	}}}
	model := &recLLM{responses: []*llms.ContentResponse{response}}
	history := BuildHistory("sys", "task", nil)
	before := append([]llms.MessageContent(nil), history...)

	resp, err := New(model, nil, WithSingleGeneration()).Execute(t.Context(), &history)

	require.NoError(t, err)
	assert.Same(t, response, resp)
	assert.Len(t, model.seen, 1, "single generation must not enter the tool loop")
	assert.Equal(t, before, history)
}

func TestUnexpectedToolCallsErrorCategory(t *testing.T) {
	wrapped := fmt.Errorf("process failed in toolCallHandler: %w", ErrUnexpectedToolCalls)
	assert.True(t, errors.Is(wrapped, ErrUnexpectedToolCalls))
	assert.Equal(t, "unexpected_tool_calls", SafeErrorCategory(wrapped))
}

func TestLegacyFunctionCallWithoutExecutor(t *testing.T) {
	response := textResponse("partial")
	response.Choices[0].FuncCall = &llms.FunctionCall{Name: "lookup", Arguments: "{}"}
	model := &recLLM{responses: []*llms.ContentResponse{response, response}}
	history := BuildHistory("sys", "task", nil)
	before := append([]llms.MessageContent(nil), history...)
	_, err := New(model, nil).Execute(t.Context(), &history)
	require.ErrorIs(t, err, ErrUnexpectedToolCalls)
	assert.Equal(t, before, history)
	got, err := New(model, nil, WithSingleGeneration()).Execute(t.Context(), &history)
	require.NoError(t, err)
	assert.Same(t, response, got)
	assert.Equal(t, before, history)
}
