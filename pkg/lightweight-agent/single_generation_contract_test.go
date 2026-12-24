package agent_test

import (
	"context"
	"errors"
	"testing"

	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	agent "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type contractModel struct {
	calls    int
	response *llms.ContentResponse
	err      error
	panicVal any
	fn       func(ctx context.Context, messages []llms.MessageContent) (*llms.ContentResponse, error)
}

func (m *contractModel) GenerateContent(ctx context.Context, messages []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	m.calls++
	if m.fn != nil {
		return m.fn(ctx, messages)
	}
	if m.panicVal != nil {
		panic(m.panicVal)
	}
	if m.err != nil {
		return nil, m.err
	}
	return m.response, nil
}

func (m *contractModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("unexpected scalar call")
}

type countingExecutor struct{ calls int }

func (e *countingExecutor) ProcessToolCall(context.Context, llms.ToolCall) (interface{}, error) {
	e.calls++
	return "ok", nil
}

func TestSingleGenerationSkipsToolLoopCompactionAndContextStatus(t *testing.T) {
	tracker := contextstatus.New(100000, contextstatus.InjectOn)
	ctx := contextstatus.Bind(t.Context(), tracker)

	response := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		Content:        "partial",
		GenerationInfo: map[string]any{"TotalTokens": int64(99000)},
		ToolCalls: []llms.ToolCall{{
			ID:           "call_1",
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: "probe", Arguments: "{}"},
		}},
	}}}
	model := &contractModel{response: response}
	executor := &countingExecutor{}
	hookCalls := 0
	ag := agent.New(
		model,
		executor,
		agent.WithSingleGeneration(),
		agent.WithContextCapacity(100000),
		agent.WithCompactionHook(func(context.Context, *[]llms.MessageContent, map[string]any) error {
			hookCalls++
			return nil
		}),
	)

	history := agent.BuildHistory("sys", "task", nil)
	resp, err := ag.Execute(ctx, &history)
	require.NoError(t, err)
	require.Same(t, response, resp)
	assert.Equal(t, 1, model.calls, "a tool-call response must not enter the tool loop")
	assert.Equal(t, 0, executor.calls)
	assert.Equal(t, 0, hookCalls)
	require.Len(t, history, 2, "single generation must not append to caller history")
	assert.Equal(t, llms.ChatMessageTypeSystem, history[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, history[1].Role)

	snap := tracker.Snapshot()
	assert.Equal(t, uint64(0), snap.Seq)
	assert.False(t, snap.WatermarkSet)
	assert.False(t, snap.UtilizationValid)
}

func TestSingleGenerationErrorPanicAndCancellationBoundary(t *testing.T) {
	t.Run("provider error returned", func(t *testing.T) {
		sentinel := errors.New("provider failed")
		ag := agent.New(&contractModel{err: sentinel}, nil, agent.WithSingleGeneration())
		history := agent.BuildHistory("sys", "task", nil)
		before := len(history)

		resp, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, sentinel)
		assert.Nil(t, resp)
		assert.Len(t, history, before)
	})

	t.Run("model panic recovered", func(t *testing.T) {
		ag := agent.New(&contractModel{panicVal: "boom"}, nil, agent.WithSingleGeneration())
		history := agent.BuildHistory("sys", "task", nil)

		resp, err := ag.Execute(t.Context(), &history)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "panicked")
		assert.Nil(t, resp)
		assert.Len(t, history, 2)
	})

	t.Run("canceled context rejects before model", func(t *testing.T) {
		model := &contractModel{response: &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "unused"}}}}
		ag := agent.New(model, nil, agent.WithSingleGeneration())
		history := agent.BuildHistory("sys", "task", nil)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		resp, err := ag.Execute(ctx, &history)
		require.Error(t, err)
		assert.ErrorIs(t, err, agent.ErrContextCancelled)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Nil(t, resp)
		assert.Equal(t, 0, model.calls)
	})
}
