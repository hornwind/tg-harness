package agent

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

type roundTestExecutor func(context.Context, llms.ToolCall) (any, error)

func (exec roundTestExecutor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (any, error) {
	return exec(ctx, call)
}

type roundTestBinder struct {
	bind func(ToolRound) ToolExecutor
}

func (b roundTestBinder) ProcessToolCall(_ context.Context, _ llms.ToolCall) (any, error) {
	return nil, errors.New("unexpected unbound dispatch")
}

func (b roundTestBinder) BindToolRound(round ToolRound) ToolExecutor {
	return b.bind(round)
}

func TestToolRoundBindsSubmittedPrefixOncePerRound(t *testing.T) {
	for _, parallel := range []bool{false, true} {
		t.Run(fmt.Sprintf("parallel=%t", parallel), func(t *testing.T) {
			model := &recLLM{responses: []*llms.ContentResponse{
				pctToolResp(72, namedCall("one", "parallel_tool"), namedCall("two", "serial_tool")),
				pctToolResp(50, namedCall("three", "serial_tool")),
				pctTextResp(75, "done"),
			}}
			history := make([]llms.MessageContent, 0, 20)
			history = append(history, BuildHistory("sys", "task", nil)...)
			var rounds int
			binder := roundTestBinder{bind: func(round ToolRound) ToolExecutor {
				rounds++
				request := model.seen[rounds-1]
				assert.Equal(t, request, round.History)
				assert.Equal(t, len(round.History), cap(round.History))
				assert.Equal(t, 2, round.ProtectedPrefix)
				if len(request) > 0 && len(round.History) > 0 {
					assert.Same(t, &request[0], &round.History[0], "the round must borrow the request")
				}
				return roundTestExecutor(func(_ context.Context, _ llms.ToolCall) (any, error) {
					return len(round.History), nil
				})
			}}
			opts := []Option{WithContextCapacity(100000)}
			if parallel {
				opts = append(opts, WithParallelToolSubstrings([]string{"parallel_tool"}))
			}
			_, err := New(model, binder, opts...).Execute(t.Context(), &history)
			require.NoError(t, err)
			require.Equal(t, 2, rounds)
			require.Len(t, model.seen, 3)
			assert.Equal(t, []int{1, 0, 0}, assistantStatusCounts(history))
			assert.Equal(t, []string{"2", "2", "2", "6"}, toolResponseTexts(t, history))
		})
	}
}

func TestCanceledToolRoundDoesNotBindUnsubmittedContinuation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	model := &recLLM{responses: []*llms.ContentResponse{
		toolCallResponse("one", "cancel"),
		toolCallResponse("two", "unexpected"),
	}}
	var rounds int
	binder := roundTestBinder{bind: func(round ToolRound) ToolExecutor {
		rounds++
		return roundTestExecutor(func(context.Context, llms.ToolCall) (any, error) {
			cancel()
			return "canceled", nil
		})
	}}
	history := BuildHistory("sys", "task", nil)
	_, err := New(model, binder).Execute(ctx, &history)
	require.ErrorIs(t, err, ErrContextCancelled)
	assert.Equal(t, 1, rounds)
	assert.Len(t, model.seen, 1)
}

func TestToolRoundBindingFailureDoesNotUseUnboundExecutor(t *testing.T) {
	model := &recLLM{responses: roundWithCalls(namedCall("one", "delegate_task"))}
	binder := roundTestBinder{bind: func(ToolRound) ToolExecutor { return nil }}
	history := BuildHistory("sys", "task", nil)
	_, err := New(model, binder).Execute(t.Context(), &history)
	require.Error(t, err)
	assert.Len(t, model.seen, 1)
	assert.Len(t, history, 2)
}
