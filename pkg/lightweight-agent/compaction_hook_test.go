package agent

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// recLLM is a scripted mock LLM that records the message slice of every
// GenerateContent call so tests can assert on what the loop passed in.
type recLLM struct {
	responses []*llms.ContentResponse
	seen      [][]llms.MessageContent
}

func (m *recLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.seen = append(m.seen, messages)
	if len(m.seen) > len(m.responses) {
		return &llms.ContentResponse{}, nil
	}
	return m.responses[len(m.seen)-1], nil
}

func (m *recLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, prompt),
	}, options...)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", nil
	}
	return resp.Choices[0].Content, nil
}

// hookCall records one compaction-hook invocation.
type hookCall struct {
	ctx        context.Context
	historyLen int
	historyPtr *[]llms.MessageContent
	generation map[string]any
	lastRole   llms.ChatMessageType
	lastIsTool bool
}

// recordingHook returns a CompactionHook that records every invocation and
// optionally rewrites the history through the pointer.
func recordingHook(calls *[]hookCall, rewrite func(callIndex int) []llms.MessageContent) CompactionHook {
	return func(ctx context.Context, history *[]llms.MessageContent, generationInfo map[string]any) error {
		last := (*history)[len(*history)-1]
		call := hookCall{
			ctx:        ctx,
			historyLen: len(*history),
			historyPtr: history,
			generation: generationInfo,
			lastRole:   last.Role,
			lastIsTool: last.Role == llms.ChatMessageTypeTool,
		}
		*calls = append(*calls, call)
		if rewrite != nil {
			*history = rewrite(len(*calls) - 1)
		}
		return nil
	}
}

func toolCallResponse(id, name string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			ToolCalls: []llms.ToolCall{{
				ID:           id,
				FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
			}},
		}},
	}
}

func textResponse(content string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: content}},
	}
}

// TestCompactionHook_FiresPerRoundWithPassthrough: the hook fires once per
// tool-loop round (not for the first GenerateContent, which happens in
// Execute before the loop), receives the same ctx, the live history pointer,
// and the last response's GenerationInfo.
func TestCompactionHook_FiresPerRoundWithPassthrough(t *testing.T) {
	llm := &recLLM{
		responses: []*llms.ContentResponse{
			{Choices: []*llms.ContentChoice{{
				Content:        "",
				GenerationInfo: map[string]any{"TotalTokens": 1111},
				ToolCalls: []llms.ToolCall{{
					ID:           "call-1",
					FunctionCall: &llms.FunctionCall{Name: "tool_a", Arguments: "{}"},
				}},
			}}},
			{Choices: []*llms.ContentChoice{{
				Content:        "",
				GenerationInfo: map[string]any{"TotalTokens": 2222},
				ToolCalls: []llms.ToolCall{{
					ID:           "call-2",
					FunctionCall: &llms.FunctionCall{Name: "tool_b", Arguments: "{}"},
				}},
			}}},
			textResponse("done"),
		},
	}
	executor := &mockExecutor{
		results: map[string]interface{}{
			"tool_a": "a",
			"tool_b": "b",
		},
	}

	var calls []hookCall
	agent := New(llm, executor, WithCompactionHook(recordingHook(&calls, nil)))

	history := BuildHistory("You are helpful.", "run two rounds", nil)
	// The hook must receive a context derived from the caller's context
	// (never a fresh background context). A marker value proves the
	// lineage; exact identity is not asserted because Execute wraps the
	// context with per-execution values, which the hook must see.
	type ctxMarker struct{}
	ctx := context.WithValue(t.Context(), ctxMarker{}, "caller")
	resp, err := agent.Execute(ctx, &history, nil)

	require.NoError(t, err)
	assert.Equal(t, "done", resp.Choices[0].Content)

	// Two tool rounds -> exactly two hook invocations. The first
	// GenerateContent (in Execute) and the final one are loop-internal and
	// must NOT be hooked.
	require.Len(t, calls, 2)

	// Caller-derived ctx, same history pointer, per-round GenerationInfo
	// passthrough.
	assert.Equal(t, "caller", calls[0].ctx.Value(ctxMarker{}))
	assert.Equal(t, "caller", calls[1].ctx.Value(ctxMarker{}))
	assert.Same(t, &history, calls[0].historyPtr)
	assert.Same(t, &history, calls[1].historyPtr)
	assert.Equal(t, map[string]any{"TotalTokens": 1111}, calls[0].generation)
	assert.Equal(t, map[string]any{"TotalTokens": 2222}, calls[1].generation)

	// The loop saw exactly three LLM calls (first + two follow-ups).
	require.Len(t, llm.seen, 3)
}

// TestCompactionHook_HistoryRewritePickedUpByNextCall: a hook that replaces
// the history through the pointer is effective: the next GenerateContent
// receives the rebuilt slice.
func TestCompactionHook_HistoryRewritePickedUpByNextCall(t *testing.T) {
	llm := &recLLM{
		responses: []*llms.ContentResponse{
			toolCallResponse("call-1", "tool_a"),
			textResponse("done"),
		},
	}
	executor := &mockExecutor{results: map[string]interface{}{"tool_a": "a"}}

	rebuilt := BuildHistory("compacted system", "compacted task", nil)
	var calls []hookCall
	agent := New(llm, executor, WithCompactionHook(recordingHook(&calls, func(int) []llms.MessageContent {
		return rebuilt
	})))

	history := BuildHistory("You are helpful.", "test", nil)
	_, err := agent.Execute(t.Context(), &history, nil)
	require.NoError(t, err)
	require.Len(t, calls, 1)

	// The follow-up GenerateContent got the rebuilt 2-message context
	// (system, human), not the grown history (which was 4 messages at hook
	// time: system, human, assistant tool call, tool response).
	require.Len(t, llm.seen, 2)
	assert.Len(t, llm.seen[1], 2)
	assert.Equal(t, "compacted system", llm.seen[1][0].Parts[0].(llms.TextContent).Text)
}

// TestCompactionHook_StrictlyAfterToolResponses: at hook time the history
// already ends with the tool response message of the round - the hook never
// runs while tool execution is in flight.
func TestCompactionHook_StrictlyAfterToolResponses(t *testing.T) {
	llm := &recLLM{
		responses: []*llms.ContentResponse{
			toolCallResponse("call-1", "tool_a"),
			textResponse("done"),
		},
	}
	executor := &mockExecutor{results: map[string]interface{}{"tool_a": "a"}}

	var calls []hookCall
	agent := New(llm, executor, WithCompactionHook(recordingHook(&calls, nil)))

	history := BuildHistory("You are helpful.", "test", nil)
	_, err := agent.Execute(t.Context(), &history, nil)
	require.NoError(t, err)
	require.Len(t, calls, 1)

	// The initial BuildHistory context is 2 messages (system, human); at
	// hook time it must have grown by 2 (assistant tool call + tool
	// response) and end with the tool response message of the round.
	assert.Equal(t, llms.ChatMessageTypeTool, calls[0].lastRole)
	assert.True(t, calls[0].lastIsTool)
	assert.GreaterOrEqual(t, calls[0].historyLen, 4)
}

// TestCompactionHook_NeverFiresWithoutToolCalls: a toolless run never enters
// the hooked region - the first (and only) GenerateContent is unhooked.
func TestCompactionHook_NeverFiresWithoutToolCalls(t *testing.T) {
	llm := &recLLM{
		responses: []*llms.ContentResponse{textResponse("plain answer")},
	}
	executor := &mockExecutor{}

	var calls []hookCall
	agent := New(llm, executor, WithCompactionHook(recordingHook(&calls, nil)))

	history := BuildHistory("You are helpful.", "test", nil)
	_, err := agent.Execute(t.Context(), &history, nil)
	require.NoError(t, err)
	assert.Empty(t, calls, "hook must not fire when the loop has no tool rounds")
}

// TestCompactionHook_NonSentinelErrorFailOpen: a failing hook is logged and
// swallowed; the loop continues and completes normally.
func TestCompactionHook_NonSentinelErrorFailOpen(t *testing.T) {
	llm := &recLLM{
		responses: []*llms.ContentResponse{
			toolCallResponse("call-1", "tool_a"),
			textResponse("done"),
		},
	}
	executor := &mockExecutor{results: map[string]interface{}{"tool_a": "a"}}

	observedCore, logs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}

	hookErr := errors.New("compaction backend down")
	agent := New(llm, executor, WithCompactionHook(func(context.Context, *[]llms.MessageContent, map[string]any) error {
		return hookErr
	}), WithLogger(logger))

	history := BuildHistory("You are helpful.", "test", nil)
	resp, err := agent.Execute(t.Context(), &history, nil)

	require.NoError(t, err)
	assert.Equal(t, "done", resp.Choices[0].Content)
	assert.True(t, hasLogMessage(logs, zapcore.WarnLevel, "compaction hook failed"),
		"expected a warn log about the swallowed hook error")
	found := false
	for _, e := range logs.FilterLevelExact(zapcore.WarnLevel).All() {
		for _, f := range e.Context {
			if f.Key == "error_category" {
				found = true
				assert.NotEqual(t, hookErr.Error(), f.String, "the warn entry must not carry raw error text")
			}
		}
	}
	assert.True(t, found, "the warn entry must carry the error_category field")
}

// TestCompactionHook_StormSentinelAborts: direct and wrapped ErrCompactionStorm
// abort the loop and propagate out of Execute.
func TestCompactionHook_StormSentinelAborts(t *testing.T) {
	wrapped := fmt.Errorf("three ineffective compactions in a row: %w", ErrCompactionStorm)

	tests := []struct {
		name string
		err  error
	}{
		{name: "direct sentinel", err: ErrCompactionStorm},
		{name: "wrapped sentinel", err: wrapped},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			llm := &recLLM{
				responses: []*llms.ContentResponse{
					toolCallResponse("call-1", "tool_a"),
					textResponse("never reached"),
				},
			}
			executor := &mockExecutor{results: map[string]interface{}{"tool_a": "a"}}

			agent := New(llm, executor, WithCompactionHook(func(context.Context, *[]llms.MessageContent, map[string]any) error {
				return tc.err
			}))

			history := BuildHistory("You are helpful.", "test", nil)
			_, err := agent.Execute(t.Context(), &history, nil)

			require.Error(t, err)
			assert.ErrorIs(t, err, ErrCompactionStorm)
			// The loop aborted before the follow-up GenerateContent.
			require.Len(t, llm.seen, 1)
		})
	}
}

// TestCompactionHook_NilHookParity: without a hook the behavior is unchanged -
// same LLM call sequence and identical final history as without the option.
func TestCompactionHook_NilHookParity(t *testing.T) {
	script := func() []*llms.ContentResponse {
		return []*llms.ContentResponse{
			toolCallResponse("call-1", "tool_a"),
			toolCallResponse("call-2", "tool_b"),
			textResponse("done"),
		}
	}
	run := func(opts ...Option) (*recLLM, []llms.MessageContent) {
		llm := &recLLM{responses: script()}
		executor := &mockExecutor{results: map[string]interface{}{
			"tool_a": "a",
			"tool_b": "b",
		}}
		agent := New(llm, executor, opts...)
		history := BuildHistory("You are helpful.", "test", nil)
		_, err := agent.Execute(t.Context(), &history, nil)
		require.NoError(t, err)
		return llm, history
	}

	plainLLM, plainHistory := run()
	nilHookLLM, nilHookHistory := run(WithCompactionHook(nil))

	assert.Equal(t, len(plainLLM.seen), len(nilHookLLM.seen))
	for i := range plainLLM.seen {
		assert.Equal(t, plainLLM.seen[i], nilHookLLM.seen[i], "LLM call %d messages", i)
	}
	assert.Equal(t, plainHistory, nilHookHistory)
}
