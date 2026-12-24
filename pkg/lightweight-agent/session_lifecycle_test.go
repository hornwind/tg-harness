package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

type sessionEvent struct {
	kind           string
	historyLen     int
	submittedLen   int
	generationInfo map[string]any
}

type fakeSessionCompactor struct {
	events       []sessionEvent
	beforeFunc   func(ctx context.Context, history *[]llms.MessageContent) error
	observeFunc  func(ctx context.Context, observation ResponseObservation) error
	beforeCalls  int
	observeCalls int
}

func (f *fakeSessionCompactor) BeforeRequest(ctx context.Context, history *[]llms.MessageContent) error {
	f.beforeCalls++
	f.events = append(f.events, sessionEvent{kind: "before", historyLen: len(*history)})
	if f.beforeFunc != nil {
		return f.beforeFunc(ctx, history)
	}
	return nil
}

func (f *fakeSessionCompactor) ObserveResponse(ctx context.Context, observation ResponseObservation) error {
	f.observeCalls++
	f.events = append(f.events, sessionEvent{
		kind:           "observe",
		submittedLen:   observation.SubmittedLen,
		generationInfo: observation.GenerationInfo,
	})
	if f.observeFunc != nil {
		return f.observeFunc(ctx, observation)
	}
	return nil
}

type finalizingSessionCompactor struct {
	*fakeSessionCompactor
	finalizeCalls int
}

func (f *finalizingSessionCompactor) FinalizeExecution() {
	f.finalizeCalls++
}

type failingSecondCallLLM struct {
	responses []*llms.ContentResponse
	err       error
	calls     int
}

func (m *failingSecondCallLLM) GenerateContent(_ context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	if m.calls >= len(m.responses) {
		return nil, m.err
	}
	resp := m.responses[m.calls]
	m.calls++
	return resp, nil
}

func (m *failingSecondCallLLM) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, prompt),
	}, opts...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

type panickingTestExecutor struct{}

func (panickingTestExecutor) ProcessToolCall(context.Context, llms.ToolCall) (interface{}, error) {
	panic("executor panic canary")
}

type countingTestExecutor struct {
	calls int
}

func (e *countingTestExecutor) ProcessToolCall(context.Context, llms.ToolCall) (interface{}, error) {
	e.calls++
	return "result", nil
}

func TestSessionLifecycle_CallsBeforeAndObservesBeforeAppend(t *testing.T) {
	llm := &recLLM{
		responses: []*llms.ContentResponse{
			{Choices: []*llms.ContentChoice{{
				GenerationInfo: map[string]any{"PromptTokens": 40},
				ToolCalls: []llms.ToolCall{{
					ID:           "call-1",
					FunctionCall: &llms.FunctionCall{Name: "tool_a", Arguments: "{}"},
				}},
			}}},
			{Choices: []*llms.ContentChoice{{
				Content:        "done",
				GenerationInfo: map[string]any{"PromptTokens": 70},
			}}},
		},
	}
	exec := &countingTestExecutor{}
	session := &fakeSessionCompactor{}
	legacyCalls := 0
	ag := New(
		llm,
		exec,
		WithSessionCompactor(session),
		WithCompactionHook(func(context.Context, *[]llms.MessageContent, map[string]any) error {
			legacyCalls++
			return nil
		}),
	)
	history := BuildHistory("sys", "task", nil)
	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)

	require.Equal(t, 1, legacyCalls, "legacy hook invocation count must stay unchanged")
	require.Equal(t, 2, session.beforeCalls)
	require.Equal(t, 2, session.observeCalls)
	require.Len(t, session.events, 4)
	assert.Equal(t, sessionEvent{kind: "before", historyLen: 2}, session.events[0])
	assert.Equal(t, "observe", session.events[1].kind)
	assert.Equal(t, 2, session.events[1].submittedLen)
	assert.Equal(t, 40, session.events[1].generationInfo["PromptTokens"])
	assert.Equal(t, sessionEvent{kind: "before", historyLen: 4}, session.events[2])
	assert.Equal(t, "observe", session.events[3].kind)
	assert.Equal(t, 4, session.events[3].submittedLen)
	assert.Equal(t, 70, session.events[3].generationInfo["PromptTokens"])
	assert.Equal(t, 1, exec.calls)
	require.Len(t, llm.seen, 2)
	assert.Len(t, llm.seen[0], 2)
	assert.Len(t, llm.seen[1], 4)
}

func TestSessionLifecycle_ObserveErrorPreventsAppendingResponse(t *testing.T) {
	observeErr := errors.New("observation failed")
	llm := &recLLM{responses: []*llms.ContentResponse{textResponse("never appended")}}
	session := &fakeSessionCompactor{
		observeFunc: func(context.Context, ResponseObservation) error { return observeErr },
	}
	ag := New(llm, &countingTestExecutor{}, WithSessionCompactor(session))
	history := BuildHistory("sys", "task", nil)
	before := append([]llms.MessageContent(nil), history...)

	_, err := ag.Execute(t.Context(), &history, nil)
	require.ErrorIs(t, err, observeErr)
	assert.Equal(t, before, history)
	require.Len(t, llm.seen, 1)
}

func TestSessionLifecycle_NilOptionParity(t *testing.T) {
	script := func() []*llms.ContentResponse {
		return []*llms.ContentResponse{
			toolCallResponse("call-1", "tool_a"),
			textResponse("done"),
		}
	}
	run := func(opts ...Option) (*recLLM, []llms.MessageContent) {
		llm := &recLLM{responses: script()}
		exec := &mockExecutor{results: map[string]interface{}{"tool_a": "a"}}
		ag := New(llm, exec, opts...)
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		return llm, history
	}
	plainLLM, plainHistory := run()
	nilLLM, nilHistory := run(WithSessionCompactor(nil))
	assert.Equal(t, plainLLM.seen, nilLLM.seen)
	assert.Equal(t, plainHistory, nilHistory)
}

func TestSessionLifecycle_SingleGenerationSkipsLifecycle(t *testing.T) {
	response := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		Content:        "partial",
		GenerationInfo: map[string]any{"PromptTokens": 50},
		ToolCalls: []llms.ToolCall{{
			ID:           "call-1",
			FunctionCall: &llms.FunctionCall{Name: "probe", Arguments: "{}"},
		}},
	}}}
	model := &mockLLM{responses: []*llms.ContentResponse{response}}
	exec := &countingTestExecutor{}
	session := &fakeSessionCompactor{}
	ag := New(model, exec, WithSingleGeneration(), WithSessionCompactor(session))
	history := BuildHistory("sys", "task", nil)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Same(t, response, resp)
	assert.Equal(t, 0, session.beforeCalls)
	assert.Equal(t, 0, session.observeCalls)
	assert.Equal(t, 0, exec.calls)
	assert.Len(t, history, 2)
}

func TestSessionLifecycle_TerminalErrorsPreventGenerateAndSkipHistoryDump(t *testing.T) {
	const canary = "TRANSCRIPT-CANARY-DO-NOT-LOG"
	cases := []struct {
		name string
		err  error
		want error
	}{
		{
			name: "mandatory budget",
			err:  fmt.Errorf("budget exhausted: %w", ErrMandatoryBudgetExceeded),
			want: ErrMandatoryBudgetExceeded,
		},
		{
			name: "storage failure",
			err:  fmt.Errorf("rename failed: %w", ErrCompactionStorageFailed),
			want: ErrCompactionStorageFailed,
		},
		{
			name: "cancellation",
			err:  fmt.Errorf("session canceled: %w", context.Canceled),
			want: context.Canceled,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			observedCore, logs := observer.New(zapcore.DebugLevel)
			logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}
			llm := &mockLLM{responses: []*llms.ContentResponse{
				toolCallResponse("call-1", "tool_a"),
				textResponse("must not be generated"),
			}}
			exec := &countingTestExecutor{}
			session := &fakeSessionCompactor{}
			session.beforeFunc = func(_ context.Context, history *[]llms.MessageContent) error {
				if session.beforeCalls == 1 {
					return nil
				}
				return tc.err
			}
			ag := New(
				llm,
				exec,
				WithSessionCompactor(session),
				WithLogger(logger),
			)
			history := BuildHistory(canary, canary, nil)

			_, err := ag.Execute(t.Context(), &history)
			require.Error(t, err)
			assert.ErrorIs(t, err, tc.want)
			assert.Equal(t, 1, llm.callCount, "terminal error must prevent the follow-up generate")
			assert.Equal(t, 1, exec.calls, "the tool batch executes exactly once")
			require.Len(t, history, 4, "assistant and tool response are appended once each")
			assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)
			assert.Equal(t, llms.ChatMessageTypeTool, history[3].Role)
			for _, entry := range logs.All() {
				assert.NotContains(t, entry.Message, canary)
				for _, field := range entry.Context {
					assert.NotContains(t, fmt.Sprintf("%v", field.Interface), canary)
				}
			}
		})
	}
}

func TestSessionLifecycle_PreservesMaxIterationsAndCancellation(t *testing.T) {
	t.Run("max iterations", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{
			toolCallResponse("call-1", "tool_a"),
			toolCallResponse("call-2", "tool_a"),
		}}
		exec := &countingTestExecutor{}
		session := &fakeSessionCompactor{}
		ag := New(llm, exec, WithMaxIterations(1), WithSessionCompactor(session))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, ErrMaxIterationsExceeded)
		assert.Equal(t, 2, llm.callCount)
		assert.Equal(t, 2, session.beforeCalls)
		assert.Equal(t, 2, session.observeCalls)
		require.Len(t, history, 4, "the second response is not appended after max iterations")
	})

	t.Run("canceled before preflight", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{textResponse("never")}}
		session := &fakeSessionCompactor{
			beforeFunc: func(context.Context, *[]llms.MessageContent) error {
				return context.Canceled
			},
		}
		ag := New(llm, &countingTestExecutor{}, WithSessionCompactor(session))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, 0, llm.callCount)
		assert.Equal(t, 0, session.observeCalls)
		assert.Len(t, history, 2)
	})
}

func TestSessionLifecycle_ObserveGenerationInfoNilSafe(t *testing.T) {
	llm := &mockLLM{responses: []*llms.ContentResponse{
		{Choices: []*llms.ContentChoice{{Content: "done"}}},
	}}
	session := &fakeSessionCompactor{}
	ag := New(llm, &countingTestExecutor{}, WithSessionCompactor(session))
	history := BuildHistory("sys", "task", nil)

	_, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, 1, session.observeCalls)
	assert.Nil(t, session.events[1].generationInfo)
}

func TestSessionLifecycle_FinalizerRunsOnceAtWorkingExecutionCompletion(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{textResponse("done")}}
		session := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		ag := New(llm, &countingTestExecutor{}, WithSessionCompactor(session))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		assert.Equal(t, 1, session.finalizeCalls)
	})

	t.Run("working error", func(t *testing.T) {
		workingErr := errors.New("provider failed")
		llm := &mockLLM{err: workingErr}
		session := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		ag := New(llm, &countingTestExecutor{}, WithSessionCompactor(session))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, workingErr)
		assert.Equal(t, 1, session.finalizeCalls)
	})

	t.Run("preflight cancellation", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{textResponse("never")}}
		session := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{
			beforeFunc: func(context.Context, *[]llms.MessageContent) error {
				return fmt.Errorf("preflight canceled: %w", context.Canceled)
			},
		}}
		ag := New(llm, &countingTestExecutor{}, WithSessionCompactor(session))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, 1, session.finalizeCalls)
	})

	t.Run("single generation never finalizes", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{textResponse("child summary")}}
		session := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		ag := New(llm, &countingTestExecutor{}, WithSingleGeneration(), WithSessionCompactor(session))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		assert.Equal(t, 0, session.finalizeCalls)
	})
}

func TestSessionLifecycle_WorkingFailureSkipsHistoryDump(t *testing.T) {
	const transcriptCanary = "LIGHTWEIGHT-TRANSCRIPT-CANARY-31be"
	const providerCanary = "LIGHTWEIGHT-PROVIDER-CANARY-f0a8"
	observedCore, logs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}
	providerErr := fmt.Errorf("provider failed with %s", providerCanary)
	llm := &failingSecondCallLLM{
		responses: []*llms.ContentResponse{toolCallResponse("call-1", "tool_a")},
		err:       providerErr,
	}
	ag := New(
		llm,
		&countingTestExecutor{},
		WithSessionCompactor(&fakeSessionCompactor{}),
		WithLogger(logger),
	)
	history := BuildHistory(transcriptCanary, transcriptCanary, nil)
	_, err := ag.Execute(t.Context(), &history)
	require.ErrorIs(t, err, providerErr)
	assert.NotContains(t, err.Error(), transcriptCanary)
	for _, entry := range logs.All() {
		assert.NotContains(t, entry.Message, transcriptCanary)
		assert.NotContains(t, entry.Message, providerCanary)
		assert.NotContains(t, entry.Message, "MessageContent (len=")
		for _, field := range entry.Context {
			value := fmt.Sprintf("%v", field.Interface)
			assert.NotContains(t, value, transcriptCanary)
			assert.NotContains(t, value, providerCanary)
		}
	}
}

func TestSessionLifecycle_FinalizerRunsOnExecutorPanic(t *testing.T) {
	llm := &mockLLM{responses: []*llms.ContentResponse{toolCallResponse("call-1", "tool_a")}}
	session := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
	ag := New(llm, panickingTestExecutor{}, WithSessionCompactor(session))
	history := BuildHistory("sys", "task", nil)
	assert.Panics(t, func() {
		_, _ = ag.Execute(t.Context(), &history)
	})
	assert.Equal(t, 1, session.finalizeCalls)
}

func TestSessionLifecycle_LegacyWorkingFailureStillDumpsHistory(t *testing.T) {
	observedCore, logs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}
	llm := &failingSecondCallLLM{
		responses: []*llms.ContentResponse{toolCallResponse("call-1", "tool_a")},
		err:       errors.New("provider failed"),
	}
	ag := New(llm, &countingTestExecutor{}, WithLogger(logger))
	history := BuildHistory("legacy-system", "legacy-user", nil)
	_, err := ag.Execute(t.Context(), &history)
	require.Error(t, err)
	found := false
	for _, entry := range logs.All() {
		if strings.Contains(entry.Message, "MessageContent (len=") {
			found = true
		}
	}
	assert.True(t, found, "legacy executions without a session compactor keep the diagnostic history dump")
}
