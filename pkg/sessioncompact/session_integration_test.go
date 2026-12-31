package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

type scriptedReply struct {
	response *llms.ContentResponse
	err      error
}

type recordingSessionModel struct {
	replies []scriptedReply
	calls   int
	seen    [][]llms.MessageContent
}

func (m *recordingSessionModel) GenerateContent(ctx context.Context, messages []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	index := m.calls
	m.calls++
	m.seen = append(m.seen, cloneMessages(messages))
	if index >= len(m.replies) {
		return textContentResponse("unexpected call"), nil
	}
	reply := m.replies[index]
	if reply.err != nil {
		return nil, reply.err
	}
	return reply.response, nil
}

func (m *recordingSessionModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("unexpected scalar model call")
}

type testToolExecutor struct {
	calls  int
	result string
}

type testRoundExecutor struct {
	rounds []lightweight.ToolRound
	bound  testToolExecutor
}

func (e *testRoundExecutor) ProcessToolCall(context.Context, llms.ToolCall) (any, error) {
	return nil, errors.New("unexpected unbound dispatch")
}

func (e *testRoundExecutor) BindToolRound(round lightweight.ToolRound) lightweight.ToolExecutor {
	e.rounds = append(e.rounds, lightweight.ToolRound{
		History: cloneMessages(round.History), ProtectedPrefix: round.ProtectedPrefix,
	})
	return &e.bound
}

func (e *testToolExecutor) ProcessToolCall(_ context.Context, tc llms.ToolCall) (interface{}, error) {
	e.calls++
	if tc.FunctionCall != nil && tc.FunctionCall.Name == contextstatus.ToolName {
		return "ok", nil
	}
	return e.result, nil
}

func textContentResponse(content string) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: content}}}
}

func toolCallResponseWithUsage(
	info map[string]any,
	callID, name, args string,
) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		GenerationInfo: info,
		ToolCalls: []llms.ToolCall{{
			ID:           callID,
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: args},
		}},
	}}}
}

func historyToolCallNames(history []llms.MessageContent) []string {
	names := make([]string, 0)
	for _, message := range history {
		for _, part := range message.Parts {
			if call, ok := part.(llms.ToolCall); ok && call.FunctionCall != nil {
				names = append(names, call.FunctionCall.Name)
			}
		}
	}
	return names
}

func logsContain(logs *observer.ObservedLogs, needle string) bool {
	for _, entry := range logs.All() {
		if strings.Contains(entry.Message, needle) {
			return true
		}
		for _, field := range entry.Context {
			if strings.Contains(fmt.Sprint(field.Interface), needle) {
				return true
			}
		}
	}
	return false
}

func TestSessionAgent_PreflightCompactsLongInitialForkBeforeFirstGenerate(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})

	static := sys(fixedWidth("STATIC", 40))
	pinned := human(fixedWidth("PINNED", 40))
	prior := human(fixedWidth("PRIOR-SUMMARY", 300))
	example := human(fixedWidth("EXAMPLE", 40))
	inh0 := human(fixedWidth("INH0", 1200))
	inh1 := assistantText(fixedWidth("INH1", 1200))
	inh2 := human(fixedWidth("INH2", 1200))
	agentSys := sys("AGENT")
	task := human(fixedWidth("TASK", 60))
	history := []llms.MessageContent{
		static, pinned, prior, example, inh0, inh1, inh2, agentSys, task,
	}
	layout := NewForkLayout(ForkCounts{
		ProtectedStatic: 1, ProtectedPinnedMemory: 1, EligiblePriorSummary: 1,
		ProtectedExamples: 1, EligibleInherited: 3, ProtectedTask: 2,
	})
	projection, err := planner.Project(ProjectionInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	require.GreaterOrEqual(t, projection.Forecast.SafeTokens, int64(limits.EffectiveTriggerTokens))

	candidate := []llms.MessageContent{
		static, pinned, example, human("GENERATED-INHERITED-SUMMARY"), agentSys, task,
	}
	candidateLayout := NewForkLayout(ForkCounts{
		ProtectedStatic: 1, ProtectedPinnedMemory: 1, EligiblePriorSummary: 0,
		ProtectedExamples: 1, EligibleInherited: 1, ProtectedTask: 2,
	})

	cleanupModel := &recordingSessionModel{replies: []scriptedReply{{
		response: &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			Content:        "cleanup",
			GenerationInfo: map[string]any{"PromptTokens": int64(99999)},
		}}},
	}}}
	var rewriteCalls int
	var captured RewriteInput
	rewriter := rewriteFunc(func(ctx context.Context, input RewriteInput) (RewriteResult, error) {
		rewriteCalls++
		captured = input
		_, _ = cleanupModel.GenerateContent(ctx, []llms.MessageContent{human("cleanup input")})
		return RewriteResult{
			History:          candidate,
			Layout:           candidateLayout,
			UnseenStart:      len(candidate),
			InheritedSummary: true,
		}, nil
	})
	session, err := NewSession(SessionConfig{
		Limits: limits, Calibration: state, Layout: layout,
		Shape: RequestShape{}, Rewriter: rewriter, Identity: "fork", ChatID: 7,
	})
	require.NoError(t, err)
	assert.Equal(t, len(history), session.WorkingStart())

	usage := map[string]any{"PromptTokens": int64(100)}
	model := &recordingSessionModel{replies: []scriptedReply{
		{response: toolCallResponseWithUsage(usage, "one", "read_file", "{}")},
		{response: toolCallResponseWithUsage(usage, "two", "search", "{}")},
		{response: &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			Content:        "done",
			GenerationInfo: usage,
		}}}},
	}}
	executor := &testRoundExecutor{}
	ag := lightweight.New(
		model,
		executor,
		lightweight.WithSessionCompactor(session),
		lightweight.WithParallelToolSubstrings([]string{"search"}),
	)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)
	assert.Equal(t, 1, rewriteCalls)
	assert.Equal(t, 1, cleanupModel.calls)
	require.Len(t, model.seen, 3)
	assert.Equal(t, candidate, model.seen[0], "the first working request must receive the compacted fork")
	require.Len(t, executor.rounds, 2)
	assert.Equal(t, 2, executor.bound.calls)
	assert.Equal(t, len(candidate), session.WorkingStart())
	for i, round := range executor.rounds {
		assert.Equal(t, len(candidate), round.ProtectedPrefix)
		assert.Equal(t, model.seen[i], round.History)
	}
	assert.Equal(t, len(candidate)+5, len(history))
	assert.NotContains(t, liveText(history), "INH0")
	assert.Equal(t, limits, captured.Plan.Limits)
	assert.GreaterOrEqual(t, captured.Plan.Before.Forecast.SafeTokens, int64(limits.EffectiveTriggerTokens))
	require.NotEmpty(t, captured.Plan.Regions)
	assert.Equal(t, RegionInherited, captured.Plan.Regions[0].Region)
	assert.Greater(t, captured.Plan.Regions[0].SummaryBudgetTokens, int64(0))
	assert.Equal(t, len(history)-1, session.unseenStart)

	stateAfter := session.estimator.State()
	assert.True(t, stateAfter.HasAnchor)
	assert.Equal(t, int64(100), stateAfter.AnchorTokens,
		"cleanup model usage must not update the working baseline")
}

func TestSessionAgent_NoToolsNilHookPlansAndObservesOnce(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	layout := NewMinimalLayout(2)
	initial := []llms.MessageContent{
		sys(fixedWidth("S", 30)),
		human(fixedWidth("TASK", 30)),
	}
	rewriteCalls := 0
	session, err := NewSession(SessionConfig{
		Limits: limits, Calibration: state, Layout: layout,
		Shape: RequestShape{},
		Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			rewriteCalls++
			return RewriteResult{}, nil
		}),
		Identity: "no-tools", ChatID: 7,
	})
	require.NoError(t, err)
	model := &recordingSessionModel{replies: []scriptedReply{{
		response: &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			Content:        "final answer",
			GenerationInfo: map[string]any{"PromptTokens": int64(40)},
		}}},
	}}}
	executor := &testToolExecutor{}
	ag := lightweight.New(
		model,
		executor,
		lightweight.WithCompactionHook(nil),
		lightweight.WithSessionCompactor(session),
	)
	history := cloneMessages(initial)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "final answer", resp.Choices[0].Content)
	assert.Equal(t, 1, model.calls, "a terminal answer never triggers another call for accounting")
	assert.Zero(t, rewriteCalls)
	assert.Zero(t, executor.calls)
	require.Len(t, history, 3)
	assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)

	stateAfter := session.estimator.State()
	assert.True(t, stateAfter.HasAnchor)
	assert.Equal(t, int64(40), stateAfter.AnchorTokens)
	assert.Equal(t, len(initial), session.unseenStart)
	assert.False(t, session.pending.valid)
}

func TestSessionAgent_PlansAfterToolsPairsUsageAndIncludesSyntheticStatus(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1400,
		TargetRatio: 0.50, TriggerRatio: 0.65, GenerationReserve: 200,
	})
	state := coldState()
	initial := []llms.MessageContent{
		sys(fixedWidth("S", 30)),
		human(fixedWidth("TASK", 300)),
	}
	layout := NewMinimalLayout(1)
	planner := mustPlanner(t, limits, state, RequestShape{})
	initialProjection, err := planner.Project(ProjectionInput{
		History: initial, Layout: layout, UnseenStart: len(initial),
	})
	require.NoError(t, err)

	responseOne := toolCallResponseWithUsage(
		map[string]any{
			"PromptTokens":     int64(160),
			"CompletionTokens": int64(1),
			"TotalTokens":      int64(80000),
		},
		"w1", "get_weather", "{}",
	)
	responseTwo := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		Content: "done",
		GenerationInfo: map[string]any{
			"PromptTokens":     int64(650),
			"CompletionTokens": int64(10),
			"TotalTokens":      int64(660),
		},
	}}}
	model := &recordingSessionModel{replies: []scriptedReply{
		{response: responseOne},
		{response: responseTwo},
	}}
	executor := &testToolExecutor{result: fixedWidth("RESULT", 1050)}

	var rewriteCalls int
	var captured RewriteInput
	rewriter := rewriteFunc(func(_ context.Context, input RewriteInput) (RewriteResult, error) {
		rewriteCalls++
		captured = input
		return RewriteResult{}, nil
	})
	session, err := NewSession(SessionConfig{
		Limits: limits, Calibration: state, Layout: layout,
		Shape: RequestShape{}, Rewriter: rewriter, Identity: "loop", ChatID: 7,
	})
	require.NoError(t, err)

	ag := lightweight.New(
		model,
		executor,
		lightweight.WithContextCapacity(100000),
		lightweight.WithSessionCompactor(session),
	)
	history := cloneMessages(initial)
	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)
	assert.Equal(t, 2, model.calls)
	require.Equal(t, 1, rewriteCalls, "planning runs after tool replies before the next request")
	require.Len(t, model.seen, 2)

	assert.True(t, captured.Plan.Calibration.HasAnchor)
	assert.Equal(t, initialProjection.TotalBytes, captured.Plan.Calibration.AnchorBytes,
		"first usage must pair with the initial submitted input, not appended messages")
	assert.Equal(t, int64(160), captured.Plan.Calibration.AnchorTokens)
	assert.Equal(t, len(initial), captured.UnseenStart, "the latest tool batch remains unseen until the next success")
	assert.Len(t, captured.History, 5)
	names := historyToolCallNames(captured.History)
	assert.Contains(t, names, "get_weather")
	assert.Contains(t, names, contextstatus.ToolName, "synthetic context_status calls must be in planning history")
	assert.Equal(t, captured.History, model.seen[1], "the next working request must be the planned history")
	assert.Equal(t, 6, len(history))

	stateAfter := session.estimator.State()
	assert.True(t, stateAfter.HasAnchor)
	assert.Equal(t, captured.Plan.Before.TotalBytes, stateAfter.AnchorBytes,
		"second usage must pair with the exact next submitted request")
	assert.Equal(t, int64(650), stateAfter.AnchorTokens)
	assert.Equal(t, 5, session.unseenStart, "a successful generation marks the submitted batch as seen")
}

func TestSessionAgent_ColdStartRejectionDoesNotRetryIdenticalInput(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	exactTotal := int64(math.Round(float64(limits.InputLimitTokens) / state.Density))
	history, layout := historyAtTotalBytes(t, planner, exactTotal)
	original := cloneMessages(history)

	providerErr := errors.New("provider rejected prompt length")
	model := &recordingSessionModel{replies: []scriptedReply{
		{err: providerErr},
		{response: textContentResponse("must not be called")},
	}}
	rewriteCalls := 0
	rewriter := rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
		rewriteCalls++
		return RewriteResult{}, nil
	})
	session, err := NewSession(SessionConfig{
		Limits: limits, Calibration: state, Layout: layout,
		Shape: RequestShape{}, Rewriter: rewriter, Identity: "cold", ChatID: 7,
	})
	require.NoError(t, err)
	ag := lightweight.New(
		model,
		&testToolExecutor{},
		lightweight.WithSessionCompactor(session),
	)

	_, err = ag.Execute(t.Context(), &history)
	require.ErrorIs(t, err, providerErr)
	assert.Equal(t, 1, model.calls)
	assert.Equal(t, 1, rewriteCalls)
	assert.Equal(t, original, history)

	_, err = ag.Execute(t.Context(), &history)
	require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
	assert.Equal(t, 1, model.calls, "a provider rejection must not retry the same oversized input")
	assert.Equal(t, 2, rewriteCalls, "hard overflow under suppression re-evaluates feasibility before refusal")
	assert.Equal(t, original, history)
	assert.False(t, session.pending.valid)
}

func TestSessionAgent_TerminalFailuresAfterToolsPreventGenerateWithoutTranscriptDump(t *testing.T) {
	const canary = "COMPACT-TRANSCRIPT-CANARY"
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1400,
		TargetRatio: 0.50, TriggerRatio: 0.65, GenerationReserve: 200,
	})
	state := coldState()
	layout := NewMinimalLayout(1)

	cases := []struct {
		name     string
		rewriter Rewriter
		want     error
	}{
		{
			name: "storage failure",
			rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{}, errors.Join(lightweight.ErrCompactionStorageFailed, errors.New("disk full"))
			}),
			want: lightweight.ErrCompactionStorageFailed,
		},
		{
			name: "cancellation from rewrite",
			rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{}, context.Canceled
			}),
			want: context.Canceled,
		},
		{
			name: "mandatory budget exhausted",
			rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{}, nil
			}),
			want: lightweight.ErrMandatoryBudgetExceeded,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			observedCore, logs := observer.New(zapcore.DebugLevel)
			logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}
			model := &recordingSessionModel{replies: []scriptedReply{
				{response: toolCallResponseWithUsage(nil, "w1", "get_weather", "{}")},
				{response: textContentResponse("must not be generated")},
			}}
			executor := &testToolExecutor{result: canary + fixedWidth("RESULT", 2900)}
			session, err := NewSession(SessionConfig{
				Limits: limits, Calibration: state, Layout: layout,
				Shape: RequestShape{}, Rewriter: tc.rewriter, Logger: logger,
				Identity: "terminal", ChatID: 7,
			})
			require.NoError(t, err)
			ag := lightweight.New(
				model,
				executor,
				lightweight.WithSessionCompactor(session),
				lightweight.WithLogger(logger),
			)
			history := []llms.MessageContent{
				sys(canary),
				human(canary),
			}

			_, err = ag.Execute(t.Context(), &history)
			require.Error(t, err)
			assert.ErrorIs(t, err, tc.want)
			assert.Equal(t, 1, model.calls, "terminal compaction failure must prevent the next generate")
			assert.Equal(t, 1, executor.calls, "the tool batch must execute exactly once")
			require.Len(t, history, 4, "assistant and tool response are appended once each")
			assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)
			assert.Equal(t, llms.ChatMessageTypeTool, history[3].Role)
			require.NotEmpty(t, logs.All(), "session failure logs must reach the real logger")
			assert.False(t, logsContain(logs, canary), "working history content must not be dumped to logs")
		})
	}
}
