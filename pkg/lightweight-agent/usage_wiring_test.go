package agent

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func usageTriple(prompt, completion, total int64) TokenUsage {
	return TokenUsage{
		PromptTokens:     prompt,
		CompletionTokens: completion,
		TotalTokens:      total,
	}
}

func usageToolResponse(info map[string]any, callID string) *llms.ContentResponse {
	resp := toolCallResponse(callID, "tool_a")
	resp.Choices[0].GenerationInfo = info
	return resp
}

func usageTextResponse(content string, info map[string]any) *llms.ContentResponse {
	resp := textResponse(content)
	resp.Choices[0].GenerationInfo = info
	return resp
}

// usageStep scripts one model call. before runs before the response is
// returned or the error is raised so tests can block or cancel the context.
type usageStep struct {
	before func(ctx context.Context)
	resp   *llms.ContentResponse
	err    error
	panic  string
}

type usageScriptedModel struct {
	steps []usageStep
	calls int
}

func (m *usageScriptedModel) GenerateContent(ctx context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	index := m.calls
	m.calls++
	if index >= len(m.steps) {
		return nil, fmt.Errorf("unexpected model call %d", index+1)
	}
	step := m.steps[index]
	if step.before != nil {
		step.before(ctx)
	}
	if step.panic != "" {
		panic(step.panic)
	}
	if step.err != nil {
		return nil, step.err
	}
	return step.resp, nil
}

func (m *usageScriptedModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("unexpected scalar model call")
}

type usageInlineOperation struct{}

func (usageInlineOperation) Generate(context.Context, SingleGenerationRequest) (*llms.ContentResponse, error) {
	return nil, errors.New("inline operation must not be executed by the stub")
}

type usageCountingCompactor struct {
	*fakeSessionCompactor
	count       int
	inlineCalls int
	onBefore    func(c *usageCountingCompactor, call int, history *[]llms.MessageContent) error
}

func (c *usageCountingCompactor) CompactionCount() int {
	return c.count
}

func (c *usageCountingCompactor) BeforeRequest(ctx context.Context, history *[]llms.MessageContent) error {
	if err := c.fakeSessionCompactor.BeforeRequest(ctx, history); err != nil {
		return err
	}
	if c.onBefore != nil {
		return c.onBefore(c, c.beforeCalls, history)
	}
	return nil
}

func (c *usageCountingCompactor) BeforeRequestWithSingleGeneration(ctx context.Context, history *[]llms.MessageContent, _ SingleGenerationOperation) error {
	c.inlineCalls++
	if c.onBefore != nil {
		return c.onBefore(c, c.inlineCalls, history)
	}
	return nil
}

type usageCountSpyCompactor struct {
	*fakeSessionCompactor
	count int
	reads int
}

func (c *usageCountSpyCompactor) CompactionCount() int {
	c.reads++
	return c.count
}

type usageOrdinaryOnlyCompactor struct {
	*fakeSessionCompactor
	count int
}

func (c *usageOrdinaryOnlyCompactor) CompactionCount() int {
	return c.count
}

func TestUsageWiring_ToolLoopLastObservationWins(t *testing.T) {
	responseOne := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		GenerationInfo:   usageMap(10000, 1000, 11000),
		ReasoningContent: "reason-1",
		ToolCalls: []llms.ToolCall{{
			ID:           "call-1",
			FunctionCall: &llms.FunctionCall{Name: "tool_a", Arguments: "{}"},
		}},
	}}}
	responseTwo := usageToolResponse(usageMap(12000, 1000, 13000), "call-2")
	responseThree := usageTextResponse("done", usageMap(14000, 1000, 15000))

	model := &recLLM{responses: []*llms.ContentResponse{responseOne, responseTwo, responseThree}}
	executor := &countingTestExecutor{}
	collector := &UsageCollector{}
	ag := New(model, executor, WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Same(t, responseThree, resp)
	require.Equal(t, ExecutionUsage{
		Current: TokenUsage{PromptTokens: 14000, CompletionTokens: 1000, TotalTokens: 15000},
	}, collector.Snapshot())
	assert.Len(t, model.seen, 3)
	assert.Equal(t, 2, executor.calls)
	require.Len(t, history, 7)
	assert.Equal(t, "reason-1", history[2].ReasoningContent)
}

func TestUsageWiring_ToolLoopContextStatusParity(t *testing.T) {
	run := func(collector *UsageCollector) (*statusExecutor, []llms.MessageContent) {
		responseOne := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			GenerationInfo: usageMap(50000, 22000, 72000),
			ToolCalls: []llms.ToolCall{{
				ID:           "call-1",
				FunctionCall: &llms.FunctionCall{Name: "tool_a", Arguments: "{}"},
			}},
		}}}
		responseTwo := usageTextResponse("done", usageMap(60000, 20000, 80000))
		model := &recLLM{responses: []*llms.ContentResponse{responseOne, responseTwo}}
		executor := &statusExecutor{}
		options := []Option{WithContextCapacity(100000)}
		if collector != nil {
			options = append(options, WithUsageCollector(collector))
		}
		ag := New(model, executor, options...)
		history := BuildHistory("sys", "task", nil)
		resp, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.Equal(t, "done", resp.Choices[0].Content)
		return executor, history
	}

	controlExec, controlHistory := run(nil)
	collector := &UsageCollector{}
	testExec, testHistory := run(collector)

	require.Equal(t, assistantStatusCounts(controlHistory), assistantStatusCounts(testHistory))
	assert.Equal(t, totalStatusCalls(controlHistory), totalStatusCalls(testHistory))
	assert.Positive(t, totalStatusCalls(controlHistory), "scenario must inject a synthetic status call")
	require.Len(t, testExec.calls, len(controlExec.calls))

	controlSnaps := make([]contextstatus.Snapshot, 0, len(controlExec.calls))
	testSnaps := make([]contextstatus.Snapshot, 0, len(testExec.calls))
	for i := range controlExec.calls {
		assert.Equal(t, controlExec.calls[i].name, testExec.calls[i].name)
		controlSnaps = append(controlSnaps, controlExec.calls[i].snap)
		testSnaps = append(testSnaps, testExec.calls[i].snap)
	}
	assert.Equal(t, controlSnaps, testSnaps)
	assert.Equal(t, len(controlHistory), len(testHistory))

	require.Equal(t, ExecutionUsage{
		Current: TokenUsage{PromptTokens: 60000, CompletionTokens: 20000, TotalTokens: 80000},
	}, collector.Snapshot())
}

func TestUsageWiring_ToolLoopNoCompactionRun(t *testing.T) {
	usageA := usageMap(100, 10, 110)
	usageB := usageMap(200, 20, 220)
	model := &recLLM{responses: []*llms.ContentResponse{
		usageToolResponse(usageA, "call-1"),
		usageTextResponse("done", usageB),
	}}
	executor := &countingTestExecutor{}
	collector := &UsageCollector{}
	ag := New(model, executor, WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)
	require.Equal(t, ExecutionUsage{Current: usageTriple(200, 20, 220)}, collector.Snapshot())
	assert.Equal(t, 1, executor.calls)
	require.Len(t, history, 5)
}

func TestUsageWiring_PreflightCountWindow(t *testing.T) {
	sentinel := errors.New("preflight failed")
	usageA := usageMap(100, 10, 110)
	usageB := usageMap(200, 20, 220)
	usageC := usageMap(400, 40, 440)
	tripleA := usageTriple(100, 10, 110)
	tripleB := usageTriple(200, 20, 220)
	tripleC := usageTriple(400, 40, 440)

	cases := []struct {
		name           string
		inline         bool
		responses      []*llms.ContentResponse
		onPreflight    func(call int, c *usageCountingCompactor, history *[]llms.MessageContent) error
		wantPreflights int
		wantCompacted  TokenUsage
		wantCurrent    TokenUsage
		wantErr        error
		wantModelCalls int
		wantExecCalls  int
		wantHistoryLen int
	}{
		{
			name: "ordinary once per request",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageToolResponse(usageB, "call-2"),
				usageTextResponse("done", usageC),
			},
			wantPreflights: 3,
			wantCurrent:    tripleC,
			wantModelCalls: 3,
			wantExecCalls:  2,
			wantHistoryLen: 7,
		},
		{
			name:   "inline once per request",
			inline: true,
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageToolResponse(usageB, "call-2"),
				usageTextResponse("done", usageC),
			},
			wantPreflights: 3,
			wantCurrent:    tripleC,
			wantModelCalls: 3,
			wantExecCalls:  2,
			wantHistoryLen: 7,
		},
		{
			name: "commit before second request",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageTextResponse("done", usageB),
			},
			onPreflight: func(call int, c *usageCountingCompactor, _ *[]llms.MessageContent) error {
				if call == 2 {
					c.count++
				}
				return nil
			},
			wantPreflights: 2,
			wantCompacted:  tripleA,
			wantCurrent:    tripleB,
			wantModelCalls: 2,
			wantExecCalls:  1,
			wantHistoryLen: 5,
		},
		{
			name:   "inline commit before second request",
			inline: true,
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageTextResponse("done", usageB),
			},
			onPreflight: func(call int, c *usageCountingCompactor, _ *[]llms.MessageContent) error {
				if call == 2 {
					c.count++
				}
				return nil
			},
			wantPreflights: 2,
			wantCompacted:  tripleA,
			wantCurrent:    tripleB,
			wantModelCalls: 2,
			wantExecCalls:  1,
			wantHistoryLen: 5,
		},
		{
			name: "multiple sequential commits",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageToolResponse(usageB, "call-2"),
				usageTextResponse("done", usageC),
			},
			onPreflight: func(call int, c *usageCountingCompactor, _ *[]llms.MessageContent) error {
				if call == 2 || call == 3 {
					c.count++
				}
				return nil
			},
			wantPreflights: 3,
			wantCompacted:  usageTriple(300, 30, 330),
			wantCurrent:    tripleC,
			wantModelCalls: 3,
			wantExecCalls:  2,
			wantHistoryLen: 7,
		},
		{
			name: "count jump closes once",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageTextResponse("done", usageB),
			},
			onPreflight: func(call int, c *usageCountingCompactor, _ *[]llms.MessageContent) error {
				if call == 2 {
					c.count += 2
				}
				return nil
			},
			wantPreflights: 2,
			wantCompacted:  tripleA,
			wantCurrent:    tripleB,
			wantModelCalls: 2,
			wantExecCalls:  1,
			wantHistoryLen: 5,
		},
		{
			name: "count decrease does not close",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageTextResponse("done", usageB),
			},
			onPreflight: func(call int, c *usageCountingCompactor, _ *[]llms.MessageContent) error {
				if call == 2 {
					c.count--
				}
				return nil
			},
			wantPreflights: 2,
			wantCurrent:    tripleB,
			wantModelCalls: 2,
			wantExecCalls:  1,
			wantHistoryLen: 5,
		},
		{
			name: "unchanged message count with commit",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageTextResponse("done", usageB),
			},
			onPreflight: func(call int, c *usageCountingCompactor, history *[]llms.MessageContent) error {
				if call == 2 {
					(*history)[1] = llms.TextParts(llms.ChatMessageTypeHuman, "rewritten-in-place")
					c.count++
				}
				return nil
			},
			wantPreflights: 2,
			wantCompacted:  tripleA,
			wantCurrent:    tripleB,
			wantModelCalls: 2,
			wantExecCalls:  1,
			wantHistoryLen: 5,
		},
		{
			name: "fallback rewrite without commit",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
				usageTextResponse("done", usageB),
			},
			onPreflight: func(call int, c *usageCountingCompactor, history *[]llms.MessageContent) error {
				if call == 2 {
					(*history)[1] = llms.TextParts(llms.ChatMessageTypeHuman, "fallback")
				}
				return nil
			},
			wantPreflights: 2,
			wantCurrent:    tripleB,
			wantModelCalls: 2,
			wantExecCalls:  1,
			wantHistoryLen: 5,
		},
		{
			name: "commit then preflight error",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
			},
			onPreflight: func(call int, c *usageCountingCompactor, _ *[]llms.MessageContent) error {
				if call == 2 {
					c.count++
					return sentinel
				}
				return nil
			},
			wantPreflights: 2,
			wantCompacted:  tripleA,
			wantErr:        sentinel,
			wantModelCalls: 1,
			wantExecCalls:  1,
			wantHistoryLen: 4,
		},
		{
			name: "preflight error without commit",
			responses: []*llms.ContentResponse{
				usageToolResponse(usageA, "call-1"),
			},
			onPreflight: func(call int, c *usageCountingCompactor, _ *[]llms.MessageContent) error {
				if call == 2 {
					return sentinel
				}
				return nil
			},
			wantPreflights: 2,
			wantCurrent:    tripleA,
			wantErr:        sentinel,
			wantModelCalls: 1,
			wantExecCalls:  1,
			wantHistoryLen: 4,
		},
		{
			name: "initial commit with no observation yet",
			responses: []*llms.ContentResponse{
				usageTextResponse("done", usageA),
			},
			onPreflight: func(call int, c *usageCountingCompactor, _ *[]llms.MessageContent) error {
				if call == 1 {
					c.count++
				}
				return nil
			},
			wantPreflights: 1,
			wantCurrent:    tripleA,
			wantModelCalls: 1,
			wantHistoryLen: 3,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			compactor := &usageCountingCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
			if tc.onPreflight != nil {
				onPreflight := tc.onPreflight
				compactor.onBefore = func(c *usageCountingCompactor, call int, history *[]llms.MessageContent) error {
					return onPreflight(call, c, history)
				}
			}
			model := &recLLM{responses: tc.responses}
			executor := &countingTestExecutor{}
			collector := &UsageCollector{}
			ag := New(model, executor, WithSessionCompactor(compactor), WithUsageCollector(collector))
			history := BuildHistory("sys", "task", nil)

			var (
				resp *llms.ContentResponse
				err  error
			)
			if tc.inline {
				operation := func(run func(SingleGenerationOperation) error) error {
					return run(usageInlineOperation{})
				}
				resp, err = ag.ExecuteWithSingleGeneration(t.Context(), &history, operation)
			} else {
				resp, err = ag.Execute(t.Context(), &history)
			}

			if tc.wantErr != nil {
				require.ErrorIs(t, err, tc.wantErr)
				assert.Nil(t, resp)
			} else {
				require.NoError(t, err)
				require.NotNil(t, resp)
			}
			if tc.inline {
				assert.Equal(t, tc.wantPreflights, compactor.inlineCalls)
				assert.Zero(t, compactor.beforeCalls)
			} else {
				assert.Equal(t, tc.wantPreflights, compactor.beforeCalls)
				assert.Zero(t, compactor.inlineCalls)
			}
			assert.Equal(t, ExecutionUsage{Compacted: tc.wantCompacted, Current: tc.wantCurrent}, collector.Snapshot())
			assert.Equal(t, tc.wantModelCalls, len(model.seen))
			assert.Equal(t, tc.wantExecCalls, executor.calls)
			if tc.wantHistoryLen > 0 {
				assert.Len(t, history, tc.wantHistoryLen)
			}
		})
	}
}

func TestUsageWiring_CompactionCountReadsOnlyWithCollector(t *testing.T) {
	buildScript := func() []*llms.ContentResponse {
		return []*llms.ContentResponse{
			usageToolResponse(usageMap(100, 10, 110), "call-1"),
			usageTextResponse("done", usageMap(200, 20, 220)),
		}
	}

	t.Run("collector present reads before and after each preflight", func(t *testing.T) {
		compactor := &usageCountSpyCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		collector := &UsageCollector{}
		ag := New(&recLLM{responses: buildScript()}, &countingTestExecutor{},
			WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		assert.Equal(t, 4, compactor.reads)
	})

	t.Run("omitted collector does not read count", func(t *testing.T) {
		compactor := &usageCountSpyCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		ag := New(&recLLM{responses: buildScript()}, &countingTestExecutor{}, WithSessionCompactor(compactor))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		assert.Zero(t, compactor.reads)
	})

	t.Run("nil collector does not read count", func(t *testing.T) {
		compactor := &usageCountSpyCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		ag := New(&recLLM{responses: buildScript()}, &countingTestExecutor{},
			WithSessionCompactor(compactor), WithUsageCollector(nil))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		assert.Zero(t, compactor.reads)
	})

	t.Run("direct single generation does not read count", func(t *testing.T) {
		compactor := &usageCountSpyCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		collector := &UsageCollector{}
		model := &recLLM{responses: []*llms.ContentResponse{
			usageTextResponse("done", usageMap(100, 10, 110)),
		}}
		ag := New(model, &countingTestExecutor{},
			WithSingleGeneration(), WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		assert.Zero(t, compactor.reads)
	})
}

func TestUsageWiring_PreflightInlineUnsupportedFallsBackToOrdinary(t *testing.T) {
	compactor := &usageOrdinaryOnlyCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
	model := &recLLM{responses: []*llms.ContentResponse{
		usageToolResponse(usageMap(100, 10, 110), "call-1"),
		usageToolResponse(usageMap(200, 20, 220), "call-2"),
		usageTextResponse("done", usageMap(400, 40, 440)),
	}}
	executor := &countingTestExecutor{}
	collector := &UsageCollector{}
	ag := New(model, executor, WithSessionCompactor(compactor), WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)
	operationCalls := 0
	operation := func(func(SingleGenerationOperation) error) error {
		operationCalls++
		return nil
	}

	resp, err := ag.ExecuteWithSingleGeneration(t.Context(), &history, operation)
	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, 3, compactor.beforeCalls)
	assert.Zero(t, operationCalls, "an unsupported inline variant must not consume the operation")
	require.Equal(t, ExecutionUsage{Current: usageTriple(400, 40, 440)}, collector.Snapshot())
	assert.Equal(t, 2, executor.calls)
}

func TestUsageWiring_CompatibilityWithoutOptionalMethod(t *testing.T) {
	usageA := usageMap(100, 10, 110)
	usageB := usageMap(200, 20, 220)
	var compactor *fakeSessionCompactor
	compactor = &fakeSessionCompactor{beforeFunc: func(_ context.Context, history *[]llms.MessageContent) error {
		if compactor.beforeCalls == 2 {
			*history = []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeSystem, "rewritten")}
		}
		return nil
	}}
	collector := &UsageCollector{}
	model := &recLLM{responses: []*llms.ContentResponse{
		usageToolResponse(usageA, "call-1"),
		usageTextResponse("done", usageB),
	}}
	ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)
	require.Equal(t, ExecutionUsage{Current: usageTriple(200, 20, 220)}, collector.Snapshot())
	assert.Equal(t, 2, compactor.beforeCalls)
}

func TestUsageWiring_CompatibilityLegacyHook(t *testing.T) {
	usageA := usageMap(100, 10, 110)
	usageB := usageMap(200, 20, 220)
	var calls []hookCall
	collector := &UsageCollector{}
	model := &recLLM{responses: []*llms.ContentResponse{
		usageToolResponse(usageA, "call-1"),
		usageTextResponse("done", usageB),
	}}
	ag := New(model, &countingTestExecutor{},
		WithCompactionHook(recordingHook(&calls, nil)), WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)
	require.Len(t, calls, 1)
	require.Equal(t, ExecutionUsage{Current: usageTriple(200, 20, 220)}, collector.Snapshot())
}

func TestUsageWiring_CompatibilityOmittedAndNilCollector(t *testing.T) {
	run := func(options ...Option) (*llms.ContentResponse, []llms.MessageContent, [][]llms.MessageContent, int) {
		model := &recLLM{responses: []*llms.ContentResponse{
			usageToolResponse(usageMap(100, 10, 110), "call-1"),
			usageTextResponse("done", usageMap(200, 20, 220)),
		}}
		executor := &countingTestExecutor{}
		ag := New(model, executor, options...)
		history := BuildHistory("sys", "task", nil)
		resp, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		return resp, history, model.seen, executor.calls
	}

	omittedResp, omittedHistory, omittedSeen, omittedCalls := run()
	nilResp, nilHistory, nilSeen, nilCalls := run(WithUsageCollector(nil))

	assert.Equal(t, omittedResp, nilResp)
	assert.Equal(t, omittedHistory, nilHistory)
	assert.Equal(t, omittedSeen, nilSeen)
	assert.Equal(t, omittedCalls, nilCalls)
}

func TestUsageWiring_CompatibilityDirectSingleGeneration(t *testing.T) {
	response := &llms.ContentResponse{Choices: []*llms.ContentChoice{
		{
			Content:        "first",
			GenerationInfo: usageMap(100, 10, 110),
			ToolCalls: []llms.ToolCall{{
				ID:           "call-1",
				FunctionCall: &llms.FunctionCall{Name: "tool_a", Arguments: "{}"},
			}},
		},
		{
			Content:        "second",
			GenerationInfo: usageMap(200, 20, 220),
		},
	}}
	model := &recLLM{responses: []*llms.ContentResponse{response}}
	executor := &countingTestExecutor{}
	compactor := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
	collector := &UsageCollector{}
	ag := New(model, executor,
		WithSingleGeneration(), WithSessionCompactor(compactor), WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)
	before := append([]llms.MessageContent(nil), history...)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Same(t, response, resp)
	assert.Equal(t, before, history)
	assert.Zero(t, executor.calls)
	assert.Zero(t, compactor.beforeCalls)
	assert.Zero(t, compactor.observeCalls)
	assert.Zero(t, compactor.finalizeCalls)
	require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
}

func TestUsageWiring_FinalizerTiming(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		compactor := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		collector := &UsageCollector{}
		model := &recLLM{responses: []*llms.ContentResponse{
			usageToolResponse(usageMap(100, 10, 110), "call-1"),
			usageTextResponse("done", usageMap(200, 20, 220)),
		}}
		ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		assert.Equal(t, 1, compactor.finalizeCalls)
		require.Equal(t, ExecutionUsage{Current: usageTriple(200, 20, 220)}, collector.Snapshot())
	})

	t.Run("working error", func(t *testing.T) {
		sentinel := errors.New("working failed")
		compactor := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{
			{resp: usageToolResponse(usageMap(100, 10, 110), "call-1")},
			{err: sentinel},
		}}
		ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, sentinel)
		assert.Equal(t, 1, compactor.finalizeCalls)
		require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
	})

	t.Run("working panic", func(t *testing.T) {
		compactor := &finalizingSessionCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{{panic: "finalizer panic canary"}}}
		ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)
		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, ErrModelPanic)
		assert.Equal(t, 1, compactor.finalizeCalls)
		require.Equal(t, ExecutionUsage{}, collector.Snapshot())
	})
}

func TestUsageWiring_ObserveResponseErrorRetainsUsage(t *testing.T) {
	sentinel := errors.New("observation rejected")
	collector := &UsageCollector{}
	compactor := &fakeSessionCompactor{
		observeFunc: func(_ context.Context, observation ResponseObservation) error {
			require.Equal(t, usageTriple(100, 10, 110), collector.Snapshot().Current,
				"usage must be observed before SessionCompactor.ObserveResponse")
			require.Equal(t, usageMap(100, 10, 110), observation.GenerationInfo)
			return sentinel
		},
	}
	model := &recLLM{responses: []*llms.ContentResponse{
		usageTextResponse("done", usageMap(100, 10, 110)),
	}}
	ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)
	before := append([]llms.MessageContent(nil), history...)

	_, err := ag.Execute(t.Context(), &history)
	require.ErrorIs(t, err, sentinel)
	assert.Contains(t, err.Error(), "session response observation failed")
	assert.Equal(t, before, history)
	require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
}

func TestUsageWiring_LaterModelFailureRetainsPriorUsage(t *testing.T) {
	sentinel := errors.New("provider failed")
	collector := &UsageCollector{}
	model := &usageScriptedModel{steps: []usageStep{
		{resp: usageToolResponse(usageMap(100, 10, 110), "call-1")},
		{err: sentinel},
	}}
	executor := &countingTestExecutor{}
	ag := New(model, executor, WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)

	_, err := ag.Execute(t.Context(), &history)
	require.ErrorIs(t, err, sentinel)
	assert.Contains(t, err.Error(), "process failed in toolCallHandler")
	assert.Equal(t, 2, model.calls)
	assert.Equal(t, 1, executor.calls)
	assert.Len(t, history, 4)
	require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
}

func TestUsageWiring_ModelPanicRecovery(t *testing.T) {
	t.Run("first call panic", func(t *testing.T) {
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{{panic: "panic canary"}}}
		ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, ErrModelPanic)
		require.Equal(t, ExecutionUsage{}, collector.Snapshot())
		assert.Equal(t, 1, model.calls)
	})

	t.Run("second call panic retains prior usage", func(t *testing.T) {
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{
			{resp: usageToolResponse(usageMap(100, 10, 110), "call-1")},
			{panic: "panic canary"},
		}}
		executor := &countingTestExecutor{}
		ag := New(model, executor, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, ErrModelPanic)
		require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
		assert.Equal(t, 2, model.calls)
		assert.Equal(t, 1, executor.calls)
	})
}

func TestUsageWiring_NoChoices(t *testing.T) {
	t.Run("first call", func(t *testing.T) {
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{{resp: &llms.ContentResponse{}}}}
		ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, ErrNoContent)
		require.Equal(t, ExecutionUsage{}, collector.Snapshot())
	})

	t.Run("follow-up retains prior usage", func(t *testing.T) {
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{
			{resp: usageToolResponse(usageMap(100, 10, 110), "call-1")},
			{resp: &llms.ContentResponse{}},
		}}
		ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, ErrNoContent)
		require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
	})
}

func TestUsageWiring_Cancellation(t *testing.T) {
	t.Run("canceled before model", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{
			{resp: usageTextResponse("never", usageMap(100, 10, 110))},
		}}
		ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(ctx, &history)
		require.ErrorIs(t, err, ErrContextCancelled)
		require.ErrorIs(t, err, context.Canceled)
		require.Equal(t, ExecutionUsage{}, collector.Snapshot())
		assert.Zero(t, model.calls)
	})

	t.Run("canceled before next model retains prior usage", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		var compactor *fakeSessionCompactor
		compactor = &fakeSessionCompactor{beforeFunc: func(context.Context, *[]llms.MessageContent) error {
			if compactor.beforeCalls == 2 {
				cancel()
			}
			return nil
		}}
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{
			{resp: usageToolResponse(usageMap(100, 10, 110), "call-1")},
			{resp: usageTextResponse("never", usageMap(200, 20, 220))},
		}}
		ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(ctx, &history)
		require.ErrorIs(t, err, ErrContextCancelled)
		require.ErrorIs(t, err, context.Canceled)
		require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
		assert.Equal(t, 1, model.calls)
	})

	t.Run("model cancels context on first response", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{{
			before: func(context.Context) { cancel() },
			resp:   usageTextResponse("done", usageMap(100, 10, 110)),
		}}}
		ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(ctx, &history)
		require.ErrorIs(t, err, ErrContextCancelled)
		require.ErrorIs(t, err, context.Canceled)
		require.Equal(t, ExecutionUsage{}, collector.Snapshot())
		assert.Equal(t, 1, model.calls)
		assert.Len(t, history, 2)
	})

	t.Run("model cancels context after prior observation", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{
			{resp: usageToolResponse(usageMap(100, 10, 110), "call-1")},
			{
				before: func(context.Context) { cancel() },
				resp:   usageTextResponse("done", usageMap(200, 20, 220)),
			},
		}}
		ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(ctx, &history)
		require.ErrorIs(t, err, ErrContextCancelled)
		require.ErrorIs(t, err, context.Canceled)
		require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
		assert.Equal(t, 2, model.calls)
	})
}

func TestUsageWiring_FirstChoiceOnly(t *testing.T) {
	response := &llms.ContentResponse{Choices: []*llms.ContentChoice{
		{Content: "primary", GenerationInfo: usageMap(100, 10, 110)},
		{Content: "secondary", GenerationInfo: usageMap(200, 20, 220)},
	}}
	collector := &UsageCollector{}
	model := &usageScriptedModel{steps: []usageStep{{resp: response}}}
	ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Same(t, response, resp)
	require.Equal(t, ExecutionUsage{Current: usageTriple(100, 10, 110)}, collector.Snapshot())
}

func TestUsageWiring_ErrorIdentity(t *testing.T) {
	sentinel := errors.New("identity sentinel")

	t.Run("provider error on initial call", func(t *testing.T) {
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{{err: sentinel}}}
		ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, sentinel)
		assert.Equal(t, sentinel, err)
	})

	t.Run("preflight error on initial call", func(t *testing.T) {
		compactor := &usageCountingCompactor{
			fakeSessionCompactor: &fakeSessionCompactor{},
			onBefore: func(_ *usageCountingCompactor, call int, _ *[]llms.MessageContent) error {
				if call == 1 {
					return sentinel
				}
				return nil
			},
		}
		collector := &UsageCollector{}
		model := &recLLM{responses: []*llms.ContentResponse{textResponse("never")}}
		ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, sentinel)
		assert.Equal(t, sentinel, err)
		require.Equal(t, ExecutionUsage{}, collector.Snapshot())
	})

	t.Run("preflight error inside tool loop", func(t *testing.T) {
		compactor := &usageCountingCompactor{
			fakeSessionCompactor: &fakeSessionCompactor{},
			onBefore: func(_ *usageCountingCompactor, call int, _ *[]llms.MessageContent) error {
				if call == 2 {
					return sentinel
				}
				return nil
			},
		}
		collector := &UsageCollector{}
		model := &recLLM{responses: []*llms.ContentResponse{
			usageToolResponse(usageMap(100, 10, 110), "call-1"),
		}}
		ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, sentinel)
		assert.Contains(t, err.Error(), "process failed in toolCallHandler")
	})

	t.Run("observe response error wrap", func(t *testing.T) {
		compactor := &fakeSessionCompactor{
			observeFunc: func(context.Context, ResponseObservation) error { return sentinel },
		}
		collector := &UsageCollector{}
		model := &recLLM{responses: []*llms.ContentResponse{
			usageTextResponse("done", usageMap(100, 10, 110)),
		}}
		ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, sentinel)
		assert.Contains(t, err.Error(), "session response observation failed")
	})

	t.Run("provider error inside tool loop", func(t *testing.T) {
		collector := &UsageCollector{}
		model := &usageScriptedModel{steps: []usageStep{
			{resp: usageToolResponse(usageMap(100, 10, 110), "call-1")},
			{err: sentinel},
		}}
		ag := New(model, &countingTestExecutor{}, WithUsageCollector(collector))
		history := BuildHistory("sys", "task", nil)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, sentinel)
		assert.Contains(t, err.Error(), "process failed in toolCallHandler")
	})
}

func TestUsageWiring_ConcurrentSnapshotsAcrossSegmentClose(t *testing.T) {
	usageA := usageTriple(1, 10, 100)
	usageB := usageTriple(2, 20, 220)
	committed := make(chan struct{})
	releasePreflight := make(chan struct{})
	modelEntered := make(chan struct{})
	releaseModel := make(chan struct{})

	model := &usageScriptedModel{steps: []usageStep{
		{resp: usageToolResponse(usageMap(usageA.PromptTokens, usageA.CompletionTokens, usageA.TotalTokens), "call-1")},
		{
			before: func(context.Context) {
				close(modelEntered)
				<-releaseModel
			},
			resp: usageTextResponse("done", usageMap(usageB.PromptTokens, usageB.CompletionTokens, usageB.TotalTokens)),
		},
	}}
	compactor := &usageCountingCompactor{fakeSessionCompactor: &fakeSessionCompactor{}}
	compactor.onBefore = func(c *usageCountingCompactor, call int, _ *[]llms.MessageContent) error {
		if call == 2 {
			c.count++
			close(committed)
			<-releasePreflight
		}
		return nil
	}
	collector := &UsageCollector{}
	ag := New(model, &countingTestExecutor{}, WithSessionCompactor(compactor), WithUsageCollector(collector))
	history := BuildHistory("sys", "task", nil)
	execErr := make(chan error, 1)
	go func() {
		_, err := ag.Execute(t.Context(), &history)
		execErr <- err
	}()

	legal := func(got ExecutionUsage) bool {
		return got == ExecutionUsage{} ||
			got == ExecutionUsage{Current: usageA} ||
			got == ExecutionUsage{Compacted: usageA} ||
			got == ExecutionUsage{Compacted: usageA, Current: usageB}
	}

	active := make(chan struct{})
	firstActive := make(chan struct{})
	done := make(chan struct{})
	var firstOnce sync.Once
	var snapshots atomic.Int64
	var readers sync.WaitGroup
	for range 4 {
		readers.Go(func() {
			for {
				select {
				case <-active:
					got := collector.Snapshot()
					snapshots.Add(1)
					assert.Truef(t, legal(got), "snapshot = %+v is not a complete state", got)
					firstOnce.Do(func() { close(firstActive) })
				case <-done:
					return
				}
			}
		})
	}

	<-committed
	require.Equal(t, ExecutionUsage{Current: usageA}, collector.Snapshot())
	close(active)
	<-firstActive
	close(releasePreflight)
	<-modelEntered
	require.Equal(t, ExecutionUsage{Compacted: usageA}, collector.Snapshot())
	close(releaseModel)
	require.NoError(t, <-execErr)
	require.Equal(t, ExecutionUsage{Compacted: usageA, Current: usageB}, collector.Snapshot())
	close(done)
	readers.Wait()
	assert.Greater(t, snapshots.Load(), int64(0))

	snap := collector.Snapshot()
	snap.Compacted.PromptTokens = 9999
	snap.Current.TotalTokens = 9999
	require.Equal(t, ExecutionUsage{Compacted: usageA, Current: usageB}, collector.Snapshot())

	t.Run("independent collectors", func(t *testing.T) {
		usageX := usageTriple(3, 30, 330)
		usageY := usageTriple(4, 40, 440)
		firstCollector := &UsageCollector{}
		secondCollector := &UsageCollector{}
		firstAgent := New(&usageScriptedModel{steps: []usageStep{
			{resp: usageTextResponse("x", usageMap(usageX.PromptTokens, usageX.CompletionTokens, usageX.TotalTokens))},
		}}, &countingTestExecutor{}, WithUsageCollector(firstCollector))
		secondAgent := New(&usageScriptedModel{steps: []usageStep{
			{resp: usageTextResponse("y", usageMap(usageY.PromptTokens, usageY.CompletionTokens, usageY.TotalTokens))},
		}}, &countingTestExecutor{}, WithUsageCollector(secondCollector))
		firstHistory := BuildHistory("sys", "one", nil)
		secondHistory := BuildHistory("sys", "two", nil)

		errorsCh := make(chan error, 2)
		var wg sync.WaitGroup
		wg.Go(func() {
			_, err := firstAgent.Execute(t.Context(), &firstHistory)
			errorsCh <- err
		})
		wg.Go(func() {
			_, err := secondAgent.Execute(t.Context(), &secondHistory)
			errorsCh <- err
		})
		wg.Wait()
		require.NoError(t, <-errorsCh)
		require.NoError(t, <-errorsCh)
		require.Equal(t, ExecutionUsage{Current: usageX}, firstCollector.Snapshot())
		require.Equal(t, ExecutionUsage{Current: usageY}, secondCollector.Snapshot())
	})
}
