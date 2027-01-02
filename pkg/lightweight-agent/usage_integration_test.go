package agent_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func usageIntInfo(prompt, completion, total int64) map[string]any {
	return map[string]any{
		"PromptTokens":     prompt,
		"CompletionTokens": completion,
		"TotalTokens":      total,
	}
}

func usageIntTriple(prompt, completion, total int64) lightweight.TokenUsage {
	return lightweight.TokenUsage{
		PromptTokens:     prompt,
		CompletionTokens: completion,
		TotalTokens:      total,
	}
}

func usageIntToolResponse(info map[string]any, id string) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		GenerationInfo: info,
		ToolCalls: []llms.ToolCall{{
			ID:           id,
			FunctionCall: &llms.FunctionCall{Name: "tool_a", Arguments: "{}"},
		}},
	}}}
}

func usageIntTextResponse(content string, info map[string]any) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		Content:        content,
		GenerationInfo: info,
	}}}
}

func usageIntSteps(responses ...*llms.ContentResponse) []usageIntStep {
	steps := make([]usageIntStep, len(responses))
	for i, resp := range responses {
		steps[i] = usageIntStep{resp: resp}
	}
	return steps
}

type usageIntStep struct {
	before func(context.Context)
	resp   *llms.ContentResponse
	err    error
}

type usageIntModel struct {
	mu    sync.Mutex
	steps []usageIntStep
	calls int
}

func (m *usageIntModel) GenerateContent(ctx context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	index := m.calls
	m.calls++
	if index >= len(m.steps) {
		m.mu.Unlock()
		return nil, fmt.Errorf("unexpected model call %d", index+1)
	}
	step := m.steps[index]
	m.mu.Unlock()

	if step.before != nil {
		step.before(ctx)
	}
	if step.err != nil {
		return nil, step.err
	}
	return step.resp, nil
}

func (m *usageIntModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("unexpected scalar model call")
}

func (m *usageIntModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

type usageIntExecutor struct {
	mu          sync.Mutex
	calls       int
	result      []byte
	entered     chan struct{}
	enteredOnce sync.Once
	block       chan struct{}
}

func (e *usageIntExecutor) ProcessToolCall(context.Context, llms.ToolCall) (any, error) {
	e.mu.Lock()
	e.calls++
	e.mu.Unlock()
	if e.entered != nil {
		e.enteredOnce.Do(func() { close(e.entered) })
	}
	if e.block != nil {
		<-e.block
	}
	if e.result != nil {
		return e.result, nil
	}
	return "result", nil
}

func (e *usageIntExecutor) callCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.calls
}

type usageIntCountingCompactor struct {
	mu           sync.Mutex
	count        int
	beforeCalls  int
	observeCalls int
	commitOn     int
}

func (c *usageIntCountingCompactor) CompactionCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.count
}

func (c *usageIntCountingCompactor) BeforeRequest(context.Context, *[]llms.MessageContent) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.beforeCalls++
	if c.beforeCalls == c.commitOn {
		c.count++
	}
	return nil
}

func (c *usageIntCountingCompactor) ObserveResponse(context.Context, lightweight.ResponseObservation) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.observeCalls++
	return nil
}

func (c *usageIntCountingCompactor) counts() (before, observe int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.beforeCalls, c.observeCalls
}

type usageIntRewriter func(ctx context.Context, input sessioncompact.RewriteInput) (sessioncompact.RewriteResult, error)

func (f usageIntRewriter) Rewrite(ctx context.Context, input sessioncompact.RewriteInput) (sessioncompact.RewriteResult, error) {
	return f(ctx, input)
}

func usageIntLimits(t *testing.T) sessioncompact.Limits {
	t.Helper()
	limits, err := sessioncompact.ComputeLimits(sessioncompact.LimitInput{
		Backend: "primary", ContextTokens: 2000,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 200,
	}, nil)
	require.NoError(t, err)
	return limits
}

func usageIntFillerHistory(fillerBytes int) ([]llms.MessageContent, sessioncompact.Layout) {
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "protected-0"),
		llms.TextParts(llms.ChatMessageTypeSystem, "protected-1"),
		llms.TextParts(llms.ChatMessageTypeHuman, strings.Repeat("x", fillerBytes)),
	}
	return history, sessioncompact.NewMinimalLayout(2)
}

func usageIntProject(t *testing.T, planner *sessioncompact.Planner, history []llms.MessageContent, layout sessioncompact.Layout, unseenStart int) sessioncompact.Projection {
	t.Helper()
	projection, err := planner.Project(sessioncompact.ProjectionInput{
		History: history, Layout: layout, UnseenStart: unseenStart,
	})
	require.NoError(t, err)
	return projection
}

func usageIntFindSafeHistory(t *testing.T, planner *sessioncompact.Planner, wantSafe int64) ([]llms.MessageContent, sessioncompact.Layout, sessioncompact.Projection) {
	t.Helper()
	project := func(filler int) sessioncompact.Projection {
		history, layout := usageIntFillerHistory(filler)
		return usageIntProject(t, planner, history, layout, len(history))
	}
	high := 1
	for project(high).Forecast.SafeTokens < wantSafe {
		high *= 2
		require.Less(t, high, 1<<30)
	}
	low := 0
	for low < high {
		mid := low + (high-low)/2
		if project(mid).Forecast.SafeTokens >= wantSafe {
			high = mid
		} else {
			low = mid + 1
		}
	}
	history, layout := usageIntFillerHistory(low)
	projection := project(low)
	require.Equal(t, wantSafe, projection.Forecast.SafeTokens)
	return history, layout, projection
}

func usageIntStateAfterObservation(t *testing.T, calibration contextestimator.State, totalBytes, protectedBytes int64, info map[string]any) contextestimator.State {
	t.Helper()
	estimator, err := contextestimator.NewFromState(calibration)
	require.NoError(t, err)
	request := contextestimator.RequestSize{TotalBytes: totalBytes, ProtectedBytes: protectedBytes}
	_, err = estimator.Forecast(request)
	require.NoError(t, err)
	_, err = estimator.Observe(contextestimator.Observation{
		Request: request,
		Usage:   contextestimator.Usage(info),
	})
	require.NoError(t, err)
	return estimator.State()
}

func usageIntHistoryAfterToolRound(history []llms.MessageContent, toolWidth int) []llms.MessageContent {
	expanded := append([]llms.MessageContent(nil), history...)
	assistant := llms.TextParts(llms.ChatMessageTypeAI)
	assistant.Parts = append(assistant.Parts, llms.ToolCall{
		ID:           "call-1",
		FunctionCall: &llms.FunctionCall{Name: "tool_a", Arguments: "{}"},
	})
	expanded = append(expanded,
		assistant,
		llms.MessageContent{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{llms.ToolCallResponse{
				ToolCallID: "call-1",
				Name:       "tool_a",
				Content:    strings.Repeat("r", toolWidth),
			}},
		},
	)
	return expanded
}

func usageIntFindToolWidth(t *testing.T, planner *sessioncompact.Planner, base []llms.MessageContent, layout sessioncompact.Layout, unseenStart int, wantSafe int64) (int, []llms.MessageContent) {
	t.Helper()
	project := func(width int) sessioncompact.Projection {
		history := usageIntHistoryAfterToolRound(base, width)
		return usageIntProject(t, planner, history, layout, unseenStart)
	}
	high := 1
	for project(high).Forecast.SafeTokens < wantSafe {
		high *= 2
		require.Less(t, high, 1<<30)
	}
	low := 0
	for low < high {
		mid := low + (high-low)/2
		if project(mid).Forecast.SafeTokens >= wantSafe {
			high = mid
		} else {
			low = mid + 1
		}
	}
	history := usageIntHistoryAfterToolRound(base, low)
	projection := usageIntProject(t, planner, history, layout, unseenStart)
	require.Equal(t, wantSafe, projection.Forecast.SafeTokens)
	return low, history
}

func usageIntShrinkFiller(t *testing.T, planner *sessioncompact.Planner, history []llms.MessageContent, layout sessioncompact.Layout, wantSafe int64) []llms.MessageContent {
	t.Helper()
	require.GreaterOrEqual(t, len(history), 3)
	text, ok := history[2].Parts[0].(llms.TextContent)
	require.True(t, ok)
	originalWidth := len(text.Text)
	candidate := func(width int) []llms.MessageContent {
		shrunk := append([]llms.MessageContent(nil), history...)
		shrunk[2] = llms.TextParts(llms.ChatMessageTypeHuman, strings.Repeat("y", width))
		return shrunk
	}
	project := func(width int) sessioncompact.Projection {
		shrunk := candidate(width)
		return usageIntProject(t, planner, shrunk, layout, len(shrunk))
	}
	require.LessOrEqual(t, project(0).Forecast.SafeTokens, wantSafe)
	require.GreaterOrEqual(t, project(originalWidth).Forecast.SafeTokens, wantSafe)
	low, high := 0, originalWidth
	for low < high {
		mid := low + (high-low)/2
		if project(mid).Forecast.SafeTokens >= wantSafe {
			high = mid
		} else {
			low = mid + 1
		}
	}
	require.Equal(t, wantSafe, project(low).Forecast.SafeTokens)
	return candidate(low)
}

type usageIntSessionFixture struct {
	limits           sessioncompact.Limits
	calibration      contextestimator.State
	initialHistory   []llms.MessageContent
	layout           sessioncompact.Layout
	previewPlanner   *sessioncompact.Planner
	toolWidth        int
	preflightHistory []llms.MessageContent
	usageA           map[string]any
	tripleA          lightweight.TokenUsage
}

func usageIntPrepareFixture(t *testing.T) usageIntSessionFixture {
	t.Helper()
	limits := usageIntLimits(t)
	calibration := contextestimator.New().State()
	coldPlanner, err := sessioncompact.NewPlanner(limits, calibration, sessioncompact.RequestShape{})
	require.NoError(t, err)
	initialHistory, layout, initialProjection := usageIntFindSafeHistory(
		t, coldPlanner, int64(limits.EffectiveTriggerTokens)-300,
	)
	require.Less(t, initialProjection.Forecast.SafeTokens, int64(limits.EffectiveTriggerTokens))

	promptA := int64(math.Round(calibration.Density * float64(initialProjection.TotalBytes)))
	require.Positive(t, promptA)
	usageA := usageIntInfo(promptA, 100, promptA+100)
	stateAfter := usageIntStateAfterObservation(
		t, calibration, initialProjection.TotalBytes, initialProjection.ProtectedBytes, usageA,
	)
	previewPlanner, err := sessioncompact.NewPlanner(limits, stateAfter, sessioncompact.RequestShape{})
	require.NoError(t, err)

	wantPreflightSafe := int64(limits.EffectiveTriggerTokens + 150)
	require.Less(t, wantPreflightSafe, int64(limits.InputLimitTokens))
	toolWidth, preflightHistory := usageIntFindToolWidth(
		t, previewPlanner, initialHistory, layout, len(initialHistory), wantPreflightSafe,
	)
	return usageIntSessionFixture{
		limits:           limits,
		calibration:      calibration,
		initialHistory:   initialHistory,
		layout:           layout,
		previewPlanner:   previewPlanner,
		toolWidth:        toolWidth,
		preflightHistory: preflightHistory,
		usageA:           usageA,
		tripleA:          usageIntTriple(promptA, 100, promptA+100),
	}
}

func usageIntNewSession(t *testing.T, fixture usageIntSessionFixture, rewriter sessioncompact.Rewriter) *sessioncompact.Session {
	t.Helper()
	session, err := sessioncompact.NewSession(sessioncompact.SessionConfig{
		Limits:      fixture.limits,
		Calibration: fixture.calibration,
		Layout:      fixture.layout,
		Shape:       sessioncompact.RequestShape{},
		Rewriter:    rewriter,
		Identity:    "usage-integration",
		ChatID:      7,
	})
	require.NoError(t, err)
	return session
}

func usageIntNewPool(t *testing.T) *agentpool.AgentPool {
	t.Helper()
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithTaskTimeout(time.Minute),
	)
	t.Cleanup(pool.StopAndWait)
	return pool
}

func TestUsageIntegration_WorkedExample(t *testing.T) {
	tripleC := usageIntTriple(14000, 1000, 15000)
	tripleD := usageIntTriple(7200, 400, 7600)
	tripleCorrection := usageIntTriple(7800, 500, 8300)

	script := func() []usageIntStep {
		return usageIntSteps(
			usageIntToolResponse(usageIntInfo(10000, 1000, 11000), "call-1"),
			usageIntToolResponse(usageIntInfo(12000, 1000, 13000), "call-2"),
			usageIntToolResponse(usageIntInfo(14000, 1000, 15000), "call-3"),
			usageIntTextResponse("candidate answer", usageIntInfo(7200, 400, 7600)),
		)
	}

	t.Run("with commit boundary", func(t *testing.T) {
		compactor := &usageIntCountingCompactor{commitOn: 4}
		collector := &lightweight.UsageCollector{}
		executor := &usageIntExecutor{}
		model := &usageIntModel{steps: script()}
		ag := lightweight.New(
			model, executor,
			lightweight.WithSessionCompactor(compactor),
			lightweight.WithUsageCollector(collector),
		)
		history := []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "sys"),
			llms.TextParts(llms.ChatMessageTypeHuman, "task"),
		}

		resp, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.Equal(t, "candidate answer", resp.Choices[0].Content)
		require.Equal(t, lightweight.ExecutionUsage{Compacted: tripleC, Current: tripleD}, collector.Snapshot())
		beforeCalls, observeCalls := compactor.counts()
		assert.Equal(t, 4, beforeCalls)
		assert.Equal(t, 4, observeCalls)
		assert.Equal(t, 3, executor.callCount())
		assert.Equal(t, 4, model.callCount())

		collector.Observe(nil)
		require.Equal(t, lightweight.ExecutionUsage{Compacted: tripleC, Current: tripleD}, collector.Snapshot())
		collector.Observe(usageIntInfo(7800, 500, 8300))
		final := collector.Snapshot()
		require.Equal(t, lightweight.ExecutionUsage{Compacted: tripleC, Current: tripleCorrection}, final)
		sum := lightweight.TokenUsage{
			PromptTokens:     final.Compacted.PromptTokens + final.Current.PromptTokens,
			CompletionTokens: final.Compacted.CompletionTokens + final.Current.CompletionTokens,
			TotalTokens:      final.Compacted.TotalTokens + final.Current.TotalTokens,
		}
		assert.Equal(t, usageIntTriple(21800, 1500, 23300), sum)
	})

	t.Run("without compaction", func(t *testing.T) {
		collector := &lightweight.UsageCollector{}
		executor := &usageIntExecutor{}
		model := &usageIntModel{steps: script()}
		ag := lightweight.New(model, executor, lightweight.WithUsageCollector(collector))
		history := []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "sys"),
			llms.TextParts(llms.ChatMessageTypeHuman, "task"),
		}

		resp, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.Equal(t, "candidate answer", resp.Choices[0].Content)
		require.Equal(t, lightweight.ExecutionUsage{Current: tripleD}, collector.Snapshot())
		assert.Equal(t, 3, executor.callCount())
		assert.Equal(t, 4, model.callCount())

		collector.Observe(nil)
		collector.Observe(usageIntInfo(7800, 500, 8300))
		require.Equal(t, lightweight.ExecutionUsage{Current: tripleCorrection}, collector.Snapshot())
	})
}

func TestUsageIntegration_RealSessionCommitBoundaries(t *testing.T) {
	t.Run("same message count commit closes segment", func(t *testing.T) {
		fixture := usageIntPrepareFixture(t)
		var rewriterCalls, inputLen, candidateLen int
		rewriter := usageIntRewriter(func(_ context.Context, input sessioncompact.RewriteInput) (sessioncompact.RewriteResult, error) {
			rewriterCalls++
			require.Equal(t, fixture.preflightHistory, input.History)
			candidate := usageIntShrinkFiller(
				t, fixture.previewPlanner, input.History, input.Layout, int64(fixture.limits.TargetTokens)-100,
			)
			candidateProjection := usageIntProject(t, fixture.previewPlanner, candidate, input.Layout, len(candidate))
			require.Less(t, candidateProjection.TotalBytes, input.Plan.Before.TotalBytes)
			inputLen = len(input.History)
			candidateLen = len(candidate)
			return sessioncompact.RewriteResult{
				History:     candidate,
				Layout:      input.Layout,
				UnseenStart: len(candidate),
			}, nil
		})
		session := usageIntNewSession(t, fixture, rewriter)
		collector := &lightweight.UsageCollector{}
		usageB := usageIntInfo(1500, 200, 1700)
		model := &usageIntModel{steps: []usageIntStep{
			{resp: usageIntToolResponse(fixture.usageA, "call-1")},
			{resp: usageIntTextResponse("done", usageB)},
		}}
		executor := &usageIntExecutor{result: []byte(strings.Repeat("r", fixture.toolWidth))}
		ag := lightweight.New(
			model, executor,
			lightweight.WithSessionCompactor(session),
			lightweight.WithUsageCollector(collector),
		)
		history := append([]llms.MessageContent(nil), fixture.initialHistory...)

		resp, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.Equal(t, "done", resp.Choices[0].Content)
		assert.Equal(t, 1, rewriterCalls)
		assert.Equal(t, inputLen, candidateLen, "candidate must keep the preflight message count")
		assert.Equal(t, 1, session.CompactionCount())
		assert.Equal(t, 1, executor.callCount())
		assert.Equal(t, 2, model.callCount())
		require.Equal(t, lightweight.ExecutionUsage{
			Compacted: fixture.tripleA,
			Current:   usageIntTriple(1500, 200, 1700),
		}, collector.Snapshot())
	})

	t.Run("missed target commit closes segment", func(t *testing.T) {
		fixture := usageIntPrepareFixture(t)
		var candidateProjection sessioncompact.Projection
		rewriter := usageIntRewriter(func(_ context.Context, input sessioncompact.RewriteInput) (sessioncompact.RewriteResult, error) {
			candidate := usageIntShrinkFiller(
				t, fixture.previewPlanner, input.History, input.Layout, int64(fixture.limits.TargetTokens)+100,
			)
			candidateProjection = usageIntProject(t, fixture.previewPlanner, candidate, input.Layout, len(candidate))
			require.Less(t, candidateProjection.TotalBytes, input.Plan.Before.TotalBytes)
			return sessioncompact.RewriteResult{
				History:     candidate,
				Layout:      input.Layout,
				UnseenStart: len(candidate),
			}, nil
		})
		session := usageIntNewSession(t, fixture, rewriter)
		collector := &lightweight.UsageCollector{}
		usageB := usageIntInfo(1600, 220, 1820)
		model := &usageIntModel{steps: []usageIntStep{
			{resp: usageIntToolResponse(fixture.usageA, "call-1")},
			{resp: usageIntTextResponse("done", usageB)},
		}}
		executor := &usageIntExecutor{result: []byte(strings.Repeat("r", fixture.toolWidth))}
		ag := lightweight.New(
			model, executor,
			lightweight.WithSessionCompactor(session),
			lightweight.WithUsageCollector(collector),
		)
		history := append([]llms.MessageContent(nil), fixture.initialHistory...)

		resp, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.Equal(t, "done", resp.Choices[0].Content)
		assert.Greater(t, candidateProjection.Forecast.SafeTokens, int64(fixture.limits.TargetTokens))
		assert.Less(t, candidateProjection.Forecast.SafeTokens, int64(fixture.limits.EffectiveTriggerTokens))
		assert.Equal(t, 1, session.CompactionCount())
		require.Equal(t, lightweight.ExecutionUsage{
			Compacted: fixture.tripleA,
			Current:   usageIntTriple(1600, 220, 1820),
		}, collector.Snapshot())
	})

	t.Run("fallback rewrite without commit keeps segment", func(t *testing.T) {
		fixture := usageIntPrepareFixture(t)
		var rewriterCalls int
		var snapshotAtRewrite lightweight.ExecutionUsage
		collector := &lightweight.UsageCollector{}
		rewriter := usageIntRewriter(func(_ context.Context, _ sessioncompact.RewriteInput) (sessioncompact.RewriteResult, error) {
			rewriterCalls++
			snapshotAtRewrite = collector.Snapshot()
			return sessioncompact.RewriteResult{
				SummaryCalls:     1,
				FallbackAttempts: 1,
			}, nil
		})
		session := usageIntNewSession(t, fixture, rewriter)
		model := &usageIntModel{steps: []usageIntStep{
			{resp: usageIntToolResponse(fixture.usageA, "call-1")},
			{resp: usageIntTextResponse("done", nil)},
		}}
		executor := &usageIntExecutor{result: []byte(strings.Repeat("r", fixture.toolWidth))}
		ag := lightweight.New(
			model, executor,
			lightweight.WithSessionCompactor(session),
			lightweight.WithUsageCollector(collector),
		)
		history := append([]llms.MessageContent(nil), fixture.initialHistory...)

		resp, err := ag.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.Equal(t, "done", resp.Choices[0].Content)
		assert.Equal(t, 1, rewriterCalls)
		assert.Equal(t, lightweight.ExecutionUsage{Current: fixture.tripleA}, snapshotAtRewrite)
		assert.Equal(t, 0, session.CompactionCount())
		require.Equal(t, lightweight.ExecutionUsage{Current: fixture.tripleA}, collector.Snapshot())
	})

	t.Run("commit then working model error stays banked", func(t *testing.T) {
		fixture := usageIntPrepareFixture(t)
		sentinel := errors.New("provider failed after commit")
		rewriter := usageIntRewriter(func(_ context.Context, input sessioncompact.RewriteInput) (sessioncompact.RewriteResult, error) {
			candidate := usageIntShrinkFiller(
				t, fixture.previewPlanner, input.History, input.Layout, int64(fixture.limits.TargetTokens)-100,
			)
			return sessioncompact.RewriteResult{
				History:     candidate,
				Layout:      input.Layout,
				UnseenStart: len(candidate),
			}, nil
		})
		session := usageIntNewSession(t, fixture, rewriter)
		collector := &lightweight.UsageCollector{}
		model := &usageIntModel{steps: []usageIntStep{
			{resp: usageIntToolResponse(fixture.usageA, "call-1")},
			{err: sentinel},
		}}
		executor := &usageIntExecutor{result: []byte(strings.Repeat("r", fixture.toolWidth))}
		ag := lightweight.New(
			model, executor,
			lightweight.WithSessionCompactor(session),
			lightweight.WithUsageCollector(collector),
		)
		history := append([]llms.MessageContent(nil), fixture.initialHistory...)

		_, err := ag.Execute(t.Context(), &history)
		require.ErrorIs(t, err, sentinel)
		assert.Equal(t, 1, session.CompactionCount())
		assert.Equal(t, 2, model.callCount())
		assert.Equal(t, 1, executor.callCount())
		require.Equal(t, lightweight.ExecutionUsage{Compacted: fixture.tripleA}, collector.Snapshot())
	})
}

func TestUsageIntegration_PooledExecution(t *testing.T) {
	t.Run("working agent", func(t *testing.T) {
		pool := usageIntNewPool(t)
		usageA := usageIntInfo(100, 10, 110)
		usageB := usageIntInfo(200, 20, 220)
		model := &usageIntModel{steps: usageIntSteps(
			usageIntToolResponse(usageA, "call-1"),
			usageIntTextResponse("done", usageB),
		)}
		executor := &usageIntExecutor{}
		collector := &lightweight.UsageCollector{}
		ag := lightweight.New(model, executor, lightweight.WithUsageCollector(collector))
		history := []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "sys"),
			llms.TextParts(llms.ChatMessageTypeHuman, "task"),
		}

		result, err := pool.SubmitSync(t.Context(), &agentpool.AgentTask{
			ID: "working", Agent: ag, History: &history,
		})
		require.NoError(t, err)
		require.NotNil(t, result)
		require.Equal(t, "done", result.Response.Choices[0].Content)
		require.Len(t, history, 5)
		assert.Equal(t, 1, executor.callCount())
		assert.Equal(t, 2, model.callCount())
		require.Equal(t, lightweight.ExecutionUsage{Current: usageIntTriple(200, 20, 220)}, collector.Snapshot())
	})

	t.Run("single generation agent", func(t *testing.T) {
		pool := usageIntNewPool(t)
		response := &llms.ContentResponse{Choices: []*llms.ContentChoice{
			{
				Content:        "first",
				GenerationInfo: usageIntInfo(100, 10, 110),
				ToolCalls: []llms.ToolCall{{
					ID:           "call-1",
					FunctionCall: &llms.FunctionCall{Name: "tool_a", Arguments: "{}"},
				}},
			},
			{
				Content:        "second",
				GenerationInfo: usageIntInfo(200, 20, 220),
			},
		}}
		model := &usageIntModel{steps: []usageIntStep{{resp: response}}}
		executor := &usageIntExecutor{}
		collector := &lightweight.UsageCollector{}
		ag := lightweight.New(
			model, executor,
			lightweight.WithSingleGeneration(),
			lightweight.WithUsageCollector(collector),
		)
		history := []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "sys"),
			llms.TextParts(llms.ChatMessageTypeHuman, "task"),
		}
		before := append([]llms.MessageContent(nil), history...)

		result, err := pool.SubmitSync(t.Context(), &agentpool.AgentTask{
			ID: "single", Agent: ag, History: &history,
		})
		require.NoError(t, err)
		require.NotNil(t, result)
		require.Same(t, response, result.Response)
		assert.Equal(t, before, history)
		assert.Zero(t, executor.callCount())
		assert.Equal(t, 1, model.callCount())
		require.Equal(t, lightweight.ExecutionUsage{Current: usageIntTriple(100, 10, 110)}, collector.Snapshot())
	})

	t.Run("RunSingleGeneration unchanged", func(t *testing.T) {
		pool := usageIntNewPool(t)
		response := usageIntTextResponse("summary", usageIntInfo(300, 30, 330))
		model := &usageIntModel{steps: []usageIntStep{{resp: response}}}
		got, err := pool.RunSingleGeneration(t.Context(), agentpool.SingleGenerationRequest{
			Model: model,
			Messages: []llms.MessageContent{
				llms.TextParts(llms.ChatMessageTypeHuman, "summarize"),
			},
		}, nil)
		require.NoError(t, err)
		require.Same(t, response, got)
		assert.Equal(t, 1, model.callCount())
	})
}

type usageIntSubmitOutcome struct {
	result *agentpool.AgentResult
	err    error
}

func TestUsageIntegration_PooledWorkerCancellationAndLateResponse(t *testing.T) {
	t.Run("working worker after caller cancellation", func(t *testing.T) {
		pool := usageIntNewPool(t)
		usageA := usageIntInfo(100, 10, 110)
		tripleA := usageIntTriple(100, 10, 110)
		usageB := usageIntInfo(200, 20, 220)
		entered := make(chan struct{})
		release := make(chan struct{})
		model := &usageIntModel{steps: usageIntSteps(
			usageIntToolResponse(usageA, "call-1"),
			usageIntTextResponse("late", usageB),
		)}
		executor := &usageIntExecutor{entered: entered, block: release}
		collector := &lightweight.UsageCollector{}
		ag := lightweight.New(model, executor, lightweight.WithUsageCollector(collector))
		history := []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "sys"),
			llms.TextParts(llms.ChatMessageTypeHuman, "task"),
		}
		completed := make(chan struct{})
		var completedResult *agentpool.AgentResult
		task := &agentpool.AgentTask{
			ID: "working-cancel", Agent: ag, History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				completedResult = result
				close(completed)
			},
		}

		callerCtx, cancel := context.WithCancel(t.Context())
		defer cancel()
		outcomes := make(chan usageIntSubmitOutcome, 1)
		var submitWG sync.WaitGroup
		submitWG.Go(func() {
			result, err := pool.SubmitSync(callerCtx, task)
			outcomes <- usageIntSubmitOutcome{result: result, err: err}
		})

		<-entered
		preCancel := collector.Snapshot()
		require.Equal(t, lightweight.ExecutionUsage{Current: tripleA}, preCancel)

		type readerOutcome struct {
			count int
			bad   string
		}
		stopReaders := make(chan struct{})
		ready := make(chan struct{}, 4)
		readerResults := make([]readerOutcome, 4)
		var readers sync.WaitGroup
		for i := range 4 {
			readers.Go(func() {
				got := collector.Snapshot()
				count := 1
				bad := ""
				if got != preCancel {
					bad = fmt.Sprintf("snapshot before cancellation = %+v, want %+v", got, preCancel)
				}
				ready <- struct{}{}
				for {
					select {
					case <-stopReaders:
						readerResults[i] = readerOutcome{count: count, bad: bad}
						return
					default:
					}
					got := collector.Snapshot()
					count++
					if bad == "" && got != preCancel {
						bad = fmt.Sprintf("snapshot after cancellation = %+v, want %+v", got, preCancel)
					}
				}
			})
		}
		for range 4 {
			<-ready
		}

		cancel()
		outcome := <-outcomes
		submitWG.Wait()
		require.ErrorIs(t, outcome.err, context.Canceled)
		assert.Nil(t, outcome.result)
		select {
		case <-completed:
			t.Fatal("worker completed while the tool was still blocked")
		default:
		}
		require.Equal(t, preCancel, collector.Snapshot())
		observedAfterCancel := collector.Snapshot()
		mutated := collector.Snapshot()
		mutated.Compacted.PromptTokens = 999999
		mutated.Current.PromptTokens = 999999
		require.Equal(t, preCancel, collector.Snapshot())

		close(release)
		<-completed
		close(stopReaders)
		readers.Wait()

		require.NotNil(t, completedResult)
		require.ErrorIs(t, completedResult.Error, context.Canceled)
		require.ErrorIs(t, completedResult.Error, lightweight.ErrContextCancelled)
		assert.Nil(t, completedResult.Response)
		assert.Equal(t, 1, model.callCount())
		assert.Equal(t, 1, executor.callCount())
		assert.Equal(t, preCancel, collector.Snapshot())
		assert.Equal(t, preCancel, observedAfterCancel)
		for i, result := range readerResults {
			assert.GreaterOrEqual(t, result.count, 1, "reader %d", i)
			assert.Empty(t, result.bad, "reader %d", i)
		}
	})

	t.Run("late direct single-generation response", func(t *testing.T) {
		pool := usageIntNewPool(t)
		modelEntered := make(chan struct{})
		releaseModel := make(chan struct{})
		usageB := usageIntInfo(200, 20, 220)
		model := &usageIntModel{steps: []usageIntStep{{
			before: func(context.Context) {
				close(modelEntered)
				<-releaseModel
			},
			resp: usageIntTextResponse("late", usageB),
		}}}
		collector := &lightweight.UsageCollector{}
		ag := lightweight.New(
			model, nil,
			lightweight.WithSingleGeneration(),
			lightweight.WithUsageCollector(collector),
		)
		history := []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "sys"),
			llms.TextParts(llms.ChatMessageTypeHuman, "task"),
		}
		completed := make(chan struct{})
		var completedResult *agentpool.AgentResult
		task := &agentpool.AgentTask{
			ID: "late-single", Agent: ag, History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				completedResult = result
				close(completed)
			},
		}

		callerCtx, cancel := context.WithCancel(t.Context())
		defer cancel()
		outcomes := make(chan usageIntSubmitOutcome, 1)
		var submitWG sync.WaitGroup
		submitWG.Go(func() {
			result, err := pool.SubmitSync(callerCtx, task)
			outcomes <- usageIntSubmitOutcome{result: result, err: err}
		})

		<-modelEntered
		require.Equal(t, lightweight.ExecutionUsage{}, collector.Snapshot())
		cancel()
		outcome := <-outcomes
		submitWG.Wait()
		require.ErrorIs(t, outcome.err, context.Canceled)
		assert.Nil(t, outcome.result)
		preRelease := collector.Snapshot()
		require.Equal(t, lightweight.ExecutionUsage{}, preRelease)
		select {
		case <-completed:
			t.Fatal("worker completed while the model was still blocked")
		default:
		}

		close(releaseModel)
		<-completed
		require.NotNil(t, completedResult)
		require.ErrorIs(t, completedResult.Error, context.Canceled)
		require.ErrorIs(t, completedResult.Error, lightweight.ErrContextCancelled)
		assert.Nil(t, completedResult.Response)
		assert.Equal(t, 1, model.callCount())
		assert.Equal(t, lightweight.ExecutionUsage{}, collector.Snapshot())
		assert.Equal(t, lightweight.ExecutionUsage{}, preRelease)
	})
}
