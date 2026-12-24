package sessioncompact

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/require"
)

func TestReviewPriorSummaryAloneEligible(t *testing.T) {
	history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "old summary"), llms.TextParts(llms.ChatMessageTypeHuman, "task")}
	layout := Layout{Segments: []Segment{{Kind: SegmentEligiblePriorSummary, Count: 1}, {Kind: SegmentEligibleInherited, Count: 0}, {Kind: SegmentProtectedTask, Count: 1}, {Kind: SegmentEligibleWorking, Count: 0}}}
	p := mustPlanner(t, mustLimits(t, LimitInput{ContextTokens: 1000, TargetRatio: 0.5, TriggerRatio: 0.75, GenerationReserve: 100}), fixedDensityState(0.45), RequestShape{})
	m, err := p.measureHistory(history, layout, 2)
	require.NoError(t, err)
	material, err := p.inheritedMaterial(PlanInput{History: history, Layout: layout, UnseenStart: 2}, m)
	require.NoError(t, err)
	require.NotEmpty(t, material.eligible)
}

func TestSummaryInputUsesValidatedPolicy(t *testing.T) {
	for _, hint := range []int{0, 65536} {
		reserve := 0
		if hint == 0 {
			reserve = 8192
		}
		limits, err := ComputeLimits(LimitInput{ContextTokens: 32768, TargetRatio: 0.5, TriggerRatio: 0.75, GenerationReserve: reserve, MaxTokensHint: hint}, nil)
		require.NoError(t, err)
		window, err := summaryInputWindow(SummaryTarget{Capacity: 32768, MaxTokens: hint, InputLimit: limits.InputLimitTokens})
		require.NoError(t, err)
		require.EqualValues(t, 24576, window)
	}
}

func TestPriorOnlyReplacementPreservesExamplesAndTail(t *testing.T) {
	history := []llms.MessageContent{sys("static"), human("prior summary"), human("example"), human("tail"), human("task")}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, EligiblePriorSummary: 1, ProtectedExamples: 1, EligibleInherited: 1, ProtectedTask: 1})
	p := mustPlanner(t, mustLimits(t, LimitInput{ContextTokens: 1000, TargetRatio: 0.5, TriggerRatio: 0.75, GenerationReserve: 100}), fixedDensityState(0.45), RequestShape{})
	candidate, err := assembleCandidate(RewriteInput{History: history, Layout: layout, UnseenStart: 5}, p, map[RegionKind]regionChoice{RegionInherited: {changed: true, cut: 1, replacement: ArchiveReminder("/a.md"), reminder: ArchiveReminder("/a.md"), archivePath: "/a.md"}})
	require.NoError(t, err)
	require.Equal(t, []llms.MessageContent{sys("static"), human("example"), human(ArchiveReminder("/a.md")), human("tail"), human("task")}, candidate.history)
}

func TestEmptySummaryPlanStillTriesOrdinaryRecovery(t *testing.T) {
	limits := mustLimits(t, LimitInput{ContextTokens: 1000, TargetRatio: 0.5, TriggerRatio: 0.75, GenerationReserve: 100})
	state := fixedDensityState(0.45)
	history := []llms.MessageContent{human(fixedWidth("old", 3000)), human("task")}
	layout := NewForkLayout(ForkCounts{EligibleInherited: 1, ProtectedTask: 1})
	planner := mustPlanner(t, limits, state, RequestShape{})
	plan, err := planner.Plan(PlanInput{History: history, Layout: layout, UnseenStart: 2})
	require.NoError(t, err)
	plan.Regions = nil
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{SummaryRunner: &rwTestRunner{op: func() SummaryOperation { t.Fatal("empty summary plan should use reminders"); return nil }}, ArchiveWriter: &rwTestArchiveWriter{pathFor: func(RegionKind, int) string { return "/a.md" }}})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), RewriteInput{History: history, Layout: layout, UnseenStart: 2, Plan: plan})
	require.NoError(t, err)
	require.NotEmpty(t, result.History)
	require.Contains(t, renderTranscript(result.History), "/a.md")
	require.NotContains(t, renderTranscript(result.History), fixedWidth("old", 3000))
}

type regionOperation struct{ *rwTestOperation }

func (o regionOperation) ResetRegion() { o.index = 0 }

func TestInfrastructureFailureStopsBothRegions(t *testing.T) {
	limits := mustLimits(t, LimitInput{ContextTokens: 1000, TargetRatio: .5, TriggerRatio: .75, GenerationReserve: 100})
	input, plan, _ := rwTestTwoRegionInput(t, limits, fixedDensityState(.45))
	require.Len(t, plan.Regions, 2)
	op := regionOperation{&rwTestOperation{targets: []SummaryTarget{{Name: "summary", Capacity: 5000}}, handler: func(*rwTestOperation, context.Context, SummaryTarget, []llms.MessageContent) (SummaryResult, error) {
		return SummaryResult{}, errors.New("pool unavailable")
	}}}
	r, err := NewSummaryRewriter(SummaryRewriterConfig{SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }}, ArchiveWriter: &rwTestArchiveWriter{}})
	require.NoError(t, err)
	_, err = r.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.Len(t, op.requests, 1)
}

func TestOrdinaryRecoveryCombinesFractionalSavings(t *testing.T) {
	state := fixedDensityState(.45)
	limits := mustLimits(t, LimitInput{ContextTokens: 1000, TargetRatio: .5, TriggerRatio: .75, GenerationReserve: 100})
	p := mustPlanner(t, limits, state, RequestShape{})
	layout := NewForkLayout(ForkCounts{EligibleInherited: 1, ProtectedTask: 1})
	reminder := ArchiveReminder("/a.md")
	old := human(fixedWidth("old", len(reminder)+1))
	h := []llms.MessageContent{old, human("task"), old}
	for n := 1; n < 2000; n++ {
		h[1] = human(fixedWidth("t", n))
		proj, err := p.Project(ProjectionInput{History: h, Layout: layout, UnseenStart: 3})
		require.NoError(t, err)
		if proj.Forecast.SafeTokens == 901 && proj.Forecast.CentralTokens+proj.Forecast.MarginTokens > 900.61 {
			break
		}
	}
	plan, err := p.Plan(PlanInput{History: h, Layout: layout, UnseenStart: 3, InheritedReminderBytes: int64(len(reminder)), WorkingReminderBytes: int64(len(reminder))})
	require.NoError(t, err)
	require.EqualValues(t, 901, plan.Before.Forecast.SafeTokens)
	require.Empty(t, plan.Regions)
	writer := &rwTestArchiveWriter{pathFor: func(region RegionKind, _ int) string {
		if region == RegionWorking {
			return "/b.md"
		}
		return "/a.md"
	}}
	r, err := NewSummaryRewriter(SummaryRewriterConfig{SummaryRunner: &rwTestRunner{}, ArchiveWriter: writer})
	require.NoError(t, err)
	result, err := r.Rewrite(t.Context(), RewriteInput{History: h, Layout: layout, UnseenStart: 3, Plan: plan})
	require.NoError(t, err)
	require.Len(t, writer.calls, 2)
	after, err := p.Project(ProjectionInput{History: result.History, Layout: result.Layout, UnseenStart: result.UnseenStart})
	require.NoError(t, err)
	require.EqualValues(t, 900, after.Forecast.SafeTokens)
}

func TestColdReductionDispatchedOnlyOnce(t *testing.T) {
	limits := mustLimits(t, LimitInput{ContextTokens: 1000, TargetRatio: .5, TriggerRatio: .75, GenerationReserve: 100})
	layout := NewForkLayout(ForkCounts{EligibleInherited: 1, ProtectedTask: 1})
	r, err := NewSummaryRewriter(SummaryRewriterConfig{SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }}, ArchiveWriter: &rwTestArchiveWriter{}})
	require.NoError(t, err)
	for _, size := range []int{1200, 2000 - int(measureMessage(human(ArchiveReminder("/archive/inherited-000.md")), false)+measureMessage(human(""), false))} {
		h := []llms.MessageContent{human(fixedWidth("old", 1200)), human(fixedWidth("task", size))}
		s := newSessionForTest(t, limits, coldState(), layout, r)
		require.NoError(t, s.BeforeRequest(t.Context(), &h))
		require.Contains(t, renderTranscript(h), "No summary is available.")
		require.Greater(t, s.pending.forecast.SafeTokens, int64(900))
		require.LessOrEqual(t, s.pending.forecast.CentralTokens, float64(900))
		if size != 1200 {
			require.Equal(t, float64(900), s.pending.forecast.CentralTokens)
		}
		require.NoError(t, s.ObserveResponse(t.Context(), lightweight.ResponseObservation{SubmittedLen: len(h)}))
		require.ErrorIs(t, s.BeforeRequest(t.Context(), &h), lightweight.ErrMandatoryBudgetExceeded)
	}
}

func TestRegionWindowExhaustionIsLocal(t *testing.T) {
	limits := mustLimits(t, LimitInput{ContextTokens: 2000, TargetRatio: .25, TriggerRatio: .5, GenerationReserve: 200})
	for _, hugeFirst := range []bool{true, false} {
		small, large := human(fixedWidth("small", 1400)), human(fixedWidth("large", 6000))
		h := []llms.MessageContent{large, human("task"), small}
		if !hugeFirst {
			h[0], h[2] = h[2], h[0]
		}
		layout := NewForkLayout(ForkCounts{EligibleInherited: 1, ProtectedTask: 1})
		input, plan, _ := rwTestInput(t, limits, coldState(), RequestShape{}, PlanInput{History: h, Layout: layout, UnseenStart: 3})
		require.Len(t, plan.Regions, 2)
		op := regionOperation{&rwTestOperation{targets: []SummaryTarget{{Name: "summary", Capacity: 3500}}, handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, msgs []llms.MessageContent) (SummaryResult, error) {
			require.Contains(t, renderTranscript(msgs), "small")
			return SummaryResult{Text: "retained summary"}, nil
		}}}
		r, err := NewSummaryRewriter(SummaryRewriterConfig{CleanupPrompt: "compact", SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }}, ArchiveWriter: &rwTestArchiveWriter{}})
		require.NoError(t, err)
		result, err := r.Rewrite(t.Context(), input)
		require.NoError(t, err)
		require.Len(t, op.requests, 1)
		require.Contains(t, renderTranscript(result.History), "retained summary")
		require.Contains(t, renderTranscript(result.History), "No summary is available.")
	}
}

type elapsedSummaryDeadline struct{ context.Context }

func (elapsedSummaryDeadline) Deadline() (time.Time, bool) { return time.Unix(1, 0), true }

func TestCleanupTimerBeforeAncestorSignal(t *testing.T) {
	r := &SummaryRewriter{}
	expired := elapsedSummaryDeadline{t.Context()}
	outcome, err := r.handleGenerateError(t.Context(), expired, SummaryTarget{}, context.DeadlineExceeded, &summaryStats{})
	require.NoError(t, err)
	require.True(t, outcome.stopAll)
	require.Equal(t, "cleanup_deadline", outcome.retryReason)
	_, err = r.handleGenerateError(expired, expired, SummaryTarget{}, context.DeadlineExceeded, &summaryStats{})
	require.ErrorIs(t, err, context.DeadlineExceeded)
}

func TestOptionalArchiveFailureDoesNotBlockWorkingCut(t *testing.T) {
	limits := mustLimits(t, LimitInput{ContextTokens: 2000, TargetRatio: .5, TriggerRatio: .75, GenerationReserve: 200})
	layout := NewForkLayout(ForkCounts{EligibleInherited: 1, ProtectedTask: 1})
	history := []llms.MessageContent{human(fixedWidth("inherited", 440)), human("task"), human(fixedWidth("working", 3200))}
	p := mustPlanner(t, limits, coldState(), RequestShape{})
	plan, err := p.Plan(PlanInput{History: history, Layout: layout, UnseenStart: 3, InheritedReminderBytes: 1000, WorkingReminderBytes: 3200})
	require.NoError(t, err)
	require.Empty(t, plan.Regions)
	writer := &rwTestArchiveWriter{failFor: func(k RegionKind, _ int) error {
		if k == RegionInherited {
			return errors.New("optional archive failed")
		}
		return nil
	}}
	r, err := NewSummaryRewriter(SummaryRewriterConfig{SummaryRunner: &rwTestRunner{}, ArchiveWriter: writer})
	require.NoError(t, err)
	result, err := r.Rewrite(t.Context(), RewriteInput{Plan: plan, History: history, Layout: layout, UnseenStart: 3})
	require.NoError(t, err)
	require.Equal(t, history[0], result.History[0])
	require.True(t, result.WorkingSummary)
	require.False(t, result.InheritedSummary)
}
