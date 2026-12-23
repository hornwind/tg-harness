package sessioncompact

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func mustLimits(t *testing.T, input LimitInput) Limits {
	t.Helper()
	limits, err := ComputeLimits(input, nil)
	require.NoError(t, err)
	return limits
}

func coldState() contextestimator.State {
	return contextestimator.New().State()
}

func fixedDensityState(density float64) contextestimator.State {
	return contextestimator.State{Density: density, Variance: 1e-9}
}

func mustPlanner(t *testing.T, limits Limits, state contextestimator.State, shape RequestShape) *Planner {
	t.Helper()
	planner, err := NewPlanner(limits, state, shape)
	require.NoError(t, err)
	return planner
}

func assertProjectionMatchesEstimator(t *testing.T, state contextestimator.State, projection Projection) {
	t.Helper()
	estimator, err := contextestimator.NewFromState(state)
	require.NoError(t, err)
	want, err := estimator.Forecast(contextestimator.RequestSize{
		TotalBytes:     projection.TotalBytes,
		ProtectedBytes: projection.ProtectedBytes,
	})
	require.NoError(t, err)
	assert.Equal(t, want, projection.Forecast)
}

func testToolDeclaration(name string) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: "reads a file",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path": map[string]any{"type": "string"},
				},
			},
		},
	}
}

func TestPlanner_ProjectAccounting(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := coldState()
	layout := NewMinimalLayout(2)

	t.Run("message framing and non ascii bytes", func(t *testing.T) {
		planner := mustPlanner(t, limits, state, RequestShape{})
		history := []llms.MessageContent{
			sys("S"), human("TASK"), human("éé"),
		}
		got, err := planner.Project(ProjectionInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.NoError(t, err)
		wantTotal := measureMessage(history[0], false) +
			measureMessage(history[1], false) +
			measureMessage(history[2], false)
		wantProtected := measureMessage(history[0], false) +
			measureMessage(history[1], false)
		assert.Equal(t, wantTotal, got.TotalBytes)
		assert.Equal(t, wantProtected, got.ProtectedBytes)
		assertProjectionMatchesEstimator(t, state, got)

		asciiHistory := []llms.MessageContent{
			sys("S"), human("TASK"), human("ee"),
		}
		ascii, err := planner.Project(ProjectionInput{
			History: asciiHistory, Layout: layout, UnseenStart: len(asciiHistory),
		})
		require.NoError(t, err)
		assert.Equal(t, got.TotalBytes-2, ascii.TotalBytes)
		assert.Equal(t, got.ProtectedBytes, ascii.ProtectedBytes)
	})

	t.Run("tool schema counted once", func(t *testing.T) {
		plain := mustPlanner(t, limits, state, RequestShape{})
		withTools := mustPlanner(t, limits, state, RequestShape{
			Tools: []llms.Tool{testToolDeclaration("read_file"), testToolDeclaration("write_file")},
		})
		history := []llms.MessageContent{sys("S"), human("TASK"), human("work")}
		input := ProjectionInput{History: history, Layout: layout, UnseenStart: len(history)}
		base, err := plain.Project(input)
		require.NoError(t, err)
		extended, err := withTools.Project(input)
		require.NoError(t, err)
		schemaBytes, err := measureToolDeclarations([]llms.Tool{
			testToolDeclaration("read_file"), testToolDeclaration("write_file"),
		})
		require.NoError(t, err)
		assert.Greater(t, schemaBytes, int64(0))
		assert.Equal(t, base.TotalBytes+schemaBytes, extended.TotalBytes)
		assert.Equal(t, base.ProtectedBytes+schemaBytes, extended.ProtectedBytes)
		assertProjectionMatchesEstimator(t, state, extended)
	})

	t.Run("reasoning replayed only when enabled", func(t *testing.T) {
		off := mustPlanner(t, limits, state, RequestShape{ReplayReasoning: false})
		on := mustPlanner(t, limits, state, RequestShape{ReplayReasoning: true})
		reasoning := "RÉASONING-CONTENT"
		message := assistantTextWithReasoning("answer", reasoning)
		history := []llms.MessageContent{sys("S"), human("TASK"), message}
		input := ProjectionInput{History: history, Layout: layout, UnseenStart: len(history)}
		without, err := off.Project(input)
		require.NoError(t, err)
		with, err := on.Project(input)
		require.NoError(t, err)
		wantDelta := int64(len(reasoningLabel) + len(reasoning))
		assert.Equal(t, without.TotalBytes+wantDelta, with.TotalBytes)
		assert.Equal(t, without.ProtectedBytes, with.ProtectedBytes)
	})

	t.Run("unseen suffix and immutable segments are protected", func(t *testing.T) {
		planner := mustPlanner(t, limits, state, RequestShape{
			Tools: []llms.Tool{testToolDeclaration("read_file")},
		})
		static := sys(fixedWidth("STATIC", 30))
		pinned := human(fixedWidth("PINNED", 30))
		prior := human(fixedWidth("PRIOR", 30))
		example := human(fixedWidth("EXAMPLE", 30))
		inheritedOne := human(fixedWidth("INH1", 30))
		inheritedTwo := assistantText(fixedWidth("INH2", 30))
		task := sys("AGENT-TASK")
		workOne := human(fixedWidth("WORK1", 30))
		unseenCall := aiToolCalls("unseen", "read_file")
		unseenResult := toolResp("unseen-0", "read_file", fixedWidth("RESULT", 30))
		history := []llms.MessageContent{
			static, pinned, prior, example, inheritedOne, inheritedTwo, task,
			workOne, unseenCall, unseenResult,
		}
		layout := NewForkLayout(ForkCounts{
			ProtectedStatic: 1, ProtectedPinnedMemory: 1, EligiblePriorSummary: 1,
			ProtectedExamples: 1, EligibleInherited: 2, ProtectedTask: 1,
		})
		unseenStart := 8
		got, err := planner.Project(ProjectionInput{
			History: history, Layout: layout, UnseenStart: unseenStart,
		})
		require.NoError(t, err)
		schemaBytes, err := measureToolDeclarations([]llms.Tool{testToolDeclaration("read_file")})
		require.NoError(t, err)
		immutable := measureMessage(static, false) +
			measureMessage(pinned, false) +
			measureMessage(example, false) +
			measureMessage(task, false)
		unseen := measureMessage(unseenCall, false) + measureMessage(unseenResult, false)
		assert.Equal(t, schemaBytes+immutable+unseen, got.ProtectedBytes)
		total := int64(0)
		for _, message := range history {
			total += measureMessage(message, false)
		}
		assert.Equal(t, schemaBytes+total, got.TotalBytes)
		assertProjectionMatchesEstimator(t, state, got)
	})
}

func fillerHistory(fillerBytes int) ([]llms.MessageContent, Layout) {
	history := make([]llms.MessageContent, 0, 3)
	for i := range 2 {
		history = append(history, sys(fmt.Sprintf("protected-%d", i)))
	}
	history = append(history, human(strings.Repeat("x", fillerBytes)))
	return history, NewMinimalLayout(2)
}

func findProjectedSafe(t *testing.T, planner *Planner, want int64) ([]llms.MessageContent, Layout) {
	t.Helper()
	project := func(length int) Projection {
		history, layout := fillerHistory(length)
		projection, err := planner.Project(ProjectionInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.NoError(t, err)
		return projection
	}
	high := 1
	for project(high).Forecast.SafeTokens < want {
		high *= 2
		require.Less(t, high, 1<<30)
	}
	low := 0
	for low < high {
		mid := low + (high-low)/2
		if project(mid).Forecast.SafeTokens >= want {
			high = mid
		} else {
			low = mid + 1
		}
	}
	history, layout := fillerHistory(low)
	projection, err := planner.Project(ProjectionInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	require.Equal(t, want, projection.Forecast.SafeTokens, "filler length %d", low)
	return history, layout
}

func TestPlanner_AnchoredProjection(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	layout := NewMinimalLayout(2)
	history := []llms.MessageContent{
		sys(fixedWidth("S", 100)),
		human(fixedWidth("TASK", 100)),
		human(fixedWidth("WORK", 400)),
	}

	t.Run("removal credits at lower density", func(t *testing.T) {
		state := contextestimator.State{
			Density: 0.4, Variance: 0.0016,
			HasAnchor: true, AnchorBytes: 1_000_000, AnchorTokens: 600_000,
		}
		planner := mustPlanner(t, limits, state, RequestShape{})
		projection, err := planner.Project(ProjectionInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.NoError(t, err)
		require.Less(t, projection.TotalBytes, state.AnchorBytes)
		removed := float64(state.AnchorBytes - projection.TotalBytes)
		wantCentral := float64(state.AnchorTokens) - state.Density*removed
		assert.InDelta(t, wantCentral, projection.Forecast.CentralTokens, 1e-6)
		assert.Greater(t, projection.Forecast.MarginTokens, 0.0)
		assert.Greater(t, projection.Forecast.SafeTokens, int64(math.Ceil(wantCentral)))
		assertProjectionMatchesEstimator(t, state, projection)
	})

	t.Run("protected bytes bound removal credit", func(t *testing.T) {
		state := contextestimator.State{
			Density: 0.4, Variance: 0.0016,
			HasAnchor: true, AnchorBytes: 1_000_000, AnchorTokens: 30_000,
		}
		planner := mustPlanner(t, limits, state, RequestShape{})
		low, err := planner.Project(ProjectionInput{
			History: history, Layout: NewMinimalLayout(1), UnseenStart: len(history),
		})
		require.NoError(t, err)
		high, err := planner.Project(ProjectionInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.NoError(t, err)
		require.Equal(t, low.TotalBytes, high.TotalBytes)
		require.Less(t, low.ProtectedBytes, high.ProtectedBytes)
		assert.Zero(t, low.Forecast.CentralTokens)
		assert.Zero(t, high.Forecast.CentralTokens)
		assert.Equal(t, int64(math.Ceil(low.Forecast.MarginTokens)), low.Forecast.SafeTokens)
		assert.Equal(t, int64(math.Ceil(high.Forecast.MarginTokens)), high.Forecast.SafeTokens)
		assert.Greater(t, high.Forecast.SafeTokens, low.Forecast.SafeTokens)
		assertProjectionMatchesEstimator(t, state, low)
		assertProjectionMatchesEstimator(t, state, high)
	})
}

func TestPlanner_Boundaries(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 131072,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 16384,
	})
	assert.Equal(t, 65536, limits.TargetTokens)
	assert.Equal(t, 98304, limits.TriggerTokens)
	assert.Equal(t, 114688, limits.InputLimitTokens)
	assert.Equal(t, 98304, limits.EffectiveTriggerTokens)
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	state := coldState()

	cases := []struct {
		name        string
		wantSafe    int64
		wantTrigger bool
		wantFits    bool
	}{
		{name: "below effective trigger", wantSafe: 98303, wantTrigger: false, wantFits: true},
		{name: "exact effective trigger", wantSafe: 98304, wantTrigger: true, wantFits: true},
		{name: "exact input limit", wantSafe: 114688, wantTrigger: true, wantFits: true},
		{name: "one token above input limit", wantSafe: 114689, wantTrigger: true, wantFits: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			history, layout := findProjectedSafe(t, planner, tc.wantSafe)
			projection, err := planner.Project(ProjectionInput{
				History: history, Layout: layout, UnseenStart: len(history),
			})
			require.NoError(t, err)
			assert.Equal(t, tc.wantSafe, projection.Forecast.SafeTokens)
			assertProjectionMatchesEstimator(t, state, projection)
			plan, err := planner.Plan(PlanInput{
				History: history, Layout: layout, UnseenStart: len(history),
			})
			require.NoError(t, err)
			assert.Equal(t, tc.wantSafe, plan.Before.Forecast.SafeTokens)
			assert.Equal(t, tc.wantTrigger, plan.Triggered)
			assert.Equal(t, tc.wantFits, plan.FitsInputLimit)
			if !tc.wantTrigger {
				assert.Equal(t, PlanBelowTrigger, plan.Outcome)
				assert.Empty(t, plan.Regions)
				return
			}
			assert.Equal(t, PlanTargetReached, plan.Outcome)
			require.Len(t, plan.Regions, 1)
			assert.LessOrEqual(t, plan.Planned.Forecast.SafeTokens, int64(limits.TargetTokens))
			assert.True(t, plan.Planned.Fits(limits))
			if tc.wantSafe == int64(limits.EffectiveTriggerTokens) {
				assert.Less(t, plan.Before.Forecast.CentralTokens, float64(limits.EffectiveTriggerTokens))
				assert.Greater(t, plan.Before.Forecast.MarginTokens, 0.0)
			}
		})
	}
}

func TestPlanner_ReserveLowersEffectiveTrigger(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 131072,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 50000,
	})
	require.Equal(t, 81072, limits.EffectiveTriggerTokens)
	require.Equal(t, 81072, limits.InputLimitTokens)
	planner := mustPlanner(t, limits, coldState(), RequestShape{})

	historyBelow, layout := findProjectedSafe(t, planner, int64(limits.EffectiveTriggerTokens)-1)
	below, err := planner.Plan(PlanInput{
		History: historyBelow, Layout: layout, UnseenStart: len(historyBelow),
	})
	require.NoError(t, err)
	assert.False(t, below.Triggered)
	assert.Equal(t, PlanBelowTrigger, below.Outcome)

	historyAt, layout := findProjectedSafe(t, planner, int64(limits.EffectiveTriggerTokens))
	at, err := planner.Plan(PlanInput{
		History: historyAt, Layout: layout, UnseenStart: len(historyAt),
	})
	require.NoError(t, err)
	assert.True(t, at.Triggered)
	assert.True(t, at.FitsInputLimit)
	assert.Equal(t, PlanTargetReached, at.Outcome)

	historyAbove, layout := findProjectedSafe(t, planner, int64(limits.InputLimitTokens)+1)
	above, err := planner.Plan(PlanInput{
		History: historyAbove, Layout: layout, UnseenStart: len(historyAbove),
	})
	require.NoError(t, err)
	assert.True(t, above.Triggered)
	assert.False(t, above.FitsInputLimit)
}

func TestPlanner_WorkingPrefixSelectionAndUnseenRetention(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history := []llms.MessageContent{
		sys("SYSTEM-PROTECTED"),
		human("TASK-PROTECTED"),
	}
	for i := range 6 {
		history = append(history, human(fixedWidth(fmt.Sprintf("G%d", i), 240)))
	}
	unseenStart := len(history)
	history = append(history,
		aiToolCalls("unseen", "read", "write"),
		toolResp("unseen-0", "read", fixedWidth("RESULT-A", 120)),
		toolResp("unseen-1", "write", fixedWidth("RESULT-B", 120)),
	)
	layout := NewMinimalLayout(2)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: unseenStart,
	})
	require.NoError(t, err)
	require.Equal(t, PlanTargetReached, plan.Outcome)
	assert.True(t, plan.Before.Triggered(limits))
	assert.LessOrEqual(t, plan.Planned.Forecast.SafeTokens, int64(limits.TargetTokens))
	require.Len(t, plan.Regions, 1)
	region := plan.Regions[0]
	assert.Equal(t, RegionWorking, region.Region)
	require.Len(t, region.RemovedRanges, 1)
	assert.Equal(t, 2, region.RemovedRanges[0].Start)
	assert.Greater(t, region.RemovedRanges[0].End, 2)
	assert.LessOrEqual(t, region.RemovedRanges[0].End, unseenStart)
	assert.Equal(t, region.RemovedRanges[0].End, region.RetainedRange.Start)
	assert.Equal(t, len(history), region.RetainedRange.End)
	assert.Equal(t, replacementBytesForTest(t, region), region.ReplacementBytes)
	assert.Equal(t, int64(0), region.ReminderBytes)

	// Verify the selected prefix is the shortest one reaching the target.
	removedCount := region.RemovedRanges[0].End - 2
	require.Greater(t, removedCount, 1)
	previousBytes := int64(0)
	for i := range removedCount - 1 {
		previousBytes += measureMessage(history[2+i], false)
	}
	_, previousBudget, previousReserved, previousReplacement, err := planReplacement(
		previousBytes, 0, state.Density, limits.TargetTokens,
	)
	require.NoError(t, err)
	assert.Greater(t, previousBudget, int64(0))
	previousTotal := plan.Before.TotalBytes - previousBytes + previousReplacement
	previous, err := planner.projectSizes(previousTotal, plan.Before.ProtectedBytes, 0)
	require.NoError(t, err)
	assert.Greater(t, previous.Forecast.SafeTokens, int64(limits.TargetTokens))
	assert.Greater(t, previousReserved, int64(0))

	// The unseen group stays inside the retained tail.
	assert.LessOrEqual(t, region.RetainedRange.Start, unseenStart)
	assert.Greater(t, region.RetainedRange.End, unseenStart)
}

func TestPlanner_TwoRegionsAndSeparateBudgets(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 5000,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})

	static := sys(fixedWidth("STATIC", 30))
	pinned := human(fixedWidth("PINNED", 30))
	prior := human(fixedWidth("PRIOR", 300))
	example := human(fixedWidth("EXAMPLE", 30))
	inherited := make([]llms.MessageContent, 0, 6)
	for i := range 6 {
		if i%2 == 0 {
			inherited = append(inherited, human(fixedWidth(fmt.Sprintf("INH%d", i), 300)))
		} else {
			inherited = append(inherited, assistantText(fixedWidth(fmt.Sprintf("INH%d", i), 300)))
		}
	}
	agent := sys("AGENT")
	task := human(fixedWidth("TASK", 30))
	working := make([]llms.MessageContent, 0, 12)
	for i := range 12 {
		working = append(working, human(fixedWidth(fmt.Sprintf("WORK%d", i), 300)))
	}
	history := []llms.MessageContent{static, pinned, prior, example}
	history = append(history, inherited...)
	history = append(history, agent, task)
	history = append(history, working...)
	unseenStart := len(history)
	history = append(history,
		aiToolCalls("unseen", "read"),
		toolResp("unseen-0", "read", fixedWidth("RESULT", 40)),
	)
	layout := NewForkLayout(ForkCounts{
		ProtectedStatic: 1, ProtectedPinnedMemory: 1, EligiblePriorSummary: 1,
		ProtectedExamples: 1, EligibleInherited: 6, ProtectedTask: 2,
	})
	plan, err := planner.Plan(PlanInput{
		History:                history,
		Layout:                 layout,
		UnseenStart:            unseenStart,
		InheritedReminderBytes: 41,
		WorkingReminderBytes:   67,
	})
	require.NoError(t, err)
	require.Equal(t, PlanTargetReached, plan.Outcome, "blocker=%s planned=%+v", plan.Blocker, plan.Planned)
	require.Len(t, plan.Regions, 2)

	inhRegion := plan.Regions[0]
	workRegion := plan.Regions[1]
	assert.Equal(t, RegionInherited, inhRegion.Region)
	assert.Equal(t, RegionWorking, workRegion.Region)
	assert.Equal(t, int64(41), inhRegion.ReminderBytes)
	assert.Equal(t, int64(67), workRegion.ReminderBytes)
	assert.Equal(t, replacementBytesForTest(t, inhRegion), inhRegion.ReplacementBytes)
	assert.Equal(t, replacementBytesForTest(t, workRegion), workRegion.ReplacementBytes)

	assert.Equal(t, []SourceRange{
		{Start: 2, End: 3},
		{Start: 4, End: 10},
	}, inhRegion.RemovedRanges)
	assert.Equal(t, SourceRange{Start: 10, End: 10}, inhRegion.RetainedRange)
	wantInheritedRemoved := measureMessage(prior, false)
	for _, message := range inherited {
		wantInheritedRemoved += measureMessage(message, false)
	}
	assert.Equal(t, wantInheritedRemoved, inhRegion.RemovedBytes)
	assert.Equal(t, int64(math.Ceil(state.Density*float64(inhRegion.RemovedBytes))), inhRegion.RemovedTokens)
	assert.Equal(t, 12, workRegion.RemovedRanges[0].Start)
	assert.LessOrEqual(t, workRegion.RemovedRanges[0].End, unseenStart)
	assert.Equal(t, workRegion.RemovedRanges[0].End, workRegion.RetainedRange.Start)
	assert.Equal(t, len(history), workRegion.RetainedRange.End)

	expectedInhBudget := expectedSummaryBudget(inhRegion.RemovedTokens, limits.TargetTokens)
	assert.Equal(t, expectedInhBudget, inhRegion.SummaryBudgetTokens)
	expectedWorkBudget := expectedSummaryBudget(workRegion.RemovedTokens, limits.TargetTokens)
	assert.Equal(t, expectedWorkBudget, workRegion.SummaryBudgetTokens)
	assert.NotEqual(t, inhRegion.SummaryBudgetTokens, workRegion.SummaryBudgetTokens)

	expectedTotal := plan.Before.TotalBytes
	for _, region := range plan.Regions {
		expectedTotal = expectedTotal - region.RemovedBytes + region.ReplacementBytes
	}
	assert.Equal(t, expectedTotal, plan.Planned.TotalBytes)
	assert.Equal(t, plan.Before.ProtectedBytes, plan.Planned.ProtectedBytes)
	assertProjectionMatchesEstimator(t, state, plan.Planned)
	assert.LessOrEqual(t, plan.Planned.Forecast.SafeTokens, int64(limits.TargetTokens))
}

func replacementBytesForTest(t *testing.T, region RegionPlan) int64 {
	t.Helper()
	value, err := replacementMessageBytes(region.ReservedSummaryBytes, region.ReminderBytes)
	require.NoError(t, err)
	return value
}

func expectedSummaryBudget(removedTokens int64, softTarget int) int64 {
	minimum := removedTokens
	if int64(softTarget) < minimum {
		minimum = int64(softTarget)
	}
	budget := minimum / 10
	if minimum%10 != 0 {
		budget++
	}
	if budget < 1 {
		budget = 1
	}
	return budget
}

func TestPlanner_InheritedBeforeWorking(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.72, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	static := sys(fixedWidth("STATIC", 30))
	pinned := human(fixedWidth("PINNED", 30))
	prior := human(fixedWidth("PRIOR", 300))
	example := human(fixedWidth("EXAMPLE", 30))
	inherited := make([]llms.MessageContent, 0, 8)
	for i := range 8 {
		inherited = append(inherited, human(fixedWidth(fmt.Sprintf("INH%d", i), 300)))
	}
	agent := sys("AGENT")
	task := human(fixedWidth("TASK", 30))
	working := human(fixedWidth("WORK", 300))
	history := []llms.MessageContent{static, pinned, prior, example}
	history = append(history, inherited...)
	history = append(history, agent, task, working)
	unseenStart := len(history)
	history = append(history, aiToolCalls("unseen", "read"))
	history = append(history, toolResp("unseen-0", "read", fixedWidth("RESULT", 40)))
	layout := NewForkLayout(ForkCounts{
		ProtectedStatic: 1, ProtectedPinnedMemory: 1, EligiblePriorSummary: 1,
		ProtectedExamples: 1, EligibleInherited: 8, ProtectedTask: 2,
	})
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: unseenStart,
		InheritedReminderBytes: 20, WorkingReminderBytes: 30,
	})
	require.NoError(t, err)
	require.Equal(t, PlanTargetReached, plan.Outcome, "blocker=%s", plan.Blocker)
	require.Len(t, plan.Regions, 1)
	region := plan.Regions[0]
	assert.Equal(t, RegionInherited, region.Region)
	require.Len(t, region.RemovedRanges, 2)
	assert.Equal(t, SourceRange{Start: 2, End: 3}, region.RemovedRanges[0])
	assert.Equal(t, 4, region.RemovedRanges[1].Start)
	assert.LessOrEqual(t, region.RemovedRanges[1].End, 12)
	assert.Equal(t, region.RemovedRanges[1].End, region.RetainedRange.Start)
	assert.Equal(t, 12, region.RetainedRange.End)
}

func TestPlanner_SummaryOwnershipLeadingMessages(t *testing.T) {
	t.Run("working summary is skipped as a unit and consumed on cut", func(t *testing.T) {
		limits := mustLimits(t, LimitInput{
			Backend: "primary", ContextTokens: 1000,
			TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
		})
		planner := mustPlanner(t, limits, coldState(), RequestShape{})
		previousSummary := human(fixedWidth("PREVIOUS-SUMMARY", 240))
		history := []llms.MessageContent{sys("S"), human("TASK"), previousSummary}
		for i := range 5 {
			history = append(history, human(fixedWidth(fmt.Sprintf("W%d", i), 240)))
		}
		layout := NewMinimalLayout(2)
		plan, err := planner.Plan(PlanInput{
			History: history, Layout: layout, WorkingSummary: true,
			UnseenStart: len(history),
		})
		require.NoError(t, err)
		require.Equal(t, PlanTargetReached, plan.Outcome)
		require.Len(t, plan.Regions, 1)
		region := plan.Regions[0]
		require.Len(t, region.RemovedRanges, 1)
		assert.Equal(t, 2, region.RemovedRanges[0].Start)
		assert.Greater(t, region.RemovedRanges[0].End, 3)
		removedBytes := int64(0)
		for _, message := range history[region.RemovedRanges[0].Start:region.RemovedRanges[0].End] {
			removedBytes += measureMessage(message, false)
		}
		assert.Equal(t, removedBytes, region.RemovedBytes)
		assert.Greater(t, removedBytes, measureMessage(previousSummary, false))
		assert.Equal(t, region.RemovedRanges[0].End, region.RetainedRange.Start)
	})

	t.Run("inherited summary is consumed with inherited material", func(t *testing.T) {
		limits := mustLimits(t, LimitInput{
			Backend: "primary", ContextTokens: 1000,
			TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
		})
		planner := mustPlanner(t, limits, coldState(), RequestShape{})
		summary := human(fixedWidth("INH-SUMMARY", 300))
		history := []llms.MessageContent{
			sys("S"), summary,
			human(fixedWidth("INH1", 300)),
			human(fixedWidth("INH2", 300)),
			human(fixedWidth("INH3", 300)),
			human("TASK"),
			human("WORK"),
		}
		layout := NewForkLayout(ForkCounts{
			ProtectedStatic: 1, EligibleInherited: 4, ProtectedTask: 1,
		})
		plan, err := planner.Plan(PlanInput{
			History: history, Layout: layout, InheritedSummary: true,
			UnseenStart: len(history),
		})
		require.NoError(t, err)
		require.Equal(t, PlanTargetReached, plan.Outcome)
		require.Len(t, plan.Regions, 1)
		region := plan.Regions[0]
		assert.Equal(t, RegionInherited, region.Region)
		require.Len(t, region.RemovedRanges, 1)
		assert.Equal(t, 1, region.RemovedRanges[0].Start)
		assert.Greater(t, region.RemovedRanges[0].End, 2)
		assert.LessOrEqual(t, region.RemovedRanges[0].End, 5)
		removedBytes := int64(0)
		for _, message := range history[region.RemovedRanges[0].Start:region.RemovedRanges[0].End] {
			removedBytes += measureMessage(message, false)
		}
		assert.Equal(t, removedBytes, region.RemovedBytes)
		assert.Equal(t, region.RemovedRanges[0].End, region.RetainedRange.Start)
	})
}

func TestPlanner_BelowTriggerSkipsMaterialBuild(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history := []llms.MessageContent{
		sys("S"), human("TASK"), human("SUMMARY"), human("W"),
	}
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: NewMinimalLayout(2),
		WorkingSummary: true, UnseenStart: 2,
	})
	require.NoError(t, err)
	assert.False(t, plan.Triggered)
	assert.Equal(t, PlanBelowTrigger, plan.Outcome)
	assert.Equal(t, BlockerNone, plan.Blocker)
	assert.Empty(t, plan.Regions)
	assert.Equal(t, plan.Before, plan.Planned)
	assert.Equal(t, limits, plan.Limits)
	assert.Equal(t, state, plan.Calibration)
}

func TestPlanner_NoEligibleGroups(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	history := []llms.MessageContent{
		sys(fixedWidth("S", 600)),
		human(fixedWidth("TASK", 600)),
	}
	layout := NewMinimalLayout(len(history))
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	assert.True(t, plan.Triggered)
	assert.Equal(t, PlanNoEligibleGroups, plan.Outcome)
	assert.Equal(t, BlockerIrreducibleProtectedContext, plan.Blocker)
	assert.Empty(t, plan.Regions)
	assert.Equal(t, plan.Before, plan.Planned)
	assert.Equal(t, plan.Before.TotalBytes, plan.Before.ProtectedBytes)

	hugeUnseenHistory := []llms.MessageContent{
		sys(fixedWidth("S", 30)),
		human(fixedWidth("TASK", 30)),
		aiToolCalls("unseen", "read"),
		toolResp("unseen-0", "read", fixedWidth("HUGE", 2000)),
	}
	hugeUnseen, err := planner.Plan(PlanInput{
		History: hugeUnseenHistory, Layout: layout, UnseenStart: 2,
	})
	require.NoError(t, err)
	assert.Equal(t, PlanNoEligibleGroups, hugeUnseen.Outcome)
	assert.Equal(t, BlockerOversizedUnseenResult, hugeUnseen.Blocker)
	assert.Empty(t, hugeUnseen.Regions)
}

func TestPlanner_TargetBlockedByProtectedContext(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	history := []llms.MessageContent{
		sys(fixedWidth("S", 1500)),
		human(fixedWidth("TASK", 1500)),
		human(fixedWidth("WORK", 300)),
	}
	layout := NewMinimalLayout(2)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	assert.True(t, plan.Triggered)
	assert.Equal(t, PlanPartialReduction, plan.Outcome)
	assert.Equal(t, BlockerIrreducibleProtectedContext, plan.Blocker)
	require.Len(t, plan.Regions, 1)
	assert.Equal(t, RegionWorking, plan.Regions[0].Region)
	assert.Equal(t, []SourceRange{{Start: 2, End: 3}}, plan.Regions[0].RemovedRanges)
	assert.Greater(t, plan.Planned.Forecast.SafeTokens, int64(limits.TargetTokens))
	assert.False(t, plan.Planned.Fits(limits))
}

func TestPlanner_PartialReductionFitsInputLimit(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	history := []llms.MessageContent{
		sys(fixedWidth("S", 1100)),
		human("TASK"),
		human(fixedWidth("WORK", 300)),
	}
	layout := NewMinimalLayout(2)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	assert.True(t, plan.Triggered)
	assert.Equal(t, PlanPartialReduction, plan.Outcome)
	assert.Equal(t, BlockerIrreducibleProtectedContext, plan.Blocker)
	require.Len(t, plan.Regions, 1)
	assert.Greater(t, plan.Planned.Forecast.SafeTokens, int64(limits.TargetTokens))
	assert.True(t, plan.Planned.Fits(limits))
}

func TestPlanner_OversizedUnseenResult(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	history := []llms.MessageContent{
		sys(fixedWidth("S", 30)),
		human(fixedWidth("TASK", 30)),
		human(fixedWidth("OLD", 300)),
		aiToolCalls("unseen", "read"),
		toolResp("unseen-0", "read", fixedWidth("HUGE", 2000)),
	}
	layout := NewMinimalLayout(2)
	unseenStart := 3
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: unseenStart,
	})
	require.NoError(t, err)
	assert.True(t, plan.Triggered)
	assert.Equal(t, PlanPartialReduction, plan.Outcome)
	assert.Equal(t, BlockerOversizedUnseenResult, plan.Blocker)
	require.Len(t, plan.Regions, 1)
	assert.Equal(t, []SourceRange{{Start: 2, End: 3}}, plan.Regions[0].RemovedRanges)
	assert.Equal(t, unseenStart, plan.Regions[0].RetainedRange.Start)
	assert.Equal(t, len(history), plan.Regions[0].RetainedRange.End)
	assert.Greater(t, plan.Planned.Forecast.SafeTokens, int64(limits.TargetTokens))
	assert.False(t, plan.Planned.Fits(limits))
}

func TestPlanner_MultipleToolResponsesWholeGroup(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	call := llms.MessageContent{
		Role: llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{
			llms.ToolCall{ID: "c1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "read", Arguments: `{"p":"é"}`}},
			llms.ToolCall{ID: "c2", Type: "function", FunctionCall: &llms.FunctionCall{Name: "write", Arguments: `{"p":"a"}`}},
		},
	}
	history := []llms.MessageContent{
		sys("S"),
		call,
		toolResp("c1", "read", fixedWidth("RESULT-ONE", 500)),
		toolResp("c2", "write", fixedWidth("RESULT-TWO", 500)),
		human("TAIL"),
	}
	layout := NewMinimalLayout(1)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	require.Equal(t, PlanTargetReached, plan.Outcome)
	require.Len(t, plan.Regions, 1)
	region := plan.Regions[0]
	assert.Equal(t, []SourceRange{{Start: 1, End: 4}}, region.RemovedRanges)
	assert.Equal(t, SourceRange{Start: 4, End: 5}, region.RetainedRange)
	assert.Equal(t, measureMessage(call, false)+
		measureMessage(history[2], false)+
		measureMessage(history[3], false), region.RemovedBytes)

	_, err = planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: 2,
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "interaction group")
}

func TestPlanner_NonASCIIAffectsBytesAndBudget(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := fixedDensityState(1.0)
	planner := mustPlanner(t, limits, state, RequestShape{})
	text := strings.Repeat("é", 400)
	history := []llms.MessageContent{sys("S"), human("TASK"), human(text)}
	layout := NewMinimalLayout(2)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	require.Equal(t, PlanTargetReached, plan.Outcome)
	require.Len(t, plan.Regions, 1)
	region := plan.Regions[0]
	wantBytes := measureMessage(history[2], false)
	assert.Equal(t, wantBytes, region.RemovedBytes)
	assert.Equal(t, wantBytes, region.RemovedTokens)
	assert.Equal(t, expectedSummaryBudget(wantBytes, limits.TargetTokens), region.SummaryBudgetTokens)
	assert.Equal(t, 800, len(text))
	assert.Equal(t, 400, utf8.RuneCountInString(text))
	assert.Greater(t, wantBytes, int64(len(text)))
}

func TestReplacementMath(t *testing.T) {
	overhead := humanTextMessageOverhead()
	cases := []struct {
		name         string
		removed      int64
		reminder     int64
		density      float64
		target       int
		wantTokens   int64
		wantBudget   int64
		wantReserved int64
		wantReplace  int64
	}{
		{
			name: "under cap", removed: 100, reminder: 17, density: 1.0, target: 500,
			wantTokens: 100, wantBudget: 10, wantReserved: 10,
			wantReplace: overhead + 10 + 2 + 17,
		},
		{
			name: "round budget up", removed: 101, reminder: 0, density: 1.0, target: 500,
			wantTokens: 101, wantBudget: 11, wantReserved: 11,
			wantReplace: overhead + 11,
		},
		{
			name: "minimum one token", removed: 1, reminder: 0, density: 0.02, target: 500,
			wantTokens: 1, wantBudget: 1, wantReserved: 50,
			wantReplace: overhead + 50,
		},
		{
			name: "capped by target", removed: 5000, reminder: 29, density: 1.0, target: 500,
			wantTokens: 5000, wantBudget: 50, wantReserved: 50,
			wantReplace: overhead + 50 + 2 + 29,
		},
		{
			name: "fractional density", removed: 2000, reminder: 31, density: 0.45, target: 65536,
			wantTokens: 900, wantBudget: 90, wantReserved: 200,
			wantReplace: overhead + 200 + 2 + 31,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tokens, budget, reserved, replacement, err := planReplacement(
				tc.removed, tc.reminder, tc.density, tc.target,
			)
			require.NoError(t, err)
			assert.Equal(t, tc.wantTokens, tokens)
			assert.Equal(t, tc.wantBudget, budget)
			assert.Equal(t, tc.wantReserved, reserved)
			assert.Equal(t, tc.wantReplace, replacement)
		})
	}
	_, err := replacementMessageBytes(-1, 0)
	assert.Error(t, err)
	_, err = replacementMessageBytes(1, -1)
	assert.Error(t, err)
	_, _, _, _, err = planReplacement(0, 0, 1, 500)
	assert.Error(t, err)
	_, _, _, _, err = planReplacement(100, -1, 1, 500)
	assert.Error(t, err)
}

func TestPlanner_NoProgress(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	history := []llms.MessageContent{
		sys(fixedWidth("S", 1300)),
		human("TINY"),
	}
	layout := NewMinimalLayout(1)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
		WorkingReminderBytes: 2000,
	})
	require.NoError(t, err)
	assert.True(t, plan.Triggered)
	assert.Equal(t, PlanNoProgress, plan.Outcome)
	assert.Equal(t, BlockerIrreducibleProtectedContext, plan.Blocker)
	assert.Empty(t, plan.Regions)
	assert.Equal(t, plan.Before, plan.Planned)
}

func TestPlanner_OversizedReminderNoProgress(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	history := []llms.MessageContent{
		sys(fixedWidth("S", 60)),
		human(fixedWidth("TASK", 60)),
	}
	for i := range 10 {
		history = append(history, human(fixedWidth(fmt.Sprintf("OLD%d", i), 300)))
	}
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: NewMinimalLayout(2), UnseenStart: len(history),
	})
	require.NoError(t, err)
	require.True(t, plan.Triggered)
	protectedOnly, err := planner.projectSizes(plan.Before.ProtectedBytes, plan.Before.ProtectedBytes, 0)
	require.NoError(t, err)
	require.LessOrEqual(t, protectedOnly.Forecast.SafeTokens, int64(limits.TargetTokens))

	reminder := plan.Before.TotalBytes + 1
	plan, err = planner.Plan(PlanInput{
		History: history, Layout: NewMinimalLayout(2), UnseenStart: len(history),
		WorkingReminderBytes: reminder,
	})
	require.NoError(t, err)
	assert.Equal(t, PlanNoProgress, plan.Outcome)
	assert.Equal(t, BlockerOversizedReplacement, plan.Blocker)
	assert.Empty(t, plan.Regions)
	assert.Equal(t, plan.Before, plan.Planned)
}

func TestPlanner_RecheckCandidate(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history := []llms.MessageContent{
		sys("SYSTEM-PROTECTED"),
		human("TASK-PROTECTED"),
	}
	for i := range 5 {
		history = append(history, human(fixedWidth(fmt.Sprintf("G%d", i), 300)))
	}
	layout := NewMinimalLayout(2)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	require.Equal(t, PlanTargetReached, plan.Outcome)
	require.Len(t, plan.Regions, 1)
	removed := plan.Regions[0].RemovedRanges[0]

	summaryText := strings.Repeat("s", int(plan.Regions[0].ReservedSummaryBytes))
	candidate := make([]llms.MessageContent, 0, len(history))
	candidate = append(candidate, history[:removed.Start]...)
	candidate = append(candidate, human(summaryText))
	candidate = append(candidate, history[removed.End:]...)
	check, err := planner.Recheck(plan, ProjectionInput{
		History: candidate, Layout: layout, UnseenStart: len(candidate),
	})
	require.NoError(t, err)
	assert.Equal(t, plan.Planned, check.Estimate)
	assert.True(t, check.Shrunk)
	assert.True(t, check.TargetReached)
	assert.True(t, check.FitsInputLimit)

	removedSum := int64(0)
	for _, message := range history[removed.Start:removed.End] {
		removedSum += measureMessage(message, false)
	}
	equalText := strings.Repeat("s", int(removedSum-humanTextMessageOverhead()))
	equal := make([]llms.MessageContent, 0, len(history))
	equal = append(equal, history[:removed.Start]...)
	equal = append(equal, human(equalText))
	equal = append(equal, history[removed.End:]...)
	equalCheck, err := planner.Recheck(plan, ProjectionInput{
		History: equal, Layout: layout, UnseenStart: len(equal),
	})
	require.NoError(t, err)
	assert.Equal(t, plan.Before.TotalBytes, equalCheck.Estimate.TotalBytes)
	assert.False(t, equalCheck.Shrunk)

	oversizedText := strings.Repeat("s", int(plan.Before.TotalBytes)+100)
	oversized := make([]llms.MessageContent, 0, len(history))
	oversized = append(oversized, history[:removed.Start]...)
	oversized = append(oversized, human(oversizedText))
	oversized = append(oversized, history[removed.End:]...)
	oversizedCheck, err := planner.Recheck(plan, ProjectionInput{
		History: oversized, Layout: layout, UnseenStart: len(oversized),
	})
	require.NoError(t, err)
	assert.False(t, oversizedCheck.Shrunk)
	assert.False(t, oversizedCheck.FitsInputLimit)

	otherLimits := mustLimits(t, LimitInput{
		ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	otherPlanner := mustPlanner(t, otherLimits, state, RequestShape{})
	_, err = otherPlanner.Recheck(plan, ProjectionInput{
		History: candidate, Layout: layout, UnseenStart: len(candidate),
	})
	require.Error(t, err)

	otherStatePlanner := mustPlanner(t, limits, fixedDensityState(0.8), RequestShape{})
	_, err = otherStatePlanner.Recheck(plan, ProjectionInput{
		History: candidate, Layout: layout, UnseenStart: len(candidate),
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "calibration")
}

func TestPlanner_RecheckRejectsMalformedInheritedCandidate(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	planner := mustPlanner(t, limits, coldState(), RequestShape{})
	layout := NewForkLayout(ForkCounts{
		ProtectedStatic: 1, EligiblePriorSummary: 1, EligibleInherited: 1,
	})
	valid := []llms.MessageContent{
		sys("S"), human("PRIOR"), human("INHERITED"), human("WORK"),
	}
	plan, err := planner.Plan(PlanInput{
		History: valid, Layout: layout, UnseenStart: len(valid),
	})
	require.NoError(t, err)

	cases := []struct {
		name    string
		history []llms.MessageContent
		want    string
	}{
		{
			name: "malformed inherited tool group",
			history: []llms.MessageContent{
				sys("S"), human("PRIOR"), aiToolCalls("missing", "read"), human("WORK"),
			},
			want: "inherited region interaction groups",
		},
		{
			name: "malformed prior summary",
			history: []llms.MessageContent{
				sys("S"), toolResp("orphan", "read", "result"), human("INHERITED"), human("WORK"),
			},
			want: "prior summary region interaction groups",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := planner.Recheck(plan, ProjectionInput{
				History: tc.history, Layout: layout, UnseenStart: len(tc.history),
			})
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.want)
		})
	}
}

func TestPlanner_FrozenBasisLeavesCallerEstimatorUntouched(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	estimator := contextestimator.New()
	actualRequest := contextestimator.RequestSize{TotalBytes: 1000, ProtectedBytes: 100}
	pending, err := estimator.Forecast(actualRequest)
	require.NoError(t, err)
	calibration := estimator.State()
	planner := mustPlanner(t, limits, calibration, RequestShape{})

	history := []llms.MessageContent{
		sys("SYSTEM"), human("TASK"),
		human(fixedWidth("G0", 300)),
		human(fixedWidth("G1", 300)),
		human(fixedWidth("G2", 300)),
	}
	layout := NewMinimalLayout(2)
	layoutSnapshot := cloneLayout(layout)
	original := cloneMessages(history)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	first, err := planner.Project(ProjectionInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	second, err := planner.Project(ProjectionInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	assert.Equal(t, first, second)
	assert.Equal(t, original, history)
	assert.Equal(t, layoutSnapshot, layout)
	assert.NotEqual(t, contextestimator.Forecast{}, plan.Planned.Forecast)
	assert.Equal(t, calibration, estimator.State())

	result, err := estimator.Observe(contextestimator.Observation{
		Request: actualRequest,
		Usage:   contextestimator.Usage{"PromptTokens": 500},
	})
	require.NoError(t, err)
	require.NotNil(t, result.Diagnostic)
	assert.Equal(t, pending, result.Diagnostic.Forecast)
}

func TestPlanner_ValidationAndMalformedInputs(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})

	t.Run("invalid planner inputs", func(t *testing.T) {
		_, err := NewPlanner(Limits{}, state, RequestShape{})
		assert.Error(t, err)
		_, err = NewPlanner(limits, contextestimator.State{}, RequestShape{})
		assert.Error(t, err)
		badTool := llms.Tool{
			Type: "function",
			Function: &llms.FunctionDefinition{
				Name:       "bad",
				Parameters: func() {},
			},
		}
		_, err = NewPlanner(limits, state, RequestShape{Tools: []llms.Tool{badTool}})
		assert.Error(t, err)
	})

	t.Run("empty history", func(t *testing.T) {
		_, err := planner.Project(ProjectionInput{
			History: nil, Layout: NewMinimalLayout(0), UnseenStart: 0,
		})
		assert.Error(t, err)
	})

	t.Run("invalid layout and unseen scope", func(t *testing.T) {
		history := []llms.MessageContent{sys("S"), human("TASK"), human("W")}
		_, err := planner.Project(ProjectionInput{
			History: history, Layout: Layout{}, UnseenStart: len(history),
		})
		assert.Error(t, err)
		_, err = planner.Project(ProjectionInput{
			History: history, Layout: NewMinimalLayout(2), UnseenStart: 1,
		})
		assert.Error(t, err)
		_, err = planner.Project(ProjectionInput{
			History: history, Layout: NewMinimalLayout(2), UnseenStart: len(history) + 1,
		})
		assert.Error(t, err)
	})

	t.Run("unseen boundary inside tool group", func(t *testing.T) {
		history := []llms.MessageContent{
			sys("S"), human("TASK"), aiToolCalls("g", "read"),
			toolResp("g-0", "read", "result"),
		}
		_, err := planner.Project(ProjectionInput{
			History: history, Layout: NewMinimalLayout(2), UnseenStart: 3,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "interaction group")
	})

	t.Run("negative reminder bytes", func(t *testing.T) {
		history := []llms.MessageContent{sys("S"), human("TASK"), human("W")}
		_, err := planner.Plan(PlanInput{
			History: history, Layout: NewMinimalLayout(2), UnseenStart: len(history),
			InheritedReminderBytes: -1,
		})
		assert.Error(t, err)
		_, err = planner.Plan(PlanInput{
			History: history, Layout: NewMinimalLayout(2), UnseenStart: len(history),
			WorkingReminderBytes: -1,
		})
		assert.Error(t, err)
	})

	t.Run("summary ownership mismatches", func(t *testing.T) {
		forkLayout := NewForkLayout(ForkCounts{
			ProtectedStatic: 1, EligiblePriorSummary: 1, EligibleInherited: 1,
		})
		history := []llms.MessageContent{sys("S"), human("PRIOR"), human("INH"), human("WORK")}
		_, err := planner.Plan(PlanInput{
			History: history, Layout: forkLayout, InheritedSummary: true,
			UnseenStart: len(history),
		})
		assert.Error(t, err)

		emptyWorking := NewMinimalLayout(2)
		emptyHistory := []llms.MessageContent{sys("S"), human("TASK")}
		_, err = planner.Plan(PlanInput{
			History: emptyHistory, Layout: emptyWorking, WorkingSummary: true,
			UnseenStart: len(emptyHistory),
		})
		assert.Error(t, err)

		workingHistory := []llms.MessageContent{
			sys("S"), human("TASK"), human(fixedWidth("SUMMARY", 300)),
		}
		for i := range 4 {
			workingHistory = append(workingHistory, human(fixedWidth(fmt.Sprintf("W%d", i), 300)))
		}
		_, err = planner.Plan(PlanInput{
			History: workingHistory, Layout: NewMinimalLayout(2),
			WorkingSummary: true, UnseenStart: 2,
		})
		assert.Error(t, err)
	})

	t.Run("malformed inherited group", func(t *testing.T) {
		layout := NewForkLayout(ForkCounts{
			ProtectedStatic: 1, EligibleInherited: 1,
		})
		history := []llms.MessageContent{sys("S"), aiToolCalls("missing", "read"), human("W")}
		_, err := planner.Plan(PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "interaction groups")
	})
}
