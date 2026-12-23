package sessioncompact

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/require"
)

func TestMixedAnchorPlan(t *testing.T) {
	history, layout := fillerHistory(4000)
	anchor := int64(0)
	for _, m := range history {
		anchor += measureMessage(m, false)
	}
	state := contextestimator.State{Density: .45, Variance: .0032, HasAnchor: true, AnchorTokens: 1800, AnchorBytes: anchor}
	history = append(history, human(fixedWidth("fresh", 600)))
	p := mustPlanner(t, sessionTestLimits(t), state, RequestShape{})
	plan, err := p.Plan(PlanInput{History: history, Layout: layout, UnseenStart: 3, WorkingReminderBytes: 100})
	require.NoError(t, err)
	require.Len(t, plan.Regions, 1)
	removed := measureMessage(history[2], false)
	added := plan.Planned.TotalBytes - anchor + removed
	margin := 2 * math.Sqrt(.0032+.0016+.0036)
	want := math.Ceil(1800 + float64(added)*(.45+margin) - float64(removed)*(.45-margin))
	require.Equal(t, int64(want), plan.Planned.Forecast.SafeTokens)
}

func TestRejectMalformedInteraction(t *testing.T) {
	call := offloadToolCallMessage("a", "read", "{}", "")
	resp := toolResp("a", "read", "ok")
	bad := call
	bad.Role = llms.ChatMessageTypeHuman
	extra := resp
	extra.Parts = append(extra.Parts, llms.TextContent{Text: "extra"})
	hidden := resp
	hidden.Role = llms.ChatMessageTypeHuman
	for _, h := range [][]llms.MessageContent{{bad, resp}, {call, extra}, {hidden}} {
		_, err := groupMessageUnits(h)
		require.Error(t, err)
	}
}

func TestSpillSavingsAndMarkerCollision(t *testing.T) {
	h := []llms.MessageContent{toolResp("a", "read", fixedWidth("first", 1000)), toolResp("b", "read", fixedWidth("second", 999)), toolResp("a", "read", fmt.Sprintf("%s\nOriginal tool result bytes: 1", offloadedToolResultMarker))}
	got := collectToolResponseCandidates(h, nil)
	p := mustPlanner(t, sessionTestLimits(t), coldState(), RequestShape{})
	base, err := p.projectSizes(2500, 2500, 0)
	require.NoError(t, err)
	require.NoError(t, rankOffloads(p, assembledCandidate{projection: base}, resolvedLayout{}, got, "/file"))
	require.Equal(t, int64(999), got[0].originalBytes)
	require.Len(t, got, 3)
}

type cancelOnCommit struct {
	context.Context
	cancel context.CancelFunc
	checks int
	armed  bool
}

func (c *cancelOnCommit) Err() error {
	if c.armed {
		c.checks++
	}
	if c.checks == 2 {
		c.cancel()
	}
	return c.Context.Err()
}

func TestCanceledCommitRetainsState(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	c := &cancelOnCommit{Context: ctx, cancel: cancel}
	history, layout := fillerHistory(3500)
	original := cloneMessages(history)
	s := newSessionForTest(t, sessionTestLimits(t), coldState(), layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
		c.armed = true
		h, l := fillerHistory(20)
		return resultFromHistory(h, l), nil
	}))
	before := s.estimator.State()
	require.ErrorIs(t, s.BeforeRequest(c, &history), context.Canceled)
	require.Equal(t, original, history)
	require.Equal(t, before, s.estimator.State())
	require.False(t, s.pending.valid)
}

func TestFunctionResponseIsStandalone(t *testing.T) {
	msg := toolResp("a", "read", "legacy")
	msg.Role = llms.ChatMessageTypeFunction
	groups, err := groupMessageUnits([]llms.MessageContent{msg})
	require.NoError(t, err)
	require.Len(t, groups, 1)
}

func TestOffloadPrefersActualForecastSavings(t *testing.T) {
	history := []llms.MessageContent{offloadToolCallMessage("a", "read", "{}", ""), toolResp("a", "read", fixedWidth("old", 700)), human("task"), offloadToolCallMessage("a", "read", "{}", ""), toolResp("a", "read", fixedWidth("new", 699))}
	layout := NewForkLayout(ForkCounts{ProtectedExamples: 2, ProtectedTask: 1})
	state := fixedDensityState(.45)
	state.Variance = .0032
	state.HasAnchor = true
	state.AnchorTokens = 350
	for _, m := range history[:3] {
		state.AnchorBytes += measureMessage(m, false)
	}
	limits := offloadLimits(t, 770)
	input, _, _ := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 3)
	path := fmt.Sprintf("%s/result", shortTempDir(t))
	writer := &offloadFakeResultWriter{estimatePath: path, publishPath: path}
	r, err := NewSummaryRewriter(SummaryRewriterConfig{SummaryRunner: &rwTestRunner{}, ResultWriter: writer})
	require.NoError(t, err)
	result, err := r.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.Equal(t, 1, writer.writeCalls)
	require.Equal(t, history[1], result.History[1])
	require.True(t, result.previews[4])
}
