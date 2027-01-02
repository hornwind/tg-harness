package agent_test

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

type recordedToolRound struct {
	protectedPrefix int
	history         []llms.MessageContent
	fullCap         bool
}

type recordingRoundBinder struct {
	rounds []recordedToolRound
	calls  int
	result []byte
	onBind func(lightweight.ToolRound)
}

func (b *recordingRoundBinder) BindToolRound(round lightweight.ToolRound) lightweight.ToolExecutor {
	b.rounds = append(b.rounds, recordedToolRound{
		protectedPrefix: round.ProtectedPrefix,
		history:         slices.Clone(round.History),
		fullCap:         len(round.History) == cap(round.History),
	})
	if b.onBind != nil {
		b.onBind(round)
	}
	return b
}

func (b *recordingRoundBinder) ProcessToolCall(context.Context, llms.ToolCall) (any, error) {
	b.calls++
	if b.result != nil {
		return b.result, nil
	}
	return "ok", nil
}

type boundaryRewritingCompactor struct {
	beforeCalls  int
	commits      int
	workingStart int
	rewrite      []llms.MessageContent
}

func (c *boundaryRewritingCompactor) BeforeRequest(_ context.Context, history *[]llms.MessageContent) error {
	c.beforeCalls++
	if c.beforeCalls == 2 {
		c.commits++
		c.workingStart++
		*history = slices.Clone(c.rewrite)
	}
	return nil
}

func (c *boundaryRewritingCompactor) ObserveResponse(context.Context, lightweight.ResponseObservation) error {
	return nil
}

func (c *boundaryRewritingCompactor) CompactionCount() int { return c.commits }

func (c *boundaryRewritingCompactor) WorkingStart() int { return c.workingStart }

func historyContainsText(history []llms.MessageContent, want string) bool {
	for _, message := range history {
		for _, part := range message.Parts {
			if text, ok := part.(llms.TextContent); ok && text.Text == want {
				return true
			}
		}
	}
	return false
}

func TestUsageToolRoundRegression_RealSessionCommit(t *testing.T) {
	fixture := usageIntPrepareFixture(t)
	usageB := usageIntInfo(500, 50, 550)
	usageC := usageIntInfo(1000, 100, 1100)
	var rewriteCalls int
	var committed []llms.MessageContent
	rewriter := usageIntRewriter(func(_ context.Context, input sessioncompact.RewriteInput) (sessioncompact.RewriteResult, error) {
		rewriteCalls++
		require.Equal(t, fixture.preflightHistory, input.History)
		candidate := usageIntShrinkFiller(
			t, fixture.previewPlanner, input.History, input.Layout, int64(fixture.limits.TargetTokens)-100,
		)
		committed = candidate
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
		{resp: usageIntToolResponse(usageB, "call-2")},
		{resp: usageIntTextResponse("done", usageC)},
	}}
	binder := &recordingRoundBinder{result: []byte(strings.Repeat("r", fixture.toolWidth))}
	var snapshotsAtBind []lightweight.ExecutionUsage
	var countsAtBind []int
	var workingStartsAtBind []int
	binder.onBind = func(lightweight.ToolRound) {
		snapshotsAtBind = append(snapshotsAtBind, collector.Snapshot())
		countsAtBind = append(countsAtBind, session.CompactionCount())
		workingStartsAtBind = append(workingStartsAtBind, session.WorkingStart())
	}
	ag := lightweight.New(
		model, binder,
		lightweight.WithSessionCompactor(session),
		lightweight.WithUsageCollector(collector),
	)
	history := append([]llms.MessageContent(nil), fixture.initialHistory...)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)
	require.Equal(t, 1, rewriteCalls)
	require.Len(t, binder.rounds, 2)
	require.Len(t, snapshotsAtBind, 2)

	assert.Zero(t, countsAtBind[0])
	assert.Equal(t, workingStartsAtBind[0], binder.rounds[0].protectedPrefix)
	assert.Equal(t, lightweight.ExecutionUsage{Current: fixture.tripleA}, snapshotsAtBind[0])
	assert.Equal(t, fixture.initialHistory, binder.rounds[0].history)
	assert.True(t, binder.rounds[0].fullCap)

	assert.Equal(t, 1, countsAtBind[1])
	assert.Equal(t, workingStartsAtBind[1], binder.rounds[1].protectedPrefix)
	assert.Equal(t, session.WorkingStart(), binder.rounds[1].protectedPrefix)
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: fixture.tripleA,
		Current:   usageIntTriple(500, 50, 550),
	}, snapshotsAtBind[1])
	assert.Equal(t, committed, binder.rounds[1].history)
	assert.NotEqual(t, fixture.preflightHistory, binder.rounds[1].history)
	assert.NotEqual(t, binder.rounds[0].history, binder.rounds[1].history)
	assert.True(t, binder.rounds[1].fullCap)

	assert.Equal(t, 1, session.CompactionCount())
	assert.Equal(t, 2, binder.calls)
	assert.Equal(t, 3, model.callCount())
	require.Len(t, history, 8)
	assert.Equal(t, committed, history[:len(committed)])
	require.Equal(t, lightweight.ExecutionUsage{
		Compacted: fixture.tripleA,
		Current:   usageIntTriple(1000, 100, 1100),
	}, collector.Snapshot())
	assert.Equal(t, sessioncompact.SummaryUsage{}, session.SummaryUsage())
}

func TestUsageToolRoundRegression_WorkingBoundaryChanges(t *testing.T) {
	initial := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "protected-0"),
		llms.TextParts(llms.ChatMessageTypeSystem, "protected-1"),
		llms.TextParts(llms.ChatMessageTypeHuman, "task"),
	}
	rewritten := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "protected-0"),
		llms.TextParts(llms.ChatMessageTypeSystem, "protected-1"),
		llms.TextParts(llms.ChatMessageTypeSystem, "protected-2"),
		llms.TextParts(llms.ChatMessageTypeHuman, "rewrite-marker"),
	}
	usageA := usageIntInfo(100, 10, 110)
	usageB := usageIntInfo(200, 20, 220)
	usageC := usageIntInfo(300, 30, 330)
	compactor := &boundaryRewritingCompactor{workingStart: 2, rewrite: rewritten}
	collector := &lightweight.UsageCollector{}
	model := &usageIntModel{steps: []usageIntStep{
		{resp: usageIntToolResponse(usageA, "call-1")},
		{resp: usageIntToolResponse(usageB, "call-2")},
		{resp: usageIntTextResponse("done", usageC)},
	}}
	binder := &recordingRoundBinder{}
	var snapshotsAtBind []lightweight.ExecutionUsage
	var countsAtBind []int
	var workingStartsAtBind []int
	binder.onBind = func(lightweight.ToolRound) {
		snapshotsAtBind = append(snapshotsAtBind, collector.Snapshot())
		countsAtBind = append(countsAtBind, compactor.CompactionCount())
		workingStartsAtBind = append(workingStartsAtBind, compactor.WorkingStart())
	}
	ag := lightweight.New(
		model, binder,
		lightweight.WithSessionCompactor(compactor),
		lightweight.WithUsageCollector(collector),
	)
	history := slices.Clone(initial)

	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)
	require.Len(t, binder.rounds, 2)
	require.Len(t, snapshotsAtBind, 2)

	assert.Zero(t, countsAtBind[0])
	assert.Equal(t, 2, workingStartsAtBind[0])
	assert.Equal(t, 2, binder.rounds[0].protectedPrefix)
	assert.Equal(t, lightweight.ExecutionUsage{Current: usageIntTriple(100, 10, 110)}, snapshotsAtBind[0])
	assert.Equal(t, initial, binder.rounds[0].history)

	assert.Equal(t, 1, countsAtBind[1])
	assert.Equal(t, 3, workingStartsAtBind[1])
	assert.Equal(t, 3, binder.rounds[1].protectedPrefix)
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: usageIntTriple(100, 10, 110),
		Current:   usageIntTriple(200, 20, 220),
	}, snapshotsAtBind[1])
	assert.Equal(t, rewritten, binder.rounds[1].history)
	assert.True(t, historyContainsText(binder.rounds[1].history, "rewrite-marker"))
	assert.True(t, binder.rounds[1].fullCap)

	assert.Equal(t, 1, compactor.commits)
	assert.Equal(t, 3, compactor.beforeCalls)
	assert.Equal(t, 2, binder.calls)
	assert.Equal(t, 3, model.callCount())
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: usageIntTriple(100, 10, 110),
		Current:   usageIntTriple(300, 30, 330),
	}, collector.Snapshot())
}
