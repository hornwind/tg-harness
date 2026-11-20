package graphtools

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/metrics"
)

// fakeReader scripts all three read seams with one shared reply.
type fakeReader struct {
	out string
	err error
}

func (f *fakeReader) SearchNodes(context.Context, string, string) (string, error) {
	return f.out, f.err
}

func (f *fakeReader) SearchMemoryFacts(context.Context, string, string, *memory.FactSearchTemporal) (string, error) {
	return f.out, f.err
}

func (f *fakeReader) ListEpisodes(context.Context, string, *int, *memory.EpisodeWindow) (string, error) {
	return f.out, f.err
}

// panicSearcher panics behind the search seam so the panic-path pin can
// prove the defer still records the universal error value.
type panicSearcher struct{}

func (panicSearcher) SearchNodes(context.Context, string, string) (string, error) {
	panic("scripted seam panic")
}

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, tool, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, tool, result))
}

// sumGraphToolCalls sums every tool_calls_total sample whose tool label is
// one of the graph tools, across all chat_id and result values.
func sumGraphToolCalls(t *testing.T) float64 {
	t.Helper()
	names := make(map[string]struct{}, len(ToolNames()))
	for _, n := range ToolNames() {
		names[n] = struct{}{}
	}
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" {
					if _, ok := names[lp.GetValue()]; ok {
						sum += m.GetCounter().GetValue()
					}
					break
				}
			}
		}
	}
	return sum
}

// TestGraphtoolsMetricIncrements drives every exit of every graph tool
// Call path and asserts each invocation increments metrics.ToolCallsTotal
// exactly once with the exact expected label tuple. Every subtest uses
// before/after deltas because all subtests share the process-global
// registry; the per-tool whole-vector sum guards against double counting.
func TestGraphtoolsMetricIncrements(t *testing.T) {
	const chat = int64(424242)
	chatLabel := fmt.Sprintf("%d", chat)
	limits := testLimits()
	lifecycle := &fakeLifecycle{}
	withResults := `{"results":[{"uuid":"u1"}],"truncated":false}`
	withNone := `{"results":[],"truncated":false}`

	rows := []struct {
		name       string
		tool       Tool
		input      string
		ctx        context.Context
		chatLabel  string
		wantResult string
		wantPanic  bool
	}{
		{
			name: "add_memory accepted", tool: NewAddMemoryTool(&fakeSubmitter{outcome: memory.SubmitAccepted}, limits),
			input: `{"name":"n","text":"t"}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "accepted",
		},
		{
			name: "add_memory definite rejection", tool: NewAddMemoryTool(&fakeSubmitter{outcome: memory.SubmitNotAccepted, err: errors.New("the chat retention quota is full")}, limits),
			input: `{"name":"n","text":"t"}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "error",
		},
		{
			name: "add_memory outcome unknown", tool: NewAddMemoryTool(&fakeSubmitter{outcome: memory.SubmitOutcomeUnknown}, limits),
			input: `{"name":"n","text":"t"}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "error",
		},
		{
			name: "search_nodes results", tool: NewSearchNodesTool(lifecycle, &fakeReader{out: withResults}, limits),
			input: `{"query":"q"}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "results",
		},
		{
			name: "search_nodes no results", tool: NewSearchNodesTool(lifecycle, &fakeReader{out: withNone}, limits),
			input: `{"query":"q"}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "no_results",
		},
		{
			name: "search_memory_facts results", tool: NewSearchMemoryFactsTool(lifecycle, &fakeReader{out: withResults}, limits),
			input: `{"query":"q"}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "results",
		},
		{
			name: "search_memory_facts no results", tool: NewSearchMemoryFactsTool(lifecycle, &fakeReader{out: withNone}, limits),
			input: `{"query":"q"}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "no_results",
		},
		{
			name: "get_episodes results", tool: NewGetEpisodesTool(lifecycle, &fakeReader{out: withResults}, limits),
			input: `{}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "results",
		},
		{
			name: "get_episodes no results", tool: NewGetEpisodesTool(lifecycle, &fakeReader{out: withNone}, limits),
			input: `{}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "no_results",
		},
		{
			name: "delete_entity_edge deleted one", tool: newDeleteTool(&scriptedDeleter{steps: []scriptedDeleterStep{{deleted: 1}}}),
			input: deleteInput(canonicalUUID), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "deleted",
		},
		{
			name: "delete_entity_edge deleted zero", tool: newDeleteTool(&scriptedDeleter{steps: []scriptedDeleterStep{{deleted: 0}}}),
			input: deleteInput(canonicalUUID), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "deleted_zero",
		},
		{
			name: "delete_entity_edge unknown outcome", tool: newDeleteTool(&scriptedDeleter{steps: []scriptedDeleterStep{
				{err: fmt.Errorf("%w: engine dispatch failed", memory.ErrDeleteUnknownOutcome)},
			}}),
			input: deleteInput(canonicalUUID), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "error",
		},
		{
			name: "get_episode_entities results", tool: newGetEpisodeEntitiesTool(&fakeEpisodeEntityReader{
				result: episodeEntitiesContents(1, 0),
			}, testResultCaps()),
			input: validEpisodeEntitiesInput(), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "results",
		},
		{
			name: "get_episode_entities no results", tool: newGetEpisodeEntitiesTool(&fakeEpisodeEntityReader{
				result: episodeEntitiesContents(0, 0),
			}, testResultCaps()),
			input: validEpisodeEntitiesInput(), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "no_results",
		},
		{
			name: "get_episode_entities seam error", tool: newGetEpisodeEntitiesTool(&fakeEpisodeEntityReader{
				err: errors.New("backend unavailable"),
			}, testResultCaps()),
			input: validEpisodeEntitiesInput(), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "error",
		},
		{
			name: "delete_episode deleted one", tool: newDeleteEpisodeTool(&scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
				res: graphmemory.ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: graphmemory.SummaryRefreshComplete},
			}}}),
			input: episodeInput(canonicalUUID), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "deleted",
		},
		{
			name: "delete_episode deleted zero", tool: newDeleteEpisodeTool(&scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
				res: graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete},
			}}}),
			input: episodeInput(canonicalUUID), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "deleted_zero",
		},
		{
			name: "delete_episode completed with warning", tool: newDeleteEpisodeTool(&scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
				res: graphmemory.ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: graphmemory.SummaryRefreshIncompleteOrUnknown},
			}}}),
			input: episodeInput(canonicalUUID), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "deleted_with_warning",
		},
		{
			name: "delete_episode partial or unknown", tool: newDeleteEpisodeTool(&scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{
				{err: fmt.Errorf("%w: engine dispatch failed", memory.ErrDeleteEpisodeUnknownOutcome)},
			}}),
			input: episodeInput(canonicalUUID), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "error",
		},
		{
			name: "add_triplet completed", tool: newAddTripletTool(&fakeTripletAdder{result: scriptedTripletResult(
				"33333333-3333-3333-3333-333333333333",
				"123e4567-e89b-12d3-a456-426614174000",
				"987e6543-21c0-b19a-9c21-654321098765")}, testResultCaps()),
			input: validTripletInput(), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "completed",
		},
		{
			name: "add_triplet partial or unknown", tool: newAddTripletTool(&fakeTripletAdder{
				err: fmt.Errorf("%w: engine dispatch failed", memory.ErrAddTripletUnknownOutcome),
			}, testResultCaps()),
			input: validTripletInput(), ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "error",
		},
		{
			// A main scope without a request ID fails the guard's chat-ID
			// check, so the defer is the only component that can label the
			// call: it must land on the reserved "unknown" chat label.
			name:  "context without a chat id labels unknown",
			tool:  NewSearchNodesTool(lifecycle, &fakeReader{out: withResults}, limits),
			input: `{"query":"q"}`, ctx: requeststate.WithToolScope(context.Background(), requeststate.ScopeMain),
			chatLabel: "unknown", wantResult: "error",
		},
		{
			name:  "panic inside the call body still records error",
			tool:  NewSearchNodesTool(lifecycle, panicSearcher{}, limits),
			input: `{"query":"q"}`, ctx: mainScopeCtx(t, chat), chatLabel: chatLabel, wantResult: "error",
			wantPanic: true,
		},
	}
	for _, tt := range rows {
		t.Run(tt.name, func(t *testing.T) {
			beforeTuple := tupleValue(tt.chatLabel, tt.tool.Name(), tt.wantResult)
			beforeAll := sumGraphToolCalls(t)

			if tt.wantPanic {
				require.Panics(t, func() { _, _ = tt.tool.Call(tt.ctx, tt.input) })
			} else {
				_, _ = tt.tool.Call(tt.ctx, tt.input)
			}

			assert.Equal(t, beforeTuple+1, tupleValue(tt.chatLabel, tt.tool.Name(), tt.wantResult),
				"the exact label tuple must gain exactly one increment")
			assert.Equal(t, beforeAll+1, sumGraphToolCalls(t),
				"exactly one increment per invocation across the tool's whole series")
		})
	}
}
