package dreaming_test

import (
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// detailsOf returns the recorded key detail of each call, in arrival order.
func detailsOf(calls []seamCall) []string {
	details := make([]string, len(calls))
	for i, call := range calls {
		details[i] = call.detail
	}
	return details
}

// TestMutationDeleteUnknownOneIdempotentRetry pins the delete-unknown recovery
// at integration level: an unknown deletion outcome is answered with exactly
// one idempotent retry by the same UUID, and the re-delete exercises the real
// {deleted:0} absent response. The retry is the graph agent's prompt-policy
// action, modeled here by the script; the invocation recorder pins the exact
// seam call count so nothing below the agent — coordinator, pool, or tool
// loop — retries on its own. The fake deletion models state, not a script
// replay: the first delete applies the edge and reports an unknown outcome,
// the second finds it gone.
func TestMutationDeleteUnknownOneIdempotentRetry(t *testing.T) {
	const edge = "123e4567-e89b-12d3-a456-426614174000"
	deleteCall := modelTurn{ToolCalls: []modelCall{
		{Name: "delete_entity_edge", Args: fmt.Sprintf(`{"edge_uuid":%q}`, edge)},
	}}
	report := modelTurn{Content: "OUTCOME SUMMARY\ndeleted: 1\nnote: first attempt unknown; one idempotent retry confirmed the edge absent"}
	env := newRunEnv(t, runOptions{
		inputs: []diskInput{{name: "100-compaction.md", content: "Alice works at Acme"}},
		graph:  []modelTurn{deleteCall, deleteCall, report},
	})
	env.seams.seedEdges(edge)
	env.seams.armUnknownDelete(edge)

	occ := env.run(t, env.coord)
	assert.Equal(t, models.StatusCompleted, occ.status, "a finished graph pass is a success even with an unknown first outcome")

	deletes := env.seams.callsNamed("delete_entity_edge")
	require.Len(t, deletes, 2, "exactly one idempotent retry: the original plus one, never more")
	assert.Equal(t, []string{edge, edge}, detailsOf(deletes), "the retry targets the same canonical UUID")
	assert.Equal(t, []string{"unknown outcome", "deleted=0"}, outcomesOf(deletes),
		"the re-delete exercises the idempotent absent response, not a replayed script")
	assert.Empty(t, env.seams.callsNamed("add_memory"))
	assert.Equal(t, 2, env.seams.mutationCount(), "no coordinator or agent-layer retry beyond the model's one")

	// The model sees the unknown-outcome guidance, then the honest absent count.
	requests := env.graph.received()
	require.Len(t, requests, 3)
	firstResponses := requests[1].toolResponses()
	require.Len(t, firstResponses, 1)
	assert.Contains(t, firstResponses[0], "unknown outcome")
	assert.Contains(t, firstResponses[0], "retrying the same UUID is safe")
	// The third request carries both prior tool responses: the unknown-outcome
	// guidance and the idempotent absent count the retry returned.
	secondResponses := requests[2].toolResponses()
	require.Len(t, secondResponses, 2)
	assert.Contains(t, secondResponses[0], "unknown outcome")
	assert.Contains(t, secondResponses[1], `{"deleted":0}`)

	assert.Equal(t, 1, countWith(env.logs, "outcome summary logged verbatim"))
	assert.Equal(t, 1, purgeCount(env.logs), "the successful run purges its input")
}

// TestMutationAddUnknownNoBlindRetry pins the add-unknown recovery: an unknown
// admission outcome is reported honestly with zero retries. A blind retry
// would mint a fresh UUID and risk a duplicate memory, so the agent reports
// the unknown outcome and stops. The invocation recorder pins exactly one
// admission and no second add, proving neither the coordinator nor the agent
// loop replays the write.
func TestMutationAddUnknownNoBlindRetry(t *testing.T) {
	const fact = `{"name":"Alice at Acme","text":"Alice works at Acme"}`
	addCall := modelTurn{ToolCalls: []modelCall{{Name: "add_memory", Args: fact}}}
	report := modelTurn{Content: "OUTCOME SUMMARY\nadded: 0\nnote: acceptance outcome unknown; recorded the uuid, no retry"}
	env := newRunEnv(t, runOptions{
		inputs: []diskInput{{name: "100-compaction.md", content: "Alice works at Acme"}},
		graph:  []modelTurn{addCall, report},
	})
	env.seams.armUnknownAdmission()

	occ := env.run(t, env.coord)
	assert.Equal(t, models.StatusCompleted, occ.status, "an unknown outcome is reported honestly, not a failed write")

	submits := env.seams.submissions()
	require.Len(t, submits, 1, "exactly one admission: no blind retry with a fresh UUID")
	adds := env.seams.callsNamed("add_memory")
	require.Len(t, adds, 1)
	assert.Equal(t, "outcome unknown", adds[0].outcome)
	assert.Empty(t, env.seams.callsNamed("delete_entity_edge"))
	assert.Equal(t, 1, env.seams.mutationCount(), "no coordinator or agent-layer retry")

	requests := env.graph.received()
	require.Len(t, requests, 2, "the model reports after the single add; it never adds again")
	responses := requests[1].toolResponses()
	require.Len(t, responses, 1)
	assert.Contains(t, responses[0], "acceptance outcome unknown")
	assert.Contains(t, responses[0], "fresh UUID")

	assert.Equal(t, 1, countWith(env.logs, "outcome summary logged verbatim"))
	assert.Equal(t, 1, purgeCount(env.logs))
}
