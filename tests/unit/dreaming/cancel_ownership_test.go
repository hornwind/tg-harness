package dreaming_test

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

// TestCancelPathGuardHeldUntilOrphanCompletes pins the cancel-path ownership
// contract: a run deadline that fires while the graph task is in flight fails
// the run and retains the buffer, but does NOT release the per-chat guard.
// The orphaned task keeps running (cancellation is cooperative), and only its
// observed completion — the pool completion callback — releases the guard.
// The hold is unbounded while the orphan ignores cancellation; process restart
// is the named recovery, which the run logs.
func TestCancelPathGuardHeldUntilOrphanCompletes(t *testing.T) {
	env := newRunEnv(t, runOptions{
		runTimeout: "1s",
		holdGraph:  true,
		inputs:     []diskInput{{name: "100-compaction.md", content: "Alice works at Acme"}},
		graph:      []modelTurn{{Content: "OUTCOME SUMMARY\nadded: 0"}},
	})
	retained := diskState(t, env.chatDir)

	first := env.run(t, env.coord)
	assert.True(t, first.admitted)
	assert.Equal(t, models.StatusFailed, first.status, "the deadline fails the run")
	awaitRequests(t, env.graph, 1) // the graph task was in flight when the deadline fired

	fields := loggedFields(t, env.logs, zapcore.ErrorLevel, "the graph task did not complete")
	assert.Equal(t, "graph", fields["stage"])
	assert.Contains(t, loggedErrorText(t, fields), "run deadline expired")
	assert.Equal(t, retained, diskState(t, env.chatDir), "a deadline-failed run retains its input")
	assert.Zero(t, purgeCount(env.logs), "no purge follows a failed run")

	held := loggedFields(t, env.logs, zapcore.WarnLevel, "restarting the process is the named recovery")
	assert.Equal(t, int64(1), held["in_flight_tasks"], "the orphan is still in flight when the run reports")
	assert.Equal(t, int64(runChatID), held["chat_id"])
	assert.Zero(t, countWith(env.logs, "ownership released"), "the deadline alone does not release the guard")

	// Only the orphan's observed completion releases the guard.
	env.graph.unblock()
	env.awaitReleased(t)
	released := loggedFields(t, env.logs, zapcore.InfoLevel, "ownership released")
	assert.Equal(t, int64(runChatID), released["chat_id"])
	assert.Equal(t, runJobName, released["job_name"])

	next := env.run(t, env.coord)
	assert.True(t, next.admitted, "after the release the next occurrence is admitted again")
	assert.Equal(t, models.StatusCompleted, next.status)
	assert.Empty(t, diskState(t, env.chatDir))
}

// TestCancelPathSecondOccurrenceSkippedWhileHeld pins that an occurrence
// dispatched while the guard is held by an orphan is skipped (reported
// completed, nothing queued, no mutation), and is admitted only after the
// orphan's completion releases the guard. The orphan is held inside its own
// add_memory admission when the deadline fires, so a mutation is genuinely in
// flight across the deadline; the guard hold keeps the next run's mutation
// from overlapping it, so the chat never sees two concurrent mutations.
func TestCancelPathSecondOccurrenceSkippedWhileHeld(t *testing.T) {
	apply := modelTurn{ToolCalls: []modelCall{
		{Name: "add_memory", Args: `{"name":"Alice at Acme","text":"Alice works at Acme"}`},
	}}
	report := modelTurn{Content: "OUTCOME SUMMARY\nadded: 1"}
	// The orphan issues one model request (its add) and is then cut down by
	// the canceled context before a second request, so the third run's first
	// request lands on the second script turn: both runs' first turn is an add.
	env := newRunEnv(t, runOptions{
		runTimeout: "1s",
		inputs:     []diskInput{{name: "100-compaction.md", content: "Alice works at Acme"}},
		graph:      []modelTurn{apply, apply, report},
	})
	// Hold the orphan inside its admission rather than at a model call: a
	// model call held past the deadline would abort at the generate boundary
	// without mutating, while an admission already entered stays in flight.
	env.seams.admission = newHold()
	t.Cleanup(env.seams.admission.unblock)

	done := env.start(t, env.coord)
	env.seams.admission.awaitEntered(t) // the orphan is inside its add_memory
	assert.Equal(t, 1, env.seams.mutationCount(), "the orphan's mutation is in flight")

	assert.Equal(t, models.StatusFailed, awaitStatus(t, done), "the deadline fails the run")
	assert.Zero(t, countWith(env.logs, "ownership released"), "the guard is held by the orphan")

	// An in-between occurrence is skipped while the orphan holds the guard.
	admittedBefore := countWith(env.logs, "dreaming run admitted")
	second := env.run(t, env.coord)
	assert.False(t, second.admitted, "the held guard skips the in-between occurrence")
	assert.Equal(t, models.StatusCompleted, second.status, "a skip is reported completed")
	assert.Equal(t, admittedBefore, countWith(env.logs, "dreaming run admitted"))
	assert.Equal(t, 1, countWith(env.logs, "dreaming occurrence skipped"))
	assert.Equal(t, 1, env.seams.mutationCount(), "the skipped occurrence adds no mutation of its own")

	// The orphan's admission finishes, its task completes, and only then does
	// the guard release.
	env.seams.admission.unblock()
	env.awaitReleased(t)

	third := env.run(t, env.coord)
	assert.True(t, third.admitted, "after the release the next occurrence is admitted")
	assert.Equal(t, models.StatusCompleted, third.status)

	adds := env.seams.callsNamed("add_memory")
	require.Len(t, adds, 2, "the orphan's add and the third run's add, in that order")
	assert.Equal(t, 1, env.seams.peakOf("add_memory"),
		"no concurrent mutation overlap: the guard hold kept the next run behind the orphan's completion")
}
