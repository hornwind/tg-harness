package dreaming_test

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"go.uber.org/zap/zapcore"
)

// TestBlockedChatRefusedNoPurgeInputsPreserved pins the blocked-chat
// precondition at both points the run consults it: admission and the
// pre-graph re-check. A blocked chat refuses the run, the run reports failed,
// and every buffered input stays on disk byte for byte — the zero-effect
// prevention that keeps a blocked chat's data from being purged by a run that
// was never allowed to mutate its graph.
func TestBlockedChatRefusedNoPurgeInputsPreserved(t *testing.T) {
	inputs := []diskInput{
		{name: "100-compaction.md", content: "Alice works at Acme"},
		{name: "200-compaction.md", content: "Bob reports to Alice"},
	}

	t.Run("blocked at admission", func(t *testing.T) {
		env := newRunEnv(t, runOptions{inputs: inputs})
		env.gate.blocked.Store(true)
		retained := diskState(t, env.chatDir)

		occ := env.run(t, env.coord)
		assert.True(t, occ.admitted, "the guard admits the run; the precondition refuses it")
		assert.Equal(t, models.StatusFailed, occ.status, "a blocked chat fails the run truthfully")

		fields := loggedFields(t, env.logs, zapcore.WarnLevel, "dreaming run refused: chat mutations are blocked")
		assert.Equal(t, int64(runChatID), fields["chat_id"])
		assert.Equal(t, retained, diskState(t, env.chatDir), "the inputs are preserved byte for byte")
		assert.Zero(t, purgeCount(env.logs), "a refused run never purges")
		assert.Zero(t, env.summarizer.requestCount(), "no model is asked before the refusal")
		assert.Zero(t, env.graph.requestCount())
		assert.Zero(t, env.seams.mutationCount(), "no mutation reaches the service")

		// The refusal releases the guard, so an unblocked chat runs next.
		env.gate.blocked.Store(false)
		next := env.run(t, env.coord)
		assert.True(t, next.admitted)
		assert.Equal(t, models.StatusCompleted, next.status)
		assert.Empty(t, diskState(t, env.chatDir), "the successful run purges the retained inputs")
	})

	t.Run("blocked at the pre-graph re-check", func(t *testing.T) {
		env := newRunEnv(t, runOptions{inputs: inputs, holdSummarizer: true})
		retained := diskState(t, env.chatDir)

		done := env.start(t, env.coord)
		awaitRequests(t, env.summarizer, 1) // the consolidator is in flight
		// The chat becomes blocked after admission, while the consolidator
		// runs: the pre-graph re-check must catch the stale admission.
		env.gate.blocked.Store(true)
		env.summarizer.unblock()
		assert.Equal(t, models.StatusFailed, awaitStatus(t, done))

		fields := loggedFields(t, env.logs, zapcore.WarnLevel, "dreaming run refused before the graph pass")
		assert.Equal(t, int64(runChatID), fields["chat_id"])
		assert.Equal(t, retained, diskState(t, env.chatDir), "the selected inputs are preserved byte for byte")
		assert.Zero(t, purgeCount(env.logs), "a refused run never purges")
		assert.Zero(t, env.graph.requestCount(), "the graph agent is never asked")
		assert.Zero(t, env.seams.mutationCount(), "no mutation reaches the service")
		assert.GreaterOrEqual(t, env.gate.calls.Load(), int64(2),
			"admission and the pre-graph re-check both consulted the gate")

		env.gate.blocked.Store(false)
		next := env.run(t, env.coord)
		assert.True(t, next.admitted)
		assert.Equal(t, models.StatusCompleted, next.status)
		assert.Empty(t, diskState(t, env.chatDir))
	})
}
