package memory

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"go.uber.org/zap/zapcore"
)

// The completion log must consume the engine result: node and entity-edge
// counts ride every completed job's line, and an empty extraction is
// distinguished from a rich one. Completion semantics stay unchanged:
// both shapes complete and delete the row.
const (
	completedCleanupMsg      = "journal job completed and its row cleaned up"
	completedEmptyExtractMsg = "journal job completed with empty extraction and its row cleaned up"
)

// Do not call t.Parallel in this file: captureSchedulerLogs mutates a
// process-wide singleton.

func TestCompletionLogCarriesExtractionCounts(t *testing.T) {
	logs := captureSchedulerLogs(t) // before construction
	env := newSchedEnv(t, fastCfg(1), nil)
	const chat = int64(180)
	const uuid = "ep-rich"
	env.addRow(chat, uuid, 1, nil)
	env.eng.scripts[uuid] = &fakeScript{outcome: fakeSuccess, result: &graphmemory.AddEpisodeResult{
		Nodes: make([]models.EntityNode, 2),
		Edges: make([]models.EntityEdge, 3),
	}}
	env.sched.enqueue(chat, uuid, 1, time.Time{})
	env.start()

	env.await(func() bool { return logs.FilterMessage(completedCleanupMsg).Len() == 1 })
	entry := logs.FilterMessage(completedCleanupMsg).All()[0]
	fields := entry.ContextMap()
	assert.Equal(t, zapcore.InfoLevel, entry.Level)
	assert.EqualValues(t, 2, fields["nodes"], "the completion line must carry the result's node count")
	assert.EqualValues(t, 3, fields["entity_edges"], "the completion line must carry the result's entity-edge count")
	assert.Equal(t, bboltstor.JournalStateCompletedCleanup, fields["state"])
	assert.Equal(t, uuid, fields["uuid"])
	assert.Equal(t, 0, logs.FilterMessage(completedEmptyExtractMsg).Len(), "a rich completion must not log the empty-extraction line")
	env.awaitRowGone(chat, uuid)
	assert.False(t, env.svc.MutationsBlocked(chat))
}

func TestCompletionLogDistinguishesEmptyExtraction(t *testing.T) {
	logs := captureSchedulerLogs(t) // before construction
	env := newSchedEnv(t, fastCfg(1), nil)
	const chat = int64(181)
	const uuid = "ep-empty"
	env.addRow(chat, uuid, 1, nil)
	// The default success script returns an empty result: zero nodes,
	// zero entity edges, exactly the live silent-empty shape.
	env.sched.enqueue(chat, uuid, 1, time.Time{})
	env.start()

	env.await(func() bool { return logs.FilterMessage(completedEmptyExtractMsg).Len() == 1 })
	entry := logs.FilterMessage(completedEmptyExtractMsg).All()[0]
	fields := entry.ContextMap()
	assert.Equal(t, zapcore.WarnLevel, entry.Level, "an empty completion must be loud")
	assert.EqualValues(t, 0, fields["nodes"])
	assert.EqualValues(t, 0, fields["entity_edges"])
	assert.Equal(t, bboltstor.JournalStateCompletedCleanup, fields["state"])
	assert.Equal(t, uuid, fields["uuid"])
	assert.Equal(t, 0, logs.FilterMessage(completedCleanupMsg).Len(), "the empty completion replaces the rich line, it does not double-log")

	// Completion semantics unchanged: the row is deleted, the chat stays
	// unblocked, and the engine ran exactly once (no retry-on-empty).
	env.awaitRowGone(chat, uuid)
	assert.False(t, env.svc.MutationsBlocked(chat))
	assert.Equal(t, 1, env.eng.callCount())
}
