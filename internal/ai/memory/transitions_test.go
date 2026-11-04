package memory

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

var fixedNow = time.Date(2026, 5, 1, 12, 0, 0, 0, time.UTC)

// openTransitionsRepo opens a fresh temp store for transition-level tests.
func openTransitionsRepo(t *testing.T) *bboltstor.Repository {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "transitions.db"), "")
	require.NoError(t, err)
	t.Cleanup(func() { repo.Close() })
	return repo
}

// writeRawJournalRow overwrites one row's stored bytes directly.
func writeRawJournalRow(t *testing.T, repo *bboltstor.Repository, chatID int64, uuid string, raw []byte) {
	t.Helper()
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		root, err := tx.CreateBucketIfNotExists(fmt.Appendf(nil, "%d", chatID))
		if err != nil {
			return err
		}
		bucket, err := root.CreateBucketIfNotExists([]byte(bboltstor.JournalBucketName))
		if err != nil {
			return err
		}
		return bucket.Put([]byte(uuid), raw)
	}))
}

// rawRowWithoutMarker encodes a valid row and strips the
// mutation_started key, producing a decodable row whose marker is nil.
func rawRowWithoutMarker(t *testing.T, row bboltstor.JournalRow) []byte {
	t.Helper()
	encoded, err := bboltstor.EncodeJournalRow(row)
	require.NoError(t, err)
	var m map[string]any
	require.NoError(t, json.Unmarshal(encoded, &m))
	delete(m, "mutation_started")
	out, err := json.Marshal(m)
	require.NoError(t, err)
	return out
}

// rawRowUnknownVersion rewrites a row's version to an unsupported value.
func rawRowUnknownVersion(t *testing.T, row bboltstor.JournalRow) []byte {
	t.Helper()
	encoded, err := bboltstor.EncodeJournalRow(row)
	require.NoError(t, err)
	var m map[string]any
	require.NoError(t, json.Unmarshal(encoded, &m))
	m["version"] = 99
	out, err := json.Marshal(m)
	require.NoError(t, err)
	return out
}

func TestClaimInFlightDurableBeforeEngine(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(201)
	env.addRow(chat, "ep-claim", 1, nil)
	env.eng.scripts["ep-claim"] = &fakeScript{
		outcome: fakeKindError,
		kind:    grapherr.KindTransport,
		then:    successScript(),
	}
	env.sched.enqueue(chat, "ep-claim", 1, time.Time{})
	env.start()

	calls := env.settled(2)
	require.Len(t, calls, 2)
	for i, c := range calls {
		require.NoError(t, c.EntryErr, "the durable claim must be visible at AddEpisode entry")
		assert.Equal(t, bboltstor.JournalStateInFlight, c.EntryState)
		assert.Equal(t, i+1, c.EntryAttemptCount, "the attempt is recorded before the engine is invoked")
	}
	assert.True(t, calls[1].MarkerTrueOnHook, "the marker commit is durable before the engine's scripted writes")
	assert.NoError(t, calls[1].Err)
	env.awaitRowGone(chat, "ep-claim")
}

func TestClaimCommitFailureNoEngineCall(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), func(inner JournalStore) JournalStore {
		fs := newFailingStore(inner)
		fs.failUpdateFrom["ep-fail"] = 1
		return fs
	})
	chat := int64(202)
	env.addRow(chat, "ep-fail", 1, nil)
	before := readScanRaw(t, env.repo, chat, "ep-fail")
	require.NotNil(t, before)

	env.sched.enqueue(chat, "ep-fail", 1, time.Time{})
	env.start()

	env.await(func() bool { return env.sched.MutationsBlocked(chat) })
	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 0, env.eng.callCount(), "a failed claim commit must dispatch no engine call")
	assert.Equal(t, before, readScanRaw(t, env.repo, chat, "ep-fail"), "the stored bytes are unchanged after the rolled-back claim")
}

func TestMarkerCallbackCommit(t *testing.T) {
	repo := openTransitionsRepo(t)
	chat := int64(203)
	putPendingRow(t, repo, chat, "ep-marker", 1, nil)
	require.NoError(t, claimInFlight(repo, chat, "ep-marker", fixedNow))

	cb := mutationMarkerCallback(repo, logging.GetLogger(), chat, "ep-marker")
	require.NoError(t, cb(t.Context()))
	row, err := repo.GetJournalRow(chat, "ep-marker")
	require.NoError(t, err)
	assert.True(t, markerTrue(row), "the true marker is durable before the callback returns nil")
	assert.Equal(t, bboltstor.JournalStateInFlight, row.State)

	// Idempotent: a second invocation (a replayed attempt) returns nil
	// and never flips the marker back.
	require.NoError(t, cb(t.Context()))
	row, err = repo.GetJournalRow(chat, "ep-marker")
	require.NoError(t, err)
	assert.True(t, markerTrue(row))
	assert.Equal(t, 1, row.AttemptCount)
}

func TestMarkerCallbackCommitFailureAborts(t *testing.T) {
	repo := openTransitionsRepo(t)
	chat := int64(204)
	putPendingRow(t, repo, chat, "ep-abort", 1, nil)
	fs := newFailingStore(repo)
	fs.failUpdateFrom["ep-abort"] = 2 // claim passes, marker commit fails
	require.NoError(t, claimInFlight(fs, chat, "ep-abort", fixedNow))
	before := readScanRaw(t, repo, chat, "ep-abort")

	cb := mutationMarkerCallback(fs, logging.GetLogger(), chat, "ep-abort")
	err := cb(t.Context())
	require.Error(t, err, "a failed or ambiguous marker commit must abort the engine persistence")
	assert.Equal(t, before, readScanRaw(t, repo, chat, "ep-abort"))
}

func TestCompletionCommitFailureRetriesBookkeepingOnly(t *testing.T) {
	t.Run("complete_commit_fails", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), func(inner JournalStore) JournalStore {
			fs := newFailingStore(inner)
			fs.failUpdateFrom["ep-cleanup"] = 3 // claim, hook, then complete
			return fs
		})
		chat := int64(205)
		env.addRow(chat, "ep-cleanup", 1, nil)
		env.sched.enqueue(chat, "ep-cleanup", 1, time.Time{})
		env.start()

		env.await(func() bool { return env.sched.MutationsBlocked(chat) })
		time.Sleep(120 * time.Millisecond)
		calls := env.eng.snapshotCalls()
		require.Len(t, calls, 1, "the engine is never rerun for local bookkeeping retries")
		row := env.row(chat, "ep-cleanup")
		assert.Equal(t, bboltstor.JournalStateInFlight, row.State, "the rolled-back completion leaves the row in-flight")
		assert.True(t, markerTrue(row))
	})
	t.Run("delete_fails", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), func(inner JournalStore) JournalStore {
			fs := newFailingStore(inner)
			fs.failDeletes = true
			return fs
		})
		chat := int64(206)
		env.addRow(chat, "ep-cleanup", 1, nil)
		env.sched.enqueue(chat, "ep-cleanup", 1, time.Time{})
		env.start()

		env.await(func() bool { return env.sched.MutationsBlocked(chat) })
		time.Sleep(120 * time.Millisecond)
		calls := env.eng.snapshotCalls()
		require.Len(t, calls, 1, "the engine is never rerun for local cleanup retries")
		row := env.row(chat, "ep-cleanup")
		assert.Equal(t, bboltstor.JournalStateCompletedCleanup, row.State)
		assert.True(t, markerTrue(row))
	})
}

func TestMarkerNeverReset(t *testing.T) {
	repo := openTransitionsRepo(t)
	chat := int64(207)
	putPendingRow(t, repo, chat, "ep-true", 1, nil)
	require.NoError(t, claimInFlight(repo, chat, "ep-true", fixedNow))
	require.NoError(t, mutationMarkerCallback(repo, logging.GetLogger(), chat, "ep-true")(t.Context()))
	putPendingRow(t, repo, chat, "ep-true-pending", 2, func(r *bboltstor.JournalRow) { r.MutationStarted = new(true) })

	refusals := map[string]func() error{
		"claim":              func() error { return claimInFlight(repo, chat, "ep-true", fixedNow) },
		"retry":              func() error { return retryJob(repo, chat, "ep-true", "transport", "m", time.Second, fixedNow) },
		"fail":               func() error { return failJob(repo, chat, "ep-true", "transport", "m", fixedNow) },
		"requeue":            func() error { return requeueOnShutdown(repo, chat, "ep-true", fixedNow) },
		"claim-pending-true": func() error { return claimInFlight(repo, chat, "ep-true-pending", fixedNow) },
	}
	for name, fn := range refusals {
		err := fn()
		require.Error(t, err, name)
		assert.True(t, errors.Is(err, errTransitionRefused), "%s must refuse via errTransitionRefused", name)
	}
	row, err := repo.GetJournalRow(chat, "ep-true")
	require.NoError(t, err)
	assert.True(t, markerTrue(row), "no refusal path rewrites a true marker")
	assert.Equal(t, bboltstor.JournalStateInFlight, row.State)

	// The only legal next step for a true-marker in-flight row is
	// completion, which keeps the marker true.
	require.NoError(t, completeJob(repo, chat, "ep-true", fixedNow))
	row, err = repo.GetJournalRow(chat, "ep-true")
	require.NoError(t, err)
	assert.True(t, markerTrue(row))
	assert.Equal(t, bboltstor.JournalStateCompletedCleanup, row.State)
}

func TestUnknownMarkerVersionQuarantines(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(208)
	env.addRow(chat, "ep-corrupt", 1, nil)

	inFlight := env.row(chat, "ep-corrupt")
	corrupt := rawRowUnknownVersion(t, mutateRow(inFlight, func(r *bboltstor.JournalRow) {
		r.State = bboltstor.JournalStateInFlight
		r.MutationStarted = new(true)
	}))
	env.eng.scripts["ep-corrupt"] = &fakeScript{
		outcome: fakeSuccess,
		duringCall: func(chatID int64, uuid string) error {
			writeRawJournalRow(t, env.repo, chatID, uuid, corrupt)
			return nil
		},
	}
	env.sched.enqueue(chat, "ep-corrupt", 1, time.Time{})
	env.start()

	env.await(func() bool { return env.sched.MutationsBlocked(chat) })
	time.Sleep(80 * time.Millisecond)
	calls := env.eng.snapshotCalls()
	require.Len(t, calls, 1)
	// The unreadable row is preserved byte-for-byte and the chat blocks;
	// no classification from memory or kind is attempted.
	assert.Equal(t, corrupt, readScanRaw(t, env.repo, chat, "ep-corrupt"))
}

// mutateRow applies mut to a copy of row and returns it.
func mutateRow(row bboltstor.JournalRow, mut func(*bboltstor.JournalRow)) bboltstor.JournalRow {
	mut(&row)
	return row
}

func TestDurablePendingHeadLowestSequenceAcrossStates(t *testing.T) {
	repo := openTransitionsRepo(t)
	chat := int64(209)
	// UUID byte order runs opposite to sequence order, so a fold that
	// trusted visit order instead of comparing sequences would pick the
	// wrong row.
	seed := []struct {
		uuid string
		seq  uint64
	}{
		{"ep-a", 9}, {"ep-b", 7}, {"ep-c", 5}, {"ep-d", 3}, {"ep-e", 2}, {"ep-f", 1},
	}
	stateOf := map[string]string{
		"ep-a": bboltstor.JournalStatePending,
		"ep-b": bboltstor.JournalStateFailed,
		"ep-c": bboltstor.JournalStatePending,
		"ep-d": bboltstor.JournalStateNeedsReconciliation,
		"ep-e": bboltstor.JournalStatePending,
		"ep-f": bboltstor.JournalStateInFlight,
	}
	for _, s := range seed {
		putPendingRow(t, repo, chat, s.uuid, s.seq, func(r *bboltstor.JournalRow) {
			r.State = stateOf[s.uuid]
		})
	}

	head, err := durablePendingHead(repo, chat)
	require.NoError(t, err)
	require.NotNil(t, head)
	assert.Equal(t, "ep-e", head.UUID)
	assert.Equal(t, uint64(2), head.Sequence, "the lowest sequence among pending rows wins regardless of visit order and non-pending states")
}

func TestDurablePendingHeadEmptyAndDecodeFailure(t *testing.T) {
	repo := openTransitionsRepo(t)

	t.Run("chat without pending rows returns nil head", func(t *testing.T) {
		head, err := durablePendingHead(repo, 210)
		require.NoError(t, err)
		assert.Nil(t, head, "a chat with no bucket at all is an empty scan")

		chat := int64(211)
		require.NoError(t, repo.InitJournalBucket(chat))
		head, err = durablePendingHead(repo, chat)
		require.NoError(t, err)
		assert.Nil(t, head, "an empty journal bucket holds no pending row")

		putPendingRow(t, repo, chat, "ep-done", 1, func(r *bboltstor.JournalRow) {
			r.State = bboltstor.JournalStateFailed
		})
		head, err = durablePendingHead(repo, chat)
		require.NoError(t, err)
		assert.Nil(t, head, "a chat holding only non-pending rows has no head")
	})

	t.Run("corrupt row surfaces its typed decode error", func(t *testing.T) {
		chat := int64(212)
		putPendingRow(t, repo, chat, "ep-good", 2, nil)
		writeRawJournalRow(t, repo, chat, "ep-corrupt", []byte(`{"version":1,"uuid":`))

		head, err := durablePendingHead(repo, chat)
		require.Error(t, err, "a dispatch decision must never be made from a partially readable journal")
		assert.Nil(t, head)
		corruptErr, ok := errors.AsType[*bboltstor.CorruptJournalRowError](err)
		require.True(t, ok, "expected *bboltstor.CorruptJournalRowError, got %T", err)
		assert.Equal(t, "ep-corrupt", corruptErr.Key)
		assert.Contains(t, err.Error(), "212", "the wrapped error names the chat and the consequence")
	})
}

func TestChatHoldsBlockingRow(t *testing.T) {
	repo := openTransitionsRepo(t)

	t.Run("empty chat and missing bucket are not blocking", func(t *testing.T) {
		blocking, err := chatHoldsBlockingRow(repo, 213)
		require.NoError(t, err)
		assert.False(t, blocking, "a chat with no bucket at all is an empty scan")

		chat := int64(214)
		require.NoError(t, repo.InitJournalBucket(chat))
		blocking, err = chatHoldsBlockingRow(repo, chat)
		require.NoError(t, err)
		assert.False(t, blocking, "an empty journal bucket holds no blocking row")
	})

	t.Run("ordinary states are not blocking", func(t *testing.T) {
		chat := int64(215)
		putPendingRow(t, repo, chat, "ep-pending", 1, nil)
		putPendingRow(t, repo, chat, "ep-inflight", 2, func(r *bboltstor.JournalRow) {
			r.State = bboltstor.JournalStateInFlight
		})
		putPendingRow(t, repo, chat, "ep-failed", 3, func(r *bboltstor.JournalRow) {
			r.State = bboltstor.JournalStateFailed
		})
		putPendingRow(t, repo, chat, "ep-done", 4, func(r *bboltstor.JournalRow) {
			r.State = bboltstor.JournalStateCompletedCleanup
		})

		blocking, err := chatHoldsBlockingRow(repo, chat)
		require.NoError(t, err)
		assert.False(t, blocking, "pending, in-flight, failed, and completed-cleanup rows never block")
	})

	t.Run("needs-reconciliation is blocking", func(t *testing.T) {
		chat := int64(216)
		putPendingRow(t, repo, chat, "ep-nr", 1, func(r *bboltstor.JournalRow) {
			r.State = bboltstor.JournalStateNeedsReconciliation
		})

		blocking, err := chatHoldsBlockingRow(repo, chat)
		require.NoError(t, err)
		assert.True(t, blocking)
	})

	t.Run("undecodable raw bytes are blocking", func(t *testing.T) {
		chat := int64(217)
		putPendingRow(t, repo, chat, "ep-raw", 1, nil)
		writeRawJournalRow(t, repo, chat, "ep-corrupt", []byte(`{"version":1,"uuid":`))

		blocking, err := chatHoldsBlockingRow(repo, chat)
		require.NoError(t, err)
		assert.True(t, blocking, "a row that fails to decode keeps the chat blocked")
	})

	t.Run("row of another group is blocking", func(t *testing.T) {
		chat := int64(218)
		putPendingRow(t, repo, chat, "ep-mis", 1, func(r *bboltstor.JournalRow) {
			r.Group = "999"
		})

		blocking, err := chatHoldsBlockingRow(repo, chat)
		require.NoError(t, err)
		assert.True(t, blocking, "a row stored outside its canonical group keeps the chat blocked")
	})
}
