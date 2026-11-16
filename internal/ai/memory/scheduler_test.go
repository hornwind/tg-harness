package memory

import (
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// schedEnv bundles one temp bbolt store, a scripted fake engine, and the
// service/scheduler built over both. Waits run on real time; retry bases
// stay in the tens of milliseconds.
type schedEnv struct {
	t      *testing.T
	repo   *bboltstor.Repository
	store  JournalStore
	eng    *fakeEngine
	svc    *Service
	sched  *scheduler
	chatOf map[string]int64
}

func fastCfg(concurrency int) SchedulerConfig {
	return SchedulerConfig{
		WorkerConcurrency: concurrency,
		RetryBase:         40 * time.Millisecond,
		RetryCap:          200 * time.Millisecond,
		MaxAttempts:       5,
		JobTimeout:        2 * time.Second,
	}
}

func testLimits() bboltstor.JournalAdmissionLimits {
	return bboltstor.JournalAdmissionLimits{PerChatLimit: 50, GlobalLimit: 500, MaxEntryBytes: 1 << 20}
}

// newSchedEnv builds the environment; wrap optionally replaces the store
// the scheduler and fake engine see (failure injection).
func newSchedEnv(t *testing.T, cfg SchedulerConfig, wrap func(JournalStore) JournalStore) *schedEnv {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "sched.db"), "")
	require.NoError(t, err)
	bindTestTarget(t, repo)
	store := JournalStore(repo)
	if wrap != nil {
		store = wrap(store)
	}
	chatOf := make(map[string]int64)
	eng := newFakeEngine(store, chatOf)
	svc, err := NewService(eng, store, testLimits(), cfg, ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.NoError(t, err)
	env := &schedEnv{t: t, repo: repo, store: store, eng: eng, svc: svc, sched: svc.sched, chatOf: chatOf}
	t.Cleanup(func() {
		// Teardown cancels before stopping so scripts blocking on a
		// release that never closes still observe their job context and
		// free their worker slot; the production close order keeps the
		// cancel strictly after StopScheduling instead.
		env.sched.shutdownCancel()
		env.sched.StopScheduling()
		env.sched.WaitIdle()
		env.svc.life.releaseOwner()
		repo.Close()
	})
	return env
}

var _ EnginePort = (*fakeEngine)(nil)

// addRow seeds one durable row and teaches the fake engine its chat.
func (e *schedEnv) addRow(chatID int64, uuid string, sequence uint64, mut func(*bboltstor.JournalRow)) {
	e.t.Helper()
	putPendingRow(e.t, e.store, chatID, uuid, sequence, mut)
	e.chatOf[uuid] = chatID
}

func (e *schedEnv) start() {
	e.t.Helper()
	e.sched.start()
}

func (e *schedEnv) row(chatID int64, uuid string) bboltstor.JournalRow {
	e.t.Helper()
	row, err := e.store.GetJournalRow(chatID, uuid)
	require.NoError(e.t, err)
	return row
}

func (e *schedEnv) await(cond func() bool) {
	e.t.Helper()
	require.Eventually(e.t, cond, 5*time.Second, 5*time.Millisecond)
}

func (e *schedEnv) awaitCalls(n int) {
	e.t.Helper()
	e.await(func() bool { return e.eng.callCount() >= n })
}

// settled waits for quiet and returns a stable call snapshot.
func (e *schedEnv) settled(n int) []fakeEngineCall {
	e.t.Helper()
	e.awaitCalls(n)
	time.Sleep(60 * time.Millisecond)
	return e.eng.snapshotCalls()
}

func (e *schedEnv) awaitRowGone(chatID int64, uuid string) {
	e.t.Helper()
	e.await(func() bool {
		_, err := e.store.GetJournalRow(chatID, uuid)
		return err != nil
	})
}

func TestFIFOByDurableSequence(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(101)
	// UUID byte order deliberately disagrees with sequence order, and
	// reference times run opposite to sequences.
	mutLatest := func(r *bboltstor.JournalRow) { r.ReferenceTime = time.Date(2027, 1, 1, 0, 0, 0, 0, time.UTC) }
	env.addRow(chat, "ep-c", 3, mutLatest)
	env.addRow(chat, "ep-a", 1, nil)
	env.addRow(chat, "ep-b", 2, nil)

	// Arrival order 3, 1, 2 must not influence dispatch order.
	env.sched.enqueue(chat, "ep-c", 3, time.Time{})
	env.sched.enqueue(chat, "ep-a", 1, time.Time{})
	env.sched.enqueue(chat, "ep-b", 2, time.Time{})
	env.start()

	calls := env.settled(3)
	require.Len(t, calls, 3)
	assert.Equal(t, []string{"ep-a", "ep-b", "ep-c"}, env.eng.callUUIDs())
}

func TestPerChatSingleInFlight(t *testing.T) {
	env := newSchedEnv(t, fastCfg(4), nil)
	chat := int64(102)
	release := make(chan struct{})
	for i, uuid := range []string{"ep-1", "ep-2", "ep-3"} {
		env.addRow(chat, uuid, uint64(i+1), nil)
		env.eng.scripts[uuid] = &fakeScript{outcome: fakeBlockThenSuccess, release: release}
	}
	env.sched.enqueue(chat, "ep-3", 3, time.Time{})
	env.sched.enqueue(chat, "ep-1", 1, time.Time{})
	env.sched.enqueue(chat, "ep-2", 2, time.Time{})
	env.start()

	env.await(func() bool { return env.eng.entryCount() == 1 })
	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 1, env.eng.entryCount(), "only the head row may run for one chat even with worker concurrency 4")
	assert.Equal(t, 0, env.eng.callCount(), "the blocked engine call has not returned yet")
	assert.Equal(t, 1, env.eng.peakConcurrency(chat))

	close(release)
	calls := env.settled(3)
	require.Len(t, calls, 3)
	assert.Equal(t, []string{"ep-1", "ep-2", "ep-3"}, env.eng.callUUIDs())
	assert.Equal(t, 1, env.eng.peakConcurrency(chat), "a second job of the same chat never started mid-call")
}

func TestHeadOfLineBlockingDuringBackoff(t *testing.T) {
	cfg := fastCfg(2)
	cfg.RetryBase = 80 * time.Millisecond
	cfg.RetryCap = 200 * time.Millisecond
	cfg.MaxAttempts = 2
	env := newSchedEnv(t, cfg, nil)
	chat := int64(103)
	env.addRow(chat, "ep-head", 1, nil)
	env.addRow(chat, "ep-tail", 2, nil)
	env.eng.scripts["ep-head"] = &fakeScript{
		outcome: fakeKindError,
		kind:    grapherr.KindTransport,
		then:    successScript(),
	}
	env.sched.enqueue(chat, "ep-head", 1, time.Time{})
	env.sched.enqueue(chat, "ep-tail", 2, time.Time{})
	env.start()

	calls := env.settled(3)
	require.Len(t, calls, 3)
	// The tail row dispatches only after the head cleared (second attempt
	// succeeded); it never jumps the backoff window.
	assert.Equal(t, []string{"ep-head", "ep-head", "ep-tail"}, env.eng.callUUIDs())
}

func TestBackoffReleasesWorkerCapacity(t *testing.T) {
	cfg := fastCfg(1)
	cfg.RetryBase = 300 * time.Millisecond
	cfg.RetryCap = 400 * time.Millisecond
	cfg.MaxAttempts = 3
	env := newSchedEnv(t, cfg, nil)
	chatA, chatB := int64(104), int64(105)
	env.addRow(chatA, "ep-a", 1, nil)
	env.addRow(chatB, "ep-b", 1, nil)
	env.eng.scripts["ep-a"] = &fakeScript{outcome: fakeKindError, kind: grapherr.KindTransport}
	env.sched.enqueue(chatA, "ep-a", 1, time.Time{})
	env.sched.enqueue(chatB, "ep-b", 1, time.Time{})
	env.start()

	calls := env.settled(2)
	require.Len(t, calls, 2)
	// With concurrency 1, chat B's row can only run during chat A's
	// backoff if no worker goroutine sleeps on A's retry wait.
	assert.Equal(t, "ep-b", calls[1].UUID, "chat B must be processed while chat A waits out its backoff")
	env.awaitRowGone(chatB, "ep-b")
}

func TestFairnessAcrossChats(t *testing.T) {
	env := newSchedEnv(t, fastCfg(1), nil)
	chatA, chatB := int64(106), int64(107)
	for _, row := range []struct {
		chat int64
		uuid string
		seq  uint64
	}{{chatA, "ep-a1", 1}, {chatA, "ep-a2", 2}, {chatB, "ep-b1", 1}, {chatB, "ep-b2", 2}} {
		env.addRow(row.chat, row.uuid, row.seq, nil)
	}
	env.sched.enqueue(chatA, "ep-a1", 1, time.Time{})
	env.sched.enqueue(chatA, "ep-a2", 2, time.Time{})
	env.sched.enqueue(chatB, "ep-b1", 1, time.Time{})
	env.sched.enqueue(chatB, "ep-b2", 2, time.Time{})
	env.start()

	calls := env.settled(4)
	require.Len(t, calls, 4)
	assert.Equal(t, []string{"ep-a1", "ep-b1", "ep-a2", "ep-b2"}, env.eng.callUUIDs(), "dispatch must alternate between chats under round-robin")
}

func TestQuarantineBlocksOnlyItsChat(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chatA, chatB := int64(108), int64(109)
	env.addRow(chatA, "ep-a", 1, nil)
	env.addRow(chatB, "ep-b", 1, nil)
	// The boundary fired, then the call failed: remote-commit-then-error.
	env.eng.scripts["ep-a"] = &fakeScript{outcome: fakeCommitThenError, kind: grapherr.KindTransport}
	env.sched.enqueue(chatA, "ep-a", 1, time.Time{})
	env.sched.enqueue(chatB, "ep-b", 1, time.Time{})
	env.start()

	env.await(func() bool { return env.svc.MutationsBlocked(chatA) })
	assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, env.row(chatA, "ep-a").State)
	assert.False(t, env.svc.MutationsBlocked(chatB), "only the quarantined chat is blocked")
	env.awaitRowGone(chatB, "ep-b")

	refused := env.svc.Submit(t.Context(), SubmitRequest{
		ChatID: chatA, UUID: "ep-a-new", Name: "name", Content: "content",
		Actor: bboltstor.JournalActor{Kind: "character", ID: "108"},
	})
	assert.Equal(t, SubmitNotAccepted, refused.Outcome)
	require.Error(t, refused.Err)
	assert.Contains(t, refused.Err.Error(), "blocked")

	accepted := env.svc.Submit(t.Context(), SubmitRequest{
		ChatID: chatB, UUID: "ep-b-new", Name: "name", Content: "content",
		Actor: bboltstor.JournalActor{Kind: "character", ID: "109"},
	})
	assert.Equal(t, SubmitAccepted, accepted.Outcome)
}

func TestClaimHeldUntilQuiesce(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(110)
	release := make(chan struct{})
	env.addRow(chat, "ep-slow", 1, nil)
	env.addRow(chat, "ep-next", 2, nil)
	env.eng.scripts["ep-slow"] = &fakeScript{outcome: fakeBlockThenSuccess, release: release}
	env.sched.enqueue(chat, "ep-slow", 1, time.Time{})
	env.sched.enqueue(chat, "ep-next", 2, time.Time{})
	env.start()

	env.await(func() bool { return env.eng.entryCount() == 1 })
	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 1, env.eng.entryCount(), "the per-chat claim is held until the engine call returns")

	close(release)
	calls := env.settled(2)
	require.Len(t, calls, 2)
	assert.Equal(t, []string{"ep-slow", "ep-next"}, env.eng.callUUIDs())
	assert.Equal(t, 1, env.eng.peakConcurrency(chat))
}

func TestShutdownRequeueAttemptsRestored(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(111)
	release := make(chan struct{}) // never closed: the call can only end by cancellation
	env.addRow(chat, "ep-shutdown", 1, nil)
	env.eng.scripts["ep-shutdown"] = &fakeScript{outcome: fakeBlockThenCancelled, release: release}
	env.sched.enqueue(chat, "ep-shutdown", 1, time.Time{})
	env.start()

	env.await(func() bool { return env.eng.entryCount() == 1 })
	env.sched.Shutdown(50 * time.Millisecond)

	row := env.row(chat, "ep-shutdown")
	assert.Equal(t, bboltstor.JournalStatePending, row.State)
	assert.Equal(t, 0, row.AttemptCount, "the interrupted invocation must not count as an attempt")
	assert.True(t, row.NextAttemptAt.IsZero())
	assert.True(t, markerFalse(row))
	assert.Equal(t, 1, env.eng.callCount())
}

func TestStopSchedulingWaitIdleOrdering(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(112)
	release := make(chan struct{})
	env.addRow(chat, "ep-drain", 1, nil)
	env.eng.scripts["ep-drain"] = &fakeScript{outcome: fakeBlockThenSuccess, release: release}
	env.sched.enqueue(chat, "ep-drain", 1, time.Time{})
	env.start()

	env.await(func() bool { return env.eng.entryCount() == 1 })
	// Halting dispatch must not cancel or observe the running job.
	env.sched.StopScheduling()
	assert.Equal(t, 1, env.eng.entryCount())
	assert.Equal(t, 0, env.eng.callCount(), "the running job is left alone by StopScheduling")
	assert.Equal(t, bboltstor.JournalStateInFlight, env.row(chat, "ep-drain").State)

	close(release)
	env.sched.WaitIdle()
	env.awaitRowGone(chat, "ep-drain")
	calls := env.eng.snapshotCalls()
	require.Len(t, calls, 1)
	assert.Equal(t, "<nil>", calls[0].CtxErrAtExit, "the job context was never canceled by StopScheduling")
}

func TestRequestEnvelopeHostOwned(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(113)
	const withDesc = "ep-with-desc"
	const withoutDesc = "ep-without-desc"
	env.addRow(chat, withDesc, 1, func(r *bboltstor.JournalRow) { r.SourceDescription = "model-provided description" })
	env.addRow(chat, withoutDesc, 2, nil)
	env.sched.enqueue(chat, withDesc, 1, time.Time{})
	env.sched.enqueue(chat, withoutDesc, 2, time.Time{})
	env.start()

	calls := env.settled(2)
	require.Len(t, calls, 2)

	byUUID := map[string]fakeEngineCall{}
	for _, c := range calls {
		byUUID[c.UUID] = c
	}
	withCall, ok := byUUID[withDesc]
	require.True(t, ok)
	var env1 map[string]string
	require.NoError(t, json.Unmarshal([]byte(withCall.Req.SourceDescription), &env1))
	assert.Equal(t, "character-authored", env1["origin"])
	assert.Equal(t, "add_memory", env1["via"])
	assert.Equal(t, "model-provided description", env1["description"])
	assert.Len(t, env1, 3)

	withoutCall, ok := byUUID[withoutDesc]
	require.True(t, ok)
	var env2 map[string]any
	require.NoError(t, json.Unmarshal([]byte(withoutCall.Req.SourceDescription), &env2))
	assert.Equal(t, "character-authored", env2["origin"])
	assert.Equal(t, "add_memory", env2["via"])
	assert.NotContains(t, env2, "description", "an absent description omits the key entirely")

	for _, c := range calls {
		require.NotNil(t, c.Req.EpisodeUUID)
		assert.Equal(t, c.UUID, *c.Req.EpisodeUUID)
		require.NotNil(t, c.Req.GroupID)
		assert.Equal(t, "113", *c.Req.GroupID)
		require.NotNil(t, c.Req.ReferenceTime)
		assert.Equal(t, time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC), *c.Req.ReferenceTime)
		assert.Equal(t, models.SourceText, c.Req.Source)
		assert.Equal(t, fmtEpisodeName(c.UUID), c.Req.Name)
		assert.Equal(t, fmtEpisodeContent(c.UUID), c.Req.Content)
	}
}

// TestReplayForwardsSuppliedReference pins the replay half of the write
// path: a row whose reference is a caller-supplied backdated event time —
// distinct from its lifecycle stamps — dispatches with exactly that
// reference on the episode request.
func TestReplayForwardsSuppliedReference(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(171)
	backdated := time.Date(2024, 8, 9, 10, 11, 12, 345000, time.UTC)
	createdAt := time.Date(2026, 6, 7, 8, 9, 10, 0, time.UTC)
	env.addRow(chat, "ep-backdated", 1, func(r *bboltstor.JournalRow) {
		r.ReferenceTime = backdated
		r.CreatedAt = createdAt
		r.UpdatedAt = createdAt
	})
	env.sched.enqueue(chat, "ep-backdated", 1, time.Time{})
	env.start()

	calls := env.settled(1)
	require.Len(t, calls, 1)
	require.NotNil(t, calls[0].Req.ReferenceTime)
	assert.True(t, calls[0].Req.ReferenceTime.Equal(backdated),
		"the persisted caller-supplied reference is forwarded verbatim")
	assert.False(t, calls[0].Req.ReferenceTime.Equal(createdAt),
		"the forwarded reference stays distinct from the row's lifecycle stamps")
}

func TestAdoptStartupRowSchedulesBySequence(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(114)
	env.addRow(chat, "ep-x", 3, nil)
	env.addRow(chat, "ep-y", 1, nil)
	env.addRow(chat, "ep-z", 2, nil)

	require.NoError(t, env.svc.Start(t.Context()))
	calls := env.settled(3)
	require.Len(t, calls, 3)
	assert.Equal(t, []string{"ep-y", "ep-z", "ep-x"}, env.eng.callUUIDs())
	env.awaitRowGone(chat, "ep-y")
	env.awaitRowGone(chat, "ep-z")
	env.awaitRowGone(chat, "ep-x")
}

// A Submit that lands while the same chat's engine call is still blocked
// mid-flight commits its row and signals admission, but the dispatcher must
// hold the per-chat single-flight claim: the new row waits for the running
// call to return instead of dispatching alongside it.
func TestSubmitDuringInFlightStaysSingleFlight(t *testing.T) {
	env := newSchedEnv(t, fastCfg(4), nil)
	chat := int64(115)
	release := make(chan struct{})
	env.addRow(chat, "ep-first", 1, nil)
	env.eng.scripts["ep-first"] = &fakeScript{outcome: fakeBlockThenSuccess, release: release}
	env.sched.enqueue(chat, "ep-first", 1, time.Time{})
	env.start()

	env.await(func() bool { return env.eng.entryCount() == 1 })
	const midFlight = "ep-submitted-mid-flight"
	env.chatOf[midFlight] = chat
	res := env.svc.Submit(t.Context(), SubmitRequest{
		ChatID: chat, UUID: midFlight, Name: "name", Content: "content",
		Actor: bboltstor.JournalActor{Kind: "character", ID: "115"},
	})
	assert.Equal(t, SubmitAccepted, res.Outcome)

	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 1, env.eng.entryCount(), "a row admitted mid-call must not dispatch while its chat's call is in flight")
	assert.Equal(t, 0, env.eng.callCount(), "the blocked engine call has not returned yet")
	assert.Equal(t, 1, env.eng.peakConcurrency(chat))

	close(release)
	calls := env.settled(2)
	require.Len(t, calls, 2)
	assert.Equal(t, []string{"ep-first", midFlight}, env.eng.callUUIDs())
	assert.Equal(t, 1, env.eng.peakConcurrency(chat), "the mid-flight submission dispatched only after the first call returned")
	env.awaitRowGone(chat, midFlight)
}

// TestRunJobHoldsGateClaimAcrossEngineCall proves the worker path holds
// the per-chat gate claim for the entire engine call and releases it only
// after the transition commits: a delete-side acquisition of the same
// chat blocks while the engine call is parked, and once it proceeds the
// completion cleanup has already committed.
func TestRunJobHoldsGateClaimAcrossEngineCall(t *testing.T) {
	env := newSchedEnv(t, fastCfg(1), nil)
	const chat = int64(77)
	release := make(chan struct{})
	env.eng.scripts["ep-gated"] = &fakeScript{outcome: fakeBlockThenSuccess, release: release}
	env.addRow(chat, "ep-gated", 1, nil)
	env.sched.enqueue(chat, "ep-gated", 1, time.Time{})
	env.start()
	env.await(func() bool { return env.eng.entryCount() >= 1 })

	acquired := make(chan *chatClaim, 1)
	go func() {
		claim, err := env.svc.gate.Acquire(context.Background(), chat)
		if err != nil {
			t.Errorf("delete-side acquire failed: %v", err)
			return
		}
		acquired <- claim
	}()

	// The worker's engine call is parked mid-call holding the claim: the
	// delete side must not slip in beside it.
	select {
	case claim := <-acquired:
		claim.Release()
		t.Fatal("delete-side acquire proceeded while the worker held the gate claim")
	case <-time.After(150 * time.Millisecond):
	}

	close(release)
	select {
	case claim := <-acquired:
		// Release happens strictly after the completion cleanup, so the
		// row must already be gone by the time the claim is handed over.
		_, err := env.store.GetJournalRow(chat, "ep-gated")
		assert.Error(t, err, "the completion cleanup must commit before the claim is released")
		claim.Release()
	case <-time.After(3 * time.Second):
		t.Fatal("delete-side acquire never proceeded after the worker released the claim")
	}
}

// scanFailingStore fails every per-chat journal scan; the dispatch path
// must treat an unreadable journal as a block, never as an empty journal.
type scanFailingStore struct {
	JournalStore
	err error
}

func (s *scanFailingStore) ForEachChatJournalRow(int64, func(string, []byte) error) error {
	return s.err
}

// A pending row is durable but its admission signal was never delivered,
// while a later row of the same chat is admitted and notified normally.
// The claim must let durable sequence order, not notification order,
// decide which row the engine sees first, and the late signal arriving
// after completion must neither rerun the episode nor block the chat.
func TestClaimAdoptsUnnotifiedHeadBeforeNotifiedLaterRow(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(120)
	env.addRow(chat, "ep-1", 1, nil)
	setJournalSequence(t, env.repo, chat, 1) // the next admission allocates sequence 2
	env.chatOf["ep-2"] = chat
	res := env.svc.Submit(t.Context(), SubmitRequest{
		ChatID: chat, UUID: "ep-2", Name: "name", Content: "content",
		Actor: bboltstor.JournalActor{Kind: "character", ID: "120"},
	})
	require.Equal(t, SubmitAccepted, res.Outcome)

	env.start()
	calls := env.settled(2)
	require.Len(t, calls, 2)
	assert.Equal(t, []string{"ep-1", "ep-2"}, env.eng.callUUIDs(), "the unnotified lower sequence must reach the engine before the notified later row")
	env.awaitRowGone(chat, "ep-1")
	env.awaitRowGone(chat, "ep-2")

	env.sched.Admitted(chat, "ep-1", 1)
	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 2, env.eng.callCount(), "the late signal must not rerun the completed episode")
	assert.False(t, env.svc.MutationsBlocked(chat), "a late duplicate signal must not block the chat")
}

// The admission signal is lost entirely: only the later row ever reaches
// the queue. The claim still adopts the durable head, and both rows
// complete and clean up.
func TestClaimAdoptsHeadWhenNotificationLostEntirely(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(122)
	env.addRow(chat, "ep-1", 1, nil)
	setJournalSequence(t, env.repo, chat, 1)
	env.chatOf["ep-2"] = chat
	res := env.svc.Submit(t.Context(), SubmitRequest{
		ChatID: chat, UUID: "ep-2", Name: "name", Content: "content",
		Actor: bboltstor.JournalActor{Kind: "character", ID: "122"},
	})
	require.Equal(t, SubmitAccepted, res.Outcome)
	env.start()

	calls := env.settled(2)
	require.Len(t, calls, 2)
	assert.Equal(t, []string{"ep-1", "ep-2"}, env.eng.callUUIDs())
	env.awaitRowGone(chat, "ep-1")
	env.awaitRowGone(chat, "ep-2")
}

// The durable head carries a future next_attempt_at while the in-memory
// schedule wrongly believes it is due. The claim must park the head in
// the due schedule without touching the blocked registry, so Submit keeps
// accepting work during the backoff window, and after the backoff elapses
// the engine observes head, tail, and the mid-backoff submission in
// sequence order.
func TestNotDueDurableHeadParksAndSubmitSucceedsDuringBackoff(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(121)
	backoff := 250 * time.Millisecond
	env.addRow(chat, "ep-head", 1, func(r *bboltstor.JournalRow) {
		r.NextAttemptAt = time.Now().UTC().Add(backoff)
	})
	env.addRow(chat, "ep-tail", 2, nil)
	setJournalSequence(t, env.repo, chat, 2) // the next admission allocates sequence 3
	// The queue wrongly carries both rows as due now: the shape a lost
	// backoff update leaves behind.
	env.sched.enqueue(chat, "ep-head", 1, time.Time{})
	env.sched.enqueue(chat, "ep-tail", 2, time.Time{})
	env.start()

	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 0, env.eng.callCount(), "no engine call may happen before the durable head's backoff elapses")
	assert.False(t, env.svc.MutationsBlocked(chat), "ordinary backoff must never block the chat")

	env.chatOf["ep-mid"] = chat
	res := env.svc.Submit(t.Context(), SubmitRequest{
		ChatID: chat, UUID: "ep-mid", Name: "name", Content: "content",
		Actor: bboltstor.JournalActor{Kind: "character", ID: "121"},
	})
	assert.Equal(t, SubmitAccepted, res.Outcome, "Submit stays accepted while the head waits in backoff")

	calls := env.settled(3)
	require.Len(t, calls, 3)
	assert.Equal(t, []string{"ep-head", "ep-tail", "ep-mid"}, env.eng.callUUIDs())
}

// A queued reference whose durable row no longer exists (completed and
// cleaned up elsewhere, or a duplicate signal after completion) must be
// dropped at claim time: no engine call, no block, and no redispatch
// loop.
func TestStaleQueueReferenceDroppedWithoutBlocking(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), nil)
	chat := int64(123)
	env.addRow(chat, "ep-gone", 1, nil)
	env.sched.enqueue(chat, "ep-gone", 1, time.Time{})
	require.NoError(t, env.store.DeleteJournalRow(chat, "ep-gone"))
	env.start()

	time.Sleep(120 * time.Millisecond)
	assert.Equal(t, 0, env.eng.callCount(), "a stale reference must not reach the engine")
	assert.False(t, env.svc.MutationsBlocked(chat), "a stale reference is not a blocking condition")
	assert.Equal(t, 0, env.eng.callCount(), "the dropped reference must never redispatch")
}

// When the per-chat journal scan itself fails at claim time, no engine
// call may be made and the chat is blocked locally, mirroring the
// existing handling of read failures after a claim.
func TestDurableScanFailureAtClaimBlocksChat(t *testing.T) {
	env := newSchedEnv(t, fastCfg(2), func(inner JournalStore) JournalStore {
		return &scanFailingStore{JournalStore: inner, err: errors.New("scripted journal scan failure")}
	})
	chat := int64(124)
	env.addRow(chat, "ep-scan", 1, nil)
	env.sched.enqueue(chat, "ep-scan", 1, time.Time{})
	env.start()

	env.await(func() bool { return env.svc.MutationsBlocked(chat) })
	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 0, env.eng.callCount())
}

func TestUnblockChatIfReconciled(t *testing.T) {
	t.Run("clean chat holding queued rows clears and dispatches them", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), nil)
		chat := int64(135)
		env.addRow(chat, "ep-held", 1, nil)
		env.sched.blockChat(chat)
		// Enqueued while blocked: the row sits in the queue outside the
		// dispatch ring, the shape an adoption inside the window leaves.
		env.sched.enqueue(chat, "ep-held", 1, time.Time{})
		env.start()
		time.Sleep(80 * time.Millisecond)
		assert.Equal(t, 0, env.eng.callCount(), "a blocked chat never dispatches")

		assert.True(t, env.sched.unblockChatIfReconciled(chat))
		assert.False(t, env.sched.MutationsBlocked(chat))
		calls := env.settled(1)
		require.Len(t, calls, 1)
		assert.Equal(t, "ep-held", calls[0].UUID, "the lift re-admitted the chat to the ring and woke the dispatcher")
	})

	t.Run("clean chat with an empty queue clears without dispatching", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), nil)
		chat := int64(136)
		require.NoError(t, env.store.InitJournalBucket(chat))
		env.sched.blockChat(chat)

		assert.True(t, env.sched.unblockChatIfReconciled(chat))
		assert.False(t, env.sched.MutationsBlocked(chat))
		assert.Equal(t, 0, env.eng.callCount())
	})

	t.Run("needs-reconciliation row refuses the lift", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), nil)
		chat := int64(137)
		env.addRow(chat, "ep-nr", 1, func(r *bboltstor.JournalRow) { r.State = bboltstor.JournalStateNeedsReconciliation })
		env.sched.blockChat(chat)

		assert.False(t, env.sched.unblockChatIfReconciled(chat))
		assert.True(t, env.sched.MutationsBlocked(chat))
	})

	t.Run("corrupt raw bytes refuse the lift", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), nil)
		chat := int64(138)
		env.addRow(chat, "ep-corrupt", 1, nil)
		writeRawJournalRow(t, env.repo, chat, "ep-corrupt", []byte(`{"version":1,"uuid":`))
		env.sched.blockChat(chat)

		assert.False(t, env.sched.unblockChatIfReconciled(chat))
		assert.True(t, env.sched.MutationsBlocked(chat))
	})

	t.Run("group-mismatched row refuses the lift", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), nil)
		chat := int64(139)
		env.addRow(chat, "ep-mis", 1, func(r *bboltstor.JournalRow) { r.Group = "999" })
		env.sched.blockChat(chat)

		assert.False(t, env.sched.unblockChatIfReconciled(chat))
		assert.True(t, env.sched.MutationsBlocked(chat))
	})

	t.Run("already unblocked chat is a no-op returning true", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), nil)
		assert.True(t, env.sched.unblockChatIfReconciled(140))
		assert.False(t, env.sched.MutationsBlocked(140))
	})

	t.Run("scan failure keeps the block", func(t *testing.T) {
		env := newSchedEnv(t, fastCfg(2), func(inner JournalStore) JournalStore {
			return &scanFailingStore{JournalStore: inner, err: errors.New("scripted journal scan failure")}
		})
		chat := int64(141)
		env.addRow(chat, "ep-scanfail", 1, nil)
		env.sched.blockChat(chat)

		assert.False(t, env.sched.unblockChatIfReconciled(chat))
		assert.True(t, env.sched.MutationsBlocked(chat))
	})
}

// A worker quarantine (a durable needs-reconciliation row) landing inside
// the unknown-commit window must survive the reconciliation lift: the chat
// stays blocked, no mutation passes, and the adopted row waits in the
// queue so a later reconciliation can dispatch it.
func TestUnknownCommitQuarantineSurvivesLift(t *testing.T) {
	var env *schedEnv
	store := &unknownCommitStore{
		durable: true,
		onUnknown: func(chatID int64, uuid string, seq uint64) {
			putStartupRow(t, env.repo, chatID, "ep-quarantine", bboltstor.JournalStateNeedsReconciliation, new(false), 2)
		},
	}
	env = newUnknownCommitEnv(t, store)
	chat := int64(142)

	res := env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-win"))
	assert.Equal(t, SubmitOutcomeUnknown, res.Outcome)
	assert.True(t, env.sched.MutationsBlocked(chat), "the quarantine row installed inside the window must survive the lift")

	refused := env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-after"))
	assert.Equal(t, SubmitNotAccepted, refused.Outcome)
	require.Error(t, refused.Err)
	assert.Contains(t, refused.Err.Error(), "blocked")

	time.Sleep(120 * time.Millisecond)
	assert.Equal(t, 0, env.eng.callCount(), "the adopted row never reaches the engine while the chat is blocked")

	// The adoption notify still enqueued the row, so it is visible to the
	// scheduler and dispatches once an operator clears the block.
	env.sched.mu.Lock()
	queued := slices.Clone(env.sched.chats[chat].queue)
	env.sched.mu.Unlock()
	require.Len(t, queued, 1)
	assert.Equal(t, "ep-win", queued[0].UUID)
}

// A concurrent same-chat Submit issued while the reconciliation holds the
// chat blocked is refused; after the reread resolves, the refused submit
// stays refused and the adopted row's engine order is intact.
func TestConcurrentSubmitDuringUnknownCommitReconciliation(t *testing.T) {
	gate := make(chan struct{})
	store := &unknownCommitStore{
		durable:  true,
		failScan: func(int64) error { <-gate; return nil },
	}
	env := newUnknownCommitEnv(t, store)
	chat := int64(143)

	first := make(chan SubmitResult, 1)
	go func() { first <- env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-r3")) }()
	env.await(func() bool { return env.sched.MutationsBlocked(chat) })

	second := make(chan SubmitResult, 1)
	go func() { second <- env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-r3-b")) }()
	refused := <-second
	assert.Equal(t, SubmitNotAccepted, refused.Outcome)
	require.Error(t, refused.Err)
	assert.Contains(t, refused.Err.Error(), "blocked")

	close(gate)
	res := <-first
	assert.Equal(t, SubmitOutcomeUnknown, res.Outcome)
	calls := env.settled(1)
	require.Len(t, calls, 1)
	assert.Equal(t, []string{"ep-r3"}, env.eng.callUUIDs(), "the refused concurrent submit stays refused and the adopted row alone dispatches")
}

// The lift must make the adopted row actually dispatch: re-admission to
// the ring plus the wake signal, not merely "later sequences wait".
func TestAdoptedRowEventuallyDispatches(t *testing.T) {
	store := &unknownCommitStore{durable: true}
	env := newUnknownCommitEnv(t, store)
	chat := int64(144)

	res := env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-dispatch"))
	assert.Equal(t, SubmitOutcomeUnknown, res.Outcome)

	calls := env.settled(1)
	require.Len(t, calls, 1)
	assert.Equal(t, "ep-dispatch", calls[0].UUID, "the adopted row is the engine's first call in durable FIFO position")
}

// The dispatcher parked on the single worker slot must not gate
// StopScheduling: shutdown interrupts the slot wait and drops the picked
// job back to the queue instead of waiting out the held engine call.
func TestStopSchedulingInterruptsSlotAcquisition(t *testing.T) {
	cfg := fastCfg(1) // WorkerConcurrency 1, JobTimeout 2s
	env := newSchedEnv(t, cfg, nil)
	chatA, chatB := int64(116), int64(117)
	release := make(chan struct{}) // never closed: only cancellation ends the held call
	env.addRow(chatA, "ep-held", 1, nil)
	env.addRow(chatB, "ep-queued", 1, nil)
	env.eng.scripts["ep-held"] = &fakeScript{outcome: fakeBlockThenCancelled, release: release}
	env.sched.enqueue(chatA, "ep-held", 1, time.Time{})
	env.sched.enqueue(chatB, "ep-queued", 1, time.Time{})
	env.start()

	// The held call occupies the only slot; the second row is picked
	// (in flight) but its engine call can never start.
	env.await(func() bool { return env.eng.entryCount() == 1 })
	env.await(func() bool {
		env.sched.mu.Lock()
		defer env.sched.mu.Unlock()
		cs := env.sched.chats[chatB]
		return cs != nil && cs.inFlight
	})

	stopped := make(chan struct{})
	go func() {
		env.sched.StopScheduling()
		close(stopped)
	}()
	select {
	case <-stopped:
	case <-time.After(1 * time.Second):
		t.Fatal("StopScheduling blocked on the dispatcher's slot acquisition up to the job timeout")
	}

	// The picked job was dropped back: not in flight, head of its queue,
	// never claimed durably, chat unblocked.
	env.sched.mu.Lock()
	cs := env.sched.chats[chatB]
	if assert.NotNil(t, cs) {
		assert.False(t, cs.inFlight)
		if assert.NotEmpty(t, cs.queue) {
			assert.Equal(t, "ep-queued", cs.queue[0].UUID)
		}
	}
	env.sched.mu.Unlock()
	assert.Equal(t, 1, env.eng.entryCount(), "the dropped job never reached the engine")
	row := env.row(chatB, "ep-queued")
	assert.Equal(t, bboltstor.JournalStatePending, row.State)
	assert.Equal(t, 0, row.AttemptCount)
	assert.True(t, markerFalse(row))
	assert.False(t, env.svc.MutationsBlocked(chatB))
	// env cleanup frees the held call via shutdownCancel before stopping.
}

// captureSchedulerLogs swaps the logging singleton's zap core for an
// observer. The scheduler captures its logger at construction, so this
// must run before newSchedEnv. The restore is registered first so the
// environment teardown (which drains workers) runs first under LIFO.
//
// Do not call t.Parallel in this file: the swap mutates a process-wide
// singleton.
func captureSchedulerLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

// fixedErrorEngine returns one caller-supplied engine error from every
// AddEpisode call. It models a proven-before-any-write failure: the
// mutation hook is never invoked, so the seeded false marker stays false
// and the scheduler routes the job through the terminal branches.
type fixedErrorEngine struct {
	EnginePort
	err error
}

func (e fixedErrorEngine) AddEpisode(context.Context, graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	return nil, e.err
}

const (
	terminalValidationMsg   = "journal job failed terminally: the engine rejected the input before any write"
	terminalExhaustedMsg    = "journal job failed terminally: retry attempts exhausted with a proven unmutated marker"
	terminalCancellationMsg = "journal job failed terminally: canceled by the caller or the job deadline"
	retryScheduledMsg       = "journal job retry scheduled with persisted backoff"
)

func TestTerminalValidationLogCarriesSanitizedEngineError(t *testing.T) {
	logs := captureSchedulerLogs(t) // before construction
	env := newSchedEnv(t, fastCfg(1), nil)
	const chat = int64(150)
	const uuid = "ep-invalid-shape"
	env.addRow(chat, uuid, 1, nil) // putPendingRow seeds MutationStarted: new(false)

	injected := grapherr.NewValidationError(
		"dedupe-response",
		`response is missing required property "duplicate_facts"`,
	)
	// Replace the engine seam after construction, before start; start()
	// launches the dispatcher and supplies the happens-before edge.
	env.sched.engine = fixedErrorEngine{EnginePort: env.eng, err: injected}
	env.sched.enqueue(chat, uuid, 1, time.Time{})
	env.start()

	want := SanitizeErrorText(injected.Error())

	// Observe the log record itself; the journal row is written before
	// the log line, so polling the row alone would race the record.
	env.await(func() bool {
		return logs.FilterMessage(terminalValidationMsg).Len() == 1
	})

	entry := logs.FilterMessage(terminalValidationMsg).All()[0]
	fields := entry.ContextMap()
	assert.Equal(t, zapcore.InfoLevel, entry.Level)
	require.Contains(t, fields, "error", "the terminal line must carry the sanitized engine error")
	assert.Equal(t, want, fields["error"], "the logged text must be the same sanitized value the journal stores")
	assert.Contains(t, fields["error"], "duplicate_facts", "the concrete violation reason must survive")
	assert.Equal(t, bboltstor.JournalStateFailed, fields["state"])
	assert.Equal(t, "validation", fields["cause"])
	assert.EqualValues(t, 1, fields["attempt"], "the terminal line must carry the attempt count")
	assert.EqualValues(t, uint64(1), fields["sequence"])

	row := env.row(chat, uuid) // outside the polled condition: env.row uses require
	assert.Equal(t, bboltstor.JournalStateFailed, row.State)
	assert.Equal(t, "validation", row.LastErrorKind)
	assert.Equal(t, want, row.LastErrorMessage)
}

func TestTerminalCancellationLogCarriesSanitizedEngineError(t *testing.T) {
	logs := captureSchedulerLogs(t) // before construction
	env := newSchedEnv(t, fastCfg(1), nil)
	const chat = int64(152)
	const uuid = "ep-canceled"
	env.addRow(chat, uuid, 1, nil) // putPendingRow seeds MutationStarted: new(false)

	injected := grapherr.NewCancelledError("dedupe-response", context.DeadlineExceeded)
	env.sched.engine = fixedErrorEngine{EnginePort: env.eng, err: injected}
	env.sched.enqueue(chat, uuid, 1, time.Time{})
	env.start()

	want := SanitizeErrorText(injected.Error())

	env.await(func() bool {
		return logs.FilterMessage(terminalCancellationMsg).Len() == 1
	})

	entry := logs.FilterMessage(terminalCancellationMsg).All()[0]
	fields := entry.ContextMap()
	assert.Equal(t, zapcore.InfoLevel, entry.Level)
	require.Contains(t, fields, "error", "the terminal line must carry the sanitized engine error")
	assert.Equal(t, want, fields["error"], "the logged text must be the same sanitized value the journal stores")
	assert.Contains(t, fields["error"], "canceled", "the cancellation cause must survive")
	assert.Equal(t, bboltstor.JournalStateFailed, fields["state"])
	assert.Equal(t, "canceled", fields["cause"])
	assert.EqualValues(t, 1, fields["attempt"], "the terminal line must carry the attempt count")
	assert.EqualValues(t, uint64(1), fields["sequence"])

	row := env.row(chat, uuid) // outside the polled condition: env.row uses require
	assert.Equal(t, bboltstor.JournalStateFailed, row.State)
	assert.Equal(t, "canceled", row.LastErrorKind)
	assert.Equal(t, want, row.LastErrorMessage)
}

func TestTerminalLogErrorTextIsBounded(t *testing.T) {
	logs := captureSchedulerLogs(t)
	env := newSchedEnv(t, fastCfg(1), nil)
	const chat = int64(151)
	const uuid = "ep-long-error"
	env.addRow(chat, uuid, 1, nil)

	injected := grapherr.NewValidationError("dedupe-response", strings.Repeat("x", 600))
	env.sched.engine = fixedErrorEngine{EnginePort: env.eng, err: injected}
	env.sched.enqueue(chat, uuid, 1, time.Time{})
	env.start()

	want := SanitizeErrorText(injected.Error())
	env.await(func() bool {
		return logs.FilterMessage(terminalValidationMsg).Len() == 1
	})

	fields := logs.FilterMessage(terminalValidationMsg).All()[0].ContextMap()
	require.Contains(t, fields, "error")
	assert.Equal(t, want, fields["error"])
	got, ok := fields["error"].(string)
	require.True(t, ok, "the error field must render as text")
	assert.LessOrEqual(t, len(got), MaxLoggedErrorBytes,
		"the logged error must stay inside the shared 512-byte cap")

	assert.Equal(t, want, env.row(chat, uuid).LastErrorMessage)
}

func TestRetryExhaustionLogCarriesSanitizedEngineError(t *testing.T) {
	cfg := fastCfg(1)
	cfg.MaxAttempts = 1 // the first failed attempt is already terminal
	logs := captureSchedulerLogs(t)
	env := newSchedEnv(t, cfg, nil)
	const chat = int64(152)
	const uuid = "ep-exhausted"
	env.addRow(chat, uuid, 1, nil)

	injected := grapherr.NewTransportError("dedupe-response", errors.New("scripted upstream reset"))
	env.sched.engine = fixedErrorEngine{EnginePort: env.eng, err: injected}
	env.sched.enqueue(chat, uuid, 1, time.Time{})
	env.start()

	want := SanitizeErrorText(injected.Error())
	env.await(func() bool {
		return logs.FilterMessage(terminalExhaustedMsg).Len() == 1
	})

	entry := logs.FilterMessage(terminalExhaustedMsg).All()[0]
	fields := entry.ContextMap()
	assert.Equal(t, zapcore.WarnLevel, entry.Level)
	require.Contains(t, fields, "error")
	assert.Equal(t, want, fields["error"])
	assert.Equal(t, bboltstor.JournalStateFailed, fields["state"])
	assert.Equal(t, "transport", fields["cause"])
	assert.Contains(t, fields["error"], "scripted upstream reset")

	row := env.row(chat, uuid)
	assert.Equal(t, bboltstor.JournalStateFailed, row.State)
	assert.Equal(t, "transport", row.LastErrorKind)
	assert.Equal(t, want, row.LastErrorMessage)
}

// Scope guard: only the terminal lines gain the field. A retry that is
// still inside the budget must keep its current fields, including no
// "error" key; attaching WithError to the shared builder would fail here.
func TestRetryScheduledLogHasNoErrorField(t *testing.T) {
	cfg := fastCfg(1)
	cfg.MaxAttempts = 2
	logs := captureSchedulerLogs(t)
	env := newSchedEnv(t, cfg, nil)
	const chat = int64(153)
	const uuid = "ep-retried"
	env.addRow(chat, uuid, 1, nil)

	injected := grapherr.NewTransportError("dedupe-response", errors.New("scripted upstream reset"))
	env.sched.engine = fixedErrorEngine{EnginePort: env.eng, err: injected}
	env.sched.enqueue(chat, uuid, 1, time.Time{})
	env.start()

	env.await(func() bool {
		return logs.FilterMessage(retryScheduledMsg).Len() == 1
	})

	fields := logs.FilterMessage(retryScheduledMsg).All()[0].ContextMap()
	assert.NotContains(t, fields, "error", "the retry line is not a terminal line and must not carry the engine error")
	assert.Equal(t, bboltstor.JournalStatePending, fields["state"])
}

// One job may consume the configured attempt budget and no more: each
// scheduler attempt is exactly one engine invocation, which is the base
// of the combined embedding-attempt bound.
func TestJobAttemptBudgetIsSchedulerMaxAttempts(t *testing.T) {
	cfg := fastCfg(1)
	cfg.MaxAttempts = 3
	cfg.RetryBase = 20 * time.Millisecond
	cfg.RetryCap = 40 * time.Millisecond
	env := newSchedEnv(t, cfg, nil)
	const chat = int64(170)
	const uuid = "ep-budget"

	env.addRow(chat, uuid, 1, nil)
	// No `then` script: every attempt fails the same way, so the job can
	// only stop by exhausting the budget.
	env.eng.scripts[uuid] = &fakeScript{outcome: fakeKindError, kind: grapherr.KindTransport}
	env.sched.enqueue(chat, uuid, 1, time.Time{})
	env.start()

	calls := env.settled(3)
	require.Len(t, calls, 3, "one job must consume exactly MaxAttempts engine invocations")

	env.await(func() bool {
		row, err := env.store.GetJournalRow(chat, uuid)
		return err == nil && row.State == bboltstor.JournalStateFailed
	})
	row := env.row(chat, uuid)
	assert.Equal(t, 3, row.AttemptCount)
	assert.Equal(t, "transport", row.LastErrorKind)

	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 3, env.eng.callCount(), "no fourth attempt may run after exhaustion")
}

// The accepted combined bound is three embedder attempts per failing
// EmbedBatch call times the scheduler's job-attempt budget: fifteen
// embedding attempts for one job at the documented defaults. The
// embedder side is pinned in internal/ai/graphwire.
func TestCombinedEmbedderRetryBoundPinsDefaults(t *testing.T) {
	env := newSchedEnv(t, SchedulerConfig{}, nil)
	require.Equal(t, defaultMaxAttempts, env.sched.cfg.MaxAttempts,
		"a zero config must normalize to the documented default budget")
	assert.Equal(t, 15, 3*env.sched.cfg.MaxAttempts,
		"three embedder attempts per call times the default budget is the accepted bound")
}
