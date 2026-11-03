package memory

import (
	"context"
	"encoding/json"
	"path/filepath"
	"testing"
	"time"

	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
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
	store := JournalStore(repo)
	if wrap != nil {
		store = wrap(store)
	}
	chatOf := make(map[string]int64)
	eng := newFakeEngine(store, chatOf)
	svc, err := NewService(eng, store, testLimits(), cfg, ServiceOptions{Repo: repo})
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
