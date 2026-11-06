package memory

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// faultAfterMarker scripts the shape every test here needs: the engine
// crosses the durable mutation boundary (committing the marker) and then
// fails with the given kind, so the attempt's outcome is genuinely
// unknown.
func faultAfterMarker(kind grapherr.Kind) *fakeScript {
	return &fakeScript{outcome: fakeCommitThenError, kind: kind}
}

// restartService closes one service and its repository, then re-opens the
// same database file through a fresh repository, a fresh counting engine,
// and a fresh service. A second in-process Start is not a restart: the
// bbolt handle itself is dropped, so nothing survives in memory.
func restartService(t *testing.T, dbPath string, chatOf map[string]int64, oldRepo *bboltstor.Repository, oldSvc *Service) (*bboltstor.Repository, *fakeEngine, *Service) {
	t.Helper()
	require.NoError(t, oldSvc.Close())
	oldRepo.Close()

	repo := openRepoAt(t, dbPath)
	eng := newFakeEngine(repo, chatOf)
	svc, err := NewService(eng, repo, testLimits(), fastCfg(2), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.NoError(t, err, "the restarted service finds the binding it wrote before and matches it")
	t.Cleanup(func() {
		require.NoError(t, svc.Close())
		repo.Close()
	})
	return repo, eng, svc
}

func TestMarkerBeforeDispatchFaultNoDoubleDispatchAfterRestart(t *testing.T) {
	const chat = int64(9101)
	const uuid = "ep-fault"
	dbPath := filepath.Join(t.TempDir(), "restart-fault.db")
	chatOf := map[string]int64{uuid: chat}

	repo1 := openRepoAt(t, dbPath)
	eng1 := newFakeEngine(repo1, chatOf)
	svc1, err := NewService(eng1, repo1, testLimits(), fastCfg(2), ServiceOptions{Repo: repo1, Target: testTargetIdentity()})
	require.NoError(t, err)
	t.Cleanup(func() { repo1.Close() })

	putPendingRow(t, repo1, chat, uuid, 1, nil)
	eng1.scripts[uuid] = faultAfterMarker(grapherr.KindTransport)

	require.NoError(t, svc1.Start(t.Context()))
	require.Eventually(t, func() bool {
		row, err := repo1.GetJournalRow(chat, uuid)
		return err == nil && row.State == bboltstor.JournalStateNeedsReconciliation && svc1.MutationsBlocked(chat)
	}, 5*time.Second, 5*time.Millisecond, "the fault quarantines the row and blocks its chat")

	assert.Equal(t, 1, eng1.callCount(), "the faulted invocation reached the engine exactly once")
	calls := eng1.snapshotCalls()
	require.Len(t, calls, 1)
	assert.True(t, calls[0].MarkerTrueOnHook,
		"the durable marker was already true when the engine's hook returned, so the marker preceded the semantic write")

	row, err := repo1.GetJournalRow(chat, uuid)
	require.NoError(t, err)
	assert.True(t, markerTrue(row))

	repo2, eng2, svc2 := restartService(t, dbPath, chatOf, repo1, svc1)
	require.NoError(t, svc2.Start(t.Context()))

	assert.True(t, svc2.MutationsBlocked(chat), "the restart re-quarantines the chat from its durable row")
	row, err = repo2.GetJournalRow(chat, uuid)
	require.NoError(t, err)
	assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, row.State, "the unknown-outcome row survives the restart")
	assert.True(t, markerTrue(row), "the marker is never rewritten across a restart")
	assert.Equal(t, 1, row.AttemptCount)

	require.Never(t, func() bool { return eng2.callCount() > 0 }, 200*time.Millisecond, 20*time.Millisecond,
		"the restarted service never redispatches the quarantined row")
	assert.Equal(t, 1, eng1.callCount()+eng2.callCount(),
		"exactly one engine invocation exists across both service lifetimes")
}

func TestCancellationMidDispatchQuarantines(t *testing.T) {
	const chat = int64(9201)
	const uuid = "ep-cancel"
	repo := openRepoAt(t, filepath.Join(t.TempDir(), "cancel.db"))
	t.Cleanup(repo.Close)
	eng := newFakeEngine(repo, map[string]int64{uuid: chat})
	svc := newBindingService(t, eng, repo, repo)

	putPendingRow(t, repo, chat, uuid, 1, nil)
	eng.scripts[uuid] = faultAfterMarker(grapherr.KindCancelled)

	require.NoError(t, svc.Start(t.Context()))
	require.Eventually(t, func() bool {
		row, err := repo.GetJournalRow(chat, uuid)
		return err == nil && row.State == bboltstor.JournalStateNeedsReconciliation && svc.MutationsBlocked(chat)
	}, 5*time.Second, 5*time.Millisecond, "a cancellation after the boundary quarantines the row")

	row, err := repo.GetJournalRow(chat, uuid)
	require.NoError(t, err)
	assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, row.State,
		"a cancellation that crossed the boundary is never recorded as a proven failure")
	assert.NotEqual(t, bboltstor.JournalStateFailed, row.State, "cancellation never claims rollback")
	assert.NotEqual(t, bboltstor.JournalStatePending, row.State, "cancellation never requeues a crossed attempt")
	assert.True(t, markerTrue(row))
	assert.Equal(t, "canceled", row.LastErrorKind)
	assert.Equal(t, 1, row.AttemptCount)
	assert.Equal(t, 1, eng.callCount())
}

func TestNoHiddenReplayAcrossRestartAndBackoff(t *testing.T) {
	const chat = int64(9301)
	const uuid = "ep-transport"
	dbPath := filepath.Join(t.TempDir(), "no-replay.db")
	chatOf := map[string]int64{uuid: chat}

	repo1 := openRepoAt(t, dbPath)
	eng1 := newFakeEngine(repo1, chatOf)
	svc1, err := NewService(eng1, repo1, testLimits(), fastCfg(2), ServiceOptions{Repo: repo1, Target: testTargetIdentity()})
	require.NoError(t, err)
	t.Cleanup(func() { repo1.Close() })

	putPendingRow(t, repo1, chat, uuid, 1, nil)
	eng1.scripts[uuid] = &fakeScript{
		outcome: fakeCommitThenError,
		kind:    grapherr.KindTransport,
		// A retriable class after the boundary must never become a retry.
		then: successScript(),
	}

	require.NoError(t, svc1.Start(t.Context()))
	require.Eventually(t, func() bool {
		row, err := repo1.GetJournalRow(chat, uuid)
		return err == nil && row.State == bboltstor.JournalStateNeedsReconciliation
	}, 5*time.Second, 5*time.Millisecond)

	// Several retry-base intervals pass with the chat blocked and the row
	// quarantined; a retry would have fired by now.
	require.Never(t, func() bool { return eng1.callCount() > 1 }, 300*time.Millisecond, 20*time.Millisecond,
		"a transport-class error after the marker never triggers an automatic replay")

	repo2, eng2, svc2 := restartService(t, dbPath, chatOf, repo1, svc1)
	require.NoError(t, svc2.Start(t.Context()))
	require.Never(t, func() bool { return eng2.callCount() > 0 }, 200*time.Millisecond, 20*time.Millisecond,
		"the restart never replays the quarantined row")
	row, err := repo2.GetJournalRow(chat, uuid)
	require.NoError(t, err)
	assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, row.State)
	assert.Equal(t, 1, eng1.callCount()+eng2.callCount())
}

func TestUnknownOutcomeBlocksOnlyItsChatAcrossRestart(t *testing.T) {
	const (
		chatA = int64(9401)
		chatB = int64(9402)
	)
	const (
		uuidA     = "ep-a-fault"
		uuidB     = "ep-b-clean"
		uuidBNext = "ep-b-next"
	)
	dbPath := filepath.Join(t.TempDir(), "isolation.db")
	chatOf := map[string]int64{uuidA: chatA, uuidB: chatB, uuidBNext: chatB}

	repo1 := openRepoAt(t, dbPath)
	eng1 := newFakeEngine(repo1, chatOf)
	svc1, err := NewService(eng1, repo1, testLimits(), fastCfg(2), ServiceOptions{Repo: repo1, Target: testTargetIdentity()})
	require.NoError(t, err)
	t.Cleanup(func() { repo1.Close() })

	putPendingRow(t, repo1, chatA, uuidA, 1, nil)
	putPendingRow(t, repo1, chatB, uuidB, 1, nil)
	eng1.scripts[uuidA] = faultAfterMarker(grapherr.KindTransport)

	require.NoError(t, svc1.Start(t.Context()))
	require.Eventually(t, func() bool {
		row, err := repo1.GetJournalRow(chatA, uuidA)
		return err == nil && row.State == bboltstor.JournalStateNeedsReconciliation && svc1.MutationsBlocked(chatA)
	}, 5*time.Second, 5*time.Millisecond, "chat A's unknown outcome blocks chat A")
	require.Eventually(t, func() bool {
		_, err := repo1.GetJournalRow(chatB, uuidB)
		return err != nil
	}, 5*time.Second, 5*time.Millisecond, "chat B's clean row completed and was cleaned up")
	assert.False(t, svc1.MutationsBlocked(chatB), "chat A's fault never blocks chat B")
	assert.Contains(t, eng1.callUUIDs(), uuidB, "chat B dispatched while chat A was blocked")

	repo2, eng2, svc2 := restartService(t, dbPath, chatOf, repo1, svc1)
	require.NoError(t, svc2.Start(t.Context()))
	assert.True(t, svc2.MutationsBlocked(chatA), "chat A stays blocked after the restart")
	assert.False(t, svc2.MutationsBlocked(chatB), "chat B is unblocked after the restart")
	assert.Zero(t, eng2.callCount(), "the restart dispatches nothing on its own")

	res := svc2.Submit(t.Context(), SubmitRequest{
		ChatID:  chatB,
		UUID:    uuidBNext,
		Name:    "next episode for the clean chat",
		Content: "content of the next episode",
		Actor:   bboltstor.JournalActor{Kind: "character", ID: "1"},
	})
	require.Equal(t, SubmitAccepted, res.Outcome, "chat B still admits work: %v", res.Err)
	require.Eventually(t, func() bool {
		_, err := repo2.GetJournalRow(chatB, uuidBNext)
		return err != nil
	}, 5*time.Second, 5*time.Millisecond, "chat B's newly admitted row dispatches and completes")
	assert.Equal(t, []string{uuidBNext}, eng2.callUUIDs(),
		"exactly the clean chat's new row reached the engine after the restart")
	assert.Zero(t, eng2.entryCount()-1)
}
