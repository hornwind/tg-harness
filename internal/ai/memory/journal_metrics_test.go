package memory

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

func TestJournalSnapshotPersistedStatesAndReliableAges(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	t.Cleanup(repo.Close)
	require.NoError(t, repo.InitJournalBucket(123))
	now := time.Now()
	for i, state := range []string{bboltstor.JournalStatePending, bboltstor.JournalStateInFlight, bboltstor.JournalStateCompletedCleanup, bboltstor.JournalStateFailed, bboltstor.JournalStateNeedsReconciliation} {
		row := scanTestRow(123, fmt.Sprintf("state-%d", i))
		row.State = state
		row.CreatedAt = now.Add(-time.Duration(i+1) * time.Minute)
		if state == bboltstor.JournalStateCompletedCleanup {
			row.MutationStarted = new(true)
		}
		require.NoError(t, repo.PutJournalRow(123, row))
	}
	future := scanTestRow(123, "future")
	future.CreatedAt = now.Add(time.Hour)
	require.NoError(t, repo.PutJournalRow(123, future))
	mismatch := scanTestRow(456, "mismatch")
	require.NoError(t, repo.PutJournalRow(123, mismatch))
	require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
		return tx.Bucket([]byte("123")).Bucket([]byte(bboltstor.JournalBucketName)).Put([]byte("corrupt"), []byte("not json"))
	}))
	snapshot, err := journalSnapshot(repo, 50, now, nil)
	require.NoError(t, err)
	require.Equal(t, 50, snapshot.Capacity)
	require.Equal(t, now, snapshot.Timestamp)
	require.Equal(t, metrics.JournalStateSnapshot{Rows: 2, Ages: 1, Min: 60, Sum: 60, Max: 60}, snapshot.States["pending"])
	require.Equal(t, 1, snapshot.States["in_flight"].Rows, "snapshot must not apply startup recovery dispositions")
	require.Equal(t, metrics.JournalStateSnapshot{Rows: 2}, snapshot.States["unreadable"])
	total := 0
	for _, state := range snapshot.States {
		total += state.Rows
	}
	require.Equal(t, 8, total, "every stored row consumes capacity exactly once")
	stopped := make(chan struct{})
	close(stopped)
	_, err = journalSnapshot(repo, 50, now, stopped)
	require.ErrorIs(t, err, context.Canceled)
}

type snapshotFailureStore struct{ JournalStore }

func TestJournalAdmissionStorageErrors(t *testing.T) {
	for _, tc := range []struct {
		name        string
		err         error
		invalid     bool
		wantErrors  float64
		wantOutcome SubmitOutcome
	}{
		{name: "closed database", err: bbolt.ErrDatabaseNotOpen, wantErrors: 1, wantOutcome: SubmitNotAccepted},
		{name: "read-only database", err: bbolt.ErrDatabaseReadOnly, wantErrors: 1, wantOutcome: SubmitNotAccepted},
		{name: "unknown commit counted once", err: &bboltstor.JournalCommitOutcomeUnknownError{Cause: errors.New("commit failed")}, wantErrors: 1, wantOutcome: SubmitOutcomeUnknown},
		{name: "quota refusal", err: &bboltstor.JournalQuotaFullError{}, wantOutcome: SubmitNotAccepted},
		{name: "blocked refusal", err: &bboltstor.JournalChatBlockedError{}, wantOutcome: SubmitNotAccepted},
		{name: "oversize refusal", err: &bboltstor.JournalEntryTooLargeError{}, wantOutcome: SubmitNotAccepted},
		{name: "duplicate refusal", err: &bboltstor.JournalDuplicateUUIDError{}, wantOutcome: SubmitNotAccepted},
		{name: "validation before repository", err: bbolt.ErrDatabaseNotOpen, invalid: true, wantOutcome: SubmitNotAccepted},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := &fakeJournalStore{admitErr: tc.err}
			submitter := newTestSubmitter(t, store, &recordingNotifier{})
			counter := metrics.GraphMemoryJournalErrorsTotal.WithLabelValues("admit")
			before := testutil.ToFloat64(counter)
			req := submitRequest()
			if tc.invalid {
				req.UUID = ""
			}
			result := submitter.Submit(t.Context(), req)
			require.Equal(t, tc.wantOutcome, result.Outcome)
			require.Equal(t, tc.wantErrors, testutil.ToFloat64(counter)-before)
			if tc.invalid {
				require.Empty(t, store.admitCalls)
			}
		})
	}
}

func (s snapshotFailureStore) ForEachJournalRow(visit func(int64, string, []byte) error) error {
	if err := s.JournalStore.ForEachJournalRow(visit); err != nil {
		return err
	}
	return errors.New("snapshot storage failure")
}

func TestJournalSnapshotFailureRetainsLastSuccessfulData(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	t.Cleanup(repo.Close)
	metrics.PublishJournalSnapshot(nil)
	t.Cleanup(func() { metrics.PublishJournalSnapshot(nil) })
	before, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	for _, family := range before {
		require.NotEqual(t, "graph_memory_journal_rows", family.GetName())
	}
	snapshot, err := journalSnapshot(repo, 20, time.Now(), nil)
	require.NoError(t, err)
	metrics.PublishJournalSnapshot(snapshot)
	failed, err := journalSnapshot(snapshotFailureStore{repo}, 20, time.Now().Add(time.Minute), nil)
	require.Error(t, err)
	require.Nil(t, failed, "partial scans must not produce a publishable snapshot")
}

func TestJournalSnapshotStartsAfterRecoveryAndStopsAtClose(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	t.Cleanup(repo.Close)
	bindTestTarget(t, repo)
	row := scanTestRow(123, "startup-quarantine")
	row.State = bboltstor.JournalStateInFlight
	row.MutationStarted = new(true)
	require.NoError(t, repo.InitJournalBucket(123))
	require.NoError(t, repo.PutJournalRow(123, row))
	engine := newFakeEngine(repo, map[string]int64{})
	svc, err := NewService(engine, repo, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity(), JournalMetrics: true})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, svc.Close()); metrics.PublishJournalSnapshot(nil) })
	counter := metrics.GraphMemoryJournalEventsTotal.WithLabelValues("needs_reconciliation")
	before := testutil.ToFloat64(counter)
	require.NoError(t, svc.Start(context.Background()))
	require.Equal(t, before+1, testutil.ToFloat64(counter))
	require.Eventually(t, func() bool {
		families, gatherErr := prometheus.DefaultGatherer.Gather()
		if gatherErr != nil {
			return false
		}
		for _, f := range families {
			if f.GetName() != "graph_memory_journal_rows" {
				continue
			}
			for _, m := range f.Metric {
				if m.Label[0].GetValue() == "needs_reconciliation" && m.GetGauge().GetValue() == 1 {
					return true
				}
			}
		}
		return false
	}, time.Second, time.Millisecond)
	require.NoError(t, svc.Close())
	svc.life.snapshotWorkers.Wait()
	// An already quarantined startup row is not a new durable transition.
	_, err = RunStartupScan(context.Background(), repo)
	require.NoError(t, err)
	require.Equal(t, before+1, testutil.ToFloat64(counter))
}
