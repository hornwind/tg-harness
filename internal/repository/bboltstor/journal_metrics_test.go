package bboltstor

import (
	"errors"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
)

func residenceCount(t *testing.T) uint64 {
	t.Helper()
	var m dto.Metric
	require.NoError(t, metrics.GraphMemoryJournalResidenceSeconds.Write(&m))
	return m.GetHistogram().GetSampleCount()
}

func TestJournalResidenceCountsPhysicalDeletionOnce(t *testing.T) {
	repo := openJournalTestRepo(t)
	require.NoError(t, repo.InitJournalBucket(123))
	before := residenceCount(t)
	require.NoError(t, repo.DeleteJournalRow(123, "absent"))
	require.Equal(t, before, residenceCount(t))
	row := testRow("deleted")
	row.CreatedAt = time.Now().Add(-time.Minute)
	require.NoError(t, repo.PutJournalRow(123, row))
	require.NoError(t, repo.DeleteJournalRow(123, row.UUID))
	require.Equal(t, before+1, residenceCount(t))
	require.NoError(t, repo.DeleteJournalRow(123, row.UUID))
	require.Equal(t, before+1, residenceCount(t))
	row.UUID = "future"
	row.CreatedAt = time.Now().Add(time.Hour)
	require.NoError(t, repo.PutJournalRow(123, row))
	require.NoError(t, repo.DeleteJournalRow(123, row.UUID))
	require.Equal(t, before+1, residenceCount(t), "future timestamps must not produce ages")
}

func TestJournalEventsOnlyAfterCommittedStateChange(t *testing.T) {
	for _, tc := range []struct{ state, event string }{
		{JournalStateCompletedCleanup, "completed_cleanup"},
		{JournalStateFailed, "failed"},
		{JournalStateNeedsReconciliation, "needs_reconciliation"},
		{JournalStatePending, "retry_scheduled"},
	} {
		t.Run(tc.event, func(t *testing.T) {
			repo := openJournalTestRepo(t)
			require.NoError(t, repo.InitJournalBucket(123))
			row := testRow("transition")
			row.State = JournalStateInFlight
			require.NoError(t, repo.PutJournalRow(123, row))
			counter := metrics.GraphMemoryJournalEventsTotal.WithLabelValues(tc.event)
			before := testutil.ToFloat64(counter)
			mutate := func(row *JournalRow) error {
				row.State = tc.state
				if tc.state == JournalStateCompletedCleanup {
					row.MutationStarted = new(true)
				}
				if tc.state == JournalStatePending {
					row.NextAttemptAt = time.Now().Add(time.Minute)
				}
				return nil
			}
			require.Error(t, repo.UpdateJournalRow(123, row.UUID, func(row *JournalRow) error {
				_ = mutate(row)
				return errors.New("rollback")
			}))
			require.Equal(t, before, testutil.ToFloat64(counter))
			require.NoError(t, repo.UpdateJournalRow(123, row.UUID, mutate))
			require.Equal(t, before+1, testutil.ToFloat64(counter))
			require.NoError(t, repo.UpdateJournalRow(123, row.UUID, mutate))
			require.Equal(t, before+1, testutil.ToFloat64(counter), "same-state updates are not transition events")
		})
	}
}
