package memory

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// decisionCfg uses production-scale backoff values: applyOutcome only
// computes and persists times, it never waits on them.
func decisionCfg() SchedulerConfig {
	return SchedulerConfig{WorkerConcurrency: 2, RetryBase: 30 * time.Second, RetryCap: 10 * time.Minute, MaxAttempts: 5, JobTimeout: 15 * time.Minute}
}

// seedInFlight stores one in-flight row with the given marker and attempt
// count so applyOutcome decides on a controlled reread.
func seedInFlight(t *testing.T, env *schedEnv, chatID int64, uuid string, attempt int, marker *bool) {
	t.Helper()
	putPendingRow(t, env.store, chatID, uuid, 1, func(r *bboltstor.JournalRow) {
		r.State = bboltstor.JournalStateInFlight
		r.AttemptCount = attempt
		r.MutationStarted = marker
	})
}

func TestRetryDecisionTable(t *testing.T) {
	transportErr := grapherr.NewTransportError("add-episode", errors.New("connection reset"))

	newEnv := func(t *testing.T) (*schedEnv, int64) {
		env := newSchedEnv(t, decisionCfg(), nil)
		return env, int64(300)
	}
	apply := func(env *schedEnv, chat int64, uuid string, engineErr error, now time.Time) {
		row := env.row(chat, uuid)
		env.sched.applyOutcome(chat, jobRef{UUID: uuid, Sequence: row.Sequence}, engineErr, row, nil, now)
	}

	t.Run("validation_terminal", func(t *testing.T) {
		env, chat := newEnv(t)
		seedInFlight(t, env, chat, "ep-v", 1, new(false))
		apply(env, chat, "ep-v", grapherr.NewValidationError("add-episode", "empty content"), fixedNow)
		row := env.row(chat, "ep-v")
		assert.Equal(t, bboltstor.JournalStateFailed, row.State)
		assert.Equal(t, "validation", row.LastErrorKind)
		assert.True(t, markerFalse(row))
	})

	retryKinds := map[string]error{
		"readiness_backoff": grapherr.NewReadinessError("add-episode", "index missing", nil),
		"transport_backoff": transportErr,
		"query_backoff":     errors.New("unclassified engine failure"),
	}
	for name, engineErr := range retryKinds {
		t.Run(name, func(t *testing.T) {
			env, chat := newEnv(t)
			seedInFlight(t, env, chat, "ep-r", 1, new(false))
			apply(env, chat, "ep-r", engineErr, fixedNow)
			row := env.row(chat, "ep-r")
			assert.Equal(t, bboltstor.JournalStatePending, row.State)
			assert.Equal(t, fixedNow.Add(30*time.Second), row.NextAttemptAt, "first failed attempt backs off one base")
			assert.True(t, markerFalse(row))
			assert.NotEmpty(t, row.LastErrorMessage)

			// The exponential ladder persists per attempt count.
			seedInFlight(t, env, chat, "ep-r2", 2, new(false))
			apply(env, chat, "ep-r2", transportErr, fixedNow)
			assert.Equal(t, fixedNow.Add(60*time.Second), env.row(chat, "ep-r2").NextAttemptAt)
			seedInFlight(t, env, chat, "ep-r3", 3, new(false))
			apply(env, chat, "ep-r3", transportErr, fixedNow)
			assert.Equal(t, fixedNow.Add(120*time.Second), env.row(chat, "ep-r3").NextAttemptAt)
		})
	}

	t.Run("shutdown_cancel_requeues_without_counting", func(t *testing.T) {
		env, chat := newEnv(t)
		seedInFlight(t, env, chat, "ep-s", 3, new(false))
		env.sched.shutdownCancel()
		apply(env, chat, "ep-s", grapherr.NewCancelledError("add-episode", context.Canceled), fixedNow)
		row := env.row(chat, "ep-s")
		assert.Equal(t, bboltstor.JournalStatePending, row.State)
		assert.Equal(t, 2, row.AttemptCount, "the attempt count is restored to its pre-claim value")
		assert.True(t, row.NextAttemptAt.IsZero())
	})

	t.Run("nonshutdown_cancel_terminal", func(t *testing.T) {
		env, chat := newEnv(t)
		seedInFlight(t, env, chat, "ep-c", 1, new(false))
		apply(env, chat, "ep-c", grapherr.NewCancelledError("add-episode", context.Canceled), fixedNow)
		row := env.row(chat, "ep-c")
		assert.Equal(t, bboltstor.JournalStateFailed, row.State)
		assert.Equal(t, "canceled", row.LastErrorKind)
	})

	t.Run("shutdown_deadline_is_not_shutdown", func(t *testing.T) {
		env, chat := newEnv(t)
		seedInFlight(t, env, chat, "ep-d", 1, new(false))
		env.sched.shutdownCancel()
		// The job deadline expired; the shutdown context carries no
		// deadline, so this is a terminal outcome, not a requeue.
		apply(env, chat, "ep-d", grapherr.NewCancelledError("add-episode", context.DeadlineExceeded), fixedNow)
		assert.Equal(t, bboltstor.JournalStateFailed, env.row(chat, "ep-d").State)
	})

	for _, kind := range []struct {
		name string
		err  error
	}{{"validation", grapherr.NewValidationError("add-episode", "x")}, {"transport", transportErr}} {
		t.Run(fmt.Sprintf("true_marker_quarantines_%s", kind.name), func(t *testing.T) {
			env, chat := newEnv(t)
			seedInFlight(t, env, chat, "ep-t", 1, new(true))
			env.sched.shutdownCancel() // even an active shutdown must not downgrade marker precedence
			apply(env, chat, "ep-t", kind.err, fixedNow)
			row := env.row(chat, "ep-t")
			assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, row.State)
			assert.True(t, markerTrue(row), "the true marker is preserved")
			assert.True(t, env.sched.MutationsBlocked(chat))
		})
	}

	t.Run("nil_marker_quarantines", func(t *testing.T) {
		env, chat := newEnv(t)
		env.addRow(chat, "ep-nil", 1, nil)
		nilRow := env.row(chat, "ep-nil")
		raw := rawRowWithoutMarker(t, mutateRow(nilRow, func(r *bboltstor.JournalRow) {
			r.State = bboltstor.JournalStateInFlight
		}))
		writeRawJournalRow(t, env.repo, chat, "ep-nil", raw)
		require.Nil(t, env.row(chat, "ep-nil").MutationStarted)

		env.sched.applyOutcome(chat, jobRef{UUID: "ep-nil", Sequence: 1}, transportErr, env.row(chat, "ep-nil"), nil, fixedNow)
		// The codec refuses to re-encode a marker-less row, so the
		// durable quarantine write rolls back; the chat still blocks
		// locally and the ambiguous row is preserved byte-for-byte.
		assert.True(t, env.sched.MutationsBlocked(chat), "an absent marker must block the chat regardless of kind")
		assert.Equal(t, bboltstor.JournalStateInFlight, env.row(chat, "ep-nil").State)
		assert.Equal(t, raw, readScanRaw(t, env.repo, chat, "ep-nil"))
	})

	t.Run("exhaustion_fails_only_false_marker", func(t *testing.T) {
		env, chat := newEnv(t)
		seedInFlight(t, env, chat, "ep-x1", 5, new(false))
		apply(env, chat, "ep-x1", transportErr, fixedNow)
		assert.Equal(t, bboltstor.JournalStateFailed, env.row(chat, "ep-x1").State)

		seedInFlight(t, env, chat, "ep-x2", 5, new(true))
		apply(env, chat, "ep-x2", transportErr, fixedNow)
		assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, env.row(chat, "ep-x2").State)
	})

	t.Run("hook_failure_reread_resolves", func(t *testing.T) {
		env, chat := newEnv(t)
		seedInFlight(t, env, chat, "ep-h", 1, new(false))
		// The gate relays the callback's own error verbatim; the reread
		// proves the marker still false, so the row requeues as a
		// retryable infrastructure failure (default Query kind).
		apply(env, chat, "ep-h", errors.New("committing the mutation-started marker failed for chat 300"), fixedNow)
		row := env.row(chat, "ep-h")
		assert.Equal(t, bboltstor.JournalStatePending, row.State)
		assert.Equal(t, "query", row.LastErrorKind)
		assert.Equal(t, fixedNow.Add(30*time.Second), row.NextAttemptAt)
		assert.True(t, markerFalse(row))
	})

	t.Run("success_without_true_marker_quarantines", func(t *testing.T) {
		env, chat := newEnv(t)
		seedInFlight(t, env, chat, "ep-u", 1, new(false))
		apply(env, chat, "ep-u", nil, fixedNow)
		assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, env.row(chat, "ep-u").State)
		assert.True(t, env.sched.MutationsBlocked(chat))
	})

	t.Run("success_with_true_marker_completes_and_deletes", func(t *testing.T) {
		env, chat := newEnv(t)
		seedInFlight(t, env, chat, "ep-ok", 1, new(true))
		apply(env, chat, "ep-ok", nil, fixedNow)
		_, err := env.store.GetJournalRow(chat, "ep-ok")
		require.Error(t, err, "completion deletes the row")
	})
}

func TestErrorKindDefaultIsQuery(t *testing.T) {
	assert.Equal(t, grapherr.KindQuery, errorKind(errors.New("plain failure")))
	assert.Equal(t, grapherr.KindQuery, errorKind(fmt.Errorf("wrapped: %w", errors.New("x"))))
	assert.NotEqual(t, grapherr.KindValidation, errorKind(errors.New("plain failure")))
	assert.Equal(t, grapherr.KindValidation, errorKind(grapherr.NewValidationError("op", "detail")))
	assert.Equal(t, grapherr.KindTransport, errorKind(fmt.Errorf("outer: %w", grapherr.NewTransportError("op", nil))))
}

func TestRetryDelayBounds(t *testing.T) {
	const base = 30 * time.Second
	const cap = 10 * time.Minute
	want := []time.Duration{30 * time.Second, 60 * time.Second, 120 * time.Second, 240 * time.Second, 480 * time.Second, 600 * time.Second}
	for attempts, expected := range want {
		assert.Equal(t, expected, retryDelay(base, cap, attempts+1), "attempt %d", attempts+1)
	}
	assert.Equal(t, cap, retryDelay(base, cap, 100), "huge attempt counts clamp to the cap without overflow")
	assert.Equal(t, base, retryDelay(base, cap, 1))
	assert.Equal(t, base, retryDelay(base, cap, 0), "a nonpositive attempt count is treated as the first")
}
