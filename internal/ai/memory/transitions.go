package memory

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// markerFalse reports whether the row explicitly proves no semantic
// mutation: a present pointer to false. Absent (nil) and true are not
// false.
func markerFalse(row bboltstor.JournalRow) bool {
	return row.MutationStarted != nil && !*row.MutationStarted
}

// markerTrue reports whether the row explicitly proves the semantic
// mutation boundary was crossed.
func markerTrue(row bboltstor.JournalRow) bool {
	return row.MutationStarted != nil && *row.MutationStarted
}

// durablePendingHead returns the durable pending row with the lowest
// sequence for one chat, or nil when the chat holds no pending row.
// Journal keys are UUIDs with no sequence index, so the read is a scan of
// the chat's rows, bounded by the per-chat retained-row admission limit;
// the fold keeps only the lowest-sequence pending row regardless of the
// order rows are visited in. Rows in any other state are not pending and
// are skipped: their handling (retention, blocking) belongs to the
// startup scan and the outcome table. A row that fails to decode
// surfaces its typed error — a dispatch decision must never be made from
// a journal that could not be read in full.
func durablePendingHead(store JournalStore, chatID int64) (*bboltstor.JournalRow, error) {
	var head *bboltstor.JournalRow
	err := store.ForEachChatJournalRow(chatID, func(key string, raw []byte) error {
		row, err := bboltstor.DecodeJournalRow(key, raw)
		if err != nil {
			return err
		}
		if row.State != bboltstor.JournalStatePending {
			return nil
		}
		if head == nil || row.Sequence < head.Sequence {
			rowCopy := row
			head = &rowCopy
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf(
			"reading the durable pending rows of chat %d failed: %w; no dispatch decision can be made for this chat until its journal is readable",
			chatID, err)
	}
	return head, nil
}

// errTransitionRefused marks refusals (wrong state, non-false marker
// where false is required, absent marker, decode failure of the stored
// row) so the scheduler can distinguish "this row must block its chat"
// from a transient store failure it may retry reading.
var errTransitionRefused = errors.New("journal transition refused")

// fmtNote builds self-contained transition-error text without the plus
// operator. The cause is wrapped, not flattened, so callers can still
// match errTransitionRefused and the typed decode errors with errors.Is
// and errors.AsType.
func fmtNote(op string, chatID int64, uuid string, err error) error {
	return fmt.Errorf("%s failed for chat %d uuid %q: %w; the row is unchanged, reread it before further action", op, chatID, uuid, err)
}

// refusef formats a mutate-time refusal that rolls the transaction back.
func refusef(reason string, args ...any) error {
	return fmt.Errorf("%w: %s", errTransitionRefused, fmt.Sprintf(reason, args...))
}

// claimInFlight durably marks the row in-flight and records the attempt,
// BEFORE any engine invocation. It refuses anything but a current-version
// pending row with an explicitly false marker: a nil or true marker, an
// unknown state, or a decode failure returns an error and the caller must
// not invoke the engine. A returned error means the transaction rolled
// back, but the caller still treats its own commit outcome as unknown
// until a reread succeeds.
func claimInFlight(store JournalStore, chatID int64, uuid string, now time.Time) error {
	err := store.UpdateJournalRow(chatID, uuid, func(row *bboltstor.JournalRow) error {
		if row.State != bboltstor.JournalStatePending {
			return refusef("row state is %q, want %q; only a pending row can be claimed", row.State, bboltstor.JournalStatePending)
		}
		if row.MutationStarted == nil {
			return refusef("mutation marker is absent; the row is ambiguous and must not be claimed")
		}
		if *row.MutationStarted {
			return refusef("mutation marker is already true; the boundary may have been crossed and the row must be reconciled, never reclaimed")
		}
		row.State = bboltstor.JournalStateInFlight
		row.AttemptCount++
		row.UpdatedAt = now
		return nil
	})
	if err != nil {
		return fmtNote("claiming the journal row in-flight", chatID, uuid, err)
	}
	return nil
}

// mutationMarkerCallback returns the mutation-boundary callback for one
// job. The engine invokes it exactly once, immediately before its first
// semantic write, and an error return aborts that write. It returns nil
// only after the mutation_started=true commit is confirmed:
//   - marker already true -> nil (idempotent; a prior attempt crossed)
//   - marker explicitly false -> commit true, then nil
//   - marker nil or the row unreadable -> error (engine aborts before
//     dispatch; the post-attempt reread decides quarantine)
//   - commit fails or is ambiguous -> error (engine aborts; reread decides)
//
// No path in this package ever writes false over a true marker.
func mutationMarkerCallback(store JournalStore, log *logging.Logger, chatID int64, uuid string) func(ctx context.Context) error {
	return func(ctx context.Context) error {
		now := time.Now().UTC()
		err := store.UpdateJournalRow(chatID, uuid, func(row *bboltstor.JournalRow) error {
			if row.MutationStarted == nil {
				return refusef("mutation marker is absent; the row is ambiguous and must not proceed to a semantic write")
			}
			if *row.MutationStarted {
				return nil
			}
			row.MutationStarted = new(true)
			row.UpdatedAt = now
			return nil
		})
		if err != nil {
			return fmtNote("committing the mutation-started marker", chatID, uuid, err)
		}
		log.WithInt64("chat_id", chatID).
			WithString("uuid", uuid).
			WithString("state", bboltstor.JournalStateInFlight).
			Info("journal mutation marker committed before engine persistence")
		return nil
	}
}

// completeJob commits completed-cleanup after engine success. It requires
// an explicitly true marker: engine success implies the boundary fired,
// so a false or nil marker here is an impossible combination and the
// refusal makes the caller quarantine instead of completing. Re-committing
// an already completed-cleanup row is a no-op so local cleanup retries
// stay safe. The row deletion that follows completion is the caller's
// direct idempotent DeleteJournalRow call, not this function's.
func completeJob(store JournalStore, chatID int64, uuid string, now time.Time) error {
	err := store.UpdateJournalRow(chatID, uuid, func(row *bboltstor.JournalRow) error {
		if !markerTrue(*row) {
			return refusef("mutation marker is %s; completion requires an explicitly true marker", markerState(*row))
		}
		switch row.State {
		case bboltstor.JournalStateInFlight, bboltstor.JournalStateCompletedCleanup:
		default:
			return refusef("row state is %q, want %q or %q", row.State, bboltstor.JournalStateInFlight, bboltstor.JournalStateCompletedCleanup)
		}
		row.State = bboltstor.JournalStateCompletedCleanup
		row.UpdatedAt = now
		return nil
	})
	if err != nil {
		return fmtNote("committing completed-cleanup", chatID, uuid, err)
	}
	return nil
}

// retryJob returns a retryable row to pending with the persisted backoff
// time and the classified, sanitized error. Called only after a fresh
// reread proved the marker explicitly false and the attempt resolved.
// The marker itself is left untouched (false).
func retryJob(store JournalStore, chatID int64, uuid string, kind, sanitizedMsg string, delay time.Duration, now time.Time) error {
	err := store.UpdateJournalRow(chatID, uuid, func(row *bboltstor.JournalRow) error {
		if row.State != bboltstor.JournalStateInFlight {
			return refusef("row state is %q, want %q; only an in-flight row can be requeued for retry", row.State, bboltstor.JournalStateInFlight)
		}
		if !markerFalse(*row) {
			return refusef("mutation marker is %s; a retry requires an explicitly false marker", markerState(*row))
		}
		row.State = bboltstor.JournalStatePending
		row.NextAttemptAt = now.Add(delay)
		row.LastErrorKind = kind
		row.LastErrorMessage = sanitizedMsg
		row.UpdatedAt = now
		return nil
	})
	if err != nil {
		return fmtNote("requeueing the journal row for retry", chatID, uuid, err)
	}
	return nil
}

// failJob records terminal failure with a proven no-mutation outcome. The
// row is retained for diagnostics and quota; a failed row never blocks
// later sequences and its marker is never rewritten.
func failJob(store JournalStore, chatID int64, uuid string, kind, sanitizedMsg string, now time.Time) error {
	err := store.UpdateJournalRow(chatID, uuid, func(row *bboltstor.JournalRow) error {
		if row.State != bboltstor.JournalStateInFlight {
			return refusef("row state is %q, want %q; only an in-flight row can be failed", row.State, bboltstor.JournalStateInFlight)
		}
		if !markerFalse(*row) {
			return refusef("mutation marker is %s; terminal failure requires an explicitly false marker, an ambiguous row must be quarantined", markerState(*row))
		}
		row.State = bboltstor.JournalStateFailed
		row.NextAttemptAt = time.Time{}
		row.LastErrorKind = kind
		row.LastErrorMessage = sanitizedMsg
		row.UpdatedAt = now
		return nil
	})
	if err != nil {
		return fmtNote("recording terminal journal failure", chatID, uuid, err)
	}
	return nil
}

// quarantineJob records needs-reconciliation: a semantic mutation may
// have occurred or the marker/state is unknown. Never downgraded, never
// retried, never deleted; the marker is never rewritten. The caller also
// registers the chat as blocked. Re-quarantining an already
// needs-reconciliation row is a no-op so ambiguous-commit rereads stay
// safe.
func quarantineJob(store JournalStore, chatID int64, uuid string, kind, sanitizedMsg string, now time.Time) error {
	err := store.UpdateJournalRow(chatID, uuid, func(row *bboltstor.JournalRow) error {
		if row.State == bboltstor.JournalStateNeedsReconciliation {
			return nil
		}
		row.State = bboltstor.JournalStateNeedsReconciliation
		row.NextAttemptAt = time.Time{}
		row.LastErrorKind = kind
		row.LastErrorMessage = sanitizedMsg
		row.UpdatedAt = now
		return nil
	})
	if err != nil {
		return fmtNote("quarantining the journal row", chatID, uuid, err)
	}
	return nil
}

// requeueOnShutdown returns an in-flight row to pending after a shutdown
// cancellation with a proven false marker, restoring the attempt count to
// its pre-claim value so the interrupted invocation is not counted.
func requeueOnShutdown(store JournalStore, chatID int64, uuid string, now time.Time) error {
	err := store.UpdateJournalRow(chatID, uuid, func(row *bboltstor.JournalRow) error {
		if row.State != bboltstor.JournalStateInFlight {
			return refusef("row state is %q, want %q; only an in-flight row can be requeued on shutdown", row.State, bboltstor.JournalStateInFlight)
		}
		if !markerFalse(*row) {
			return refusef("mutation marker is %s; a shutdown requeue requires an explicitly false marker, an ambiguous row must be quarantined", markerState(*row))
		}
		row.State = bboltstor.JournalStatePending
		row.AttemptCount--
		row.NextAttemptAt = time.Time{}
		row.UpdatedAt = now
		return nil
	})
	if err != nil {
		return fmtNote("requeueing the in-flight journal row on shutdown", chatID, uuid, err)
	}
	return nil
}

// markerState names the marker's tri-state for refusal messages and logs.
func markerState(row bboltstor.JournalRow) string {
	switch {
	case row.MutationStarted == nil:
		return "absent"
	case *row.MutationStarted:
		return "true"
	default:
		return "false"
	}
}
