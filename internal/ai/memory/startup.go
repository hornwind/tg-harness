package memory

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// startupCleanupDeleteAttempts bounds the bookkeeping-only retry of a
// completed-cleanup deletion. Retries are immediate: the store is an
// embedded local database, so a short sleep buys nothing; after the final
// attempt the row stays retained and the next startup retries (deletion
// is idempotent).
const startupCleanupDeleteAttempts = 3

// startupDiagnosticUUIDCap bounds how many UUIDs per category appear in
// the startup summary log; counts are always complete, lists are capped.
const startupDiagnosticUUIDCap = 20

// StartupAction is the disposition the startup matrix assigns to one row.
type StartupAction int

const (
	// StartupActionPending: schedule input for the FIFO scheduler.
	StartupActionPending StartupAction = iota
	// StartupActionDeleteCompletedCleanup: engine work is definitively
	// finished; delete the row locally and never touch the engine.
	StartupActionDeleteCompletedCleanup
	// StartupActionRetainFailed: terminal no-mutation failure; retained
	// for diagnostics and quota, does not block later sequences.
	StartupActionRetainFailed
	// StartupActionRetainReconciliation: quarantine; retained and blocks
	// its chat. Never downgraded by the scan.
	StartupActionRetainReconciliation
	// StartupActionCorruptBlocked: undecodable, unknown-version, or
	// impossible-combination row; raw bytes preserved in place, blocks
	// its chat, counts against both admission limits.
	StartupActionCorruptBlocked
	// StartupActionGroupMismatchBlocked: decoded row whose canonical
	// group does not equal its outer chat bucket; preserved, blocks its
	// chat only.
	StartupActionGroupMismatchBlocked
)

// StartupRowDecision is one row's classification plus the bounded
// identifiers operators need. Reason is self-contained plain language and
// never contains episode content.
type StartupRowDecision struct {
	ChatID int64
	Key    string
	Action StartupAction
	Row    *bboltstor.JournalRow // nil for corrupt and mismatch records
	Reason string
}

// StartupDiagnostic is the bounded identifier set for a retained or
// quarantined row: chat, UUID/key, sequence if readable, state/version if
// readable, and the reason. Never episode content.
type StartupDiagnostic struct {
	ChatID   int64
	Key      string
	Sequence *uint64
	State    string
	Version  *int
	Reason   string
}

// StartupChatSummary aggregates one chat's scan outcome. PendingRows is
// empty when Blocked is true: a blocked chat is never given scheduling
// input, so later sequences cannot overtake the blocking row.
type StartupChatSummary struct {
	ChatID           int64
	Blocked          bool
	BlockedReasons   []string
	PendingRows      []bboltstor.JournalRow // sorted by Sequence ascending
	RetainedCount    int                    // post-cleanup retained rows (admission headroom)
	Failed           []StartupDiagnostic
	Quarantined      []StartupDiagnostic // needs-reconciliation, corrupt, group-mismatch
	CompletedCleanup []StartupDiagnostic // rows found for local deletion
}

// StartupResult is the whole-database outcome handed to the scheduler
// (PendingRows per chat), the runtime gates (BlockedChatIDs), and
// admission (GlobalRetainedCount as the post-cleanup starting headroom).
type StartupResult struct {
	Chats                   map[int64]*StartupChatSummary
	BlockedChatIDs          []int64 // sorted ascending
	GlobalRetainedCount     int     // sum of per-chat RetainedCount
	DeletedCompletedCleanup int
	CleanupFailures         []StartupDiagnostic
}

// ClassifyStartupRecord applies the startup validation matrix to one
// scanned record. It is pure: no store access, no writes, no logging, no
// clock. Unknown versions, missing markers, and impossible state/marker
// combinations are corrupt-blocked; needs-reconciliation is never
// downgraded; only an explicit false marker on pending/failed/in-flight,
// or an explicit true marker on completed-cleanup, gets a non-blocking
// action.
func ClassifyStartupRecord(chatID int64, rec ScanRecord) StartupRowDecision {
	decision := StartupRowDecision{ChatID: chatID, Key: rec.Key}
	switch rec.Kind {
	case ScanCorrupt:
		decision.Action = StartupActionCorruptBlocked
		decision.Reason = corruptStartupReason(rec.Err)
		return decision
	case ScanGroupMismatch:
		group := ""
		if rec.Row != nil {
			group = rec.Row.Group
		}
		decision.Action = StartupActionGroupMismatchBlocked
		decision.Reason = fmt.Sprintf(
			"row group %q does not match its outer chat bucket %d; the placement is wrong, so the row is preserved in place and the chat is blocked until an operator reconciles it",
			group, chatID)
		return decision
	}
	if rec.Row == nil {
		decision.Action = StartupActionCorruptBlocked
		decision.Reason = "decoded scan record carried no row; it is treated as unreadable, preserved, and blocking"
		return decision
	}
	decision.Row = rec.Row
	row := *rec.Row
	// Defense in depth: decode already refuses unknown versions, so a
	// mismatching value cannot arrive through ScanJournal. Do not trust it
	// anyway.
	if row.Version != bboltstor.JournalEntryVersion {
		decision.Action = StartupActionCorruptBlocked
		decision.Reason = fmt.Sprintf(
			"row carries schema version %d while this build supports %d; it is preserved in place and blocks the chat",
			row.Version, bboltstor.JournalEntryVersion)
		return decision
	}
	marker := markerState(row)
	switch row.State {
	case bboltstor.JournalStatePending, bboltstor.JournalStateFailed:
		if markerFalse(row) {
			if row.State == bboltstor.JournalStatePending {
				decision.Action = StartupActionPending
				decision.Reason = fmt.Sprintf(
					"row state %q with an explicitly false mutation marker is scheduling input for the FIFO worker",
					row.State)
			} else {
				decision.Action = StartupActionRetainFailed
				decision.Reason = fmt.Sprintf(
					"row state %q with an explicitly false mutation marker is a terminal no-mutation failure; it is retained for diagnostics and quota and does not block later sequences",
					row.State)
			}
			return decision
		}
		decision.Action = StartupActionCorruptBlocked
		decision.Reason = fmt.Sprintf(
			"row state %q requires an explicitly false mutation marker but carries %s; this is an impossible combination, so the row is preserved as raw data and blocks the chat",
			row.State, marker)
	case bboltstor.JournalStateInFlight:
		if markerFalse(row) {
			decision.Action = StartupActionPending
			decision.Reason = fmt.Sprintf(
				"row state %q with an explicitly false mutation marker becomes pending at startup: the restart resolved any in-flight attempt, and a prior attempt that crossed the mutation boundary would have left the marker true",
				row.State)
			return decision
		}
		decision.Action = StartupActionRetainReconciliation
		decision.Reason = fmt.Sprintf(
			"row state %q with mutation marker %s is quarantined: the marker cannot prove no semantic write before the restart, so the row is retained and the chat is blocked pending manual reconciliation",
			row.State, marker)
	case bboltstor.JournalStateCompletedCleanup:
		if markerTrue(row) {
			decision.Action = StartupActionDeleteCompletedCleanup
			decision.Reason = fmt.Sprintf(
				"row state %q with an explicitly true mutation marker records confirmed engine success; the row is deleted locally and never re-submitted to the engine",
				row.State)
			return decision
		}
		decision.Action = StartupActionCorruptBlocked
		decision.Reason = fmt.Sprintf(
			"row state %q requires an explicitly true mutation marker but carries %s; engine success cannot have left this combination, so the row is preserved as raw data and blocks the chat",
			row.State, marker)
	case bboltstor.JournalStateNeedsReconciliation:
		decision.Action = StartupActionRetainReconciliation
		decision.Reason = fmt.Sprintf(
			"row state %q with mutation marker %s is never downgraded by the startup scan; the row is retained and the chat is blocked pending manual reconciliation",
			row.State, marker)
	default:
		decision.Action = StartupActionCorruptBlocked
		decision.Reason = fmt.Sprintf(
			"row state %q is not one of the journal state constants; the row is preserved as raw data and blocks the chat",
			row.State)
	}
	return decision
}

// corruptStartupReason renders the bounded cause of an undecodable row
// from the typed decode errors: the observed version when readable, or
// the structural reason with its best-effort partials. Never row content.
func corruptStartupReason(err error) string {
	if versionErr, ok := errors.AsType[*bboltstor.UnknownJournalRowVersionError](err); ok {
		return fmt.Sprintf(
			"row has schema version %d while this build supports %d; it is preserved in place and blocks the chat until an operator reconciles it",
			versionErr.Version, bboltstor.JournalEntryVersion)
	}
	if corruptErr, ok := errors.AsType[*bboltstor.CorruptJournalRowError](err); ok {
		return fmt.Sprintf(
			"row is structurally corrupt (%s) with version %s and sequence %s; it is preserved in place and blocks the chat until an operator reconciles it",
			corruptErr.Reason, startupPartial(corruptErr.Version), startupPartial(corruptErr.Sequence))
	}
	if err == nil {
		return "row could not be decoded and no cause was reported; it is preserved in place and blocks the chat"
	}
	return fmt.Sprintf("row could not be decoded (%s); it is preserved in place and blocks the chat", err)
}

// startupPartial renders one best-effort diagnostic pointer for a reason
// string: the value when readable, "unreadable" when nil.
func startupPartial[T any](v *T) string {
	if v == nil {
		return "unreadable"
	}
	return fmt.Sprintf("%v", *v)
}

// diagnosticFromDecision extracts the bounded identifier set from one
// decision: sequence and version pointers for decoded rows (copies, not
// aliases into the scan record), best-effort pointers pulled from the
// typed corrupt errors otherwise.
func diagnosticFromDecision(d StartupRowDecision, rec ScanRecord) StartupDiagnostic {
	diag := StartupDiagnostic{ChatID: d.ChatID, Key: d.Key, Reason: d.Reason}
	if rec.Row != nil {
		sequence, version := rec.Row.Sequence, rec.Row.Version
		diag.Sequence, diag.Version, diag.State = &sequence, &version, rec.Row.State
		return diag
	}
	if versionErr, ok := errors.AsType[*bboltstor.UnknownJournalRowVersionError](rec.Err); ok {
		version := versionErr.Version
		diag.Version = &version
		return diag
	}
	if corruptErr, ok := errors.AsType[*bboltstor.CorruptJournalRowError](rec.Err); ok {
		if corruptErr.Version != nil {
			version := *corruptErr.Version
			diag.Version = &version
		}
		if corruptErr.Sequence != nil {
			sequence := *corruptErr.Sequence
			diag.Sequence = &sequence
		}
	}
	return diag
}

// startupChatAccumulator folds one chat's decisions while the scan
// streams; its contents publish as the StartupChatSummary once the stream
// closes and cleanup deletions settle.
type startupChatAccumulator struct {
	summary         StartupChatSummary
	pending         []bboltstor.JournalRow
	blockingReasons []string
}

// RunStartupScan streams the whole journal through the discovery reader,
// classifies every record, aggregates per chat, then deletes
// completed-cleanup rows locally with a bounded bookkeeping-only retry.
// It performs no engine or LLM calls, no graph mutations, no state
// rewrites other than the completed-cleanup deletions, and starts no
// goroutines. The returned result is the scheduler/gate/admission input;
// dispatching pending work is the live service's job after startup.
// Cancellation between deletions aborts the cleanup loop and is reported
// as cleanup failures for the rows not yet deleted; the classification
// result is never discarded.
func RunStartupScan(ctx context.Context, store JournalStore) (*StartupResult, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	result := &StartupResult{Chats: make(map[int64]*StartupChatSummary)}
	accs := make(map[int64]*startupChatAccumulator)
	var quarantinedKeys, corruptKeys []string

	err := ScanJournal(store, func(rec ScanRecord) error {
		decision := ClassifyStartupRecord(rec.ChatID, rec)
		acc := accs[rec.ChatID]
		if acc == nil {
			acc = &startupChatAccumulator{summary: StartupChatSummary{ChatID: rec.ChatID}}
			accs[rec.ChatID] = acc
		}
		switch decision.Action {
		case StartupActionPending:
			acc.pending = append(acc.pending, *decision.Row)
		case StartupActionRetainFailed:
			acc.summary.Failed = append(acc.summary.Failed, diagnosticFromDecision(decision, rec))
		case StartupActionDeleteCompletedCleanup:
			acc.summary.CompletedCleanup = append(acc.summary.CompletedCleanup, diagnosticFromDecision(decision, rec))
		case StartupActionRetainReconciliation, StartupActionGroupMismatchBlocked:
			acc.summary.Quarantined = append(acc.summary.Quarantined, diagnosticFromDecision(decision, rec))
			acc.blockingReasons = append(acc.blockingReasons, decision.Reason)
			quarantinedKeys = append(quarantinedKeys, decision.Key)
		case StartupActionCorruptBlocked:
			acc.summary.Quarantined = append(acc.summary.Quarantined, diagnosticFromDecision(decision, rec))
			acc.blockingReasons = append(acc.blockingReasons, decision.Reason)
			quarantinedKeys = append(quarantinedKeys, decision.Key)
			corruptKeys = append(corruptKeys, decision.Key)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}

	for _, chatID := range slices.Sorted(maps.Keys(accs)) {
		acc := accs[chatID]
		summary := &acc.summary
		// Bucket iteration order is UUID order; scheduling order is the
		// durable sequence.
		slices.SortFunc(acc.pending, func(a, b bboltstor.JournalRow) int {
			return cmp.Compare(a.Sequence, b.Sequence)
		})
		if len(acc.blockingReasons) > 0 {
			summary.Blocked = true
			summary.BlockedReasons = acc.blockingReasons
		} else {
			summary.PendingRows = acc.pending
		}
		// The deletion is local bookkeeping for finished engine work and
		// runs for blocked chats too; the blocking row is a different key.
		deleted := deleteCompletedCleanup(ctx, store, chatID, summary.CompletedCleanup, result)
		// Blocked chats keep their pending-classified rows on disk: the
		// suppression is scheduling-only, so they count as retained either
		// way, as do cleanup rows that could not be deleted.
		summary.RetainedCount = len(summary.Failed) + len(summary.Quarantined) + len(acc.pending) + len(summary.CompletedCleanup) - deleted
		result.Chats[chatID] = summary
		result.GlobalRetainedCount += summary.RetainedCount
		if summary.Blocked {
			result.BlockedChatIDs = append(result.BlockedChatIDs, chatID)
		}
	}

	logStartupSummary(result, quarantinedKeys, corruptKeys)
	return result, nil
}

// deleteCompletedCleanup deletes one chat's completed-cleanup rows with a
// bounded immediate-retry loop. Every attempt is local bookkeeping only:
// a row whose engine work finished is never re-submitted to the engine,
// and after a final failed attempt the row stays retained (counting
// against limits) and is reported in CleanupFailures. Cancellation
// between attempts stops the loop for the remaining rows of that chat.
// It returns how many rows of this chat were deleted.
func deleteCompletedCleanup(ctx context.Context, store JournalStore, chatID int64, diags []StartupDiagnostic, result *StartupResult) int {
	deleted := 0
	for _, diag := range diags {
		err := deleteRowWithBoundedRetry(ctx, store, chatID, diag.Key)
		switch {
		case err == nil:
			deleted++
			result.DeletedCompletedCleanup++
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			result.CleanupFailures = append(result.CleanupFailures, cleanupFailureDiag(diag,
				fmt.Sprintf("not deleted: the startup context ended before its deletion (%s)", err)))
		default:
			result.CleanupFailures = append(result.CleanupFailures, cleanupFailureDiag(diag,
				fmt.Sprintf("not deleted: %d local delete attempts failed (%s); the row stays retained and the next startup retries",
					startupCleanupDeleteAttempts, err)))
		}
	}
	return deleted
}

// deleteRowWithBoundedRetry attempts one local row deletion up to the
// configured bound, checking the startup context before every attempt.
func deleteRowWithBoundedRetry(ctx context.Context, store JournalStore, chatID int64, key string) error {
	var err error
	for range startupCleanupDeleteAttempts {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		if err = store.DeleteJournalRow(chatID, key); err == nil {
			return nil
		}
	}
	return err
}

// cleanupFailureDiag appends the disposal outcome to the
// found-for-deletion reason so a cleanup failure is actionable on its own.
func cleanupFailureDiag(diag StartupDiagnostic, outcome string) StartupDiagnostic {
	diag.Reason = fmt.Sprintf("%s; %s", diag.Reason, outcome)
	return diag
}

// cappedUUIDList returns at most limit keys. Counts stay exact in the
// summary's count fields, so the bounded list never hides the total.
func cappedUUIDList(keys []string, limit int) []string {
	return slices.Clone(keys[:min(len(keys), limit)])
}

// joinCappedUUIDs renders one bounded identifier list for the summary log.
func joinCappedUUIDs(keys []string) string {
	return strings.Join(cappedUUIDList(keys, startupDiagnosticUUIDCap), ", ")
}

// logStartupSummary emits the one-line bounded startup diagnostic: chat,
// pending, deleted, retained, blocked, corrupt, and cleanup-failure counts
// with capped UUID lists for quarantined and corrupt rows. Never episode
// content, credentials, or raw arguments.
func logStartupSummary(result *StartupResult, quarantinedKeys, corruptKeys []string) {
	pendingRows, retainedFailed := 0, 0
	for _, chat := range result.Chats {
		pendingRows += len(chat.PendingRows)
		retainedFailed += len(chat.Failed)
	}
	failureKeys := make([]string, 0, len(result.CleanupFailures))
	for _, diag := range result.CleanupFailures {
		failureKeys = append(failureKeys, diag.Key)
	}
	logging.GetLogger().
		WithString("component", "memory-startup").
		WithInt("chats_scanned", len(result.Chats)).
		WithInt("pending_rows", pendingRows).
		WithInt("deleted_completed_cleanup", result.DeletedCompletedCleanup).
		WithInt("retained_failed", retainedFailed).
		WithInt("blocked_chats", len(result.BlockedChatIDs)).
		WithInt("quarantined_rows", len(quarantinedKeys)).
		WithString("quarantined_uuids", joinCappedUUIDs(quarantinedKeys)).
		WithInt("corrupt_rows", len(corruptKeys)).
		WithString("corrupt_uuids", joinCappedUUIDs(corruptKeys)).
		WithInt("cleanup_failures", len(result.CleanupFailures)).
		WithString("cleanup_failure_uuids", joinCappedUUIDs(failureKeys)).
		Info("journal startup scan complete")
}
