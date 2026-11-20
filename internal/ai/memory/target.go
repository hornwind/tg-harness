package memory

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// bindingLogComponent names the log component of every binding decision.
const bindingLogComponent = "memory-binding"

// TargetIdentity is the storage destination of this service instance:
// the resolved provider, the credential-free canonical endpoint, the
// resolved database or graph namespace, and the versioned group-routing
// scheme. It is the composition root's target identity copied field by
// field; this package never imports the composition root. It carries no
// secrets, so rotating credentials is not a change of identity.
type TargetIdentity struct {
	Provider string
	Endpoint string
	Database string
	Routing  string
}

// bindOrVerifyTarget enforces the durable binding before any journal
// work can run. It is the single authoritative comparison of the
// service's lifetime and runs at service construction, which precedes
// recovery, adoption, admission and dispatch:
//
//   - absent record: a namespace holding no unresolved rows (empty, or
//     only terminal failed/completed-cleanup rows) binds automatically
//     with one durable write; anything else requires explicit operator
//     reconciliation and blocks construction.
//   - unreadable record: blocks; an unreadable binding proves nothing.
//   - record equal on version and every identity field: proceeds with
//     the record untouched.
//   - record differing on any field: blocks naming both identities,
//     including replay of jobs whose mutation marker is false; only an
//     explicit operator cutover changes the destination.
//
// Admission and dispatch do not re-read the binding: a service value
// exists only past this gate, journal admission writes only the local
// journal store and touches no graph destination, and dispatch requires
// the scheduler, which launches only after Start re-verified the
// binding against the record bound here.
func bindOrVerifyTarget(store JournalStore, id TargetIdentity, now time.Time) (bboltstor.JournalTargetRecord, error) {
	log := logging.GetLogger().
		WithString("component", bindingLogComponent).
		WithString("provider", id.Provider).
		WithString("endpoint", logEndpoint(id.Endpoint)).
		WithString("database", id.Database).
		WithString("routing", id.Routing)

	stored, err := store.GetJournalTarget()
	switch {
	case err == nil:
		if targetsMatch(stored, id) {
			log.WithString("outcome", "matched").
				Info("journal namespace is already bound to the configured storage target; the stored record is left untouched")
			return stored, nil
		}
		log.WithString("outcome", "mismatch").
			WithString("stored_provider", stored.Provider).
			WithString("stored_endpoint", logEndpoint(stored.Endpoint)).
			WithString("stored_database", stored.Database).
			WithString("stored_routing", stored.Routing).
			Error("journal work is blocked: the configured storage target differs from the durable binding of this journal namespace")
		return bboltstor.JournalTargetRecord{}, targetMismatchError(stored, id)

	case errors.Is(err, bboltstor.ErrJournalTargetNotBound):
		drained, unresolved, scanErr := namespaceSafelyDrained(store)
		if scanErr != nil {
			log.WithString("outcome", "drain-scan-failed").WithError(scanErr).
				Error("journal work is blocked: an unbound namespace cannot be proven drained, so no binding is written")
			return bboltstor.JournalTargetRecord{}, fmt.Errorf(
				"this journal namespace has no durable storage target binding and its retained rows could not be read, so an automatic binding is refused: %w; no binding was written and no journal work may run until the journal is readable again",
				scanErr)
		}
		if !drained {
			log.WithString("outcome", "legacy-unresolved").
				WithInt("unresolved_rows", unresolved).
				Error("journal work is blocked: an unbound namespace retains replayable or unresolved rows, so an automatic binding would guess their intended destination")
			return bboltstor.JournalTargetRecord{}, fmt.Errorf(
				"this journal namespace has no durable storage target binding and retains %d row(s) that are replayable or unresolved (pending, in-flight, awaiting reconciliation, unreadable, or stored under the wrong chat); journal work is blocked because an absent binding cannot prove which destination that work was written for. The configured target is %s. An operator must reconcile or archive those rows against the destination they were originally sent to; once no such row remains, the next start binds the namespace to the then-current target automatically",
				unresolved, describeTargetIdentity(id))
		}
		boundAt := now.UTC()
		record := bboltstor.JournalTargetRecord{
			Version:   bboltstor.JournalTargetEntryVersion,
			Provider:  id.Provider,
			Endpoint:  id.Endpoint,
			Database:  id.Database,
			Routing:   id.Routing,
			CreatedAt: boundAt,
			UpdatedAt: boundAt,
		}
		if writeErr := store.PutJournalTarget(record); writeErr != nil {
			log.WithString("outcome", "bind-write-failed").WithError(writeErr).
				Error("journal work is blocked: the automatic binding of the drained namespace could not be committed")
			return bboltstor.JournalTargetRecord{}, fmt.Errorf(
				"binding this journal namespace to storage provider %q at endpoint %q failed: %w; journal work must not run until the binding is durable, so start the service again once the journal is writable",
				id.Provider, logEndpoint(id.Endpoint), writeErr)
		}
		log.WithString("outcome", "bound").
			Info("journal namespace holds no unresolved rows and is now durably bound to the configured storage target")
		return record, nil

	default:
		log.WithString("outcome", "unreadable").WithError(err).
			Error("journal work is blocked: the durable storage target binding cannot be read")
		return bboltstor.JournalTargetRecord{}, fmt.Errorf(
			"the durable storage target binding of this journal namespace could not be read: %w; journal work is blocked because a binding that cannot be read cannot prove a match, and it is never treated as an absent binding",
			err)
	}
}

// namespaceSafelyDrained reports whether the journal namespace may bind
// automatically: zero retained rows, or every retained row decodes at
// the current version, carries its canonical group, and records a
// terminal outcome (failed: proven no-mutation; completed-cleanup:
// engine work definitively finished). Pending, in-flight,
// needs-reconciliation, corrupt, unknown-version and misplaced rows are
// unresolved work whose intended destination an absent binding cannot
// prove, so any one of them makes the namespace not drained. The count
// of unresolved rows rides along for the operator-facing error.
func namespaceSafelyDrained(store JournalStore) (bool, int, error) {
	unresolved := 0
	err := ScanJournal(store, func(rec ScanRecord) error {
		if rec.Kind != ScanDecoded || !isTerminalJournalState(rec.Row.State) {
			unresolved++
		}
		return nil
	})
	if err != nil {
		return false, 0, err
	}
	return unresolved == 0, unresolved, nil
}

// isTerminalJournalState reports whether a row records an outcome that
// can never be replayed into any destination: failed proves the mutation
// boundary was never crossed, and completed-cleanup proves the engine
// work finished and only local row bookkeeping remains.
func isTerminalJournalState(state string) bool {
	switch state {
	case bboltstor.JournalStateFailed, bboltstor.JournalStateCompletedCleanup:
		return true
	default:
		return false
	}
}

// targetsMatch compares a stored record with a configured identity by
// projecting the identity onto the wire version and delegating to the one
// record comparison, so the compared field list exists exactly once: a
// field added to the record can never be checked here and silently
// skipped by the startup re-verify.
func targetsMatch(rec bboltstor.JournalTargetRecord, id TargetIdentity) bool {
	return targetRecordsEqual(rec, bboltstor.JournalTargetRecord{
		Version:  bboltstor.JournalTargetEntryVersion,
		Provider: id.Provider,
		Endpoint: id.Endpoint,
		Database: id.Database,
		Routing:  id.Routing,
	})
}

// targetRecordsEqual compares two binding records on the wire version
// and the four identity fields. Timestamps are deliberately excluded:
// they record when the binding was written, not what it binds. Host
// aliases are never assumed equivalent and no normalization is applied.
// This is the only place the compared field list lives.
func targetRecordsEqual(a, b bboltstor.JournalTargetRecord) bool {
	return a.Version == b.Version &&
		a.Provider == b.Provider &&
		a.Endpoint == b.Endpoint &&
		a.Database == b.Database &&
		a.Routing == b.Routing
}

// targetMismatchError builds the operator-facing block error naming both
// identities in their credential-free forms and the explicit-cutover
// remedy, including that even false-marker jobs are not replayed into a
// different destination.
func targetMismatchError(stored bboltstor.JournalTargetRecord, id TargetIdentity) error {
	return fmt.Errorf(
		"this journal namespace is durably bound to a different storage target: stored %s, configured %s. All journal work for the namespace is blocked, including pending jobs whose mutation marker is false, because no row is ever replayed into a different destination. Host aliases are not treated as equivalent, so the configured endpoint must match the stored one literally. An operator must perform an explicit cutover: reconcile or archive the retained journal rows against the stored destination, then start the service again so the now-empty namespace binds to the configured target. The stored fingerprint identifies the configured destination only; it cannot prove continuity after a same-endpoint replacement or restore",
		describeTargetRecord(stored), describeTargetIdentity(id))
}

// describeTargetRecord renders a stored identity for operator-facing text
// and logs, with any endpoint userinfo stripped.
func describeTargetRecord(rec bboltstor.JournalTargetRecord) string {
	return fmt.Sprintf("provider %q endpoint %q database %q routing %q",
		rec.Provider, logEndpoint(rec.Endpoint), rec.Database, rec.Routing)
}

// describeTargetIdentity renders a configured identity for
// operator-facing text and logs, with any endpoint userinfo stripped.
func describeTargetIdentity(id TargetIdentity) string {
	return fmt.Sprintf("provider %q endpoint %q database %q routing %q",
		id.Provider, logEndpoint(id.Endpoint), id.Database, id.Routing)
}

// logEndpoint drops any userinfo segment from an endpoint so a
// credential that reached the configuration by mistake can never appear
// in a log line or an operator error.
func logEndpoint(endpoint string) string {
	if i := strings.LastIndex(endpoint, "@"); i >= 0 {
		return endpoint[i+1:]
	}
	return endpoint
}

// verifyBoundTarget re-reads the binding at startup and compares it with
// the record bound at construction. The construction gate is
// authoritative and the record cannot legitimately change mid-life (the
// repository holds an exclusive read-write lock for the handle's
// lifetime and this service is its only binding writer), but the re-read
// makes the comparison before recovery and adoption literal and keeps a
// swapped store honest. A failure here carries a failed-scan's
// semantics: Start returns the error, resets its once-guard, and leaves
// the scheduler down so nothing is recovered, adopted, or dispatched.
func (svc *Service) verifyBoundTarget() error {
	stored, err := svc.store.GetJournalTarget()
	if err != nil {
		logging.GetLogger().
			WithString("component", bindingLogComponent).
			WithString("outcome", "start-reverify-unreadable").
			WithError(err).
			Error("startup refused: the durable storage target binding cannot be read")
		return fmt.Errorf(
			"memory service startup refused: the durable storage target binding of this journal namespace could not be read: %w; no journal row was recovered, adopted, or dispatched and the scheduler was not launched; resolve the binding and start the service again",
			err)
	}
	if !targetRecordsEqual(stored, svc.boundTarget) {
		logging.GetLogger().
			WithString("component", bindingLogComponent).
			WithString("outcome", "start-reverify-mismatch").
			WithString("bound", describeTargetRecord(svc.boundTarget)).
			WithString("stored", describeTargetRecord(stored)).
			Error("startup refused: the durable storage target binding changed after this service was constructed")
		return fmt.Errorf(
			"memory service startup refused: the durable storage target binding changed after this service was constructed (bound %s, now stored %s); no journal row was recovered, adopted, or dispatched and the scheduler was not launched; find the writer that changed the binding, reconcile the journal against the destination it was written for, and start the service again",
			describeTargetRecord(svc.boundTarget), describeTargetRecord(stored))
	}
	return nil
}
