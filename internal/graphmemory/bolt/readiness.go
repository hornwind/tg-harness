package bolt

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// readinessState is the first-use lifecycle of the configured database. A
// database starts uninitialized; the first public operation runs the schema
// installation (building), which ends ready or failed. Failed is sticky:
// ordinary operations keep receiving the recorded error until an explicit
// retry starts a new attempt.
type readinessState uint8

const (
	stateUninitialized readinessState = iota
	stateBuilding
	stateReady
	stateFailed
)

// String names the state for logs and readiness details.
func (s readinessState) String() string {
	switch s {
	case stateUninitialized:
		return "uninitialized"
	case stateBuilding:
		return "building"
	case stateReady:
		return "ready"
	case stateFailed:
		return "failed"
	default:
		return fmt.Sprintf("unknown-readiness-state-%d", uint8(s))
	}
}

// readinessRecord is the single database-wide readiness record. While an
// attempt is building, done is open; the running attempt writes the outcome
// under the root lock and closes done last, so joiners wait on the channel
// and then read the one shared result.
//
// There is exactly one record for the whole database because the schema is
// database-wide: indexes are shared by every group and data partitions by a
// property. Nothing in this package resets it per group, and nothing may -
// deleting one group's data leaves the recorded readiness untouched.
type readinessRecord struct {
	state   readinessState
	err     error
	indexes map[string]indexState
	done    chan struct{}
}

// EnsureReady gates first use of the configured database: concurrent first
// callers join one shared schema-installation attempt, and every one of
// them receives the same result. Failures are sticky until an explicit
// retry, and ordinary execution failures never change readiness.
//
// A caller whose context is canceled while joining returns a
// canceled-kind error while the attempt keeps running and stays covered by
// the shutdown drain. A caller whose context is already done before any
// dispatch is rejected without touching the network.
func (r *Root) EnsureReady(ctx context.Context) error {
	if r.closed.Load() {
		return r.shutdownError(opEnsureReady)
	}
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opEnsureReady, err)
	}
	r.mu.Lock()
	rec := r.readiness
	switch {
	case rec == nil || rec.state == stateUninitialized:
		r.mu.Unlock()
		// Become the runner candidate: this caller runs the attempt on its
		// own goroutine unless another caller's attempt completed in the
		// meantime, in which case runInitialization adopts its outcome.
		return r.runInitialization(ctx, opEnsureReady, initModeFirstUse)
	case rec.state == stateReady:
		r.mu.Unlock()
		return nil
	case rec.state == stateFailed:
		err := rec.err
		r.mu.Unlock()
		return err
	default:
		r.mu.Unlock()
		return r.joinAttempt(ctx, rec, opEnsureReady)
	}
}

// RetryInitialization is the only legitimate fresh re-run of the
// database-wide schema installation. A building attempt is joined first, so
// at most one attempt is ever running; the fresh attempt then runs even
// from ready state, because an administrative rebuild may have changed the
// inventory the recorded state still describes.
func (r *Root) RetryInitialization(ctx context.Context) error {
	if r.closed.Load() {
		return r.shutdownError(opRetryInit)
	}
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opRetryInit, err)
	}
	r.mu.Lock()
	rec := r.readiness
	building := rec != nil && rec.state == stateBuilding
	r.mu.Unlock()
	if building {
		if err := r.joinAttempt(ctx, rec, opRetryInit); err != nil {
			return err
		}
	}
	return r.runInitialization(ctx, opRetryInit, initModeRetry)
}

// initMode distinguishes the two entries that share runInitialization.
// First use claims the record only while no completed attempt exists and
// adopts a completed attempt's outcome instead of re-running it; retry is
// the administrative entry, which forces a fresh attempt even from ready or
// failed state once no attempt is building.
type initMode uint8

const (
	initModeFirstUse initMode = iota
	initModeRetry
)

// runInitialization performs one schema-installation attempt synchronously
// on the calling goroutine. In first-use mode a caller that loses the race
// either joins the winner's in-flight attempt or, when that attempt already
// completed, adopts its recorded outcome, so exactly one installation
// serves all first callers. Retry mode forces a fresh attempt once no
// attempt is building.
func (r *Root) runInitialization(ctx context.Context, op string, mode initMode) error {
	release, err := r.beginAdmission(op)
	if err != nil {
		return err
	}

	r.mu.Lock()
	existing := r.readiness
	if existing != nil && existing.state == stateBuilding {
		// Another caller won the race and runs the attempt; the admission
		// this caller holds is not needed for joining.
		r.mu.Unlock()
		release()
		return r.joinAttempt(ctx, existing, op)
	}
	if mode == initModeFirstUse && existing != nil &&
		(existing.state == stateReady || existing.state == stateFailed) {
		// A first-use caller delayed between its observation and this claim
		// finds another caller's attempt already completed: its outcome is
		// this caller's result too. Re-running would repeat the DDL and,
		// after a failure, let an ordinary caller overwrite the sticky record
		// only an explicit retry may clear.
		state, recorded := existing.state, existing.err
		r.mu.Unlock()
		release()
		if state == stateReady {
			return nil
		}
		return recorded
	}
	previous := stateUninitialized
	if existing != nil {
		previous = existing.state
	}
	rec := &readinessRecord{state: stateBuilding, done: make(chan struct{})}
	r.readiness = rec
	r.mu.Unlock()
	r.logTransition(previous, stateBuilding, nil)

	initCtx, cancel := r.opContext(ctx)
	indexes, initErr := r.installSchema(initCtx)
	// The attempt context is read before it is released: it carries the
	// caller's cancellation and deadline without the race the caller's own
	// context timer has, so a dial that stopped at the caller's bound is
	// reported as the cancellation it is instead of as the failure it caused.
	attemptErr := initCtx.Err()
	cancel()

	outcome := r.finishAttempt(rec, indexes, initErr, op)
	release()

	if r.closed.Load() {
		// Shutdown supersedes the outcome: admission is closed, no operation
		// can observe readiness anymore, and the drained attempt's result is
		// discarded.
		return r.shutdownError(op)
	}
	if attemptErr != nil {
		// The caller gave up while its attempt was running: it gets the
		// cancellation, not the attempt outcome. The outcome stays recorded
		// exactly as any other attempt's does.
		return grapherr.NewCancelledError(op, attemptErr)
	}
	return outcome
}

// joinAttempt waits for an in-flight attempt and returns its shared result.
// A canceled caller returns early; the attempt keeps running and remains
// tracked by the shutdown drain. Shutdown also stops the wait.
func (r *Root) joinAttempt(ctx context.Context, rec *readinessRecord, op string) error {
	select {
	case <-rec.done:
	case <-ctx.Done():
		return grapherr.NewCancelledError(op, ctx.Err())
	case <-r.shutdownCtx.Done():
		return r.shutdownError(op)
	}
	if r.closed.Load() {
		return r.shutdownError(op)
	}
	r.mu.Lock()
	state, recorded := rec.state, rec.err
	r.mu.Unlock()
	if state == stateReady {
		return nil
	}
	return recorded
}

// finishAttempt records one attempt's outcome under the lock, wakes every
// joiner and returns the error all callers of the attempt receive.
func (r *Root) finishAttempt(rec *readinessRecord, indexes map[string]indexState, cause error, op string) error {
	r.mu.Lock()
	rec.indexes = indexes
	var outcome error
	if cause != nil {
		rec.state = stateFailed
		outcome = grapherr.NewReadinessError(op, readinessFailureDetail(indexes), cause)
		rec.err = outcome
	} else {
		rec.state = stateReady
	}
	close(rec.done)
	r.mu.Unlock()
	if cause != nil {
		r.logTransition(stateBuilding, stateFailed, cause)
	} else {
		r.logTransition(stateBuilding, stateReady, nil)
	}
	return outcome
}

// readinessFailureDetail renders the sticky failure message: the per-index
// outcomes when the attempt reported any, and the fact that only an explicit
// retry clears the failure. The cause is deliberately absent here: the typed
// error appends it, and stating it twice makes the message harder to read. A
// transport-kind dial failure is recorded sticky like any other: an
// unreachable server is not special-cased into a fresh attempt.
func readinessFailureDetail(indexes map[string]indexState) string {
	detail := "schema installation or derived-record validation failed"
	if states := indexStatesDetail(indexes); states != "" {
		detail = fmt.Sprintf("%s; index states: %s", detail, states)
	}
	return fmt.Sprintf("%s; the failure stays recorded until an explicit initialization retry", detail)
}

// indexStatesDetail renders the per-index outcomes in a stable order.
func indexStatesDetail(indexes map[string]indexState) string {
	if len(indexes) == 0 {
		return ""
	}
	parts := make([]string, 0, len(indexes))
	for _, name := range slices.Sorted(maps.Keys(indexes)) {
		parts = append(parts, fmt.Sprintf("%s=%s", name, indexes[name]))
	}
	return strings.Join(parts, ", ")
}
