package graphmemory

import (
	"fmt"
	"sync/atomic"
)

// MutationOutcome is the typed observable-outcome vocabulary of the
// engine's synchronous mutation surface. The four values are stable,
// wire-facing strings; the service and tool layers surface them verbatim
// in result envelopes and error wording.
type MutationOutcome string

const (
	// OutcomePredispatchFailed marks an invocation that dispatched no
	// semantic mutation at all.
	OutcomePredispatchFailed MutationOutcome = "predispatch-failed"
	// OutcomeCompleted marks an invocation whose required semantic
	// mutations were all acknowledged. A resolved target that needs no
	// semantic mutation (a deletion miss, a fully deduplicated write) is
	// also completed.
	OutcomeCompleted MutationOutcome = "completed"
	// OutcomeCompletedWithWarning marks required graph cleanup that was
	// acknowledged while a derived summary refresh is incomplete or
	// uncertain.
	OutcomeCompletedWithWarning MutationOutcome = "completed-with-warning"
	// OutcomePartialOrUnknown marks an invocation where a semantic
	// dispatch may have begun and completion is not established.
	OutcomePartialOrUnknown MutationOutcome = "partial-or-unknown"
)

// dispatchBoundary observes whether the first semantic mutation of one
// synchronous invocation was dispatched. The zero value is "not crossed":
// every failure before the boundary is a definite predispatch failure.
// After the boundary a failure is conservatively partial-or-unknown,
// because the engine cannot observe whether a dispatched remote statement
// committed. Crossing is idempotent and safe from concurrent goroutines
// (summary rebuilds fan out), mirroring the sticky-firing discipline of
// the persist gate. Classification has two surfaces over the same
// crossing state: FailureOutcome for outcome-typed results and
// wrapFailure for error returns.
type dispatchBoundary struct {
	crossed atomic.Bool
}

// Cross records that the first semantic mutation was dispatched. Repeat
// calls keep the boundary crossed; a boundary never un-crosses.
func (b *dispatchBoundary) Cross() { b.crossed.Store(true) }

// Crossed reports whether a semantic mutation was dispatched.
func (b *dispatchBoundary) Crossed() bool { return b.crossed.Load() }

// FailureOutcome classifies a failed synchronous mutation: any failure
// after the first semantic dispatch is conservatively partial-or-unknown;
// before it, predispatch-failed. The completed-with-warning carve-out
// (confirmed cleanup with an uncertain summary refresh) is specific to
// episode removal and is decided by that operation, not here.
func (b *dispatchBoundary) FailureOutcome() MutationOutcome {
	if b.Crossed() {
		return OutcomePartialOrUnknown
	}
	return OutcomePredispatchFailed
}

// wrapFailure classifies a failed mutation through this boundary: after
// the first semantic dispatch the failure is wrapped in the
// unknown-outcome marker; before it the failure is returned unchanged,
// because a predispatch failure dispatched nothing and must stay a plain
// classified error. A nil failure passes through as nil. This method is
// the single sanctioned construction path for PartialOrUnknownError.
func (b *dispatchBoundary) wrapFailure(op, targetUUID string, err error) error {
	if err == nil || !b.Crossed() {
		return err
	}
	return &PartialOrUnknownError{Op: op, TargetUUID: targetUUID, Err: err}
}

// PartialOrUnknownError reports a failed synchronous mutation whose first
// semantic dispatch had already happened: the remote outcome is unknown
// and completion is not established. Its presence IS the
// unknown-outcome marker, exactly like the edge-deletion marker it
// generalizes: any other error returned from a mutation proves that call
// dispatched no semantic mutation. The wrapped error is always a
// *grapherr.Error, so the five-kind taxonomy stays classifiable through
// Unwrap. TargetUUID is empty when the target is unknown.
type PartialOrUnknownError struct {
	Op         string
	TargetUUID string
	Err        error
}

func (e *PartialOrUnknownError) Error() string {
	detail := fmt.Sprintf(
		"%s was dispatched but failed and the remote outcome is unknown; the mutation may or may not have completed", e.Op)
	if e.TargetUUID != "" {
		detail = fmt.Sprintf("%s (target %s)", detail, e.TargetUUID)
	}
	return fmt.Sprintf("%s: no completed count applies; inspect the current graph state before retrying: %v", detail, e.Err)
}

func (e *PartialOrUnknownError) Unwrap() error { return e.Err }
