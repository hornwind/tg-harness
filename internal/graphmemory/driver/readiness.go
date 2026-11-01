package driver

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/graphlog"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const (
	opEnsureReady = "ensure-ready"
	opRetryInit   = "retry-initialization"
)

// ReadinessState is the first-use lifecycle of one graph key. A key starts
// uninitialized; the first public operation runs initialization (building),
// which ends ready or failed. Failed is sticky: ordinary operations keep
// receiving the recorded error until an explicit retry starts a new attempt.
type ReadinessState uint8

const (
	StateUninitialized ReadinessState = iota
	StateBuilding
	StateReady
	StateFailed
)

// String names the state for logs and readiness detail strings.
func (s ReadinessState) String() string {
	switch s {
	case StateUninitialized:
		return "uninitialized"
	case StateBuilding:
		return "building"
	case StateReady:
		return "ready"
	case StateFailed:
		return "failed"
	default:
		return fmt.Sprintf("unknown-readiness-state-%d", uint8(s))
	}
}

// IndexState classifies one required index of a graph key. The initializer
// reports these outcomes; the driver records them verbatim in the readiness
// snapshot so health reporting can name the offending index.
type IndexState uint8

const (
	IndexPending IndexState = iota
	IndexBuilding
	IndexReady
	IndexFailed
	IndexAbsent
	IndexIncompatible
)

// String names the index state for logs and readiness detail strings.
func (s IndexState) String() string {
	switch s {
	case IndexPending:
		return "pending"
	case IndexBuilding:
		return "building"
	case IndexReady:
		return "ready"
	case IndexFailed:
		return "failed"
	case IndexAbsent:
		return "absent"
	case IndexIncompatible:
		return "incompatible"
	default:
		return fmt.Sprintf("unknown-index-state-%d", uint8(s))
	}
}

// IndexInitializer performs the index DDL and validation for one graph key
// on the low-level control path, which bypasses readiness gating so the
// initialization queries cannot recurse into the gate. The returned map
// carries per-index outcomes recorded verbatim in the readiness snapshot; a
// non-nil error fails the attempt and is wrapped with the per-index detail.
type IndexInitializer interface {
	Initialize(ctx context.Context, key string) (map[string]IndexState, error)
}

// graphReadiness is the per-key record guarded by Root.mu. While an attempt
// is building, done is open; the running attempt writes the outcome under
// the lock and closes done last, so joiners can wait on the channel and
// then read the one shared result.
type graphReadiness struct {
	state   ReadinessState
	err     error
	indexes map[string]IndexState
	done    chan struct{}
}

// EnsureReady gates any first public operation on the view's graph key:
// concurrent first callers join one shared initialization attempt and
// receive the same result. Failures are sticky until an explicit retry, and
// ordinary query failures never change readiness. A caller whose context is
// canceled while joining returns a Canceled-kind error while the attempt
// itself keeps running and stays covered by the shutdown drain.
//
// The view's original group ID is validated here too, the public readiness
// entry: a directly constructed view with an invalid group must reach
// neither the initializer nor a query. Root.ensureReady stays unvalidated
// because internal callers (RetryInitialization) pass raw graph keys.
func (v *GraphView) EnsureReady(ctx context.Context) error {
	if err := models.ValidateGroupID(v.GroupID()); err != nil {
		return grapherr.NewValidationErrorWithCause(opEnsureReady, fmt.Sprintf(
			"group ID rejected before initialization through graph key %q", v.GraphKey()), err)
	}
	return v.root.ensureReady(ctx, v.graphKey)
}

func (r *Root) ensureReady(ctx context.Context, key string) error {
	if r.closed.Load() {
		return r.shutdownError(opEnsureReady)
	}
	r.mu.Lock()
	rec := r.readiness[key]
	if rec == nil || rec.state == StateUninitialized {
		r.mu.Unlock()
		// Become the runner candidate: this caller runs the initialization
		// on its own goroutine unless another caller's attempt completed in
		// the meantime, in which case runInitialization adopts its outcome;
		// concurrent callers join the same attempt.
		return r.runInitialization(ctx, key, opEnsureReady, initModeFirstUse)
	}
	if rec.state == StateReady {
		r.mu.Unlock()
		return nil
	}
	if rec.state == StateFailed {
		err := rec.err
		r.mu.Unlock()
		return err
	}
	r.mu.Unlock() // state building: join the in-flight attempt
	return r.joinAttempt(ctx, rec, opEnsureReady)
}

// RetryInitialization starts a fresh attempt for a key. It is the entry the
// administrative rebuild operation calls, never ordinary queries: a failed
// key recovers only through this path. The key must be the resolved GRAPH
// KEY (as returned by GraphView.GraphKey), not the user-facing group ID. An
// already building attempt is joined first, so attempts for one key never
// overlap; the fresh attempt then runs even from ready state, because a
// rebuild may have dropped indexes the recorded state still calls ready.
func (r *Root) RetryInitialization(ctx context.Context, key string) error {
	if r.closed.Load() {
		return r.shutdownError(opRetryInit)
	}
	r.mu.Lock()
	rec := r.readiness[key]
	if rec != nil && rec.state == StateBuilding {
		r.mu.Unlock()
		if err := r.joinAttempt(ctx, rec, opRetryInit); err != nil {
			return err
		}
	} else {
		r.mu.Unlock()
	}
	return r.runInitialization(ctx, key, opRetryInit, initModeRetry)
}

// initMode distinguishes the two entries that share runInitialization.
// First-use claims a key only while no completed attempt exists and adopts
// a completed attempt's outcome instead of re-running it; retry is the
// administrative rebuild entry, which forces a fresh attempt even from
// ready or failed state after joining any building attempt.
type initMode uint8

const (
	initModeFirstUse initMode = iota
	initModeRetry
)

// runInitialization performs one initialization attempt synchronously on
// the calling goroutine. In first-use mode the loser of a race either joins
// the winner's in-flight attempt or, when that attempt already completed,
// adopts its recorded outcome, so exactly one initializer call serves all
// first callers of a key. Retry mode instead forces a fresh attempt once no
// attempt is building: the administrative rebuild is the only legitimate
// re-run, so ready and failed records are claimable there.
func (r *Root) runInitialization(ctx context.Context, key, op string, mode initMode) error {
	if r.initializer == nil {
		return grapherr.NewReadinessError(op,
			"the driver has no index initializer attached: required indexes can be neither validated nor created, so first use cannot proceed; construct the driver with its index layer wired in", nil)
	}
	// The vector settings decide the vector index shape; defaulting them
	// here would silently create indexes that cannot hold the caller's
	// embeddings, so an unset pair fails initialization instead.
	if r.cfg.VectorDimension <= 0 || r.cfg.Metric == "" {
		return grapherr.NewReadinessError(op, fmt.Sprintf(
			"vector dimension (%d) and metric (%q) must be set on the driver config before the first initialization: every stored embedding and the vector index DDL depend on them; set both explicitly and retry",
			r.cfg.VectorDimension, r.cfg.Metric), nil)
	}

	release, err := r.beginAdmission(op)
	if err != nil {
		return err
	}

	r.mu.Lock()
	existing := r.readiness[key]
	if existing != nil && existing.state == StateBuilding {
		// Another caller won the race and is running the attempt; the
		// admission this caller holds is not needed for joining.
		r.mu.Unlock()
		release()
		return r.joinAttempt(ctx, existing, op)
	}
	if mode == initModeFirstUse && existing != nil &&
		(existing.state == StateReady || existing.state == StateFailed) {
		// A first-use caller delayed between ensureReady's observation and
		// this claim finds another caller's attempt already completed: its
		// outcome is this caller's result too. Re-running would duplicate
		// the index DDL and, after a failure, let an ordinary query
		// overwrite the sticky record only an explicit retry may clear.
		// The admission this caller holds is not needed for adopting.
		state, err := existing.state, existing.err
		r.mu.Unlock()
		release()
		if state == StateReady {
			return nil
		}
		return err
	}
	previous := StateUninitialized
	if existing != nil {
		previous = existing.state
	}
	rec := &graphReadiness{state: StateBuilding, done: make(chan struct{})}
	r.readiness[key] = rec
	r.mu.Unlock()
	r.logTransition(key, previous, StateBuilding, nil)

	initCtx, cancel := r.opContext(ctx)
	indexes, initErr := r.initializer.Initialize(initCtx, key)
	cancel()

	outcome := r.finishAttempt(key, rec, indexes, initErr, op)
	release()

	if r.closed.Load() {
		// Shutdown supersedes the outcome: admission is closed, no
		// operation can observe readiness anymore, and the result of the
		// drained attempt is discarded.
		return r.shutdownError(op)
	}
	return outcome
}

// joinAttempt waits for an in-flight attempt and returns its shared result.
// A canceled caller returns early; the attempt keeps running and remains
// tracked by the shutdown drain. Shutdown also stops the wait.
func (r *Root) joinAttempt(ctx context.Context, rec *graphReadiness, op string) error {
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
	state, err := rec.state, rec.err
	r.mu.Unlock()
	if state == StateReady {
		return nil
	}
	return err
}

// finishAttempt records one attempt's outcome under the lock, wakes every
// joiner and returns the error all callers of the attempt receive.
func (r *Root) finishAttempt(key string, rec *graphReadiness, indexes map[string]IndexState, cause error, op string) error {
	r.mu.Lock()
	rec.indexes = indexes
	var outcome error
	if cause != nil {
		rec.state = StateFailed
		outcome = grapherr.NewReadinessError(op, readinessFailureDetail(key, indexes, cause), cause)
		rec.err = outcome
	} else {
		rec.state = StateReady
	}
	close(rec.done)
	r.mu.Unlock()
	if cause != nil {
		r.logTransition(key, StateBuilding, StateFailed, cause)
	} else {
		r.logTransition(key, StateBuilding, StateReady, nil)
	}
	return outcome
}

// opContext derives a context that ends when the caller's context ends or
// the root shuts down, whichever comes first. The pinned client accepts no
// per-call context (see features/graph-pkg/evidence/capability-gate.md,
// client-close-behavior observations), so cancellation reaches cooperative
// code around dispatches - the initializer and anything waiting - but never
// revokes an already-dispatched server command.
func (r *Root) opContext(ctx context.Context) (context.Context, context.CancelFunc) {
	derived, cancel := context.WithCancel(r.shutdownCtx)
	stop := context.AfterFunc(ctx, cancel)
	return derived, func() {
		stop()
		cancel()
	}
}

// logTransition emits one readiness state change. Called without Root.mu
// held; the injected logger must be safe for concurrent use and must not
// call back into the root.
func (r *Root) logTransition(key string, from, to ReadinessState, cause error) {
	fields := []graphlog.Field{
		{Key: "graph_key", Value: key},
		{Key: "from", Value: from.String()},
		{Key: "to", Value: to.String()},
	}
	if cause != nil {
		fields = append(fields, graphlog.Field{Key: "error", Value: cause.Error()})
	}
	if to == StateFailed {
		r.logger.Error("graph readiness state changed", fields...)
		return
	}
	r.logger.Info("graph readiness state changed", fields...)
}

// readinessFailureDetail renders the sticky failure message: the key, the
// per-index outcomes when the initializer reported any, and the fact that
// only an explicit rebuild retry clears the failure.
func readinessFailureDetail(key string, indexes map[string]IndexState, cause error) string {
	detail := fmt.Sprintf("initialization of graph key %q failed (%v)", key, cause)
	if states := indexStatesDetail(indexes); states != "" {
		detail = fmt.Sprintf("%s; index states: %s", detail, states)
	}
	return fmt.Sprintf("%s; the failure stays recorded until an explicit index rebuild retry", detail)
}

func indexStatesDetail(indexes map[string]IndexState) string {
	if len(indexes) == 0 {
		return ""
	}
	parts := make([]string, 0, len(indexes))
	for _, name := range slices.Sorted(maps.Keys(indexes)) {
		parts = append(parts, fmt.Sprintf("%s=%s", name, indexes[name]))
	}
	return strings.Join(parts, ", ")
}
