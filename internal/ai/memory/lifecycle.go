package memory

import (
	"context"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// defaultDrainGrace mirrors the journal configuration default for
// graph_memory.journal.drain_grace ("30s").
const defaultDrainGrace = 30 * time.Second

// EngineDrainer is what the close path needs from the scheduler.
// StopScheduling prevents new engine attempts; WaitIdle blocks until no
// engine attempt is executing and no post-attempt journal transition is
// pending (a worker returning from a canceled call must still finish its
// pending-requeue or quarantine write before the engine may close).
// Implemented by the scheduler's split lifecycle phases; the service
// close path wires these phases directly and never calls the scheduler's
// composed Shutdown — the grace select and the job-context cancellation
// are owned by Close alone.
type EngineDrainer interface {
	StopScheduling()
	WaitIdle()
}

// The scheduler's split lifecycle phases satisfy the drain seam directly.
var _ EngineDrainer = (*scheduler)(nil)

// serviceLifecycle guards admission and performs the ordered close.
// Reads and synchronous deletes call BeginCall/EndCall around their
// engine work; reads are NOT serialized by the mutation gate, only
// counted here, so in-flight reads enter the drain set the close path
// waits on.
//
// Concurrency map — every shared field and its happens-before edge:
//   - mu guards closed and pairs BeginCall's Add with Close's flip: a
//     caller is either admitted-and-counted before the flip or rejected
//     after it; nobody slides through without being counted.
//   - active (WaitGroup) pairs Add under mu with EndCall's Done and the
//     bridge goroutine's Wait.
//   - activeCalls (atomic gauge mirroring active) exists only for the
//     grace-expiry log line; it is advisory, never a gate.
//   - opCtx/cancelOp are created at construction; cancelOp runs exactly
//     once, from Close, only after the drain grace expires.
//   - once makes Close idempotent; closeErr is written inside once.Do
//     before any concurrent second Close returns it.
type serviceLifecycle struct {
	mu               sync.Mutex
	closed           bool
	admissionStopped chan struct{}
	snapshotWorkers  sync.WaitGroup  // background journal snapshot scanner
	active           sync.WaitGroup  // admitted tool callers (reads and deletes)
	opCtx            context.Context // canceled when the drain grace expires
	cancelOp         context.CancelFunc

	activeCalls atomic.Int64

	drainGrace   time.Duration // strictly positive; parsed from graph_memory.journal.drain_grace
	gate         *mutationGate
	sched        EngineDrainer
	cancelJobs   func()    // cancels in-flight job contexts at grace expiry; nil when there is nothing to cancel
	engineCloser io.Closer // owned GraphMemory/driver; never the bbolt repository
	releaseOwner func()    // owner-registry release; idempotent
	once         sync.Once
	closeErr     error
}

// newServiceLifecycle builds the lifecycle. opCtx is a real cancellable
// context (never nil): tool callers derive their operation contexts from
// OpContext so a grace-expiry cancellation reaches them. cancelJobs is
// wired to the scheduler's job-context cancel; engineCloser may be nil
// (nothing owned to close); releaseOwner must be non-nil.
func newServiceLifecycle(drainGrace time.Duration, gate *mutationGate, sched EngineDrainer, cancelJobs func(), engineCloser io.Closer, releaseOwner func()) *serviceLifecycle {
	opCtx, cancel := context.WithCancel(context.Background())
	return &serviceLifecycle{
		drainGrace:       drainGrace,
		gate:             gate,
		sched:            sched,
		cancelJobs:       cancelJobs,
		engineCloser:     engineCloser,
		releaseOwner:     releaseOwner,
		opCtx:            opCtx,
		cancelOp:         cancel,
		admissionStopped: make(chan struct{}),
	}
}

// BeginCall admits one tool caller (read or delete). It fails fast once
// close has started. The mutex pairs with Close's flip so a caller either
// is admitted before close or rejected — never admitted into a closing
// service without being counted.
func (l *serviceLifecycle) BeginCall() error {
	l.mu.Lock()
	if l.closed {
		l.mu.Unlock()
		return fmt.Errorf("memory service is shutting down; this call is refused, retry after the service restarts")
	}
	l.active.Add(1)
	l.activeCalls.Add(1)
	l.mu.Unlock()
	return nil
}

// EndCall releases one admitted caller.
func (l *serviceLifecycle) EndCall() {
	l.activeCalls.Add(-1)
	l.active.Done()
}

// authorizeSubmit orders each admission attempt against the start of close.
// An authorized transaction may finish after close starts.
func (l *serviceLifecycle) authorizeSubmit() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return fmt.Errorf("memory service is shutting down; this call is refused, retry after the service restarts")
	}
	return nil
}

// OpContext returns the operation context callers run under. It is
// canceled at drain-grace expiry so stuck engine calls and reads observe
// cancellation.
func (l *serviceLifecycle) OpContext() context.Context { return l.opCtx }

// Close performs the ordered shutdown: stop admissions, drain, cancel,
// close owned resources. Borrowed resources (the bbolt repository,
// backend providers, embedders, the agent pool) are NOT closed here —
// they stay open until their owners close them after this returns. The
// scheduler's own goroutines stop as part of WaitIdle; the close path
// starts two transient service-owned goroutines — the grace watcher and
// the bridge below that converts the WaitGroup drain and the scheduler
// idle wait into one channel select (never the shared agent pool).
func (l *serviceLifecycle) Close() error {
	l.once.Do(func() {
		l.closeErr = l.closeOrdered()
	})
	return l.closeErr
}

// closeOrdered runs the shutdown stages exactly once.
func (l *serviceLifecycle) closeOrdered() error {
	log := logging.GetLogger().WithString("component", "graphmemory-lifecycle")

	l.mu.Lock()
	l.closed = true
	close(l.admissionStopped)
	l.mu.Unlock()
	l.gate.Close()
	log.WithString("stage", "admissions-closed").
		WithString("drain_grace", l.drainGrace.String()).
		Info("memory service close started: admissions, submits, and new mutations are refused")

	drainDone := make(chan struct{})
	timer := time.NewTimer(l.drainGrace)
	defer timer.Stop()

	// Grace watcher: armed at close onset, before dispatch halting, so
	// the finite grace and the cancellation behind it are never gated on
	// StopScheduling's dispatcher-exit wait — a dispatcher still
	// unwinding cannot delay cancellation toward the job timeout.
	go func() {
		select {
		case <-drainDone:
			log.WithString("stage", "drained").
				Info("memory service drain completed inside the grace window; nothing was canceled")
		case <-timer.C:
			// Grace expired: cancel operation contexts and job contexts.
			// Then wait WITHOUT a timeout: no service goroutine may
			// outlive Close or still write after it returns, and closing
			// the engine under a live writer corrupts state. Engine
			// calls honor their contexts, so this wait is bounded by
			// cancellation propagating; a caller that ignores its
			// context is a liveness bug to surface, not a timeout to
			// race.
			l.cancelOp()
			if l.cancelJobs != nil {
				l.cancelJobs()
			}
			log.WithString("stage", "grace-expired").
				WithString("drain_grace", l.drainGrace.String()).
				WithInt64("active_calls", l.activeCalls.Load()).
				Warn("drain grace expired: operation and job contexts canceled, waiting unbounded for remaining callers")
			<-drainDone
		}
	}()

	// Dispatch halting stays on the close goroutine and ahead of the
	// drain bridge: WaitIdle must never observe a pre-halt idle while
	// the dispatcher can still pick, or the bridge could close drainDone
	// with a live writer and Close would proceed to the engine close.
	l.sched.StopScheduling()

	go func() {
		// Transient bridge: admitted callers first, then scheduler
		// quiescence (a worker finishing its post-attempt journal
		// transition counts as active until that write commits).
		l.active.Wait()
		l.sched.WaitIdle()
		l.snapshotWorkers.Wait()
		close(drainDone)
	}()

	<-drainDone

	// Persisted-state flush point: workers finishing during drain have
	// already written their shutdown transitions through the state
	// machine; Close rewrites no rows itself, it only guarantees the
	// ordering — quiescence happens before the owned engine closes.
	var closeErr error
	if l.engineCloser != nil {
		if err := l.engineCloser.Close(); err != nil {
			log.WithString("stage", "engine-closed").WithError(err).
				Error("closing the owned graph engine failed; the engine is still considered closed")
			closeErr = fmt.Errorf("memory service close: closing the owned graph engine failed: %s; borrowed resources were left open — report this to the operator", SanitizeErrorText(err.Error()))
		} else {
			log.WithString("stage", "engine-closed").Info("owned graph engine closed after drain")
		}
	}

	l.releaseOwner()
	log.WithString("stage", "owner-released").Info("repository ownership released; memory service close complete")
	return closeErr
}
