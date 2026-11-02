package worker

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/alitto/pond/v2"
)

// parkedAdmissionLogAfter is how long a submit may wait for pool capacity
// before a parked episode is logged.
const parkedAdmissionLogAfter = 500 * time.Millisecond

// newExpensivePool builds the bounded pool for finite expensive work on the
// supervisor context. Blocking admission (no nonblocking mode) is the
// backpressure mechanism: a full queue parks the submitter inside pond until
// a slot frees or the supervisor context dies.
func newExpensivePool(ctx context.Context, size, queueSize int) pond.Pool {
	// Floors at one keep admission bounded even for zero callers: a zero
	// queue capacity would mean the pool library's unbounded default.
	if size <= 0 {
		size = 1
	}
	if queueSize <= 0 {
		queueSize = 1
	}
	return pond.NewPool(size,
		pond.WithQueueSize(queueSize),
		pond.WithContext(ctx),
	)
}

// isCancellationClass reports whether an error is a shutdown or teardown
// outcome rather than a turn failure. The blocking submit rejects solely on
// pool-context cancellation or a stopped pool, and a queued closure is
// skipped when the pool context dies - all of which mean "canceled", never
// "this turn failed". A deadline is shutdown-class only when the governing
// context is already done: a provider stall past the HTTP client timeout
// surfaces as context.DeadlineExceeded while the actor context still lives,
// and that is a turn failure, not shutdown.
func isCancellationClass(ctx context.Context, err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, pond.ErrPoolStopped) {
		return true
	}
	return errors.Is(err, context.DeadlineExceeded) && ctx.Err() != nil
}

// logParkedEpisode logs one parked-admission episode. It is a package func
// var because the logging package has no observer: tests swap it to observe
// episodes while admission is still unresolved.
var logParkedEpisode = func(chatID int64, waited time.Duration) {
	log.WithInt64("chatID", chatID).
		WithInt64("waitedMs", waited.Milliseconds()).
		Warn("expensive-work admission parked: pool saturated, waiting for capacity")
}

// watchParkedAdmission is the bounded admission helper: it is started before
// the synchronous submit and joined immediately after the submit returns. It
// never submits anything and never touches actor state - only the captured
// chat identity - so a parked log line exists while admission is still
// unresolved, not after the fact.
func watchParkedAdmission(chatID int64, admissionDone, helperDone chan struct{}, start time.Time) {
	defer close(helperDone)
	timer := time.NewTimer(parkedAdmissionLogAfter)
	defer timer.Stop()
	select {
	case <-timer.C:
		logParkedEpisode(chatID, time.Since(start))
	case <-admissionDone:
	}
}

// dispatchTurn is the single pool-acquisition boundary: every expensive turn
// is submitted here and nowhere else. Handlers never see the pool, so a
// handler call can never nest a second acquisition and deadlock under
// saturation. The turn runs under the actor's turn context - the loop
// context handed in here, which derives from the supervisor context - so
// supervisor shutdown and actor cancellation both abort an in-flight turn.
// All accounting (the in-flight flag, the success report, the unwinding
// join) stays on the actor side: pond skips a queued closure entirely when
// the pool context is canceled, so a closure must never carry bookkeeping.
func (a *actor) dispatchTurn(ctx context.Context, dispatch func() error) error {
	// Defensive only: the actor loop is strictly serial, so a second
	// concurrent turn through one actor is a programming error.
	if a.turnInFlight {
		return fmt.Errorf("turn already in flight for chat %d: actor dispatch must be strictly serial", a.chatID)
	}
	// Each dispatch starts from a clean success flag: a previous turn's
	// flag must not leak into a bookkeeping-only follow-up turn (this is
	// the single reset site; it covers every dispatch path).
	a.mr.turnDispatched = false

	turnStart := time.Now()
	timed := func() error {
		log.WithInt64("chatID", a.chatID).Debug("turn started")
		err := dispatch()
		log.WithInt64("chatID", a.chatID).
			WithInt64("elapsedMs", time.Since(turnStart).Milliseconds()).
			Debug("turn finished")
		return err
	}

	if a.pool == nil {
		// No pool wired (unit tests construct actors directly): run the
		// turn inline with identical boundary semantics.
		err := timed()
		a.reportTurnSuccess(ctx, err)
		return err
	}

	a.turnInFlight = true
	defer func() { a.turnInFlight = false }()

	// The admission helper is joined as soon as the synchronous submit
	// returns; it logs at the threshold while admission is still
	// unresolved. Admission duration is logged separately from execution.
	admissionDone := make(chan struct{})
	helperDone := make(chan struct{})
	start := time.Now()
	go watchParkedAdmission(a.chatID, admissionDone, helperDone, start)

	// The closure assigns locals only. Pond skips a queued closure when the
	// pool context is canceled, so any bookkeeping inside it would be
	// silently lost; the flag and report handling above and below stay on
	// the actor goroutine.
	var runErr error
	task := a.pool.Submit(func() {
		runErr = timed()
	})
	close(admissionDone)
	<-helperDone
	a.inFlight = task

	select {
	case <-task.Done():
		a.inFlight = nil
		// The future error carries admission and teardown outcomes; the
		// turn's own error is only readable once the task is done.
		err := task.Wait()
		if err == nil {
			err = runErr
		}
		if err != nil && isCancellationClass(ctx, err) {
			log.WithInt64("chatID", a.chatID).
				WithError(err).
				WithInt64("admissionMs", time.Since(start).Milliseconds()).
				Info("expensive-work turn interrupted by shutdown")
			return context.Canceled
		}
		a.reportTurnSuccess(ctx, err)
		return err

	case <-ctx.Done():
		// The actor dies; its task aborts through the same context lineage
		// and is joined by the spawn path before the exit report is
		// delivered, so per-chat serialization holds. The dying actor
		// never joins the task here.
		log.WithInt64("chatID", a.chatID).
			WithError(ctx.Err()).
			WithInt64("admissionMs", time.Since(start).Milliseconds()).
			Info("expensive-work turn canceled with the actor")
		return context.Canceled
	}
}

// reportTurnSuccess posts the manager's successful-turn event for a
// completed turn; the emission gate is the flag the dispatching seam
// branches set, so bookkeeping-only turns never emit.
func (a *actor) reportTurnSuccess(ctx context.Context, err error) {
	if err == nil && a.mr.turnDispatched && a.events != nil {
		a.events.postSuccessTurn(ctx, a.chatID, a.generation)
	}
}
