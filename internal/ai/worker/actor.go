package worker

import (
	"context"
	"strconv"
	"time"

	"github.com/alitto/pond/v2"
	"github.com/hornwind/tg-harness/internal/queuepool"
)

// Recovery retry bounds: a transient committed-ack failure retries with
// bounded, cancellation-aware intervals; a hard failure blocks normal work.
// The interval is a variable so tests can shorten it.
const recoveryRetryLimit = 10

var recoveryRetryInterval = 500 * time.Millisecond

type exitReason int

const (
	exitClean exitReason = iota // idle retirement or shutdown cancellation
	exitFailed
)

// exitReport is the actor's single completion report, classified by the
// actor itself; the spawn wrapper delivers it through the manager's one
// exit-report boundary.
type exitReport struct {
	chatID     int64
	generation uint64
	reason     exitReason
	err        error
}

// actorEvents is the manager boundary an actor reports expensive-turn
// successes through. Exits go through the spawn wrapper instead; there is
// exactly one exit report per actor run.
type actorEvents interface {
	postSuccessTurn(ctx context.Context, chatID int64, generation uint64)
}

// actor owns ALL per-chat mutable state. Exactly one goroutine runs
// actor.run; nothing else touches these fields - no locks.
type actor struct {
	chatID     int64
	generation uint64
	events     actorEvents
	queue      *queuepool.ChatQueue
	mr         *MessageRuler

	checkTimer *time.Timer
	idleTimer  *time.Timer
	idleCh     <-chan time.Time

	// pool is the supervisor-owned expensive-work pool, wired at spawn; nil
	// runs turns inline (unit tests construct actors directly). inFlight is
	// the turn task still unwinding after an actor-side cancellation; the
	// spawn path joins it before the exit report is delivered.
	pool     pond.Pool
	inFlight pond.Task

	turnInFlight  bool
	pendingOutput bool // false until the retained-output retry change wires it

	// idleTimeout defaults to the standard retirement window; tests set it BEFORE run
	// starts (never mutated afterwards).
	idleTimeout time.Duration
}

// run is the chat actor main loop: recover leftover storage work, then
// select over poll, trigger, accumulation-check, idle, and cancellation.
// It returns exactly one exit report; it never sleeps directly.
func (a *actor) run(ctx context.Context) exitReport {
	if a.idleTimeout <= 0 {
		// Default retirement window when no configured timeout was
		// injected; the supervisor always passes the configured value.
		a.idleTimeout = 10 * time.Minute
	}

	// Recovery runs first, before dequeue, timers, expiry, cleanup, or any
	// snapshot: leftover committed intents must complete without new traffic.
	if rep := a.recover(ctx); rep != nil {
		return *rep
	}

	pollTicker := time.NewTicker(500 * time.Millisecond)
	defer pollTicker.Stop()

	checkTimer := time.NewTimer(a.mr.backoff.NextBackOff())
	defer checkTimer.Stop()
	a.checkTimer = checkTimer

	for {
		select {
		case <-ctx.Done():
			return a.exitCanceled()

		case <-pollTicker.C:
			if !a.queue.Inputs.IsEmpty() {
				if rep := a.processTurn(ctx); rep != nil {
					return *rep
				}
				continue
			}
			a.quietPass()

		case <-a.mr.triggerCh:
			// Priority processing for interactive message types. A token
			// with an empty queue is stale: the idle predicate consults the
			// queue, not tokens, so a stale token never blocks retirement.
			if !a.queue.Inputs.IsEmpty() {
				if rep := a.processTurn(ctx); rep != nil {
					return *rep
				}
				continue
			}
			a.quietPass()

		case <-checkTimer.C:
			if a.queue.Inputs.IsEmpty() {
				// A turn may start here: disarm conservatively; the next
				// quiet pass re-arms if nothing ran.
				a.disarmIdle()
				if err := a.dispatchTurn(ctx, func() error { return a.mr.checkAccumulation(ctx) }); err != nil {
					log.WithInt64("chatID", a.chatID).
						WithError(err).
						Warn("accumulation check failed")
					if ctx.Err() != nil {
						return a.exitCanceled()
					}
				}
			}
			rearmTimer(checkTimer, a.mr.backoff)

		case <-a.idleCh:
			if a.idle() {
				log.WithInt64("chatID", a.chatID).
					WithAny("generation", a.generation).
					Info("actor retiring: chat fully idle")
				return exitReport{chatID: a.chatID, generation: a.generation, reason: exitClean}
			}
			// Activity arrived between arming and firing: re-arm on the
			// next quiet pass.
			a.disarmIdle()
		}
	}
}

// processTurn runs one message turn. Any processed message is activity:
// the retirement timer disarms for the whole dispatch. A turn that returned
// with a dead context reports a shutdown exit: the turn's pool closure may
// still be clearing its retained-output flag, and exiting before any
// further loop pass guarantees no actor-side read races that write (the
// spawn path joins the closure before the exit report is delivered).
func (a *actor) processTurn(ctx context.Context) *exitReport {
	a.disarmIdle()
	if err := a.dispatchTurn(ctx, func() error { return a.mr.msgRuler(ctx) }); err != nil {
		log.WithInt64("chatID", a.chatID).
			WithError(err).
			Warn("message turn failed")
		if ctx.Err() != nil {
			rep := a.exitCanceled()
			return &rep
		}
	}
	return nil
}

// exitCanceled reports the clean shutdown exit every cancellation path
// shares; shutdown cancellation is never a failure.
func (a *actor) exitCanceled() exitReport {
	log.WithInt64("chatID", a.chatID).
		WithAny("generation", a.generation).
		Info("actor exiting clean: context canceled")
	return exitReport{chatID: a.chatID, generation: a.generation, reason: exitClean}
}

// dispatchTurn (see pool.go) is the single expensive-turn boundary; it was
// extracted there together with the pool submission.

// quietPass runs when a wake-up found nothing to do. The accumulation read
// is a bucket access, so it runs only here - on quiet passes with an empty
// queue and no running turn - never on every poll tick under traffic.
func (a *actor) quietPass() {
	if a.idle() {
		a.armIdle()
		return
	}
	a.disarmIdle()
}

// armIdle arms the retirement timer once: a pending timer keeps its
// deadline. The quiet pass runs on every poll tick, so re-arming there
// would push the deadline out forever and no timeout longer than the poll
// interval would ever fire.
func (a *actor) armIdle() {
	if a.idleCh != nil {
		return
	}
	a.idleTimer = time.NewTimer(a.idleTimeout)
	a.idleCh = a.idleTimer.C
}

// disarmIdle cancels a pending retirement; the next quiet pass re-arms.
func (a *actor) disarmIdle() {
	if a.idleTimer != nil {
		a.idleTimer.Stop()
	}
	a.idleCh = nil
}

// idle is the full retirement predicate: every clause must hold. A chat
// with a deliverable answer pending is never retired - the answer would be
// lost outside shutdown.
func (a *actor) idle() bool {
	return a.queue.Inputs.IsEmpty() &&
		!a.turnInFlight &&
		!a.pendingOutput &&
		!a.hasAccumulation()
}

// hasAccumulation reports whether any accumulation record exists for the
// chat. A storage error counts as "has accumulation": retiring on a failed
// read could drop buffered conversation.
func (a *actor) hasAccumulation() bool {
	cfg := GetConsumerConfig()
	if cfg == nil || cfg.Repository == nil {
		return false
	}
	ctxBkt, err := cfg.Repository.GetCtxBucket(strconv.FormatInt(a.chatID, 10))
	if err != nil {
		return true
	}
	accumulated, err := ctxBkt.GetCurrentContext("accumulation")
	if err != nil {
		return true
	}
	return len(accumulated) > 0
}

// recover completes a leftover accumulation acknowledgment intent before
// any normal work. Transient committed-ack failures retry idempotently
// with bounded, cancellation-aware intervals; a canceled recovery exits
// clean (the next actor run owns the retry); a hard failure blocks normal
// work and retains the storage records.
func (a *actor) recover(ctx context.Context) *exitReport {
	cfg := GetConsumerConfig()
	if cfg == nil || cfg.RecoverAccumulationAck == nil {
		return nil
	}
	for attempt := 0; ; attempt++ {
		err := cfg.RecoverAccumulationAck(ctx, a.chatID)
		if err == nil {
			return nil
		}
		if ctx.Err() != nil {
			log.WithInt64("chatID", a.chatID).
				WithError(err).
				Info("recovery canceled: exiting clean; the next actor run owns the retry")
			return &exitReport{chatID: a.chatID, generation: a.generation, reason: exitClean}
		}
		if attempt >= recoveryRetryLimit {
			log.WithInt64("chatID", a.chatID).
				WithInt("attempts", attempt+1).
				WithError(err).
				Error("recovery failed: actor exits failed, records retained")
			return &exitReport{chatID: a.chatID, generation: a.generation, reason: exitFailed, err: err}
		}
		log.WithInt64("chatID", a.chatID).
			WithInt("attempt", attempt).
			WithError(err).
			Warn("recovery failed, retrying")
		select {
		case <-ctx.Done():
		case <-time.After(recoveryRetryInterval):
		}
	}
}

// runChatActor builds and runs the chat actor. The returned report maps
// onto the manager's exit boundary: clean -> nil error, failed -> the
// classified error.
func runChatActor(ctx context.Context, chatID int64, generation uint64, idleTimeout time.Duration, events actorEvents, pool pond.Pool) exitReport {
	triggerCh := make(chan struct{}, 1)
	defer close(triggerCh)

	mr, err := NewMessageRuler(chatID, triggerCh)
	if err != nil {
		// A clean non-start: the queue vanished between discovery and
		// actor start; the next discovery pass re-admits the chat.
		log.WithInt64("chatID", chatID).
			WithError(err).
			Info("actor not started")
		return exitReport{chatID: chatID, generation: generation, reason: exitClean}
	}

	a := &actor{
		chatID:      chatID,
		generation:  generation,
		events:      events,
		queue:       mr.queue,
		mr:          mr,
		idleTimeout: idleTimeout,
		pool:        pool,
	}
	// Every output offer the ruler makes now runs the actor's retaining
	// retry: a full output queue retains the completed carriage instead of
	// discarding work that already ran.
	mr.offer = a.offerWithRetry
	// Join a turn still unwinding after actor exit: the exit report must
	// not enable a replacement while older side-effecting work for this
	// chat is still live. The task resolves through its context lineage
	// (supervisor and actor both derive it), so the wait is bounded.
	defer func() {
		if a.inFlight != nil {
			if err := a.inFlight.Wait(); err != nil {
				log.WithError(err).Debug("in-flight turn finished with error during actor exit")
			}
		}
	}()
	return a.run(ctx)
}
