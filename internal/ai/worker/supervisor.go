package worker

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/alitto/pond/v2"
	"github.com/hornwind/tg-harness/internal/queuepool"
)

// Job — unit of work for generic workers.
type Job func(ctx context.Context) error

type supervisorState int

const (
	supervisorCreated supervisorState = iota
	supervisorRunning
	supervisorStopping
	supervisorStopped
)

// Supervisor owns the per-chat lifecycle through a single-writer manager:
// discovery, restarts, suspension, and shutdown all run as events in one
// goroutine (see lifecycle.go). Dedicated chat actors and generic worker
// receive loops are plain goroutines; one supervisor-context pool bounds
// every finite expensive task: chat turns and generic job bodies.
//
// The public lifecycle (Start, Stop's admission cutoff, actor-spawn
// reservations, generic job insertion) is serialized by lifecycleMu; the
// manager remains the sole writer of chat records.
type Supervisor struct {
	// jobReqs carries typed generic-job requests; never closed - generic
	// workers exit on context cancellation, and a close cannot be made
	// send-safe by guards.
	jobReqs chan *jobRequest

	// genericCancels holds each live generic worker's cancel; written only
	// under the lifecycle gate, read through cancelGeneric.
	genericCancels map[int64]context.CancelFunc

	// context and sync
	cancel  context.CancelFunc
	ctx     context.Context
	wg      sync.WaitGroup
	manager *lifecycleManager

	pool pond.Pool

	lifecycleMu       sync.Mutex
	state             supervisorState
	done              chan struct{}
	idleRetireTimeout time.Duration
}

// SupervisorOptions carries every worker tunable through construction.
// The restart-policy constants (cap, window, backoff curve) remain package
// constants by design. Values come from validated configuration; the
// constructor additionally floors nonpositive sizes at 1 so it can never
// build unbounded admission even when called with zero values.
type SupervisorOptions struct {
	PoolMaxWorkers    int
	PoolQueueSize     int
	IdleRetireTimeout time.Duration
	SuspendCooldown   time.Duration
}

// NewSupervisor constructs a Supervisor with its lifecycle manager and the
// configured tunables: the expensive-work pool bounds, the actor idle
// retirement timeout, and the suspend cooldown.
func NewSupervisor(ctx context.Context, opts SupervisorOptions) *Supervisor {
	ctx, cancel := context.WithCancel(ctx)

	pool := newExpensivePool(ctx, opts.PoolMaxWorkers, opts.PoolQueueSize)

	// Floor the request channel too: a zero capacity would leave generic
	// job insertion with no buffer at all.
	requestCapacity := opts.PoolQueueSize
	if requestCapacity < 1 {
		requestCapacity = 1
	}
	s := &Supervisor{
		pool:           pool,
		jobReqs:        make(chan *jobRequest, requestCapacity),
		genericCancels: make(map[int64]context.CancelFunc),
		ctx:            ctx,
		cancel:         cancel,
		done:           make(chan struct{}),
	}
	s.manager = newLifecycleManager()
	s.manager.qPool = queuepool.GetQueuePool()
	s.manager.spawnActor = s.spawnActor
	s.manager.spawnGuard = s.reserveSpawn
	s.manager.respawnGeneric = s.respawnGenericWorker
	if opts.SuspendCooldown > 0 {
		s.manager.suspendCooldown = opts.SuspendCooldown
	}
	s.idleRetireTimeout = opts.IdleRetireTimeout

	// A cancelled parent enters the same teardown contract as an explicit
	// Stop: the watcher is not part of wg (it would wait on itself), and it
	// exits once its own Stop observes the completed teardown.
	go func() {
		<-ctx.Done()
		s.Stop()
	}()
	return s
}

// Start boots the lifecycle manager and optionally starts some generic
// workers, exactly once. It fails without side effects when the consumer
// configuration is missing: a consumer without its repository and handler
// would silently skip storage and dispatch, so refusing to start is the
// safe outcome. A second call is rejected, as is any call after shutdown
// began; goroutine starts happen under the lifecycle gate so the admission
// cutoff cannot interleave with them.
func (s *Supervisor) Start(initialGenericWorkers int) error {
	s.lifecycleMu.Lock()
	defer s.lifecycleMu.Unlock()
	if s.state == supervisorStopping || s.state == supervisorStopped || s.ctx.Err() != nil {
		return fmt.Errorf("supervisor cannot start after shutdown")
	}
	if s.state == supervisorRunning {
		return fmt.Errorf("supervisor already started")
	}
	if err := s.requireConsumerConfig(); err != nil {
		return err
	}

	s.wg.Go(func() {
		s.manager.run(s.ctx)
	})

	for i := range initialGenericWorkers {
		// Slot numbers are their own namespace now: identities are typed,
		// so a slot can never collide with a chat ID, negative or not.
		s.spawnGenericWorker(int64(i))
	}
	s.state = supervisorRunning
	return nil
}

// reserveSpawn brackets actor-goroutine starts with the lifecycle gate: a
// spawn either begins before the shutdown cutoff or is refused outright, so
// a queued timer event can never start a goroutine past cutoff.
func (s *Supervisor) reserveSpawn() (bool, func()) {
	s.lifecycleMu.Lock()
	if s.state != supervisorRunning || s.ctx.Err() != nil {
		s.lifecycleMu.Unlock()
		return false, nil
	}
	return true, func() { s.lifecycleMu.Unlock() }
}

// spawnActor launches one chat actor as a plain goroutine on a
// supervisor-derived context. The wrapper owns the actor's single exit
// report - including panics - so the manager never misses a completion.
func (s *Supervisor) spawnActor(parent context.Context, chatID int64, generation uint64) *actorHandle {
	ctx, cancel := context.WithCancel(parent)
	done := make(chan struct{})
	h := &actorHandle{id: dedicatedID(chatID), generation: generation, done: done, cancel: cancel}
	log.WithInt64("chatID", chatID).
		WithAny("generation", generation).
		Debug("actor spawned for chat")
	go func() {
		defer close(done)
		rep := func() (rep exitReport) {
			defer func() {
				if r := recover(); r != nil {
					rep = exitReport{
						chatID: chatID, generation: generation,
						reason: exitFailed, err: fmt.Errorf("actor panic: %v", r),
					}
				}
			}()
			return runChatActor(ctx, chatID, generation, s.idleRetireTimeout, s.manager, s.pool)
		}()
		err := rep.err
		if rep.reason == exitClean {
			err = nil
		}
		s.manager.reportExit(parent, dedicatedID(chatID), generation, normalizeExitError(err))
	}()
	return h
}

// JobFuture exposes a generic job's completion exactly once: the buffered
// signal closes a single time no matter how many exit paths race, and Wait
// is idempotent. Discarded futures are never delivered anywhere, so result
// delivery can never block the manager.
type JobFuture struct {
	once sync.Once
	done chan struct{}
	err  error
}

func (f *JobFuture) Done() <-chan struct{} { return f.done }
func (f *JobFuture) Wait() error           { <-f.done; return f.err }

func (f *JobFuture) resolve(err error) {
	f.once.Do(func() {
		f.err = err
		close(f.done)
	})
}

// jobRequest is a typed generic-job request: the body, its future, and the
// admission acknowledgment the submitting caller awaits. ackErr is written
// before ackDone closes, so the caller reads it race-free.
type jobRequest struct {
	job     Job
	future  *JobFuture
	ackDone chan struct{}
	ackErr  error
}

func newJobRequest(job Job) *jobRequest {
	return &jobRequest{
		job:     job,
		future:  &JobFuture{done: make(chan struct{})},
		ackDone: make(chan struct{}),
	}
}

func (r *jobRequest) acknowledge(err error) {
	r.ackErr = err
	close(r.ackDone)
}

// insertJobRequest runs the state check and the bounded send under the
// lifecycle gate: a request is either admitted before the shutdown cutoff
// or rejected - never a send racing teardown. Successful insertion is the
// admission linearization point; the handoff, the pool submission, and the
// acknowledgment wait happen without the gate. A full request channel
// rejects with an observable error instead of blocking with the gate held.
func (s *Supervisor) insertJobRequest(req *jobRequest) error {
	s.lifecycleMu.Lock()
	if s.state != supervisorRunning || s.ctx.Err() != nil {
		s.lifecycleMu.Unlock()
		return errors.New("supervisor is not accepting jobs: it is not running or is shutting down")
	}
	select {
	case s.jobReqs <- req:
		s.lifecycleMu.Unlock()
		return nil
	default:
		s.lifecycleMu.Unlock()
		return fmt.Errorf("generic job queue is full (%d pending): retry when a worker frees capacity", cap(s.jobReqs))
	}
}

// SubmitJob submits a generic job and discards its result future. The job's
// outcome surfaces only through the worker's telemetry log; callers that
// need the outcome use SubmitJobWithResult. Admitted-before-cutoff work may
// be canceled unexecuted: shutdown cancels rather than drains.
func (s *Supervisor) SubmitJob(job Job) error {
	return s.insertJobRequest(newJobRequest(job))
}

// SubmitJobWithResult submits a generic job and returns its future after
// the admission acknowledgment resolves. The acknowledgment is awaited
// WITHOUT the gate and is woken by supervisor cancellation: an immediate
// not-running or full-channel rejection returns an error right away; a
// pool-level admission failure (stopped pool, or a queued body skipped at
// shutdown) returns the infrastructure error with the dependency sentinel
// preserved. A returned future resolves exactly once with the job's own
// outcome - success, returned error, recovered panic, or cancellation.
func (s *Supervisor) SubmitJobWithResult(job Job) (*JobFuture, error) {
	req := newJobRequest(job)
	if err := s.insertJobRequest(req); err != nil {
		return nil, err
	}
	select {
	case <-req.ackDone:
		if req.ackErr != nil {
			return nil, req.ackErr
		}
		return req.future, nil
	case <-s.ctx.Done():
		// Shutdown while the request was queued or parked: cancel the
		// request path, resolve the future, and surface the admission
		// error. The worker resolves any already-admitted body separately.
		req.future.resolve(s.ctx.Err())
		return nil, s.ctx.Err()
	}
}

// Stop shuts the supervisor down: cancel-not-drain. The first caller
// rejects admissions and cancels the supervisor context under the lifecycle
// gate - which releases actors parked on pool admission, cancels in-flight
// expensive tasks through their derived contexts, and unblocks every actor
// wait - then joins the manager (which joins all chat actors) and the
// generic loops, then stops and awaits the pool. Every later or concurrent
// caller awaits the SAME completed teardown through the done channel; the
// teardown body runs exactly once. Work already dequeued or admitted before
// the cutoff may be canceled without executing: the dequeuing owner owns an
// item from the dequeue instant, and a canceled item is dropped, not rerun.
// A parent cancellation enters this same contract through the constructor's
// watcher.
func (s *Supervisor) Stop() {
	s.lifecycleMu.Lock()
	first := s.state == supervisorCreated || s.state == supervisorRunning
	if first {
		s.state = supervisorStopping
		s.cancel()
	}
	s.lifecycleMu.Unlock()

	if !first {
		<-s.done
		return
	}

	s.wg.Wait()
	s.pool.StopAndWait()

	s.lifecycleMu.Lock()
	s.state = supervisorStopped
	s.lifecycleMu.Unlock()
	close(s.done)
}

// requireConsumerConfig rejects a Start call whose consumer configuration
// is missing any capability the consumers need, before any goroutine is
// spawned.
func (s *Supervisor) requireConsumerConfig() error {
	cfg := GetConsumerConfig()
	if cfg == nil {
		return fmt.Errorf("consumer configuration is not set: call SetConsumerConfig with a repository before Start")
	}
	if cfg.Repository == nil {
		return fmt.Errorf("consumer configuration has no repository: SetConsumerConfig must carry a non-nil repository before Start")
	}
	if cfg.Handler == nil || cfg.RecoverAccumulationAck == nil {
		return fmt.Errorf("consumer configuration requires handler and accumulation recovery callback before Start")
	}
	return nil
}

// spawnGenericWorker runs a generic worker as a plain resident goroutine -
// never a pool task, which would occupy a slot for the worker's lifetime.
// The worker owns a cancellable context derived from the supervisor's, so
// one slot can be stopped without touching its siblings. Each received job
// body is a finite task on the shared expensive-work pool. Only the
// goroutine's ACTUAL return posts a worker-exit event - job errors and
// panics are job results and never kill the worker.
func (s *Supervisor) spawnGenericWorker(slot int64) {
	// Callers hold the lifecycle gate (Start or a respawn reservation).
	wctx, wcancel := context.WithCancel(s.ctx)
	if old, ok := s.genericCancels[slot]; ok {
		// A respawn replaces the slot's cancel; releasing the dead child
		// context here keeps nothing lingering until Stop.
		old()
	}
	s.genericCancels[slot] = wcancel
	id := genericID(slot)
	s.wg.Go(func() {
		workerErr := func() (err error) {
			defer func() {
				if r := recover(); r != nil {
					err = fmt.Errorf("generic worker panic: %v", r)
				}
			}()
			return s.genericLoop(wctx, id)
		}()
		// The report blocks until delivered or the supervisor context
		// dies; a dropped report would lose the worker's completion.
		s.manager.reportExit(s.ctx, id, 0, normalizeExitError(workerErr))
	})
}

// cancelGeneric stops exactly one generic slot. The slot's replacement
// arrives through the exit event, never here.
func (s *Supervisor) cancelGeneric(slot int64) bool {
	s.lifecycleMu.Lock()
	defer s.lifecycleMu.Unlock()
	c, ok := s.genericCancels[slot]
	if ok {
		c()
	}
	return ok
}

// respawnGenericWorker replaces one generic slot through the generic path:
// never a dedicated actor, never a chat queue lookup. The reservation
// rechecks the cutoff, so Stop during a replacement spawns nothing.
func (s *Supervisor) respawnGenericWorker(id workerID) {
	ok, release := s.reserveSpawn()
	if !ok {
		log.WithString("workerKind", "generic").
			WithInt64("slot", id.slot).
			Warn("generic worker replacement refused: past the admission cutoff")
		return
	}
	defer release()
	s.spawnGenericWorker(id.slot)
}

func (s *Supervisor) genericLoop(wctx context.Context, id workerID) error {
	for {
		select {
		case <-wctx.Done():
			return wctx.Err()
		case req, ok := <-s.jobReqs:
			if !ok {
				return nil
			}
			s.runJobRequest(id, req)
		}
	}
}

// runJobRequest executes one request's body as a finite pool task, resolves
// its future exactly once, and acknowledges the submitter as soon as the
// admission outcome is known. Infrastructure failures (stopped pool, or a
// queued body skipped on the cancelled pool context) are admission errors;
// a recovered job panic is a job outcome. The job-result event is telemetry
// only - it never mutates lifecycle state.
func (s *Supervisor) runJobRequest(id workerID, req *jobRequest) {
	var runErr error
	task := s.pool.Submit(func() { runErr = req.job(s.ctx) })
	// finish resolves and reports the request's outcome. The closure's
	// captured result is read ONLY when the future resolved through the
	// callback: a context-cancelled future can resolve while the closure
	// still runs, so reading runErr then would race the worker.
	finish := func() {
		taskErr := task.Wait()
		jobErr := taskErr
		if taskErr == nil || errors.Is(taskErr, pond.ErrPanic) {
			// Nil means the callback ran to completion; a panic error means
			// the job body itself panicked after admission.
			jobErr = firstError(taskErr, runErr)
		}
		req.future.resolve(jobErr)
		s.manager.postEvent(s.ctx, managerEvent{kind: eventJobResult, id: id, err: jobErr})
	}
	select {
	case <-task.Done():
		// Resolved at submission time: an infrastructure error (stopped
		// pool, or a queued body skipped on the cancelled pool context), or
		// a job body that finished before the peek. Both decide the
		// acknowledgment immediately; a recovered panic is a job outcome,
		// not an admission rejection.
		taskErr := task.Wait()
		infra := taskErr
		if taskErr == nil || errors.Is(taskErr, pond.ErrPanic) {
			infra = nil
		}
		req.acknowledge(infra)
		finish()
		return
	default:
		req.acknowledge(nil)
	}
	<-task.Done()
	finish()
}

func firstError(errs ...error) error {
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}
