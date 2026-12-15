package memory

import (
	"container/heap"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Defaults mirroring the journal configuration block; a zero field means
// "not wired", never "unlimited".
const (
	defaultWorkerConcurrency = 4
	defaultRetryBase         = 30 * time.Second
	defaultRetryCap          = 10 * time.Minute
	defaultMaxAttempts       = 5
	defaultJobTimeout        = 15 * time.Minute
	deleteRetryAttempts      = 3
)

// jobRef is the scheduler's in-memory handle to a durable pending row.
// The journal is the source of truth; these are caches rebuilt from
// Submit signals, retries, and the startup scan. DueAt carries the
// row's next_attempt_at: while it is in the future the job is in backoff
// and occupies neither a worker nor the round-robin ring.
type jobRef struct {
	UUID     string
	Sequence uint64
	DueAt    time.Time
}

// chatState is one chat's scheduling state: its FIFO of pending rows
// ordered by durable sequence, whether a job is in-flight, and whether
// the chat is blocked (durable needs-reconciliation/corrupt row, or
// locally after a failed or ambiguous commit).
type chatState struct {
	queue    []jobRef // sorted by Sequence ascending; head only is dispatchable
	inFlight bool
	blocked  bool
}

// dueJob is one backoff wake-up. The heap is only a wake-up schedule:
// dispatch truth lives in the queued jobRef's DueAt, so stale entries
// (the row already dispatched or deleted) are harmless.
type dueJob struct {
	dueAt  time.Time
	chatID int64
	uuid   string
}

type dueHeap []dueJob

func (h dueHeap) Len() int { return len(h) }
func (h dueHeap) Less(i, j int) bool {
	if !h[i].dueAt.Equal(h[j].dueAt) {
		return h[i].dueAt.Before(h[j].dueAt)
	}
	if h[i].chatID != h[j].chatID {
		return h[i].chatID < h[j].chatID
	}
	return h[i].uuid < h[j].uuid
}
func (h dueHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *dueHeap) Push(x any)   { *h = append(*h, x.(dueJob)) }
func (h *dueHeap) Pop() any     { old := *h; n := len(old); it := old[n-1]; *h = old[:n-1]; return it }
func (h dueHeap) peek() (dueJob, bool) {
	if len(h) == 0 {
		return dueJob{}, false
	}
	return h[0], true
}

// SchedulerConfig carries the parsed journal settings this package
// consumes.
type SchedulerConfig struct {
	WorkerConcurrency int
	RetryBase         time.Duration
	RetryCap          time.Duration
	MaxAttempts       int
	JobTimeout        time.Duration
}

// scheduler runs the bounded fair cross-chat worker pool on service-owned
// goroutines (never the shared agent pool). Exactly one dispatcher
// goroutine picks work; each picked job runs on its own plain goroutine
// bounded by the workers semaphore.
//
// Concurrency map — every shared field has one writer class and a
// happens-before edge through mu or a channel:
//   - chats / ring / due / shutting / inflightJobs / idleCh: mutated only
//     under mu by the dispatcher (pick), workers (jobDone epilogue,
//     requeueForRetry), and external signalers (enqueue, blockChat).
//   - chatState.inFlight: set true by the dispatcher's pick, set false by
//     the owning worker's jobDone — ordered by mu.
//   - wake: buffered(1) signal; senders never block, the dispatcher's
//     select provides the receive edge.
//   - workers: counting semaphore; the dispatcher's send acquires a slot
//     and the worker's defer receive releases it, pairing directly with a
//     blocked acquire. While every slot is busy the acquisition waits in
//     a select that also watches haltCh and the shutdown context, so it
//     stays interruptible by shutdown instead of parking the dispatcher.
//   - haltCh: never sent on, only closed — exactly once, under mu, when
//     shutting flips true; received only by the dispatcher's acquisition
//     select.
//   - shutdownCtx: created at construction; canceled by the close path's
//     grace watcher at drain-grace expiry — the watcher arms before
//     StopScheduling, so cancellation can fire while StopScheduling is
//     still waiting on dispatchDone. Workers read it via context
//     (internally synchronized). dispatchDone: closed by the
//     dispatcher's exit, awaited by StopScheduling.
//   - gate: set once by the service constructor before start launches
//     any goroutine (the dispatch goroutine launch is the happens-before
//     edge); workers read it inside runJob only.
type scheduler struct {
	engine EnginePort
	store  JournalStore
	log    *logging.Logger
	cfg    SchedulerConfig
	gate   *mutationGate

	mu       sync.Mutex
	chats    map[int64]*chatState
	ring     []int64 // round-robin order of chats eligible for dispatch
	due      dueHeap // wake-up schedule for backoff waits
	wake     chan struct{}
	workers  chan struct{}
	shutting bool
	haltCh   chan struct{} // closed once when shutting flips true; interrupts slot acquisition
	started  bool

	inflightJobs int
	idleCh       chan struct{} // closed when inflightJobs reaches zero

	shutdownCtx    context.Context
	shutdownCancel context.CancelFunc
	dispatchDone   chan struct{}
}

// newScheduler builds the scheduler and normalizes zero configuration
// fields to the journal defaults. It launches nothing; start does.
func newScheduler(engine EnginePort, store JournalStore, cfg SchedulerConfig) *scheduler {
	if cfg.WorkerConcurrency <= 0 {
		cfg.WorkerConcurrency = defaultWorkerConcurrency
	}
	if cfg.RetryBase <= 0 {
		cfg.RetryBase = defaultRetryBase
	}
	if cfg.RetryCap <= 0 {
		cfg.RetryCap = defaultRetryCap
	}
	if cfg.RetryCap < cfg.RetryBase {
		cfg.RetryCap = cfg.RetryBase
	}
	if cfg.MaxAttempts <= 0 {
		cfg.MaxAttempts = defaultMaxAttempts
	}
	if cfg.JobTimeout <= 0 {
		cfg.JobTimeout = defaultJobTimeout
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &scheduler{
		engine:         engine,
		store:          store,
		log:            logging.GetLogger().WithString("component", "graphmemory-scheduler"),
		cfg:            cfg,
		chats:          make(map[int64]*chatState),
		wake:           make(chan struct{}, 1),
		haltCh:         make(chan struct{}),
		workers:        make(chan struct{}, cfg.WorkerConcurrency),
		shutdownCtx:    ctx,
		shutdownCancel: cancel,
		dispatchDone:   make(chan struct{}),
	}
}

// start launches the dispatcher goroutine exactly once.
func (s *scheduler) start() {
	s.mu.Lock()
	if s.started {
		s.mu.Unlock()
		return
	}
	s.started = true
	s.mu.Unlock()
	go s.run()
}

func (s *scheduler) signalWake() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *scheduler) ringAppendLocked(chatID int64) {
	if slices.Contains(s.ring, chatID) {
		return
	}
	s.ring = append(s.ring, chatID)
}

func (s *scheduler) ringRemoveLocked(chatID int64) {
	if i := slices.Index(s.ring, chatID); i >= 0 {
		s.ring = slices.Delete(s.ring, i, i+1)
	}
}

func (s *scheduler) chatStateLocked(chatID int64) *chatState {
	cs := s.chats[chatID]
	if cs == nil {
		cs = &chatState{}
		s.chats[chatID] = cs
	}
	return cs
}

// enqueue records a pending row for its chat, inserted by durable
// sequence so arrival order, clock, and UUID never influence FIFO order.
// Called by the admission notifier and the startup adoption seam. A
// duplicate UUID signal is ignored: the durable claim is the second line
// of defense against double dispatch.
func (s *scheduler) enqueue(chatID int64, uuid string, sequence uint64, nextAttemptAt time.Time) {
	s.mu.Lock()
	cs := s.chatStateLocked(chatID)
	if slices.ContainsFunc(cs.queue, func(j jobRef) bool { return j.UUID == uuid }) {
		s.mu.Unlock()
		return
	}
	ref := jobRef{UUID: uuid, Sequence: sequence, DueAt: nextAttemptAt}
	i := 0
	for i < len(cs.queue) && cs.queue[i].Sequence <= sequence {
		i++
	}
	cs.queue = slices.Insert(cs.queue, i, ref)
	if nextAttemptAt.After(time.Now()) {
		heap.Push(&s.due, dueJob{dueAt: nextAttemptAt, chatID: chatID, uuid: uuid})
	} else if !cs.blocked && !cs.inFlight {
		s.ringAppendLocked(chatID)
	}
	s.mu.Unlock()
	s.signalWake()
}

// Admitted is the admission-notifier seam: a confirmed admission commits
// the pending row, so it becomes schedulable immediately.
func (s *scheduler) Admitted(chatID int64, uuid string, sequence uint64) {
	s.enqueue(chatID, uuid, sequence, time.Time{})
}

// blockChat blocks a chat locally: no dispatch, no Submit. Durable
// blocking is the presence of a needs-reconciliation or corrupt row; this
// registry mirrors it (and locally ambiguous commits) for the admission
// and gate callers. Unblocking happens at runtime through
// unblockChatIfReconciled once the chat holds no durable row that
// requires reconciliation, with the startup scan as the fallback.
func (s *scheduler) blockChat(chatID int64) {
	s.mu.Lock()
	cs := s.chatStateLocked(chatID)
	cs.blocked = true
	s.ringRemoveLocked(chatID)
	s.mu.Unlock()
	s.log.WithInt64("chat_id", chatID).Warn("chat blocked for memory mutations pending reconciliation")
}

// MutationsBlocked reports whether Submit and same-chat mutations must be
// refused for this chat. Reads are unaffected.
func (s *scheduler) MutationsBlocked(chatID int64) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	cs := s.chats[chatID]
	return cs != nil && cs.blocked
}

// unblockChatIfReconciled lifts a chat's local block only when the chat
// holds no durable row that requires reconciliation. The blocked flag is
// a single bool shared by every blocking cause, so a worker quarantine
// installed while the chat was blocked must survive this lift: the
// durable per-chat scan runs under the scheduler lock (bounded by the
// per-chat retention limit, and deadlock-free because the store never
// takes the scheduler lock) and a needs-reconciliation or corrupt row
// keeps the flag set. When the flag clears, the chat is re-admitted to
// the dispatch ring when it holds queued rows — enqueue skips ring
// admission for blocked chats, so without this the rows adopted right
// after a lift would stall outside the ring — and the dispatcher is
// woken. Returns whether the chat is unblocked on return; calling it on
// an unblocked chat is a no-op returning true.
func (s *scheduler) unblockChatIfReconciled(chatID int64) bool {
	s.mu.Lock()
	cs := s.chats[chatID]
	if cs == nil || !cs.blocked {
		s.mu.Unlock()
		return true
	}
	blocking, err := chatHoldsBlockingRow(s.store, chatID)
	if err != nil {
		// The scan could not establish durable truth; keeping the block
		// is the safe side: the next startup scan reclassifies.
		s.mu.Unlock()
		s.log.WithInt64("chat_id", chatID).WithError(err).
			Warn("chat block lift refused: the durable reconciliation scan failed; the chat stays blocked")
		return false
	}
	if blocking {
		s.mu.Unlock()
		s.log.WithInt64("chat_id", chatID).
			Warn("chat block lift refused: a durable row still requires reconciliation")
		return false
	}
	cs.blocked = false
	reRing := !cs.inFlight && len(cs.queue) > 0
	if reRing {
		s.ringAppendLocked(chatID)
	}
	s.mu.Unlock()
	if reRing {
		s.signalWake()
	}
	s.log.WithInt64("chat_id", chatID).Info("chat unblocked: no durable row requires reconciliation")
	return true
}

// chatHoldsBlockingRow reports whether the chat retains a row that must
// keep mutations refused: one that fails to decode (corrupt or unknown
// version), carries a group other than its chat bucket, or is in state
// needs-reconciliation. The rule mirrors the durable admission guard so
// the in-memory flag and the storage verdict never disagree — a chat
// whose block was lifted while admission would still refuse it durably
// would present two contradictory truths. The scan is bounded by the
// per-chat retention limit, so full iteration is cheap; rows are visited
// to completion rather than early-stopped to keep scan errors
// unambiguous.
func chatHoldsBlockingRow(store JournalStore, chatID int64) (bool, error) {
	canonicalGroup := fmt.Sprintf("%d", chatID)
	blocking := false
	err := store.ForEachChatJournalRow(chatID, func(key string, raw []byte) error {
		if raw == nil {
			return nil // nested buckets are not rows
		}
		row, decodeErr := bboltstor.DecodeJournalRow(key, raw)
		switch {
		case decodeErr != nil:
			blocking = true
		case row.Group != canonicalGroup:
			blocking = true
		case row.State == bboltstor.JournalStateNeedsReconciliation:
			blocking = true
		}
		return nil
	})
	if err != nil {
		return false, err
	}
	return blocking, nil
}

// run is the dispatcher loop: pick due work round-robin, claim a worker
// slot, durably claim the row, hand the job to a worker goroutine. It
// exits when shutdown begins (StopScheduling) or the shutdown context is
// canceled; both happen only after dispatch was halted.
func (s *scheduler) run() {
	defer close(s.dispatchDone)
	for {
		// The loop ends when dispatch halting sets the flag or the
		// shutdown context is canceled; anything else would spin on
		// instantly-returning waits or sleep past the halt.
		s.mu.Lock()
		stop := s.shutting || s.shutdownCtx.Err() != nil
		s.mu.Unlock()
		if stop {
			return
		}
		job, chatID, ok := s.pick()
		if ok {
			// Acquire a worker slot. The wait honors both stop conditions
			// the loop top checks, so a shutdown that begins mid-wait
			// drops the picked job back to the queue instead of parking
			// the dispatcher (and the close path behind it) until a
			// worker returns — which can take as long as the job timeout.
			var acquired bool
			select {
			case s.workers <- struct{}{}:
				acquired = true
			case <-s.haltCh:
			case <-s.shutdownCtx.Done():
			}
			s.mu.Lock()
			stop := s.shutting || s.shutdownCtx.Err() != nil
			if stop {
				s.undoPickLocked(chatID, job)
			}
			s.mu.Unlock()
			if stop {
				if acquired {
					<-s.workers
				}
				return
			}
			go func() {
				defer func() {
					<-s.workers
					s.jobDone(chatID)
				}()
				s.runJob(chatID, job)
			}()
			continue
		}
		s.awaitNext()
	}
}

// pick selects the next dispatchable job under mu: admit fired due
// timers, then walk the round-robin ring for an unblocked, idle chat
// whose head row is due. Chats that are stale, blocked, in-flight, or
// whose head is in backoff leave the ring (the due timer or the worker's
// completion re-adds them), preserving the others' relative order.
func (s *scheduler) pick() (jobRef, int64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.shutting {
		return jobRef{}, 0, false
	}
	now := time.Now()
	for len(s.due) > 0 {
		next, _ := s.due.peek()
		if next.dueAt.After(now) {
			break
		}
		fired := heap.Pop(&s.due).(dueJob)
		if cs := s.chats[fired.chatID]; cs != nil && !cs.blocked && !cs.inFlight && len(cs.queue) > 0 {
			s.ringAppendLocked(fired.chatID)
		}
	}
	for len(s.ring) > 0 {
		chatID := s.ring[0]
		s.ring = s.ring[1:]
		cs := s.chats[chatID]
		if cs == nil || cs.blocked || cs.inFlight || len(cs.queue) == 0 {
			continue
		}
		if cs.queue[0].DueAt.After(now) {
			// Head in backoff: the due heap re-adds the chat when its
			// timer fires; a future-DueAt head always has a live entry.
			continue
		}
		job := cs.queue[0]
		cs.queue = cs.queue[1:]
		cs.inFlight = true
		s.inflightJobs++
		return job, chatID, true
	}
	return jobRef{}, 0, false
}

// undoPickLocked restores a picked job that could not launch because
// shutdown began while the dispatcher waited for a worker slot.
func (s *scheduler) undoPickLocked(chatID int64, job jobRef) {
	if cs := s.chats[chatID]; cs != nil {
		cs.queue = slices.Insert(cs.queue, 0, job)
		cs.inFlight = false
	}
	s.inflightJobs--
	if s.inflightJobs == 0 && s.idleCh != nil {
		close(s.idleCh)
		s.idleCh = nil
	}
}

// awaitNext sleeps until the nearest due timer, a wake signal, or
// shutdown. It never sleeps when a due entry is already ripe.
func (s *scheduler) awaitNext() {
	s.mu.Lock()
	var timer *time.Timer
	if next, ok := s.due.peek(); ok {
		if wait := time.Until(next.dueAt); wait > 0 {
			timer = time.NewTimer(wait)
		} else {
			s.mu.Unlock()
			return
		}
	}
	wake, done := s.wake, s.shutdownCtx.Done()
	s.mu.Unlock()
	if timer == nil {
		select {
		case <-wake:
		case <-done:
		}
		return
	}
	defer timer.Stop()
	select {
	case <-wake:
	case <-timer.C:
	case <-done:
	}
}

// jobDone is the worker epilogue: release the per-chat claim and re-ring
// the chat when more immediately-due work remains.
func (s *scheduler) jobDone(chatID int64) {
	s.mu.Lock()
	if cs := s.chats[chatID]; cs != nil {
		cs.inFlight = false
		if !cs.blocked && len(cs.queue) > 0 && !cs.queue[0].DueAt.After(time.Now()) {
			s.ringAppendLocked(chatID)
		}
	}
	s.inflightJobs--
	if s.inflightJobs == 0 && s.idleCh != nil {
		close(s.idleCh)
		s.idleCh = nil
	}
	s.mu.Unlock()
	s.signalWake()
}

// runJob performs one claimed job: establish the durable head of the chat,
// durably claim the row, build the request envelope, invoke AddEpisode
// under a per-job timeout derived from the shutdown context, hold the
// per-chat claim until the call returns and callbacks quiesce, then apply
// the retry decision table from a fresh reread of the row.
func (s *scheduler) runJob(chatID int64, job jobRef) {
	now := time.Now().UTC()
	head, err := durablePendingHead(s.store, chatID)
	if err != nil {
		s.log.WithInt64("chat_id", chatID).
			WithString("uuid", job.UUID).
			WithAny("sequence", job.Sequence).
			WithError(err).
			Error("durable pending-row scan failed before the claim; no engine call is made and the chat is blocked locally")
		s.blockChat(chatID)
		return
	}
	switch {
	case head == nil:
		// The in-memory reference is stale: the durable journal holds no
		// pending row for this chat. Re-enqueueing the reference would
		// resurrect a row that no longer exists and redispatch forever, so
		// the reference is dropped instead. This is also what heals a
		// duplicate admission signal arriving after its row completed.
		s.log.WithInt64("chat_id", chatID).
			WithString("uuid", job.UUID).
			WithAny("sequence", job.Sequence).
			Warn("picked job has no durable pending row; the stale queue reference is dropped without an engine call")
		return
	case head.NextAttemptAt.After(now):
		// The durable head sits in backoff, and the head job blocks every
		// later job of this chat. The picked row returns to the queue
		// unpicked and the head is parked in the due schedule carrying its
		// persisted next attempt time. The blocked registry is never
		// touched here: its blocks refuse Submit and clear only on
		// restart, while ordinary backoff must keep accepting new work.
		s.enqueue(chatID, head.UUID, head.Sequence, head.NextAttemptAt)
		if head.UUID != job.UUID {
			s.enqueue(chatID, job.UUID, job.Sequence, job.DueAt)
		}
		s.log.WithInt64("chat_id", chatID).
			WithString("uuid", head.UUID).
			WithAny("sequence", head.Sequence).
			WithString("parked_until", head.NextAttemptAt.Format(time.RFC3339Nano)).
			Info("durable head is not due yet; it is parked in the due schedule and the picked row returns to the queue")
		return
	case head.UUID != job.UUID:
		// A lower-sequence pending row exists durably but was never
		// published to the queue (a lost or delayed admission signal).
		// The claim adopts the durable head and the skipped row returns to
		// the queue unpicked, so durable sequence order — never
		// notification order — decides which row the engine sees first.
		skipped := job.UUID
		s.enqueue(chatID, job.UUID, job.Sequence, job.DueAt)
		job = jobRef{UUID: head.UUID, Sequence: head.Sequence, DueAt: head.NextAttemptAt}
		s.log.WithInt64("chat_id", chatID).
			WithString("uuid", job.UUID).
			WithAny("sequence", job.Sequence).
			WithString("skipped_uuid", skipped).
			Info("claim adopted the durable head after discovering an unpublished lower sequence")
	}
	if err := claimInFlight(s.store, chatID, job.UUID, time.Now().UTC()); err != nil {
		s.log.WithInt64("chat_id", chatID).
			WithString("uuid", job.UUID).
			WithAny("sequence", job.Sequence).
			WithError(err).
			Error("durable in-flight claim failed; no engine call is made and the chat is blocked locally until the row is reread")
		s.blockChat(chatID)
		return
	}
	row, err := s.store.GetJournalRow(chatID, job.UUID)
	if err != nil {
		s.log.WithInt64("chat_id", chatID).
			WithString("uuid", job.UUID).
			WithAny("sequence", job.Sequence).
			WithError(err).
			Error("journal row could not be read after a successful claim; the chat is blocked locally")
		s.blockChat(chatID)
		return
	}
	desc, err := buildSourceDescription(row.SourceDescription)
	if err != nil {
		s.log.WithInt64("chat_id", chatID).
			WithString("uuid", job.UUID).
			WithError(err).
			Error("composing the source description envelope failed; the chat is blocked locally")
		s.blockChat(chatID)
		return
	}
	episodeUUID, groupID := row.UUID, row.Group
	referenceTime := row.ReferenceTime
	req := graphmemory.AddEpisodeRequest{
		Name:              row.Name,
		Content:           row.Content,
		Source:            models.SourceText,
		SourceDescription: desc,
		ReferenceTime:     &referenceTime,
		EpisodeUUID:       &episodeUUID,
		GroupID:           &groupID,
		BeforePersist:     mutationMarkerCallback(s.store, s.log, chatID, job.UUID),
	}
	claim, err := s.gate.Acquire(s.shutdownCtx, chatID)
	if err != nil {
		s.refuseGateAdmission(chatID, job, err, time.Now().UTC())
		return
	}
	done := claim.TrackCallback()
	jobCtx, cancel := context.WithTimeout(s.shutdownCtx, s.cfg.JobTimeout)
	attemptStarted := time.Now()
	if !row.CreatedAt.IsZero() && !row.CreatedAt.After(attemptStarted) {
		metrics.GraphMemoryJobDurationSeconds.WithLabelValues("attempt_start_age", "started").Observe(attemptStarted.Sub(row.CreatedAt).Seconds())
	}
	result, engineErr := s.engine.AddEpisode(jobCtx, req)
	cancel()
	done()
	freshRow, rowErr := s.store.GetJournalRow(chatID, job.UUID)
	s.applyOutcome(chatID, job, result, engineErr, freshRow, rowErr, time.Now().UTC())
	// Release strictly after the engine call returned and the transition
	// committed: a delete queued on the same chat's token must never
	// observe a partially applied episode.
	claim.Release()
}

// refuseGateAdmission routes a gate refusal raised before any engine
// call was made. A blocked chat is refused for reconciliation with the
// row left exactly as claimed; every other refusal means the service is
// shutting down (the gate closed or the shutdown context aborted the
// wait), so the row returns to pending with shutdown-cancellation
// semantics and the interrupted attempt is not counted.
func (s *scheduler) refuseGateAdmission(chatID int64, job jobRef, gateErr error, now time.Time) {
	log := s.log.WithInt64("chat_id", chatID).
		WithString("uuid", job.UUID).
		WithAny("sequence", job.Sequence).
		WithError(gateErr)
	if !s.gate.shuttingDown() && s.MutationsBlocked(chatID) {
		log.Warn("mutation gate refused the worker attempt: the chat is blocked pending journal reconciliation")
		s.blockChat(chatID)
		return
	}
	if err := requeueOnShutdown(s.store, chatID, job.UUID, now); err != nil {
		log.WithError(err).
			Error("shutdown requeue after the gate refusal failed; the chat is blocked until the row is reconciled")
		s.blockChat(chatID)
		return
	}
	log.WithString("state", bboltstor.JournalStatePending).
		Info("journal job requeued without an engine attempt: the mutation gate refused it during shutdown")
}

// applyOutcome maps (engine result, fresh reread) onto the retry decision
// table. Marker truth from the reread overrides everything; the error
// kind is consulted only when the reread proves an explicitly false
// marker. result is the engine's AddEpisodeResult, consumed only for the
// completion log's extraction counts; it is nil on any engine error.
func (s *scheduler) applyOutcome(chatID int64, job jobRef, result *graphmemory.AddEpisodeResult, engineErr error, row bboltstor.JournalRow, rowErr error, now time.Time) {
	log := s.log.WithInt64("chat_id", chatID).
		WithString("uuid", job.UUID).
		WithAny("sequence", job.Sequence).
		WithInt("attempt", row.AttemptCount)
	kind, msg := grapherr.KindQuery, ""
	if engineErr != nil {
		kind = errorKind(engineErr)
		msg = SanitizeErrorText(engineErr.Error())
	}
	switch {
	case rowErr != nil:
		// The reread could not establish truth; never classify from
		// memory or kind. The stored bytes are preserved untouched.
		log.WithError(rowErr).
			Error("journal reread failed after an engine attempt; the chat is blocked until the row is reconciled")
		s.blockChat(chatID)
		return
	case engineErr == nil && markerTrue(row):
		if err := completeJob(s.store, chatID, job.UUID, now); err != nil {
			log.WithError(err).
				Error("completed-cleanup commit failed; the chat is blocked and only local row cleanup is retried, the engine is never rerun")
			s.blockChat(chatID)
			return
		}
		if err := s.deleteCompletedRow(chatID, job.UUID); err != nil {
			log.WithError(err).
				Error("journal row deletion after completion failed; the chat is blocked and only local row cleanup is retried, the engine is never rerun")
			s.blockChat(chatID)
			return
		}
		completed := log.WithString("state", bboltstor.JournalStateCompletedCleanup)
		if result != nil {
			completed = completed.
				WithInt("nodes", len(result.Nodes)).
				WithInt("entity_edges", len(result.Edges))
			if len(result.Nodes) == 0 && len(result.Edges) == 0 {
				completed.Warn("journal job completed with empty extraction and its row cleaned up")
				return
			}
		}
		completed.Info("journal job completed and its row cleaned up")
		return
	case engineErr != nil && markerFalse(row):
		s.applyFalseMarkerOutcome(chatID, job, engineErr, row, kind, msg, now)
	default:
		// Engine success without a true marker, any error with a nil
		// marker, or success with a nil marker: the boundary state is
		// unproven, so quarantine. Never "fix" the marker to complete.
		qKind := kindName(kind)
		if engineErr == nil {
			qKind = "success-without-mutation-marker"
		} else if row.MutationStarted == nil {
			qKind = fmt.Sprintf("%s-with-absent-marker", kindName(kind))
		}
		if err := quarantineJob(s.store, chatID, job.UUID, qKind, msg, now); err != nil {
			log.WithError(err).
				Error("quarantine commit failed; the chat is blocked until the row is reconciled")
		}
		s.blockChat(chatID)
		log.WithString("state", bboltstor.JournalStateNeedsReconciliation).
			WithString("marker", markerState(row)).
			WithString("cause", kindName(kind)).
			Warn("journal job quarantined: the mutation marker does not prove no semantic write; the chat is blocked for manual reconciliation")
	}
}

// applyFalseMarkerOutcome routes the table rows that all require a fresh
// explicit false marker: terminal validation, backoff retries with
// exhaustion, and the shutdown/non-shutdown cancellation split.
func (s *scheduler) applyFalseMarkerOutcome(chatID int64, job jobRef, engineErr error, row bboltstor.JournalRow, kind grapherr.Kind, msg string, now time.Time) {
	log := s.log.WithInt64("chat_id", chatID).
		WithString("uuid", job.UUID).
		WithAny("sequence", job.Sequence).
		WithInt("attempt", row.AttemptCount).
		WithString("cause", kindName(kind))
	switch kind {
	case grapherr.KindValidation:
		if err := failJob(s.store, chatID, job.UUID, kindName(kind), msg, now); err != nil {
			log.WithError(err).Error("terminal failure commit failed; the chat is blocked until the row is reconciled")
			s.blockChat(chatID)
			return
		}
		log.WithString("state", bboltstor.JournalStateFailed).
			WithError(errors.New(msg)).
			Info("journal job failed terminally: the engine rejected the input before any write")
	case grapherr.KindReadiness, grapherr.KindTransport, grapherr.KindQuery:
		if row.AttemptCount >= s.cfg.MaxAttempts {
			if err := failJob(s.store, chatID, job.UUID, kindName(kind), msg, now); err != nil {
				log.WithError(err).Error("terminal failure commit failed; the chat is blocked until the row is reconciled")
				s.blockChat(chatID)
				return
			}
			log.WithString("state", bboltstor.JournalStateFailed).
				WithError(errors.New(msg)).
				Warn("journal job failed terminally: retry attempts exhausted with a proven unmutated marker")
			return
		}
		delay := retryDelay(s.cfg.RetryBase, s.cfg.RetryCap, row.AttemptCount)
		if err := retryJob(s.store, chatID, job.UUID, kindName(kind), msg, delay, now); err != nil {
			log.WithError(err).Error("retry requeue commit failed; the chat is blocked until the row is reconciled")
			s.blockChat(chatID)
			return
		}
		s.requeueForRetry(chatID, job, now.Add(delay))
		log.WithString("state", bboltstor.JournalStatePending).
			WithString("retry_in", delay.String()).
			Warn("journal job retry scheduled with persisted backoff")
	case grapherr.KindCancelled:
		if shutdownCancelled(engineErr, s.shutdownCtx) {
			if err := requeueOnShutdown(s.store, chatID, job.UUID, now); err != nil {
				log.WithError(err).Error("shutdown requeue commit failed; the chat is blocked until the row is reconciled")
				s.blockChat(chatID)
				return
			}
			s.requeueForRetry(chatID, job, time.Time{})
			log.WithString("state", bboltstor.JournalStatePending).
				Info("journal job requeued after shutdown cancellation; the interrupted attempt is not counted")
			return
		}
		if err := failJob(s.store, chatID, job.UUID, kindName(kind), msg, now); err != nil {
			log.WithError(err).Error("terminal failure commit failed; the chat is blocked until the row is reconciled")
			s.blockChat(chatID)
			return
		}
		log.WithString("state", bboltstor.JournalStateFailed).
			WithError(errors.New(msg)).
			Info("journal job failed terminally: canceled by the caller or the job deadline")
	}
}

// requeueForRetry puts one resolved job back into its chat's queue (the
// dispatcher popped it when picking) and schedules the wake-up when its
// backoff is in the future. Ring re-entry is the worker epilogue's.
func (s *scheduler) requeueForRetry(chatID int64, job jobRef, dueAt time.Time) {
	s.mu.Lock()
	cs := s.chatStateLocked(chatID)
	if !slices.ContainsFunc(cs.queue, func(j jobRef) bool { return j.UUID == job.UUID }) {
		cs.queue = slices.Insert(cs.queue, 0, jobRef{UUID: job.UUID, Sequence: job.Sequence, DueAt: dueAt})
	}
	if dueAt.After(time.Now()) {
		heap.Push(&s.due, dueJob{dueAt: dueAt, chatID: chatID, uuid: job.UUID})
	}
	s.mu.Unlock()
	s.signalWake()
}

// deleteCompletedRow removes the completed row with a bounded local-only
// retry. Failure blocks the chat locally; the engine is never rerun.
func (s *scheduler) deleteCompletedRow(chatID int64, uuid string) error {
	var err error
	for range deleteRetryAttempts {
		if err = s.store.DeleteJournalRow(chatID, uuid); err == nil {
			return nil
		}
	}
	return err
}

// buildSourceDescription composes the host-owned provenance envelope.
// Fixed origin and via fields; the model-supplied description rides only
// inside the description key and only when present. Marshaling a struct
// makes replacing origin or via with model text impossible.
type sourceDescriptionEnvelope struct {
	Origin      string `json:"origin"`
	Via         string `json:"via"`
	Description string `json:"description,omitempty"`
}

const (
	sourceOriginCharacterAuthored = "character-authored"
	sourceViaAddMemory            = "add_memory"
)

func buildSourceDescription(modelText string) (string, error) {
	b, err := json.Marshal(sourceDescriptionEnvelope{
		Origin:      sourceOriginCharacterAuthored,
		Via:         sourceViaAddMemory,
		Description: modelText,
	})
	if err != nil {
		return "", fmt.Errorf("marshal source description envelope: %w", err)
	}
	return string(b), nil
}

// StopScheduling halts new dispatch and leaves running jobs alone. It
// blocks until the dispatcher goroutine has exited. Idempotent.
func (s *scheduler) StopScheduling() {
	s.mu.Lock()
	wasStarted := s.started
	if !s.shutting {
		s.shutting = true
		// Closed exactly once at the flag flip: a dispatcher parked on
		// the worker-slot acquisition observes it and exits promptly, so
		// this wait cannot be held hostage by a saturated pool.
		close(s.haltCh)
	}
	s.mu.Unlock()
	s.signalWake()
	if wasStarted {
		<-s.dispatchDone
	}
}

// WaitIdle blocks until no in-flight engine call remains. Unbounded by
// design; callers combine it with their own grace deadline.
func (s *scheduler) WaitIdle() {
	for {
		s.mu.Lock()
		if s.inflightJobs == 0 {
			s.mu.Unlock()
			return
		}
		ch := s.idleCh
		if ch == nil {
			ch = make(chan struct{})
			s.idleCh = ch
		}
		s.mu.Unlock()
		<-ch
	}
}

// Shutdown composes the split lifecycle: stop dispatch, wait up to the
// grace deadline for idle, then cancel job contexts (strictly after the
// stop, only once the grace expires) and wait unbounded for the workers
// to apply their decision table. The service close path wires the split
// phases directly and never calls this composition.
func (s *scheduler) Shutdown(grace time.Duration) {
	s.StopScheduling()
	idle := make(chan struct{})
	go func() {
		s.WaitIdle()
		close(idle)
	}()
	timer := time.NewTimer(grace)
	defer timer.Stop()
	select {
	case <-idle:
	case <-timer.C:
		s.shutdownCancel()
		<-idle
	}
}
