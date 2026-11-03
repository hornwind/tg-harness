package memory

import (
	"context"
	"fmt"
	"io"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Service is the router-owned memory service core: it wraps Submit
// admission with blocked-chat refusal and scheduler signaling, adopts
// startup rows, exposes the blocked-chat query and the split scheduler
// lifecycle, and owns the safety wrappers — the per-chat mutation gate,
// the read-drain admission guard, the duplicate-live-owner claim, and the
// ordered close. Exactly one live Service per bbolt repository is
// enforced at construction by the owner registry.
type Service struct {
	store     JournalStore
	submitter *Submitter
	sched     *scheduler
	gate      *mutationGate
	life      *serviceLifecycle
	started   atomic.Bool
}

// ServiceOptions carries what the safety wrappers add at construction:
// the borrowed repository whose database handle keys the
// duplicate-live-owner registry, the owned engine closer (the
// GraphMemory/driver handle whose Close shuts the owned engine — never
// the bbolt repository), and the parsed shutdown drain grace.
type ServiceOptions struct {
	Repo         *bboltstor.Repository
	EngineCloser io.Closer
	DrainGrace   time.Duration
}

// The scheduler is the admission notifier: every confirmed admission
// transaction, wherever its caller came from, becomes schedulable.
var _ AdmissionNotifier = (*scheduler)(nil)

// NewService builds the scheduler and the admission submitter wired to
// it, claims repository ownership (rejecting a duplicate live service
// over the same database before building anything else), and constructs
// the mutation gate and the close lifecycle. The engine port is the
// single engine seam the whole feature uses.
func NewService(engine EnginePort, store JournalStore, limits bboltstor.JournalAdmissionLimits, cfg SchedulerConfig, opts ServiceOptions) (*Service, error) {
	if engine == nil {
		return nil, fmt.Errorf("memory service construction failed: the engine port is nil; supply the engine adapter before the memory tools can run")
	}
	if store == nil {
		return nil, fmt.Errorf("memory service construction failed: the journal store is nil; supply the repository backing the journal")
	}
	if opts.Repo == nil || opts.Repo.DB == nil {
		return nil, fmt.Errorf("memory service construction failed: the bbolt repository is nil; the duplicate-live-owner registry keys on the repository's database handle, supply the repository backing the journal")
	}
	release, err := claimRepositoryOwnership(opts.Repo.DB)
	if err != nil {
		return nil, err
	}
	sched := newScheduler(engine, store, cfg)
	submitter, err := NewSubmitter(store, limits, sched)
	if err != nil {
		release()
		return nil, fmt.Errorf("memory service construction failed: %w", err)
	}
	gate := newMutationGate(sched)
	// Hand the scheduler its gate before anything can start: worker
	// attempts and delete-side calls then serialize through this one
	// shared object, reachable from the service as svc.gate.
	sched.gate = gate
	drainGrace := opts.DrainGrace
	if drainGrace <= 0 {
		drainGrace = defaultDrainGrace
	}
	life := newServiceLifecycle(drainGrace, gate, sched, sched.shutdownCancel, opts.EngineCloser, release)
	return &Service{store: store, submitter: submitter, sched: sched, gate: gate, life: life}, nil
}

// Submitter exposes the admission transaction for callers that submit
// directly (the add_memory tool) rather than through Submit.
func (svc *Service) Submitter() *Submitter { return svc.submitter }

// Submit refuses a shutting-down service and blocked chats with
// actionable errors, delegates to the admission transaction, and on a
// confirmed commit the admission notifier signals the scheduler.
// Acceptance classification is the admission layer's; this wrapper adds
// the close-time admission refusal and the blocked-chat refusal.
func (svc *Service) Submit(ctx context.Context, req SubmitRequest) SubmitResult {
	if err := svc.life.BeginCall(); err != nil {
		logging.GetLogger().
			WithString("component", "graphmemory-scheduler").
			WithInt64("chat_id", req.ChatID).
			WithString("uuid", req.UUID).
			Warn("submit refused: the memory service is shutting down")
		return SubmitResult{Outcome: SubmitNotAccepted, UUID: req.UUID, Err: err}
	}
	defer svc.life.EndCall()
	if svc.sched.MutationsBlocked(req.ChatID) {
		err := fmt.Errorf(
			"memory submit for episode %s was refused: chat %d is blocked by a journal row awaiting manual reconciliation; an operator must resolve the blocked row before new memory writes for this chat are accepted",
			req.UUID, req.ChatID)
		logging.GetLogger().
			WithString("component", "graphmemory-scheduler").
			WithInt64("chat_id", req.ChatID).
			WithString("uuid", req.UUID).
			Warn("submit refused: chat is blocked pending reconciliation")
		return SubmitResult{Outcome: SubmitNotAccepted, UUID: req.UUID, Err: err}
	}
	return svc.submitter.Submit(ctx, req)
}

// AdoptStartupRow enqueues one scan-validated pending row after startup
// validation. The startup scan itself runs inside Start.
func (svc *Service) AdoptStartupRow(chatID int64, uuid string, sequence uint64, nextAttemptAt time.Time) {
	svc.sched.enqueue(chatID, uuid, sequence, nextAttemptAt)
}

// Start runs the startup scan once, adopts its pending rows, blocks chats
// holding unreconcilable rows, and launches the scheduler loop. Rows in
// terminal or post-restart states are left in place: their startup
// actions belong to the startup-validation pass that supersedes this
// scan. Calling Start twice is an error.
func (svc *Service) Start(ctx context.Context) error {
	if !svc.started.CompareAndSwap(false, true) {
		return fmt.Errorf("memory service Start was called twice; the startup scan and the scheduler launch happen exactly once per service lifetime")
	}
	if err := svc.scanAndAdopt(ctx); err != nil {
		svc.started.Store(false)
		return err
	}
	svc.sched.start()
	return nil
}

// scanAndAdopt streams every journal row: pending rows are adopted with
// their persisted next attempt time, and chats holding corrupt,
// misplaced, or needs-reconciliation rows are blocked. The scan never
// writes and preserves every stored byte.
func (svc *Service) scanAndAdopt(ctx context.Context) error {
	err := ScanJournal(svc.store, func(rec ScanRecord) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		switch {
		case rec.Kind == ScanCorrupt, rec.Kind == ScanGroupMismatch:
			svc.sched.blockChat(rec.ChatID)
		case rec.Row == nil:
		case rec.Row.State == bboltstor.JournalStatePending:
			svc.sched.enqueue(rec.ChatID, rec.Row.UUID, rec.Row.Sequence, rec.Row.NextAttemptAt)
		case rec.Row.State == bboltstor.JournalStateNeedsReconciliation:
			svc.sched.blockChat(rec.ChatID)
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf(
			"memory service startup scan failed: %w; the scheduler was not launched; resolve the storage issue and start the service again",
			err)
	}
	return nil
}

// MutationsBlocked reports whether Submit and same-chat mutations must be
// refused for this chat; the per-chat mutation gate and the
// edge-deletion refusal consult it through the service.
func (svc *Service) MutationsBlocked(chatID int64) bool {
	return svc.sched.MutationsBlocked(chatID)
}

// StopScheduling halts new dispatch and leaves running jobs alone; the
// service close path pairs it with WaitIdle and owns the cancel decision.
func (svc *Service) StopScheduling() { svc.sched.StopScheduling() }

// WaitIdle blocks until no in-flight engine call remains (unbounded).
func (svc *Service) WaitIdle() { svc.sched.WaitIdle() }

// Close performs the ordered shutdown and delegates it to the lifecycle:
// refuse admissions, submits, and new mutations; drain admitted callers
// and in-flight engine attempts inside the grace window; cancel operation
// and job contexts only after the grace expires; then close the owned
// engine and release repository ownership. Borrowed resources (the bbolt
// repository, backend providers, embedders, the agent pool) are left
// open — the router closes them after this returns, the repository last.
// Idempotent: a second call returns the first result without re-running
// stages.
func (svc *Service) Close() error { return svc.life.Close() }

// BeginCall admits one tool caller (read or delete) into the service
// drain set. The tool layer brackets every read Call body with
// BeginCall and defer EndCall; the delete path pairs it with the mutation
// gate claim. Fails fast once Close has started.
func (svc *Service) BeginCall() error { return svc.life.BeginCall() }

// EndCall releases one admitted caller.
func (svc *Service) EndCall() { svc.life.EndCall() }

// OpContext returns the operation context tool callers derive their
// engine work from; it is canceled at drain-grace expiry during Close.
func (svc *Service) OpContext() context.Context { return svc.life.OpContext() }
