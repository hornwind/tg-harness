package memory

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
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
	// boundTarget is the binding record verified at construction; Start
	// re-reads the durable record and compares it against this value.
	boundTarget    bboltstor.JournalTargetRecord
	started        atomic.Bool
	journalMetrics bool
}

// ServiceOptions carries what the safety wrappers add at construction:
// the borrowed repository whose database handle keys the
// duplicate-live-owner registry, the owned engine closer (the
// GraphMemory/driver handle whose Close shuts the owned engine — never
// the bbolt repository), the parsed shutdown drain grace, and the
// storage target identity this journal namespace is durably bound to.
type ServiceOptions struct {
	Repo           *bboltstor.Repository
	EngineCloser   io.Closer
	DrainGrace     time.Duration
	Target         TargetIdentity
	JournalMetrics bool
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
	if opts.Target.Provider == "" {
		release()
		return nil, fmt.Errorf("memory service construction failed: the storage target identity is required; the composition root must supply the provider, endpoint, database and routing scheme of the selected backend")
	}
	// Every construction failure after the binding write would strand a
	// durable binding on a service that never ran, so the remaining
	// validations that need no durable effect run before it.
	if err := validateSubmitterLimits(limits); err != nil {
		release()
		return nil, fmt.Errorf("memory service construction failed: %w", err)
	}
	boundTarget, err := bindOrVerifyTarget(store, opts.Target, time.Now().UTC())
	if err != nil {
		release()
		return nil, fmt.Errorf("memory service construction failed: %w", err)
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
	if opts.JournalMetrics {
		metrics.PublishJournalSnapshot(nil)
	}
	return &Service{
		store:          store,
		submitter:      submitter,
		sched:          sched,
		gate:           gate,
		life:           life,
		boundTarget:    boundTarget,
		journalMetrics: opts.JournalMetrics,
	}, nil
}

// EpisodeSubmitter is the narrow submission surface the graph tools
// consume: one Submit call that first admits the caller through the
// close lifecycle (so an in-flight submit joins the drain set), refuses
// a locally blocked chat, and only then runs the durable journal
// admission. The service is the production implementation; the raw
// admission helper satisfies the same shape (journal admission only),
// which keeps direct-store construction and lightweight tests working.
type EpisodeSubmitter interface {
	Submit(ctx context.Context, req SubmitRequest) SubmitResult
}

var (
	_ EpisodeSubmitter = (*Service)(nil)
	_ EpisodeSubmitter = (*Submitter)(nil)
)

const admissionRetryInterval = time.Second

// Submit waits for journal capacity and refuses a shutting-down service and blocked chats with
// actionable errors, delegates to the admission transaction, and on a
// confirmed commit the admission notifier signals the scheduler; an
// unknown commit outcome is routed into reconciliation before returning.
// Acceptance classification is the admission layer's.
func (svc *Service) Submit(ctx context.Context, req SubmitRequest) SubmitResult {
	if ctx == nil {
		ctx = context.TODO()
	}
	if err := svc.life.BeginCall(); err != nil {
		logging.GetLogger().
			WithString("component", "graphmemory-scheduler").
			WithInt64("chat_id", req.ChatID).
			WithString("uuid", req.UUID).
			Warn("submit refused: the memory service is shutting down")
		return SubmitResult{Outcome: SubmitNotAccepted, UUID: req.UUID, Err: err}
	}
	defer svc.life.EndCall()
	for {
		if err := svc.life.authorizeSubmit(); err != nil {
			return SubmitResult{Outcome: SubmitNotAccepted, Err: err}
		}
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
		result := svc.submitter.Submit(ctx, req)
		if result.Outcome == SubmitOutcomeUnknown {
			return svc.reconcileUnknownCommit(req, result)
		}
		if _, full := errors.AsType[*bboltstor.JournalQuotaFullError](result.Err); result.Outcome != SubmitNotAccepted || !full {
			return result
		}
		timer := time.NewTimer(admissionRetryInterval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return SubmitResult{Outcome: SubmitNotAccepted, Err: fmt.Errorf("memory submit was canceled while waiting for journal capacity: %w; this attempt was not recorded, retry from an active caller", ctx.Err())}
		case <-svc.life.admissionStopped:
			timer.Stop()
			return SubmitResult{Outcome: SubmitNotAccepted, Err: fmt.Errorf("memory service is shutting down while waiting for journal capacity; this attempt was not recorded, retry after the service restarts")}
		case <-timer.C:
		}
	}
}

// Start runs the one authoritative startup scan: re-verify the storage
// target binding, classify every journal row, persist its disposition,
// then apply the live effects (block chats holding unreconcilable rows,
// enqueue pending rows by their durable schedule of sequence and
// next_attempt_at) and launch the scheduler only after every discovered
// row has a persisted disposition. Calling Start twice is an error; a
// failed binding re-verify or a failed scan resets the once-guard so the
// service can be started again once the storage issue is resolved.
func (svc *Service) Start(ctx context.Context) error {
	if !svc.started.CompareAndSwap(false, true) {
		return fmt.Errorf("memory service Start was called twice; the startup scan and the scheduler launch happen exactly once per service lifetime")
	}
	if err := svc.verifyBoundTarget(); err != nil {
		svc.started.Store(false)
		return err
	}
	result, err := RunStartupScan(ctx, svc.store)
	if err != nil {
		svc.started.Store(false)
		return fmt.Errorf(
			"memory service startup scan failed: %w; the scheduler was not launched; resolve the storage issue and start the service again",
			err)
	}
	svc.applyStartupEffects(result)
	svc.startJournalSnapshots()
	svc.sched.start()
	return nil
}

// applyStartupEffects feeds the scan's outcome into live scheduling
// state. Blocked chats are registered first so a chat holding an
// unreconcilable row never receives dispatch input, then each unblocked
// chat's pending rows enter the queue by durable sequence carrying their
// persisted next attempt time.
func (svc *Service) applyStartupEffects(result *StartupResult) {
	for _, chatID := range result.BlockedChatIDs {
		svc.sched.blockChat(chatID)
	}
	for _, chatID := range slices.Sorted(maps.Keys(result.Chats)) {
		for _, row := range result.Chats[chatID].PendingRows {
			svc.sched.enqueue(chatID, row.UUID, row.Sequence, row.NextAttemptAt)
		}
	}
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
