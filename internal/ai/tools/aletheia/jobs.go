package aletheia

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// jobOutcome is the terminal outcome of one admitted job handed to delivery.
type jobOutcome struct {
	ChatID    int64
	RequestID string
	Mode      mode
	Result    solver.Result
	Err       error
	TimedOut  bool
	Duration  time.Duration
}

// jobRunner executes one admitted request on its job context. A nil error
// carries a domain result; a non-nil error is a technical failure.
type jobRunner func(ctx context.Context, req toolRequest) (solver.Result, error)

// deliveryGate is the narrow gate view the outcome deliverer uses.
// TryDeliver runs offer only while delivery is open; when shutdown has closed
// the gate it returns (false, nil) without calling offer.
type deliveryGate interface {
	TryDeliver(offer func() error) (delivered bool, offerErr error)
}

// outcomeDeliverer maps and offers one terminal outcome. It calls gate.TryDeliver
// around its single offer; when TryDeliver returns delivered=false the deliverer
// logs and drops the outcome without touching the sink.
type outcomeDeliverer func(outcome jobOutcome, gate deliveryGate)

type jobRecord struct {
	chatID    int64
	requestID string
	cancel    context.CancelFunc
}

type jobOwnerOptions struct {
	Timeout time.Duration
	Run     jobRunner
	Deliver outcomeDeliverer
}

type jobOwner struct {
	timeout    time.Duration
	run        jobRunner
	deliver    outcomeDeliverer
	log        *logging.Logger
	rootCtx    context.Context
	rootCancel context.CancelFunc

	mu           sync.Mutex
	shuttingDown bool
	jobs         map[int64]*jobRecord
	drainDone    chan struct{}
	wg           sync.WaitGroup

	deliveryMu     sync.RWMutex
	deliveryClosed bool

	// inheritDepth carries the caller's delegation depth into the detached
	// job context. A field so tests can observe the copy.
	inheritDepth func(dst, src context.Context) context.Context
}

var errJobPanicked = errors.New("aletheia job panicked")

func newJobOwner(options jobOwnerOptions) (*jobOwner, error) {
	switch {
	case options.Timeout <= 0:
		return nil, fmt.Errorf("aletheia job owner timeout must be positive, got %s", options.Timeout)
	case options.Run == nil:
		return nil, errors.New("aletheia job owner requires a job runner")
	case options.Deliver == nil:
		return nil, errors.New("aletheia job owner requires an outcome deliverer")
	}
	rootCtx, rootCancel := context.WithCancel(context.Background())
	return &jobOwner{
		timeout:      options.Timeout,
		run:          options.Run,
		deliver:      options.Deliver,
		log:          logging.GetLogger().WithString("component", "aletheia"),
		rootCtx:      rootCtx,
		rootCancel:   rootCancel,
		jobs:         make(map[int64]*jobRecord),
		inheritDepth: delegatetask.InheritDepth,
	}, nil
}

// admit checks the caller context, claims the chat's single job slot, starts
// the background job and returns nil. A non-nil error is actionable and no
// job was started.
func (o *jobOwner) admit(ctx context.Context, req toolRequest) error {
	if err := checkLiveContext(ctx); err != nil {
		o.log.WithInt64("chat_id", req.ChatID).WithString("reason", "canceled").Warn("admission refused")
		return err
	}

	o.mu.Lock()
	if o.shuttingDown {
		o.mu.Unlock()
		o.log.WithInt64("chat_id", req.ChatID).WithString("reason", "shutting_down").Warn("admission refused")
		return errors.New("aletheia is shutting down and cannot accept new requests; do not retry this call")
	}
	if _, busy := o.jobs[req.ChatID]; busy {
		o.mu.Unlock()
		o.log.WithInt64("chat_id", req.ChatID).WithString("reason", "busy").Warn("admission refused")
		return errors.New("aletheia is already solving a request in this chat; only one solve can run per chat at a time. Wait for the current result to be delivered before calling again")
	}

	jobCtx, cancel := context.WithTimeout(o.rootCtx, o.timeout)
	requestID := requeststate.GenerateRequestID(req.ChatID)
	jobCtx = requeststate.SetRequestIDInContext(jobCtx, requestID)
	jobCtx = requeststate.WithActor(jobCtx, requeststate.ActorFromContext(ctx))
	jobCtx = requeststate.WithToolScope(jobCtx, requeststate.ScopeSubagentLeaf)
	jobCtx = o.inheritDepth(jobCtx, ctx)

	record := &jobRecord{chatID: req.ChatID, requestID: requestID, cancel: cancel}
	o.jobs[req.ChatID] = record
	o.wg.Go(func() {
		o.runJob(jobCtx, record, req)
	})
	o.mu.Unlock()
	return nil
}

// runJob must not panic: WaitGroup.Go requires a non-panicking function. The
// finish defer recovers runner and delivery panics; an outer guard recovers
// cleanup panics; slot removal is its own defer so a cleanup panic cannot
// leave the chat busy.
func (o *jobOwner) runJob(jobCtx context.Context, record *jobRecord, req toolRequest) {
	start := time.Now()
	outcome := jobOutcome{ChatID: req.ChatID, RequestID: record.requestID, Mode: req.Mode}

	// Registered first, so it runs last: a panic while delivering or cleaning
	// up is still contained and WaitGroup.Go never sees a panicking function.
	defer func() {
		if r := recover(); r != nil {
			o.log.WithInt64("chat_id", record.chatID).
				WithString("request_id", record.requestID).
				WithString("panic_type", fmt.Sprintf("%T", r)).
				Error("aletheia job cleanup panicked")
		}
	}()

	defer func() {
		o.mu.Lock()
		if o.jobs[record.chatID] == record {
			delete(o.jobs, record.chatID)
		}
		o.mu.Unlock()
	}()

	defer func() {
		record.cancel()
		if err := requeststate.GetSharedManager().CleanupRequest(record.requestID); err != nil {
			o.log.WithInt64("chat_id", record.chatID).
				WithString("request_id", record.requestID).
				WithError(err).
				Warn("request state cleanup failed")
		}
	}()

	defer func() {
		if r := recover(); r != nil {
			o.log.WithInt64("chat_id", record.chatID).
				WithString("request_id", record.requestID).
				WithString("panic_type", fmt.Sprintf("%T", r)).
				Error("aletheia job panicked")
			outcome = jobOutcome{
				ChatID:    record.chatID,
				RequestID: record.requestID,
				Mode:      req.Mode,
				Err:       fmt.Errorf("%w: %T", errJobPanicked, r),
			}
		}
		outcome.Duration = time.Since(start)
		o.safeDeliver(outcome, record)
	}()

	result, err := o.run(jobCtx, req)
	outcome.Result = result
	outcome.Err = err
	if err != nil && errors.Is(jobCtx.Err(), context.DeadlineExceeded) {
		outcome.TimedOut = true
	}
}

func (o *jobOwner) safeDeliver(outcome jobOutcome, record *jobRecord) {
	defer func() {
		if r := recover(); r != nil {
			o.log.WithInt64("chat_id", record.chatID).
				WithString("request_id", record.requestID).
				WithString("panic_type", fmt.Sprintf("%T", r)).
				Error("aletheia outcome delivery panicked")
		}
	}()
	o.deliver(outcome, o)
}

var _ deliveryGate = (*jobOwner)(nil)

// TryDeliver holds the read lock across the gate check and the offer so
// shutdown's deliveryMu.Lock waits for an in-flight offer.
func (o *jobOwner) TryDeliver(offer func() error) (bool, error) {
	o.deliveryMu.RLock()
	defer o.deliveryMu.RUnlock()
	if o.deliveryClosed {
		return false, nil
	}
	return true, offer()
}

// shutdown closes admission and the delivery gate, cancels active jobs and
// joins them until ctx expires. Repeated and concurrent calls are safe.
func (o *jobOwner) shutdown(ctx context.Context) error {
	if ctx == nil {
		ctx = context.TODO()
	}

	o.mu.Lock()
	first := !o.shuttingDown
	if first {
		o.shuttingDown = true
		o.drainDone = make(chan struct{})
	}
	done := o.drainDone
	active := len(o.jobs)
	if first {
		go func() {
			o.wg.Wait()
			close(done)
		}()
	}
	o.mu.Unlock()

	o.deliveryMu.Lock()
	o.deliveryClosed = true
	o.deliveryMu.Unlock()

	o.rootCancel()

	select {
	case <-done:
		o.log.WithInt("active_jobs", active).Info("aletheia shutdown drained active jobs")
		return nil
	case <-ctx.Done():
		select {
		case <-done:
			o.log.WithInt("active_jobs", active).Info("aletheia shutdown drained active jobs")
			return nil
		default:
		}
		remaining := o.activeJobs()
		if remaining == 0 {
			o.log.WithInt("active_jobs", active).Info("aletheia shutdown drained active jobs")
			return nil
		}
		o.log.WithInt("active_jobs", active).
			WithInt("remaining_jobs", remaining).
			WithError(ctx.Err()).
			Error("aletheia shutdown drain deadline expired")
		return fmt.Errorf(
			"aletheia shutdown: %d active job(s) still running when the drain deadline expired: %w",
			remaining, ctx.Err(),
		)
	}
}

func (o *jobOwner) activeJobs() int {
	o.mu.Lock()
	defer o.mu.Unlock()
	return len(o.jobs)
}

// Shutdown closes admission, closes the delivery gate, cancels active jobs and
// waits for them until ctx expires. Repeated and concurrent calls are safe.
func (t *Tool) Shutdown(ctx context.Context) error {
	if t == nil || t.admitter == nil {
		return errors.New("aletheia tool is not initialized; nothing to shut down")
	}
	return t.admitter.shutdown(ctx)
}
