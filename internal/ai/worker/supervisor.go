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

// workerExit reports a worker termination. id is chatID for dedicated workers,
// or a negative int for generic pool workers (if you keep them).
type workerExit struct {
	id  int64
	err error // nil => normal completion (shutdown or queue closed)
}

// Supervisor manages pond pool and supervises long-lived workers (one per queue).
type Supervisor struct {
	// channel for internal job submission (not used for dedicated queue workers,
	// but left for compatibility with generic workers)
	jobs chan Job

	// restart policy
	maxRestarts    int
	restartWindow  time.Duration
	initialBackoff time.Duration
	maxBackoff     time.Duration

	// worker exit notifications (keyed by chatID)
	exitCh chan workerExit

	// track restart counters per chatID
	mu       sync.Mutex
	restarts map[int64]*restartInfo

	// track which chatIDs currently have a running dedicated worker
	runningMu  sync.Mutex
	runningMap map[int64]struct{}

	// context and sync
	cancel context.CancelFunc
	ctx    context.Context
	wg     sync.WaitGroup

	pool pond.Pool
}

type restartInfo struct {
	count      int
	firstCrash time.Time
}

// Job — unit of work for generic workers (kept for compatibility).
type Job func(ctx context.Context) error

// NewSupervisor constructs Supervisor with a pond pool.
func NewSupervisor(ctx context.Context, maxWorkers int, jobQCapacity int) *Supervisor {
	ctx, cancel := context.WithCancel(ctx)

	// create pond pool with configuration. Non-blocking queue means Submit can fail if pool is saturated.
	pool := pond.NewPool(maxWorkers,
		pond.WithQueueSize(jobQCapacity),
		pond.WithContext(ctx),
		pond.WithNonBlocking(true),
	)

	s := &Supervisor{
		pool:           pool,
		jobs:           make(chan Job, jobQCapacity),
		maxRestarts:    5,
		restartWindow:  1 * time.Minute,
		initialBackoff: 200 * time.Millisecond,
		maxBackoff:     5 * time.Second,
		exitCh:         make(chan workerExit, maxWorkers*2),
		ctx:            ctx,
		cancel:         cancel,
		restarts:       make(map[int64]*restartInfo),
		runningMap:     make(map[int64]struct{}),
	}
	return s
}

// Start runs supervisor loop and optionally starts some generic workers.
func (s *Supervisor) Start(initialGenericWorkers int) {
	// supervisor loop
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		s.supervisorLoop()
	}()

	// optionally start some generic workers that consume s.jobs
	for i := 0; i < initialGenericWorkers; i++ {
		// spawn generic worker with negative id to avoid collision with chatIDs
		s.spawnGenericWorker(int64(-1 - i))
	}

	// start receiver that watches for new queues and spawns dedicated workers
	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		s.RunReceiver()
	}()
}

// SubmitJob — submit a generic job to the internal jobs queue.
func (s *Supervisor) SubmitJob(job Job) error {
	select {
	case <-s.ctx.Done():
		return errors.New("supervisor stopped")
	case s.jobs <- job:
		return nil
	}
}

// Stop — graceful shutdown: cancel context, close jobs, stop pool and wait.
func (s *Supervisor) Stop() {
	// prevent new submissions / signal shutdown
	s.cancel()

	// close job queue so generic workers exit when empty
	close(s.jobs)

	// stop pool and wait tasks
	s.pool.StopAndWait()

	// wait supervisor and receiver goroutines
	s.wg.Wait()
}

// -------------------- Dynamic receiver & dedicated workers --------------------

// RunReceiver periodically inspects queuepool for chat queues and spawns
// a dedicated worker for each new queue discovered.
func (s *Supervisor) RunReceiver() {
	qPool := queuepool.GetQueuePool()
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-s.ctx.Done():
			return
		case <-ticker.C:
			qMap := qPool.GetMap()
			// spawn workers for new queues
			for chatID, q := range qMap {
				// skip if queue already has a running dedicated worker
				if q == nil {
					continue
				}
				if s.isRunning(chatID) {
					continue
				}
				// mark as running immediately to avoid races
				s.setRunning(chatID, true)

				// submit a dedicated worker for this chatID into the pond pool
				// the dedicated worker will execute queue consumer loop and notify exitCh on termination
				s.spawnDedicatedWorker(chatID)
			}
			// Optionally: detect removed queues and mark running=false if needed.
			// We rely on worker to set queue.Running=false on its own when it exits.
		}
	}
}

// spawnDedicatedWorker submits a long-running worker task into pond pool for a specific chatID.
// The worker will perform RunConsumer(chatID) and report termination via exitCh.
func (s *Supervisor) spawnDedicatedWorker(chatID int64) {
	// submit to pond pool
	_, ok := s.pool.TrySubmit(func() {
		var workerErr error
		defer func() {
			if r := recover(); r != nil {
				workerErr = fmt.Errorf("panic: %v", r)
			}
			// best-effort send to supervisor
			select {
			case s.exitCh <- workerExit{id: chatID, err: workerErr}:
			default:
			}
		}()

		// Ensure the queue Running flag is set while this worker operates.
		q := queuepool.GetQueuePool().GetChatQueue(chatID)
		if q != nil {
			q.Running = true
		}

		// Execute the consumer. If it returns error or panics, supervisor will decide about restart.
		workerErr = RunConsumer(s.ctx, chatID)

		// Make sure we clear the running flag if we exit normally.
		if q != nil {
			q.Running = false
		}
	})
	if !ok {
		// pool may be saturated or stopped, report exit so supervisor can handle restart policy
		log.GetLoggerWithFields(map[string]any{
			"component": "supervisor",
			"chatID":    chatID,
		}).Errorw("failed to submit dedicated worker", "try submit", ok)
		select {
		case s.exitCh <- workerExit{id: chatID, err: fmt.Errorf("submit failed: %v", ok)}:
		default:
		}
	}
}

// spawnGenericWorker submits a generic worker that consumes from s.jobs.
// Generic workers are optional; dedicated workers consume per-chat queues directly.
func (s *Supervisor) spawnGenericWorker(id int64) {
	_ = s.pool.Submit(func() {
		var workerErr error
		defer func() {
			if r := recover(); r != nil {
				workerErr = fmt.Errorf("panic: %v", r)
			}
			select {
			case s.exitCh <- workerExit{id: id, err: workerErr}:
			default:
			}
		}()

		// generic worker loop
		log.Infof("[generic worker %d] started", id)
		for {
			select {
			case <-s.ctx.Done():
				log.Infof("[generic worker %d] context canceled -> exiting", id)
				return
			case job, ok := <-s.jobs:
				if !ok {
					log.Infof("[generic worker %d] jobs channel closed -> exiting", id)
					return
				}
				func() {
					defer func() {
						if r := recover(); r != nil {
							log.Errorf("[generic worker %d] recovered panic from job: %v", id, r)
						}
					}()
					if err := job(s.ctx); err != nil {
						log.Errorf("[generic worker %d] job error: %v", id, err)
						// report job error to supervisor so it may decide to take action if needed
						select {
						case s.exitCh <- workerExit{id: id, err: err}:
						default:
						}
					}
				}()
			}
		}
	})
}

// -------------------- Supervisor loop & restart policy --------------------

// supervisorLoop listens for worker exits and applies restart policy (backoff + cap).
func (s *Supervisor) supervisorLoop() {
	for {
		select {
		case <-s.ctx.Done():
			return
		case we := <-s.exitCh:
			// if supervisor is shutting down, don't restart
			if s.ctx.Err() != nil {
				return
			}
			if we.err == nil {
				// normal exit (e.g., consumer finished) — mark not running and continue
				log.Infof("[supervisor] worker %d exited normally", we.id)
				s.setRunning(we.id, false)
				continue
			}
			// worker crashed (returned error or panic). Record and decide whether to restart.
			shouldRestart := s.recordAndCheckRestart(we.id)
			log.Errorf("[supervisor] worker %d exited with error: %v ; shouldRestart=%v", we.id, we.err, shouldRestart)
			// clear running flag (we will set it again when we actually spawn)
			s.setRunning(we.id, false)
			if !shouldRestart {
				continue
			}
			// compute backoff based on counts
			info := s.getRestartInfo(we.id)
			backoff := s.initialBackoff * (1 << (info.count - 1))
			if backoff > s.maxBackoff {
				backoff = s.maxBackoff
			}
			// wait backoff but respect context
			select {
			case <-time.After(backoff):
			case <-s.ctx.Done():
				return
			}
			// before restarting, check whether queue still exists
			q := queuepool.GetQueuePool().GetChatQueue(we.id)
			if q == nil {
				// queue gone — don't restart
				log.Infof("[supervisor] not restarting worker %d: queue disappeared", we.id)
				continue
			}
			// set running and resubmit worker
			s.setRunning(we.id, true)
			s.spawnDedicatedWorker(we.id)
			log.Infof("[supervisor] worker %d restarted (count=%d)", we.id, info.count)
		}
	}
}

// recordAndCheckRestart increments restart counter for id and returns whether we should restart.
func (s *Supervisor) recordAndCheckRestart(id int64) bool {
	now := time.Now()
	s.mu.Lock()
	defer s.mu.Unlock()
	info := s.restarts[id]
	if info == nil || now.Sub(info.firstCrash) > s.restartWindow {
		info = &restartInfo{count: 0, firstCrash: now}
		s.restarts[id] = info
	}
	info.count++
	if info.count > s.maxRestarts {
		// giving up until window expires
		log.Warnf("[supervisor] worker %d exceeded restart limit (%d)", id, s.maxRestarts)
		return false
	}
	return true
}

func (s *Supervisor) getRestartInfo(id int64) *restartInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.restarts[id]
}

// -------------------- runningMap helpers --------------------

func (s *Supervisor) isRunning(chatID int64) bool {
	s.runningMu.Lock()
	defer s.runningMu.Unlock()
	_, ok := s.runningMap[chatID]
	return ok
}

func (s *Supervisor) setRunning(chatID int64, running bool) {
	s.runningMu.Lock()
	defer s.runningMu.Unlock()
	if running {
		s.runningMap[chatID] = struct{}{}
	} else {
		delete(s.runningMap, chatID)
	}
}