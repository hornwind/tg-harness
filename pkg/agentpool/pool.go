package agentpool

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/alitto/pond/v2"
	"go.bryk.io/pkg/ulid"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// AgentPool manages concurrent execution of lightweight agents.
//
// The pool wraps pond.Pool with agent-specific features:
//   - Per-task timeout via context
//   - Callback-based result delivery
//   - Graceful shutdown with WaitGroup tracking
//   - Built-in metrics collection
//
// Create with New():
//
//	pool := agentpool.New(
//	    agentpool.WithMaxWorkers(20),
//	    agentpool.WithTaskTimeout(2*time.Minute),
//	)
//	defer pool.StopAndWait()
type AgentPool struct {
	// pool is the underlying pond worker pool.
	// Created with pond.NewPool() in the constructor.
	pool pond.Pool

	// options holds the pool configuration.
	// Set during construction via functional options.
	options Options

	// cancel cancels the pool context.
	// Called by Stop() to signal shutdown.
	cancel context.CancelFunc

	// wg tracks in-flight tasks for graceful shutdown.
	// Incremented on Submit, decremented on completion.
	// StopAndWait() blocks until this reaches zero.
	wg sync.WaitGroup

	// submitted is the total number of submitted tasks.
	// Use atomic operations for thread-safety.
	// Incremented on every Submit, SubmitSync, SubmitGroup call.
	submitted uint64

	// completed is the number of completed tasks.
	// Use atomic operations for thread-safety.
	// Incremented when task finishes (success or error).
	completed uint64

	// failed is the number of tasks that returned errors.
	// Use atomic operations for thread-safety.
	// Incremented when task returns non-nil error.
	failed uint64

	// stopOnce ensures Stop() is idempotent.
	// Multiple calls to Stop() are safe.
	stopOnce sync.Once

	// stopped is set to true when Stop() is called.
	// Checked by Submit/SubmitSync/SubmitGroup to reject new tasks.
	stopped atomic.Bool
}

// New creates a new agent pool with the given options.
//
// Default configuration:
//   - MaxWorkers: 32
//   - QueueSize: 100
//   - TaskTimeout: 60 minutes
//   - MaxRetries: 3
//   - RetryBackoff: 1 second
//
// Example:
//
//	// Basic pool
//	pool := agentpool.New()
//	defer pool.StopAndWait()
//
//	// Custom configuration
//	pool := agentpool.New(
//	    agentpool.WithMaxWorkers(20),
//	    agentpool.WithQueueSize(500),
//	    agentpool.WithTaskTimeout(2*time.Minute),
//	    agentpool.WithNonBlocking(true),
//	)
//	defer pool.StopAndWait()
func New(opts ...Option) *AgentPool {
	// Start with defaults
	options := defaultOptions()

	// Apply functional options
	for _, opt := range opts {
		opt(&options)
	}

	// Create pool context for lifecycle management
	ctx, cancel := context.WithCancel(context.Background())

	// Build pond options
	pondOpts := []pond.Option{
		pond.WithContext(ctx),
	}
	if options.QueueSize > 0 {
		pondOpts = append(pondOpts, pond.WithQueueSize(options.QueueSize))
	}
	if options.NonBlocking {
		pondOpts = append(pondOpts, pond.WithNonBlocking(true))
	}

	// Create and return pool
	return &AgentPool{
		pool:    pond.NewPool(options.MaxWorkers, pondOpts...),
		options: options,
		cancel:  cancel,
		// wg is zero-valued and ready for use (sync.WaitGroup doesn't need explicit initialization)
	}
}

// Submit submits an agent task for asynchronous execution.
// Returns immediately; result delivered via OnComplete callback.
//
// The ctx parameter provides context values (e.g., request ID, chat ID)
// that are propagated to the task execution. The timeout is derived from
// the pool's context for proper cancellation when the pool stops.
//
// Returns errors:
//   - ErrInvalidTask: agent or history is nil
//   - ErrPoolStopped: pool has been stopped
//   - ErrPoolFull: queue is full (only with NonBlocking mode)
//
// Example:
//
//	err := pool.Submit(ctx, &agentpool.AgentTask{
//	    Agent:   myAgent,
//	    History: &history,
//	    OnComplete: func(result *AgentResult) {
//	        if result.Error != nil {
//	            log.Printf("Failed: %v", result.Error)
//	            return
//	        }
//	        fmt.Println(result.Response.Choices[0].Content)
//	    },
//	})
func (p *AgentPool) Submit(ctx context.Context, task *AgentTask) error {
	// Validate task
	if task.Agent == nil || task.History == nil {
		return ErrInvalidTask
	}

	// Auto-generate ID if empty
	if task.ID == "" {
		id, err := ulid.New()
		if err != nil {
			return fmt.Errorf("generate task ID: %w", err)
		}
		task.ID = id.String()
	}

	// Check if pool is stopped (explicit flag, not caller context)
	if p.stopped.Load() {
		return ErrPoolStopped
	}

	// Reject a dead caller context promptly with the correct error.
	// The stopped flag above handles an actual pool Stop(); this handles
	// a caller context that is already cancelled or expired.
	select {
	case <-ctx.Done():
		return ctx.Err()
	default:
	}

	// Increment submitted counter BEFORE submission (fixes race condition)
	atomic.AddUint64(&p.submitted, 1)
	p.wg.Add(1)

	// Extract requestID from caller's context to propagate to task context
	requestID, _ := requeststate.GetRequestIDFromContext(ctx)

	_, ok := p.pool.TrySubmit(func() {
		defer p.wg.Done()

		start := time.Now()
		result := &AgentResult{TaskID: task.ID}

		// Per-task timeout overrides the pool-wide default when set.
		timeout := p.options.TaskTimeout
		if task.Timeout > 0 {
			timeout = task.Timeout
		}

		// Create timeout context from provided context (for proper cancellation)
		taskCtx, cancel := context.WithTimeout(ctx, timeout)
		defer cancel()

		// Propagate requestID from caller's context to task context
		if requestID != "" {
			taskCtx = requeststate.SetRequestIDInContext(taskCtx, requestID)
		}

		// Execute agent
		result.Response, result.Error = task.Agent.Execute(
			taskCtx,
			task.History,
			task.LLMOptions...,
		)
		result.Duration = time.Since(start)

		// Update metrics using atomic operations
		atomic.AddUint64(&p.completed, 1)
		if result.Error != nil {
			atomic.AddUint64(&p.failed, 1)
		}

		// Call completion callback with panic recovery
		if task.OnComplete != nil {
			p.callOnComplete(task, result)
		}
	})

	if !ok {
		// Decrement counters if submission failed
		atomic.AddUint64(&p.submitted, ^uint64(0)) // Decrement by 1
		p.wg.Done()
		return ErrPoolFull
	}

	return nil
}

// callOnComplete safely calls the OnComplete callback with panic recovery.
func (p *AgentPool) callOnComplete(task *AgentTask, result *AgentResult) {
	defer func() {
		if r := recover(); r != nil {
			if p.options.Logger != nil {
				p.options.Logger.WithString("taskID", task.ID).WithAny("panic", r).
					Error("callback panic recovered")
			}
		}
	}()
	task.OnComplete(result)
}

// Stats returns current pool statistics.
//
// Custom counters track application-level metrics:
//   - SubmittedTasks: Total submitted via Submit/SubmitSync/SubmitGroup
//   - CompletedTasks: Tasks that finished (success or error)
//   - FailedTasks: Tasks that returned errors
//
// Example:
//
//	stats := pool.Stats()
//	fmt.Printf("Throughput: %d/%d tasks completed\n",
//	    stats.CompletedTasks, stats.SubmittedTasks)
//	if stats.FailedTasks > 0 {
//	    fmt.Printf("Failure rate: %.2f%%\n",
//	        float64(stats.FailedTasks)/float64(stats.CompletedTasks)*100)
//	}
func (p *AgentPool) Stats() PoolStats {
	return PoolStats{
		SubmittedTasks: atomic.LoadUint64(&p.submitted),
		CompletedTasks: atomic.LoadUint64(&p.completed),
		FailedTasks:    atomic.LoadUint64(&p.failed),
		// RunningWorkers and WaitingTasks would require pond pool metrics
		// which are not exposed in pond v2 Pool interface.
		// These can be added later if pond provides them.
		RunningWorkers: 0,
		WaitingTasks:   0,
	}
}

// SubmitSync submits a task and waits for the result.
//
// The ctx parameter is for the caller's timeout/cancellation.
// If ctx is cancelled, the task continues running in the pool,
// but this method returns ctx.Err() immediately.
//
// To cancel the task itself, use pool.Stop().
//
// Returns:
//   - result, nil: Task completed successfully
//   - result, error: Task completed with error (check result.Error too)
//   - nil, ErrInvalidTask: Invalid task configuration
//   - nil, ErrPoolStopped: Pool has been stopped
//   - nil, ctx.Err(): Caller context cancelled (task still running)
//
// Example:
//
//	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
//	defer cancel()
//
//	result, err := pool.SubmitSync(ctx, &agentpool.AgentTask{
//	    Agent:   myAgent,
//	    History: &history,
//	})
//	if err != nil {
//	    return err
//	}
//	fmt.Println(result.Response.Choices[0].Content)
func (p *AgentPool) SubmitSync(ctx context.Context, task *AgentTask) (*AgentResult, error) {
	// Auto-generate ID if empty (match Submit behavior)
	if task.ID == "" {
		id, err := ulid.New()
		if err != nil {
			return nil, fmt.Errorf("generate task ID: %w", err)
		}
		task.ID = id.String()
	}

	// Validate task before proceeding
	if task.Agent == nil || task.History == nil {
		return nil, ErrInvalidTask
	}

	// Check if pool is stopped (explicit flag, not caller context)
	if p.stopped.Load() {
		return nil, ErrPoolStopped
	}

	// Reject a dead caller context promptly with the correct error.
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}

	// Buffered channel for result
	resultCh := make(chan *AgentResult, 1)

	// Preserve any existing callback
	originalCallback := task.OnComplete
	task.OnComplete = func(result *AgentResult) {
		// Call original callback first (if any)
		if originalCallback != nil {
			originalCallback(result)
		}
		// Then deliver result
		resultCh <- result
	}

	// Submit the task (pass ctx for requestID propagation)
	if err := p.Submit(ctx, task); err != nil {
		return nil, err
	}

	// Wait for result or caller context
	select {
	case result := <-resultCh:
		// Task completed, return result with its error
		return result, result.Error
	case <-ctx.Done():
		// Caller context cancelled
		// Drain the channel in background to prevent memory leak
		// Task continues running but caller gets ctx.Err()
		go func() {
			<-resultCh
		}()
		return nil, ctx.Err()
	}
}

// SubmitGroup submits multiple tasks as a group.
//
// Returns the first error encountered via group.Wait().
// For per-task error handling, use OnComplete callbacks.
//
// All tasks are validated before any submission starts.
// If validation fails, no tasks are submitted.
//
// The ctx parameter provides context values (e.g., request ID) that are
// propagated to each task execution.
//
// Example:
//
//	tasks := []*agentpool.AgentTask{
//	    {ID: "task-1", Agent: agent1, History: &history1},
//	    {ID: "task-2", Agent: agent2, History: &history2},
//	    {ID: "task-3", Agent: agent3, History: &history3},
//	}
//
//	if err := pool.SubmitGroup(ctx, tasks); err != nil {
//	    log.Printf("Group failed: %v", err)
//	}
func (p *AgentPool) SubmitGroup(ctx context.Context, tasks []*AgentTask) error {
	// Handle empty slice
	if len(tasks) == 0 {
		return nil
	}

	// Validate all tasks first (fail-fast)
	for _, task := range tasks {
		if task.Agent == nil || task.History == nil {
			return ErrInvalidTask
		}
		if task.ID == "" {
			id, err := ulid.New()
			if err != nil {
				return fmt.Errorf("generate task ID: %w", err)
			}
			task.ID = id.String()
		}
	}

	// Check if pool is stopped (explicit flag, not caller context)
	if p.stopped.Load() {
		return ErrPoolStopped
	}

	// Reject a dead caller context promptly with the correct error.
	select {
	case <-ctx.Done():
		return ctx.Err()
	default:
	}

	// Extract requestID from caller's context to propagate to task contexts
	requestID, _ := requeststate.GetRequestIDFromContext(ctx)

	// Track in-flight tasks for graceful shutdown
	p.wg.Add(len(tasks))
	group := p.pool.NewGroup()

	for _, task := range tasks {
		task := task // Capture loop variable
		atomic.AddUint64(&p.submitted, 1)

		group.SubmitErr(func() error {
			defer p.wg.Done() // Signal completion for graceful shutdown

			start := time.Now()
			result := &AgentResult{TaskID: task.ID}

			// Per-task timeout overrides the pool-wide default when set.
			timeout := p.options.TaskTimeout
			if task.Timeout > 0 {
				timeout = task.Timeout
			}

			// Create timeout context from pool's context (for proper cancellation)
			taskCtx, cancel := context.WithTimeout(ctx, timeout)
			defer cancel()

			// Propagate requestID from caller's context to task context
			if requestID != "" {
				taskCtx = requeststate.SetRequestIDInContext(taskCtx, requestID)
			}

			// Execute agent
			result.Response, result.Error = task.Agent.Execute(
				taskCtx,
				task.History,
				task.LLMOptions...,
			)
			result.Duration = time.Since(start)

			// Update metrics atomically
			atomic.AddUint64(&p.completed, 1)
			if result.Error != nil {
				atomic.AddUint64(&p.failed, 1)
			}

			// Call completion callback with panic recovery
			if task.OnComplete != nil {
				p.callOnComplete(task, result)
			}

			// Return error for group.Wait() to detect failures
			return result.Error
		})
	}

	// Returns first error encountered, or nil if all succeeded
	return group.Wait()
}

// Stop gracefully shuts down the pool.
//
// After Stop() is called:
//   - No new tasks are accepted (Submit returns ErrPoolStopped)
//   - In-flight and queued accepted tasks run to completion, firing their
//     callbacks, before the parent context is cancelled
//
// Stop() is idempotent and thread-safe. Multiple calls are safe.
//
// Example:
//
//	pool := agentpool.New()
//	// ... submit tasks ...
//	pool.Stop()  // Stop accepting new tasks
//	// Accepted tasks drain to completion
func (p *AgentPool) Stop() {
	p.stopOnce.Do(func() {
		p.stopped.Store(true) // Reject new submissions before stopping
		// Drain before cancel: pond skips the submitted closure (and its
		// wg.Done) when its context is already cancelled, which would leak
		// WaitGroup slots and hang StopAndWait. pool.Stop is non-blocking,
		// so wait for the drain in the background.
		stop := p.pool.Stop()
		go func() {
			_ = stop.Wait()
			p.cancel()
		}()
	})
}

// StopAndWait stops the pool and waits for all tasks to complete.
//
// This is the recommended shutdown method. It ensures:
//   - No new tasks are accepted
//   - All in-flight tasks complete
//   - All callbacks are called
//
// StopAndWait() is idempotent and thread-safe. Multiple calls are safe.
//
// Example:
//
//	pool := agentpool.New()
//	// ... submit tasks ...
//	pool.StopAndWait()  // Wait for all tasks to finish
//	// All tasks have completed
func (p *AgentPool) StopAndWait() {
	p.Stop()    // Stop accepting new tasks (idempotent)
	p.wg.Wait() // Wait for all task goroutines to finish
}

// StopAndWaitTimeout stops the pool and waits for all tasks to complete
// or until the timeout elapses.
//
// Returns true if all tasks completed, false if timeout was reached.
// Even if timeout is reached, the pool is stopped and no new tasks are accepted.
//
// Example:
//
//	pool := agentpool.New()
//	// ... submit tasks ...
//	if !pool.StopAndWaitTimeout(30 * time.Second) {
//	    log.Warn("Some tasks did not complete within timeout")
//	}
func (p *AgentPool) StopAndWaitTimeout(timeout time.Duration) bool {
	p.Stop() // Stop accepting new tasks (idempotent)

	// Create a channel to signal WaitGroup completion
	done := make(chan struct{})
	go func() {
		p.wg.Wait()
		close(done)
	}()

	select {
	case <-done:
		return true
	case <-time.After(timeout):
		return false
	}
}
