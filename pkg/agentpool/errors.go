package agentpool

import "errors"

var (
	// ErrGenerationContextEnded identifies cancellation or expiry owned by the caller or worker.
	ErrGenerationContextEnded = errors.New("single generation caller or worker context ended")

	// ErrPoolFull is returned when non-blocking submission fails
	// because the task queue is at capacity.
	//
	// This only occurs when pool is configured with WithNonBlocking(true).
	// To handle this error, either:
	//   - Wait and retry
	//   - Use SubmitSync which blocks until result is ready
	//   - Increase QueueSize in pool configuration
	ErrPoolFull = errors.New("agent pool queue is full")

	// ErrPoolStopped is returned when submitting to a stopped pool.
	//
	// After Stop() or StopAndWait() is called, no new tasks are accepted.
	// In-flight tasks continue to completion.
	ErrPoolStopped = errors.New("agent pool is stopped")

	// ErrTaskTimeout is returned when a task exceeds its configured timeout.
	//
	// This can occur when:
	//   - The task takes longer than the TaskTimeout option
	//   - The context deadline is exceeded
	//
	// Note: pond v2 may return context.DeadlineExceeded instead,
	// so check with errors.Is(err, context.DeadlineExceeded) as well.
	ErrTaskTimeout = errors.New("task execution timeout")

	// ErrInvalidTask is returned for invalid task configuration.
	//
	// A task is invalid if:
	//   - Agent is nil
	//   - History pointer is nil
	//
	// Note: An empty history slice is valid, but a nil pointer is not.
	ErrInvalidTask = errors.New("invalid task: agent and history are required")

	// ErrInvalidSingleGeneration is returned when a single-generation request
	// is missing its model or carries tool declarations.
	ErrInvalidSingleGeneration = errors.New("invalid single generation request")

	// ErrInlineUnavailable is returned when a requested inline
	// single-generation capability is not active for this pool's task
	// execution, including revoked capabilities and capabilities from another
	// pool.
	ErrInlineUnavailable = errors.New("inline single generation is not available")

	// ErrInlineInProgress is returned when an inline single-generation
	// capability is already executing; nested re-entry and concurrent reuse
	// are rejected.
	ErrInlineInProgress = errors.New("inline single generation is already in progress")
)
