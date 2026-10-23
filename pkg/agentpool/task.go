package agentpool

import (
	"context"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Agent is the interface for agent execution.
// Implemented by *agent.Agent from pkg/lightweight-agent.
// Use this interface for testing with mock implementations.
type Agent interface {
	Execute(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error)
}

// AgentResult holds the result of agent execution.
// This is a minimal definition for T003; T004 will expand documentation.
//
// Delivered to the OnComplete callback when execution finishes.
// Always check Error before using Response.
type AgentResult struct {
	// TaskID matches the submitted task's ID.
	TaskID string

	// Response is the LLM response (nil on error).
	Response *llms.ContentResponse

	// Error is the execution error (nil on success).
	Error error

	// Duration is the total execution time.
	Duration time.Duration
}

// AgentTask represents a single agent execution task.
//
// History is mutated in-place during execution (matches agent design).
// This is efficient for large conversation histories.
//
// Example:
//
//	history := agent.BuildHistory("You are helpful.", "Hello!", nil)
//	task := &AgentTask{
//	    ID:      "chat-123",
//	    Agent:   myAgent,
//	    History: &history,  // Pass by pointer
//	    LLMOptions: []llms.CallOption{
//	        llms.WithTools(tools),
//	    },
//	    OnComplete: func(result *AgentResult) {
//	        // Handle result
//	    },
//	}
type AgentTask struct {
	// ID is the task identifier.
	// If empty, a ULID is auto-generated on submission.
	// Use meaningful IDs for tracing and debugging.
	ID string

	// Agent is the lightweight agent instance to execute.
	// Required - must not be nil.
	//
	// Create agents using agent.New():
	//   ag := agent.New(llm, executor, agent.WithMaxIterations(25))
	Agent Agent

	// History is the message history, passed by pointer.
	// The agent mutates this in-place during execution.
	//
	// Required - must not be nil pointer.
	// An empty slice is valid, but nil pointer returns ErrInvalidTask.
	//
	// Use agent.BuildHistory() to construct:
	//   history := agent.BuildHistory(systemPrompt, userRequest, memory)
	History *[]llms.MessageContent

	// LLMOptions are passed to the agent's Execute method.
	// Typically includes:
	//   - llms.WithTools(tools) - Enable tool calling
	//   - llms.WithTemperature(0.7) - Control randomness
	//   - llms.WithModel("gpt-4") - Specify model
	LLMOptions []llms.CallOption

	// Timeout is an optional per-task execution timeout. Zero (the default)
	// means the pool-wide TaskTimeout applies; a positive value overrides it
	// for this task only. Cancellation still propagates from the caller
	// context regardless of which deadline applies.
	Timeout time.Duration

	// OnComplete is called when execution finishes.
	// May be nil for fire-and-forget tasks.
	//
	// The callback is always called, even on error or panic.
	// Check result.Error to determine success.
	//
	// Note: Callback runs in a pool worker goroutine.
	// Use synchronization if accessing shared state.
	OnComplete func(*AgentResult)
}

// Validate checks if the task has valid configuration.
// Returns ErrInvalidTask if Agent is nil or History is a nil pointer.
// An empty (non-nil) history slice is valid.
func (t *AgentTask) Validate() error {
	if t.Agent == nil {
		return ErrInvalidTask
	}
	if t.History == nil {
		return ErrInvalidTask
	}
	return nil
}

// PoolStats contains pool statistics.
//
// Custom counters track application-level metrics:
//   - SubmittedTasks: Total tasks submitted via Submit/SubmitSync/SubmitGroup
//   - CompletedTasks: Tasks that finished (success or error)
//   - FailedTasks: Tasks that returned errors
//
// Pond built-in metrics provide operational visibility:
//   - RunningWorkers: Active goroutines in the pool
//   - WaitingTasks: Tasks queued but not started
//
// Example:
//
//	stats := pool.Stats()
//	fmt.Printf("Submitted: %d, Completed: %d, Failed: %d\n",
//	    stats.SubmittedTasks, stats.CompletedTasks, stats.FailedTasks)
//	fmt.Printf("Running: %d, Waiting: %d\n",
//	    stats.RunningWorkers, stats.WaitingTasks)
type PoolStats struct {
	// SubmittedTasks is the total number of tasks submitted.
	// Incremented atomically on each Submit call.
	SubmittedTasks uint64

	// CompletedTasks is the number of completed tasks.
	// Incremented atomically when task finishes (success or error).
	CompletedTasks uint64

	// FailedTasks is the number of tasks that returned errors.
	// Incremented atomically when task returns non-nil error.
	FailedTasks uint64

	// RunningWorkers is the current number of running workers.
	// From pond's built-in metrics.
	RunningWorkers int64

	// WaitingTasks is the number of tasks waiting in queue.
	// From pond's built-in metrics.
	WaitingTasks uint64
}
