package agent

import (
	"context"
	"errors"
)

// SafeErrorCategory classifies an error into a stable, content-free label
// suitable for logs and outward status text. Raw error text may echo provider
// bodies, credentials, prompts or tool data, so callers log the category and
// preserve the original error only as a typed cause.
func SafeErrorCategory(err error) string {
	if err == nil {
		return "none"
	}
	switch {
	case errors.Is(err, ErrContextCancelled), errors.Is(err, context.Canceled):
		return "cancellation"
	case errors.Is(err, context.DeadlineExceeded):
		return "timeout"
	case errors.Is(err, ErrCompactionStorm):
		return "compaction_storm"
	case errors.Is(err, ErrMandatoryBudgetExceeded):
		return "mandatory_budget"
	case errors.Is(err, ErrCompactionStorageFailed):
		return "storage_failure"
	case errors.Is(err, ErrMaxIterationsExceeded):
		return "max_iterations"
	case errors.Is(err, ErrNoContent):
		return "empty_response"
	case errors.Is(err, ErrUnexpectedToolCalls):
		return "unexpected_tool_calls"
	case errors.Is(err, ErrModelPanic):
		return "model_panic"
	}
	if timeoutErr, ok := errors.AsType[interface {
		error
		Timeout() bool
	}](err); ok && timeoutErr.Timeout() {
		return "timeout"
	}
	return "execution_error"
}

var (
	// ErrContextCancelled marks cancellation observed on the execution context,
	// distinguishing it from a provider error that wraps a context error.
	ErrContextCancelled = errors.New("agent execution context canceled")
	// ErrMaxIterationsExceeded is returned when the tool-calling loop exceeds
	// MaxIterations. On this error the history pointer is left in an
	// intermediate state: it ends with tool response messages without a
	// trailing assistant message. Such history MUST NOT be reused for further
	// LLM API calls without cleanup or the API will reject it.
	ErrMaxIterationsExceeded = errors.New("maximum iterations exceeded")
	// ErrNoContent is returned when response has no content or tool calls
	ErrNoContent = errors.New("no content in response")
	// ErrCompactionStorm is returned by a compaction hook to abort the tool
	// loop (e.g. repeated ineffective compaction). Return it wrapped or
	// directly; the loop matches with errors.Is.
	ErrCompactionStorm = errors.New("compaction storm: aborting tool loop")
	// ErrMandatoryBudgetExceeded is returned when mandatory session content
	// cannot fit the configured input budget after permitted compaction.
	ErrMandatoryBudgetExceeded = errors.New("mandatory session content exceeds the input budget")
	// ErrCompactionStorageFailed is returned when required compaction
	// artifacts cannot be written; the loop stops rather than continue without them.
	ErrCompactionStorageFailed = errors.New("session compaction storage failed")
	// ErrModelPanic marks a recovered panic inside the model call boundary.
	ErrModelPanic = errors.New("model call panicked")
	// ErrUnexpectedToolCalls marks a model response that requested tool calls
	// on an execution path with no tool executor. It is a technical protocol
	// error, not a model-correctable output failure.
	ErrUnexpectedToolCalls = errors.New("model returned tool calls without a tool executor")
)
