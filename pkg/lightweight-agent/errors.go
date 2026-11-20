package agent

import "errors"

var (
	// ErrContextCancelled marks cancellation observed on the execution context,
	// distinguishing it from a provider error that wraps a context error.
	ErrContextCancelled = errors.New("agent execution context cancelled")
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
)
