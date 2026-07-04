package agent

import "errors"

var (
	// ErrMaxIterationsExceeded is returned when the tool-calling loop exceeds
	// MaxIterations. On this error the history pointer is left in an
	// intermediate state: it ends with tool response messages without a
	// trailing assistant message. Such history MUST NOT be reused for further
	// LLM API calls without cleanup or the API will reject it.
	ErrMaxIterationsExceeded = errors.New("maximum iterations exceeded")
	// ErrNoContent is returned when response has no content or tool calls
	ErrNoContent = errors.New("no content in response")
)
