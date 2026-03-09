package agent

import "errors"

var (
	// ErrMaxIterationsExceeded is returned when tool loop exceeds limit
	ErrMaxIterationsExceeded = errors.New("maximum iterations exceeded")
	// ErrNoContent is returned when response has no content or tool calls
	ErrNoContent = errors.New("no content in response")
)
