// Package scheduler provides dependency injection interfaces for the schedule_reminder tool.
package scheduler

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/cron"
)

// ContextBucket provides run storage for the scheduler tool.
// This interface is a subset of models.ContextBucket to avoid import cycles.
type ContextBucket interface {
	CreateRun(run *cron.Run) error
}

// Repository provides access to bucket storage.
// This interface abstracts models.Repository to avoid import cycles.
type Repository interface {
	GetCtxBucket(bucketName string) (ContextBucket, error)
}

// ToolExecutionError wraps execution errors with tool context.
type ToolExecutionError struct {
	ToolName string
	Err      error
}

// Error returns a formatted error message including tool name and error details.
func (e *ToolExecutionError) Error() string {
	return fmt.Sprintf("tool execution failed for '%s': %v", e.ToolName, e.Err)
}

// Unwrap returns the underlying error for use with errors.Is() and errors.As().
func (e *ToolExecutionError) Unwrap() error {
	return e.Err
}

// Parameter validation errors.
var (
	ErrInvalidDuration  = fmt.Errorf("invalid duration format")
	ErrDurationTooLarge = fmt.Errorf("duration exceeds maximum of 8760h (1 year)")
	ErrNegativeDuration = fmt.Errorf("duration must be positive")
	ErrEmptyDelay       = fmt.Errorf("delay is required")
	ErrEmptyMessage     = fmt.Errorf("message is required")
)
