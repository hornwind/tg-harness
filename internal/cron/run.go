// Package cron provides scheduled task execution.
// Run types are re-exported from models to avoid import cycles.
package cron

import (
	"github.com/hornwind/tg-harness/internal/models"
)

// Run represents a single execution instance of a scheduled task.
type Run = models.Run

// RunStatus represents the current state of a Run.
type RunStatus = models.RunStatus

// Status constants re-exported from models for backward compatibility.
const (
	StatusPending   = models.StatusPending
	StatusRunning   = models.StatusRunning
	StatusCompleted = models.StatusCompleted
	StatusFailed    = models.StatusFailed
	StatusSubmitted = models.StatusSubmitted
)

// Error variables re-exported from models for backward compatibility.
var (
	ErrRunNotFound       = models.ErrRunNotFound
	ErrInvalidStatus     = models.ErrInvalidStatus
	ErrBucketNotFound    = models.ErrBucketNotFound
	ErrInvalidTransition = models.ErrInvalidTransition
)
