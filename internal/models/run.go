// Package models contains core data structures and interfaces.
// This file contains run-related types for scheduled task execution.
package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"time"
)

// Run status errors.
var (
	// ErrRunNotFound indicates the requested run does not exist in the bucket.
	ErrRunNotFound = errors.New("run not found")
	// ErrInvalidStatus indicates an invalid status value was provided.
	ErrInvalidStatus = errors.New("invalid run status")
	// ErrBucketNotFound indicates the runs bucket does not exist.
	ErrBucketNotFound = errors.New("runs bucket not found")
	// ErrInvalidTransition indicates an invalid status transition was attempted.
	ErrInvalidTransition = errors.New("invalid status transition")
)

// RunStatus represents the current state of a Run.
type RunStatus string

const (
	// StatusPending indicates the run is created and waiting for controller pickup.
	StatusPending RunStatus = "pending"
	// StatusRunning indicates the run is currently executing.
	StatusRunning RunStatus = "running"
	// StatusCompleted indicates the run finished successfully.
	StatusCompleted RunStatus = "completed"
	// StatusFailed indicates the run execution failed.
	StatusFailed RunStatus = "failed"
	// StatusSubmitted indicates the prompt was submitted for Direct Message Flow.
	StatusSubmitted RunStatus = "submitted"
)

// validStatuses contains all valid run status values.
var validStatuses = map[RunStatus]bool{
	StatusPending:   true,
	StatusRunning:   true,
	StatusCompleted: true,
	StatusFailed:    true,
	StatusSubmitted: true,
}

// IsValid returns true if the status is a valid RunStatus value.
func (s RunStatus) IsValid() bool {
	return validStatuses[s]
}

// Terminal returns true if the status is terminal (completed, failed, or submitted).
// Terminal runs cannot transition to any other status.
func (s RunStatus) Terminal() bool {
	return s == StatusCompleted || s == StatusFailed || s == StatusSubmitted
}

// Run represents a single execution instance of a scheduled task.
type Run struct {
	ID            string     `json:"id"`
	ChatID        int64      `json:"chat_id"`
	JobName       string     `json:"job_name"`
	Status        RunStatus  `json:"status"`
	Prompt        string     `json:"prompt"`
	RunAsSubagent bool       `json:"run_as_subagent"`
	// Agent specifies the agent name to use as system prompt for this run.
	Agent string `json:"agent,omitempty"`
	// ForkContext indicates whether this run should include full conversation context.
	ForkContext bool `json:"fork_context,omitempty"`
	// Silent suppresses visible output when true.
	Silent bool `json:"silent,omitempty"`
	ScheduledFor  time.Time  `json:"scheduled_for"`
	CreatedAt     time.Time  `json:"created_at"`
	StartedAt     *time.Time `json:"started_at,omitempty"`
	CompletedAt   *time.Time `json:"completed_at,omitempty"`
	Result        string     `json:"result,omitempty"`
	Error         string     `json:"error,omitempty"`
}

// aliasRun avoids recursion in JSON marshaling.
type aliasRun Run

// MarshalJSON implements json.Marshaler with status validation.
func (r *Run) MarshalJSON() ([]byte, error) {
	if !r.Status.IsValid() {
		return nil, ErrInvalidStatus
	}
	return json.Marshal(aliasRun(*r))
}

// UnmarshalJSON implements json.Unmarshaler with status validation.
func (r *Run) UnmarshalJSON(data []byte) error {
	var ar aliasRun
	if err := json.Unmarshal(data, &ar); err != nil {
		return err
	}
	if !ar.Status.IsValid() {
		return ErrInvalidStatus
	}
	*r = Run(ar)
	return nil
}

// validTransitions defines allowed status transitions.
// Key: current status, Value: set of allowed next statuses.
var validTransitions = map[RunStatus]map[RunStatus]bool{
	StatusPending: {
		StatusRunning:   true,
		StatusSubmitted: true,
	},
	StatusRunning: {
		StatusCompleted: true,
		StatusFailed:    true,
		StatusSubmitted: true,
	},
	StatusCompleted: {},
	StatusFailed:    {},
	StatusSubmitted: {},
}

// CanTransitionTo returns true if transitioning to the new status is valid.
func (r *Run) CanTransitionTo(newStatus RunStatus) bool {
	allowed, exists := validTransitions[r.Status]
	if !exists {
		return false
	}
	return allowed[newStatus]
}

// MarkRunning transitions the run to running status.
// Returns ErrInvalidTransition if the current status doesn't allow this transition.
func (r *Run) MarkRunning() error {
	if !r.CanTransitionTo(StatusRunning) {
		return fmt.Errorf("%w: cannot transition from %s to %s", ErrInvalidTransition, r.Status, StatusRunning)
	}
	now := time.Now()
	r.Status = StatusRunning
	r.StartedAt = &now
	return nil
}

// MarkCompleted transitions the run to completed status with the given result.
// Returns ErrInvalidTransition if the current status doesn't allow this transition.
func (r *Run) MarkCompleted(result string) error {
	if !r.CanTransitionTo(StatusCompleted) {
		return fmt.Errorf("%w: cannot transition from %s to %s", ErrInvalidTransition, r.Status, StatusCompleted)
	}
	now := time.Now()
	r.Status = StatusCompleted
	r.CompletedAt = &now
	r.Result = result
	return nil
}

// MarkFailed transitions the run to failed status with the given error message.
// Returns ErrInvalidTransition if the current status doesn't allow this transition.
func (r *Run) MarkFailed(errMsg string) error {
	if !r.CanTransitionTo(StatusFailed) {
		return fmt.Errorf("%w: cannot transition from %s to %s", ErrInvalidTransition, r.Status, StatusFailed)
	}
	now := time.Now()
	r.Status = StatusFailed
	r.CompletedAt = &now
	r.Error = errMsg
	return nil
}

// MarkSubmitted transitions the run to submitted status.
// Used for Direct Message Flow when prompt is successfully queued.
func (r *Run) MarkSubmitted(result string) error {
	if !r.CanTransitionTo(StatusSubmitted) {
		return fmt.Errorf("%w: cannot transition from %s to %s", ErrInvalidTransition, r.Status, StatusSubmitted)
	}
	now := time.Now()
	r.Status = StatusSubmitted
	r.CompletedAt = &now
	r.Result = result
	return nil
}
