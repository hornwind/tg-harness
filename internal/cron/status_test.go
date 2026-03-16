package cron

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestRunStatus_IsValid(t *testing.T) {
	tests := []struct {
		name     string
		status   RunStatus
		expected bool
	}{
		{"pending is valid", StatusPending, true},
		{"running is valid", StatusRunning, true},
		{"completed is valid", StatusCompleted, true},
		{"failed is valid", StatusFailed, true},
		{"submitted is valid", StatusSubmitted, true},
		{"empty is invalid", RunStatus(""), false},
		{"unknown is invalid", RunStatus("unknown"), false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, tt.status.IsValid())
		})
	}
}

func TestRunStatus_Terminal(t *testing.T) {
	tests := []struct {
		name     string
		status   RunStatus
		expected bool
	}{
		{"pending is not terminal", StatusPending, false},
		{"running is not terminal", StatusRunning, false},
		{"completed is terminal", StatusCompleted, true},
		{"failed is terminal", StatusFailed, true},
		{"submitted is terminal", StatusSubmitted, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, tt.status.Terminal())
		})
	}
}
