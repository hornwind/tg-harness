package cron

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRun_MarshalJSON(t *testing.T) {
	t.Run("successful marshaling with valid status", func(t *testing.T) {
		now := time.Now()
		run := &Run{
			ID:            "test-id",
			ChatID:        12345,
			JobName:       "test-job",
			Status:        StatusPending,
			Prompt:        "test prompt",
			RunAsSubagent: true,
			ScheduledFor:  now,
			CreatedAt:     now,
		}

		data, err := json.Marshal(run)
		require.NoError(t, err)
		assert.Contains(t, string(data), `"status":"pending"`)
		assert.Contains(t, string(data), `"run_as_subagent":true`)
	})

	t.Run("marshaling with nil pointers", func(t *testing.T) {
		run := &Run{
			ID:            "test-id",
			ChatID:        12345,
			JobName:       "test-job",
			Status:        StatusPending,
			Prompt:        "test prompt",
			RunAsSubagent: false,
			ScheduledFor:  time.Now(),
			CreatedAt:     time.Now(),
			StartedAt:     nil,
			CompletedAt:   nil,
		}

		data, err := json.Marshal(run)
		require.NoError(t, err)
		// Nil pointers should be omitted
		assert.NotContains(t, string(data), `"started_at"`)
		assert.NotContains(t, string(data), `"completed_at"`)
	})

	t.Run("error on invalid status", func(t *testing.T) {
		run := &Run{
			ID:     "test-id",
			Status: RunStatus("invalid"),
		}

		_, err := json.Marshal(run)
		assert.ErrorIs(t, err, ErrInvalidStatus)
	})
}

func TestRun_UnmarshalJSON(t *testing.T) {
	t.Run("successful unmarshaling", func(t *testing.T) {
		jsonData := `{
			"id": "test-id",
			"chat_id": 12345,
			"job_name": "test-job",
			"status": "pending",
			"prompt": "test prompt",
			"run_as_subagent": true,
			"scheduled_for": "2024-01-01T00:00:00Z",
			"created_at": "2024-01-01T00:00:00Z"
		}`

		var run Run
		err := json.Unmarshal([]byte(jsonData), &run)
		require.NoError(t, err)
		assert.Equal(t, "test-id", run.ID)
		assert.Equal(t, int64(12345), run.ChatID)
		assert.Equal(t, StatusPending, run.Status)
		assert.True(t, run.RunAsSubagent)
	})

	t.Run("run_as_subagent defaults to false when omitted", func(t *testing.T) {
		jsonData := `{
			"id": "test-id",
			"status": "pending",
			"scheduled_for": "2024-01-01T00:00:00Z",
			"created_at": "2024-01-01T00:00:00Z"
		}`

		var run Run
		err := json.Unmarshal([]byte(jsonData), &run)
		require.NoError(t, err)
		assert.False(t, run.RunAsSubagent)
	})

	t.Run("error on invalid status", func(t *testing.T) {
		jsonData := `{
			"id": "test-id",
			"status": "invalid_status"
		}`

		var run Run
		err := json.Unmarshal([]byte(jsonData), &run)
		assert.ErrorIs(t, err, ErrInvalidStatus)
	})

	t.Run("error on malformed JSON", func(t *testing.T) {
		jsonData := `{invalid json}`

		var run Run
		err := json.Unmarshal([]byte(jsonData), &run)
		assert.Error(t, err)
	})
}

func TestRun_JSONRoundTrip(t *testing.T) {
	t.Run("complete run round-trip", func(t *testing.T) {
		now := time.Now()
		started := now.Add(1 * time.Hour)
		completed := now.Add(2 * time.Hour)

		original := &Run{
			ID:            "test-id",
			ChatID:        12345,
			JobName:       "test-job",
			Status:        StatusCompleted,
			Prompt:        "test prompt",
			RunAsSubagent: true,
			ScheduledFor:  now,
			CreatedAt:     now,
			StartedAt:     &started,
			CompletedAt:   &completed,
			Result:        "test result",
			Error:         "",
		}

		data, err := json.Marshal(original)
		require.NoError(t, err)

		var unmarshaled Run
		err = json.Unmarshal(data, &unmarshaled)
		require.NoError(t, err)

		assert.Equal(t, original.ID, unmarshaled.ID)
		assert.Equal(t, original.ChatID, unmarshaled.ChatID)
		assert.Equal(t, original.JobName, unmarshaled.JobName)
		assert.Equal(t, original.Status, unmarshaled.Status)
		assert.Equal(t, original.Prompt, unmarshaled.Prompt)
		assert.Equal(t, original.RunAsSubagent, unmarshaled.RunAsSubagent)
		assert.Equal(t, original.Result, unmarshaled.Result)
		assert.NotZero(t, unmarshaled.ScheduledFor)
		assert.NotZero(t, unmarshaled.CreatedAt)
		assert.NotNil(t, unmarshaled.StartedAt)
		assert.NotNil(t, unmarshaled.CompletedAt)
	})
}

func TestRun_CanTransitionTo(t *testing.T) {
	tests := []struct {
		name        string
		from        RunStatus
		to          RunStatus
		canTransfer bool
	}{
		{"pending to running", StatusPending, StatusRunning, true},
		{"pending to submitted", StatusPending, StatusSubmitted, true},
		{"pending to completed", StatusPending, StatusCompleted, false},
		{"pending to failed", StatusPending, StatusFailed, false},
		{"running to completed", StatusRunning, StatusCompleted, true},
		{"running to failed", StatusRunning, StatusFailed, true},
		{"running to submitted", StatusRunning, StatusSubmitted, true},
		{"running to pending", StatusRunning, StatusPending, false},
		{"completed to running", StatusCompleted, StatusRunning, false},
		{"completed to failed", StatusCompleted, StatusFailed, false},
		{"failed to running", StatusFailed, StatusRunning, false},
		{"failed to completed", StatusFailed, StatusCompleted, false},
		{"submitted to running", StatusSubmitted, StatusRunning, false},
		{"submitted to completed", StatusSubmitted, StatusCompleted, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			run := &Run{Status: tt.from}
			assert.Equal(t, tt.canTransfer, run.CanTransitionTo(tt.to))
		})
	}
}

func TestRun_MarkRunning(t *testing.T) {
	t.Run("successful transition from pending", func(t *testing.T) {
		run := &Run{Status: StatusPending}
		err := run.MarkRunning()
		require.NoError(t, err)
		assert.Equal(t, StatusRunning, run.Status)
		assert.NotNil(t, run.StartedAt)
	})

	t.Run("error when already running", func(t *testing.T) {
		run := &Run{Status: StatusRunning}
		err := run.MarkRunning()
		assert.ErrorIs(t, err, ErrInvalidTransition)
	})

	t.Run("error when completed", func(t *testing.T) {
		run := &Run{Status: StatusCompleted}
		err := run.MarkRunning()
		assert.ErrorIs(t, err, ErrInvalidTransition)
	})

	t.Run("error when failed", func(t *testing.T) {
		run := &Run{Status: StatusFailed}
		err := run.MarkRunning()
		assert.ErrorIs(t, err, ErrInvalidTransition)
	})
}

func TestRun_MarkCompleted(t *testing.T) {
	t.Run("successful transition from running", func(t *testing.T) {
		run := &Run{Status: StatusRunning}
		err := run.MarkCompleted("test result")
		require.NoError(t, err)
		assert.Equal(t, StatusCompleted, run.Status)
		assert.Equal(t, "test result", run.Result)
		assert.NotNil(t, run.CompletedAt)
	})

	t.Run("error when pending", func(t *testing.T) {
		run := &Run{Status: StatusPending}
		err := run.MarkCompleted("test result")
		assert.ErrorIs(t, err, ErrInvalidTransition)
	})

	t.Run("error when already completed", func(t *testing.T) {
		run := &Run{Status: StatusCompleted}
		err := run.MarkCompleted("test result")
		assert.ErrorIs(t, err, ErrInvalidTransition)
	})
}

func TestRun_MarkFailed(t *testing.T) {
	t.Run("successful transition from running", func(t *testing.T) {
		run := &Run{Status: StatusRunning}
		err := run.MarkFailed("test error message")
		require.NoError(t, err)
		assert.Equal(t, StatusFailed, run.Status)
		assert.Equal(t, "test error message", run.Error)
		assert.NotNil(t, run.CompletedAt)
	})

	t.Run("error when pending", func(t *testing.T) {
		run := &Run{Status: StatusPending}
		err := run.MarkFailed("test error")
		assert.ErrorIs(t, err, ErrInvalidTransition)
	})

	t.Run("error when already failed", func(t *testing.T) {
		run := &Run{Status: StatusFailed}
		err := run.MarkFailed("another error")
		assert.ErrorIs(t, err, ErrInvalidTransition)
	})
}

func TestRun_MarkSubmitted(t *testing.T) {
	t.Run("successful transition from pending", func(t *testing.T) {
		run := &Run{Status: StatusPending}
		err := run.MarkSubmitted("prompt submitted to queue")
		require.NoError(t, err)
		assert.Equal(t, StatusSubmitted, run.Status)
		assert.Equal(t, "prompt submitted to queue", run.Result)
		assert.NotNil(t, run.CompletedAt)
	})

	t.Run("successful transition from running", func(t *testing.T) {
		run := &Run{Status: StatusRunning}
		err := run.MarkSubmitted("prompt submitted to queue")
		require.NoError(t, err)
		assert.Equal(t, StatusSubmitted, run.Status)
		assert.Equal(t, "prompt submitted to queue", run.Result)
		assert.NotNil(t, run.CompletedAt)
	})

	t.Run("error when already submitted", func(t *testing.T) {
		run := &Run{Status: StatusSubmitted}
		err := run.MarkSubmitted("another result")
		assert.ErrorIs(t, err, ErrInvalidTransition)
	})
}
