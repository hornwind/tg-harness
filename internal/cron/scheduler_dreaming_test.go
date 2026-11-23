package cron

import (
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDreamingJobRegistration(t *testing.T) {
	dreamingJobs := []config.DreamingJobConfig{
		{ChatID: "123456789", Schedule: "TZ=UTC 0 3 * * *"},
		{ChatID: "-1001234567890", Schedule: "CRON_TZ=Europe/Moscow 30 2 * * *"},
	}

	t.Run("registers one entry per chat with deterministic dreaming job names", func(t *testing.T) {
		repo := newMockRepository()
		scheduler, err := NewScheduler(newMockConfig(nil), repo, make(chan struct{}, 1))
		require.NoError(t, err)

		require.NoError(t, scheduler.RegisterDreamingJobs(dreamingJobs))
		assert.Empty(t, scheduler.GetRegistrationErrors())

		require.Len(t, scheduler.entryIDs, 2)
		for _, job := range dreamingJobs {
			wantName := config.DreamingJobName(job.ChatID)
			_, ok := scheduler.entryIDs[wantName]
			assert.True(t, ok, "missing entry for %q", wantName)
		}
		assert.Contains(t, scheduler.entryIDs, "dreaming:123456789")
		assert.Contains(t, scheduler.entryIDs, "dreaming:-1001234567890")
	})

	t.Run("registers nothing until explicitly invoked", func(t *testing.T) {
		repo := newMockRepository()
		generic := []config.JobConfig{
			{Name: "generic-job", Schedule: "0 9 * * *", ChatID: 123, Prompt: "hi", Enabled: true},
		}
		scheduler, err := NewScheduler(newMockConfig(generic), repo, make(chan struct{}, 1))
		require.NoError(t, err)

		// Ordinary construction registers only the generic job; dreaming
		// entries appear solely through the registration call the cron
		// gate controls.
		require.Len(t, scheduler.entryIDs, 1)
		_, ok := scheduler.entryIDs["dreaming:123456789"]
		assert.False(t, ok)

		require.NoError(t, scheduler.RegisterDreamingJobs(dreamingJobs[:1]))
		require.Len(t, scheduler.entryIDs, 2)
	})

	t.Run("callback creates the dreaming-shaped run", func(t *testing.T) {
		repo := newMockRepository()
		scheduler, err := NewScheduler(newMockConfig(nil), repo, make(chan struct{}, 1))
		require.NoError(t, err)

		jobConfig, err := dreamingJobConfig(dreamingJobs[0])
		require.NoError(t, err)
		scheduler.createTriggerCallback(jobConfig)()

		runs := repo.getRuns()
		require.Len(t, runs, 1)
		for _, run := range runs {
			assert.Equal(t, "dreaming:123456789", run.JobName)
			assert.Equal(t, int64(123456789), run.ChatID)
			assert.Equal(t, StatusPending, run.Status)
			assert.True(t, run.RunAsSubagent, "dreaming runs must reach the subagent dispatch fork")
			assert.True(t, run.Silent, "dreaming runs must be silent")
		}
	})

	t.Run("rejects a non-decimal chat id", func(t *testing.T) {
		repo := newMockRepository()
		scheduler, err := NewScheduler(newMockConfig(nil), repo, make(chan struct{}, 1))
		require.NoError(t, err)

		err = scheduler.RegisterDreamingJobs([]config.DreamingJobConfig{
			{ChatID: "chat_123", Schedule: "TZ=UTC 0 3 * * *"},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not a decimal int64")
		assert.Empty(t, scheduler.entryIDs)
	})

	t.Run("rejects a schedule the parser refuses", func(t *testing.T) {
		repo := newMockRepository()
		scheduler, err := NewScheduler(newMockConfig(nil), repo, make(chan struct{}, 1))
		require.NoError(t, err)

		err = scheduler.RegisterDreamingJobs([]config.DreamingJobConfig{
			{ChatID: "123456789", Schedule: "TZ=UTC not-a-cron"},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to register dreaming job")
	})
}
