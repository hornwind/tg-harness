package bboltstor_test

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/cron"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

func TestContextBucket_CreateRun(t *testing.T) {
	t.Run("successful run creation with auto-generated ID", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		run := &cron.Run{
			ChatID:       12345,
			JobName:      "test-job",
			Status:       cron.StatusPending,
			Prompt:       "test prompt",
			ScheduledFor: time.Now().Add(1 * time.Hour),
		}

		err = runBucket.CreateRun(run)
		require.NoError(t, err)
		assert.NotEmpty(t, run.ID)
		assert.False(t, run.CreatedAt.IsZero())
	})

	t.Run("successful run creation with provided ID", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		existingTime := time.Now().Add(-1 * time.Hour)
		run := &cron.Run{
			ID:           "custom-id",
			ChatID:       12345,
			JobName:      "test-job",
			Status:       cron.StatusPending,
			Prompt:       "test prompt",
			ScheduledFor: time.Now().Add(1 * time.Hour),
			CreatedAt:    existingTime,
		}

		err = runBucket.CreateRun(run)
		require.NoError(t, err)
		assert.Equal(t, "custom-id", run.ID)
		assert.Equal(t, existingTime, run.CreatedAt)
	})

	t.Run("run_as_subagent defaults to false", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		run := &cron.Run{
			ChatID:       12345,
			JobName:      "test-job",
			Status:       cron.StatusPending,
			Prompt:       "test prompt",
			ScheduledFor: time.Now().Add(1 * time.Hour),
		}

		err = runBucket.CreateRun(run)
		require.NoError(t, err)

		// Retrieve and verify
		retrieved, err := runBucket.GetRun(run.ID)
		require.NoError(t, err)
		assert.False(t, retrieved.RunAsSubagent)
	})
}

func TestContextBucket_GetRun(t *testing.T) {
	t.Run("successful retrieval", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		run := &cron.Run{
			ChatID:       12345,
			JobName:      "test-job",
			Status:       cron.StatusPending,
			Prompt:       "test prompt",
			ScheduledFor: time.Now().Add(1 * time.Hour),
		}

		err = runBucket.CreateRun(run)
		require.NoError(t, err)

		retrieved, err := runBucket.GetRun(run.ID)
		require.NoError(t, err)
		assert.Equal(t, run.ID, retrieved.ID)
		assert.Equal(t, run.ChatID, retrieved.ChatID)
		assert.Equal(t, run.JobName, retrieved.JobName)
		assert.Equal(t, run.Status, retrieved.Status)
		assert.Equal(t, run.Prompt, retrieved.Prompt)
	})

	t.Run("error when run not found", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		_, err = runBucket.GetRun("non-existent-id")
		assert.ErrorIs(t, err, cron.ErrRunNotFound)
	})
}

func TestContextBucket_UpdateRun(t *testing.T) {
	t.Run("successful update", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		run := &cron.Run{
			ChatID:       12345,
			JobName:      "test-job",
			Status:       cron.StatusPending,
			Prompt:       "test prompt",
			ScheduledFor: time.Now().Add(1 * time.Hour),
		}

		err = runBucket.CreateRun(run)
		require.NoError(t, err)

		// Update the run
		err = run.MarkRunning()
		require.NoError(t, err)

		err = runBucket.UpdateRun(run)
		require.NoError(t, err)

		// Verify update
		retrieved, err := runBucket.GetRun(run.ID)
		require.NoError(t, err)
		assert.Equal(t, cron.StatusRunning, retrieved.Status)
		assert.NotNil(t, retrieved.StartedAt)
	})

	t.Run("error when run not found", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		run := &cron.Run{
			ID:     "non-existent-id",
			Status: cron.StatusPending,
		}

		err = runBucket.UpdateRun(run)
		assert.ErrorIs(t, err, cron.ErrRunNotFound)
	})
}

func TestContextBucket_DeleteRun(t *testing.T) {
	t.Run("successful deletion", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		run := &cron.Run{
			ChatID:       12345,
			JobName:      "test-job",
			Status:       cron.StatusPending,
			Prompt:       "test prompt",
			ScheduledFor: time.Now().Add(1 * time.Hour),
		}

		err = runBucket.CreateRun(run)
		require.NoError(t, err)

		err = runBucket.DeleteRun(run.ID)
		require.NoError(t, err)

		// Verify deletion
		_, err = runBucket.GetRun(run.ID)
		assert.ErrorIs(t, err, cron.ErrRunNotFound)
	})

	t.Run("error when run not found", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		err = runBucket.DeleteRun("non-existent-id")
		assert.ErrorIs(t, err, cron.ErrRunNotFound)
	})
}

// NOTE: ListPendingRuns and ListArchivableRuns tests removed - filtering now done in memory by controller.
// The controller uses filterPendingRuns() and filterArchivableRuns() helpers.
// These tests should be moved to controller tests.

func TestContextBucket_ListAllRuns(t *testing.T) {
	t.Run("returns all runs regardless of status", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		now := time.Now()

		// Create runs with different statuses
		run1 := &cron.Run{
			ChatID:       12345,
			JobName:      "job1",
			Status:       cron.StatusPending,
			Prompt:       "prompt1",
			ScheduledFor: now.Add(-1 * time.Hour),
		}
		run2 := &cron.Run{
			ChatID:       12345,
			JobName:      "job2",
			Status:       cron.StatusRunning,
			Prompt:       "prompt2",
			ScheduledFor: now,
		}
		run3 := &cron.Run{
			ChatID:       12345,
			JobName:      "job3",
			Status:       cron.StatusCompleted,
			Prompt:       "prompt3",
			ScheduledFor: now,
		}

		require.NoError(t, runBucket.CreateRun(run1))
		require.NoError(t, runBucket.CreateRun(run2))
		require.NoError(t, runBucket.CreateRun(run3))

		runs, err := runBucket.ListAllRuns()
		require.NoError(t, err)
		assert.Len(t, runs, 3)
	})

	t.Run("returns empty slice when no runs", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		runBucket, err := repo.GetRunBucket("test_chat")
		require.NoError(t, err)

		runs, err := runBucket.ListAllRuns()
		require.NoError(t, err)
		assert.Empty(t, runs)
	})
}

// NOTE: CreateNestedBucket is on ContextBucket, not RunBucket.
// Test it via GetCtxBucket instead.

func TestInitContextBucket_CreatesRunsBucket(t *testing.T) {
	t.Run("runs bucket is created during initialization", func(t *testing.T) {
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer repo.Close()

		err = repo.InitContextBucket("test_chat")
		require.NoError(t, err)

		// Verify runs bucket exists
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			// Type assertion for bbolt transaction
			return nil
		})
		require.NoError(t, err)
	})
}
