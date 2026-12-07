package cron

import (
	"errors"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

// summaryRecordName mirrors a typical registry name stored in the
// tool_summaries cache bucket.
const summaryRecordName = "mcp__x__y"

const (
	stickerRecordID = "shared-sticker"
	stickerCaption  = "A fox waving."
)

// chatRoot is a realistic Telegram chat id; chat buckets keep the exact id
// as their top-level bucket name.
const chatRoot = "4211"

// contextChildBuckets and contextKeys are everything InitContextBucket
// creates inside a root it treats as a chat bucket.
var (
	contextChildBuckets = []string{"ctxA", "ctxB", "accumulation_ctxA", "accumulation_ctxB", "runs"}
	contextKeys         = []string{"current", "accumulation_current"}
)

// readSummaryRecord returns a private copy of the raw stored bytes of the
// cached summary record.
func readSummaryRecord(t *testing.T, repo *bboltstor.Repository) []byte {
	t.Helper()
	var raw []byte
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(toolsearch.ToolSummariesBucket))
		if bucket == nil {
			return nil
		}
		if v := bucket.Get([]byte(summaryRecordName)); v != nil {
			raw = append(raw, v...)
		}
		return nil
	}))
	return raw
}

// assertApplicationCachesUntouched checks that chat scans preserve cache
// records and never initialize chat-context children inside their roots.
func assertApplicationCachesUntouched(t *testing.T, repo *bboltstor.Repository, wantRaw []byte) {
	t.Helper()
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		for _, root := range []string{toolsearch.ToolSummariesBucket, "sticker_captions"} {
			bucket := tx.Bucket([]byte(root))
			if bucket == nil {
				return fmt.Errorf("bucket %q disappeared", root)
			}
			for _, name := range contextChildBuckets {
				if bucket.Bucket([]byte(name)) != nil {
					return fmt.Errorf("bucket %q gained nested bucket %q", root, name)
				}
			}
			for _, key := range contextKeys {
				if bucket.Get([]byte(key)) != nil {
					return fmt.Errorf("bucket %q gained key %q", root, key)
				}
			}
		}
		return nil
	}))
	assert.Equal(t, string(wantRaw), string(readSummaryRecord(t, repo)),
		"stored summary record must stay byte-identical")
	caption, found, err := bboltstor.NewStickerCaptionStore(repo).Get(stickerRecordID)
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, stickerCaption, caption)
}

// newReservedRootFixture opens a real bbolt repository holding cached tool
// and sticker descriptions plus chat runs, and captures the summary bytes.
func newReservedRootFixture(t *testing.T, runs ...*models.Run) (*bboltstor.Repository, []byte) {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "cron.db"), "")
	require.NoError(t, err)
	t.Cleanup(func() { repo.Close() })

	store := bboltstor.NewToolSummaryStore(repo)
	require.NoError(t, store.Put(summaryRecordName, toolsearch.SummaryRecord{
		Summary:    "Summarizes the y tool of the x MCP server",
		SourceHash: "0123456789abcdef",
	}))
	require.NoError(t, bboltstor.NewStickerCaptionStore(repo).Put(stickerRecordID, stickerCaption))

	runBucket, err := repo.GetRunBucket(chatRoot)
	require.NoError(t, err)
	for _, run := range runs {
		require.NoError(t, runBucket.CreateRun(run))
	}

	return repo, readSummaryRecord(t, repo)
}

func TestRecoverRunningRuns_SkipsReservedApplicationRoots(t *testing.T) {
	run := &models.Run{
		ID:           "recover-me",
		ChatID:       4211,
		JobName:      "nightly",
		Status:       models.StatusRunning,
		Prompt:       "do work",
		ScheduledFor: time.Now().Add(-time.Hour),
		CreatedAt:    time.Now().Add(-2 * time.Hour),
	}
	repo, wantRaw := newReservedRootFixture(t, run)

	c := &Controller{ctx: t.Context(), repo: repo}
	c.recoverRunningRuns()

	assertApplicationCachesUntouched(t, repo, wantRaw)

	runBucket, err := repo.GetRunBucket(chatRoot)
	require.NoError(t, err)
	recovered, err := runBucket.GetRun(run.ID)
	require.NoError(t, err)
	assert.Equal(t, models.StatusFailed, recovered.Status)
	assert.Contains(t, recovered.Error, "interrupted by restart")

	t.Run("summary bucket absent is a no-op", func(t *testing.T) {
		bareRepo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "cron.db"), "")
		require.NoError(t, err)
		t.Cleanup(func() { bareRepo.Close() })

		runBucket, err := bareRepo.GetRunBucket(chatRoot)
		require.NoError(t, err)
		require.NoError(t, runBucket.CreateRun(run))

		c := &Controller{ctx: t.Context(), repo: bareRepo}
		c.recoverRunningRuns()

		recovered, err := runBucket.GetRun(run.ID)
		require.NoError(t, err)
		assert.Equal(t, models.StatusFailed, recovered.Status)
		buckets, err := bareRepo.GetBuckets()
		require.NoError(t, err)
		assert.Equal(t, []string{chatRoot}, buckets,
			"the scan must not create application buckets that do not exist")
	})
}

// failingSubmitter stands in for the queue: it rejects every prompt so the
// direct message flow reaches a terminal run state without any LLM or
// queue dependency.
type failingSubmitter struct{}

func (failingSubmitter) SubmitPrompt(int64, string) error {
	return errors.New("no queue wired in test")
}

func TestReconcile_SkipsReservedApplicationRoots(t *testing.T) {
	run := &models.Run{
		ID:           "process-me",
		ChatID:       4211,
		JobName:      "hourly",
		Status:       models.StatusPending,
		Prompt:       "say hi",
		ScheduledFor: time.Now().Add(-time.Minute),
		CreatedAt:    time.Now().Add(-2 * time.Minute),
	}
	repo, wantRaw := newReservedRootFixture(t, run)

	c := &Controller{repo: repo, promptSubmitter: failingSubmitter{}}
	c.reconcile()

	assertApplicationCachesUntouched(t, repo, wantRaw)

	runBucket, err := repo.GetRunBucket(chatRoot)
	require.NoError(t, err)
	require.Eventually(t, func() bool {
		processed, err := runBucket.GetRun(run.ID)
		return err == nil && processed.Status.Terminal()
	}, 5*time.Second, 10*time.Millisecond, "pending chat-root run must be picked up and processed")
	processed, err := runBucket.GetRun(run.ID)
	require.NoError(t, err)
	assert.Equal(t, models.StatusFailed, processed.Status)
}

func TestArchiveOldRuns_SkipsReservedApplicationRoots(t *testing.T) {
	completedAt := time.Now().Add(-2 * time.Hour)
	run := &models.Run{
		ID:           "archive-me",
		ChatID:       4211,
		JobName:      "daily",
		Status:       models.StatusCompleted,
		Prompt:       "do work",
		Result:       "done",
		ScheduledFor: completedAt,
		CreatedAt:    completedAt,
		CompletedAt:  &completedAt,
	}
	repo, wantRaw := newReservedRootFixture(t, run)

	c := &Controller{
		repo: repo,
		config: ControllerConfig{
			ArchiveAfter: time.Hour,
			ArchiveDir:   t.TempDir(),
		},
	}
	c.archiveOldRuns()

	assertApplicationCachesUntouched(t, repo, wantRaw)

	runBucket, err := repo.GetRunBucket(chatRoot)
	require.NoError(t, err)
	_, err = runBucket.GetRun(run.ID)
	assert.ErrorIs(t, err, models.ErrRunNotFound)
}
