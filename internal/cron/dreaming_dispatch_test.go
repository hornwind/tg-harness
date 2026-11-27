package cron

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// dreamingInvocation records one dreaming-handler call with its role-named
// arguments so assertions can distinguish the chat from the job name.
type dreamingInvocation struct {
	chatID  int64
	jobName string
}

// fakeDreamingHandler is the observation point for dreaming dispatch tests:
// it records every invocation and returns a scripted status.
type fakeDreamingHandler struct {
	mu          sync.Mutex
	invocations []dreamingInvocation
	nilCtxSeen  bool
	status      RunStatus
}

func newFakeDreamingHandler(status RunStatus) *fakeDreamingHandler {
	return &fakeDreamingHandler{status: status}
}

func (h *fakeDreamingHandler) RunDreaming(ctx context.Context, chatID int64, jobName string) RunStatus {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.invocations = append(h.invocations, dreamingInvocation{chatID: chatID, jobName: jobName})
	if ctx == nil {
		h.nilCtxSeen = true
	}
	return h.status
}

func (h *fakeDreamingHandler) calls() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.invocations)
}

func (h *fakeDreamingHandler) invocationAt(i int) dreamingInvocation {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.invocations[i]
}

func (h *fakeDreamingHandler) sawNilContext() bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.nilCtxSeen
}

// dreamingDispatchFixture wires a real controller over the shared mocks with
// the dreaming handler injected before Start. Every mock the dispatch tests
// assert on is a named field.
type dreamingDispatchFixture struct {
	ctrl      *Controller
	handler   *fakeDreamingHandler
	sender    *mockResponseSender
	submitter *mockPromptSubmitter
	executor  *mockAgentExecutor
}

// newDreamingDispatchFixture builds the fixture; a nil handlerStatus leaves
// the controller unwired, which is itself a behavior under test.
func newDreamingDispatchFixture(t *testing.T, repo *mockControllerRepo, handlerStatus *RunStatus, triggerCh chan struct{}) *dreamingDispatchFixture {
	t.Helper()
	if triggerCh == nil {
		triggerCh = make(chan struct{}, 1)
	}
	cfg := DefaultControllerConfig()
	cfg.ArchiveDir = filepath.Join(t.TempDir(), "archive")
	f := &dreamingDispatchFixture{
		handler:   newFakeDreamingHandler(StatusCompleted),
		sender:    newMockResponseSender(),
		submitter: newMockPromptSubmitter(),
		executor:  newMockAgentExecutor(),
	}
	if handlerStatus != nil {
		f.handler = newFakeDreamingHandler(*handlerStatus)
	}
	ctrl, err := NewController(
		cfg,
		repo,
		triggerCh,
		&mockBackendRegistry{backend: &mockLLMBackend{llm: &mockLLM{}}},
		&mockToolExecutor{tools: []llms.Tool{}},
		f.sender,
		f.submitter,
		f.executor,
		newMockAgentResolver(),
	)
	require.NoError(t, err)
	if handlerStatus != nil {
		ctrl.SetDreamingHandler(f.handler)
	}
	f.ctrl = ctrl
	return f
}

func (f *dreamingDispatchFixture) start(t *testing.T) {
	t.Helper()
	require.NoError(t, f.ctrl.Start(t.Context()))
	t.Cleanup(f.ctrl.Stop)
}

// dreamingStartupRepo serves both the scheduler's RunRepository and the
// controller's models.Repository so a startup pass runs end-to-end over one
// store.
type dreamingStartupRepo struct {
	*mockControllerRepo
}

func (r *dreamingStartupRepo) CreateRun(run *Run) error {
	bucket, err := r.GetRunBucket(fmt.Sprintf("%d", run.ChatID))
	if err != nil {
		return err
	}
	return bucket.CreateRun(run)
}

// awaitDreamingTerminal waits for a terminal snapshot published by UpdateRun,
// rather than the controller's in-flight mutations before persistence.
func awaitDreamingTerminal(t *testing.T, bucket *mockControllerRunBucket, runID string) *Run {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if run := bucket.getRun(runID); run.Status.Terminal() {
			return run
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("run %s never reached a terminal status", runID)
	return nil
}

// newDreamingRun builds the run shape the dreaming scheduler registration
// creates: pending, silent, RunAsSubagent so it reaches the dispatch fork.
func newDreamingRun(id string, chatID int64, jobName string) *Run {
	return &Run{
		ID:            id,
		ChatID:        chatID,
		JobName:       jobName,
		Status:        StatusPending,
		RunAsSubagent: true,
		Silent:        true,
		ScheduledFor:  time.Now().Add(-time.Minute),
		CreatedAt:     time.Now().Add(-time.Minute),
	}
}

// dreamingBucket fetches the mock run bucket for a chat bucket name.
func dreamingBucket(t *testing.T, repo *mockControllerRepo, bucketName string) *mockControllerRunBucket {
	t.Helper()
	runBucket, err := repo.GetRunBucket(bucketName)
	require.NoError(t, err)
	return runBucket.(*mockControllerRunBucket)
}

func TestDreamingDispatchPrefixRoutesToHandler(t *testing.T) {
	repo := newMockControllerRepo()
	bucket := dreamingBucket(t, repo, "123456789")
	run := newDreamingRun("dream-1", 123456789, "dreaming:123456789")
	bucket.addRun(run)

	completed := StatusCompleted
	f := newDreamingDispatchFixture(t, repo, &completed, nil)
	f.start(t)

	f.ctrl.processRun(run, bucket)

	updated := awaitDreamingTerminal(t, bucket, "dream-1")
	assert.Equal(t, StatusCompleted, updated.Status, "handler-returned status must persist verbatim")
	require.Equal(t, 1, f.handler.calls(), "handler must dispatch exactly once")
	inv := f.handler.invocationAt(0)
	assert.Equal(t, int64(123456789), inv.chatID)
	assert.Equal(t, "dreaming:123456789", inv.jobName)
	assert.False(t, f.handler.sawNilContext(), "handler must never receive a nil context")
	assert.Empty(t, f.sender.getMessages(123456789), "dreaming dispatch must not deliver to the chat or write live context")
}

func TestDreamingDispatchGenericUnchanged(t *testing.T) {
	repo := newMockControllerRepo()
	bucket := dreamingBucket(t, repo, "42")
	run := &Run{
		ID:            "generic-1",
		ChatID:        42,
		JobName:       "daily-summary",
		Status:        StatusPending,
		Prompt:        "summarize the day",
		RunAsSubagent: false,
		ScheduledFor:  time.Now().Add(-time.Minute),
		CreatedAt:     time.Now().Add(-time.Minute),
	}
	bucket.addRun(run)

	completed := StatusCompleted
	f := newDreamingDispatchFixture(t, repo, &completed, nil)
	f.start(t)

	f.ctrl.processRun(run, bucket)

	updated := awaitDreamingTerminal(t, bucket, "generic-1")
	assert.Equal(t, StatusSubmitted, updated.Status, "non-dreaming run without the subagent flag keeps the direct flow")
	prompts := f.submitter.getPrompts(42)
	assert.Len(t, prompts, 1)
	assert.Equal(t, "summarize the day", prompts[0])
	assert.Zero(t, f.handler.calls(), "the dreaming handler must not see non-dreaming runs")
}

func TestDreamingDispatchSubagentUnchanged(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})

	repo := newMockControllerRepo()
	bucket := dreamingBucket(t, repo, "chat-456")
	run := &Run{
		ID:            "subagent-1",
		ChatID:        456,
		JobName:       "subagent-job",
		Status:        StatusPending,
		Prompt:        "execute with tools",
		RunAsSubagent: true,
		ScheduledFor:  time.Now().Add(-time.Minute),
		CreatedAt:     time.Now().Add(-time.Minute),
	}
	bucket.addRun(run)

	completed := StatusCompleted
	f := newDreamingDispatchFixture(t, repo, &completed, nil)
	f.start(t)

	f.ctrl.processRun(run, bucket)

	time.Sleep(100 * time.Millisecond)
	tasks := f.executor.getSubmittedTasks()
	assert.Len(t, tasks, 1, "non-dreaming subagent run keeps the pool-submit path")
	assert.Equal(t, "subagent-1", tasks[0].ID)
	assert.Zero(t, f.handler.calls(), "the dreaming handler must not see non-dreaming runs")
	assert.Equal(t, StatusRunning, bucket.getRun("subagent-1").Status)
}

func TestDreamingNilHandlerFailsTruthfully(t *testing.T) {
	t.Run("nil handler", func(t *testing.T) {
		repo := newMockControllerRepo()
		bucket := dreamingBucket(t, repo, "123456789")
		run := newDreamingRun("dream-nil", 123456789, "dreaming:123456789")
		bucket.addRun(run)

		// A nil handler status leaves the controller unwired.
		f := newDreamingDispatchFixture(t, repo, nil, nil)
		f.start(t)

		f.ctrl.processRun(run, bucket)

		updated := awaitDreamingTerminal(t, bucket, "dream-nil")
		assert.Equal(t, StatusFailed, updated.Status, "an unwired handler must fail the run, never strand it running")
		assert.Contains(t, updated.Error, "not configured")
		assert.Zero(t, f.handler.calls())
	})

	t.Run("malformed chat suffix", func(t *testing.T) {
		repo := newMockControllerRepo()
		bucket := dreamingBucket(t, repo, "123456789")
		run := newDreamingRun("dream-bad", 123456789, "dreaming:not-an-id")
		bucket.addRun(run)

		completed := StatusCompleted
		f := newDreamingDispatchFixture(t, repo, &completed, nil)
		f.start(t)

		f.ctrl.processRun(run, bucket)

		updated := awaitDreamingTerminal(t, bucket, "dream-bad")
		assert.Equal(t, StatusFailed, updated.Status, "a malformed chat suffix must fail the run, never strand it running")
		assert.Contains(t, updated.Error, "decimal chat ID")
		assert.Zero(t, f.handler.calls(), "a malformed job name must not reach the handler")
	})
}

func TestDreamingSkipAndNoInputMapToCompleted(t *testing.T) {
	// Skip and no-input are completed-class outcomes: the coordinator
	// reports them as completed and the controller persists that status
	// verbatim, so both outcomes are pinned by the same controller behavior.
	for _, tc := range []struct {
		name string
	}{
		{name: "skip outcome maps to completed"},
		{name: "no-input outcome maps to completed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			repo := newMockControllerRepo()
			bucket := dreamingBucket(t, repo, "123456789")
			run := newDreamingRun(fmt.Sprintf("dream-%s", tc.name), 123456789, "dreaming:123456789")
			bucket.addRun(run)

			completed := StatusCompleted
			f := newDreamingDispatchFixture(t, repo, &completed, nil)
			f.start(t)

			f.ctrl.processRun(run, bucket)

			updated := awaitDreamingTerminal(t, bucket, run.ID)
			assert.Equal(t, StatusCompleted, updated.Status)
			assert.Equal(t, 1, f.handler.calls())
		})
	}
}

func TestDreamingFailureMapsToFailed(t *testing.T) {
	t.Run("failure outcome", func(t *testing.T) {
		repo := newMockControllerRepo()
		bucket := dreamingBucket(t, repo, "123456789")
		run := newDreamingRun("dream-fail", 123456789, "dreaming:123456789")
		bucket.addRun(run)

		failed := StatusFailed
		f := newDreamingDispatchFixture(t, repo, &failed, nil)
		f.start(t)

		f.ctrl.processRun(run, bucket)

		updated := awaitDreamingTerminal(t, bucket, "dream-fail")
		assert.Equal(t, StatusFailed, updated.Status)
		assert.NotEmpty(t, updated.Error)
	})

	t.Run("non-terminal handler status still terminates", func(t *testing.T) {
		repo := newMockControllerRepo()
		bucket := dreamingBucket(t, repo, "123456789")
		run := newDreamingRun("dream-weird", 123456789, "dreaming:123456789")
		bucket.addRun(run)

		pending := StatusPending
		f := newDreamingDispatchFixture(t, repo, &pending, nil)
		f.start(t)

		f.ctrl.processRun(run, bucket)

		updated := awaitDreamingTerminal(t, bucket, "dream-weird")
		assert.Equal(t, StatusFailed, updated.Status, "a contract-violating status must still terminate the run")
		assert.Contains(t, updated.Error, "non-terminal status")
	})
}

func TestDreamingStartupPendingDispatches(t *testing.T) {
	// A negative supergroup-style chat ID: the canonical decimal form is
	// what both the bucket name and the discriminator carry.
	repo := newMockControllerRepo()
	bucket := dreamingBucket(t, repo, "-1001234567890")
	bucket.addRun(newDreamingRun("dream-pending", -1001234567890, "dreaming:-1001234567890"))

	completed := StatusCompleted
	f := newDreamingDispatchFixture(t, repo, &completed, nil)
	f.start(t)

	// Startup reconciliation dispatches the persisted pending row...
	f.ctrl.reconcile()
	updated := awaitDreamingTerminal(t, bucket, "dream-pending")
	assert.Equal(t, StatusCompleted, updated.Status)

	// ...and a second pass must not re-dispatch the now-terminal run.
	f.ctrl.reconcile()
	time.Sleep(50 * time.Millisecond)
	assert.Equal(t, 1, f.handler.calls(), "a persisted pending row dispatches exactly once")
}

func TestDreamingNoOfflineCatchUp(t *testing.T) {
	repo := &dreamingStartupRepo{mockControllerRepo: newMockControllerRepo()}
	triggerCh := make(chan struct{}, 1)

	// Yearly schedule whose most recent occurrence is long past with no
	// persisted Run row: startup must not fabricate the missed occurrence,
	// and the next regular occurrence is months away.
	scheduler, err := NewScheduler(newMockConfig(nil), repo, triggerCh)
	require.NoError(t, err)
	require.NoError(t, scheduler.RegisterDreamingJobs([]config.DreamingJobConfig{
		{ChatID: "123456789", Schedule: "TZ=UTC 0 3 1 1 *"},
	}))
	scheduler.Start()
	defer scheduler.Stop()

	completed := StatusCompleted
	f := newDreamingDispatchFixture(t, repo.mockControllerRepo, &completed, triggerCh)
	f.start(t)

	// Startup reconciliation over the elapsed-but-unpersisted occurrence.
	f.ctrl.reconcile()
	time.Sleep(200 * time.Millisecond)
	f.ctrl.reconcile()

	assert.Zero(t, f.handler.calls(), "a missed offline occurrence must not be caught up at startup")

	buckets, err := repo.GetBuckets()
	require.NoError(t, err)
	totalRuns := 0
	for _, bucketName := range buckets {
		runBucket, err := repo.GetRunBucket(bucketName)
		require.NoError(t, err)
		runs, err := runBucket.ListAllRuns()
		require.NoError(t, err)
		totalRuns += len(runs)
	}
	assert.Zero(t, totalRuns, "no Run row may be fabricated for the missed occurrence")
}
