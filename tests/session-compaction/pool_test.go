package sessioncompaction

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

type offlinePoolFixture struct {
	id            int
	staticMarker  string
	taskMarker    string
	oldMarker1    string
	oldMarker2    string
	summaryMarker string
	finalMarker   string
	archiveDir    string
	identity      string
	summary       *summaryDoer
	model         *scriptedModel
	executor      *recordingExecutor
	appSession    *sessionrewrite.ApplicationSession
	agent         *lightweight.Agent
	initial       []llms.MessageContent
	history       []llms.MessageContent
	logger        *logging.Logger
	logs          *observer.ObservedLogs
}

func newOfflinePoolFixture(
	t *testing.T,
	pool *agentpool.AgentPool,
	root string,
	id int,
	onWorking func(ctx context.Context) error,
) *offlinePoolFixture {
	t.Helper()
	archiveDir := filepath.Join(root, fmt.Sprintf("archive-%d", id))
	require.NoError(t, os.MkdirAll(archiveDir, 0o700))
	registry := &core.BackendRegistry{}
	logger, logs := observedLogger()
	summaryMarker := fmt.Sprintf("POOL-SUMMARY-%d", id)
	summary := &summaryDoer{steps: []summaryStep{{
		content: summaryMarker,
		usage:   &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12},
	}}}
	registerOfflineBackend(t, registry, fmt.Sprintf("pool-summary-%d", id), models.ModelPurposeSummarization, 50000, 500, true, summary)
	runningDoer := &summaryDoer{}
	workingName := fmt.Sprintf("pool-working-%d", id)
	workingBackend := registerOfflineBackend(t, registry, workingName, models.ModelPurposeAgent, 6000, 0, false, runningDoer)
	cleanupPrompt := fmt.Sprintf("POOL CLEANUP %d", id)
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    workingName,
		contextTokens:  6000,
		generationResv: 500,
		archiveDir:     archiveDir,
		identity:       fmt.Sprintf("pool-session-%d", id),
		chatID:         int64(9100 + id),
		layout:         sessioncompact.NewMinimalLayout(2),
		cleanupPrompt:  cleanupPrompt,
		logger:         logger,
	})
	finalMarker := fmt.Sprintf("POOL-FINAL-%d", id)
	model := &scriptedModel{steps: []scriptedStep{{
		content: finalMarker,
		usage:   map[string]any{"PromptTokens": 500, "CompletionTokens": 2, "TotalTokens": 502},
		onCall: func(ctx context.Context, _ int) error {
			if onWorking != nil {
				return onWorking(ctx)
			}
			return nil
		},
	}}}
	executor := &recordingExecutor{}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	staticMarker := fmt.Sprintf("POOL-%d-STATIC", id)
	taskMarker := fmt.Sprintf("POOL-%d-TASK", id)
	oldMarker1 := fmt.Sprintf("POOL-%d-OLD-ONE", id)
	oldMarker2 := fmt.Sprintf("POOL-%d-OLD-TWO", id)
	history := []llms.MessageContent{
		systemMessage(fixedWidth(staticMarker, 120)),
		humanMessage(fixedWidth(taskMarker, 120)),
		humanMessage(fixedWidth(oldMarker1, 1000)),
		assistantMessage(fixedWidth(oldMarker2, 1000)),
	}
	return &offlinePoolFixture{
		id:            id,
		staticMarker:  staticMarker,
		taskMarker:    taskMarker,
		oldMarker1:    oldMarker1,
		oldMarker2:    oldMarker2,
		summaryMarker: summaryMarker,
		finalMarker:   finalMarker,
		archiveDir:    archiveDir,
		identity:      fmt.Sprintf("pool-session-%d", id),
		summary:       summary,
		model:         model,
		executor:      executor,
		appSession:    appSession,
		agent:         agent,
		initial:       cloneMessages(history),
		history:       history,
		logger:        logger,
		logs:          logs,
	}
}

func (f *offlinePoolFixture) task(id string, onComplete func(*agentpool.AgentResult)) *agentpool.AgentTask {
	task := &agentpool.AgentTask{
		ID:         id,
		Agent:      f.agent,
		History:    &f.history,
		OnComplete: onComplete,
	}
	return task
}

func (f *offlinePoolFixture) requireSuccess(t *testing.T, result *agentpool.AgentResult) {
	t.Helper()
	require.NotNil(t, result)
	require.NoError(t, result.Error)
	require.NotNil(t, result.Response)
	require.NotEmpty(t, result.Response.Choices)
	assert.Equal(t, f.finalMarker, result.Response.Choices[0].Content)
	assert.Equal(t, 1, f.model.callsMade())
	archives := archiveTranscriptFiles(t, f.archiveDir)
	require.Len(t, archives, 1)
	archiveText := fileText(t, archives[0])
	assert.Contains(t, archiveText, f.oldMarker1)
	assert.Contains(t, archiveText, f.oldMarker2)
	assert.NotContains(t, archiveText, f.staticMarker)
	assert.NotContains(t, archiveText, f.taskMarker)
	requests := f.model.requestSnapshot()
	require.Len(t, requests, 1)
	request := requests[0].messages
	index := requireSummaryBeforeTail(t, request, archives[0], f.summaryMarker, "")
	assert.Equal(t, len(request)-1, index, "with an empty working tail the summary ends the request")
	assert.NotContains(t, historyText(request), f.oldMarker1)
	assert.NotContains(t, historyText(request), f.oldMarker2)
	assert.True(t, messagesEqual(request[0], f.initial[0]))
	assert.True(t, messagesEqual(request[1], f.initial[1]))
	require.NotEmpty(t, f.history)
	lastHistory := f.history[len(f.history)-1]
	assert.Equal(t, llms.ChatMessageTypeAI, lastHistory.Role)
	assert.Contains(t, messageText(lastHistory), f.finalMarker)
	assert.Equal(t, 1, strings.Count(historyText(f.history), f.finalMarker),
		"the final answer must be appended to caller history exactly once")
	summaryRequests := f.summary.requestSnapshot()
	require.Len(t, summaryRequests, 1)
	assert.Empty(t, summaryRequests[0].Tools)
	require.Len(t, summaryRequests[0].Messages, 2)
	assert.Contains(t, summaryRequests[0].messageTexts()[1], f.oldMarker1)
	assert.False(t, logsContainCanaries(f.logs,
		f.staticMarker, f.taskMarker, f.oldMarker1, f.oldMarker2, f.summaryMarker, f.finalMarker))
	totals := totalsEntries(f.logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(1), fields["attempts"])
	assert.Equal(t, int64(1), fields["effective_attempts"])
	assert.Equal(t, int64(1), fields["summary_calls"])
	assert.Equal(t, int64(10), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(2), fields["summary_completion_tokens"])
	assert.Equal(t, int64(12), fields["summary_total_tokens"])
	assert.Empty(t, fields["terminal_reason"])
	requireNoTempFiles(t, f.archiveDir)
}

type poolTaskOutcome struct {
	id     string
	result *agentpool.AgentResult
}

func waitPoolOutcome(t *testing.T, ch <-chan poolTaskOutcome, what string) poolTaskOutcome {
	t.Helper()
	select {
	case outcome := <-ch:
		return outcome
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
		return poolTaskOutcome{}
	}
}

func waitPoolSignal(t *testing.T, ch <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
	}
}

func TestPool_OneWorkerInlineSummaryAndSingleCompletion(t *testing.T) {
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithQueueSize(8),
		agentpool.WithTaskTimeout(5*time.Second),
	)
	t.Cleanup(pool.StopAndWait)
	fixture := newOfflinePoolFixture(t, pool, t.TempDir(), 1, nil)

	var callbackCount atomic.Int32
	outcomes := make(chan poolTaskOutcome, 1)
	task := fixture.task("one-worker", func(result *agentpool.AgentResult) {
		callbackCount.Add(1)
		outcomes <- poolTaskOutcome{id: "one-worker", result: result}
	})
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	require.NoError(t, pool.Submit(ctx, task))
	outcome := waitPoolOutcome(t, outcomes, "one-worker completion")
	fixture.requireSuccess(t, outcome.result)
	assert.Equal(t, int32(1), callbackCount.Load())
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks, "inline summary must not be submitted as a second task")
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)

	pool.StopAndWait()
	assert.Equal(t, int32(1), callbackCount.Load())
	select {
	case extra := <-outcomes:
		t.Fatalf("unexpected extra callback for %s", extra.id)
	default:
	}
	stats = pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
}

func TestPool_SaturatedPoolsProcessIndependentHistories(t *testing.T) {
	for _, tc := range []struct {
		name    string
		workers int
		tasks   int
	}{
		{name: "capacity one", workers: 1, tasks: 3},
		{name: "capacity two", workers: 2, tasks: 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pool := agentpool.New(
				agentpool.WithMaxWorkers(tc.workers),
				agentpool.WithQueueSize(tc.tasks+2),
				agentpool.WithTaskTimeout(5*time.Second),
			)
			t.Cleanup(pool.StopAndWait)
			root := t.TempDir()
			var startedCount atomic.Int32
			startedCh := make(chan struct{}, tc.tasks)
			release := make(chan struct{})
			barrier := func(ctx context.Context) error {
				n := int(startedCount.Add(1))
				startedCh <- struct{}{}
				if n <= tc.workers {
					select {
					case <-release:
						return nil
					case <-ctx.Done():
						return ctx.Err()
					}
				}
				return ctx.Err()
			}
			var callbackCount atomic.Int32
			outcomes := make(chan poolTaskOutcome, tc.tasks)
			fixtures := make([]*offlinePoolFixture, 0, tc.tasks)
			tasks := make([]*agentpool.AgentTask, 0, tc.tasks)
			for i := 0; i < tc.tasks; i++ {
				fixture := newOfflinePoolFixture(t, pool, root, i+1, barrier)
				fixtures = append(fixtures, fixture)
				taskID := fmt.Sprintf("task-%d", i+1)
				task := fixture.task(taskID, func(result *agentpool.AgentResult) {
					callbackCount.Add(1)
					outcomes <- poolTaskOutcome{id: taskID, result: result}
				})
				tasks = append(tasks, task)
			}
			for _, task := range tasks {
				require.NoError(t, pool.Submit(t.Context(), task))
			}
			for i := 0; i < tc.workers; i++ {
				waitPoolSignal(t, startedCh, "saturated worker start")
			}
			assert.Equal(t, int32(tc.workers), startedCount.Load(),
				"queued tasks must not start while every worker is occupied")
			assert.Equal(t, int32(0), callbackCount.Load())
			close(release)

			results := make(map[string]*agentpool.AgentResult, tc.tasks)
			for i := 0; i < tc.tasks; i++ {
				outcome := waitPoolOutcome(t, outcomes, "saturated task completion")
				require.False(t, results[outcome.id] != nil, "duplicate callback for %s", outcome.id)
				results[outcome.id] = outcome.result
			}
			pool.StopAndWait()
			assert.Equal(t, int32(tc.tasks), callbackCount.Load())
			select {
			case extra := <-outcomes:
				t.Fatalf("unexpected extra callback for %s", extra.id)
			default:
			}
			stats := pool.Stats()
			assert.Equal(t, uint64(tc.tasks), stats.SubmittedTasks,
				"inline summaries must not add submissions at capacity %d", tc.workers)
			assert.Equal(t, uint64(tc.tasks), stats.CompletedTasks)
			assert.Equal(t, uint64(0), stats.FailedTasks)

			for i, fixture := range fixtures {
				outcomeID := fmt.Sprintf("task-%d", i+1)
				fixture.requireSuccess(t, results[outcomeID])
				finalText := historyText(fixture.model.requestSnapshot()[0].messages)
				archiveText := fileText(t, archiveTranscriptFiles(t, fixture.archiveDir)[0])
				for j, other := range fixtures {
					if i == j {
						continue
					}
					assert.NotContains(t, finalText, other.staticMarker)
					assert.NotContains(t, finalText, other.taskMarker)
					assert.NotContains(t, finalText, other.oldMarker1)
					assert.NotContains(t, finalText, other.summaryMarker)
					assert.NotContains(t, archiveText, other.oldMarker1)
					assert.NotContains(t, archiveText, other.oldMarker2)
					assert.NotContains(t, archiveText, other.staticMarker)
					assert.NotContains(t, archiveText, other.taskMarker)
				}
			}
		})
	}
}

func TestPool_CancellationStopsBlockedTaskAndReleasesWorker(t *testing.T) {
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithQueueSize(4),
		agentpool.WithTaskTimeout(5*time.Second),
	)
	t.Cleanup(pool.StopAndWait)
	root := t.TempDir()
	startedA := make(chan struct{})
	fixtureA := newOfflinePoolFixture(t, pool, root, 1, func(ctx context.Context) error {
		close(startedA)
		<-ctx.Done()
		return ctx.Err()
	})
	fixtureB := newOfflinePoolFixture(t, pool, root, 2, nil)

	var callbacksA, callbacksB atomic.Int32
	outcomesA := make(chan poolTaskOutcome, 1)
	outcomesB := make(chan poolTaskOutcome, 1)
	taskA := fixtureA.task("cancel-a", func(result *agentpool.AgentResult) {
		callbacksA.Add(1)
		outcomesA <- poolTaskOutcome{id: "cancel-a", result: result}
	})
	taskB := fixtureB.task("queued-b", func(result *agentpool.AgentResult) {
		callbacksB.Add(1)
		outcomesB <- poolTaskOutcome{id: "queued-b", result: result}
	})
	ctxA, cancelA := context.WithCancel(t.Context())
	defer cancelA()
	require.NoError(t, pool.Submit(ctxA, taskA))
	require.NoError(t, pool.Submit(t.Context(), taskB))
	waitPoolSignal(t, startedA, "blocked task start")
	cancelA()

	outcomeA := waitPoolOutcome(t, outcomesA, "canceled task completion")
	require.NotNil(t, outcomeA.result)
	require.Error(t, outcomeA.result.Error)
	assert.Nil(t, outcomeA.result.Response)
	assert.True(t, errors.Is(outcomeA.result.Error, context.Canceled))
	assert.ErrorIs(t, outcomeA.result.Error, lightweight.ErrContextCancelled)
	assert.Equal(t, int32(1), callbacksA.Load())
	assert.Equal(t, 1, fixtureA.model.callsMade())

	outcomeB := waitPoolOutcome(t, outcomesB, "queued task completion")
	fixtureB.requireSuccess(t, outcomeB.result)
	assert.Equal(t, int32(1), callbacksB.Load())
	assert.Equal(t, 1, fixtureB.model.callsMade())
	require.Len(t, archiveTranscriptFiles(t, fixtureA.archiveDir), 1,
		"the canceled task's preflight compaction remains a single committed archive")
	pool.StopAndWait()
	assert.Equal(t, int32(1), callbacksA.Load())
	assert.Equal(t, int32(1), callbacksB.Load())
	stats := pool.Stats()
	assert.Equal(t, uint64(2), stats.SubmittedTasks)
	assert.Equal(t, uint64(2), stats.CompletedTasks)
	assert.Equal(t, uint64(1), stats.FailedTasks)
}

func TestPool_TaskTimeoutStopsBlockedGeneration(t *testing.T) {
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithQueueSize(4),
		agentpool.WithTaskTimeout(5*time.Second),
	)
	t.Cleanup(pool.StopAndWait)
	started := make(chan struct{})
	fixture := newOfflinePoolFixture(t, pool, t.TempDir(), 1, func(ctx context.Context) error {
		close(started)
		<-ctx.Done()
		return ctx.Err()
	})
	var callbackCount atomic.Int32
	outcomes := make(chan poolTaskOutcome, 1)
	task := fixture.task("timeout-task", func(result *agentpool.AgentResult) {
		callbackCount.Add(1)
		outcomes <- poolTaskOutcome{id: "timeout-task", result: result}
	})
	task.Timeout = 1 * time.Second
	require.NoError(t, pool.Submit(t.Context(), task))
	waitPoolSignal(t, started, "timeout task start")
	outcome := waitPoolOutcome(t, outcomes, "timeout task completion")
	require.NotNil(t, outcome.result)
	require.Error(t, outcome.result.Error)
	assert.Nil(t, outcome.result.Response)
	assert.ErrorIs(t, outcome.result.Error, lightweight.ErrContextCancelled)
	assert.True(t, errors.Is(outcome.result.Error, context.DeadlineExceeded))
	assert.Equal(t, int32(1), callbackCount.Load())
	assert.Equal(t, 1, fixture.model.callsMade())
	pool.StopAndWait()
	assert.Equal(t, int32(1), callbackCount.Load())
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(1), stats.FailedTasks)
}

func TestPool_ShutdownDrainsAcceptedTasksAndRejectsNewSubmissions(t *testing.T) {
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithQueueSize(4),
		agentpool.WithTaskTimeout(5*time.Second),
	)
	startedA := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	t.Cleanup(func() {
		releaseOnce.Do(func() { close(release) })
		pool.StopAndWait()
	})
	root := t.TempDir()
	fixtureA := newOfflinePoolFixture(t, pool, root, 1, func(ctx context.Context) error {
		close(startedA)
		select {
		case <-release:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	})
	fixtureB := newOfflinePoolFixture(t, pool, root, 2, nil)

	var callbacksA, callbacksB atomic.Int32
	outcomesA := make(chan poolTaskOutcome, 1)
	outcomesB := make(chan poolTaskOutcome, 1)
	taskA := fixtureA.task("shutdown-a", func(result *agentpool.AgentResult) {
		callbacksA.Add(1)
		outcomesA <- poolTaskOutcome{id: "shutdown-a", result: result}
	})
	taskB := fixtureB.task("shutdown-b", func(result *agentpool.AgentResult) {
		callbacksB.Add(1)
		outcomesB <- poolTaskOutcome{id: "shutdown-b", result: result}
	})
	require.NoError(t, pool.Submit(t.Context(), taskA))
	require.NoError(t, pool.Submit(t.Context(), taskB))
	waitPoolSignal(t, startedA, "shutdown task start")
	assert.Equal(t, int32(0), callbacksA.Load())
	assert.Equal(t, int32(0), callbacksB.Load())

	pool.Stop()
	rejectedModel := &scriptedModel{steps: []scriptedStep{{content: "REJECTED-AFTER-STOP"}}}
	rejectedHistory := []llms.MessageContent{humanMessage("rejected after stop")}
	rejectedTask := &agentpool.AgentTask{
		ID:      "rejected",
		Agent:   lightweight.New(rejectedModel, &recordingExecutor{}),
		History: &rejectedHistory,
	}
	require.ErrorIs(t, pool.Submit(t.Context(), rejectedTask), agentpool.ErrPoolStopped)
	assert.Equal(t, int32(0), callbacksA.Load())
	assert.Equal(t, int32(0), callbacksB.Load())
	assert.Equal(t, 0, fixtureB.model.callsMade(), "queued task waits for the occupied worker")

	releaseOnce.Do(func() { close(release) })
	outcomeA := waitPoolOutcome(t, outcomesA, "shutdown task A completion")
	outcomeB := waitPoolOutcome(t, outcomesB, "shutdown task B completion")
	fixtureA.requireSuccess(t, outcomeA.result)
	fixtureB.requireSuccess(t, outcomeB.result)
	pool.StopAndWait()
	assert.Equal(t, int32(1), callbacksA.Load())
	assert.Equal(t, int32(1), callbacksB.Load())
	assert.Zero(t, rejectedModel.callsMade(), "rejected task after Stop must never run")
	assert.True(t, messagesEqual(rejectedHistory[0], humanMessage("rejected after stop")))
	stats := pool.Stats()
	assert.Equal(t, uint64(2), stats.SubmittedTasks, "rejected submissions must not count as accepted tasks")
	assert.Equal(t, uint64(2), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}
