package imageagent

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	pkgcontextstatus "github.com/hornwind/tg-harness/pkg/contextstatus"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

func newExecutorRun(t *testing.T, tool *ImageGenerationTool, raw *fakeRawGenerator, chatID int64) (*runState, context.Context) {
	t.Helper()
	lease, err := raw.AcquireGateLease(chatID)
	require.NoError(t, err)
	runRequestID := requeststate.GenerateRequestID(chatID)
	ctx, cancel := context.WithCancel(requeststate.SetRequestIDInContext(context.Background(), runRequestID))
	t.Cleanup(cancel)
	backend := newTestBackend(newScriptedLLM(nil))
	run := tool.newRun(ctx, cancel, chatID, runRequestID, generationRequest{prompt: "test"}, defaultSystemPrompt, backend, lease)
	run.ledger.incrementAttempts()
	return run, ctx
}

func TestGuardedExecutor_NilFunctionRejected(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	run, ctx := newExecutorRun(t, tool, raw, 1)
	executor := &guardedExecutor{run: run}

	result, err := executor.ProcessToolCall(ctx, llms.ToolCall{ID: "c1"})
	require.Error(t, err)
	assert.Nil(t, result)
	assert.Contains(t, err.Error(), "no function")
	assert.Contains(t, err.Error(), agentGenerationToolName)
	assert.Contains(t, err.Error(), sequentialThinkingToolName)
	assert.Contains(t, err.Error(), contextStatusToolName)
	assert.Equal(t, 1, run.ledger.attemptsUsed())
}

func TestGuardedExecutor_UnknownToolRejected(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	run, ctx := newExecutorRun(t, tool, raw, 2)
	executor := &guardedExecutor{run: run}

	for _, name := range []string{"image_generation", "delete_files", ""} {
		result, err := executor.ProcessToolCall(ctx, toolCall("c1", name, `{}`))
		require.Error(t, err)
		assert.Nil(t, result)
		assert.Contains(t, err.Error(), name)
		assert.Contains(t, err.Error(), agentGenerationToolName)
		assert.Contains(t, err.Error(), sequentialThinkingToolName)
		assert.Contains(t, err.Error(), contextStatusToolName)
		assert.Equal(t, 1, run.ledger.attemptsUsed(), "unknown tool must not change the budget")
		assert.False(t, run.ledger.isExhausted())
		assert.Equal(t, 0, raw.callCount())
	}
}

func TestGuardedExecutor_GenerationSuccessAndPostAcceptanceRefusal(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	run, ctx := newExecutorRun(t, tool, raw, 3)
	executor := &guardedExecutor{run: run}

	result, err := executor.ProcessToolCall(ctx, toolCall("c1", agentGenerationToolName, `{"prompt":"a cat"}`))
	require.NoError(t, err)
	assert.Equal(t, rawAcceptanceText, result)
	assert.True(t, run.ledger.isAccepted())
	assert.Equal(t, 1, run.ledger.attemptsUsed())
	assert.Equal(t, 1, raw.callCount())
	call := raw.callAt(0)
	assert.Equal(t, `{"prompt":"a cat"}`, call.input)
	assert.Equal(t, int64(3), call.chatID)
	assert.Equal(t, run.runRequestID, call.requestID)

	result, err = executor.ProcessToolCall(ctx, toolCall("c2", agentGenerationToolName, `{"prompt":"again"}`))
	require.Error(t, err)
	assert.Nil(t, result)
	assert.Equal(t, refusalAcceptedText, err.Error())
	assert.Equal(t, 1, raw.callCount(), "accepted run must not contact the raw tool again")
	assert.Equal(t, 1, run.ledger.attemptsUsed())
	assert.True(t, run.ledger.isAccepted())
}

func TestGuardedExecutor_GenerationErrorsConsumeBudget(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(callIndex int, _ context.Context, _ string) rawResponse {
		switch callIndex {
		case 0:
			return rawResponse{err: errors.New("first raw failure")}
		case 1:
			return rawResponse{err: errors.New("second raw failure")}
		default:
			return rawResponse{message: rawAcceptanceText, accept: true}
		}
	})
	tool := newValidationTool(t, raw)
	run, ctx := newExecutorRun(t, tool, raw, 4)
	executor := &guardedExecutor{run: run}

	_, err := executor.ProcessToolCall(ctx, toolCall("c1", agentGenerationToolName, `{"prompt":"one"}`))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "first raw failure")
	assert.Equal(t, 2, run.ledger.attemptsUsed())
	assert.False(t, run.ledger.isExhausted())
	assert.Equal(t, "first raw failure", run.ledger.lastFailureText())

	_, err = executor.ProcessToolCall(ctx, toolCall("c2", agentGenerationToolName, `{"prompt":"two"}`))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "second raw failure")
	assert.Equal(t, 3, run.ledger.attemptsUsed())
	assert.True(t, run.ledger.isExhausted())
	assert.Equal(t, "second raw failure", run.ledger.lastFailureText())

	_, err = executor.ProcessToolCall(ctx, toolCall("c3", agentGenerationToolName, `{"prompt":"three"}`))
	require.Error(t, err)
	assert.Equal(t, refusalBudgetText, err.Error())
	assert.Equal(t, 2, raw.callCount(), "exhausted budget must not contact the raw tool")
	assert.Equal(t, 3, run.ledger.attemptsUsed())
	assert.Equal(t, "second raw failure", run.ledger.lastFailureText())
	assert.False(t, run.ledger.isAccepted())
}

func TestGuardedExecutor_ThirdAttemptErrorMarksExhausted(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(int, context.Context, string) rawResponse {
		return rawResponse{err: errors.New("third attempt error")}
	})
	tool := newValidationTool(t, raw)
	run, ctx := newExecutorRun(t, tool, raw, 5)
	run.ledger.mu.Lock()
	run.ledger.attempts = 3
	run.ledger.mu.Unlock()
	executor := &guardedExecutor{run: run}

	_, err := executor.ProcessToolCall(ctx, toolCall("c1", agentGenerationToolName, `{"prompt":"one"}`))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "third attempt error")
	assert.Equal(t, 3, run.ledger.attemptsUsed(), "budget cannot exceed three")
	assert.True(t, run.ledger.isExhausted())
	assert.Equal(t, "third attempt error", run.ledger.lastFailureText())
	assert.Equal(t, 1, raw.callCount())

	_, err = executor.ProcessToolCall(ctx, toolCall("c2", agentGenerationToolName, `{"prompt":"two"}`))
	require.Error(t, err)
	assert.Equal(t, refusalBudgetText, err.Error())
	assert.Equal(t, 1, raw.callCount())
}

func TestGuardedExecutor_AcceptanceWinsOverLateRawError(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(int, context.Context, string) rawResponse {
		return rawResponse{accept: true, err: errors.New("late error after acceptance"), releaseGeneration: true}
	})
	tool := newValidationTool(t, raw)
	run, ctx := newExecutorRun(t, tool, raw, 6)
	executor := &guardedExecutor{run: run}

	result, err := executor.ProcessToolCall(ctx, toolCall("c1", agentGenerationToolName, `{"prompt":"a cat"}`))
	require.NoError(t, err)
	assert.Equal(t, acceptanceMessage, result)
	assert.True(t, run.ledger.isAccepted())
	assert.Equal(t, 1, run.ledger.attemptsUsed())
	assert.Empty(t, run.ledger.lastFailureText())
	assert.False(t, run.ledger.isExhausted())
}

func TestGuardedExecutor_SequentialThinkingUsesOwnedInstance(t *testing.T) {
	raw := newFakeRawGenerator()
	toolA := newValidationTool(t, raw)
	runA, ctx := newExecutorRun(t, toolA, raw, 7)
	executorA := &guardedExecutor{run: runA}

	args1 := `{"thought":"first","nextThoughtNeeded":true,"thoughtNumber":1,"totalThoughts":2}`
	args2 := `{"thought":"second","nextThoughtNeeded":false,"thoughtNumber":2,"totalThoughts":2}`

	result, err := executorA.ProcessToolCall(ctx, toolCall("s1", sequentialThinkingToolName, args1))
	require.NoError(t, err)
	var parsed struct {
		ThoughtNumber        int `json:"thoughtNumber"`
		ThoughtHistoryLength int `json:"thoughtHistoryLength"`
	}
	require.NoError(t, json.Unmarshal([]byte(result.(string)), &parsed))
	assert.Equal(t, 1, parsed.ThoughtNumber)
	assert.Equal(t, 1, parsed.ThoughtHistoryLength)

	result, err = executorA.ProcessToolCall(ctx, toolCall("s2", sequentialThinkingToolName, args2))
	require.NoError(t, err)
	require.NoError(t, json.Unmarshal([]byte(result.(string)), &parsed))
	assert.Equal(t, 2, parsed.ThoughtNumber)
	assert.Equal(t, 2, parsed.ThoughtHistoryLength, "owned instance retains state for the synthetic request ID")

	// A separate tool instance has its own sequential-thinking state for the
	// same request ID.
	rawB := newFakeRawGenerator()
	toolB := newValidationTool(t, rawB)
	runB, ctxB := newExecutorRun(t, toolB, rawB, 8)
	ctxShared := requeststate.SetRequestIDInContext(ctxB, runA.runRequestID)
	executorB := &guardedExecutor{run: runB}
	result, err = executorB.ProcessToolCall(ctxShared, toolCall("s3", sequentialThinkingToolName, args1))
	require.NoError(t, err)
	require.NoError(t, json.Unmarshal([]byte(result.(string)), &parsed))
	assert.Equal(t, 1, parsed.ThoughtHistoryLength, "another tool instance must not share state")
}

func TestGuardedExecutor_ContextStatusUsesOwnedAdapter(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	run, ctx := newExecutorRun(t, tool, raw, 9)
	executor := &guardedExecutor{run: run}

	result, err := executor.ProcessToolCall(ctx, toolCall("cs1", contextStatusToolName, `{}`))
	require.NoError(t, err)
	assert.Contains(t, result.(string), "Context usage unavailable")

	tracker := pkgcontextstatus.New(1000, pkgcontextstatus.InjectOn)
	tracker.Observe(int64(500))
	boundCtx := pkgcontextstatus.Bind(ctx, tracker)
	result, err = executor.ProcessToolCall(boundCtx, toolCall("cs2", contextStatusToolName, `{}`))
	require.NoError(t, err)
	text := result.(string)
	assert.Contains(t, text, "50.0%")
	assert.Contains(t, text, "500 / 1,000 tokens")
}

func TestBuildFailureNotice_CategoriesBoundsAndSanitization(t *testing.T) {
	t.Run("categories", func(t *testing.T) {
		for _, category := range []string{
			failureReferencePreparation,
			failureAttemptBudget,
			failureRuntime,
			failurePassSubmission,
		} {
			notice := buildFailureNotice(category, "detail text")
			assert.Contains(t, notice, imagegeneration.ImageGeneratorIdentity)
			assert.Contains(t, notice, category)
			assert.Contains(t, notice, "detail text")
		}
		assert.Contains(t, buildFailureNotice(failureAttemptBudget, ""), agentGenerationToolName)
		assert.Contains(t, buildFailureNotice(failureAttemptBudget, ""), "did not call")
		assert.Contains(t, buildFailureNotice(failureReferencePreparation, ""), "reference image")
	})

	t.Run("detail and whole notice bounds", func(t *testing.T) {
		huge := strings.Repeat("x", 5000)
		for _, category := range []string{failureReferencePreparation, failureAttemptBudget, failureRuntime, failurePassSubmission} {
			notice := buildFailureNotice(category, huge)
			assert.LessOrEqual(t, len([]rune(notice)), imagegeneration.MaxNoticeRunes)
			assert.LessOrEqual(t, strings.Count(notice, "x"), imagegeneration.MaxNoticeDetailRunes)
		}
	})

	t.Run("urls stripped", func(t *testing.T) {
		notice := buildFailureNotice(failureRuntime, "failed at https://example.com/a/b.png?token=secret")
		assert.NotContains(t, notice, "secret")
		assert.NotContains(t, notice, "https://")
		assert.NotContains(t, notice, "/a/b.png")
		assert.Contains(t, notice, "example.com")
	})
}

func TestRun_FinishFailureEmitsExactlyOneNotice(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	run, _ := newExecutorRun(t, tool, raw, 10)
	source := run.queues.(*testQueueSource)

	run.finishFailure(failureRuntime, "runtime_error", "boom", 0)
	run.finishFailure(failureAttemptBudget, "attempt_budget", "second should be ignored", 0)
	run.finishSuccess()

	assert.Equal(t, 1, source.noticeOffers(10))
	assert.False(t, raw.isHeld(10))
}

func TestRun_FinishSuccessAfterFailureEmitsNothing(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	run, _ := newExecutorRun(t, tool, raw, 11)
	source := run.queues.(*testQueueSource)

	run.finishSuccess()
	run.finishFailure(failureRuntime, "runtime_error", "ignored", 0)
	assert.Equal(t, 0, source.noticeOffers(11))
}

// panickingQueueSource panics when a queue is resolved, simulating a defect
// inside callback notice delivery.
type panickingQueueSource struct{}

func (panickingQueueSource) GetChatQueue(int64) *queuepool.ChatQueue {
	panic("queue source exploded")
}

func TestRun_CompletionCallbackPanicReleasesLeaseAndLogs(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	logs := captureLogs(t)
	run, _ := newExecutorRun(t, tool, raw, 12)
	run.queues = panickingQueueSource{}
	run.history = &[]llms.MessageContent{}

	require.NotPanics(t, func() {
		run.onPassComplete(&agentpool.AgentResult{Error: errors.New("pass failed")})
	})

	assert.False(t, raw.isHeld(12), "callback panic must release the lease")
	assert.True(t, hasLogMessage(logs, zapcore.ErrorLevel, "image agent completion callback panicked"))
	assert.True(t, hasLogMessage(logs, zapcore.ErrorLevel, "image agent run failed"))
}

func TestRun_HandleRunPanicBeforeAndAfterSubmission(t *testing.T) {
	t.Run("before submission releases and notifies once", func(t *testing.T) {
		raw := newFakeRawGenerator()
		tool := newValidationTool(t, raw)
		logs := captureLogs(t)
		run, _ := newExecutorRun(t, tool, raw, 13)
		source := run.queues.(*testQueueSource)

		run.handleRunPanic("boom", false)
		run.handleRunPanic("boom again", false)

		assert.False(t, raw.isHeld(13))
		assert.Equal(t, 1, source.noticeOffers(13))
		assert.True(t, hasLogMessage(logs, zapcore.ErrorLevel, "image agent run goroutine panicked"))
		notice := source.waitNotice(t, 13)
		require.NotNil(t, notice.Msg)
		assert.Contains(t, notice.Msg.Text, failureRuntime)
		assert.NotContains(t, notice.Msg.Text, "boom")
	})

	t.Run("after submission only logs", func(t *testing.T) {
		raw := newFakeRawGenerator()
		tool := newValidationTool(t, raw)
		logs := captureLogs(t)
		run, _ := newExecutorRun(t, tool, raw, 14)
		source := run.queues.(*testQueueSource)

		run.handleRunPanic("late boom", true)

		assert.True(t, raw.isHeld(14), "post-submission panic must not release the lease")
		assert.Equal(t, 0, source.noticeOffers(14), "post-submission panic must not emit a notice")
		assert.True(t, hasLogMessage(logs, zapcore.ErrorLevel, "image agent run goroutine panicked"))
		assert.False(t, run.terminal.Load())
	})
}
