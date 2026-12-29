package imageagent

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

type submitRecord struct {
	requestID string
	chatID    int64
	timeout   time.Duration
}

type recordingSubmitter struct {
	mu     sync.Mutex
	next   TaskSubmitter
	failAt map[int]error
	calls  []submitRecord
}

func newRecordingSubmitter(next TaskSubmitter) *recordingSubmitter {
	return &recordingSubmitter{next: next, failAt: map[int]error{}}
}

func (s *recordingSubmitter) setFailure(index int, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.failAt[index] = err
}

func (s *recordingSubmitter) Submit(ctx context.Context, task *agentpool.AgentTask) error {
	requestID, _ := requeststate.GetRequestIDFromContext(ctx)
	chatID, _ := requeststate.GetChatIDFromContext(ctx)

	s.mu.Lock()
	index := len(s.calls)
	s.calls = append(s.calls, submitRecord{requestID: requestID, chatID: chatID, timeout: task.Timeout})
	failErr := s.failAt[index]
	next := s.next
	s.mu.Unlock()

	if failErr != nil {
		return failErr
	}
	if next == nil {
		return nil
	}
	return next.Submit(ctx, task)
}

func (s *recordingSubmitter) snapshot() []submitRecord {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]submitRecord, len(s.calls))
	copy(out, s.calls)
	return out
}

func newRecordedHarness(t *testing.T, llm llms.Model, options ...harnessOption) (*harness, *recordingSubmitter) {
	t.Helper()
	pool := agentpool.New(agentpool.WithMaxWorkers(2), agentpool.WithQueueSize(16))
	t.Cleanup(pool.StopAndWait)
	rec := newRecordingSubmitter(pool)
	all := append([]harnessOption{withLLM(llm), withSubmitter(rec)}, options...)
	return newHarness(t, all...), rec
}

type modelStep struct {
	resp *llms.ContentResponse
	err  error
}

func scriptedSteps(steps ...modelStep) *scriptedLLM {
	return newScriptedLLM(func(index int, _ context.Context, _ []llms.MessageContent) (*llms.ContentResponse, error) {
		if index >= len(steps) {
			return nil, fmt.Errorf("unexpected model call %d; scripted %d steps", index+1, len(steps))
		}
		return steps[index].resp, steps[index].err
	})
}

func toolResponses(history []llms.MessageContent) map[string]string {
	out := map[string]string{}
	for _, msg := range history {
		for _, part := range msg.Parts {
			if tcResp, ok := part.(llms.ToolCallResponse); ok {
				out[tcResp.ToolCallID] = tcResp.Content
			}
		}
	}
	return out
}

func humanTexts(history []llms.MessageContent) []string {
	var out []string
	for _, msg := range history {
		if msg.Role != llms.ChatMessageTypeHuman {
			continue
		}
		var sb strings.Builder
		for _, part := range msg.Parts {
			if text, ok := part.(llms.TextContent); ok {
				sb.WriteString(text.Text)
			}
		}
		out = append(out, sb.String())
	}
	return out
}

func roles(history []llms.MessageContent) []llms.ChatMessageType {
	out := make([]llms.ChatMessageType, len(history))
	for i, msg := range history {
		out[i] = msg.Role
	}
	return out
}

func TestRun_NeverCallsGenerationToolExhaustsBudget(t *testing.T) {
	llm := scriptedSequence(
		textResponse("answer one"),
		textResponse("answer two"),
		textResponse("answer three"),
	)
	h, rec := newRecordedHarness(t, llm)
	ctx, mainRequestID := requestContext(1000)
	prompt := "draw a red fox in the snow"

	result, err := h.tool.Call(ctx, mustJSON(t, map[string]any{"prompt": prompt}))
	require.NoError(t, err)
	assert.Contains(t, result, "accepted")

	notice := h.source.waitNotice(t, 1000)
	require.NotNil(t, notice.Msg)
	assert.Equal(t, models.MsgTypeToolNotice, notice.MsgType)
	assert.Equal(t, "image_generator", notice.Msg.Username)
	assert.Equal(t, "assistant", notice.Msg.Role)
	assert.Contains(t, notice.Msg.Text, failureAttemptBudget)
	assert.Contains(t, notice.Msg.Text, agentGenerationToolName)
	assert.Contains(t, notice.Msg.Text, "did not call image_generation_tool")

	require.Eventually(t, func() bool { return !h.raw.isHeld(1000) }, 3*time.Second, 5*time.Millisecond)
	assert.Equal(t, 1, h.raw.releaseCount(), "lease must be released exactly once")
	assert.Equal(t, 1, h.source.noticeOffers(1000))
	assert.Equal(t, 0, h.raw.callCount())
	assert.Equal(t, 3, llm.callCount())

	submits := rec.snapshot()
	require.Len(t, submits, 3)
	acceptEntry, ok := logEntryWithMessage(h.logs, zapcore.InfoLevel, "image agent request accepted")
	require.True(t, ok)
	runID, ok := acceptEntry.ContextMap()["run_request_id"].(string)
	require.True(t, ok)
	assert.NotEqual(t, mainRequestID, runID)
	for i, sub := range submits {
		assert.Equal(t, runID, sub.requestID, "submission %d must use the synthetic run request ID", i)
		assert.EqualValues(t, 1000, sub.chatID)
		assert.Zero(t, sub.timeout, "each pass uses the pool's default timeout")
	}
	for i := 0; i < llm.callCount(); i++ {
		assert.Equal(t, runID, llm.callAt(i).requestID)
	}

	calls := llm.allCalls()
	require.Len(t, calls, 3)
	assert.Equal(t, []llms.ChatMessageType{llms.ChatMessageTypeSystem, llms.ChatMessageTypeHuman}, roles(calls[0].history))
	systemText := calls[0].history[0].Parts[0].(llms.TextContent).Text
	assert.Equal(t, "test image agent system prompt", systemText)
	assert.Equal(t, prompt, calls[0].history[1].Parts[0].(llms.TextContent).Text)

	assert.Equal(t, []llms.ChatMessageType{
		llms.ChatMessageTypeSystem,
		llms.ChatMessageTypeHuman,
		llms.ChatMessageTypeAI,
		llms.ChatMessageTypeHuman,
	}, roles(calls[1].history))
	firstNudge := humanTexts(calls[1].history)[1]
	assert.Contains(t, firstNudge, "generated image")
	assert.Contains(t, firstNudge, agentGenerationToolName)
	assert.Contains(t, firstNudge, "final prompt")
	assert.Contains(t, firstNudge, "do not ask the user questions")
	assert.Equal(t, "answer one", calls[1].history[2].Parts[0].(llms.TextContent).Text)

	assert.Equal(t, []llms.ChatMessageType{
		llms.ChatMessageTypeSystem,
		llms.ChatMessageTypeHuman,
		llms.ChatMessageTypeAI,
		llms.ChatMessageTypeHuman,
		llms.ChatMessageTypeAI,
		llms.ChatMessageTypeHuman,
	}, roles(calls[2].history))
	humans := humanTexts(calls[2].history)
	require.Len(t, humans, 3, "initial human message plus at most two nudges")
	secondNudge := humans[2]
	assert.Contains(t, secondNudge, "generated image")
	assert.Contains(t, secondNudge, agentGenerationToolName)
	assert.Equal(t, "answer two", calls[2].history[4].Parts[0].(llms.TextContent).Text)

	opts := calls[0].opts
	require.Len(t, opts.Tools, 3)
	assert.Equal(t, agentGenerationToolName, opts.Tools[0].Function.Name)
	assert.Equal(t, sequentialThinkingToolName, opts.Tools[1].Function.Name)
	assert.Equal(t, contextStatusToolName, opts.Tools[2].Function.Name)
	thinking := llms.GetThinkingConfig(&opts)
	require.NotNil(t, thinking)
	assert.Equal(t, thinkingBudgetTokens, thinking.BudgetTokens)
	assert.True(t, thinking.ReturnThinking)
	assert.Equal(t, h.backend.GetThinkingMode(), thinking.Mode)

	failureEntry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	failureFields := failureEntry.ContextMap()
	assert.EqualValues(t, 1000, failureFields["chat_id"])
	assert.Equal(t, runID, failureFields["run_request_id"])
	assert.EqualValues(t, 3, failureFields["attempts_used"])
	assert.Equal(t, failureAttemptBudget, failureFields["failure_category"])
	assert.Equal(t, "attempt_budget_exhausted", failureFields["last_error_category"])
	assert.EqualValues(t, 0, len(h.source.get(1000).inputs.offered))
}

func TestRun_TwoImmediateErrorsExhaustBudgetAndThirdRefused(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(callIndex int, _ context.Context, _ string) rawResponse {
		if callIndex == 0 {
			return rawResponse{err: errors.New("raw error one")}
		}
		return rawResponse{err: errors.New("raw error two")}
	})
	llm := scriptedSequence(
		toolCallResponse(
			toolCall("c1", agentGenerationToolName, `{"prompt":"one"}`),
			toolCall("c2", agentGenerationToolName, `{"prompt":"two"}`),
		),
		toolCallResponse(toolCall("c3", agentGenerationToolName, `{"prompt":"three"}`)),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1001)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1001)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureAttemptBudget)
	assert.Contains(t, notice.Msg.Text, "review the image request and retry")
	assert.NotContains(t, notice.Msg.Text, "raw error two")
	assert.Contains(t, notice.Msg.Text, agentGenerationToolName)
	assert.NotContains(t, notice.Msg.Text, "raw error one")
	assert.Equal(t, 2, raw.callCount())
	assert.Equal(t, 3, llm.callCount())
	assert.Len(t, rec.snapshot(), 1, "exhausted initial pass must not trigger a nudge pass")
	require.Eventually(t, func() bool { return !raw.isHeld(1001) }, 3*time.Second, 5*time.Millisecond)

	responses := toolResponses(llm.callAt(2).history)
	assert.Equal(t, "raw error one", responses["c1"])
	assert.Equal(t, "raw error two", responses["c2"])
	assert.Equal(t, refusalBudgetText, responses["c3"])

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	fields := entry.ContextMap()
	assert.EqualValues(t, 3, fields["attempts_used"])
	assert.Equal(t, failureAttemptBudget, fields["failure_category"])
	assert.NotContains(t, fmt.Sprintf("%v", fields["last_error_detail"]), "raw error two")
}

func TestRun_ErrorThenSuccessInSamePass(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(callIndex int, _ context.Context, _ string) rawResponse {
		if callIndex == 0 {
			return rawResponse{err: errors.New("bad arguments")}
		}
		return rawResponse{message: rawAcceptanceText, accept: true, releaseGeneration: true}
	})
	llm := scriptedSequence(
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"first"}`)),
		toolCallResponse(toolCall("c2", agentGenerationToolName, `{"prompt":"second"}`)),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1002)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.Equal(t, 0, h.source.noticeOffers(1002))
	assert.Equal(t, 2, raw.callCount())
	assert.Len(t, rec.snapshot(), 1)
	require.Eventually(t, func() bool { return !raw.isHeld(1002) }, 3*time.Second, 5*time.Millisecond)

	responses := toolResponses(llm.callAt(2).history)
	assert.Equal(t, "bad arguments", responses["c1"])
	assert.Contains(t, responses["c2"], rawAcceptanceText)

	successEntry, ok := logEntryWithMessage(h.logs, zapcore.InfoLevel, "image agent run succeeded")
	require.True(t, ok)
	fields := successEntry.ContextMap()
	assert.EqualValues(t, 1002, fields["chat_id"])
	assert.EqualValues(t, 2, fields["attempts_used"])
	assert.Contains(t, fields, "duration_ms")
}

func TestRun_ErrorInFirstPassThenNudgePassSucceeds(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(callIndex int, _ context.Context, _ string) rawResponse {
		if callIndex == 0 {
			return rawResponse{err: errors.New("first failure detail")}
		}
		return rawResponse{message: rawAcceptanceText, accept: true, releaseGeneration: true}
	})
	llm := scriptedSequence(
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"first"}`)),
		textResponse("cannot yet"),
		toolCallResponse(toolCall("c2", agentGenerationToolName, `{"prompt":"second"}`)),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1003)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.Equal(t, 0, h.source.noticeOffers(1003))
	assert.Equal(t, 2, raw.callCount())
	assert.Len(t, rec.snapshot(), 2)
	assert.Equal(t, 4, llm.callCount())

	pass2History := llm.callAt(2).history
	humans := humanTexts(pass2History)
	require.Len(t, humans, 2)
	nudge := humans[1]
	assert.Contains(t, nudge, "first failure detail")
	assert.Contains(t, nudge, "generated image")
	assert.Contains(t, nudge, agentGenerationToolName)
	assert.Contains(t, nudge, "final prompt")
	assert.Equal(t, "cannot yet", pass2History[len(pass2History)-2].Parts[0].(llms.TextContent).Text)

	successEntry, ok := logEntryWithMessage(h.logs, zapcore.InfoLevel, "image agent run succeeded")
	require.True(t, ok)
	assert.EqualValues(t, 3, successEntry.ContextMap()["attempts_used"])
}

func TestRun_ImmediateErrorInSecondPassAfterNudgeExhaustsBudget(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(int, context.Context, string) rawResponse {
		return rawResponse{err: errors.New("second pass error")}
	})
	llm := scriptedSequence(
		textResponse("no tool yet"),
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"second pass"}`)),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1004)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1004)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureAttemptBudget)
	assert.NotContains(t, notice.Msg.Text, "second pass error")
	assert.Contains(t, notice.Msg.Text, agentGenerationToolName)
	assert.Equal(t, 1, raw.callCount())
	assert.Equal(t, 3, llm.callCount())
	assert.Len(t, rec.snapshot(), 2)
	require.Eventually(t, func() bool { return !raw.isHeld(1004) }, 3*time.Second, 5*time.Millisecond)

	// The second pass received one nudge and no further nudge followed.
	secondPassHistory := llm.callAt(1).history
	assert.Len(t, humanTexts(secondPassHistory), 2)
	thirdCallHistory := llm.callAt(2).history
	assert.Len(t, humanTexts(thirdCallHistory), 2)

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	fields := entry.ContextMap()
	assert.EqualValues(t, 3, fields["attempts_used"])
	assert.Equal(t, failureAttemptBudget, fields["failure_category"])
}

func TestRun_RuntimeErrorInSecondPassEndsRun(t *testing.T) {
	llm := scriptedSteps(
		modelStep{resp: textResponse("no tool yet")},
		modelStep{err: errors.New("model unavailable")},
	)
	h, rec := newRecordedHarness(t, llm)
	ctx, _ := requestContext(1005)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1005)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureRuntime)
	assert.Contains(t, notice.Msg.Text, "check the configured image agent backend")
	assert.NotContains(t, notice.Msg.Text, "model unavailable")
	assert.Equal(t, 2, llm.callCount())
	assert.Len(t, rec.snapshot(), 2)
	assert.Equal(t, 0, h.raw.callCount())
	require.Eventually(t, func() bool { return !h.raw.isHeld(1005) }, 3*time.Second, 5*time.Millisecond)

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	fields := entry.ContextMap()
	assert.EqualValues(t, 2, fields["attempts_used"])
	assert.Equal(t, failureRuntime, fields["failure_category"])
}

func TestRun_ThirdPassSuccess(t *testing.T) {
	raw := newFakeRawGenerator()
	llm := scriptedSequence(
		textResponse("answer one"),
		textResponse("answer two"),
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"final prompt"}`)),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1006)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.Equal(t, 0, h.source.noticeOffers(1006))
	assert.Equal(t, 1, raw.callCount())
	assert.Equal(t, 4, llm.callCount())
	submits := rec.snapshot()
	require.Len(t, submits, 3)
	assert.Len(t, humanTexts(llm.callAt(2).history), 3)
	assert.Contains(t, toolResponses(llm.callAt(3).history)["c1"], rawAcceptanceText)
	require.Eventually(t, func() bool { return !raw.isHeld(1006) }, 3*time.Second, 5*time.Millisecond)

	successEntry, ok := logEntryWithMessage(h.logs, zapcore.InfoLevel, "image agent run succeeded")
	require.True(t, ok)
	assert.EqualValues(t, 3, successEntry.ContextMap()["attempts_used"])
	assert.Equal(t, 3, len(submits))
}

func TestRun_ThirdPassErrorExhaustsBudget(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(int, context.Context, string) rawResponse {
		return rawResponse{err: errors.New("third try failed")}
	})
	llm := scriptedSequence(
		textResponse("answer one"),
		textResponse("answer two"),
		toolCallResponse(
			toolCall("c1", agentGenerationToolName, `{"prompt":"third attempt"}`),
			toolCall("c2", agentGenerationToolName, `{"prompt":"refused"}`),
		),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1007)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1007)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureAttemptBudget)
	assert.NotContains(t, notice.Msg.Text, "third try failed")
	assert.Contains(t, notice.Msg.Text, agentGenerationToolName)
	assert.Equal(t, 1, raw.callCount(), "after exhaustion in the third pass a second call is refused")
	assert.Equal(t, 4, llm.callCount())
	assert.Len(t, rec.snapshot(), 3)
	require.Eventually(t, func() bool { return !raw.isHeld(1007) }, 3*time.Second, 5*time.Millisecond)

	responses := toolResponses(llm.callAt(3).history)
	assert.Equal(t, "third try failed", responses["c1"])
	assert.Equal(t, refusalBudgetText, responses["c2"])

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	fields := entry.ContextMap()
	assert.EqualValues(t, 3, fields["attempts_used"])
	assert.Equal(t, failureAttemptBudget, fields["failure_category"])
}

func TestRun_UnknownToolCallsDoNotConsumeBudget(t *testing.T) {
	llm := scriptedSequence(
		toolCallResponse(
			toolCall("u1", "image_generation", `{}`),
			toolCall("u2", "delete_files", `{}`),
		),
		textResponse("no tool yet"),
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"final"}`)),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm)
	ctx, _ := requestContext(1008)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.Equal(t, 0, h.source.noticeOffers(1008))
	assert.Equal(t, 1, h.raw.callCount())
	assert.Equal(t, 4, llm.callCount())
	assert.Len(t, rec.snapshot(), 2)

	responses := toolResponses(llm.callAt(1).history)
	for _, id := range []string{"u1", "u2"} {
		content := responses[id]
		assert.Contains(t, content, agentGenerationToolName)
		assert.Contains(t, content, sequentialThinkingToolName)
		assert.Contains(t, content, contextStatusToolName)
	}
	assert.Contains(t, responses["u1"], "image_generation")
	assert.Contains(t, responses["u2"], "delete_files")

	successEntry, ok := logEntryWithMessage(h.logs, zapcore.InfoLevel, "image agent run succeeded")
	require.True(t, ok)
	assert.EqualValues(t, 2, successEntry.ContextMap()["attempts_used"], "unknown tools must not consume attempts")
}

func TestRun_MultipleToolCallsPerMessageHandledSequentially(t *testing.T) {
	raw := newFakeRawGenerator()
	sequentialArgs := `{"thought":"plan the prompt","nextThoughtNeeded":false,"thoughtNumber":1,"totalThoughts":1}`
	llm := scriptedSequence(
		toolCallResponse(
			toolCall("c1", agentGenerationToolName, `{"prompt":"accepted"}`),
			toolCall("c2", agentGenerationToolName, `{"prompt":"refused"}`),
			toolCall("c3", sequentialThinkingToolName, sequentialArgs),
		),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1009)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.Equal(t, 1, raw.callCount(), "second generation call after acceptance must be refused")
	assert.Equal(t, 2, llm.callCount())
	assert.Len(t, rec.snapshot(), 1)
	assert.Equal(t, 0, h.source.noticeOffers(1009))

	history := llm.callAt(1).history
	responses := toolResponses(history)
	assert.Contains(t, responses["c1"], rawAcceptanceText)
	assert.Equal(t, refusalAcceptedText, responses["c2"])
	assert.Contains(t, responses["c3"], "thoughtHistoryLength")

	// The three tool responses follow the calling assistant message in order.
	var responseIDs []string
	for _, msg := range history {
		for _, part := range msg.Parts {
			if tcResp, ok := part.(llms.ToolCallResponse); ok {
				responseIDs = append(responseIDs, tcResp.ToolCallID)
			}
		}
	}
	assert.Equal(t, []string{"c1", "c2", "c3"}, responseIDs)
}

type modelStatusError struct {
	error
	status int
}

func (e modelStatusError) HTTPStatusCode() int { return e.status }

func TestRun_RuntimeModelErrorFailsImmediately(t *testing.T) {
	const privateDetail = "provider body echoed an API key"
	modelErr := fmt.Errorf("generation failed: %w", modelStatusError{
		error:  errors.New(privateDetail),
		status: http.StatusTooManyRequests,
	})
	llm := scriptedSteps(modelStep{err: modelErr})
	h, rec := newRecordedHarness(t, llm)
	ctx, _ := requestContext(1010)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1010)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureRuntime)
	assert.Contains(t, notice.Msg.Text, "HTTP 429")
	assert.Contains(t, notice.Msg.Text, "execution_error")
	assert.Contains(t, notice.Msg.Text, "retry")
	assert.NotContains(t, notice.Msg.Text, privateDetail)
	assert.Equal(t, 1, llm.callCount(), "runtime errors fail immediately without retry")
	assert.Len(t, rec.snapshot(), 1, "no nudge pass after a runtime error")
	require.Eventually(t, func() bool { return !h.raw.isHeld(1010) }, 3*time.Second, 5*time.Millisecond)

	for _, entry := range h.logs.All() {
		assert.NotContains(t, entry.Message, privateDetail)
		for _, field := range entry.ContextMap() {
			assert.NotContains(t, fmt.Sprintf("%v", field), privateDetail)
		}
	}
	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	assert.Equal(t, failureRuntime, entry.ContextMap()["failure_category"])
	assert.Equal(t, "execution_error", entry.ContextMap()["last_error_category"])
	assert.EqualValues(t, http.StatusTooManyRequests, entry.ContextMap()["http_status"])
	assert.EqualValues(t, 1, entry.ContextMap()["attempts_used"])
}

func TestRun_ModelErrorOnLastPassKeepsSafeDiagnostics(t *testing.T) {
	const privateDetail = "provider body echoed the reference image"
	llm := scriptedSteps(
		modelStep{resp: textResponse("one")},
		modelStep{resp: textResponse("two")},
		modelStep{err: modelStatusError{error: errors.New(privateDetail), status: http.StatusUnauthorized}},
	)
	h, rec := newRecordedHarness(t, llm)
	ctx, _ := requestContext(1024)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1024)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureAttemptBudget)
	assert.Contains(t, notice.Msg.Text, "HTTP 401")
	assert.Contains(t, notice.Msg.Text, "execution_error")
	assert.Contains(t, notice.Msg.Text, "credentials")
	assert.NotContains(t, notice.Msg.Text, privateDetail)
	assert.Len(t, rec.snapshot(), 3)
	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	fields := entry.ContextMap()
	assert.Equal(t, failureAttemptBudget, fields["failure_category"])
	assert.Equal(t, "execution_error", fields["last_error_category"])
	assert.EqualValues(t, http.StatusUnauthorized, fields["http_status"])
	assert.NotContains(t, fields["last_error_detail"], privateDetail)
}

func TestRun_MaxIterationsFailsAndDoesNotLeakPromptOrImages(t *testing.T) {
	dir := withImagesDir(t)
	writeImageFile(t, dir, "images/ref.png", makePNG(t, 10, 10))

	prompt := "TOP_SECRET_PROMPT_TEXT_123"
	llm := newScriptedLLM(func(index int, _ context.Context, _ []llms.MessageContent) (*llms.ContentResponse, error) {
		return toolCallResponse(toolCall(fmt.Sprintf("call-%d", index), "unknown_tool", `{}`)), nil
	})
	h := newHarness(t, withLLM(llm))
	ctx, _ := requestContext(1011)
	input := mustJSON(t, map[string]any{
		"prompt":     prompt,
		"references": []any{map[string]any{"image_path": "./images/ref.png"}},
	})
	_, err := h.tool.Call(ctx, input)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1011)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureRuntime)
	assert.Contains(t, notice.Msg.Text, "maximum iterations")
	assert.Equal(t, 11, llm.callCount())
	require.Eventually(t, func() bool { return !h.raw.isHeld(1011) }, 3*time.Second, 5*time.Millisecond)
	assert.Equal(t, 0, h.raw.callCount())

	for _, entry := range h.logs.All() {
		assert.NotContains(t, entry.Message, prompt)
		assert.NotContains(t, entry.Message, "data:image/")
		for _, field := range entry.ContextMap() {
			value := fmt.Sprintf("%v", field)
			assert.NotContains(t, value, prompt)
			assert.NotContains(t, value, "data:image/")
		}
	}
}

func TestRun_PanicAfterAcceptanceStillSucceeds(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(int, context.Context, string) rawResponse {
		return rawResponse{
			message:           rawAcceptanceText,
			accept:            true,
			releaseGeneration: false,
			panicAfterAccept:  true,
		}
	})
	llm := scriptedSequence(
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"a cat"}`)),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1012)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a cat"}`)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.Equal(t, 0, h.source.noticeOffers(1012))
	assert.Equal(t, 1, raw.callCount())
	assert.Len(t, rec.snapshot(), 1)
	assert.Equal(t, 0, raw.releaseCount(), "successful run must not release the supervisor lease")
	assert.True(t, raw.isHeld(1012), "the rotated generation lease remains with the detached generation")
}

func TestRun_LateErrorAfterAcceptanceStillSucceeds(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(int, context.Context, string) rawResponse {
		return rawResponse{
			accept:            true,
			err:               errors.New("late error after acceptance"),
			releaseGeneration: true,
		}
	})
	llm := scriptedSequence(
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"a cat"}`)),
		textResponse("final answer"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1013)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a cat"}`)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.Equal(t, 0, h.source.noticeOffers(1013))
	assert.Equal(t, 1, raw.callCount())
	assert.Len(t, rec.snapshot(), 1)
	assert.Equal(t, 0, raw.releaseCount())
	assert.Equal(t, 2, llm.callCount())
}

type panicContextBackend struct{ testBackend }

func (b panicContextBackend) GetContextLength() int { panic("backend context length exploded") }

func TestRun_RunGoroutinePanicBeforeSubmissionReleasesAndNotifiesOnce(t *testing.T) {
	llm := scriptedSequence(textResponse("must not be called"))
	h := newHarness(t, withLLM(llm))
	h.tool.backendResolver = func(models.ModelPurpose) (Backend, error) {
		return panicContextBackend{h.backend}, nil
	}
	ctx, _ := requestContext(1014)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a cat"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1014)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureRuntime)
	assert.Contains(t, notice.Msg.Text, "retry")
	assert.NotContains(t, notice.Msg.Text, "backend context length exploded")
	assert.Equal(t, 1, h.source.noticeOffers(1014))
	assert.Equal(t, 0, llm.callCount())
	assert.Equal(t, 0, h.raw.callCount())
	require.Eventually(t, func() bool { return !h.raw.isHeld(1014) }, 3*time.Second, 5*time.Millisecond)

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	assert.EqualValues(t, 0, entry.ContextMap()["attempts_used"])
	assert.Equal(t, failureRuntime, entry.ContextMap()["failure_category"])
	assert.NotContains(t, entry.ContextMap()["last_error_detail"], "backend context length exploded")
}

func TestRun_RunDeadlineDuringPassProducesRuntimeFailure(t *testing.T) {
	originalTimeout := runTimeout
	runTimeout = 50 * time.Millisecond
	t.Cleanup(func() { runTimeout = originalTimeout })

	llm := newScriptedLLM(func(_ int, ctx context.Context, _ []llms.MessageContent) (*llms.ContentResponse, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	})
	h, rec := newRecordedHarness(t, llm)
	ctx, _ := requestContext(1015)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a cat"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1015)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureRuntime)
	assert.Contains(t, notice.Msg.Text, "timed out")
	assert.Contains(t, notice.Msg.Text, "(timeout)")
	assert.Equal(t, 1, llm.callCount())
	assert.Len(t, rec.snapshot(), 1)
	assert.Equal(t, 0, h.raw.callCount())
	require.Eventually(t, func() bool { return !h.raw.isHeld(1015) }, 3*time.Second, 5*time.Millisecond)

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	assert.Equal(t, failureRuntime, entry.ContextMap()["failure_category"])
	assert.Equal(t, "timeout", entry.ContextMap()["last_error_category"])
	assert.EqualValues(t, 1, entry.ContextMap()["attempts_used"])
}

func TestRun_FirstPassSubmissionFailure(t *testing.T) {
	llm := scriptedSequence(textResponse("must not be called"))
	rec := newRecordingSubmitter(nil)
	rec.setFailure(0, agentpool.ErrPoolFull)
	h := newHarness(t, withLLM(llm), withSubmitter(rec))
	ctx, _ := requestContext(1016)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a cat"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1016)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failurePassSubmission)
	assert.Contains(t, notice.Msg.Text, agentpool.ErrPoolFull.Error())
	assert.Equal(t, 1, len(rec.snapshot()))
	assert.Equal(t, 0, llm.callCount())
	require.Eventually(t, func() bool { return !h.raw.isHeld(1016) }, 3*time.Second, 5*time.Millisecond)

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	assert.EqualValues(t, 1, entry.ContextMap()["attempts_used"])
	assert.Equal(t, failurePassSubmission, entry.ContextMap()["failure_category"])
}

func TestRun_FollowUpSubmissionFailure(t *testing.T) {
	llm := scriptedSequence(textResponse("no tool yet"))
	pool := agentpool.New(agentpool.WithMaxWorkers(2), agentpool.WithQueueSize(16))
	t.Cleanup(pool.StopAndWait)
	rec := newRecordingSubmitter(pool)
	rec.setFailure(1, agentpool.ErrPoolFull)
	h := newHarness(t, withLLM(llm), withSubmitter(rec))
	ctx, _ := requestContext(1017)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a cat"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1017)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failurePassSubmission)
	assert.Contains(t, notice.Msg.Text, agentpool.ErrPoolFull.Error())
	assert.Equal(t, 2, len(rec.snapshot()))
	assert.Equal(t, 1, llm.callCount())
	require.Eventually(t, func() bool { return !h.raw.isHeld(1017) }, 3*time.Second, 5*time.Millisecond)

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	assert.EqualValues(t, 2, entry.ContextMap()["attempts_used"])
	assert.Equal(t, failurePassSubmission, entry.ContextMap()["failure_category"])
}

func TestRun_BetweenPassesDeadlineSubmissionFailure(t *testing.T) {
	llm := scriptedSequence(textResponse("no tool yet"))
	pool := agentpool.New(agentpool.WithMaxWorkers(2), agentpool.WithQueueSize(16))
	t.Cleanup(pool.StopAndWait)
	rec := newRecordingSubmitter(pool)
	rec.setFailure(1, context.DeadlineExceeded)
	h := newHarness(t, withLLM(llm), withSubmitter(rec))
	ctx, _ := requestContext(1018)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a cat"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1018)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failurePassSubmission)
	assert.Contains(t, notice.Msg.Text, context.DeadlineExceeded.Error())
	require.Eventually(t, func() bool { return !h.raw.isHeld(1018) }, 3*time.Second, 5*time.Millisecond)
}

func TestRun_NoticeQueueFullLoggedOnly(t *testing.T) {
	source := newTestQueueSource(1)
	chatQueue := source.get(1020)
	require.NoError(t, chatQueue.inputs.Offer(&models.Carriage{ChatID: 1020}))

	llm := scriptedSteps(modelStep{err: errors.New("model failed")})
	h := newHarness(t, withLLM(llm), withQueueSource(source))
	ctx, _ := requestContext(1020)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a cat"}`)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.ErrorLevel, "image agent run failed")
	waitForLog(t, h.logs, zapcore.WarnLevel, "failed to enqueue image agent failure notice")
	require.Eventually(t, func() bool { return !h.raw.isHeld(1020) }, 3*time.Second, 5*time.Millisecond)
	assert.Equal(t, 0, chatQueue.inputs.offerCount()-1, "only the prefill was accepted into the full queue")
}

func TestRun_HistoryWithReferencesHasPromptAndOrderedImageParts(t *testing.T) {
	dir := withImagesDir(t)
	firstImage := makePNG(t, 10, 10)
	secondImage := makeJPEG(t, 9, 9)
	writeImageFile(t, dir, "images/first.png", firstImage)
	writeImageFile(t, dir, "images/second.jpg", secondImage)

	llm := scriptedSequence(
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"combined"}`)),
		textResponse("final"),
	)
	h := newHarness(t, withLLM(llm))
	ctx, _ := requestContext(1021)
	input := mustJSON(t, map[string]any{
		"prompt": "draw both references together",
		"references": []any{
			map[string]any{"image_path": "./images/first.png"},
			map[string]any{"image_path": "./images/second.jpg"},
		},
	})
	_, err := h.tool.Call(ctx, input)
	require.NoError(t, err)

	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	require.Equal(t, 2, llm.callCount())
	history := llm.callAt(0).history
	require.Len(t, history, 2)
	assert.Equal(t, llms.ChatMessageTypeSystem, history[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, history[1].Role)

	parts := history[1].Parts
	require.Len(t, parts, 3)
	textPart, ok := parts[0].(llms.TextContent)
	require.True(t, ok)
	assert.Equal(t, "draw both references together", textPart.Text)

	expected := []struct {
		mime string
		data []byte
	}{
		{mime: "image/png", data: firstImage},
		{mime: "image/jpeg", data: secondImage},
	}
	for i, want := range expected {
		imgPart, ok := parts[i+1].(llms.ImageURLContent)
		require.True(t, ok)
		assert.Equal(t, imagePartDetail, imgPart.Detail)
		mime, decoded := decodeDataURL(t, imgPart.URL)
		assert.Equal(t, want.mime, mime)
		assert.Equal(t, want.data, decoded)
	}

	// The generation tool receives only the text prompt arguments.
	assert.Equal(t, `{"prompt":"combined"}`, h.raw.callAt(0).input)
}

func TestRun_ErrorInFirstPassLeavesOnlyOneMoreNudgePass(t *testing.T) {
	raw := newFakeRawGenerator()
	raw.setResponder(func(int, context.Context, string) rawResponse {
		return rawResponse{err: errors.New("raw failure")}
	})
	llm := scriptedSequence(
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"first"}`)),
		textResponse("give up"),
		toolCallResponse(toolCall("c2", agentGenerationToolName, `{"prompt":"last chance"}`)),
		textResponse("done"),
	)
	h, rec := newRecordedHarness(t, llm, withRawGenerator(raw))
	ctx, _ := requestContext(1022)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 1022)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, failureAttemptBudget)
	assert.NotContains(t, notice.Msg.Text, "raw failure")
	assert.Equal(t, 2, raw.callCount())
	assert.Equal(t, 4, llm.callCount())
	assert.Len(t, rec.snapshot(), 2)
	assert.Len(t, humanTexts(llm.callAt(2).history), 2)
	assert.Len(t, humanTexts(llm.callAt(3).history), 2)
	require.Eventually(t, func() bool { return !raw.isHeld(1022) }, 3*time.Second, 5*time.Millisecond)

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	assert.EqualValues(t, 3, entry.ContextMap()["attempts_used"])
	assert.Equal(t, failureAttemptBudget, entry.ContextMap()["failure_category"])
}

func TestRun_NudgeFailureDetailTruncated(t *testing.T) {
	longFailure := fmt.Sprintf("failure %s", strings.Repeat("q", 800))
	raw := newFakeRawGenerator()
	raw.setResponder(func(int, context.Context, string) rawResponse {
		return rawResponse{err: errors.New(longFailure)}
	})
	llm := scriptedSequence(
		toolCallResponse(toolCall("c1", agentGenerationToolName, `{"prompt":"first"}`)),
		textResponse("give up"),
		toolCallResponse(toolCall("c2", agentGenerationToolName, `{"prompt":"second"}`)),
		textResponse("done"),
	)
	h := newHarness(t, withLLM(llm), withRawGenerator(raw))
	ctx, _ := requestContext(1023)

	_, err := h.tool.Call(ctx, `{"prompt":"draw a fox"}`)
	require.NoError(t, err)
	_ = h.source.waitNotice(t, 1023)

	pass2History := llm.callAt(2).history
	humans := humanTexts(pass2History)
	require.Len(t, humans, 2)
	nudge := humans[1]
	assert.Contains(t, nudge, "failure")
	assert.LessOrEqual(t, strings.Count(nudge, "q"), 300)
	assert.NotContains(t, nudge, strings.Repeat("q", 301))
}
