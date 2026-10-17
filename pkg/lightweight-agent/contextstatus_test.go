package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	cstool "github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
)

// executorCall records what one tool execution observed at call time.
type executorCall struct {
	name    string
	tracker *contextstatus.Tracker
	snap    contextstatus.Snapshot
}

// statusExecutor delegates context_status calls to the real registered
// adapter and records the tracker and snapshot visible at every call; other
// tools get a canned result.
type statusExecutor struct {
	failStatus  bool
	panicStatus bool

	mu    sync.Mutex
	calls []executorCall
}

func (e *statusExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	entry := executorCall{name: tc.FunctionCall.Name}
	if tr, ok := contextstatus.FromContext(ctx); ok {
		entry.tracker = tr
		entry.snap = tr.Snapshot()
	}
	e.mu.Lock()
	e.calls = append(e.calls, entry)
	e.mu.Unlock()

	if tc.FunctionCall.Name == contextstatus.ToolName {
		if e.panicStatus {
			panic("status tool exploded")
		}
		if e.failStatus {
			return nil, fmt.Errorf("status reporting is temporarily unavailable; retry later")
		}
		return cstool.New().Call(ctx, tc.FunctionCall.Arguments)
	}
	return "ok", nil
}

func (e *statusExecutor) callsNamed(name string) []executorCall {
	e.mu.Lock()
	defer e.mu.Unlock()
	var out []executorCall
	for _, c := range e.calls {
		if c.name == name {
			out = append(out, c)
		}
	}
	return out
}

func (e *statusExecutor) firstTracker() *contextstatus.Tracker {
	e.mu.Lock()
	defer e.mu.Unlock()
	if len(e.calls) == 0 {
		return nil
	}
	return e.calls[0].tracker
}

// Response builders for scripted utilization scenarios. Token counts assume
// a 100000-token capacity tracker unless stated otherwise.

func usageInfo(tokens int64) map[string]any {
	return map[string]any{"TotalTokens": tokens}
}

// pctTokens converts a percentage into the equivalent token count for the
// 100000-token capacity used by these scenarios.
func pctTokens(pct float64) int64 {
	return int64(math.Round(pct * 1000))
}

func pctToolResp(pct float64, calls ...llms.ToolCall) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			GenerationInfo: usageInfo(pctTokens(pct)),
			ToolCalls:      calls,
		}},
	}
}

func pctTextResp(pct float64, content string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			GenerationInfo: usageInfo(pctTokens(pct)),
			Content:        content,
		}},
	}
}

func weatherCall(id string) llms.ToolCall {
	return llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: "{}"}}
}

func statusCall(id string) llms.ToolCall {
	return llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: contextstatus.ToolName, Arguments: "{}"}}
}

// toolCallsOf extracts the tool calls carried by one history message.
func toolCallsOf(msg llms.MessageContent) []llms.ToolCall {
	var calls []llms.ToolCall
	for _, part := range msg.Parts {
		if tc, ok := part.(llms.ToolCall); ok {
			calls = append(calls, tc)
		}
	}
	return calls
}

// textOf concatenates the text parts of one history message.
func textOf(msg llms.MessageContent) string {
	var sb strings.Builder
	for _, part := range msg.Parts {
		if tc, ok := part.(llms.TextContent); ok {
			sb.WriteString(tc.Text)
		}
	}
	return sb.String()
}

// assistantStatusCounts returns, per assistant message in order, how many
// context_status calls it carries.
func assistantStatusCounts(history []llms.MessageContent) []int {
	var counts []int
	for _, msg := range history {
		if msg.Role != llms.ChatMessageTypeAI {
			continue
		}
		n := 0
		for _, tc := range toolCallsOf(msg) {
			if tc.FunctionCall != nil && tc.FunctionCall.Name == contextstatus.ToolName {
				n++
			}
		}
		counts = append(counts, n)
	}
	return counts
}

func totalStatusCalls(history []llms.MessageContent) int {
	total := 0
	for _, n := range assistantStatusCounts(history) {
		total += n
	}
	return total
}

func newStatusAgent(llm llms.Model, exec *statusExecutor, opts ...Option) *Agent {
	return New(llm, exec, append([]Option{WithContextCapacity(100000)}, opts...)...)
}

func TestExecuteBindsFreshTracker(t *testing.T) {
	exec := &statusExecutor{}

	// One agent instance across two executions; the mock serves all four
	// responses in order. If the tracker were created with the agent
	// instead of at Execute entry, the first run's acknowledged 0.72
	// watermark would survive and suppress the second run's 73%.
	llm := &mockLLM{responses: []*llms.ContentResponse{
		pctToolResp(72, weatherCall("w1")),
		pctTextResp(80, "done one"),
		pctToolResp(73, weatherCall("w2")),
		pctTextResp(80, "done two"),
	}}
	agent := newStatusAgent(llm, exec)

	h1 := BuildHistory("sys", "first run", nil)
	_, err := agent.Execute(t.Context(), &h1)
	require.NoError(t, err)
	assert.Equal(t, 1, totalStatusCalls(h1), "72% must inject exactly once on a fresh execution")

	// Second execution on the same agent, fresh history: 73% is under
	// watermark-plus-five from the first run. A carried-over watermark
	// would suppress it; a fresh binding injects.
	h2 := BuildHistory("sys", "second run", nil)
	_, err = agent.Execute(t.Context(), &h2)
	require.NoError(t, err)
	assert.Equal(t, 1, totalStatusCalls(h2), "73% must inject on the second execution: no watermark carry-over")
}

func TestWatermarkSurvivesLoopFrames(t *testing.T) {
	llm := &mockLLM{responses: []*llms.ContentResponse{
		pctToolResp(72, weatherCall("w1")),    // inject; acknowledged at 0.72
		pctToolResp(75, weatherCall("w2")),    // silent: three points above 0.72
		pctToolResp(76.99, weatherCall("w3")), // silent: under five points
		pctToolResp(77, weatherCall("w4")),    // inject: exactly five points above
		pctTextResp(80, "done"),
	}}
	exec := &statusExecutor{}
	history := BuildHistory("sys", "grow", nil)

	_, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
	require.NoError(t, err)

	// The notification-storm pin: exactly two synthetic calls, on the first
	// and fourth responses. Any per-frame rebinding would inject on every
	// frame above 70%.
	counts := assistantStatusCounts(history)
	assert.Equal(t, []int{1, 0, 0, 1, 0}, counts,
		"synthetic calls must land only on the 72% and 77% frames")

	// Every assistant tool-call message is followed by one tool response
	// per call, in call order.
	toolResponses := 0
	for _, msg := range history {
		if msg.Role == llms.ChatMessageTypeTool {
			toolResponses++
		}
	}
	assert.Equal(t, 6, toolResponses, "two frames with two calls, two frames with one call")

	// The adapter acknowledged both successful reports; the watermark holds
	// the last one.
	statusCalls := exec.callsNamed(contextstatus.ToolName)
	require.Len(t, statusCalls, 2)
	tracker := statusCalls[0].tracker
	require.Same(t, tracker, statusCalls[1].tracker, "one tracker for the whole execution")
	final := tracker.Snapshot()
	assert.True(t, final.WatermarkSet)
	assert.Equal(t, 0.77, final.Watermark)
}

func TestTerminalResponseNoInjection(t *testing.T) {
	t.Run("text-only final at 99 percent", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{
			pctToolResp(80, weatherCall("w1")),
			pctTextResp(99, "final answer"),
		}}
		exec := &statusExecutor{}
		history := BuildHistory("sys", "q", nil)

		resp, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
		require.NoError(t, err)

		assert.Empty(t, resp.Choices[0].ToolCalls, "the final response itself must stay untouched")
		assert.Equal(t, 2, llm.callCount, "no extra model roundtrip is added for the terminal answer")
		assert.Equal(t, 1, totalStatusCalls(history), "only the first frame injected")

		// The terminal response was still observed: the execution's tracker
		// (captured during the first frame's tool call) advanced to 99%.
		tracker := exec.firstTracker()
		require.NotNil(t, tracker)
		final := tracker.Snapshot()
		assert.Equal(t, uint64(2), final.Seq)
		assert.True(t, final.UtilizationValid)
		assert.Equal(t, 0.99, final.Utilization)
	})

	t.Run("no content and no calls", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{
			pctToolResp(80, weatherCall("w1")),
			{Choices: []*llms.ContentChoice{{GenerationInfo: usageInfo(90000)}}},
		}}
		exec := &statusExecutor{}
		history := BuildHistory("sys", "q", nil)

		resp, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
		require.NoError(t, err)
		assert.Empty(t, resp.Choices[0].ToolCalls)
		assert.Equal(t, 1, totalStatusCalls(history))

		final := exec.firstTracker().Snapshot()
		assert.Equal(t, uint64(2), final.Seq, "the empty terminal response is still observed")
		assert.Equal(t, 0.90, final.Utilization)
	})
}

func TestLatestObservationPerTool(t *testing.T) {
	llm := &mockLLM{responses: []*llms.ContentResponse{
		pctToolResp(71, weatherCall("w1")),
		pctToolResp(78, weatherCall("w2")),
		pctToolResp(80, weatherCall("w3")),
		pctTextResp(81, "done"),
	}}
	exec := &statusExecutor{}
	history := BuildHistory("sys", "q", nil)

	_, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
	require.NoError(t, err)

	// Every tool execution saw the observation of the response that
	// requested it, never an older one.
	var utils []float64
	for _, c := range exec.callsNamed("get_weather") {
		utils = append(utils, c.snap.Utilization)
	}
	assert.Equal(t, []float64{0.71, 0.78, 0.80}, utils)

	// 71% injects (first crossing), 78% injects (seven points above the
	// 0.71 watermark), 80% stays silent (two points above 0.78).
	assert.Equal(t, []int{1, 1, 0, 0}, assistantStatusCounts(history))
}

func TestSyntheticCallHistoryReplay(t *testing.T) {
	llm := &recLLM{responses: []*llms.ContentResponse{
		{Choices: []*llms.ContentChoice{{
			Content:          "checking the weather",
			ReasoningContent: "the user wants weather",
			GenerationInfo:   usageInfo(72000),
			ToolCalls:        []llms.ToolCall{weatherCall("w1")},
		}}},
		pctTextResp(80, "done"),
	}}
	exec := &statusExecutor{}
	history := BuildHistory("sys", "q", nil)

	_, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
	require.NoError(t, err)

	// Layout: system, user, assistant(w1 + synthetic), tool w1,
	// tool status, assistant final.
	require.Len(t, history, 6)
	assistant := history[2]
	assert.Equal(t, "checking the weather", textOf(assistant))
	assert.Equal(t, "the user wants weather", assistant.ReasoningContent)

	calls := toolCallsOf(assistant)
	require.Len(t, calls, 2)
	assert.Equal(t, "w1", calls[0].ID, "the model's call keeps its identity and position")
	synthetic := calls[1]
	assert.Equal(t, contextstatus.ToolName, synthetic.FunctionCall.Name)
	assert.Equal(t, "{}", synthetic.FunctionCall.Arguments)
	assert.Equal(t, "function", synthetic.Type, "the serialized type must be function; the wire format has no omitempty on type")
	assert.True(t, strings.HasPrefix(synthetic.ID, "call_ctxstatus_"), "distinct provider-compatible ID")

	// Exactly one matching tool result per call, directly after the
	// assistant message, in call order.
	assert.Equal(t, llms.ChatMessageTypeTool, history[3].Role)
	assert.Equal(t, llms.ChatMessageTypeTool, history[4].Role)
	w1Resp, ok := history[3].Parts[0].(llms.ToolCallResponse)
	require.True(t, ok)
	assert.Equal(t, "w1", w1Resp.ToolCallID)
	stResp, ok := history[4].Parts[0].(llms.ToolCallResponse)
	require.True(t, ok)
	assert.Equal(t, synthetic.ID, stResp.ToolCallID)
	assert.Equal(t, contextstatus.ToolName, stResp.Name)
	assert.Contains(t, stResp.Content, "Context usage: 72.0% (72,000 / 100,000 tokens)")

	// The next request received the full protocol-conformant history.
	require.GreaterOrEqual(t, len(llm.seen), 2)
	nextReq := llm.seen[1]
	require.Len(t, nextReq, 5, "system, user, assistant, two tool responses")
	assert.Equal(t, llms.ChatMessageTypeAI, nextReq[2].Role)
	assert.Len(t, toolCallsOf(nextReq[2]), 2)

	// Serialization used for persistence and provider replay keeps the
	// synthetic call's function type intact.
	blob, err := json.Marshal(assistant)
	require.NoError(t, err)
	assert.Contains(t, string(blob), `"type":"function"`)
	assert.NotContains(t, string(blob), `"type":""`)
}

func TestExistingStatusCallSuppresses(t *testing.T) {
	llm := &mockLLM{responses: []*llms.ContentResponse{
		pctToolResp(75, weatherCall("w1"), statusCall("model-status-1")),
		pctTextResp(80, "done"),
	}}
	exec := &statusExecutor{}
	history := BuildHistory("sys", "q", nil)

	_, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
	require.NoError(t, err)

	calls := toolCallsOf(history[2])
	require.Len(t, calls, 2, "the model's own status call produces no synthetic duplicate")
	assert.Equal(t, "w1", calls[0].ID)
	assert.Equal(t, "model-status-1", calls[1].ID)
	assert.Equal(t, contextstatus.ToolName, calls[1].FunctionCall.Name)

	// The model-requested call ran through the adapter and acknowledged
	// manually; the watermark check reads the tracker after the run, since
	// the recorded snapshot predates the acknowledgment.
	statusCalls := exec.callsNamed(contextstatus.ToolName)
	require.Len(t, statusCalls, 1)
	final := statusCalls[0].tracker.Snapshot()
	assert.True(t, final.WatermarkSet)
	assert.Equal(t, 0.75, final.Watermark)
}

func TestFailedGenerationNoInjection(t *testing.T) {
	t.Run("generation error", func(t *testing.T) {
		llm := &mockLLM{err: errors.New("provider is down")}
		exec := &statusExecutor{}
		history := BuildHistory("sys", "q", nil)

		_, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
		require.Error(t, err)
		assert.Len(t, history, 2, "no assistant message is appended on failure")
		assert.Empty(t, exec.calls)
	})

	t.Run("no choices", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{{}}}
		exec := &statusExecutor{}
		history := BuildHistory("sys", "q", nil)

		_, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
		require.ErrorIs(t, err, ErrNoContent)
		assert.Len(t, history, 2)
		assert.Empty(t, exec.calls)
	})

	t.Run("nil response handled by the seam guard", func(t *testing.T) {
		agent := newStatusAgent(&mockLLM{}, &statusExecutor{})
		// The guard must tolerate a nil response or an empty-choices
		// response without panicking or injecting.
		agent.observeAndInject(t.Context(), nil)
		agent.observeAndInject(t.Context(), &llms.ContentResponse{})
	})
}

func TestSyntheticFailureSingleError(t *testing.T) {
	t.Run("error return", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{
			pctToolResp(72, weatherCall("w1")),
			pctToolResp(76, weatherCall("w2")),
			pctTextResp(80, "done"),
		}}
		exec := &statusExecutor{failStatus: true}
		history := BuildHistory("sys", "q", nil)

		_, err := newStatusAgent(llm, exec).Execute(t.Context(), &history)
		require.NoError(t, err)

		// Two injections: the first failed without acknowledging, so the
		// watermark never advanced and the next eligible response injects
		// again.
		statusCalls := exec.callsNamed(contextstatus.ToolName)
		require.Len(t, statusCalls, 2)
		tracker := statusCalls[0].tracker
		require.NotNil(t, tracker)
		assert.False(t, tracker.Snapshot().WatermarkSet, "a failed report must never advance the watermark")

		// Each synthetic call received exactly one tool result with error
		// content.
		var statusResults []llms.ToolCallResponse
		for _, msg := range history {
			if msg.Role != llms.ChatMessageTypeTool {
				continue
			}
			for _, part := range msg.Parts {
				if resp, ok := part.(llms.ToolCallResponse); ok && resp.Name == contextstatus.ToolName {
					statusResults = append(statusResults, resp)
				}
			}
		}
		require.Len(t, statusResults, 2)
		assert.Contains(t, statusResults[0].Content, "unavailable")
		assert.Contains(t, statusResults[1].Content, "unavailable")
	})

	t.Run("panicking tool recovered", func(t *testing.T) {
		// Route the status call through the parallel-dispatch path, whose
		// recover block converts goroutine panics into error tool results;
		// sequential tools let panics propagate to the caller by design.
		llm := &mockLLM{responses: []*llms.ContentResponse{
			pctToolResp(72, weatherCall("w1")),
			pctTextResp(80, "done"),
		}}
		exec := &statusExecutor{panicStatus: true}
		history := BuildHistory("sys", "q", nil)

		_, err := newStatusAgent(llm, exec, WithParallelToolSubstrings([]string{contextstatus.ToolName})).
			Execute(t.Context(), &history)
		require.NoError(t, err)

		var result *llms.ToolCallResponse
		for _, msg := range history {
			if msg.Role != llms.ChatMessageTypeTool {
				continue
			}
			for _, part := range msg.Parts {
				if resp, ok := part.(llms.ToolCallResponse); ok && resp.Name == contextstatus.ToolName {
					require.Nil(t, result, "exactly one tool result for the synthetic call")
					r := resp
					result = &r
				}
			}
		}
		require.NotNil(t, result)
		assert.Contains(t, result.Content, "panicked")
		assert.False(t, exec.firstTracker().Snapshot().WatermarkSet,
			"a panic precedes the acknowledgment, so the watermark stays untouched")
	})
}

func TestChildShadowsParentBinding(t *testing.T) {
	// The parent tracker carries a 0.99 watermark: if the child execution
	// inherited it, a 72% response could never inject.
	parent := contextstatus.New(100000, contextstatus.InjectOff)
	parent.Acknowledge(contextstatus.Snapshot{Utilization: 0.99, UtilizationValid: true})
	callerCtx := contextstatus.Bind(t.Context(), parent)

	llm := &mockLLM{responses: []*llms.ContentResponse{
		pctToolResp(72, weatherCall("w1")),
		pctTextResp(80, "done"),
	}}
	exec := &statusExecutor{}
	history := BuildHistory("sys", "child task", nil)

	_, err := newStatusAgent(llm, exec).Execute(callerCtx, &history)
	require.NoError(t, err)

	assert.Equal(t, 1, totalStatusCalls(history), "the child's fresh tracker has no watermark and must inject")

	statusCalls := exec.callsNamed(contextstatus.ToolName)
	require.Len(t, statusCalls, 1)
	assert.NotSame(t, parent, statusCalls[0].tracker, "the child cannot see or mutate the parent's tracker")

	parentSnap := parent.Snapshot()
	assert.Equal(t, uint64(0), parentSnap.Seq, "the parent was never observed through the child run")
	assert.True(t, parentSnap.WatermarkSet)
	assert.Equal(t, 0.99, parentSnap.Watermark)
}

func TestPerAgentCapacityOption(t *testing.T) {
	t.Run("capacity 200000 yields 40 percent", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{
			pctToolResp(80, weatherCall("w1")),
			pctTextResp(80, "done"),
		}}
		exec := &statusExecutor{}
		history := BuildHistory("sys", "q", nil)

		agent := New(llm, exec, WithContextCapacity(200000))
		_, err := agent.Execute(t.Context(), &history)
		require.NoError(t, err)

		assert.Equal(t, 0, totalStatusCalls(history), "80000 of 200000 is 40 percent: below the threshold")
		weather := exec.callsNamed("get_weather")
		require.Len(t, weather, 1)
		assert.True(t, weather[0].snap.UtilizationValid)
		assert.Equal(t, 0.4, weather[0].snap.Utilization)
		assert.Equal(t, int64(200000), weather[0].snap.Capacity)
	})

	t.Run("capacity 100000 yields 80 percent", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{
			pctToolResp(80, weatherCall("w1")),
			pctTextResp(80, "done"),
		}}
		exec := &statusExecutor{}
		history := BuildHistory("sys", "q", nil)

		agent := New(llm, exec, WithContextCapacity(100000))
		_, err := agent.Execute(t.Context(), &history)
		require.NoError(t, err)

		assert.Equal(t, 1, totalStatusCalls(history), "80000 of 100000 is 80 percent: injection fires")
		weather := exec.callsNamed("get_weather")
		require.Len(t, weather, 1)
		assert.Equal(t, 0.8, weather[0].snap.Utilization)
	})

	t.Run("zero capacity keeps percentage disabled", func(t *testing.T) {
		llm := &mockLLM{responses: []*llms.ContentResponse{
			pctToolResp(80, weatherCall("w1")),
			pctTextResp(80, "done"),
		}}
		exec := &statusExecutor{}
		history := BuildHistory("sys", "q", nil)

		// No capacity option: percentage checking stays off while the
		// token count itself remains reportable.
		agent := New(llm, exec)
		_, err := agent.Execute(t.Context(), &history)
		require.NoError(t, err)

		assert.Equal(t, 0, totalStatusCalls(history))
		weather := exec.callsNamed("get_weather")
		require.Len(t, weather, 1)
		assert.True(t, weather[0].snap.UsedValid, "token counts stay reportable without a percentage")
		assert.False(t, weather[0].snap.UtilizationValid)
		assert.False(t, weather[0].snap.CapacityValid)
	})
}

func TestCompactionPreservesWatermark(t *testing.T) {
	llm := &mockLLM{responses: []*llms.ContentResponse{
		pctToolResp(72, weatherCall("w1")), // inject; acknowledged at 0.72
		pctToolResp(40, weatherCall("w2")), // token drop; far below threshold
		pctToolResp(75, weatherCall("w3")), // must stay silent: watermark 0.72 alive
		pctToolResp(77, weatherCall("w4")), // inject: five points above 0.72
		pctTextResp(80, "done"),
	}}
	exec := &statusExecutor{}

	hookRuns := 0
	hook := func(ctx context.Context, history *[]llms.MessageContent, info map[string]any) error {
		hookRuns++
		// In-memory rebuild through the existing hook: drop the original
		// user message, keep the rest in order.
		for i, msg := range *history {
			if msg.Role == llms.ChatMessageTypeHuman {
				rebuilt := make([]llms.MessageContent, 0, len(*history)-1)
				*history = append(append(rebuilt, (*history)[:i]...), (*history)[i+1:]...)
				break
			}
		}
		return nil
	}

	history := BuildHistory("sys", "compaction run", nil)
	agent := newStatusAgent(llm, exec, WithCompactionHook(hook))
	_, err := agent.Execute(t.Context(), &history)
	require.NoError(t, err)

	require.GreaterOrEqual(t, hookRuns, 1)
	assert.NotEqual(t, "compaction run", textOf(history[1]), "the hook rewrote the history")

	// The watermark survived the rebuild: 75% stayed silent, 77% injected.
	// A reset watermark would have injected at 75% already.
	assert.Equal(t, []int{1, 0, 0, 1, 0}, assistantStatusCounts(history))

	statusCalls := exec.callsNamed(contextstatus.ToolName)
	require.Len(t, statusCalls, 2)
	final := statusCalls[1].tracker.Snapshot()
	assert.True(t, final.WatermarkSet)
	assert.Equal(t, 0.77, final.Watermark, "the second acknowledged report is the last watermark")
}
