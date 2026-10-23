package orchestrator

import (
	"context"
	"regexp"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
)

// newTestSession builds a minimal session for exercising map and
// semaphore mechanics.
func newTestSession(t *testing.T, chatID int64) *Session {
	t.Helper()
	_, cancel := context.WithCancel(t.Context())
	return &Session{
		Key:       newSessionKey(chatID),
		ChatID:    chatID,
		cancel:    cancel,
		StartedAt: time.Now(),
	}
}

// TestSemaphore_DeclineAndActiveKey: with a session holding chat X's
// semaphore, a second acquire fails and the active session's key is
// retrievable for the decline message.
func TestSemaphore_DeclineAndActiveKey(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	const chatID int64 = 42
	s := newTestSession(t, chatID)

	entry, ok := tool.tryAcquire(chatID)
	require.True(t, ok, "first acquire must succeed")
	tool.put(s)

	_, ok = tool.tryAcquire(chatID)
	assert.False(t, ok, "second acquire while a session is active must fail")

	active, found := tool.get(chatID)
	require.True(t, found)
	assert.Equal(t, s.Key, active.Key, "the active session key must be retrievable for the decline message")

	tool.release(chatID, entry)
	tool.remove(chatID)
}

// TestSemaphore_ReleaseThenReacquire: after release, an immediate
// re-acquire succeeds.
func TestSemaphore_ReleaseThenReacquire(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	const chatID int64 = 7
	entry, ok := tool.tryAcquire(chatID)
	require.True(t, ok)

	tool.release(chatID, entry)

	entry2, ok := tool.tryAcquire(chatID)
	require.True(t, ok, "re-acquire after release must succeed")
	assert.Same(t, entry, entry2, "the same chat reuses its semaphore entry")
	tool.release(chatID, entry2)
}

// TestSweeper_ReapIdleOld: an idle entry older than the cleanup age is
// reclaimed; a HELD entry of the same age is skipped (an active session
// holds its channel, so the sweeper's acquire test fails); a fresh idle
// entry is kept. Entries are backdated so the test never sleeps.
func TestSweeper_ReapIdleOld(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	const (
		oldIdle int64 = 101
		oldHeld int64 = 102
		fresh   int64 = 103
	)

	tool.getSemaphore(oldIdle)
	heldEntry := tool.getSemaphore(oldHeld)
	tool.getSemaphore(fresh)

	// Age two entries past the threshold.
	backdate := func(chatID int64) {
		if e, ok := tool.semaphores.Load(chatID); ok {
			e.(*semaphoreEntry).createdAt = time.Now().Add(-2 * time.Hour)
		}
	}
	backdate(oldIdle)
	backdate(oldHeld)

	// Hold the second entry like an active session would.
	heldEntry.ch <- struct{}{}

	tool.doCleanup()

	_, reaped := tool.semaphores.Load(oldIdle)
	assert.False(t, reaped, "old idle entry must be reaped")

	_, kept := tool.semaphores.Load(oldHeld)
	assert.True(t, kept, "old but HELD entry must be skipped")

	_, freshKept := tool.semaphores.Load(fresh)
	assert.True(t, freshKept, "fresh idle entry must be kept")

	// The held semaphore still carries exactly our one token: receivable
	// once, empty after. A sweeper that had (wrongly) acquired and released
	// it would leave the same single token but delete the map entry - the
	// kept assertion above rules that out.
	select {
	case <-heldEntry.ch:
	default:
		t.Fatal("the held token must still be present after the sweep")
	}
	select {
	case <-heldEntry.ch:
		t.Fatal("the channel must be empty after draining the single token")
	default:
	}
}

// TestNewSessionContext: no deadline, cancel works, and the synthetic
// request ID resolves back to the chat ID through requeststate.
func TestNewSessionContext(t *testing.T) {
	const chatID int64 = 4242

	ctx, cancel := newSessionContext(chatID)
	defer cancel()

	_, hasDeadline := ctx.Deadline()
	assert.False(t, hasDeadline, "session context must be deadline-free")

	got, ok := requeststate.GetChatIDFromContext(ctx)
	require.True(t, ok, "chat ID must resolve from the synthetic request ID")
	assert.Equal(t, chatID, got)

	requestID, ok := requeststate.GetRequestIDFromContext(ctx)
	require.True(t, ok)
	assert.NotEmpty(t, requestID)

	cancel()
	select {
	case <-ctx.Done():
	case <-time.After(time.Second):
		t.Fatal("cancel must close the session context")
	}
	assert.ErrorIs(t, ctx.Err(), context.Canceled)
}

// TestSessionKeyFormat: keys match orch_<chatID>_<unixNano> and stay unique
// across rapid successive builds.
func TestSessionKeyFormat(t *testing.T) {
	pattern := regexp.MustCompile(`^orch_\d+_\d+$`)

	const chatID int64 = 99
	seen := make(map[string]struct{}, 100)
	for range 100 {
		key := newSessionKey(chatID)
		assert.Regexp(t, pattern, key)
		_, dup := seen[key]
		assert.False(t, dup, "session keys must be unique across rapid builds: %s", key)
		seen[key] = struct{}{}
	}
}

// TestStop_CancelsInFlightAndStopsSweeper: Stop cancels every in-flight
// session (observed on the session contexts) and returns after the sweeper
// goroutine exits.
func TestStop_CancelsInFlightAndStopsSweeper(t *testing.T) {
	tool := NewTool(nil)

	// Register two in-flight sessions with real session contexts so cancel
	// is observable.
	const (
		chatA int64 = 1
		chatB int64 = 2
	)
	ctxA, cancelA := newSessionContext(chatA)
	ctxB, cancelB := newSessionContext(chatB)
	tool.put(&Session{Key: newSessionKey(chatA), ChatID: chatA, cancel: cancelA, StartedAt: time.Now()})
	tool.put(&Session{Key: newSessionKey(chatB), ChatID: chatB, cancel: cancelB, StartedAt: time.Now()})

	done := make(chan struct{})
	var once sync.Once
	observe := func(ctx context.Context) {
		select {
		case <-ctx.Done():
			once.Do(func() { close(done) })
		case <-time.After(2 * time.Second):
		}
	}
	go observe(ctxA)
	go observe(ctxB)

	tool.Stop()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Stop must cancel in-flight session contexts")
	}
	assert.ErrorIs(t, ctxA.Err(), context.Canceled)
	assert.ErrorIs(t, ctxB.Err(), context.Canceled)

	if _, still := tool.get(chatA); still {
		t.Fatal("in-flight map must be emptied by Stop")
	}
}

// --- metrics assertion helpers (shared across this package's test files) ----

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, tool, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, tool, result))
}

// sessionTupleValue returns the current orchestrator_sessions_total value
// for one exact (chat_id, outcome) tuple.
func sessionTupleValue(chatID, outcome string) float64 {
	return testutil.ToFloat64(metrics.OrchestratorSessionsTotal.WithLabelValues(chatID, outcome))
}

// sumToolCalls sums every tool_calls_total sample whose tool label equals
// the given name, across all chat_id and result values. Filtering to the
// tool under test is required: async session goroutines may concurrently
// increment other tools' series.
func sumToolCalls(t *testing.T, tool string) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" && lp.GetValue() == tool {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// sumOrchestratorSessions sums every orchestrator_sessions_total sample
// across all chat_id and outcome label tuples.
func sumOrchestratorSessions(t *testing.T) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "orchestrator_sessions_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			sum += m.GetCounter().GetValue()
		}
	}
	return sum
}

// TestAgentTool_MetricIncrements drives the agent Call's exits and asserts
// each invocation increments metrics.ToolCallsTotal exactly once with the
// exact expected label tuple. Every subtest uses before/after deltas because
// all subtests share the process-global registry; the per-tool whole-vector
// sum guards against double counting.
func TestAgentTool_MetricIncrements(t *testing.T) {
	t.Run("session start acks started", func(t *testing.T) {
		const chatID int64 = 221
		llm := &runLLM{responses: []*llms.ContentResponse{finalAnswer("matrix done")}}
		h := newRunHarness(t, chatID, llm, nil)

		beforeTuple := tupleValue("221", "agent", "started")
		beforeAll := sumToolCalls(t, "agent")

		ack, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)

		require.NoError(t, err)
		assert.Contains(t, ack, "orch_")
		assert.Equal(t, beforeTuple+1, tupleValue("221", "agent", "started"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "agent"), "exactly one increment per invocation")
		waitEnvelopes(t, h.rec, 1)
	})

	t.Run("second concurrent start declines", func(t *testing.T) {
		const chatID int64 = 222
		h := newRunHarness(t, chatID, &runLLM{block: true}, nil)

		_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "long work"}`)
		require.NoError(t, err)

		active, found := h.tool.get(chatID)
		require.True(t, found)

		beforeTuple := tupleValue("222", "agent", "declined")
		beforeAll := sumToolCalls(t, "agent")

		decline, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "more work"}`)

		require.NoError(t, err)
		assert.Contains(t, decline, active.Key)
		assert.Equal(t, beforeTuple+1, tupleValue("222", "agent", "declined"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "agent"), "exactly one increment per invocation")

		active.cancel()
		waitEnvelopes(t, h.rec, 1)
	})

	t.Run("malformed JSON", func(t *testing.T) {
		h := newRunHarness(t, 223, &runLLM{}, nil)

		beforeTuple := tupleValue("223", "agent", "error")
		beforeAll := sumToolCalls(t, "agent")

		_, err := h.tool.Call(controlCtx(t, 223), "not json")

		require.Error(t, err)
		assert.Contains(t, err.Error(), "not valid JSON")
		assert.Equal(t, beforeTuple+1, tupleValue("223", "agent", "error"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "agent"), "exactly one increment per invocation")
	})
}
