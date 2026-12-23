package agent

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// scriptExecutor is a mock ToolExecutor with per-call results, errors,
// panics, delays, and overlap tracking, so tests can prove concurrency
// deterministically rather than by luck.
type scriptExecutor struct {
	mu      sync.Mutex
	results map[string]interface{}
	errs    map[string]error
	panics  map[string]bool
	delays  map[string]time.Duration

	cur  int
	max  int
	seen []string
}

func (m *scriptExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	name := tc.FunctionCall.Name

	m.mu.Lock()
	if m.panics[name] {
		m.mu.Unlock()
		panic("boom-panic")
	}
	m.cur++
	if m.cur > m.max {
		m.max = m.cur
	}
	m.seen = append(m.seen, name)
	delay := m.delays[name]
	m.mu.Unlock()

	if delay > 0 {
		time.Sleep(delay)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.cur--
	if err, ok := m.errs[name]; ok {
		return nil, err
	}
	return m.results[name], nil
}

func (m *scriptExecutor) maxOverlap() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.max
}

// toolResponseTexts returns the Content of each ToolCallResponse in history
// order, failing on unexpected shapes.
func toolResponseTexts(t *testing.T, history []llms.MessageContent) []string {
	t.Helper()
	out := make([]string, 0, len(history))
	for i, mc := range history {
		if mc.Role != llms.ChatMessageTypeTool {
			continue
		}
		require.Lenf(t, mc.Parts, 1, "tool message %d must hold one part", i)
		resp, ok := mc.Parts[0].(llms.ToolCallResponse)
		require.Truef(t, ok, "tool message %d part must be a ToolCallResponse", i)
		out = append(out, resp.Content)
	}
	return out
}

func roundWithCalls(calls ...llms.ToolCall) []*llms.ContentResponse {
	first := &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{ToolCalls: calls}},
	}
	return []*llms.ContentResponse{first, textResponse("done")}
}

func namedCall(id, name string) llms.ToolCall {
	return llms.ToolCall{
		ID:           id,
		FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
	}
}

// TestParallelDispatch_MixedRoundOrderAndConcurrency: matching calls of one
// round run concurrently (first-scheduled is slowest, yet total wall time
// beats the sequential floor and overlap >= 2) and ALL responses are
// appended in exact tool-call order.
func TestParallelDispatch_MixedRoundOrderAndConcurrency(t *testing.T) {
	executor := &scriptExecutor{
		results: map[string]interface{}{
			"websearch_p1":     "p1",
			"delegate_task_p2": "p2",
			"sequential_s1":    "s1",
			"websearch_p3":     "p3",
			"websearch_p4":     "p4",
			"websearch_p5":     "p5",
			"websearch_p6":     "p6",
			"websearch_p7":     "p7",
		},
		delays: map[string]time.Duration{
			"websearch_p1":     80 * time.Millisecond,
			"delegate_task_p2": 80 * time.Millisecond,
			"websearch_p3":     80 * time.Millisecond,
			"websearch_p4":     80 * time.Millisecond,
			"websearch_p5":     80 * time.Millisecond,
			"websearch_p6":     80 * time.Millisecond,
			"websearch_p7":     80 * time.Millisecond,
		},
	}

	llm := &recLLM{
		responses: roundWithCalls(
			namedCall("call-0", "websearch_p1"),
			namedCall("call-1", "delegate_task_p2"),
			namedCall("call-2", "sequential_s1"),
			namedCall("call-3", "websearch_p3"),
			namedCall("call-4", "websearch_p4"),
			namedCall("call-5", "websearch_p5"),
			namedCall("call-6", "websearch_p6"),
			namedCall("call-7", "websearch_p7"),
		),
	}

	agent := New(llm, executor, WithParallelToolSubstrings([]string{"websearch", "delegate_task"}))
	history := BuildHistory("You are helpful.", "run", nil)

	start := time.Now()
	_, err := agent.Execute(t.Context(), &history, nil)
	elapsed := time.Since(start)
	require.NoError(t, err)

	// Responses in exact tool-call order (8 parallel/sequential mixed);
	// string results are JSON-marshaled, hence the quotes.
	contents := toolResponseTexts(t, history)
	require.Len(t, contents, 8)
	assert.Equal(t, []string{"\"p1\"", "\"p2\"", "\"s1\"", "\"p3\"", "\"p4\"", "\"p5\"", "\"p6\"", "\"p7\""}, contents)

	// Concurrency proven: overlap >= 2 and wall time far below the 8*80ms
	// sequential floor (the inline sequential_s1 runs between goroutines).
	assert.GreaterOrEqual(t, executor.maxOverlap(), 2, "matching calls must overlap")
	assert.Less(t, elapsed, 640*time.Millisecond, "parallel round must beat the sequential floor")
}

// TestParallelDispatch_PanicIsolatedToItsSlot: a panicking parallel call
// yields a self-contained error response in its own slot; the other calls of
// the round complete; the run finishes normally.
func TestParallelDispatch_PanicIsolatedToItsSlot(t *testing.T) {
	executor := &scriptExecutor{
		results: map[string]interface{}{
			"websearch_ok": "ok",
			"sequential_s": "s",
		},
		panics: map[string]bool{"websearch_boom": true},
	}

	llm := &recLLM{
		responses: roundWithCalls(
			namedCall("call-0", "websearch_ok"),
			namedCall("call-1", "websearch_boom"),
			namedCall("call-2", "sequential_s"),
		),
	}

	agent := New(llm, executor, WithParallelToolSubstrings([]string{"websearch"}))
	history := BuildHistory("You are helpful.", "run", nil)

	_, err := agent.Execute(t.Context(), &history, nil)
	require.NoError(t, err, "a panicking parallel tool must not fail the run")

	contents := toolResponseTexts(t, history)
	require.Len(t, contents, 3)
	assert.Equal(t, "\"ok\"", contents[0])
	assert.Contains(t, contents[1], "panicked")
	assert.Contains(t, contents[1], "websearch_boom")
	assert.Contains(t, contents[1], "retry")
	assert.NotContains(t, contents[1], "boom-panic", "parallel panic recovery must not expose raw panic values")
	assert.Equal(t, "\"s\"", contents[2])
}

// TestParallelDispatch_NilLoggerRecoverNoPanic: the recover path guards a
// nil logger, so a panic with the default (absent) logger still converts to
// an error response instead of crashing.
func TestParallelDispatch_NilLoggerRecoverNoPanic(t *testing.T) {
	executor := &scriptExecutor{
		results: map[string]interface{}{"websearch_ok": "ok"},
		panics:  map[string]bool{"websearch_boom": true},
	}
	llm := &recLLM{
		responses: roundWithCalls(
			namedCall("call-0", "websearch_boom"),
			namedCall("call-1", "websearch_ok"),
		),
	}

	// No WithLogger option: a.options.Logger is nil.
	agent := New(llm, executor, WithParallelToolSubstrings([]string{"websearch"}))
	history := BuildHistory("You are helpful.", "run", nil)

	_, err := agent.Execute(t.Context(), &history, nil)
	require.NoError(t, err)

	contents := toolResponseTexts(t, history)
	require.Len(t, contents, 2)
	assert.Contains(t, contents[0], "panicked")
	assert.Equal(t, "\"ok\"", contents[1])
}

// TestParallelDispatch_EmptyOptionRunsSequentially: with no substrings
// configured, a mixed round executes strictly in order with zero overlap -
// the pre-change sequential behavior.
func TestParallelDispatch_EmptyOptionRunsSequentially(t *testing.T) {
	executor := &scriptExecutor{
		results: map[string]interface{}{
			"websearch_a":     "a",
			"sequential_s":    "s",
			"delegate_task_b": "b",
		},
		delays: map[string]time.Duration{
			"websearch_a":     30 * time.Millisecond,
			"delegate_task_b": 30 * time.Millisecond,
		},
	}
	llm := &recLLM{
		responses: roundWithCalls(
			namedCall("call-0", "websearch_a"),
			namedCall("call-1", "sequential_s"),
			namedCall("call-2", "delegate_task_b"),
		),
	}

	agent := New(llm, executor) // no WithParallelToolSubstrings
	history := BuildHistory("You are helpful.", "run", nil)

	_, err := agent.Execute(t.Context(), &history, nil)
	require.NoError(t, err)

	contents := toolResponseTexts(t, history)
	require.Len(t, contents, 3)
	assert.Equal(t, []string{"\"a\"", "\"s\"", "\"b\""}, contents)
	assert.LessOrEqual(t, executor.maxOverlap(), 1, "empty option must stay fully sequential")
}

// TestParallelDispatch_MatchesLocalMatcher checks the local case-insensitive
// substring matcher semantics against the option data.
func TestParallelDispatch_MatchesLocalMatcher(t *testing.T) {
	substrings := []string{"delegate_task", "WebSearch"}

	assert.True(t, matchesParallel("delegate_task", substrings))
	assert.True(t, matchesParallel("Delegate_Task", substrings))
	assert.True(t, matchesParallel("my_delegate_task_v2", substrings))
	assert.True(t, matchesParallel("mcp_server_websearch", substrings))
	assert.False(t, matchesParallel("agent", substrings))
	assert.False(t, matchesParallel("sequentialthinking", substrings))
	assert.False(t, matchesParallel("websearch", nil))
}

// Guard against accidental drift of the panic message wording: it must stay
// self-contained and actionable for the LLM.
func TestParallelDispatch_PanicMessageIsActionable(t *testing.T) {
	executor := &scriptExecutor{
		panics: map[string]bool{"websearch_boom": true},
	}
	llm := &recLLM{
		responses: roundWithCalls(namedCall("call-0", "websearch_boom")),
	}

	agent := New(llm, executor, WithParallelToolSubstrings([]string{"websearch"}))
	history := BuildHistory("You are helpful.", "run", nil)

	_, err := agent.Execute(t.Context(), &history, nil)
	require.NoError(t, err)

	contents := toolResponseTexts(t, history)
	require.Len(t, contents, 1)
	assert.True(t,
		strings.Contains(contents[0], "panicked") &&
			strings.Contains(contents[0], "websearch_boom") &&
			strings.Contains(contents[0], "retry"),
		"panic response must name the tool and suggest a recovery path: %s", contents[0])
	assert.NotContains(t, contents[0], "boom-panic", "panic response must not expose raw panic values")
}
