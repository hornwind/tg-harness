package msghandler

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

type overlapTracker struct {
	mu      sync.Mutex
	current int
	maxSeen int
}

func (o *overlapTracker) enter() {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.current++
	if o.current > o.maxSeen {
		o.maxSeen = o.current
	}
}

func (o *overlapTracker) leave() {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.current--
}

func (o *overlapTracker) maxOverlap() int {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.maxSeen
}

// mockToolProcessor implements toolCallProcessor.
type mockToolProcessor struct {
	mu      sync.Mutex
	results map[string]interface{}
	errors  map[string]error
	panics  map[string]bool
	delays  map[string]time.Duration
	tracker *overlapTracker
}

func (m *mockToolProcessor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	name := tc.FunctionCall.Name

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	m.mu.Lock()
	delay := m.delays[name]
	shouldPanic := m.panics[name]
	m.mu.Unlock()

	if shouldPanic {
		panic("boom-panic")
	}

	if m.tracker != nil {
		m.tracker.enter()
		defer m.tracker.leave()
	}
	if delay > 0 {
		time.Sleep(delay)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	if err, ok := m.errors[name]; ok {
		return nil, err
	}
	return m.results[name], nil
}

func makeToolCalls(names ...string) []llms.ToolCall {
	calls := make([]llms.ToolCall, 0, len(names))
	for i, name := range names {
		calls = append(calls, llms.ToolCall{
			ID:   fmt.Sprintf("call-%d", i),
			Type: "function",
			FunctionCall: &llms.FunctionCall{
				Name:      name,
				Arguments: "{}",
			},
		})
	}
	return calls
}

// toolResponseIDs extracts ToolCallResponse IDs from history, in order.
// It fails the test if a message is not a Tool message holding exactly one
// ToolCallResponse part.
func toolResponseIDs(t *testing.T, history []llms.MessageContent) []string {
	t.Helper()
	ids := make([]string, 0, len(history))
	for i, mc := range history {
		require.Equalf(t, llms.ChatMessageTypeTool, mc.Role, "history[%d] must be a Tool message", i)
		require.Lenf(t, mc.Parts, 1, "history[%d] must have exactly one part", i)
		resp, ok := mc.Parts[0].(llms.ToolCallResponse)
		require.Truef(t, ok, "history[%d] part must be a ToolCallResponse, got %T", i, mc.Parts[0])
		ids = append(ids, resp.ToolCallID)
	}
	return ids
}

// toolResponseContent returns the content of the ToolCallResponse with the
// given ToolCallID, failing the test if no such response exists.
func toolResponseContent(t *testing.T, history []llms.MessageContent, id string) string {
	t.Helper()
	for _, mc := range history {
		for _, part := range mc.Parts {
			resp, ok := part.(llms.ToolCallResponse)
			if ok && resp.ToolCallID == id {
				return resp.Content
			}
		}
	}
	require.Failf(t, "tool response not found", "no ToolCallResponse with ToolCallID %s", id)
	return ""
}

func TestIsParallelTool(t *testing.T) {
	testCases := []struct {
		label string
		input string
		want  bool
	}{
		{label: "Agent", input: "Agent", want: true},
		{label: "vision_analyze", input: "vision_analyze", want: true},
		{label: "websearch", input: "websearch", want: true},
		{label: "WebSearchCaseInsensitive", input: "WebSearch", want: true},
		{label: "AgentSubstring", input: "my_agent_tool", want: true},
		{label: "MCPWebsearch", input: "mcp_myserver_websearch", want: true},
		{label: "SequentialThinking", input: "sequentialthinking", want: false},
		{label: "ScheduleReminder", input: "schedule_reminder", want: false},
		{label: "LoadSkill", input: "load_skill", want: false},
		{label: "EmptyName", input: "", want: false},
	}

	for _, tc := range testCases {
		t.Run(tc.label, func(t *testing.T) {
			assert.Equal(t, tc.want, isParallelTool(tc.input))
		})
	}
}

func TestExecuteToolCalls_NilExecutor(t *testing.T) {
	// Zero-value handler: nil toolExecutor, singleton untouched.
	mh := &MessageHandler{}
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeAI, "assistant message"),
	}

	err := mh.executeToolCalls(t.Context(), makeToolCalls("websearch", "Agent"), &history)

	require.NoError(t, err)
	assert.Len(t, history, 1, "history must be unchanged when the executor is nil")
}

func TestExecuteToolCallsWith_EmptySlice(t *testing.T) {
	proc := &mockToolProcessor{}

	for _, calls := range [][]llms.ToolCall{nil, {}} {
		history := []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeAI, "assistant message"),
		}

		err := executeToolCallsWith(t.Context(), proc, calls, &history)

		require.NoError(t, err)
		assert.Len(t, history, 1, "history must be unchanged for empty tool calls")
	}
}

func TestExecuteToolCallsWith_AllSequential_OrderAndContent(t *testing.T) {
	tracker := &overlapTracker{}
	proc := &mockToolProcessor{
		results: map[string]interface{}{
			"sequentialthinking": `{"result":"one"}`,
			"schedule_reminder":  `{"result":"two"}`,
		},
		tracker: tracker,
	}

	var history []llms.MessageContent
	err := executeToolCallsWith(t.Context(), proc, makeToolCalls("sequentialthinking", "schedule_reminder"), &history)
	require.NoError(t, err)

	require.Len(t, history, 2)
	assert.Equal(t, []string{"call-0", "call-1"}, toolResponseIDs(t, history))
	assert.Equal(t, `{"result":"one"}`, toolResponseContent(t, history, "call-0"))
	assert.Equal(t, `{"result":"two"}`, toolResponseContent(t, history, "call-1"))
	assert.LessOrEqual(t, tracker.maxOverlap(), 1, "sequential tool calls must never overlap")

	testCases := []struct {
		name       string
		result     interface{}
		wantExact  string
		wantPrefix string
	}{
		{name: "StringResult", result: `{"kind":"string"}`, wantExact: `{"kind":"string"}`},
		{name: "ByteSliceResult", result: []byte(`{"kind":"bytes"}`), wantExact: `{"kind":"bytes"}`},
		{name: "NilResult", result: nil, wantExact: "{}"},
		{name: "MapResult", result: map[string]string{"key": "value"}, wantExact: `{"key":"value"}`},
		{name: "UnmarshalableResult", result: make(chan int), wantPrefix: "Failed to marshal tool result: "},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			p := &mockToolProcessor{
				results: map[string]interface{}{"sequentialthinking": tc.result},
			}

			var h []llms.MessageContent
			require.NoError(t, executeToolCallsWith(t.Context(), p, makeToolCalls("sequentialthinking"), &h))

			require.Len(t, h, 1)
			assert.Equal(t, []string{"call-0"}, toolResponseIDs(t, h))
			content := toolResponseContent(t, h, "call-0")
			if tc.wantPrefix != "" {
				assert.Truef(t, strings.HasPrefix(content, tc.wantPrefix), "content %q must start with %q", content, tc.wantPrefix)
			} else {
				assert.Equal(t, tc.wantExact, content)
			}
		})
	}
}

func TestExecuteToolCallsWith_AllParallel_SpeedAndOverlap(t *testing.T) {
	tracker := &overlapTracker{}
	proc := &mockToolProcessor{
		results: map[string]interface{}{
			"websearch_a":      `{"result":"a"}`,
			"Agent_b":          `{"result":"b"}`,
			"vision_analyze_c": `{"result":"c"}`,
		},
		delays: map[string]time.Duration{
			"websearch_a":      100 * time.Millisecond,
			"Agent_b":          100 * time.Millisecond,
			"vision_analyze_c": 100 * time.Millisecond,
		},
		tracker: tracker,
	}

	var history []llms.MessageContent
	start := time.Now()
	err := executeToolCallsWith(t.Context(), proc, makeToolCalls("websearch_a", "Agent_b", "vision_analyze_c"), &history)
	elapsed := time.Since(start)
	require.NoError(t, err)

	require.Len(t, history, 3)
	assert.Equal(t, []string{"call-0", "call-1", "call-2"}, toolResponseIDs(t, history))
	assert.Equal(t, `{"result":"a"}`, toolResponseContent(t, history, "call-0"))
	assert.Equal(t, `{"result":"b"}`, toolResponseContent(t, history, "call-1"))
	assert.Equal(t, `{"result":"c"}`, toolResponseContent(t, history, "call-2"))
	assert.GreaterOrEqual(t, tracker.maxOverlap(), 2, "parallel tool calls must overlap")
	assert.Less(t, elapsed, 200*time.Millisecond, "parallel execution must beat the 300ms sequential floor")
}

func TestExecuteToolCallsWith_MixedInterleaving(t *testing.T) {
	tracker := &overlapTracker{}
	proc := &mockToolProcessor{
		results: map[string]interface{}{
			"websearch_p1":          `{"result":"p1"}`,
			"sequentialthinking_s1": `{"result":"s1"}`,
			"Agent_p2":              `{"result":"p2"}`,
			"vision_analyze_p3":     `{"result":"p3"}`,
		},
		delays: map[string]time.Duration{
			"websearch_p1":      80 * time.Millisecond,
			"Agent_p2":          80 * time.Millisecond,
			"vision_analyze_p3": 80 * time.Millisecond,
		},
		tracker: tracker,
	}

	var history []llms.MessageContent
	start := time.Now()
	err := executeToolCallsWith(
		t.Context(),
		proc,
		makeToolCalls("websearch_p1", "sequentialthinking_s1", "Agent_p2", "vision_analyze_p3"),
		&history,
	)
	elapsed := time.Since(start)
	require.NoError(t, err)

	require.Len(t, history, 4)
	assert.Equal(t, []string{"call-0", "call-1", "call-2", "call-3"}, toolResponseIDs(t, history))
	assert.Equal(t, `{"result":"p1"}`, toolResponseContent(t, history, "call-0"))
	assert.Equal(t, `{"result":"s1"}`, toolResponseContent(t, history, "call-1"))
	assert.Equal(t, `{"result":"p2"}`, toolResponseContent(t, history, "call-2"))
	assert.Equal(t, `{"result":"p3"}`, toolResponseContent(t, history, "call-3"))
	assert.GreaterOrEqual(t, tracker.maxOverlap(), 2, "parallel calls must overlap around the inline sequential call")
	assert.Less(t, elapsed, 240*time.Millisecond, "mixed execution must beat the 240ms sequential floor")
}

func TestExecuteToolCallsWith_ParallelErrorIsolation(t *testing.T) {
	proc := &mockToolProcessor{
		results: map[string]interface{}{
			"websearch_a":      `{"result":"a"}`,
			"vision_analyze_c": `{"result":"c"}`,
		},
		errors: map[string]error{
			"Agent_b": fmt.Errorf("boom"),
		},
	}

	var history []llms.MessageContent
	err := executeToolCallsWith(t.Context(), proc, makeToolCalls("websearch_a", "Agent_b", "vision_analyze_c"), &history)
	require.NoError(t, err)

	require.Len(t, history, 3)
	assert.Equal(t, []string{"call-0", "call-1", "call-2"}, toolResponseIDs(t, history))
	assert.Equal(t, `{"result":"a"}`, toolResponseContent(t, history, "call-0"))
	assert.Equal(t, "boom", toolResponseContent(t, history, "call-1"))
	assert.Equal(t, `{"result":"c"}`, toolResponseContent(t, history, "call-2"))
}

func TestExecuteToolCallsWith_ParallelPanicIsolation(t *testing.T) {
	proc := &mockToolProcessor{
		results: map[string]interface{}{
			"websearch_a":      `{"result":"a"}`,
			"vision_analyze_c": `{"result":"c"}`,
		},
		panics: map[string]bool{
			"Agent_b": true,
		},
	}

	var history []llms.MessageContent
	err := executeToolCallsWith(t.Context(), proc, makeToolCalls("websearch_a", "Agent_b", "vision_analyze_c"), &history)
	require.NoError(t, err)

	require.Len(t, history, 3)
	assert.Equal(t, []string{"call-0", "call-1", "call-2"}, toolResponseIDs(t, history))
	assert.Equal(t, `{"result":"a"}`, toolResponseContent(t, history, "call-0"))

	// The panicked call must yield exactly one self-contained error response
	// in its own slot, naming the tool and the panic value.
	panicContent := toolResponseContent(t, history, "call-1")
	assert.Contains(t, panicContent, "panicked")
	assert.Contains(t, panicContent, "boom-panic")
	assert.Contains(t, panicContent, "Agent_b")

	assert.Equal(t, `{"result":"c"}`, toolResponseContent(t, history, "call-2"))
}

func TestExecuteToolCallsWith_ContextCanceled(t *testing.T) {
	proc := &mockToolProcessor{
		results: map[string]interface{}{
			"websearch_a":          `{"result":"a"}`,
			"Agent_b":              `{"result":"b"}`,
			"sequentialthinking_c": `{"result":"c"}`,
		},
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	var history []llms.MessageContent
	err := executeToolCallsWith(ctx, proc, makeToolCalls("websearch_a", "Agent_b", "sequentialthinking_c"), &history)
	require.NoError(t, err)

	require.Len(t, history, 3)
	assert.Equal(t, []string{"call-0", "call-1", "call-2"}, toolResponseIDs(t, history))
	for _, id := range []string{"call-0", "call-1", "call-2"} {
		assert.Equal(t, context.Canceled.Error(), toolResponseContent(t, history, id),
			"every canceled call must still get exactly one error response")
	}
}

func TestExecuteToolCallsWith_SingleParallelCall(t *testing.T) {
	proc := &mockToolProcessor{
		results: map[string]interface{}{
			"websearch": `{"result":"solo"}`,
		},
	}

	var history []llms.MessageContent
	err := executeToolCallsWith(t.Context(), proc, makeToolCalls("websearch"), &history)
	require.NoError(t, err)

	require.Len(t, history, 1)
	assert.Equal(t, []string{"call-0"}, toolResponseIDs(t, history))
	assert.Equal(t, `{"result":"solo"}`, toolResponseContent(t, history, "call-0"))
}
