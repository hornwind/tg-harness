package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// mockModel is a scripted llms.Model for the cleanup pass.
type mockModel struct {
	cleanupText string
	err         error
	calls       int
	lastMsgs    []llms.MessageContent
	lastOpts    []llms.CallOption
}

func (m *mockModel) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.calls++
	m.lastMsgs = messages
	m.lastOpts = options
	if m.err != nil {
		return nil, m.err
	}
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: m.cleanupText}},
	}, nil
}

func (m *mockModel) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", nil
	}
	return resp.Choices[0].Content, nil
}

// materializeOpts applies an option set to a fresh holder so opaque
// CallOption functions become comparable fields.
func materializeOpts(opts []llms.CallOption) *llms.CallOptions {
	holder := &llms.CallOptions{}
	for _, opt := range opts {
		opt(holder)
	}
	return holder
}

// ---- history builders ----

func sys(text string) llms.MessageContent {
	return llms.TextParts(llms.ChatMessageTypeSystem, text)
}

func human(text string) llms.MessageContent {
	return llms.TextParts(llms.ChatMessageTypeHuman, text)
}

func aiToolCalls(id string, names ...string) llms.MessageContent {
	msg := llms.MessageContent{Role: llms.ChatMessageTypeAI}
	for i, name := range names {
		msg.Parts = append(msg.Parts, llms.ToolCall{
			ID:           fmt.Sprintf("%s-%d", id, i),
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: `{"k":"v"}`},
		})
	}
	return msg
}

func toolResp(id, name, content string) llms.MessageContent {
	return llms.MessageContent{
		Role: llms.ChatMessageTypeTool,
		Parts: []llms.ContentPart{llms.ToolCallResponse{
			ToolCallID: id,
			Name:       name,
			Content:    content,
		}},
	}
}

// testConfig returns a compaction config with tiny thresholds so tests stay
// fast; the archive dir is always a temp dir.
func testConfig(t *testing.T) config.CompactionConfig {
	t.Helper()
	return config.CompactionConfig{
		Enabled:             true,
		TriggerRatio:        0.75,
		CharFallbackCeiling: 200,
		CompactRatio:        0.5,
		ArchiveDir:          t.TempDir(),
		CleanupPrompt:       "",
		LeafEnabled:         false,
	}
}

// prefixHistory builds [sys, sys, human] + n simple unpinned pairs
// (assistant text + human text), each message over a size floor so the
// character fallback fires when needed.
func prefixHistory(n int, textLen int) []llms.MessageContent {
	h := []llms.MessageContent{sys("SYSTEM-ONE"), sys("SYSTEM-TWO"), human("TASK-MESSAGE")}
	body := strings.Repeat("x", textLen)
	for i := range n {
		h = append(h,
			llms.TextParts(llms.ChatMessageTypeAI, fmt.Sprintf("a%d %s", i, body)),
			human(fmt.Sprintf("h%d %s", i, body)),
		)
	}
	return h
}

// findArchive returns the single archive file written under dir.
func findArchive(t *testing.T, dir string) string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, entries, 1, "expected exactly one archive file")
	return filepath.Join(dir, entries[0].Name())
}

// ---- tests ----

// TestTrigger_TokenRatioBoundary: exactly at TriggerRatio it fires; one
// token below it does not.
func TestTrigger_TokenRatioBoundary(t *testing.T) {
	ctx := t.Context()

	// At exactly 750/1000 = 0.75: fires.
	cfg := testConfig(t)
	cfg.CharFallbackCeiling = 1 << 30 // keep the char signal out
	c := New(cfg, &mockModel{}, 1000, "orch_1_1", 1, nil, llms.ThinkingModeXHigh)
	history := prefixHistory(10, 50)
	require.NoError(t, c.Hook()(ctx, &history, map[string]any{"TotalTokens": 750}))
	archive := findArchive(t, cfg.ArchiveDir)
	assert.True(t, strings.HasPrefix(filepath.Base(archive), "orch_1_1_"), "archive must exist and carry the identity prefix")

	// One token below: does not fire.
	cfg2 := testConfig(t)
	cfg2.CharFallbackCeiling = 1 << 30
	c2 := New(cfg2, &mockModel{}, 1000, "orch_2_1", 1, nil, llms.ThinkingModeXHigh)
	history2 := prefixHistory(10, 50)
	require.NoError(t, c2.Hook()(ctx, &history2, map[string]any{"TotalTokens": 749}))
	entries, err := os.ReadDir(cfg2.ArchiveDir)
	require.NoError(t, err)
	assert.Empty(t, entries, "below the trigger no archive may be written")
}

// TestTrigger_TokenUnavailableFallsBackToChars: 0, missing, wrong-typed, or
// a zero context length all disable the token signal; the char ceiling
// decides.
func TestTrigger_TokenUnavailableFallsBackToChars(t *testing.T) {
	ctx := t.Context()

	cases := []struct {
		name    string
		genInfo map[string]any
		ctxLen  int
	}{
		{name: "zero tokens", genInfo: map[string]any{"TotalTokens": 0}, ctxLen: 1000},
		{name: "missing key", genInfo: map[string]any{"Something": 900}, ctxLen: 1000},
		{name: "wrong type", genInfo: map[string]any{"TotalTokens": []int{1}}, ctxLen: 1000},
		{name: "zero context length", genInfo: map[string]any{"TotalTokens": 900}, ctxLen: 0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// Over the (tiny) char ceiling: compacts via chars.
			cfg := testConfig(t)
			c := New(cfg, &mockModel{}, tc.ctxLen, "orch_f_1", 1, nil, llms.ThinkingModeXHigh)
			history := prefixHistory(10, 100)
			require.NoError(t, c.Hook()(ctx, &history, tc.genInfo))
			_ = findArchive(t, cfg.ArchiveDir) // asserts one archive exists

			// Under the char ceiling: no compaction.
			cfg2 := testConfig(t)
			cfg2.CharFallbackCeiling = 1 << 30
			c2 := New(cfg2, &mockModel{}, tc.ctxLen, "orch_f_2", 2, nil, llms.ThinkingModeXHigh)
			history2 := prefixHistory(2, 10)
			require.NoError(t, c2.Hook()(ctx, &history2, tc.genInfo))
			entries, err := os.ReadDir(cfg2.ArchiveDir)
			require.NoError(t, err)
			assert.Empty(t, entries)
		})
	}
}

// TestSplit_PinnedPrefixAndHeadRatio: the pinned prefix (system run + first
// human) is never archived; the head is half of the unpinned messages by
// count; the rebuilt history is prefix + one system + tail.
func TestSplit_PinnedPrefixAndHeadRatio(t *testing.T) {
	ctx := t.Context()
	cfg := testConfig(t)
	model := &mockModel{cleanupText: "CLEANED-UP"}
	c := New(cfg, model, 1000, "orch_s_1", 7, nil, llms.ThinkingModeXHigh)

	history := prefixHistory(10, 100) // 3 pinned + 20 unpinned
	require.NoError(t, c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900}))

	// Head = 10 of 20 unpinned; rebuilt = 3 prefix + 1 system + 10 tail.
	require.Len(t, history, 14)
	assert.Equal(t, llms.ChatMessageTypeSystem, history[0].Role)
	assert.Equal(t, llms.ChatMessageTypeSystem, history[1].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, history[2].Role)
	assert.Equal(t, "TASK-MESSAGE", history[2].Parts[0].(llms.TextContent).Text)
	assert.Equal(t, llms.ChatMessageTypeSystem, history[3].Role)
	assert.Contains(t, history[3].Parts[0].(llms.TextContent).Text, "CLEANED-UP")
	assert.Equal(t, llms.ChatMessageTypeAI, history[4].Role)

	// Archive holds exactly the head (10 messages), none of the prefix.
	data, err := os.ReadFile(findArchive(t, cfg.ArchiveDir))
	require.NoError(t, err)
	archive := string(data)
	assert.NotContains(t, archive, "SYSTEM-ONE")
	assert.NotContains(t, archive, "TASK-MESSAGE")
	assert.Contains(t, archive, "a0 ")
	assert.Contains(t, archive, "h4 ")
}

// TestTailTrim_ParallelGroupIntact: a cut landing inside a run of tool
// responses (one assistant multi-call turn) trims the WHOLE leading run;
// the rebuilt tail starts at a non-tool message.
func TestTailTrim_ParallelGroupIntact(t *testing.T) {
	ctx := t.Context()
	cfg := testConfig(t)
	// unpinned = 6 filler + 1 AI multi-call + 3 tool responses + 2 final =
	// 12; with ratio 0.6, headCount = int(12*0.6) = 7, so the head ends
	// AFTER the AI message and the cut lands INSIDE the tool-response run.
	cfg.CompactRatio = 0.6
	model := &mockModel{cleanupText: "CLEANED"}
	c := New(cfg, model, 1000, "orch_t_1", 7, nil, llms.ThinkingModeXHigh)

	history := []llms.MessageContent{sys("S"), human("TASK")}
	for i := range 6 {
		history = append(history, human(fmt.Sprintf("filler-%d", i)))
	}
	history = append(history, aiToolCalls("grp", "t1", "t2", "t3"))
	history = append(history,
		toolResp("grp-0", "t1", "r1"),
		toolResp("grp-1", "t2", "r2"),
		toolResp("grp-2", "t3", "r3"),
		human("final-a"),
		llms.TextParts(llms.ChatMessageTypeAI, "final-b"),
	)

	require.NoError(t, c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900}))

	// Pinned prefix(2) + compaction system + trimmed tail.
	require.Len(t, history, 5)
	assert.Equal(t, llms.ChatMessageTypeSystem, history[2].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, history[3].Role, "tail must not start with an orphaned tool response")
	assert.Equal(t, "final-a", history[3].Parts[0].(llms.TextContent).Text)
	assert.Equal(t, llms.ChatMessageTypeAI, history[4].Role)
}

// TestArchiveWriteFailure_HistoryUntouched: a failed archive write leaves
// the history byte-identical, logs a warning, and only after a second
// consecutive failure does the storm sentinel fire.
func TestArchiveWriteFailure_HistoryUntouched(t *testing.T) {
	ctx := t.Context()
	cfg := testConfig(t)
	c := New(cfg, &mockModel{}, 1000, "orch_w_1", 7, nil, llms.ThinkingModeXHigh)
	c.writeFile = func(path string, data []byte) error {
		return errors.New("disk on fire")
	}

	history := prefixHistory(10, 100)
	before := append([]llms.MessageContent(nil), history...)

	err := c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900})
	require.NoError(t, err, "first write failure must fail open")
	assert.Equal(t, before, history, "history must be untouched when the archive write fails")
	assert.Equal(t, 1, c.ineffective)

	err = c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900})
	require.Error(t, err)
	assert.ErrorIs(t, err, lightweight.ErrCompactionStorm)
	assert.Equal(t, before, history, "history must still be untouched")
}

// TestCleanupFailOpen: cleanup error and empty output both degrade to a
// reminder-only system message; the archive file is still written.
func TestCleanupFailOpen(t *testing.T) {
	for _, tc := range []struct {
		name  string
		model *mockModel
	}{
		{name: "cleanup error", model: &mockModel{err: errors.New("backend down")}},
		{name: "empty cleanup output", model: &mockModel{cleanupText: "   "}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			cfg := testConfig(t)
			c := New(cfg, tc.model, 1000, "orch_c_1", 7, nil, llms.ThinkingModeXHigh)

			history := prefixHistory(10, 100)
			require.NoError(t, c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900}))

			// Archive remains the source of truth.
			path := findArchive(t, cfg.ArchiveDir)

			// Reminder-only message: path + read-back instruction.
			msg := history[3]
			require.Equal(t, llms.ChatMessageTypeSystem, msg.Role)
			text := msg.Parts[0].(llms.TextContent).Text
			abs, err := filepath.Abs(path)
			require.NoError(t, err)
			assert.Contains(t, text, abs)
			assert.Contains(t, text, "read")
			assert.NotContains(t, text, "CLEANED")
		})
	}
}

// TestCleanupCallIsBare: the cleanup pass carries no tools and no thinking
// budget - exactly two messages and exactly one call option, the
// construction-supplied thinking mode.
func TestCleanupCallIsBare(t *testing.T) {
	ctx := t.Context()
	cfg := testConfig(t)
	model := &mockModel{cleanupText: "CLEANED"}
	c := New(cfg, model, 1000, "orch_b_1", 7, nil, llms.ThinkingModeLow)

	history := prefixHistory(10, 100)
	require.NoError(t, c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900}))

	require.Equal(t, 1, model.calls)
	require.Len(t, model.lastMsgs, 2)
	assert.Equal(t, llms.ChatMessageTypeSystem, model.lastMsgs[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, model.lastMsgs[1].Role)
	require.Len(t, model.lastOpts, 1, "cleanup call must pass exactly one call option (the thinking mode)")
	think := llms.GetThinkingConfig(materializeOpts(model.lastOpts))
	require.NotNil(t, think)
	assert.Equal(t, llms.ThinkingModeLow, think.Mode)
	assert.Empty(t, materializeOpts(model.lastOpts).Tools, "cleanup call must carry no tools")
}

// TestCleanup_UsesConstructionSuppliedThinkingMode drives the compactor to
// its cleanup call and asserts the mode option equals the value handed to
// New, proving the mode is construction-supplied rather than a constant.
func TestCleanup_UsesConstructionSuppliedThinkingMode(t *testing.T) {
	ctx := t.Context()
	cfg := testConfig(t)
	model := &mockModel{cleanupText: "CLEANED"}
	c := New(cfg, model, 1000, "orch_m_1", 7, nil, llms.ThinkingModeMedium)

	history := prefixHistory(10, 100)
	require.NoError(t, c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900}))

	require.Equal(t, 1, model.calls)
	think := llms.GetThinkingConfig(materializeOpts(model.lastOpts))
	require.NotNil(t, think, "cleanup call must carry a thinking config")
	assert.Equal(t, llms.ThinkingModeMedium, think.Mode)
}

// TestStormGuard_TriggerStillFires: a rebuild that leaves the session over
// the trigger counts as ineffective; two consecutive such attempts abort
// with the sentinel.
func TestStormGuard_TriggerStillFires(t *testing.T) {
	ctx := t.Context()
	cfg := testConfig(t)
	// Char ceiling 1: any non-empty history fires, and compaction can never
	// get below it - every rebuild is ineffective by evaluation.
	cfg.CharFallbackCeiling = 1
	model := &mockModel{cleanupText: "CLEANED"}
	c := New(cfg, model, 0, "orch_g_1", 7, nil, llms.ThinkingModeXHigh)

	history := prefixHistory(10, 100)

	// 1st: fresh attempt, archive + rebuild succeed mechanically.
	require.NoError(t, c.Hook()(ctx, &history, nil))
	assert.True(t, c.pendingEval)
	// 2nd: trigger still fires -> previous attempt ineffective (1), then a
	// new attempt.
	require.NoError(t, c.Hook()(ctx, &history, nil))
	assert.Equal(t, 1, c.ineffective)
	// 3rd: second consecutive ineffective evaluation -> storm sentinel.
	err := c.Hook()(ctx, &history, nil)
	require.Error(t, err)
	assert.ErrorIs(t, err, lightweight.ErrCompactionStorm)
}

// TestStormGuard_ResetByEffectiveCompaction: an ineffective streak is reset
// when a rebuild is confirmed effective (next check below the trigger).
func TestStormGuard_ResetByEffectiveCompaction(t *testing.T) {
	ctx := t.Context()
	cfg := testConfig(t)
	cfg.CharFallbackCeiling = 1 // first phase: always fires
	model := &mockModel{cleanupText: "CLEANED"}
	c := New(cfg, model, 0, "orch_r_1", 7, nil, llms.ThinkingModeXHigh)

	history := prefixHistory(10, 100)

	// Attempt 1 (effective mechanically, pending evaluation).
	require.NoError(t, c.Hook()(ctx, &history, nil))
	// Attempt 2: still fires -> ineffective=1, attempt again.
	require.NoError(t, c.Hook()(ctx, &history, nil))
	require.Equal(t, 1, c.ineffective)

	// Simulate the session dropping under the ceiling: raise it far above
	// the rebuilt size so the next check does not fire.
	c.cfg.CharFallbackCeiling = 1 << 30
	require.NoError(t, c.Hook()(ctx, &history, nil))
	assert.Equal(t, 0, c.ineffective, "confirmed-effective compaction must reset the streak")
	assert.False(t, c.pendingEval)
}

// TestArchive_MarkdownAndFilename: the archive renders text, tool calls
// (name + arguments), and tool responses (name + content) under per-message
// headings with ordinal and role; sequence numbers are zero-padded and
// increase.
func TestArchive_MarkdownAndFilename(t *testing.T) {
	ctx := t.Context()
	cfg := testConfig(t)
	model := &mockModel{cleanupText: "CLEANED"}
	c := New(cfg, model, 1000, "orch/mki..", 7, nil, llms.ThinkingModeXHigh) // hostile identity on purpose

	history := prefixHistory(10, 100)
	require.NoError(t, c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900}))

	path := findArchive(t, cfg.ArchiveDir)
	assert.Equal(t, "orch_mki___001.md", filepath.Base(path), "identity sanitized, sequence zero-padded")

	data, err := os.ReadFile(path)
	require.NoError(t, err)
	archive := string(data)
	assert.Contains(t, archive, "[0] assistant")
	assert.Contains(t, archive, "a0 ")

	// Second compaction increments the sequence number.
	require.NoError(t, c.Hook()(ctx, &history, map[string]any{"TotalTokens": 900}))
	entries, err := os.ReadDir(cfg.ArchiveDir)
	require.NoError(t, err)
	require.Len(t, entries, 2)
	names := []string{entries[0].Name(), entries[1].Name()}
	assert.Contains(t, names, "orch_mki___001.md")
	assert.Contains(t, names, "orch_mki___002.md")
}

// TestArchive_RendersToolProtocol: tool calls render with name and
// arguments; tool responses with name and content; roles are named per
// message heading.
func TestArchive_RendersToolProtocol(t *testing.T) {
	messages := []llms.MessageContent{
		sys("S"),
		human("do it"),
		aiToolCalls("c1", "get_weather"),
		toolResp("c1-0", "get_weather", `{"temp":21}`),
	}
	out := renderTranscript(messages)

	assert.Contains(t, out, "[0] system")
	assert.Contains(t, out, "[1] human")
	assert.Contains(t, out, "[2] assistant")
	assert.Contains(t, out, "tool call get_weather({\"k\":\"v\"})")
	assert.Contains(t, out, "[3] tool")
	assert.Contains(t, out, "tool response get_weather: {\"temp\":21}")
}

// TestNoInternalImports fails if any file of this package imports an
// internal/ path: structural independence from the internal tree is a
// hard requirement of the package.
func TestNoInternalImports(t *testing.T) {
	entries, err := os.ReadDir(".")
	require.NoError(t, err)
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		data, err := os.ReadFile(e.Name())
		require.NoError(t, err)
		assert.NotContains(t, string(data), "tg-harness/internal/",
			"%s must not import internal packages", e.Name())
	}
}

// ---- combined end-to-end: parallel dispatch + compaction hook in one
// lightweight-agent run ----

// scriptModel plays both roles in one run: the session LLM (scripted
// responses) and, because the cleanup pass shares the same llms.Model in
// the Compactor, it returns the cleanup text once the script is exhausted.
type scriptModel struct {
	responses []*llms.ContentResponse
	calls     int
	seen      [][]llms.MessageContent
}

func (m *scriptModel) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.calls++
	m.seen = append(m.seen, messages)
	if m.calls <= len(m.responses) {
		return m.responses[m.calls-1], nil
	}
	// Every later call is the sessioncompact cleanup pass.
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: "CLEANED"}},
	}, nil
}

func (m *scriptModel) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", nil
	}
	return resp.Choices[0].Content, nil
}

// execAgent implements the lightweight ToolExecutor for the parallel round.
type execAgent struct {
	results map[string]string
}

func (e *execAgent) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	return e.results[tc.FunctionCall.Name], nil
}

// TestEndToEnd_ParallelBatchThenCompaction runs one lightweight-agent
// Execute with parallel tool dispatch AND the compaction hook wired: the
// whole parallel batch (all three tool responses) must already be in
// history when the hook fires, and the follow-up GenerateContent must see
// the rebuilt (compacted) history.
func TestEndToEnd_ParallelBatchThenCompaction(t *testing.T) {
	cfg := testConfig(t)
	model := &scriptModel{
		responses: []*llms.ContentResponse{
			// Call 1: three parallel-safe calls, over the token trigger.
			{Choices: []*llms.ContentChoice{{
				GenerationInfo: map[string]any{"TotalTokens": 900},
				ToolCalls: []llms.ToolCall{
					{ID: "c-0", FunctionCall: &llms.FunctionCall{Name: "websearch_a", Arguments: "{}"}},
					{ID: "c-1", FunctionCall: &llms.FunctionCall{Name: "websearch_b", Arguments: "{}"}},
					{ID: "c-2", FunctionCall: &llms.FunctionCall{Name: "delegate_task_c", Arguments: "{}"}},
				},
			}}},
			// Call 2 is the sessioncompact cleanup pass (it runs before the
			// loop's follow-up): return the cleanup text.
			{Choices: []*llms.ContentChoice{{Content: "CLEANED"}}},
			// Call 3: the loop's follow-up, final answer.
			{Choices: []*llms.ContentChoice{{Content: "done"}}},
		},
	}
	executor := &execAgent{results: map[string]string{
		"websearch_a":     "ra",
		"websearch_b":     "rb",
		"delegate_task_c": "rc",
	}}

	compactor := New(cfg, model, 1000, "orch_e2e_1", 7, nil, llms.ThinkingModeXHigh)

	// Wrap the hook to record the history length at invocation time.
	var hookLens []int
	inner := compactor.Hook()
	hook := func(ctx context.Context, history *[]llms.MessageContent, info map[string]any) error {
		hookLens = append(hookLens, len(*history))
		return inner(ctx, history, info)
	}

	agent := lightweight.New(model, executor,
		lightweight.WithParallelToolSubstrings([]string{"websearch", "delegate_task"}),
		lightweight.WithCompactionHook(hook),
	)

	// Seed: pinned prefix (sys + human) + four older unpinned messages. The
	// scripted round appends [AI(calls) + 3 tool responses], so at hook time
	// history = 10: unpinned 8 = 4 older + the intact round; headCount = 4
	// archives exactly the older block, keeping the current round's tool
	// group together in the tail.
	history := []llms.MessageContent{
		sys("S"),
		human("TASK"),
		llms.TextParts(llms.ChatMessageTypeAI, "old-a1"),
		human("old-h1"),
		llms.TextParts(llms.ChatMessageTypeAI, "old-a2"),
		human("old-h2"),
	}

	resp, err := agent.Execute(t.Context(), &history, nil)
	require.NoError(t, err)
	require.Len(t, resp.Choices, 1)
	assert.Equal(t, "done", resp.Choices[0].Content)

	// The hook fired exactly once, with the full parallel batch already
	// appended: 6 seeded + 1 assistant tool-call message + 3 tool responses.
	require.Len(t, hookLens, 1)
	assert.Equal(t, 10, hookLens[0], "hook must fire only after the whole parallel batch is in history")

	// The rebuilt history carries the compaction reminder, and the current
	// round survived intact: prefix + reminder + [AI, tool, tool, tool],
	// then Execute's final assistant append.
	hasCompactionMsg := false
	for _, mc := range history {
		if mc.Role != llms.ChatMessageTypeSystem {
			continue
		}
		if text, ok := mc.Parts[0].(llms.TextContent); ok {
			if strings.Contains(text.Text, "Earlier session history was compacted") {
				hasCompactionMsg = true
			}
		}
	}
	assert.True(t, hasCompactionMsg, "rebuilt history must carry the compaction reminder message")
	require.Len(t, history, 8)
	// Tail = the round, intact: assistant tool-call message then its three
	// tool responses, then Execute's final assistant append.
	assert.Equal(t, llms.ChatMessageTypeAI, history[3].Role)
	assert.Equal(t, llms.ChatMessageTypeTool, history[4].Role)
	assert.Equal(t, llms.ChatMessageTypeTool, history[5].Role)
	assert.Equal(t, llms.ChatMessageTypeTool, history[6].Role)
	assert.Equal(t, llms.ChatMessageTypeAI, history[7].Role)

	// The archive holds exactly the four older messages - not the current
	// round, whose tool group must stay in the live history.
	data, err := os.ReadFile(findArchive(t, cfg.ArchiveDir))
	require.NoError(t, err)
	archive := string(data)
	assert.Contains(t, archive, "old-a1")
	assert.Contains(t, archive, "old-h2")
	assert.NotContains(t, archive, "tool call websearch_a")
	assert.NotContains(t, archive, "tool response websearch_a: ra")
}
