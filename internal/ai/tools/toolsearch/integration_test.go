package toolsearch_test

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/agents/aletheia"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	toolstmc "github.com/hornwind/tg-harness/pkg/langchaingo/tools"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// The fixed no-match hint of the search envelope, quoted from the canonical
// tool contract so the tests compare against the written protocol text.
const specNoMatchMessage = "No matching deferred tools found. Use different tool-name or action keywords; do not repeat the same query."

// specDeterministicSummary implements the fallback summary rules directly:
// collapse every whitespace run to one space and trim, cut at the first
// sentence terminator followed by whitespace or end-of-string, cap at 120
// Unicode code points. It is an independent transcription used as the
// comparison ground truth for the package's own extraction.
func specDeterministicSummary(description string) string {
	normalized := strings.Join(strings.Fields(description), " ")
	runes := []rune(normalized)
	end := -1
	for i, r := range runes {
		if !isSpecTerminator(r) {
			continue
		}
		if i+1 == len(runes) || unicode.IsSpace(runes[i+1]) {
			end = i + 1
			break
		}
	}
	if end >= 0 {
		runes = runes[:end]
	}
	if len(runes) > 120 {
		runes = runes[:120]
	}
	return string(runes)
}

func isSpecTerminator(r rune) bool {
	switch r {
	case '.', '!', '?', '。', '！', '？':
		return true
	}
	return false
}

// integRepo is the minimal repository surface the real tool executor needs
// during construction.
type integRepo struct{}

func (integRepo) CreateBucket(string) error      { return nil }
func (integRepo) DeleteBucket(string) error      { return nil }
func (integRepo) InitContextBucket(string) error { return nil }
func (integRepo) GetCtxBucket(string) (models.ContextBucket, error) {
	return nil, fmt.Errorf("context buckets are unsupported by the integration repository")
}
func (integRepo) GetRunBucket(string) (models.RunBucket, error) {
	return nil, fmt.Errorf("run buckets are unsupported by the integration repository")
}
func (integRepo) GetBuckets() ([]string, error)   { return nil, nil }
func (integRepo) GetTgBuckets() ([]string, error) { return nil, nil }
func (integRepo) Close()                          {}

// integTool is a fixture registry tool with configurable disclosure metadata
// and an optional call hook.
type integTool struct {
	name        string
	description string
	params      map[string]any
	call        func(ctx context.Context, input string) (string, error)
}

func (t *integTool) Name() string        { return t.name }
func (t *integTool) Description() string { return t.description }
func (t *integTool) Call(ctx context.Context, input string) (string, error) {
	if t.call != nil {
		return t.call(ctx, input)
	}
	return "ok", nil
}
func (t *integTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.name,
			Description: t.description,
			Parameters:  t.params,
		},
	}
}
func (t *integTool) ValidateParameters(_ map[string]any) error { return nil }
func (t *integTool) HasRequestScopedState() bool               { return false }

func simpleParams() map[string]any {
	return map[string]any{"type": "object", "properties": map[string]any{}}
}

// ctxObservation records everything a dispatched tool could read from its
// call context: inherited request, chat, actor, deadline, cancellation, and
// the execution-scope marker.
type ctxObservation struct {
	input      string
	chatID     int64
	chatOK     bool
	actor      string
	requestID  string
	requestOK  bool
	deadline   time.Time
	deadlineOK bool
	ctxErr     error
	scope      requeststate.ToolScope
	scopeOK    bool
}

// recordingMCPTool is the fake deferred MCP target: it records every call
// with its context observations and answers with a fixed plain string.
type recordingMCPTool struct {
	name   string
	answer string
	mu     sync.Mutex
	inputs []ctxObservation
}

func newRecordingMCPTool(name, answer string) *recordingMCPTool {
	return &recordingMCPTool{name: name, answer: answer}
}

func (r *recordingMCPTool) Name() string { return r.name }

func (r *recordingMCPTool) Description() string {
	return "Evaluate an arithmetic expression and return the numeric result."
}

func (r *recordingMCPTool) Call(ctx context.Context, input string) (string, error) {
	chatID, chatOK := requeststate.GetChatIDFromContext(ctx)
	requestID, requestOK := requeststate.GetRequestIDFromContext(ctx)
	deadline, deadlineOK := ctx.Deadline()
	scope, scopeOK := requeststate.ToolScopeFromContext(ctx)
	r.mu.Lock()
	r.inputs = append(r.inputs, ctxObservation{
		input:      input,
		chatID:     chatID,
		chatOK:     chatOK,
		actor:      requeststate.ActorFromContext(ctx),
		requestID:  requestID,
		requestOK:  requestOK,
		deadline:   deadline,
		deadlineOK: deadlineOK,
		ctxErr:     ctx.Err(),
		scope:      scope,
		scopeOK:    scopeOK,
	})
	r.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return r.answer, nil
}

func (r *recordingMCPTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        r.name,
			Description: r.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"expression": map[string]any{
						"type":        "string",
						"description": "Arithmetic expression to evaluate",
					},
				},
				"required": []any{"expression"},
			},
		},
	}
}

func (r *recordingMCPTool) ValidateParameters(_ map[string]any) error { return nil }
func (r *recordingMCPTool) HasRequestScopedState() bool               { return false }

func (r *recordingMCPTool) observations() []ctxObservation {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.inputs)
}

func (r *recordingMCPTool) argumentInputs() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	names := make([]string, 0, len(r.inputs))
	for _, obs := range r.inputs {
		names = append(names, obs.input)
	}
	return names
}

// integRegistryView models the registry surface with mutable registrations
// and lazy factories, resolving factories exactly like the real registry.
type integRegistryView struct {
	tools     map[string]tools.LangChainTool
	factories map[string]func() (tools.LangChainTool, error)
}

func newIntegRegistryView[T tools.LangChainTool](registry ...T) *integRegistryView {
	v := &integRegistryView{
		tools:     make(map[string]tools.LangChainTool, len(registry)),
		factories: make(map[string]func() (tools.LangChainTool, error)),
	}
	for _, tool := range registry {
		v.tools[tool.Name()] = tool
	}
	return v
}

func (v *integRegistryView) register(tool tools.LangChainTool) {
	v.tools[tool.Name()] = tool
	delete(v.factories, tool.Name())
}

func (v *integRegistryView) remove(name string) {
	delete(v.tools, name)
	delete(v.factories, name)
}

func (v *integRegistryView) registerFactory(name string, factory func() (tools.LangChainTool, error)) {
	v.factories[name] = factory
}

func (v *integRegistryView) ListTools() []string {
	names := make([]string, 0, len(v.tools)+len(v.factories))
	for name := range v.tools {
		names = append(names, name)
	}
	for name := range v.factories {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

func (v *integRegistryView) GetOpenAISchemas() []llms.Tool {
	for _, name := range v.ListTools() {
		if _, err := v.GetToolView(name); err != nil {
			continue
		}
	}
	names := make([]string, 0, len(v.tools))
	for name := range v.tools {
		names = append(names, name)
	}
	slices.Sort(names)
	schemas := make([]llms.Tool, 0, len(names))
	for _, name := range names {
		schemas = append(schemas, v.tools[name].GetOpenAISchema())
	}
	return schemas
}

func (v *integRegistryView) GetToolView(name string) (toolsearch.ToolView, error) {
	if tool, ok := v.tools[name]; ok {
		return tool, nil
	}
	if factory, ok := v.factories[name]; ok {
		tool, err := factory()
		if err != nil {
			return nil, fmt.Errorf("factory failed for tool '%s': %w", name, err)
		}
		delete(v.factories, name)
		v.tools[name] = tool
		return tool, nil
	}
	return nil, fmt.Errorf("tool not found: %s", name)
}

// Resolve answers bridge registry-membership checks over the registered and
// factory-backed names.
func (v *integRegistryView) Resolve(name string) bool {
	return slices.Contains(v.ListTools(), name)
}

// scriptedModel serves pre-scripted responses in order and records every
// request with its message list.
type scriptedModel struct {
	mu        sync.Mutex
	requests  int
	script    []*llms.ContentResponse
	promptMsg [][]llms.MessageContent
}

func (m *scriptedModel) GenerateContent(_ context.Context, msgs []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.promptMsg = append(m.promptMsg, slices.Clone(msgs))
	m.requests++
	if m.requests > len(m.script) {
		return nil, fmt.Errorf("scripted model: request %d exceeds the %d scripted responses", m.requests, len(m.script))
	}
	return m.script[m.requests-1], nil
}

// Call satisfies the deprecated half of llms.Model; nothing in these
// scenarios uses it.
func (m *scriptedModel) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, opts...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

func (m *scriptedModel) requestCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.requests
}

func (m *scriptedModel) messagesFor(index int) []llms.MessageContent {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.promptMsg[index]
}

func scriptedToolCall(id, name, arguments string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			ToolCalls: []llms.ToolCall{{
				ID:           id,
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: name, Arguments: arguments},
			}},
		}},
	}
}

func scriptedText(text string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: text}},
	}
}

// discoveryScript is the full sequential protocol: summary search, exact
// schema search, bridge call, final answer.
func discoveryScript(final string) []*llms.ContentResponse {
	return []*llms.ContentResponse{
		scriptedToolCall("call-search-summary", "search_tools", `{"query":"calc","detail":"summary"}`),
		scriptedToolCall("call-search-schema", "search_tools", searchInput("mcp_calc_eval", "schema", 1)),
		scriptedToolCall("call-target", "call_tool", callInput("mcp_calc_eval", `{"expression":"6*7"}`)),
		scriptedText(final),
	}
}

// pairExecutor is the production-shaped dispatch surface the scripted agent
// runs against: the discovery pair plus fake deferred targets, with string
// results JSON-decoded exactly like the real executor does.
type pairExecutor struct {
	search *toolsearch.SearchTool
	bridge *toolsearch.CallTool
	live   map[string]tools.LangChainTool

	mu          sync.Mutex
	dispatches  []string
	searchCalls int
}

func (e *pairExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	name := tc.FunctionCall.Name
	e.mu.Lock()
	e.dispatches = append(e.dispatches, name)
	if name == "search_tools" {
		e.searchCalls++
	}
	e.mu.Unlock()

	var out string
	var err error
	switch name {
	case "search_tools":
		out, err = e.search.Call(ctx, tc.FunctionCall.Arguments)
	case "call_tool":
		out, err = e.bridge.Call(ctx, tc.FunctionCall.Arguments)
	default:
		tool, ok := e.live[name]
		if !ok {
			return nil, fmt.Errorf("tool not found: %s", name)
		}
		out, err = tool.Call(ctx, tc.FunctionCall.Arguments)
	}
	if err != nil {
		return nil, fmt.Errorf("tool execution failed: %w", err)
	}
	var decoded any
	if err := json.Unmarshal([]byte(out), &decoded); err != nil {
		return out, nil //nolint:nilerr // A plain-text tool result is preserved raw like the production executor does
	}
	return decoded, nil
}

func (e *pairExecutor) dispatched() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.dispatches)
}

func (e *pairExecutor) searchCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.searchCalls
}

// discoveryRig wires one deferred fake MCP calculator through the real
// finalization, search tool, bridge, and dispatch executor.
type discoveryRig struct {
	set    *toolsearch.DeferredSet
	search *toolsearch.SearchTool
	bridge *toolsearch.CallTool
	exec   *pairExecutor
	calc   *recordingMCPTool
	view   *integRegistryView
	cfg    config.ToolSearchConfig
}

func newDiscoveryRig(t *testing.T) *discoveryRig {
	t.Helper()
	calc := newRecordingMCPTool("mcp_calc_eval", "42")
	view := newIntegRegistryView(calc)
	cfg := config.ToolSearchConfig{Enabled: true}
	set := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(view, cfg), toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	require.True(t, set.IsDeferred("mcp_calc_eval"))

	exec := &pairExecutor{live: map[string]tools.LangChainTool{"mcp_calc_eval": calc}}
	exec.search = toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
	exec.bridge = toolsearch.NewCallTool(set, exec, view)
	return &discoveryRig{
		set:    set,
		search: exec.search,
		bridge: exec.bridge,
		exec:   exec,
		calc:   calc,
		view:   view,
		cfg:    cfg,
	}
}

func (r *discoveryRig) mainCtx(t *testing.T) context.Context {
	t.Helper()
	return requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
}

// integSearchResult is the decoded search_tools success envelope.
type integSearchResult struct {
	OK           bool             `json:"ok"`
	Tools        []map[string]any `json:"tools"`
	HasMore      bool             `json:"has_more"`
	OmittedCount int64            `json:"omitted_count"`
	Message      string           `json:"message"`
}

// integCallResult is the decoded call_tool envelope.
type integCallResult struct {
	OK     bool            `json:"ok"`
	Tool   string          `json:"tool"`
	Result json.RawMessage `json:"result"`
	Error  *integCallError `json:"error"`
}

type integCallError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func decodeSearch(t *testing.T, out string) integSearchResult {
	t.Helper()
	var decoded integSearchResult
	require.NoError(t, json.Unmarshal([]byte(out), &decoded))
	return decoded
}

func decodeCall(t *testing.T, out string) integCallResult {
	t.Helper()
	var decoded integCallResult
	require.NoError(t, json.Unmarshal([]byte(out), &decoded))
	return decoded
}

func searchInput(query, detail string, limit int) string {
	if limit > 0 {
		return fmt.Sprintf(`{"query": %q, "detail": %q, "limit": %d}`, query, detail, limit)
	}
	return fmt.Sprintf(`{"query": %q, "detail": %q}`, query, detail)
}

func callInput(name, arguments string) string {
	return fmt.Sprintf(`{"name": %q, "arguments_json": %q}`, name, arguments)
}

// msgText flattens the text parts of one message.
func msgText(mc llms.MessageContent) string {
	var b strings.Builder
	for _, part := range mc.Parts {
		if tp, ok := part.(llms.TextContent); ok {
			b.WriteString(tp.Text)
		}
	}
	return b.String()
}

// toolResponseContent returns the recorded tool-result content answering one
// tool call ID.
func toolResponseContent(history []llms.MessageContent, callID string) string {
	for _, mc := range history {
		if mc.Role != llms.ChatMessageTypeTool {
			continue
		}
		for _, part := range mc.Parts {
			if tr, ok := part.(llms.ToolCallResponse); ok && tr.ToolCallID == callID {
				return tr.Content
			}
		}
	}
	return ""
}

// truncateToolRound removes the assistant message carrying the given tool
// call and the tool response answering it, the way a compaction pass would
// drop an older schema round from ordinary history.
func truncateToolRound(history []llms.MessageContent, callID string) []llms.MessageContent {
	kept := make([]llms.MessageContent, 0, len(history))
	for _, mc := range history {
		if mc.Role == llms.ChatMessageTypeAI && carriesToolCall(mc, callID) {
			continue
		}
		if mc.Role == llms.ChatMessageTypeTool && answersToolCall(mc, callID) {
			continue
		}
		kept = append(kept, mc)
	}
	return kept
}

func carriesToolCall(mc llms.MessageContent, callID string) bool {
	for _, part := range mc.Parts {
		if tc, ok := part.(llms.ToolCall); ok && tc.ID == callID {
			return true
		}
	}
	return false
}

func answersToolCall(mc llms.MessageContent, callID string) bool {
	for _, part := range mc.Parts {
		if tr, ok := part.(llms.ToolCallResponse); ok && tr.ToolCallID == callID {
			return true
		}
	}
	return false
}

func schemaNames(schemas []llms.Tool) []string {
	names := make([]string, 0, len(schemas))
	for _, schema := range schemas {
		if schema.Function != nil {
			names = append(names, schema.Function.Name)
		}
	}
	return names
}

// captureGlobalLogs swaps the global logging singleton for an observer and
// returns the observer; restored on cleanup.
func captureGlobalLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	observedCore, logs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(observedCore).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return logs
}

// requireOverrideWarning fails unless an override-rejection warning naming
// the tool was logged at warn level.
func requireOverrideWarning(t *testing.T, logs *observer.ObservedLogs, tool string) {
	t.Helper()
	for _, entry := range logs.FilterLevelExact(zapcore.WarnLevel).All() {
		if entry.Message != "toolsearch override rejected" {
			continue
		}
		for _, field := range entry.Context {
			if field.Key == "tool" && field.String == tool {
				return
			}
		}
	}
	t.Fatalf("expected an override-rejection warning for tool %q", tool)
}

// keyedGenModel answers summary-generation requests by matching the exact
// tool name inside the prompt text; an empty scripted answer fails the call.
type keyedGenModel struct {
	answers map[string]string
	calls   atomic.Int64
}

func (m *keyedGenModel) GenerateContent(_ context.Context, msgs []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	m.calls.Add(1)
	text := msgText(msgs[0])
	for name, answer := range m.answers {
		if !strings.Contains(text, name) {
			continue
		}
		if answer == "" {
			return nil, fmt.Errorf("keyed model: scripted failure for %s", name)
		}
		return &llms.ContentResponse{
			Choices: []*llms.ContentChoice{{Content: answer}},
		}, nil
	}
	return nil, fmt.Errorf("keyed model: no scripted answer matches the prompt")
}

// Call satisfies the deprecated half of llms.Model; generation never uses it.
func (m *keyedGenModel) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, opts...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

func TestIntegration_SequentialSummarySchemaCallAnswer(t *testing.T) {
	rig := newDiscoveryRig(t)
	model := &scriptedModel{script: discoveryScript("42")}

	agent := lightweight.New(model, rig.exec, lightweight.WithMaxIterations(3))
	history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "compute 6*7")}

	resp, err := agent.Execute(rig.mainCtx(t), &history)
	require.NoError(t, err)
	assert.Equal(t, "42", strings.TrimSpace(resp.Choices[0].Content))

	// Three tool rounds consume four model requests: one pair dispatch per
	// round plus the bridge's single nested dispatch of the target.
	assert.Equal(t, 4, model.requestCount())
	assert.Equal(t, []string{
		"search_tools",
		"search_tools",
		"call_tool",
		"mcp_calc_eval",
	}, rig.exec.dispatched())
	require.Len(t, history, 8)

	// Round 1: the summary search returned the deferred tool.
	summaryRound := decodeSearch(t, toolResponseContent(history, "call-search-summary"))
	require.True(t, summaryRound.OK)
	require.Len(t, summaryRound.Tools, 1)
	assert.Equal(t, "mcp_calc_eval", summaryRound.Tools[0]["name"])
	assert.Empty(t, summaryRound.Message)

	// Round 2: the exact-name schema search returned the complete original
	// definition, not a summary substitution.
	schemaRound := decodeSearch(t, toolResponseContent(history, "call-search-schema"))
	require.True(t, schemaRound.OK)
	require.Len(t, schemaRound.Tools, 1)
	assert.Equal(t, "mcp_calc_eval", schemaRound.Tools[0]["name"])
	assert.Equal(t, rig.calc.Description(), schemaRound.Tools[0]["description"])
	params, ok := schemaRound.Tools[0]["parameters"].(map[string]any)
	require.True(t, ok)
	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	_, ok = props["expression"].(map[string]any)
	require.True(t, ok)

	// Round 3: the bridge dispatched the deferred target exactly once with
	// the preserved argument string. The plain answer "42" is valid JSON and
	// is embedded as its decoded number value.
	callRound := decodeCall(t, toolResponseContent(history, "call-target"))
	require.True(t, callRound.OK)
	assert.Equal(t, "mcp_calc_eval", callRound.Tool)
	assert.Equal(t, "42", string(callRound.Result))
	assert.Equal(t, []string{`{"expression":"6*7"}`}, rig.calc.argumentInputs())

	// History protocol: every follow-up request ended with an answered tool
	// call before the next model round trip.
	for index := 1; index < 4; index++ {
		msgs := model.messagesFor(index)
		require.NotEmpty(t, msgs)
		assert.Equal(t, llms.ChatMessageTypeTool, msgs[len(msgs)-1].Role,
			fmt.Sprintf("request %d must follow a tool response", index+1))
	}
}

func TestIntegration_ToolRoundCapOneAndTwoPreventCompletion(t *testing.T) {
	for _, limit := range []int{1, 2} {
		t.Run(fmt.Sprintf("cap %d", limit), func(t *testing.T) {
			rig := newDiscoveryRig(t)
			model := &scriptedModel{script: discoveryScript("42")}
			agent := lightweight.New(model, rig.exec, lightweight.WithMaxIterations(limit))
			history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "compute 6*7")}

			resp, err := agent.Execute(rig.mainCtx(t), &history)

			// The cap aborts the loop with the real error; no fake success.
			require.Error(t, err)
			assert.Nil(t, resp)
			assert.ErrorIs(t, err, lightweight.ErrMaxIterationsExceeded)
			assert.Equal(t, limit+1, model.requestCount(),
				"the initial request plus the executed rounds are consumed")
			assert.Equal(t, limit, len(rig.exec.dispatched()),
				"exactly the permitted tool rounds dispatch")

			// History never ends with an unanswered tool call.
			require.NotEmpty(t, history)
			assert.Equal(t, llms.ChatMessageTypeTool, history[len(history)-1].Role)
			assert.Empty(t, rig.calc.argumentInputs(), "the final bridge round never executes")
		})
	}
}

func TestIntegration_ToolRoundCapThreePermitsCompletion(t *testing.T) {
	rig := newDiscoveryRig(t)
	model := &scriptedModel{script: discoveryScript("42")}
	agent := lightweight.New(model, rig.exec, lightweight.WithMaxIterations(3))
	history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "compute 6*7")}

	resp, err := agent.Execute(rig.mainCtx(t), &history)
	require.NoError(t, err)
	require.NotNil(t, resp)
	assert.Equal(t, "42", strings.TrimSpace(resp.Choices[0].Content))
	assert.Equal(t, 4, model.requestCount())
	assert.Equal(t, []string{
		"search_tools",
		"search_tools",
		"call_tool",
		"mcp_calc_eval",
	}, rig.exec.dispatched())
}

func TestIntegration_CompactionRediscoverySameSnapshot(t *testing.T) {
	rig := newDiscoveryRig(t)
	ctx := rig.mainCtx(t)
	catalog := rig.set.Catalog(requeststate.ScopeMain)
	require.NotEmpty(t, catalog)

	// The schema disclosure the conversation is about to retain.
	oldSchema, err := rig.search.Call(ctx, searchInput("mcp_calc_eval", "schema", 1))
	require.NoError(t, err)

	model := &scriptedModel{script: []*llms.ContentResponse{
		scriptedToolCall("call-search-summary", "search_tools", `{"query":"calc","detail":"summary"}`),
		scriptedToolCall("call-search-schema", "search_tools", `{"query":"mcp_calc_eval","detail":"schema","limit":1}`),
		scriptedText("schema retained"),
	}}
	agent := lightweight.New(model, rig.exec, lightweight.WithMaxIterations(3))
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, catalog),
		llms.TextParts(llms.ChatMessageTypeHuman, "compute 6*7"),
	}
	_, err = agent.Execute(ctx, &history)
	require.NoError(t, err)
	assert.Equal(t, 2, rig.exec.searchCount())

	// The retained schema response decodes to the same value as the direct
	// disclosure.
	retained := toolResponseContent(history, "call-search-schema")
	require.NotEmpty(t, retained)
	var retainedEnvelope, directEnvelope integSearchResult
	require.NoError(t, json.Unmarshal([]byte(retained), &retainedEnvelope))
	require.NoError(t, json.Unmarshal([]byte(oldSchema), &directEnvelope))
	assert.Equal(t, directEnvelope, retainedEnvelope)

	// Compaction-style truncation drops the schema round from history; the
	// catalog message is part of the pinned prefix and survives untouched.
	truncated := truncateToolRound(history, "call-search-schema")
	require.Less(t, len(truncated), len(history))
	assert.Equal(t, catalog, msgText(truncated[0]),
		"the catalog is option-driven and never history-driven")

	// Exact-name rediscovery against the same startup snapshot returns the
	// complete definition byte-identically.
	rediscovered, err := rig.search.Call(ctx, searchInput("mcp_calc_eval", "schema", 1))
	require.NoError(t, err)
	assert.Equal(t, oldSchema, rediscovered)

	// A continued run on the truncated history rediscovers and completes;
	// plain rediscovery never reports a compaction problem.
	model2 := &scriptedModel{script: []*llms.ContentResponse{
		scriptedToolCall("call-rediscover", "search_tools", `{"query":"mcp_calc_eval","detail":"schema","limit":1}`),
		scriptedToolCall("call-target", "call_tool", `{"name":"mcp_calc_eval","arguments_json":"{\"expression\":\"6*7\"}"}`),
		scriptedText("42"),
	}}
	agent2 := lightweight.New(model2, rig.exec, lightweight.WithMaxIterations(3))
	resp, err := agent2.Execute(ctx, &truncated)
	require.NoError(t, err)
	assert.Equal(t, "42", strings.TrimSpace(resp.Choices[0].Content))
	assert.Equal(t, 3, model2.requestCount())
	assert.Equal(t, 3, rig.exec.searchCount())
	assert.Equal(t, []string{`{"expression":"6*7"}`}, rig.calc.argumentInputs())

	// The catalog message still leads the rebuilt prefix after the second run.
	require.NotEmpty(t, truncated)
	assert.Equal(t, catalog, msgText(truncated[0]))
}

// matrixRow is one configuration scenario of the set/config/order matrix.
type matrixRow struct {
	name             string
	cfg              config.ToolSearchConfig
	fixtures         []*integTool
	wantDeferred     []string
	wantEager        []string
	absentEverywhere []string
	warnTools        []string
}

func mtxTool(name string) *integTool {
	return &integTool{
		name:        name,
		description: fmt.Sprintf("Matrix fixture %s does useful work.", name),
		params:      simpleParams(),
	}
}

func bigMtxTool(name string) *integTool {
	return &integTool{
		name:        name,
		description: strings.Repeat("W", 12000),
		params:      simpleParams(),
	}
}

// newMatrixExecutor builds a real tool executor with the feature disabled at
// construction time, registers the row fixtures, and restores every piece of
// global state afterwards.
func newMatrixExecutor(t *testing.T, fixtures ...*integTool) *tools.ToolExecutor {
	t.Helper()
	prev := config.GetConfig()
	fresh := config.Config{}
	if prev != nil {
		fresh = *prev
	}
	fresh.ToolSearch = config.ToolSearchConfig{}
	config.SetConfig(&fresh)
	t.Cleanup(func() { config.SetConfig(prev) })
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	executor, err := tools.NewToolExecutor(integRepo{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	for _, fixture := range fixtures {
		require.NoError(t, executor.RegisterTool(fixture))
	}
	t.Cleanup(func() {
		registry := tools.GetLangChainToolRegistry()
		for _, fixture := range fixtures {
			_ = registry.RemoveTool(fixture.Name())
		}
	})
	toolsearch.SetActive(nil)
	return executor
}

// matrixResolver answers bridge registry-membership checks over the real
// executor's resolved name list.
type matrixResolver struct {
	executor *tools.ToolExecutor
}

func (r matrixResolver) Resolve(name string) bool {
	return slices.Contains(r.executor.ListTools(), name)
}

func TestIntegration_SetConfigOrderMatrix(t *testing.T) {
	rows := []matrixRow{
		{
			name:             "disabled",
			cfg:              config.ToolSearchConfig{Enabled: false, ExtraDeferred: []string{"mcp_mtx_a"}},
			fixtures:         []*integTool{mtxTool("mcp_mtx_a")},
			wantEager:        []string{"mcp_mtx_a"},
			absentEverywhere: []string{"mcp_mtx_a"},
		},
		{
			name:             "enabled empty",
			cfg:              config.ToolSearchConfig{Enabled: true},
			fixtures:         []*integTool{mtxTool("mtx_plain")},
			wantEager:        []string{"mtx_plain"},
			absentEverywhere: []string{"mtx_plain"},
		},
		{
			name:             "all size fallback",
			cfg:              config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: 1},
			fixtures:         []*integTool{bigMtxTool("mcp_mtx_big1"), bigMtxTool("mcp_mtx_big2")},
			wantEager:        []string{"mcp_mtx_big1", "mcp_mtx_big2"},
			absentEverywhere: []string{"mcp_mtx_big1", "mcp_mtx_big2"},
		},
		{
			name:         "builtin only with MCP absent",
			cfg:          config.ToolSearchConfig{Enabled: true, ExtraDeferred: []string{"mtx_cold_builtin"}},
			fixtures:     []*integTool{mtxTool("mtx_cold_builtin")},
			wantDeferred: []string{"mtx_cold_builtin"},
		},
		{
			name:             "both listed stays eager",
			cfg:              config.ToolSearchConfig{Enabled: true, AlwaysEager: []string{"mcp_mtx_both"}, ExtraDeferred: []string{"mcp_mtx_both"}},
			fixtures:         []*integTool{mtxTool("mcp_mtx_both"), mtxTool("mcp_mtx_keep")},
			wantDeferred:     []string{"mcp_mtx_keep"},
			wantEager:        []string{"mcp_mtx_both"},
			absentEverywhere: []string{"mcp_mtx_both"},
			warnTools:        []string{"mcp_mtx_both"},
		},
		{
			name:         "unknown overrides warn and are ignored",
			cfg:          config.ToolSearchConfig{Enabled: true, AlwaysEager: []string{"mtx_ghost"}, ExtraDeferred: []string{"mtx_phantom"}},
			fixtures:     []*integTool{mtxTool("mcp_mtx_keep")},
			wantDeferred: []string{"mcp_mtx_keep"},
			warnTools:    []string{"mtx_ghost", "mtx_phantom"},
		},
		{
			name:         "protected override stays eager",
			cfg:          config.ToolSearchConfig{Enabled: true, ExtraDeferred: []string{"delegate_task"}},
			fixtures:     []*integTool{mtxTool("mcp_mtx_keep")},
			wantDeferred: []string{"mcp_mtx_keep"},
			wantEager:    []string{"delegate_task"},
			warnTools:    []string{"delegate_task"},
		},
		{
			name:             "always_eager on an MCP name",
			cfg:              config.ToolSearchConfig{Enabled: true, AlwaysEager: []string{"mcp_mtx_pin"}},
			fixtures:         []*integTool{mtxTool("mcp_mtx_pin"), mtxTool("mcp_mtx_keep")},
			wantDeferred:     []string{"mcp_mtx_keep"},
			wantEager:        []string{"mcp_mtx_pin"},
			absentEverywhere: []string{"mcp_mtx_pin"},
		},
		{
			name:         "late wiki builtin override",
			cfg:          config.ToolSearchConfig{Enabled: true, ExtraDeferred: []string{"wiki_query"}},
			wantDeferred: []string{"wiki_query"},
		},
	}

	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			logs := captureGlobalLogs(t)
			executor := newMatrixExecutor(t, row.fixtures...)

			set := toolsearch.Finalize(row.cfg, toolsearch.DeriveCandidates(executor, row.cfg), toolsearch.ResolvedSummaries{}, nil)
			toolsearch.SetActive(set)

			if len(row.wantDeferred) == 0 {
				require.Nil(t, set)
			} else {
				require.NotNil(t, set)
				assert.Equal(t, row.wantDeferred, set.Eligible(requeststate.ScopeMain))
				for _, name := range row.wantDeferred {
					_, ok := set.SnapshotDoc(name)
					assert.True(t, ok, fmt.Sprintf("%s must carry snapshot metadata", name))
				}
			}

			taskControls := []string{"TaskCreate", "TaskGet", "TaskList", "TaskUpdate"}
			for _, path := range []struct {
				label   string
				schemas []llms.Tool
			}{
				{"no-options path", executor.GetToolSchemas()},
				{"filtered path", executor.GetFilteredToolSchemas(taskControls...)},
			} {
				names := schemaNames(path.schemas)
				for _, name := range row.wantDeferred {
					assert.NotContains(t, names, name,
						fmt.Sprintf("%s: deferred name must be removed", path.label))
				}
				for _, name := range row.wantEager {
					assert.Contains(t, names, name,
						fmt.Sprintf("%s: eager name must stay native", path.label))
				}
				if set != nil && !set.IsEmpty() {
					require.GreaterOrEqual(t, len(names), 2)
					assert.Equal(t, "search_tools", names[len(names)-2], path.label)
					assert.Equal(t, "call_tool", names[len(names)-1], path.label)
				} else {
					assert.NotContains(t, names, "search_tools", path.label)
					assert.NotContains(t, names, "call_tool", path.label)
				}
				if path.label == "filtered path" {
					for _, control := range taskControls {
						assert.NotContains(t, names, control,
							"the filtered surface keeps its existing native exclusions")
					}
				}
			}

			// An exclusion-free filtered call equals the no-options array.
			assert.Equal(t,
				schemaNames(executor.GetToolSchemas()),
				schemaNames(executor.GetFilteredToolSchemas()))

			// The pair registers only through the startup seam after
			// finalization: publishing a set here never registers it.
			assert.NotContains(t, executor.ListTools(), "search_tools")
			assert.NotContains(t, executor.ListTools(), "call_tool")

			// Catalog view.
			catalog := toolsearch.RenderCatalog(set, requeststate.ScopeMain)
			if set == nil || set.IsEmpty() {
				assert.Empty(t, catalog)
			} else {
				for _, name := range row.wantDeferred {
					assert.Contains(t, catalog, fmt.Sprintf("- %s: ", name))
				}
			}
			for _, name := range row.absentEverywhere {
				assert.NotContains(t, catalog, name)
			}

			// Corpus view. An exact-name query for a deferred name returns it
			// alone; a query for a non-deferred name may surface token-sharing
			// neighbors but never the name itself.
			ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
			search := toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), row.cfg, row.cfg.GetSearchResultBudgetBytes())
			for _, name := range row.wantDeferred {
				out, err := search.Call(ctx, searchInput(name, "summary", 1))
				require.NoError(t, err)
				decoded := decodeSearch(t, out)
				require.True(t, decoded.OK)
				require.Len(t, decoded.Tools, 1)
				assert.Equal(t, name, decoded.Tools[0]["name"])
				assert.Empty(t, decoded.Message)
			}
			for _, name := range row.absentEverywhere {
				out, err := search.Call(ctx, searchInput(name, "summary", 1))
				require.NoError(t, err)
				decoded := decodeSearch(t, out)
				assert.True(t, decoded.OK)
				returnedNames := make([]string, 0, len(decoded.Tools))
				for _, tool := range decoded.Tools {
					returned, ok := tool["name"].(string)
					require.True(t, ok)
					returnedNames = append(returnedNames, returned)
				}
				assert.NotContains(t, returnedNames, name)
				if set == nil || set.IsEmpty() {
					assert.Empty(t, decoded.Tools)
					assert.Equal(t, specNoMatchMessage, decoded.Message)
				}
			}

			// Bridge view.
			live := make(map[string]tools.LangChainTool, len(row.fixtures)+len(row.wantDeferred))
			for _, fixture := range row.fixtures {
				live[fixture.Name()] = fixture
			}
			for _, name := range row.wantDeferred {
				if _, ok := live[name]; !ok {
					live[name] = mtxTool(name)
				}
			}
			recExec := &pairExecutor{live: live}
			bridge := toolsearch.NewCallTool(set, recExec, matrixResolver{executor: executor})
			for _, name := range row.wantDeferred {
				out, err := bridge.Call(ctx, callInput(name, "{}"))
				require.NoError(t, err)
				decoded := decodeCall(t, out)
				require.True(t, decoded.OK, out)
				assert.Equal(t, name, decoded.Tool)
				assert.Equal(t, []string{name}, recExec.dispatched(),
					"an eligible deferred name dispatches exactly once")
				recExec.mu.Lock()
				recExec.dispatches = nil
				recExec.mu.Unlock()
			}
			for _, name := range row.absentEverywhere {
				out, err := bridge.Call(ctx, callInput(name, "{}"))
				require.NoError(t, err)
				decoded := decodeCall(t, out)
				require.False(t, decoded.OK)
				require.NotNil(t, decoded.Error)
				assert.Equal(t, "TOOL_NOT_DEFERRED", decoded.Error.Code)
				assert.Empty(t, recExec.dispatched())
			}

			for _, name := range row.warnTools {
				requireOverrideWarning(t, logs, name)
			}
		})
	}
}

func TestIntegration_LazyFactoriesResolvedBeforeSnapshot(t *testing.T) {
	view := newIntegRegistryView(mtxTool("mcp_integ_direct"))

	factoryCalls := 0
	view.registerFactory("mcp_integ_lazy", func() (tools.LangChainTool, error) {
		factoryCalls++
		return &integTool{
			name:        "mcp_integ_lazy",
			description: "Materialized from the lazy factory.",
			params:      simpleParams(),
		}, nil
	})
	view.registerFactory("mcp_integ_broken", func() (tools.LangChainTool, error) {
		return nil, fmt.Errorf("factory exploded")
	})

	cfg := config.ToolSearchConfig{Enabled: true}
	cands := toolsearch.DeriveCandidates(view, cfg)
	names := make([]string, 0, len(cands))
	for _, cand := range cands {
		names = append(names, cand.Name)
	}
	assert.Equal(t, []string{"mcp_integ_direct", "mcp_integ_lazy"}, names,
		"a failing factory is skipped and its tool stays out of the candidates")
	assert.Equal(t, 1, factoryCalls,
		"candidate derivation resolves the lazy factory exactly once")

	// The registry caches factory materialization: a repeated derivation
	// must not re-invoke the factory.
	_ = toolsearch.DeriveCandidates(view, cfg)
	assert.Equal(t, 1, factoryCalls)

	set := toolsearch.Finalize(cfg, cands, toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	assert.True(t, set.IsDeferred("mcp_integ_lazy"))
	assert.False(t, set.IsDeferred("mcp_integ_broken"))

	// The snapshot holds the factory-produced metadata, not a stale view.
	meta, ok := set.SnapshotDoc("mcp_integ_lazy")
	require.True(t, ok)
	assert.Equal(t, "Materialized from the lazy factory.", meta.Description)
}

func TestIntegration_RemoteChangeKeepsFrozenSnapshot(t *testing.T) {
	cfg := config.ToolSearchConfig{Enabled: true}
	originalParams := map[string]any{
		"type":       "object",
		"properties": map[string]any{"left": map[string]any{"type": "string"}},
	}
	view := newIntegRegistryView(&integTool{
		name:        "mcp_integ_remote",
		description: "Original remote description v1.",
		params:      originalParams,
	})
	set := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(view, cfg), toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, set)

	live := &integTool{
		name:        "mcp_integ_remote",
		description: "Mutated remote description v2.",
		params: map[string]any{
			"type":       "object",
			"properties": map[string]any{"right": map[string]any{"type": "integer"}},
		},
		call: func(ctx context.Context, input string) (string, error) {
			return "live v2 output", nil
		},
	}
	targetExec := &pairExecutor{live: map[string]tools.LangChainTool{"mcp_integ_remote": live}}
	bridge := toolsearch.NewCallTool(set, targetExec, view)
	search := toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
	ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)

	baseline, err := search.Call(ctx, searchInput("mcp_integ_remote", "schema", 1))
	require.NoError(t, err)

	t.Run("schema mutation does not refresh discovery", func(t *testing.T) {
		view.register(&integTool{name: live.name, description: live.description, params: live.params})

		after, err := search.Call(ctx, searchInput("mcp_integ_remote", "schema", 1))
		require.NoError(t, err)
		assert.Equal(t, baseline, after, "same-process discovery serves the frozen snapshot")

		decoded := decodeSearch(t, after)
		require.Len(t, decoded.Tools, 1)
		assert.Equal(t, "Original remote description v1.", decoded.Tools[0]["description"])
		params, ok := decoded.Tools[0]["parameters"].(map[string]any)
		require.True(t, ok)
		assert.Equal(t, originalParams, params)

		catalog := set.Catalog(requeststate.ScopeMain)
		assert.Contains(t, catalog, "Original remote description v1.")
		assert.NotContains(t, catalog, "Mutated remote description v2.")
	})

	t.Run("native dispatch follows the live registry", func(t *testing.T) {
		out, err := bridge.Call(ctx, callInput("mcp_integ_remote", "{}"))
		require.NoError(t, err)
		decoded := decodeCall(t, out)
		require.True(t, decoded.OK)
		assert.Equal(t, "mcp_integ_remote", decoded.Tool)
		assert.Equal(t, `"live v2 output"`, string(decoded.Result))
	})

	t.Run("availability removal surfaces the real error", func(t *testing.T) {
		view.remove("mcp_integ_remote")

		out, err := bridge.Call(ctx, callInput("mcp_integ_remote", "{}"))
		require.NoError(t, err)
		decoded := decodeCall(t, out)
		require.False(t, decoded.OK)
		require.NotNil(t, decoded.Error)
		assert.Equal(t, "TOOL_NOT_FOUND", decoded.Error.Code)

		// The local catalog entry survives until restart; the executor was
		// never invoked for the removed name.
		assert.Equal(t, []string{"mcp_integ_remote"}, targetExec.dispatched())
		after, err := search.Call(ctx, searchInput("mcp_integ_remote", "schema", 1))
		require.NoError(t, err)
		assert.Equal(t, baseline, after)
	})
}

func TestIntegration_RestartTakesNewSnapshotWithOldHistory(t *testing.T) {
	cfg := config.ToolSearchConfig{Enabled: true}
	view := newIntegRegistryView(&integTool{
		name:        "mcp_integ_restart",
		description: "Restart description v1.",
		params:      simpleParams(),
	})
	oldSet := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(view, cfg), toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, oldSet)
	oldSearch := toolsearch.NewSearchTool(oldSet, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
	ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)

	oldSchema, err := oldSearch.Call(ctx, searchInput("mcp_integ_restart", "schema", 1))
	require.NoError(t, err)
	oldCatalog := oldSet.Catalog(requeststate.ScopeMain)

	// The remote tool changes while the process is down; restart refinalizes.
	view.register(&integTool{
		name:        "mcp_integ_restart",
		description: "Restart description v2 with new parameters.",
		params: map[string]any{
			"type":       "object",
			"properties": map[string]any{"fresh": map[string]any{"type": "boolean"}},
		},
	})
	newSet := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(view, cfg), toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, newSet)
	newSearch := toolsearch.NewSearchTool(newSet, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	newSchema, err := newSearch.Call(ctx, searchInput("mcp_integ_restart", "schema", 1))
	require.NoError(t, err)
	decoded := decodeSearch(t, newSchema)
	require.Len(t, decoded.Tools, 1)
	assert.Equal(t, "Restart description v2 with new parameters.", decoded.Tools[0]["description"])
	params, ok := decoded.Tools[0]["parameters"].(map[string]any)
	require.True(t, ok)
	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	_, ok = props["fresh"].(map[string]any)
	require.True(t, ok)

	newCatalog := newSet.Catalog(requeststate.ScopeMain)
	assert.Contains(t, newCatalog, "Restart description v2 with new parameters.")
	assert.NotEqual(t, oldCatalog, newCatalog)

	// The old schema history retained in the scripted conversation still
	// parses and still carries the old definition.
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, oldCatalog),
		llms.TextParts(llms.ChatMessageTypeHuman, "use the tool"),
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{llms.ToolCallResponse{
				ToolCallID: "call-old-schema",
				Name:       "search_tools",
				Content:    oldSchema,
			}},
		},
	}
	var oldDecoded integSearchResult
	require.NoError(t, json.Unmarshal([]byte(toolResponseContent(history, "call-old-schema")), &oldDecoded))
	require.Len(t, oldDecoded.Tools, 1)
	assert.Equal(t, "Restart description v1.", oldDecoded.Tools[0]["description"])
}

func TestIntegration_GenerationDisabledByteIdenticalToDeterministic(t *testing.T) {
	fixtures := []*integTool{
		{
			name:        "mcp_det_sentences",
			description: "First sentence here.  Second   sentence\twith whitespace. Third.",
			params:      simpleParams(),
		},
		{
			name:        "mcp_det_long",
			description: strings.Repeat("word ", 40),
			params:      simpleParams(),
		},
		{
			name:        "mcp_det_cjk",
			description: "计算算术表达式的值。 返回结果。",
			params:      simpleParams(),
		},
	}
	view := newIntegRegistryView(fixtures...)
	cfg := config.ToolSearchConfig{Enabled: true}
	cands := toolsearch.DeriveCandidates(view, cfg)
	require.Len(t, cands, len(fixtures))

	// No cache and no generation backend: every candidate falls back.
	resolved, stats, _ := toolsearch.ResolveSummaries(t.Context(), nil, nil, cands)
	assert.Equal(t, len(fixtures), stats.Fallback)
	assert.Equal(t, 0, stats.Generated)

	set := toolsearch.Finalize(cfg, cands, resolved, nil)
	require.NotNil(t, set)

	// A set finalized without any resolved values is byte-identical.
	direct := toolsearch.Finalize(cfg, cands, toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, direct)

	ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
	search := toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
	directSearch := toolsearch.NewSearchTool(direct, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	catalog := set.Catalog(requeststate.ScopeMain)
	for _, fixture := range fixtures {
		want := specDeterministicSummary(fixture.description)
		assert.Equal(t, want, toolsearch.DeterministicSummary(fixture.description),
			fmt.Sprintf("%s: the package extraction matches the written rules", fixture.name))
		assert.Equal(t, want, set.Summary(fixture.name))
		assert.Contains(t, catalog, fmt.Sprintf("- %s: %s", fixture.name, want))

		out, err := search.Call(ctx, searchInput(fixture.name, "summary", 1))
		require.NoError(t, err)
		decoded := decodeSearch(t, out)
		require.Len(t, decoded.Tools, 1)
		assert.Equal(t, want, decoded.Tools[0]["description"])

		directOut, err := directSearch.Call(ctx, searchInput(fixture.name, "summary", 1))
		require.NoError(t, err)
		assert.Equal(t, out, directOut,
			fmt.Sprintf("%s: search output is byte-identical without generation", fixture.name))
	}
	assert.Equal(t, catalog, direct.Catalog(requeststate.ScopeMain))
}

// TestIntegration_GenerationEnabledCatalogShowsGeneratedSurvivor pins the
// generated half of the summary resolution order: a candidate whose
// generation succeeds is served and displayed verbatim, while a failed
// candidate falls back to the deterministic extraction.
func TestIntegration_GenerationEnabledCatalogShowsGeneratedSurvivor(t *testing.T) {
	survivor := &integTool{
		name:        "mcp_gen_surv",
		description: "Survivor original description. More detail follows here.",
		params:      simpleParams(),
	}
	failure := &integTool{
		name:        "mcp_gen_fail",
		description: "Failure original description. More detail follows here.",
		params:      simpleParams(),
	}
	view := newIntegRegistryView(survivor, failure)
	cfg := config.ToolSearchConfig{Enabled: true}
	cands := toolsearch.DeriveCandidates(view, cfg)
	require.Len(t, cands, 2)

	model := &keyedGenModel{answers: map[string]string{
		"mcp_gen_surv": "Generated survivor summary",
		"mcp_gen_fail": "",
	}}
	resolved, stats, _ := toolsearch.ResolveSummaries(
		t.Context(), nil, toolsearch.NewSummaryGenerator(model), cands)
	assert.Equal(t, 1, stats.Generated)
	assert.Equal(t, 1, stats.Fallback)
	assert.Equal(t, "Generated survivor summary", resolved["mcp_gen_surv"])
	assert.Equal(t, specDeterministicSummary(failure.description), resolved["mcp_gen_fail"])

	set := toolsearch.Finalize(cfg, cands, resolved, nil)
	require.NotNil(t, set)
	require.True(t, set.IsDeferred("mcp_gen_surv"))
	require.True(t, set.IsDeferred("mcp_gen_fail"))

	// The catalog shows the generated value for the survivor and the
	// deterministic extraction for the failure.
	catalog := set.Catalog(requeststate.ScopeMain)
	assert.Contains(t, catalog, "- mcp_gen_surv: Generated survivor summary")
	assert.Contains(t, catalog, fmt.Sprintf("- mcp_gen_fail: %s", specDeterministicSummary(failure.description)))

	ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
	search := toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
	survivorOut, err := search.Call(ctx, searchInput("mcp_gen_surv", "summary", 1))
	require.NoError(t, err)
	decoded := decodeSearch(t, survivorOut)
	require.Len(t, decoded.Tools, 1)
	assert.Equal(t, "Generated survivor summary", decoded.Tools[0]["description"])
}

func TestIntegration_AletheiaKeepsMCPEagerAndIncludesPair(t *testing.T) {
	prev := config.GetConfig()
	fresh := config.Config{}
	if prev != nil {
		fresh = *prev
	}
	fresh.ToolSearch = config.ToolSearchConfig{Enabled: true}
	config.SetConfig(&fresh)
	t.Cleanup(func() { config.SetConfig(prev) })
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	// The candidate is registered before construction so the startup seam
	// inside the real executor sees it.
	probe := newRecordingMCPTool("mcp_aleth_probe", "probe-ok")
	registry := tools.GetLangChainToolRegistry()
	require.NoError(t, registry.RegisterTool(probe))
	t.Cleanup(func() { _ = registry.RemoveTool("mcp_aleth_probe") })
	t.Cleanup(func() { _ = registry.RemoveTool("search_tools") })
	t.Cleanup(func() { _ = registry.RemoveTool("call_tool") })

	executor, err := tools.NewToolExecutor(integRepo{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	set := toolsearch.ActiveSet()
	require.NotNil(t, set, "the enabled feature must publish a set for the fitting candidate")
	require.True(t, set.IsDeferred("mcp_aleth_probe"))

	// The pair registered only after finalization, through the startup seam.
	registered := executor.ListTools()
	assert.Contains(t, registered, "search_tools")
	assert.Contains(t, registered, "call_tool")

	// The Aletheia provider callback enumerates registry tools directly:
	// the MCP schema stays eager there and the pair appears.
	providerTools := aletheia.GetAllTools()
	providerNames := make([]string, 0, len(providerTools))
	for _, tool := range providerTools {
		providerNames = append(providerNames, tool.Name())
	}
	assert.Contains(t, providerNames, "mcp_aleth_probe")
	assert.Contains(t, providerNames, "search_tools")
	assert.Contains(t, providerNames, "call_tool")

	// Main schema surface: the deferred MCP name is removed and the pair
	// closes the array.
	main := schemaNames(executor.GetToolSchemas())
	assert.NotContains(t, main, "mcp_aleth_probe")
	require.GreaterOrEqual(t, len(main), 2)
	assert.Equal(t, "search_tools", main[len(main)-2])
	assert.Equal(t, "call_tool", main[len(main)-1])

	// Leaf and cron surface: same deferral, existing native task-control
	// exclusions preserved.
	taskControls := []string{"TaskCreate", "TaskGet", "TaskList", "TaskUpdate"}
	leafCron := schemaNames(executor.GetFilteredToolSchemas(taskControls...))
	assert.NotContains(t, leafCron, "mcp_aleth_probe")
	assert.Contains(t, leafCron, "search_tools")
	assert.Contains(t, leafCron, "call_tool")
	for _, control := range taskControls {
		assert.NotContains(t, leafCron, control)
	}

	// Wiki declaration paths: both wiki exclusion lists carry the pair by
	// name, so a wiki-shaped declaration filtered by that list can never
	// expose it.
	wikiExcluded := toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil)
	assert.Contains(t, wikiExcluded, "search_tools")
	assert.Contains(t, wikiExcluded, "call_tool")
	wikiDeclared := make([]string, 0, len(main))
	for _, name := range main {
		if !slices.Contains(wikiExcluded, name) {
			wikiDeclared = append(wikiDeclared, name)
		}
	}
	assert.NotContains(t, wikiDeclared, "search_tools")
	assert.NotContains(t, wikiDeclared, "call_tool")
	assert.False(t, set.IsEligible("search_tools", requeststate.ScopeWiki))
	assert.False(t, set.IsEligible("call_tool", requeststate.ScopeWiki))

	// Orchestrator surface: the guard set keeps orchestrator eligibility
	// equal to main.
	assert.Equal(t,
		set.Catalog(requeststate.ScopeMain),
		set.Catalog(requeststate.ScopeOrchestrator))

	// The Aletheia path carries no scope of its own: the inherited context
	// keeps the missing-marker main fallback and passes request, chat,
	// actor, and deadline values through unchanged.
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	requestID := requeststate.GenerateRequestID(4242)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)
	ctx = requeststate.WithActor(ctx, "aletheia_verifier")
	scope, markerOK := requeststate.ToolScopeFromContext(ctx)
	require.False(t, markerOK, "no dedicated scope exists for the aletheia surface")
	assert.Equal(t, requeststate.ScopeMain, scope)

	searchAdapter := providerTool(t, providerTools, "search_tools")
	callAdapter := providerTool(t, providerTools, "call_tool")

	inheritedOut, err := searchAdapter.Call(ctx, searchInput("probe", "summary", 0))
	require.NoError(t, err)
	explicitOut, err := searchAdapter.Call(
		requeststate.WithToolScope(ctx, requeststate.ScopeMain),
		searchInput("probe", "summary", 0))
	require.NoError(t, err)
	assert.Equal(t, explicitOut, inheritedOut,
		"the missing marker behaves exactly like an explicit main scope")
	inherited := decodeSearch(t, inheritedOut)
	require.True(t, inherited.OK)
	names := make([]string, 0, len(inherited.Tools))
	for _, tool := range inherited.Tools {
		name, ok := tool["name"].(string)
		require.True(t, ok)
		names = append(names, name)
	}
	assert.Contains(t, names, "mcp_aleth_probe")

	callOut, err := callAdapter.Call(ctx, callInput("mcp_aleth_probe", "{}"))
	require.NoError(t, err)
	callDecoded := decodeCall(t, callOut)
	require.True(t, callDecoded.OK)
	assert.Equal(t, "mcp_aleth_probe", callDecoded.Tool)

	seen := probe.observations()
	require.Len(t, seen, 1)
	assert.True(t, seen[0].chatOK)
	assert.Equal(t, int64(4242), seen[0].chatID)
	assert.True(t, seen[0].requestOK)
	assert.Equal(t, requestID, seen[0].requestID)
	assert.Equal(t, "aletheia_verifier", seen[0].actor)
	wantDeadline, wantDeadlineOK := ctx.Deadline()
	assert.Equal(t, wantDeadlineOK, seen[0].deadlineOK)
	assert.Equal(t, wantDeadline, seen[0].deadline)
	assert.NoError(t, seen[0].ctxErr)
	assert.False(t, seen[0].scopeOK, "no scope marker is introduced on the aletheia path")

	// Cancellation surfaces the real error at the bridge, never a silent
	// success.
	canceled, cancelCanceled := context.WithCancel(context.Background())
	cancelCanceled()
	canceled = requeststate.SetRequestIDInContext(canceled, requestID)
	rawResult, err := executor.ProcessToolCall(canceled, llms.ToolCall{
		ID:   "call-cancel",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "call_tool",
			Arguments: callInput("mcp_aleth_probe", "{}"),
		},
	})
	require.NoError(t, err)
	// The executor decodes JSON results, so the envelope may arrive as a
	// decoded map rather than the raw string.
	envelope, ok := rawResult.(string)
	if !ok {
		data, err := json.Marshal(rawResult)
		require.NoError(t, err)
		envelope = string(data)
	}
	canceledDecoded := decodeCall(t, envelope)
	require.False(t, canceledDecoded.OK)
	require.NotNil(t, canceledDecoded.Error)
	assert.Equal(t, "EXECUTION_FAILED", canceledDecoded.Error.Code)
	assert.Contains(t, canceledDecoded.Error.Message, "context canceled")
}

// providerTool returns the provider entry with the given name.
func providerTool(t *testing.T, entries []toolstmc.Tool, name string) toolstmc.Tool {
	t.Helper()
	for _, entry := range entries {
		if entry.Name() == name {
			return entry
		}
	}
	t.Fatalf("provider enumeration carries no tool %q", name)
	return nil
}

func TestIntegration_RetainedSchemaReusedWithoutResearch(t *testing.T) {
	rig := newDiscoveryRig(t)
	model := &scriptedModel{script: []*llms.ContentResponse{
		scriptedToolCall("call-search-schema", "search_tools", `{"query":"mcp_calc_eval","detail":"schema","limit":1}`),
		scriptedToolCall("call-target", "call_tool", `{"name":"mcp_calc_eval","arguments_json":"{\"expression\":\"6*7\"}"}`),
		scriptedText("42"),
	}}
	agent := lightweight.New(model, rig.exec, lightweight.WithMaxIterations(3))
	history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "compute 6*7")}

	resp, err := agent.Execute(rig.mainCtx(t), &history)
	require.NoError(t, err)
	assert.Equal(t, "42", strings.TrimSpace(resp.Choices[0].Content))

	assert.Equal(t, 3, model.requestCount())
	assert.Equal(t, 1, rig.exec.searchCount(),
		"the retained complete definition is reused without a second search")
	assert.Equal(t, []string{`{"expression":"6*7"}`}, rig.calc.argumentInputs())
}

func TestIntegration_CacheEntriesForNonDeferredToolsUnused(t *testing.T) {
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "cache.db"), "")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })
	store := bboltstor.NewToolSummaryStore(repo)

	seedEager := toolsearch.SummaryRecord{Summary: "unused eager summary", SourceHash: "eager-hash"}
	seedGhost := toolsearch.SummaryRecord{Summary: "absent tool summary", SourceHash: "ghost-hash"}
	require.NoError(t, store.Put("mcp_cache_eager", seedEager))
	require.NoError(t, store.Put("mcp_cache_ghost", seedGhost))

	view := newIntegRegistryView(mtxTool("mcp_cache_eager"), mtxTool("mcp_cache_live"))
	cfg := config.ToolSearchConfig{Enabled: true, AlwaysEager: []string{"mcp_cache_eager"}}

	cands := toolsearch.DeriveCandidates(view, cfg)
	candNames := make([]string, 0, len(cands))
	for _, cand := range cands {
		candNames = append(candNames, cand.Name)
	}
	assert.Equal(t, []string{"mcp_cache_live"}, candNames,
		"the pinned-eager tool is not a deferred candidate")

	resolved, stats, _ := toolsearch.ResolveSummaries(t.Context(), store, nil, cands)
	require.Len(t, resolved, 1)
	assert.Equal(t, 1, stats.Fallback)

	set := toolsearch.Finalize(cfg, cands, resolved, nil)
	require.NotNil(t, set)
	toolsearch.SetActive(set)
	t.Cleanup(func() { toolsearch.SetActive(nil) })
	assert.True(t, set.IsDeferred("mcp_cache_live"))
	assert.False(t, set.IsDeferred("mcp_cache_eager"))

	// Startup completed; the seeded records persist untouched.
	gotEager, found, err := store.Get("mcp_cache_eager")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, seedEager, gotEager)
	gotGhost, found, err := store.Get("mcp_cache_ghost")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, seedGhost, gotGhost)

	// Neither name is advertised: cache membership never drives disclosure.
	catalog := set.Catalog(requeststate.ScopeMain)
	assert.NotContains(t, catalog, "mcp_cache_eager")
	assert.NotContains(t, catalog, "mcp_cache_ghost")

	// A query naming one may surface token-sharing neighbors, but never the
	// seeded name itself.
	ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
	search := toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
	for _, name := range []string{"mcp_cache_eager", "mcp_cache_ghost"} {
		out, err := search.Call(ctx, searchInput(name, "summary", 1))
		require.NoError(t, err)
		decoded := decodeSearch(t, out)
		assert.True(t, decoded.OK)
		returnedNames := make([]string, 0, len(decoded.Tools))
		for _, tool := range decoded.Tools {
			returned, ok := tool["name"].(string)
			require.True(t, ok)
			returnedNames = append(returnedNames, returned)
		}
		assert.NotContains(t, returnedNames, name)
	}
}
