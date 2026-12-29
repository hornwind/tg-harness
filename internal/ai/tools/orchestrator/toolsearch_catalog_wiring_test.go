package orchestrator

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// catalogSessionLLM captures the message history of the first model call
// and its options, then answers with a plain final response.
type catalogSessionLLM struct {
	mu      sync.Mutex
	msgs    []llms.MessageContent
	optsSet [][]llms.CallOption
}

func (m *catalogSessionLLM) GenerateContent(_ context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	if m.msgs == nil {
		m.msgs = append([]llms.MessageContent(nil), messages...)
	}
	m.optsSet = append(m.optsSet, options)
	m.mu.Unlock()
	return finalAnswer("SESSION-DONE"), nil
}

func (m *catalogSessionLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

func (m *catalogSessionLLM) captured() ([]llms.MessageContent, [][]llms.CallOption) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.msgs, m.optsSet
}

// catalogBridge serves a fixture toolset through the production filter
// semantics: excluded names removed, everything else passed through.
type catalogBridge struct {
	*mockBridge
	tools []llms.Tool
}

func (b *catalogBridge) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	filtered := make([]llms.Tool, 0, len(b.tools))
	for _, tool := range b.tools {
		if tool.Function != nil && !slices.Contains(excludeTools, tool.Function.Name) {
			filtered = append(filtered, tool)
		}
	}
	return filtered
}

// orchestratorFixtureTool is one fixture tool view for finalization.
type orchestratorFixtureTool struct{ tool llms.Tool }

func (t orchestratorFixtureTool) Description() string {
	if t.tool.Function == nil {
		return ""
	}
	return t.tool.Function.Description
}

func (t orchestratorFixtureTool) GetOpenAISchema() llms.Tool { return t.tool }

type orchestratorFixtureView struct{ tools []llms.Tool }

func (v *orchestratorFixtureView) ListTools() []string {
	names := make([]string, 0, len(v.tools))
	for _, schema := range v.tools {
		if schema.Function != nil {
			names = append(names, schema.Function.Name)
		}
	}
	slices.Sort(names)
	return names
}

func (v *orchestratorFixtureView) GetOpenAISchemas() []llms.Tool { return v.tools }

func (v *orchestratorFixtureView) GetToolView(name string) (toolsearch.ToolView, error) {
	for _, schema := range v.tools {
		if schema.Function != nil && schema.Function.Name == name {
			return orchestratorFixtureTool{tool: schema}, nil
		}
	}
	return nil, fmt.Errorf("fixture registry has no tool %q", name)
}

func fixtureTool(name string) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: "orchestrator catalog wiring fixture",
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}

// TestOrchestratorCatalogUsesOrchestratorScope pins the session wiring: the
// isolated session context carries the orchestrator-scope catalog between
// the identity prompt and the task prompt, and the session toolset keeps
// the discovery pair while the session's excluded names stay absent.
func TestOrchestratorCatalogUsesOrchestratorScope(t *testing.T) {
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	fixture := []llms.Tool{fixtureTool("mcp_orc_one"), fixtureTool("agent")}
	tsCfg := config.ToolSearchConfig{Enabled: true}
	set := toolsearch.Finalize(
		tsCfg,
		toolsearch.DeriveCandidates(&orchestratorFixtureView{tools: fixture}, tsCfg),
		toolsearch.ResolvedSummaries{},
		ExcludedTools(),
	)
	require.NotNil(t, set)
	assert.True(t, set.IsDeferred("mcp_orc_one"))
	assert.False(t, set.IsDeferred("agent"), "agent is never deferrable and stays eager")
	toolsearch.SetActive(set)

	bridge := &catalogBridge{
		mockBridge: &mockBridge{},
		tools:      append(slices.Clone(fixture), set.PairDeclarations()...),
	}

	cfg := config.DefaultOrchestratorConfig()
	cfg.Compaction.Enabled = false
	cfg.MaxIterations = 10
	prev := config.GetConfig()
	config.SetConfig(&config.Config{Orchestrator: cfg})
	t.Cleanup(func() { config.SetConfig(prev) })

	llm := &catalogSessionLLM{}
	tool := NewTool(bridge)
	rec := &envelopeRecorder{}
	tool.offerCarriage = rec.offer
	tool.resolveBackend = func(core.AgentBackendOptions) (sessionBackend, error) {
		return runBackend{llm: llm, ctxLen: 200000, name: "session-backend"}, nil
	}
	tool.deliveryBackoff = time.Millisecond
	t.Cleanup(tool.Stop)

	ack, err := tool.Call(controlCtx(t, 404), `{"prompt": "orchestrate the catalog"}`)
	require.NoError(t, err)
	assert.Contains(t, ack, "orch_")
	waitEnvelopes(t, rec)

	history, optSets := llm.captured()
	require.NotEmpty(t, history)

	// BuildMinimal shape: identity system prompt first, task prompt last.
	assert.Equal(t, llms.ChatMessageTypeSystem, history[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, history[len(history)-1].Role)
	assert.Equal(t, "orchestrate the catalog", msgTextOf(history[len(history)-1]))

	catalog := set.Catalog(requeststate.ScopeOrchestrator)
	require.NotEmpty(t, catalog)
	assert.Equal(t, catalog, set.Catalog(requeststate.ScopeMain),
		"the guard set keeps orchestrator and main eligibility equal")
	catalogIdx := -1
	for i, mc := range history {
		if msgTextOf(mc) == catalog {
			catalogIdx = i
			break
		}
	}
	require.GreaterOrEqual(t, catalogIdx, 1, "the catalog must follow the identity prompt")
	require.Less(t, catalogIdx, len(history)-1, "the catalog must precede the task prompt")
	assert.Contains(t, msgTextOf(history[catalogIdx]), "<deferred_tools>")

	// Session toolset: the pair stays visible, the session's excluded names
	// stay absent.
	require.NotEmpty(t, optSets)
	holder := &llms.CallOptions{}
	for _, opt := range optSets[0] {
		opt(holder)
	}
	names := make([]string, 0, len(holder.Tools))
	for _, schema := range holder.Tools {
		require.NotNil(t, schema.Function)
		names = append(names, schema.Function.Name)
	}
	assert.Contains(t, names, "search_tools")
	assert.Contains(t, names, "call_tool")
	assert.NotContains(t, names, "agent", "a session-excluded name must stay absent")
}

func msgTextOf(mc llms.MessageContent) string {
	var text string
	for _, part := range mc.Parts {
		if tp, ok := part.(llms.TextContent); ok {
			text = tp.Text
		}
	}
	return text
}
