package delegatetask

import (
	"context"
	"errors"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockLeafBackend implements leafBackend; GetLLM may be nil in helper tests
// (the helper never calls it). An unset thinkingMode reports the effective
// default so pins against default-configured backends stay meaningful.
type mockLeafBackend struct {
	name          string
	contextLength int
	maxTokens     int
	thinkingMode  llms.ThinkingMode
	coreBackend   *core.Backend
	params        core.ScaledParameters
}

func (m mockLeafBackend) GetLLM() llms.Model              { return nil }
func (m mockLeafBackend) GetContextLength() int           { return m.contextLength }
func (m mockLeafBackend) GetName() string                 { return m.name }
func (m mockLeafBackend) GetMaxTokens() int               { return m.maxTokens }
func (m mockLeafBackend) CoreBackend() *core.Backend      { return m.coreBackend }
func (m mockLeafBackend) sampling() core.ScaledParameters { return m.params }
func (m mockLeafBackend) GetThinkingMode() llms.ThinkingMode {
	if m.thinkingMode == "" {
		return llms.ThinkingModeXHigh
	}
	return m.thinkingMode
}

// okBackendAccessor resolves the default test backend.
func okBackendAccessor() backendAccessor {
	return func() (leafBackend, error) {
		return mockLeafBackend{name: "default", contextLength: 128000}, nil
	}
}

// materializeOptions applies an option set to a fresh holder so opaque
// CallOption functions become comparable fields.
func materializeOptions(opts []llms.CallOption) *llms.CallOptions {
	holder := &llms.CallOptions{}
	for _, opt := range opts {
		opt(holder)
	}
	return holder
}

// toolNames maps a tools array to its function names, preserving order.
func toolNames(tools []llms.Tool) []string {
	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		names = append(names, tool.Function.Name)
	}
	return names
}

// seededSortedTools is the deterministic schema fixture: a fixed tool set in
// ascending Function.Name order that includes every subagent-excluded name,
// so array membership and ordering assertions are stable. The mock schema
// provider preserves insertion order, mirroring the registry's name-sorted
// emission.
func seededSortedTools() []llms.Tool {
	names := []string{
		"add_memory",
		"add_triplet",
		"agent",
		"aletheia_solve",
		"attach_files",
		"context_compaction",
		"delegate_task",
		"delete_entity_edge",
		"delete_entity_node",
		"delete_episode",
		"get_episode_entities",
		"get_episodes",
		"get_weather",
		"image_generation",
		"orchestrator_status",
		"orchestrator_stop",
		"read_file",
		"search_memory_facts",
		"search_nodes",
		"send_message",
		"send_sticker",
	}
	tools := make([]llms.Tool, 0, len(names))
	for _, name := range names {
		tools = append(tools, llms.Tool{
			Type:     "function",
			Function: &llms.FunctionDefinition{Name: name},
		})
	}
	return tools
}

// TestForkGuardExcludedTools_RemovesOnlyImageGeneration pins the mode-specific
// fork guard list: image_generation is the sole name removed, the basis is not
// mutated, and every other exclusion survives.
func TestForkGuardExcludedTools_RemovesOnlyImageGeneration(t *testing.T) {
	basis := leafExcludedTools(false)
	effective := forkGuardExcludedTools(basis)

	assert.NotContains(t, effective, imageGenerationToolName)
	assert.Contains(t, effective, "delegate_task")
	assert.Contains(t, effective, "send_message")
	assert.Contains(t, effective, "context_compaction")
	assert.Len(t, effective, len(basis)-1)
	assert.Contains(t, basis, imageGenerationToolName, "the shared basis must not be mutated")
}

// TestForkGuardExcludedTools_PreservesGraphSwitch checks the helper after the
// graph-tools switch has been applied to the basis: graph names may be absent
// as a group, while image_generation is the only name the fork guard drops.
func TestForkGuardExcludedTools_PreservesGraphSwitch(t *testing.T) {
	setAllowDelegated(t, true)

	basis := leafExcludedTools(true)
	effective := forkGuardExcludedTools(basis)

	assert.NotContains(t, effective, imageGenerationToolName)
	assert.NotContains(t, effective, "add_memory")
	assert.Contains(t, effective, "send_message")
	assert.Len(t, effective, len(basis)-1)
}

func TestBuildLeafRequest_ForkModeSendsFullToolArray(t *testing.T) {
	seeded := seededSortedTools()
	schemas := &mockSchemaProvider{tools: seeded}

	req, err := buildLeafRequest(constructionFork, schemas, okBackendAccessor(), lightweight.SubagentExcludedTools)

	require.NoError(t, err)
	assert.Equal(t, toolNames(seeded), toolNames(req.Tools),
		"fork mode: full array, same membership and order")
	for _, excluded := range lightweight.SubagentExcludedTools {
		assert.Contains(t, toolNames(req.Tools), excluded)
	}
}

func TestBuildLeafRequest_IsolatedModeSendsFilteredToolArray(t *testing.T) {
	schemas := &mockSchemaProvider{tools: seededSortedTools()}

	req, err := buildLeafRequest(constructionIsolated, schemas, okBackendAccessor(), lightweight.SubagentExcludedTools)

	require.NoError(t, err)
	assert.Equal(t, []string{"get_weather", "read_file"}, toolNames(req.Tools),
		"isolated mode: filtered subset, same relative order")
	for _, excluded := range lightweight.SubagentExcludedTools {
		assert.NotContains(t, toolNames(req.Tools), excluded)
	}
}

func TestBuildLeafRequest_SetsBackendThinkingMode(t *testing.T) {
	schemas := &mockSchemaProvider{tools: seededSortedTools()}
	backend := mockLeafBackend{name: "default", contextLength: 128000, thinkingMode: llms.ThinkingModeLow}
	resolve := func() (leafBackend, error) { return backend, nil }

	req, err := buildLeafRequest(constructionFork, schemas, resolve, lightweight.SubagentExcludedTools)

	require.NoError(t, err)
	holder := materializeOptions(req.Options)
	cfg := llms.GetThinkingConfig(holder)
	require.NotNil(t, cfg, "options must carry a thinking config")
	assert.Equal(t, backend.GetThinkingMode(), cfg.Mode)
	assert.Equal(t, 16384, cfg.BudgetTokens)
	assert.True(t, cfg.ReturnThinking)
	// The tools carried by the options must be exactly the selected array;
	// the two must never disagree.
	assert.Equal(t, toolNames(req.Tools), toolNames(holder.Tools))
}

func TestBuildLeafRequest_ResolvesBackendByAgentPurpose(t *testing.T) {
	schemas := &mockSchemaProvider{tools: seededSortedTools()}
	invoked := false
	accessor := func() (leafBackend, error) {
		invoked = true
		return mockLeafBackend{name: "agent-purpose", contextLength: 64000}, nil
	}

	req, err := buildLeafRequest(constructionFork, schemas, accessor, lightweight.SubagentExcludedTools)

	require.NoError(t, err)
	assert.True(t, invoked, "backend resolution must go through the accessor")
	assert.Equal(t, "agent-purpose", req.Backend.GetName())
	assert.Equal(t, 64000, req.Backend.GetContextLength())
}

func TestBuildLeafRequest_BackendErrorIsWrapped(t *testing.T) {
	schemas := &mockSchemaProvider{tools: seededSortedTools()}

	_, err := buildLeafRequest(constructionFork, schemas, func() (leafBackend, error) {
		return nil, errors.New("registry unavailable")
	}, lightweight.SubagentExcludedTools)

	require.Error(t, err)
	assert.Contains(t, err.Error(), "failed to get AI backend")
	assert.Contains(t, err.Error(), "registry unavailable")
}

// TestBuildLeafRequest_FallbackParity: a fork request whose context build
// fell back reports the isolated mode, and the request built from that mode
// matches today's isolated behavior exactly — filtered tools array and the
// unwrapped executor.
func TestBuildLeafRequest_FallbackParity(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	repo := &mockRepo{bucket: newForkBucket()}
	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo, tools: seededSortedTools()})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	// context.Background() carries no chat ID: the fork builder falls back.
	mode, history, _, forkErr := tool.buildForkContext(context.Background(), forkMgr, "", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	require.Equal(t, constructionIsolated, mode)
	require.NotEmpty(t, history)

	req, err := buildLeafRequest(mode, tool.executor, okBackendAccessor(), lightweight.SubagentExcludedTools)
	require.NoError(t, err)
	assert.Equal(t, []string{"get_weather", "read_file"}, toolNames(req.Tools),
		"fallback: filtered array, exactly like a requested isolated run")

	inner := &mockSchemaProvider{}
	got := leafExecutorFor(mode, inner, lightweight.SubagentExcludedTools, "delegate_task chat 42")
	assert.Same(t, lightweight.ToolExecutor(inner), got,
		"fallback: the executor is handed to the leaf unwrapped")
}

// TestBuildLeafRequest_ForkModeMatchesMainPath pins the fork-mode helper
// output to the main path's request values: the same zero-argument full
// schema array, the same backend name, and a field-level equal option set.
// The main-path side is constructed in the test from the same accessors the
// main handler uses; this guards construction drift, it is not an
// end-to-end proof.
func TestBuildLeafRequest_ForkModeMatchesMainPath(t *testing.T) {
	// Deterministic accessors shared by both sides of the pin.
	schemas := &mockSchemaProvider{tools: seededSortedTools()}
	params := core.ScaledParameters{Temperature: 0.8, TopP: 0.9, FrequencyPenalty: 0.1, PresencePenalty: 0.2}
	defaultBackend := mockLeafBackend{name: "default", contextLength: 131072, params: params}
	resolve := func() (leafBackend, error) { return defaultBackend, nil }

	// Fork-mode helper output.
	req, err := buildLeafRequest(constructionFork, schemas, resolve, lightweight.SubagentExcludedTools)
	require.NoError(t, err)

	// Main-path values through the same accessors the main handler uses:
	// the full no-options schema array and the pinned option set.
	mainTools := schemas.GetFilteredToolSchemas() // zero-arg == full registry array
	mainOpts := []llms.CallOption{
		llms.WithTools(mainTools),
		llms.WithThinkingBudget(16384),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(defaultBackend.GetThinkingMode()),
		llms.WithTemperature(params.Temperature),
		llms.WithTopP(params.TopP),
		llms.WithFrequencyPenalty(params.FrequencyPenalty),
		llms.WithPresencePenalty(params.PresencePenalty),
	}

	// (a) tools: names, count, order. Order is pinned because the tools
	// block renders token-for-token; a reordering would break the shared
	// prefix even with identical membership.
	assert.Equal(t, toolNames(mainTools), toolNames(req.Tools))
	assert.Len(t, req.Tools, len(seededSortedTools()))

	// (b) backend name. Construction-level limitation: the name comes from
	// the accessor this test injects, so the pin guards helper-construction
	// drift, not the production registry lookup.
	assert.Equal(t, "default", req.Backend.GetName())

	// (c) options, field-level: materialize both sides into holders and
	// compare the pinned dimensions. Interleave is deliberately not
	// compared: the openai provider in the build fork never reads it.
	got := materializeOptions(req.Options)
	want := materializeOptions(mainOpts)
	assert.Equal(t, toolNames(want.Tools), toolNames(got.Tools))
	assert.Equal(t, want.Temperature, got.Temperature)
	assert.Equal(t, want.TopP, got.TopP)
	assert.Equal(t, want.FrequencyPenalty, got.FrequencyPenalty)
	assert.Equal(t, want.PresencePenalty, got.PresencePenalty)
	gotCfg, wantCfg := llms.GetThinkingConfig(got), llms.GetThinkingConfig(want)
	require.NotNil(t, gotCfg, "helper side must construct thinking explicitly")
	require.NotNil(t, wantCfg, "main-path side must construct thinking explicitly")
	assert.Equal(t, wantCfg.Mode, gotCfg.Mode)
	assert.Equal(t, wantCfg.BudgetTokens, gotCfg.BudgetTokens)
	assert.Equal(t, wantCfg.ReturnThinking, gotCfg.ReturnThinking)
}

// TestBuildLeafRequest_IsolatedModeRegressionPin proves the isolated-mode
// helper output is unchanged from the pre-feature behavior: the filtered
// tools subset, the same backend resolution, and the plain executor handed
// to the leaf unwrapped. The only delta from the old code is the now
// explicit thinking mode, which carries the same wire value the provider
// default already produced.
func TestBuildLeafRequest_IsolatedModeRegressionPin(t *testing.T) {
	schemas := &mockSchemaProvider{tools: seededSortedTools()}
	req, err := buildLeafRequest(constructionIsolated, schemas, func() (leafBackend, error) {
		return mockLeafBackend{name: "default"}, nil
	}, lightweight.SubagentExcludedTools)
	require.NoError(t, err)

	todayTools := schemas.GetFilteredToolSchemas(lightweight.SubagentExcludedTools...)
	assert.Equal(t, toolNames(todayTools), toolNames(req.Tools))
	assert.Equal(t, "default", req.Backend.GetName())
	cfg := llms.GetThinkingConfig(materializeOptions(req.Options))
	require.NotNil(t, cfg)
	assert.Equal(t, llms.ThinkingModeXHigh, cfg.Mode)

	// Executor parity for the isolated mode: the plain executor is
	// returned unwrapped.
	inner := lightweight.ToolExecutor(schemas)
	assert.Same(t, inner, leafExecutorFor(constructionIsolated, inner, lightweight.SubagentExcludedTools, "delegate_task chat 1"))
}
