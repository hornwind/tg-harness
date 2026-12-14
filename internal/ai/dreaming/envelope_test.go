package dreaming

import (
	"context"
	"path/filepath"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// envelopeFixtureTool is a registry fixture standing in for the graph names
// a bare executor does not register on its own, and for probes that must
// stay outside the envelope.
type envelopeFixtureTool struct{ name string }

func (t *envelopeFixtureTool) Name() string        { return t.name }
func (t *envelopeFixtureTool) Description() string { return "dreaming envelope fixture" }
func (t *envelopeFixtureTool) Call(_ context.Context, _ string) (string, error) {
	return "unused", nil
}
func (t *envelopeFixtureTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.name,
			Description: "dreaming envelope fixture",
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}
func (t *envelopeFixtureTool) ValidateParameters(_ map[string]any) error { return nil }
func (t *envelopeFixtureTool) HasRequestScopedState() bool               { return false }

// envelopeConfig installs the minimal config the tool executor's
// constructor reads, mirroring the tools package's test setup.
func envelopeConfig(t *testing.T) {
	t.Helper()
	if config.IsInitialized() {
		return
	}
	config.SetConfig(&config.Config{
		TgToken:      "test_token",
		DBPath:       "/tmp/test.db",
		Models:       []config.ModelConfig{},
		OpenAIAPIKey: "test_api_key",
		LogLevel:     "error",
		ImageGeneration: config.ImageGenerationConfig{
			Endpoint: "https://127.0.0.1:8080",
			Model:    "qwen-image-3.0",
		},
		ImagesDir: "/tmp/generated_images",
	})
}

// graphFixtureNames are the nine graph-memory names the bare executor does
// not register on its own; tests register them as fixtures.
var graphFixtureNames = []string{
	"add_memory",
	"search_nodes",
	"search_memory_facts",
	"get_episodes",
	"get_episode_entities",
	"delete_entity_edge",
	"delete_episode",
	"add_triplet",
	"delete_entity_node",
}

// newBaseExecutor builds a bare real executor with config, repository, and
// goroutine cleanup, registering no fixtures.
func newBaseExecutor(t *testing.T) *tools.ToolExecutor {
	t.Helper()
	envelopeConfig(t)

	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "data.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })

	executor, err := tools.NewToolExecutor(repo)
	require.NoError(t, err)

	// The executor construction started the orchestrator sweeper; stop it
	// so the test leaves no goroutine behind.
	if agentTool, lookupErr := tools.GetLangChainToolRegistry().GetTool("agent"); lookupErr == nil {
		if stoppable, ok := agentTool.(interface{ Stop() }); ok {
			t.Cleanup(stoppable.Stop)
		}
	}
	return executor
}

// newEnvelopeExecutor builds a real executor whose registry carries the
// allowlisted graph names as fixtures (sequentialthinking is native), a
// non-allowlisted eager probe, and a deferred mcp_* probe, with the
// deferred-tool feature activated through the production finalize path so
// the mcp_* name is registered-but-deferred: present in ListTools, absent
// from the served schema arrays.
func newEnvelopeExecutor(t *testing.T) *tools.ToolExecutor {
	t.Helper()
	executor := newBaseExecutor(t)

	fixtures := append(slices.Clone(graphFixtureNames), "dreaming_wire_probe", "mcp_dreaming_deferred")
	registry := tools.GetLangChainToolRegistry()
	for _, name := range fixtures {
		require.NoErrorf(t, registry.RegisterTool(&envelopeFixtureTool{name: name}), "registering fixture %s", name)
		t.Cleanup(func() { _ = registry.RemoveTool(name) })
	}

	cfg := config.ToolSearchConfig{Enabled: true}
	cands := toolsearch.DeriveCandidates(executor, cfg)
	set := toolsearch.Finalize(cfg, cands, toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, set, "the mcp fixture must form a nonempty FINAL set")
	toolsearch.SetActive(set)
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	// The registered-but-deferred premise this package's guard pins: the
	// full registry lists the mcp_* name while the schema arrays omit it.
	require.Contains(t, executor.ListTools(), "mcp_dreaming_deferred")
	for _, schema := range executor.GetToolSchemas() {
		if schema.Function != nil {
			assert.NotEqual(t, "mcp_dreaming_deferred", schema.Function.Name)
		}
	}
	return executor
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

func toolCall(name string) llms.ToolCall {
	return llms.ToolCall{
		ID:           "call_1",
		Type:         "function",
		FunctionCall: new(llms.FunctionCall{Name: name, Arguments: "{}"}),
	}
}

// TestDreamingAllowlistExactlyTenTools pins the advertised surface: the
// allowlist constant is exactly ten unique names including the three
// destructive graph names, and the composed schemas carry exactly those
// names and nothing else from a registry holding more.
func TestDreamingAllowlistExactlyTenTools(t *testing.T) {
	assert.Len(t, allowlist, 10)
	sorted := slices.Clone(allowlist)
	slices.Sort(sorted)
	assert.Equal(t, sorted, slices.Compact(sorted), "the allowlist must hold no duplicate names")
	for _, destructive := range []string{"add_triplet", "delete_episode", "delete_entity_node"} {
		assert.Contains(t, allowlist, destructive, "graph maintenance tools stay available to the dreaming agent")
	}

	executor := newEnvelopeExecutor(t)
	envelope, err := ComposeEnvelope(executor, "test-run")
	require.NoError(t, err)

	names := schemaNames(envelope.Schemas)
	assert.Len(t, names, 10)
	assert.ElementsMatch(t, allowlist, names)
	assert.NotContains(t, names, "dreaming_wire_probe")
	assert.NotContains(t, names, "mcp_dreaming_deferred")
}

// TestDreamingEnvelopeIncompleteWithoutGraphTools pins the truthful
// construction failure: with the graph names unregistered — the state of a
// deployment running dreaming jobs without graph_memory.enabled — the
// composition errors naming every missing tool instead of silently
// advertising a partial envelope.
func TestDreamingEnvelopeIncompleteWithoutGraphTools(t *testing.T) {
	executor := newBaseExecutor(t)

	envelope, err := ComposeEnvelope(executor, "test-run")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "dreaming envelope incomplete")
	assert.Contains(t, err.Error(), "1 of 10")
	assert.Contains(t, err.Error(), "graph_memory.enabled")
	for _, name := range graphFixtureNames {
		assert.Contains(t, err.Error(), name)
	}
	assert.Nil(t, envelope.Executor)
	assert.Empty(t, envelope.Schemas)
}

// TestDreamingGuardRejectsDeferredMcpName pins that the dreaming guard
// denies a registered-but-deferred mcp_* name — the call never reaches the
// wrapped executor — while an allowlisted name passes through and executes,
// and a non-allowlisted eager name is denied too.
func TestDreamingGuardRejectsDeferredMcpName(t *testing.T) {
	executor := newEnvelopeExecutor(t)
	envelope, err := ComposeEnvelope(executor, "test-run")
	require.NoError(t, err)
	ctx := BindContext(t.Context(), 123456789)

	_, err = envelope.Executor.ProcessToolCall(ctx, toolCall("mcp_dreaming_deferred"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not available")

	_, err = envelope.Executor.ProcessToolCall(ctx, toolCall("dreaming_wire_probe"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not available")

	result, err := envelope.Executor.ProcessToolCall(ctx, toolCall("search_nodes"))
	require.NoError(t, err)
	assert.Equal(t, "unused", result)
}

// TestDreamingGuardComplementFromFullRegistry pins the denylist
// derivation: the complement of the allowlist over the FULL registry via
// ListTools, deduplicated and sorted, never derived from the schema array
// that omits deferred mcp_* names.
func TestDreamingGuardComplementFromFullRegistry(t *testing.T) {
	executor := newEnvelopeExecutor(t)

	denied := guardDenylist(executor)

	require.NotEmpty(t, denied)
	sorted := slices.Clone(denied)
	slices.Sort(sorted)
	assert.Equal(t, sorted, denied, "the denylist must be sorted with no duplicates")

	for _, name := range allowlist {
		assert.NotContains(t, denied, name)
	}
	for _, name := range executor.ListTools() {
		if !slices.Contains(allowlist, name) {
			assert.Contains(t, denied, name)
		}
	}
	for _, name := range denied {
		assert.Contains(t, executor.ListTools(), name)
	}

	// The discriminating name: registered and deferred, so only a
	// ListTools-derived complement denies it.
	assert.NotContains(t, schemaNames(executor.GetToolSchemas()), "mcp_dreaming_deferred")
	assert.Contains(t, denied, "mcp_dreaming_deferred")
}

// TestDreamingEnvelope pins the context binding the envelope's executors
// run under: a freshly minted request ID carrying the trusted chat, bound
// to the dreaming scope, overwriting any prior scope on the parent.
func TestDreamingEnvelope(t *testing.T) {
	const chatID int64 = 42
	parent := requeststate.WithToolScope(t.Context(), requeststate.ScopeCron)
	ctx := BindContext(parent, chatID)

	scope, present := requeststate.ToolScopeFromContext(ctx)
	require.True(t, present)
	assert.Equal(t, requeststate.ScopeDreaming, scope)

	parsed, ok := requeststate.GetChatIDFromContext(ctx)
	require.True(t, ok)
	assert.Equal(t, chatID, parsed)
}
