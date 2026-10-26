package tools

import (
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newDeferredExecutor builds an executor over mock tools and finalizes a
// real deferred set from the executor's own registry view, storing it on
// the executor the way startup wiring does.
func newDeferredExecutor(t *testing.T, toolNames ...string) (*ToolExecutor, *toolsearch.DeferredSet) {
	t.Helper()
	te := &ToolExecutor{registry: createTestRegistry(toolNames...)}
	cfg := config.ToolSearchConfig{Enabled: true}
	set := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(te, cfg), toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	te.activeSet.Store(set)
	t.Cleanup(func() { te.activeSet.Store(nil) })
	return te, set
}

func schemaNames(schemas []llms.Tool) []string {
	names := make([]string, 0, len(schemas))
	for _, schema := range schemas {
		names = append(names, schema.Function.Name)
	}
	return names
}

func TestGetToolSchemasInactiveByteIdentical(t *testing.T) {
	t.Cleanup(func() { toolsearch.SetActive(nil) })
	toolsearch.SetActive(nil)

	te := &ToolExecutor{registry: createTestRegistry("b_tool", "a_tool", "mcp_x_y")}
	require.Nil(t, te.deferredTools(), "no executor set and no published set means the feature is inactive")

	// Both paths must reproduce the legacy arrays exactly: same schemas in
	// the same order as the registry's own emission.
	all := te.registry.GetOpenAITools()
	assert.Equal(t, all, te.GetToolSchemas())
	assert.Equal(t, all, te.GetToolSchemas(WithoutTools()))

	want := slices.DeleteFunc(slices.Clone(all), func(schema llms.Tool) bool {
		return schema.Function.Name == "a_tool"
	})
	assert.Equal(t, want, te.GetToolSchemas(WithoutTools("a_tool")))
}

func TestGetToolSchemasFiltersFinalAndAppendsPairSorted(t *testing.T) {
	te, set := newDeferredExecutor(t, "zeta_tool", "alpha_tool", "mcp_srv_one", "mcp_srv_two")
	require.True(t, set.IsDeferred("mcp_srv_one"))
	require.True(t, set.IsDeferred("mcp_srv_two"))

	schemas := te.GetToolSchemas()
	assert.Equal(t, []string{"alpha_tool", "zeta_tool", "search_tools", "call_tool"}, schemaNames(schemas))
	assert.Equal(t, toolsearch.SearchToolsDeclaration(), schemas[len(schemas)-2])
	assert.Equal(t, toolsearch.CallToolDeclaration(), schemas[len(schemas)-1])

	t.Run("empty eager registry yields a pair-only array", func(t *testing.T) {
		pairOnly, _ := newDeferredExecutor(t, "mcp_srv_one")
		assert.Equal(t, []string{"search_tools", "call_tool"}, schemaNames(pairOnly.GetToolSchemas()))
	})
}

func TestGetToolSchemasFilteredPathAppliesOptsAfterPair(t *testing.T) {
	te, _ := newDeferredExecutor(t, "alpha_tool", "mcp_srv_one")

	// Caller options apply after the pair append, so an explicit exclusion
	// can still remove a pair member (the wiki surface does exactly that).
	assert.Equal(
		t,
		[]string{"alpha_tool", "search_tools"},
		schemaNames(te.GetToolSchemas(WithoutTools("call_tool"))),
	)
	assert.Equal(
		t,
		[]string{"alpha_tool"},
		schemaNames(te.GetFilteredToolSchemas("search_tools", "call_tool")),
	)
}

func TestGetToolSchemasLiveEagerFollowsLateRegistration(t *testing.T) {
	te, set := newDeferredExecutor(t, "alpha_tool", "mcp_srv_one")

	require.NoError(t, te.registry.RegisterTool(&mockTool{name: "zeta_late"}))
	require.NoError(t, te.registry.RegisterTool(&mockTool{name: "mcp_srv_late"}))

	names := schemaNames(te.GetToolSchemas())
	// A late non-MCP registration and a late MCP registration both appear:
	// the eager portion is the live registry minus FINAL membership, and
	// FINAL is frozen, so a post-finalization MCP tool stays eager.
	assert.Equal(t, []string{"alpha_tool", "mcp_srv_late", "zeta_late", "search_tools", "call_tool"}, names)
	assert.False(t, set.IsDeferred("mcp_srv_late"), "FINAL never grows after finalization")
	_, ok := set.SnapshotDoc("mcp_srv_late")
	assert.False(t, ok, "the snapshot never picks up late registrations")
}

func TestRegistryStaysUnfilteredWhenActive(t *testing.T) {
	te, _ := newDeferredExecutor(t, "alpha_tool", "mcp_srv_one")

	// The registry surface is never filtered: the aletheia tool provider
	// reads ListTools/GetTool directly and keeps every MCP schema eager
	// there even while GetToolSchemas removes them.
	assert.Contains(t, te.registry.ListTools(), "mcp_srv_one")
	tool, err := te.GetTool("mcp_srv_one")
	require.NoError(t, err)
	assert.Equal(t, "mcp_srv_one", tool.Name())

	names := schemaNames(te.GetOpenAISchemas())
	assert.Contains(t, names, "mcp_srv_one")
}
