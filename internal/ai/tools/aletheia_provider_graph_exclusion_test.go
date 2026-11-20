package tools

import (
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestAletheiaProvider_GraphToolsExcluded pins the Aletheia tool provider
// boundary: the graph memory tool names never reach the verification loop's
// agents, while a control fixture registered alongside them survives.
func TestAletheiaProvider_GraphToolsExcluded(t *testing.T) {
	setupTestConfig()

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)

	graphNames := []string{
		"add_memory",
		"search_nodes",
		"search_memory_facts",
		"get_episodes",
		"delete_entity_edge",
		"get_episode_entities",
		"delete_episode",
		"add_triplet",
		"delete_entity_node",
	}
	fixtures := append(slices.Clone(graphNames), "aletheia_probe_tool")
	for _, name := range fixtures {
		err := executor.registry.RegisterTool(&mockLangChainTool{name: name, description: "provider fixture"})
		require.NoErrorf(t, err, "registering fixture %s", name)
		t.Cleanup(func() {
			require.NoError(t, executor.registry.RemoveTool(name))
		})
	}

	names := make([]string, 0)
	for _, tool := range executor.aletheiaTools() {
		names = append(names, tool.Name())
	}

	for _, name := range graphNames {
		assert.NotContains(t, names, name)
	}
	assert.Contains(t, names, "aletheia_probe_tool")
}
