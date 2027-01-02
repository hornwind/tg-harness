package delegatetask

import (
	"testing"

	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// graphToolNames are the graph memory tool names; every visibility assertion
// below iterates this exact set.
var graphToolNames = []string{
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

// TestGraphTools_ForkKeepsSchemasForPrefixParity pins the fork exception:
// a real fork renders the full, unfiltered schema array so the shared token
// prefix with the main conversation stays byte-identical, so every graph
// name remains visible in fork prompts.
func TestGraphTools_ForkKeepsSchemasForPrefixParity(t *testing.T) {
	schemas := &mockSchemaProvider{tools: seededSortedTools()}

	req, err := buildLeafRequest(constructionFork, Parent{Tools: schemas.tools}, okBackendAccessor(), lightweight.SubagentExcludedTools)

	require.NoError(t, err)
	assert.Equal(t, toolNames(schemas.GetFilteredToolSchemas()), toolNames(req.Tools),
		"fork mode: the full unfiltered array, same membership and order as the main path")
	for _, name := range graphToolNames {
		assert.Contains(t, toolNames(req.Tools), name)
	}
}

// TestGraphTools_IsolatedLeafOmitsSchemas pins the isolated construction:
// the shared exclusion list carries the graph names, so isolated leaf
// prompts never see their schemas while control fixtures survive.
func TestGraphTools_IsolatedLeafOmitsSchemas(t *testing.T) {
	schemas := &mockSchemaProvider{tools: seededSortedTools()}

	req, err := buildLeafRequest(constructionIsolated, Parent{Tools: schemas.tools}, okBackendAccessor(), lightweight.SubagentExcludedTools)

	require.NoError(t, err)
	got := toolNames(req.Tools)
	for _, name := range graphToolNames {
		assert.NotContains(t, got, name)
	}
	assert.Contains(t, got, "get_weather")
	assert.Contains(t, got, "read_file")
}
