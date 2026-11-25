package delegatetask

import (
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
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

	req, err := buildLeafRequest(constructionFork, schemas, okBackendAccessor(), lightweight.SubagentExcludedTools)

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

	req, err := buildLeafRequest(constructionIsolated, schemas, okBackendAccessor(), lightweight.SubagentExcludedTools)

	require.NoError(t, err)
	got := toolNames(req.Tools)
	for _, name := range graphToolNames {
		assert.NotContains(t, got, name)
	}
	assert.Contains(t, got, "get_weather")
	assert.Contains(t, got, "read_file")
}

// TestGraphTools_ForkGuardRejectsEveryCall pins the fork execution
// boundary: the schemas stay visible for prefix parity, but the fork-only
// name guard rejects a Call to each graph name with the actionable error
// before the wrapped executor runs.
func TestGraphTools_ForkGuardRejectsEveryCall(t *testing.T) {
	inner := &guardRecordingExecutor{}
	got := leafExecutorFor(constructionFork, inner, lightweight.SubagentExcludedTools, "delegate_task chat 42")

	for _, name := range graphToolNames {
		_, err := got.ProcessToolCall(t.Context(), llms.ToolCall{
			ID:           "c1",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
		})
		require.Errorf(t, err, "graph tool %s must be rejected in a fork leaf", name)
		assert.Contains(t, err.Error(), name)
		assert.Contains(t, err.Error(), "not available inside a subagent session")
	}
	assert.Empty(t, inner.calls, "graph tool calls must never reach the wrapped executor")
}
