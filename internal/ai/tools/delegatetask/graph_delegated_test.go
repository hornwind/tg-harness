package delegatetask

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// setAllowDelegated installs the graph-tools delegated switch on a shallow
// copy of the installed root config (a zero config when none is installed),
// leaving every other section untouched, and restores the previous config on
// cleanup. The switch is global state, so tests that use it must not run in
// parallel.
func setAllowDelegated(t *testing.T, enabled bool) {
	t.Helper()
	prev := config.GetConfig()
	next := config.Config{}
	if prev != nil {
		next = *prev
	}
	next.GraphMemory.AllowDelegated = enabled
	config.SetConfig(&next)
	t.Cleanup(func() { config.SetConfig(prev) })
}

// TestGraphTools_DelegatedSwitchOn_IsolatedKeepsSchemas pins the switch-on
// isolated construction: the graph names stay in the leaf toolset while
// every other excluded name is still filtered out.
func TestGraphTools_DelegatedSwitchOn_IsolatedKeepsSchemas(t *testing.T) {
	setAllowDelegated(t, true)
	schemas := &mockSchemaProvider{tools: seededSortedTools()}

	req, err := buildLeafRequest(
		constructionIsolated, Parent{Tools: schemas.tools}, okBackendAccessor(),
		leafExcludedTools(graphtools.DelegatedAllowed()),
	)
	require.NoError(t, err)

	got := toolNames(req.Tools)
	for _, name := range graphToolNames {
		assert.Contains(t, got, name)
	}
	for _, name := range leafExcludedTools(true) {
		assert.NotContains(t, got, name)
	}
	assert.Equal(t, []string{
		"add_memory", "add_triplet", "delete_entity_edge", "delete_entity_node",
		"delete_episode", "get_episode_entities", "get_episodes",
		"get_weather", "read_file",
		"search_memory_facts", "search_nodes",
	}, got, "the seeded registry minus the eight names that stay excluded, in registry order")
}
