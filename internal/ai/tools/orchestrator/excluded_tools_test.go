package orchestrator

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
)

// TestExcludedToolsAccessor pins the exported exclusion-set accessor: it
// returns the exact sixteen-name set as a clone, so a caller mutating the
// returned slice cannot change the package state.
func TestExcludedToolsAccessor(t *testing.T) {
	want := []string{
		"agent",
		"aletheia_solve",
		"image_generation",
		"context_compaction",
		"orchestrator_status",
		"orchestrator_stop",
		"attach_files", "send_message", "send_sticker",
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

	got := ExcludedTools()
	assert.Equal(t, want, got)

	got[0] = "mutated"
	assert.Equal(t, want, orchestratorExcludedTools, "mutating the returned clone must not affect the package list")
}

// TestExcludedToolsAccessor_DelegatedGraphTools pins the exported accessor
// with the graph-tools switch on: the clone keeps the seven non-graph names
// and omits every graph name, while the package list itself is unchanged.
func TestExcludedToolsAccessor_DelegatedGraphTools(t *testing.T) {
	setAllowDelegated(t, true)

	got := ExcludedTools()

	assert.ElementsMatch(t, []string{
		"agent",
		"aletheia_solve",
		"image_generation",
		"context_compaction",
		"orchestrator_status",
		"orchestrator_stop",
		"attach_files", "send_message", "send_sticker",
	}, got)
	for _, name := range graphtools.ToolNames() {
		assert.NotContains(t, got, name)
	}
	assert.Contains(t, orchestratorExcludedTools, "add_memory", "the package list must stay unchanged")
}
