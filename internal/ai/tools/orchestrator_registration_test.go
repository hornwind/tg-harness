package tools

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// stoppable lets the test shut down the orchestrator's sweeper goroutine
// after registration; the agent tool owns it.
type stoppable interface {
	Stop()
}

// TestOrchestratorTools_Registered verifies the three orchestrator-surface
// tools are registered by initializeTools with exact-match names, that the
// legacy "Agent" name stays unregistered (no alias, no dual registration),
// and that the tool's sweeper lifecycle is live (the constructed tool can
// be stopped cleanly).
func TestOrchestratorTools_Registered(t *testing.T) {
	setupTestConfig()

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)

	for _, name := range []string{"delegate_task", "agent", "orchestrator_status", "orchestrator_stop"} {
		tool, lookupErr := executor.registry.GetTool(name)
		require.NoErrorf(t, lookupErr, "tool %s must be registered", name)
		assert.Equal(t, name, tool.Name())
	}

	_, err = executor.registry.GetTool("Agent")
	assert.ErrorIs(t, err, ErrToolNotFound, "the legacy Agent name must not resolve")

	// The agent tool registration started the sweeper; stopping the tool
	// terminates it cleanly, proving the goroutine was running.
	agentTool, lookupErr := executor.registry.GetTool("agent")
	require.NoError(t, lookupErr)
	orch, ok := agentTool.(stoppable)
	require.True(t, ok, "the orchestrator tool must expose its lifecycle")
	assert.NotPanics(t, orch.Stop)
}

// TestOrchestratorToolset_ExclusionMatrix builds the session toolset through
// the real registry and asserts the containment matrix end-to-end: the
// excluded names are absent while delegate_task - the delegation channel -
// is present. The graph memory names are registered as fixtures first, so
// their absence is the filter's doing, not an empty registry.
func TestOrchestratorToolset_ExclusionMatrix(t *testing.T) {
	setupTestConfig()

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)

	agentTool, lookupErr := executor.registry.GetTool("agent")
	require.NoError(t, lookupErr)
	if orch, ok := agentTool.(stoppable); ok {
		defer orch.Stop()
	}

	for _, name := range []string{
		"add_memory",
		"search_nodes",
		"search_memory_facts",
		"get_episodes",
		"delete_entity_edge",
		"get_episode_entities",
		"delete_episode",
		"add_triplet",
		"delete_entity_node",
	} {
		require.NoErrorf(t, executor.registry.RegisterTool(&mockLangChainTool{name: name, description: "graph fixture"}),
			"registering fixture %s", name)
		t.Cleanup(func() { _ = executor.registry.RemoveTool(name) })
	}

	excluded := []string{
		"agent",
		"aletheia_solve",
		"image_generation",
		"context_compaction",
		"orchestrator_status",
		"orchestrator_stop",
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
	schemas := executor.GetFilteredToolSchemas(excluded...)

	names := make(map[string]bool, len(schemas))
	for _, schema := range schemas {
		if schema.Function != nil {
			names[schema.Function.Name] = true
		}
	}

	assert.True(t, names["delegate_task"],
		"the orchestrator toolset must include delegate_task - it is the delegation channel")
	for _, name := range excluded {
		assert.False(t, names[name], "the orchestrator toolset must exclude %s", name)
	}
}
