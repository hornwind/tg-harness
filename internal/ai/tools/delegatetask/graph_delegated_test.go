package delegatetask

import (
	"fmt"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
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
		constructionIsolated, schemas, okBackendAccessor(),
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

// TestGraphTools_DelegatedSwitchOn_ForkGuardPassesGraphCalls pins the
// switch-on fork execution boundary: the guard no longer rejects the graph
// names, so they reach the wrapped executor, while every other excluded
// name is still rejected before it.
func TestGraphTools_DelegatedSwitchOn_ForkGuardPassesGraphCalls(t *testing.T) {
	setAllowDelegated(t, true)
	inner := &guardRecordingExecutor{}
	got := leafExecutorFor(
		constructionFork, inner,
		forkGuardExcludedTools(leafExcludedTools(graphtools.DelegatedAllowed())),
		"delegate_task chat 42",
	)

	for _, name := range graphToolNames {
		result, err := got.ProcessToolCall(t.Context(), llms.ToolCall{
			ID:           "c1",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
		})
		require.NoError(t, err, "graph tool %s must pass the fork guard when the switch is on", name)
		assert.Equal(t, "allowed", result)
	}
	assert.Equal(t, graphToolNames, inner.calls, "every graph call must reach the wrapped executor")

	// Fork mode is allowed to execute image_generation directly.
	inner.calls = nil
	result, err := got.ProcessToolCall(t.Context(), llms.ToolCall{
		ID:           "c-image",
		FunctionCall: &llms.FunctionCall{Name: "image_generation", Arguments: "{}"},
	})
	require.NoError(t, err, "fork mode must allow a direct image_generation call")
	assert.Equal(t, "allowed", result)
	assert.Equal(t, []string{"image_generation"}, inner.calls)

	// A literal list, not the helper under test: an empty helper result would
	// otherwise make this half pass without checking anything.
	nonGraphExcluded := []string{
		"delegate_task", "agent", "orchestrator_status", "orchestrator_stop",
		"aletheia_solve", "context_compaction", "attach_files",
	}
	inner.calls = nil
	for _, name := range nonGraphExcluded {
		_, err := got.ProcessToolCall(t.Context(), llms.ToolCall{
			ID:           "c2",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
		})
		require.Error(t, err, "excluded tool %s must stay rejected", name)
		assert.Contains(t, err.Error(), name)
		assert.Contains(t, err.Error(), "not available inside a subagent session")
	}
	assert.Empty(t, inner.calls, "an excluded name must never reach the wrapped executor")
}

// TestDelegateTaskTool_Description_OmitsGraphToolsWhenDelegated pins the
// prose: with the switch on the graph tools are available to the leaf, so
// the description must stop advertising them as excluded.
func TestDelegateTaskTool_Description_OmitsGraphToolsWhenDelegated(t *testing.T) {
	setAllowDelegated(t, true)

	desc := NewDelegateTaskTool(&mockSchemaProvider{}).Description()

	for _, name := range graphToolNames {
		assert.NotContains(t, desc, name)
	}
	expectedSentence := fmt.Sprintf("The sub-agent has access to most tools (except %s).", strings.Join(leafExcludedTools(true), ", "))
	assert.Contains(t, desc, expectedSentence)
}
