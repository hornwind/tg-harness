package toolsearch

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestScopeExclusionsPerScope(t *testing.T) {
	orch := []string{
		"agent",
		"aletheia_solve",
		"image_generation",
		"context_compaction",
		"orchestrator_status",
		"orchestrator_stop",
		"attach_files",
	}

	assert.Nil(t, ScopeExclusions(requeststate.ScopeMain, orch))

	// A missing scope marker is treated as Main by consumers; the
	// substitution must yield the same empty exclusion basis.
	scope, ok := requeststate.ToolScopeFromContext(context.Background())
	require.False(t, ok)
	if !ok {
		scope = requeststate.ScopeMain
	}
	assert.Nil(t, ScopeExclusions(scope, orch))

	assert.Equal(t, lightweight.SubagentExcludedTools, ScopeExclusions(requeststate.ScopeSubagentLeaf, orch))
	assert.Equal(t, lightweight.SubagentExcludedTools, ScopeExclusions(requeststate.ScopeCron, orch))
	assert.Equal(t, orch, ScopeExclusions(requeststate.ScopeOrchestrator, orch))
	assert.Equal(t, wikiScopeExclusions, ScopeExclusions(requeststate.ScopeWiki, orch))
	assert.Equal(t, []string{"execute_command", "shell_info"},
		ScopeExclusions(requeststate.ScopeSummarization, orch))

	assert.Nil(t, ScopeExclusions(requeststate.ToolScope(999), orch),
		"unknown scopes keep the nil exclusions default")

	for _, scope := range []requeststate.ToolScope{
		requeststate.ScopeMain,
		requeststate.ScopeSubagentLeaf,
		requeststate.ScopeOrchestrator,
		requeststate.ScopeCron,
	} {
		excluded := ScopeExclusions(scope, orch)
		assert.NotContains(t, excluded, "execute_command",
			"scope %d must keep native shell access", scope)
		assert.NotContains(t, excluded, "shell_info",
			"scope %d must keep native shell access", scope)
	}
}

func TestInheritedSummarizationScopeAppliesToNestedToolSearch(t *testing.T) {
	const readOnly = "mcp_docs_fixture"
	cfg := enabledCfg()
	cfg.ExtraDeferred = []string{"execute_command", "shell_info"}
	cfg.SearchResultBudgetBytes = ampleResultBudget
	view := newFakeRegistryView(
		ftool("execute_command", "Run a shell command.", simpleSchema),
		ftool("shell_info", "Report shell runtime status.", simpleSchema),
		ftool(readOnly, "Read shell documentation.", simpleSchema),
	)
	set := Finalize(cfg, DeriveCandidates(view, cfg), ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	require.ElementsMatch(t, []string{"execute_command", "shell_info", readOnly}, set.Eligible(requeststate.ScopeSubagentLeaf))

	search := NewSearchTool(set, nil, cfg, ampleResultBudget)
	exec := &nativeBridgeExecSpy{}
	bridge := NewCallTool(set, exec, staticResolver{
		"execute_command": true,
		"shell_info":      true,
		readOnly:          true,
	})
	ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeSummarization)
	for _, name := range []string{"child", "grandchild"} {
		ctx = requeststate.WithToolScope(InheritScope(ctx), requeststate.ScopeSubagentLeaf)
		t.Run(name, func(t *testing.T) {
			scope, ok := requeststate.ToolScopeFromContext(ctx)
			require.True(t, ok)
			assert.Equal(t, requeststate.ScopeSubagentLeaf, scope)

			out, err := search.Call(ctx, `{"query":"shell"}`)
			require.NoError(t, err)
			searchResult := decodeSearchOut(t, out)
			require.True(t, searchResult.OK)
			assert.Equal(t, []string{readOnly}, toolNames(searchResult))

			for _, target := range cfg.ExtraDeferred {
				out, err := bridge.Call(ctx, callInput(t, target, `{}`))
				require.NoError(t, err)
				result := decodeCallOut(t, out)
				require.False(t, result.OK)
				require.NotNil(t, result.Error)
				assert.Equal(t, callErrorCodeExcluded, result.Error.Code)
			}
			require.Empty(t, exec.calls)
		})
	}

	out, err := bridge.Call(ctx, callInput(t, readOnly, `{}`))
	require.NoError(t, err)
	assert.True(t, decodeCallOut(t, out).OK)
	assert.Equal(t, []string{readOnly}, exec.calls)
}

// TestNeverDeferrableMatchesSpecList pins the exact 25-name guard set so any
// addition or removal is a conscious decision.
func TestNeverDeferrableMatchesSpecList(t *testing.T) {
	want := []string{
		"delegate_task",
		"TaskCreate",
		"TaskGet",
		"TaskList",
		"TaskUpdate",
		"agent",
		"orchestrator_status",
		"orchestrator_stop",
		"schedule_reminder",
		"load_skill",
		"search_tools",
		"call_tool",
		"context_compaction",
		"attach_files",
		"send_message", "send_sticker",
		"image_generation",
		"aletheia_solve",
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
	assert.Equal(t, want, neverDeferrableTools)
}
