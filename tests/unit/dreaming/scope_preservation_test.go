package dreaming_test

import (
	"context"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/dreaming"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// dreamingAllowlist is the exact execution surface the dreaming graph agent
// is advertised: the nine graph-memory tools plus sequentialthinking.
var dreamingAllowlist = append(slices.Clone(graphtools.ToolNames()), "sequentialthinking")

// publishDeferredFixture builds a real deferred set holding exactly the given
// names through the exported Finalize path and publishes it process-wide, so
// the dreaming exclusion case reads a live corpus rather than nil.
func publishDeferredFixture(t *testing.T, names ...string) {
	t.Helper()
	cfg := config.DefaultToolSearchConfig()
	cfg.Enabled = true
	cfg.SchemaBudgetBytes = 1 << 20
	cfg.SearchResultBudgetBytes = 1 << 20
	cands := make([]toolsearch.CandidateMeta, 0, len(names))
	for _, name := range names {
		cands = append(cands, toolsearch.CandidateMeta{
			Name:        name,
			Description: "a deferred fixture tool",
			Parameters:  map[string]any{"type": "object"},
		})
	}
	set := toolsearch.Finalize(cfg, cands, nil, nil)
	require.NotNil(t, set, "the fixture corpus must finalize into a deferred set")
	toolsearch.SetActive(set)
	t.Cleanup(func() { toolsearch.SetActive(nil) })
}

// TestScopePreservationMainLeafCronUnchanged is the integration-level scope
// matrix with the full dreaming surface present: the nine real graph tools
// registered on a real executor and the dreaming envelope composed over them.
// It pins that main, leaf, and cron keep their pre-dreaming exclusions, guard
// admissions, and graph-tool access, and that dreaming is the first and only
// non-main surface that both sees and executes graph schemas.
func TestScopePreservationMainLeafCronUnchanged(t *testing.T) {
	installTestConfig(t)
	seams := newFakeMemory()
	executor := newGraphExecutor(t, seams)
	envelope, err := dreaming.ComposeEnvelope(executor, "dreaming scope preservation")
	require.NoError(t, err, "the full dreaming surface composes")

	corpus := []string{"mcp_dreaming_fixture", "mcp_fs_search"}
	publishDeferredFixture(t, corpus...)

	const chatID = int64(424242)
	scopeCtx := func(scope requeststate.ToolScope) context.Context {
		ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
		return requeststate.WithToolScope(ctx, scope)
	}
	searchCall := llms.ToolCall{
		ID:   "call_search",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "search_nodes",
			Arguments: `{"query":"alice"}`,
		},
	}

	// Exclusions identical to the pre-dreaming pins: main has none, leaf and
	// cron share the one canonical subagent list, and dreaming excludes the
	// live deferred corpus while main keeps it eligible.
	assert.Nil(t, toolsearch.ScopeExclusions(requeststate.ScopeMain, nil))
	assert.Equal(t, lightweight.SubagentExcludedTools, toolsearch.ScopeExclusions(requeststate.ScopeSubagentLeaf, nil))
	assert.Equal(t, lightweight.SubagentExcludedTools, toolsearch.ScopeExclusions(requeststate.ScopeCron, nil))
	assert.Equal(t, toolsearch.ScopeExclusions(requeststate.ScopeSubagentLeaf, nil), toolsearch.ScopeExclusions(requeststate.ScopeCron, nil),
		"cron matches the leaf list exactly, as before dreaming")
	assert.Equal(t, corpus, toolsearch.ScopeExclusions(requeststate.ScopeDreaming, nil))
	assert.True(t, toolsearch.ActiveSet().IsEligible("mcp_dreaming_fixture", requeststate.ScopeMain))
	assert.False(t, toolsearch.ActiveSet().IsEligible("mcp_dreaming_fixture", requeststate.ScopeDreaming))
	for _, name := range graphtools.ToolNames() {
		assert.Contains(t, lightweight.SubagentExcludedTools, name, "leaf and cron never see graph schemas")
	}

	// Dreaming sees exactly the allowlist schemas, no more.
	schemaNames := make([]string, 0, len(envelope.Schemas))
	for _, schema := range envelope.Schemas {
		require.NotNil(t, schema.Function)
		schemaNames = append(schemaNames, schema.Function.Name)
	}
	assert.Equal(t, slices.Sorted(slices.Values(dreamingAllowlist)), slices.Sorted(slices.Values(schemaNames)))

	// Execution matrix: main and dreaming reach the memory seam; the leaf and
	// cron guards refuse the graph name before any seam call.
	mainBefore := len(seams.callsNamed("search_nodes"))
	_, err = executor.ProcessToolCall(scopeCtx(requeststate.ScopeMain), searchCall)
	require.NoError(t, err, "main executes graph tools unchanged")
	assert.Len(t, seams.callsNamed("search_nodes"), mainBefore+1)

	_, err = envelope.Executor.ProcessToolCall(dreaming.BindContext(t.Context(), chatID), searchCall)
	require.NoError(t, err, "dreaming executes graph tools through its envelope")
	assert.Len(t, seams.callsNamed("search_nodes"), mainBefore+2)

	for _, scope := range []requeststate.ToolScope{requeststate.ScopeSubagentLeaf, requeststate.ScopeCron} {
		guard := lightweight.NewSubagentGuard(executor, lightweight.SubagentExcludedTools, "scope-preservation")
		_, guardErr := guard.ProcessToolCall(scopeCtx(scope), searchCall)
		require.Error(t, guardErr, "leaf and cron guards refuse graph tools")
		assert.Contains(t, guardErr.Error(), "not available inside a subagent session")
	}
	assert.Len(t, seams.callsNamed("search_nodes"), mainBefore+2, "leaf and cron never reached the seam")

	// The remaining non-main surfaces are refused at the tool scope guard, so
	// dreaming stays the only non-main surface that executes a graph schema.
	for _, scope := range []requeststate.ToolScope{requeststate.ScopeWiki, requeststate.ScopeOrchestrator} {
		_, scopeErr := executor.ProcessToolCall(scopeCtx(scope), searchCall)
		require.Error(t, scopeErr, "a non-main, non-dreaming surface cannot execute graph tools")
		assert.Contains(t, scopeErr.Error(), "search_nodes rejected")
	}
	assert.Len(t, seams.callsNamed("search_nodes"), mainBefore+2)

	// The dreaming guard denies a registered name outside the allowlist (the
	// full-registry complement), while main still sees it.
	var denied string
	for _, name := range executor.ListTools() {
		if !slices.Contains(dreamingAllowlist, name) {
			denied = name
			break
		}
	}
	require.NotEmpty(t, denied, "the executor registers tools outside the dreaming allowlist")
	deniedCall := llms.ToolCall{
		ID:           "call_denied",
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: denied, Arguments: "{}"},
	}
	_, err = envelope.Executor.ProcessToolCall(dreaming.BindContext(t.Context(), chatID), deniedCall)
	require.Error(t, err, "the dreaming guard denies the allowlist complement")
	assert.Contains(t, err.Error(), "not available inside a subagent session")
	assert.True(t, slices.Contains(executor.ListTools(), denied), "main keeps the name registered")
}
