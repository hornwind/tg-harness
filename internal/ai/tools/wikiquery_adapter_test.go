package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// wikiExclusionBasis returns the exclusion list wiki agents pass to their
// tool provider: the shared wiki scope exclusion basis, identical to the
// list the query surface passes at spawn time.
func wikiExclusionBasis() []string {
	return toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil)
}

// newWikiAdapterRig builds an executor over a private registry with the
// deferred-tool feature ACTIVE and FINAL nonempty: both MCP-shaped fixtures
// are FINAL members and the discovery pair is registered after
// finalization, mirroring production startup wiring.
//
// Mutation pin: routing the adapter's schema view through the executor's
// deferral-filtered path (delegating to GetToolSchemas internally) drops
// every FINAL member and appends the pair, failing the visibility and
// no-pair assertions below.
func newWikiAdapterRig(t *testing.T) *ToolExecutor {
	t.Helper()
	te := newStartupExecutor(t,
		"alpha_builtin",
		"mcp_fake__reader",
		"mcp_lightpanda_goto",
		"execute_command",
		"shell_info",
	)

	cfg := config.ToolSearchConfig{Enabled: true}
	set := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(te, cfg), toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	require.True(t, set.IsDeferred("mcp_fake__reader"))
	require.True(t, set.IsDeferred("mcp_lightpanda_goto"))
	toolsearch.SetActive(set)

	require.NoError(t, te.registry.RegisterTool(pairTool{inner: toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), cfg, set.EffectiveResultBudget())}))
	require.NoError(t, te.registry.RegisterTool(pairTool{inner: toolsearch.NewCallTool(set, te, registryNameResolver{executor: te})}))
	return te
}

// filterSchemas applies an exclusion set to a schema enumeration, skipping
// entries without a function definition, exactly the way the wiki surfaces
// filter their declarations.
func filterSchemas(schemas []llms.Tool, excluded map[string]bool) []llms.Tool {
	filtered := make([]llms.Tool, 0, len(schemas))
	for _, schema := range schemas {
		if schema.Function != nil && !excluded[schema.Function.Name] {
			filtered = append(filtered, schema)
		}
	}
	return filtered
}

func exclusionSet(names []string) map[string]bool {
	excluded := make(map[string]bool, len(names))
	for _, name := range names {
		excluded[name] = true
	}
	return excluded
}

func TestWikiQueryAdapter_SchemaViewIsLiveRegistryMinusExclusions(t *testing.T) {
	t.Run("active set: deferred member outside the exclusions stays visible", func(t *testing.T) {
		te := newWikiAdapterRig(t)

		got := NewWikiQueryProvider(te).GetFilteredToolSchemas(wikiExclusionBasis()...)

		names := schemaNames(got)
		assert.Contains(t, names, "mcp_fake__reader",
			"a FINAL member outside the wiki exclusions must stay visible as an eager native declaration")
		assert.NotContains(t, names, "mcp_lightpanda_goto",
			"a FINAL member named in the wiki exclusions must be absent")
		assert.NotContains(t, names, "execute_command",
			"the native shell tool is registered but must be absent from the wiki schema view")
		assert.NotContains(t, names, "shell_info",
			"the native shell tool is registered but must be absent from the wiki schema view")
		assert.NotContains(t, names, "search_tools",
			"the adapter must not append the discovery pair even though the set is active and the pair is registered")
		assert.NotContains(t, names, "call_tool",
			"the adapter must not append the discovery pair even though the set is active and the pair is registered")

		want := filterSchemas(te.registry.GetOpenAITools(), exclusionSet(wikiExclusionBasis()))
		assert.Equal(t, schemaNames(want), names,
			"the view must equal the live registry enumeration manually filtered by the same exclusions, order preserved")
	})

	t.Run("disabled feature: view equals the bare registry minus exclusions", func(t *testing.T) {
		te := newStartupExecutor(t, "alpha_builtin", "mcp_fake__reader", "execute_command", "shell_info")
		toolsearch.SetActive(nil)

		got := NewWikiQueryProvider(te).GetFilteredToolSchemas(wikiExclusionBasis()...)
		names := schemaNames(got)
		assert.Contains(t, names, "mcp_fake__reader")
		assert.NotContains(t, names, "execute_command")
		assert.NotContains(t, names, "shell_info")

		want := filterSchemas(te.registry.GetOpenAITools(), exclusionSet(wikiExclusionBasis()))
		assert.Equal(t, want, got,
			"with no deferred members the adapter's array must be byte-identical to the filtered registry emission")
	})
}

func TestWikiQueryAdapter_NeverEngagesDeferralPath(t *testing.T) {
	te := newWikiAdapterRig(t)

	withSet := NewWikiQueryProvider(te).GetFilteredToolSchemas(wikiExclusionBasis()...)

	active := toolsearch.ActiveSet()
	toolsearch.SetActive(nil)
	withoutSet := NewWikiQueryProvider(te).GetFilteredToolSchemas(wikiExclusionBasis()...)
	toolsearch.SetActive(active)

	withJSON, err := json.Marshal(schemaNames(withSet))
	require.NoError(t, err)
	withoutJSON, err := json.Marshal(schemaNames(withoutSet))
	require.NoError(t, err)
	assert.JSONEq(t, string(withoutJSON), string(withJSON),
		"the adapter's view must not depend on deferred-set activity at all")

	for _, schema := range withSet {
		if schema.Function == nil {
			continue
		}
		assert.False(t, isDiscoveryPairName(schema.Function.Name),
			"no discovery-pair declaration may appear in the adapter's view")
	}
}

// countingFixture records its invocations and returns a fixed JSON result.
type countingFixture struct {
	name  string
	calls int
}

func (f *countingFixture) Name() string { return f.name }
func (f *countingFixture) Description() string {
	return fmt.Sprintf("Fixture tool %s returns a fixed payload.", f.name)
}
func (f *countingFixture) Call(_ context.Context, _ string) (string, error) {
	f.calls++
	return `{"ran": true}`, nil
}
func (f *countingFixture) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        f.name,
			Description: f.Description(),
		},
	}
}
func (f *countingFixture) ValidateParameters(_ map[string]any) error { return nil }
func (f *countingFixture) HasRequestScopedState() bool               { return false }

func TestWikiQueryAdapter_DispatchDelegatesToExecutor(t *testing.T) {
	te := newStartupExecutor(t)
	fixture := &countingFixture{name: "capture_fixture"}
	require.NoError(t, te.registry.RegisterTool(fixture))

	adapter := NewWikiQueryProvider(te)
	tc := llms.ToolCall{
		ID:           "call-1",
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: fixture.name, Arguments: "{}"},
	}

	gotVal, gotErr := adapter.ProcessToolCall(t.Context(), tc)
	require.NoError(t, gotErr)
	assert.Equal(t, 1, fixture.calls, "the adapter must dispatch to the wrapped tool exactly once")

	wantVal, wantErr := te.ProcessToolCall(t.Context(), tc)
	require.NoError(t, wantErr)
	assert.Equal(t, 2, fixture.calls, "the comparison call runs the tool a second time")
	assert.Equal(t, wantVal, gotVal, "the adapter must preserve the executor's decode-once result handling")

	missing := llms.ToolCall{FunctionCall: &llms.FunctionCall{Name: "missing_tool", Arguments: "{}"}}
	_, adapterErr := adapter.ProcessToolCall(t.Context(), missing)
	_, executorErr := te.ProcessToolCall(t.Context(), missing)
	require.Error(t, adapterErr)
	assert.Equal(t, executorErr.Error(), adapterErr.Error(),
		"the adapter must preserve the executor's error text for an unknown tool name")
}
