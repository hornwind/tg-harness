package toolsearch_test

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/mark3labs/mcp-go/mcp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/mcpintegration"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
)

// Fixture identity shared by every subtest below. The parameter names under
// test (credentials_reference, output_stream, deadline_margin) share no token
// with these name or description tokens, and none of their query tokens is a
// prefix of a name token, so a parameter-only query matches nothing until the
// collector actually indexes the parameter.
const (
	fixtureToolName    = "mcp_fixture__vault"
	fixtureDescription = "Fixture tool for adapter path coverage"
)

// newMCPFixtureExecutor builds a real tool executor with the tool-search
// feature disabled at construction time, registers the fixture adapters, and
// restores the global config, active set, and registry afterwards. Cleanups
// are registered on t, so a subtest-scoped t scopes the restore to that
// subtest.
func newMCPFixtureExecutor(t *testing.T, adapters ...*mcpintegration.MCPToolAdapter) *tools.ToolExecutor {
	t.Helper()
	prev := config.GetConfig()
	fresh := config.Config{}
	if prev != nil {
		fresh = *prev
	}
	fresh.ToolSearch = config.ToolSearchConfig{}
	config.SetConfig(&fresh)
	t.Cleanup(func() { config.SetConfig(prev) })
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	executor, err := tools.NewToolExecutor(integRepo{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	for _, adapter := range adapters {
		require.NoError(t, executor.RegisterTool(adapter))
	}
	t.Cleanup(func() {
		registry := tools.GetLangChainToolRegistry()
		for _, adapter := range adapters {
			_ = registry.RemoveTool(adapter.Name())
		}
	})
	toolsearch.SetActive(nil)
	return executor
}

// TestIntegration_MCPAdapterParamDiscovery_ThroughSearch proves end to end
// that a JSON-decoded MCP tool flowing through the real adapter is findable
// by a parameter-only query when the parameter lives exclusively under
// $defs or oneOf, or arrives as a []string required entry. The adapter wraps
// a zero-value client: only schema and corpus work happen, never a live MCP
// call. Exact-name recovery and repeated-collection determinism are pinned
// alongside.
func TestIntegration_MCPAdapterParamDiscovery_ThroughSearch(t *testing.T) {
	rows := []struct {
		name  string
		query string
		tool  mcp.Tool
	}{
		{
			name:  "parameter under $defs only",
			query: "credentials_reference",
			tool: mcp.Tool{
				Name:        fixtureToolName,
				Description: fixtureDescription,
				RawInputSchema: json.RawMessage(`{
					"type": "object",
					"properties": {"region": {"type": "string"}},
					"$defs": {
						"credential_spec": {
							"type": "object",
							"properties": {"credentials_reference": {"type": "string"}},
							"required": ["credentials_reference"]
						}
					}
				}`),
			},
		},
		{
			name:  "parameter under oneOf only",
			query: "output_stream",
			tool: mcp.Tool{
				Name:        fixtureToolName,
				Description: fixtureDescription,
				RawInputSchema: json.RawMessage(`{
					"type": "object",
					"properties": {"region": {"type": "string"}},
					"oneOf": [
						{
							"type": "object",
							"properties": {"output_stream": {"type": "string"}},
							"required": ["output_stream"]
						},
						{"type": "null"}
					]
				}`),
			},
		},
		{
			// A JSON-array required in raw JSON decodes to []any, which the
			// collector already indexes; the []string shape reaches the
			// schema map only through the structured InputSchema path, which
			// assigns the slice verbatim.
			name:  "required as string slice",
			query: "deadline_margin",
			tool: mcp.Tool{
				Name:        fixtureToolName,
				Description: fixtureDescription,
				InputSchema: mcp.ToolInputSchema{
					Type:       "object",
					Properties: map[string]any{"region": map[string]any{"type": "string"}},
					Required:   []string{"deadline_margin"},
				},
			},
		},
	}

	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			adapter := mcpintegration.NewMCPToolAdapter(&mcpintegration.MCPClient{}, row.tool)
			executor := newMCPFixtureExecutor(t, adapter)

			cfg := config.ToolSearchConfig{Enabled: true, SearchResultBudgetBytes: 32768}
			cands := toolsearch.DeriveCandidates(executor, cfg)
			set := toolsearch.Finalize(cfg, cands, toolsearch.ResolvedSummaries{}, nil)
			require.NotNil(t, set)
			toolsearch.SetActive(set)
			tool := toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

			names := func(payload integSearchResult) []string {
				list := make([]string, 0, len(payload.Tools))
				for _, entry := range payload.Tools {
					list = append(list, entry["name"].(string))
				}
				return list
			}

			// Parameter-only query: the parameter tokens exist only under
			// the extended collection shapes.
			out, err := tool.Call(t.Context(), fmt.Sprintf(`{"query": %q}`, row.query))
			require.NoError(t, err)
			payload := decodeSearch(t, out)
			require.True(t, payload.OK)
			assert.Equal(t, []string{adapter.Name()}, names(payload))

			// Exact-name recovery: the composed registry name still hits
			// the case-sensitive fast path.
			out, err = tool.Call(t.Context(), fmt.Sprintf(`{"query": %q}`, adapter.Name()))
			require.NoError(t, err)
			payload = decodeSearch(t, out)
			require.True(t, payload.OK)
			assert.Equal(t, []string{adapter.Name()}, names(payload))

			// Repeated derivation through the exported constructor yields
			// identical ParamNames.
			pick := func(list []toolsearch.CandidateMeta) toolsearch.CandidateMeta {
				for _, cand := range list {
					if cand.Name == adapter.Name() {
						return cand
					}
				}
				require.FailNowf(t, "candidate missing", "deferred candidate %s was not derived", adapter.Name())
				return toolsearch.CandidateMeta{}
			}
			first := pick(cands)
			second := pick(toolsearch.DeriveCandidates(executor, cfg))
			firstDoc := toolsearch.NewToolDoc(first.Name, first.Description, first.Parameters)
			secondDoc := toolsearch.NewToolDoc(second.Name, second.Description, second.Parameters)
			assert.Equal(t, firstDoc.ParamNames, secondDoc.ParamNames)
			assert.Contains(t, firstDoc.ParamNames, row.query)
		})
	}
}
