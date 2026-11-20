package query

import (
	"context"
	"slices"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// recordingProvider captures the exclusion list spawnQueryAgent applies and
// filters its fixture the way every provider implementation does.
type recordingProvider struct {
	mu       sync.Mutex
	excludes [][]string
	fixture  []llms.Tool
	filtered []llms.Tool
}

func (p *recordingProvider) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.excludes = append(p.excludes, slices.Clone(excludeTools))
	excluded := make(map[string]bool, len(excludeTools))
	for _, name := range excludeTools {
		excluded[name] = true
	}
	filtered := make([]llms.Tool, 0, len(p.fixture))
	for _, tool := range p.fixture {
		if tool.Function != nil && !excluded[tool.Function.Name] {
			filtered = append(filtered, tool)
		}
	}
	p.filtered = filtered
	return filtered
}

func (p *recordingProvider) ProcessToolCall(_ context.Context, _ llms.ToolCall) (interface{}, error) {
	return "unused", nil
}

func (p *recordingProvider) capturedExcludes() [][]string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([][]string(nil), p.excludes...)
}

func (p *recordingProvider) lastFiltered() []llms.Tool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]llms.Tool(nil), p.filtered...)
}

// TestToolSearchPairExcluded pins the query-side mirror: the local exclusion
// list carries both pair names, the spawn-time list equals the shared wiki
// exclusion basis (which the toolsearch external pin proves equal to
// toolprovider.DefaultExcludedTools), and the query agent's declarations
// never include the pair.
func TestToolSearchPairExcluded(t *testing.T) {
	assert.Contains(t, queryExcludedTools, "search_tools")
	assert.Contains(t, queryExcludedTools, "call_tool")

	pairNames := []string{"search_tools", "call_tool"}
	fixture := []llms.Tool{
		{
			Type:     "function",
			Function: &llms.FunctionDefinition{Name: "wiki_probe_tool", Description: "fixture"},
		},
	}
	for _, name := range pairNames {
		fixture = append(fixture, llms.Tool{
			Type:     "function",
			Function: &llms.FunctionDefinition{Name: name, Description: "registered pair fixture"},
		})
	}

	provider := &recordingProvider{fixture: fixture}
	_, err := spawnQueryAgent(t.Context(), &spawnLLM{}, llms.ThinkingModeLow, 0, provider, int64(4212), "system", "user")
	require.NoError(t, err)

	excludes := provider.capturedExcludes()
	require.NotEmpty(t, excludes, "the spawn path must have requested its declarations")
	assert.Equal(t, toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil), excludes[0],
		"the query mirror and the shared wiki exclusion basis must be equal lists")

	filteredNames := make([]string, 0)
	for _, schema := range provider.lastFiltered() {
		if schema.Function != nil {
			filteredNames = append(filteredNames, schema.Function.Name)
		}
	}
	assert.Contains(t, filteredNames, "wiki_probe_tool", "the non-pair fixture survives")
	assert.NotContains(t, filteredNames, "search_tools")
	assert.NotContains(t, filteredNames, "call_tool")
}

// TestGraphToolsExcluded pins the graph-memory tool names on the query
// surface: every name sits in the local mirror, the spawn-time exclusion
// list equals the shared wiki basis, and the declarations the query agent
// receives omit every one while a control fixture survives.
func TestGraphToolsExcluded(t *testing.T) {
	graphNames := []string{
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
	for _, name := range graphNames {
		assert.Contains(t, queryExcludedTools, name)
	}

	fixture := []llms.Tool{
		{
			Type:     "function",
			Function: &llms.FunctionDefinition{Name: "wiki_probe_tool", Description: "fixture"},
		},
	}
	for _, name := range graphNames {
		fixture = append(fixture, llms.Tool{
			Type:     "function",
			Function: &llms.FunctionDefinition{Name: name, Description: "registered graph fixture"},
		})
	}

	provider := &recordingProvider{fixture: fixture}
	_, err := spawnQueryAgent(t.Context(), &spawnLLM{}, llms.ThinkingModeLow, 0, provider, int64(4213), "system", "user")
	require.NoError(t, err)

	excludes := provider.capturedExcludes()
	require.NotEmpty(t, excludes, "the spawn path must have requested its declarations")
	assert.Equal(t, toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil), excludes[0],
		"the query mirror and the shared wiki exclusion basis must be equal lists")

	filteredNames := make([]string, 0)
	for _, schema := range provider.lastFiltered() {
		if schema.Function != nil {
			filteredNames = append(filteredNames, schema.Function.Name)
		}
	}
	assert.Contains(t, filteredNames, "wiki_probe_tool", "the control fixture survives")
	for _, name := range graphNames {
		assert.NotContains(t, filteredNames, name)
	}
}
