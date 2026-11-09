package graphtools

import (
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSchemaRoster(t *testing.T) {
	want := []string{"add_memory", "search_nodes", "search_memory_facts", "get_episodes", "delete_entity_edge", "get_episode_entities", "delete_episode", "add_triplet", "delete_entity_node"}
	assert.Equal(t, want, ToolNames())

	limits := testLimits()
	tools := []Tool{
		NewAddMemoryTool(nil, limits),
		NewSearchNodesTool(&fakeLifecycle{}, nil, limits),
		NewSearchMemoryFactsTool(&fakeLifecycle{}, nil, limits),
		NewGetEpisodesTool(&fakeLifecycle{}, nil, limits),
		NewDeleteEntityEdgeTool(nil, limits),
		NewGetEpisodeEntitiesTool(nil, limits, testResultCaps()),
		NewDeleteEpisodeTool(nil, limits, testResultCaps()),
		NewAddTripletTool(nil, limits, ResultCaps{NodeCap: 10, FactsCap: 20, ResultBudgetBytes: 16 * 1024}),
		NewDeleteEntityNodeTool(nil, limits),
	}
	required := map[string][]string{
		ToolNameAddMemory:          {"name", "text"},
		ToolNameSearchNodes:        {"query"},
		ToolNameSearchMemoryFacts:  {"query"},
		ToolNameGetEpisodes:        {},
		ToolNameDeleteEntityEdge:   {"edge_uuid"},
		ToolNameGetEpisodeEntities: {"episode_uuids"},
		ToolNameDeleteEpisode:      {"uuid"},
		ToolNameAddTriplet:         {"source_node_name", "edge_name", "fact", "target_node_name"},
		ToolNameDeleteEntityNode:   {"node_uuid"},
	}
	for i, tool := range tools {
		name := want[i]
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, name, tool.Name())
			assert.NoError(t, tool.ValidateParameters(nil))
			assert.False(t, tool.HasRequestScopedState())

			schema := tool.GetOpenAISchema()
			assert.Equal(t, "function", schema.Type)
			require.NotNil(t, schema.Function)
			assert.Equal(t, name, schema.Function.Name)
			assert.NotEmpty(t, schema.Function.Description)

			params, ok := schema.Function.Parameters.(map[string]any)
			require.True(t, ok, "parameters must be a map literal")
			assert.Equal(t, "object", params["type"])
			assert.Equal(t, false, params["additionalProperties"])
			assert.Equal(t, required[name], params["required"], "required must pin the exact set, empty (not nil) for get_episodes")
		})
	}
}

func TestNoScopeLikeArguments(t *testing.T) {
	expectedKeys := map[string][]string{
		ToolNameAddMemory:          {"name", "source_description", "text"},
		ToolNameSearchNodes:        {"query"},
		ToolNameSearchMemoryFacts:  {"query"},
		ToolNameGetEpisodes:        {"limit"},
		ToolNameDeleteEntityEdge:   {"edge_uuid"},
		ToolNameGetEpisodeEntities: {"episode_uuids"},
		ToolNameDeleteEpisode:      {"uuid"},
		ToolNameAddTriplet:         {"edge_name", "fact", "source_node_name", "source_node_uuid", "target_node_name", "target_node_uuid"},
		ToolNameDeleteEntityNode:   {"node_uuid"},
	}
	allParams := map[string]map[string]any{
		ToolNameAddMemory:          addMemoryParameters,
		ToolNameSearchNodes:        searchNodesParameters,
		ToolNameSearchMemoryFacts:  searchMemoryFactsParameters,
		ToolNameGetEpisodes:        getEpisodesParameters,
		ToolNameDeleteEntityEdge:   deleteEntityEdgeParameters,
		ToolNameGetEpisodeEntities: getEpisodeEntitiesParameters,
		ToolNameDeleteEpisode:      deleteEpisodeParameters,
		ToolNameAddTriplet:         addTripletParameters,
		ToolNameDeleteEntityNode:   deleteEntityNodeParameters,
	}
	banned := []string{"scope", "group", "chat", "chat_id", "chatid"}
	for name, params := range allParams {
		t.Run(name, func(t *testing.T) {
			props, ok := params["properties"].(map[string]any)
			require.True(t, ok)
			for _, bannedKey := range banned {
				assert.NotContains(t, props, bannedKey, "no schema may declare a scope-like argument")
			}
			assert.Equal(t, expectedKeys[name], slices.Sorted(maps.Keys(props)))
		})
	}
}

func TestDescriptions(t *testing.T) {
	tests := []struct {
		name string
		desc string
		has  []string
	}{
		{name: ToolNameAddMemory, desc: addMemoryDescription, has: []string{"256", "32768", "2048"}},
		{name: ToolNameSearchNodes, desc: searchNodesDescription, has: []string{"2048"}},
		{name: ToolNameSearchMemoryFacts, desc: searchMemoryFactsDescription, has: []string{"2048"}},
		{name: ToolNameGetEpisodes, desc: getEpisodesDescription, has: []string{"10", "50", "not current facts"}},
		{name: ToolNameDeleteEntityEdge, desc: deleteEntityEdgeDescription, has: []string{"deleted count", "0 or 1"}},
		{name: ToolNameGetEpisodeEntities, desc: getEpisodeEntitiesDescription, has: []string{"association", "truncated"}},
		{name: ToolNameDeleteEntityNode, desc: deleteEntityNodeDescription, has: []string{"deleted count", "0 or 1"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			lower := strings.ToLower(tt.desc)
			assert.NotContains(t, lower, "you", "descriptions are impersonal")
			assert.NotContains(t, lower, "your", "descriptions are impersonal")
			for _, want := range tt.has {
				assert.Contains(t, tt.desc, want)
			}
		})
	}
}
