package graphtools

import (
	"maps"
	"slices"
	"strings"
	"testing"
	"time"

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
		ToolNameAddMemory:          {"name", "reference_time", "source_description", "text"},
		ToolNameSearchNodes:        {"query"},
		ToolNameSearchMemoryFacts:  {"as_of", "created_at_after", "created_at_before", "include_invalidated", "invalid_at_after", "invalid_at_before", "query", "valid_at_after", "valid_at_before"},
		ToolNameGetEpisodes:        {"after", "before", "limit"},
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
		{name: ToolNameAddMemory, desc: addMemoryDescription, has: []string{"256", "32768", "2048", "reference_time", "UTC", "does not guarantee a dated fact edge"}},
		{name: ToolNameSearchNodes, desc: searchNodesDescription, has: []string{"2048"}},
		{name: ToolNameSearchMemoryFacts, desc: searchMemoryFactsDescription, has: []string{"2048", "validity_status", "evaluated_at", "basis", "server_time", "ended", "not_started", "within_stored_bounds", "unknown", "include_invalidated=true"}},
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

// TestSearchMemoryFactsTemporalSchema pins the widened fact-search schema on
// the direct emission path: the eight temporal parameters are declared with
// their types, each string parameter states the accepted grammar, and every
// one of them stays optional.
func TestSearchMemoryFactsTemporalSchema(t *testing.T) {
	schema := searchMemoryFactsDeclaration()
	require.NotNil(t, schema.Function)
	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok, "fact-search parameters must be a map literal")

	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	temporalStrings := []string{
		"valid_at_after", "valid_at_before",
		"invalid_at_after", "invalid_at_before",
		"created_at_after", "created_at_before",
		"as_of",
	}
	for _, name := range temporalStrings {
		prop, ok := props[name].(map[string]any)
		require.True(t, ok, "parameter %s must be declared", name)
		assert.Equal(t, "string", prop["type"], "parameter %s type", name)
		assert.Contains(t, prop["description"], "ISO-8601", "parameter %s must state the accepted grammar", name)
		assert.Contains(t, prop["description"], "no offset means UTC", "parameter %s must state the naive convention", name)
	}
	includeProp, ok := props["include_invalidated"].(map[string]any)
	require.True(t, ok, "parameter include_invalidated must be declared")
	assert.Equal(t, "boolean", includeProp["type"])
	assert.Contains(t, includeProp["description"], "lifts validity admission entirely",
		"include_invalidated must state the lift semantics")

	require.Contains(t, props, "query", "the required query parameter stays declared")
	assert.Equal(t, []string{"query"}, params["required"], "every temporal parameter stays optional")
	assert.Equal(t, false, params["additionalProperties"], "additionalProperties stays false")
}

// TestSearchMemoryFactsDescriptionContract pins each behavior the
// fact-search description must state, matched by a distinctive phrase, so
// a rewrite that drops any single item fails with the item named.
func TestSearchMemoryFactsDescriptionContract(t *testing.T) {
	contract := []struct {
		item   string
		phrase string
	}{
		{"current-only default", "currently valid facts as of the search"},
		{"replace arm", "replace the current-only filter"},
		{"replace-or-lift precedence", "include_invalidated=true lifts validity admission entirely"},
		{"ignored parameters under the lift", "are then ignored for that call"},
		{"created_at composes", "compose with every rule"},
		{"inclusive bounds", "at or after"},
		{"inclusive bounds", "at or before"},
		{"date-only midnight UTC", "midnight UTC"},
		{"date-only before asymmetry", "only that midnight instant"},
		{"graph-creation wording", "graph-creation (processing) time"},
		{"processing follows acceptance", "asynchronously after the episode is accepted"},
		{"unknown event time caveat", "not evidence the fact was valid in the window"},
		{"stored validity intervals", "Temporal filters evaluate the stored validity intervals."},
		{"ranked sample honesty", "not proof that no matching fact exists"},
		{"empty result honesty", "an empty result means nothing matched within the returned ranked window"},
		{"partial result honesty", "a partial result means the window did not surface every match"},
	}
	for _, c := range contract {
		assert.Contains(t, searchMemoryFactsDescription, c.phrase, "fact-search description item: %s", c.item)
	}
	assert.Contains(t, searchMemoryFactsDescription, "2048", "the query byte cap stays stated")

	props, ok := searchMemoryFactsParameters["properties"].(map[string]any)
	require.True(t, ok)
	asOf, ok := props["as_of"].(map[string]any)
	require.True(t, ok)
	asOfContract := []struct {
		item   string
		phrase string
	}{
		{"as_of abstain arms", "valid_at null or at or before it and invalid_at null or strictly after it"},
		{"as_of bound-combination rejection", "rejected with an actionable error when combined with explicit validity bounds unless include_invalidated=true"},
	}
	for _, c := range asOfContract {
		assert.Contains(t, asOf["description"], c.phrase, "as_of parameter description item: %s", c.item)
	}
}

// TestEpisodesArgs pins the get_episodes argument surface: limit keeps
// its contract, before/after cross as the boundary-validated window with
// absent==null semantics, the sub-microsecond pair truncates once to
// equality at the boundary, and the reversed pair passes this stage (the
// semantic check belongs to the shaping layer).
func TestEpisodesArgs(t *testing.T) {
	limits := testLimits()
	tests := []struct {
		name       string
		input      string
		wantLimit  *int
		wantBefore *time.Time
		wantAfter  *time.Time
		wantOK     bool
		reasonIn   string
	}{
		{name: "absent everything", input: `{}`, wantOK: true},
		{name: "limit only", input: `{"limit":3}`, wantOK: true, wantLimit: new(int(3))},
		{
			name:       "before and after cross as the window",
			input:      `{"before":"2026-01-15T10:00:00Z","after":"2026-01-15T09:00:00Z","limit":2}`,
			wantOK:     true,
			wantLimit:  new(int(2)),
			wantBefore: new(time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)),
			wantAfter:  new(time.Date(2026, 1, 15, 9, 0, 0, 0, time.UTC)),
		},
		{name: "null window keys are not supplied", input: `{"before":null,"after":null}`, wantOK: true},
		{
			name:     "malformed before rejects",
			input:    `{"before":"garbage"}`,
			reasonIn: `before "garbage" is not a valid timestamp`,
		},
		{name: "non-string after rejects", input: `{"after":5}`, reasonIn: "after"},
		{name: "zero-time before rejects", input: `{"before":"0001-01-01T00:00:00Z"}`, reasonIn: "reserved zero time"},
		{
			name:     "unknown key lists the allowed set",
			input:    `{"limit":5,"offset":2}`,
			reasonIn: `unknown argument "offset"; allowed arguments are limit, before, and after`,
		},
		{
			name:       "reversed pair passes the boundary stage",
			input:      `{"before":"2026-01-15T10:00:00Z","after":"2026-01-15T12:00:00Z"}`,
			wantOK:     true,
			wantBefore: new(time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)),
			wantAfter:  new(time.Date(2026, 1, 15, 12, 0, 0, 0, time.UTC)),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args, reason := parseEpisodesArgs(tt.input, limits)
			if !tt.wantOK {
				assert.NotEmpty(t, reason)
				assert.Contains(t, reason, tt.reasonIn)
				return
			}
			require.Empty(t, reason)
			if tt.wantLimit == nil {
				assert.Nil(t, args.limit)
			} else {
				require.NotNil(t, args.limit)
				assert.Equal(t, *tt.wantLimit, *args.limit)
			}
			if tt.wantBefore == nil {
				assert.Nil(t, args.window.Before)
			} else {
				require.NotNil(t, args.window.Before)
				assert.True(t, args.window.Before.Equal(*tt.wantBefore))
			}
			if tt.wantAfter == nil {
				assert.Nil(t, args.window.After)
			} else {
				require.NotNil(t, args.window.After)
				assert.True(t, args.window.After.Equal(*tt.wantAfter))
			}
		})
	}

	t.Run("sub-microsecond pair truncates once to equality", func(t *testing.T) {
		args, reason := parseEpisodesArgs(`{"before":"2026-01-15T10:00:00.0000001Z","after":"2026-01-15T10:00:00.0000009Z"}`, limits)
		require.Empty(t, reason)
		equalMicro := time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)
		require.NotNil(t, args.window.Before)
		require.NotNil(t, args.window.After)
		assert.True(t, args.window.Before.Equal(equalMicro), "before truncates once at the boundary")
		assert.True(t, args.window.After.Equal(equalMicro), "after truncates once to the same microsecond")
	})

	t.Run("fractional before truncates once at the boundary", func(t *testing.T) {
		args, reason := parseEpisodesArgs(`{"before":"2026-01-15T10:00:00.123456789Z"}`, limits)
		require.Empty(t, reason)
		require.NotNil(t, args.window.Before)
		assert.Zero(t, args.window.Before.Nanosecond()%int(time.Microsecond))
		assert.Equal(t, 123456000, args.window.Before.Nanosecond())
	})
}

// TestGetEpisodesSchema pins the widened get_episodes schema: before and
// after are optional strings, the required list stays empty, and
// additionalProperties stays closed.
func TestGetEpisodesSchema(t *testing.T) {
	props, ok := getEpisodesParameters["properties"].(map[string]any)
	require.True(t, ok)
	for _, key := range []string{"limit", "before", "after"} {
		require.Contains(t, props, key)
	}
	for _, key := range []string{"before", "after"} {
		param, ok := props[key].(map[string]any)
		require.True(t, ok)
		assert.Equal(t, "string", param["type"])
		assert.NotEmpty(t, param["description"])
	}
	assert.Equal(t, []string{}, getEpisodesParameters["required"], "all get_episodes parameters stay optional")
	assert.Equal(t, false, getEpisodesParameters["additionalProperties"])
}
