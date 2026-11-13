package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// shapingTestConfig mirrors the shipped search defaults: node cap 10,
// facts cap 20 with over-fetch factor 3 (a 60-edge candidate window), and
// the universal 16 KiB encoded-result budget.
func shapingTestConfig() config.GraphMemorySearchConfig {
	return config.GraphMemorySearchConfig{
		NodeCap:              10,
		FactsCap:             20,
		OverfetchFactor:      3,
		EpisodesDefaultLimit: 10,
		EpisodesMaxLimit:     50,
		ResultBudgetBytes:    16 * 1024,
	}
}

func shapingClock() time.Time {
	return time.Date(2026, 11, 2, 12, 0, 0, 0, time.UTC)
}

// hydrationCall records one group-scoped node lookup the shaper issued.
type hydrationCall struct {
	Group string
	UUIDs []string
}

// episodeEntityCall records one scoped episode-association lookup.
type episodeEntityCall struct {
	Group string
	UUIDs []string
}

// fakeSearchPort implements EnginePort with canned read data and records
// every call. The write methods are unreachable on the read paths and
// fail the test if reached. Read methods are plain recorders: search
// returns the scripted edges and nodes as-is (the engine's ranking),
// episode retrieval ignores filter semantics, and hydration resolves
// against the scripted UUID map, treating absent keys as misses.
type fakeSearchPort struct {
	searchInputs       []search.SearchInput
	episodeFilters     []graphmemory.EpisodeFilter
	hydrationCalls     []hydrationCall
	episodeEntityCalls []episodeEntityCall

	nodes           []models.EntityNode
	edges           []models.EntityEdge
	episodes        []models.EpisodicNode
	nodesByUUIDs    map[string]models.EntityNode
	episodeContents graphmemory.EpisodeContents
	rerankTruncated bool

	searchErr          error
	hydrationErr       error
	episodesErr        error
	episodeEntitiesErr error
}

var _ EnginePort = (*fakeSearchPort)(nil)

func (f *fakeSearchPort) AddEpisode(context.Context, graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	return nil, fmt.Errorf("unexpected AddEpisode call on the read-path fake")
}

func (f *fakeSearchPort) Search(_ context.Context, in search.SearchInput) (search.Results, error) {
	f.searchInputs = append(f.searchInputs, in)
	if f.searchErr != nil {
		return search.Results{}, f.searchErr
	}
	return search.Results{Nodes: f.nodes, Edges: f.edges, RerankTruncated: f.rerankTruncated}, nil
}

func (f *fakeSearchPort) RetrieveEpisodes(_ context.Context, filter graphmemory.EpisodeFilter) ([]models.EpisodicNode, error) {
	f.episodeFilters = append(f.episodeFilters, filter)
	if f.episodesErr != nil {
		return nil, f.episodesErr
	}
	return f.episodes, nil
}

func (f *fakeSearchPort) GetNodesByUUIDs(_ context.Context, group string, uuids []string) ([]models.EntityNode, error) {
	f.hydrationCalls = append(f.hydrationCalls, hydrationCall{Group: group, UUIDs: append([]string(nil), uuids...)})
	if f.hydrationErr != nil {
		return nil, f.hydrationErr
	}
	var out []models.EntityNode
	for _, uuid := range uuids {
		if node, ok := f.nodesByUUIDs[uuid]; ok {
			out = append(out, node)
		}
	}
	return out, nil
}

func (f *fakeSearchPort) DeleteEntityEdge(context.Context, *string, string) (graphmemory.DeleteEntityEdgeResult, error) {
	return graphmemory.DeleteEntityEdgeResult{}, fmt.Errorf("unexpected DeleteEntityEdge call on the read-path fake")
}

func (f *fakeSearchPort) GetEpisodeEntities(_ context.Context, group string, episodeUUIDs []string) (graphmemory.EpisodeContents, error) {
	f.episodeEntityCalls = append(f.episodeEntityCalls, episodeEntityCall{Group: group, UUIDs: append([]string(nil), episodeUUIDs...)})
	if f.episodeEntitiesErr != nil {
		return graphmemory.EpisodeContents{}, f.episodeEntitiesErr
	}
	return f.episodeContents, nil
}

func (f *fakeSearchPort) DeleteEpisode(context.Context, *string, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	return graphmemory.ScopedEpisodeRemovalResult{}, fmt.Errorf("unexpected DeleteEpisode call on the read-path fake")
}

func (f *fakeSearchPort) AddTriplet(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	return graphmemory.ScopedTripletResult{}, fmt.Errorf("unexpected AddTriplet call on the read-path fake")
}

func (f *fakeSearchPort) DeleteEntityNode(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
	return graphmemory.DeleteEntityNodeResult{}, fmt.Errorf("unexpected DeleteEntityNode call on the read-path fake")
}

// decoded endpoint shapes keep raw keys visible so absence assertions
// (no name, no name_missing) test the encoded JSON, not just Go zero
// values.
type decodedEndpoint struct {
	raw map[string]json.RawMessage
}

func decodeEndpoint(t *testing.T, raw json.RawMessage) decodedEndpoint {
	t.Helper()
	var out decodedEndpoint
	require.NoError(t, json.Unmarshal(raw, &out.raw))
	return out
}

type decodedFact struct {
	UUID      string          `json:"uuid"`
	Text      string          `json:"text"`
	Source    json.RawMessage `json:"source"`
	Target    json.RawMessage `json:"target"`
	Episodes  []string        `json:"episodes"`
	ValidAt   string          `json:"valid_at"`
	InvalidAt string          `json:"invalid_at"`
}

type decodedFactEnvelope struct {
	Results        []decodedFact `json:"results"`
	CandidateLimit int           `json:"candidate_limit"`
	ScanLimited    bool          `json:"scan_limited"`
	Truncated      bool          `json:"truncated"`
}

func decodeFacts(t *testing.T, out string) decodedFactEnvelope {
	t.Helper()
	var env decodedFactEnvelope
	require.NoError(t, json.Unmarshal([]byte(out), &env))
	return env
}

func TestFactCurrentAsOfBoundaries(t *testing.T) {
	asOf := shapingClock()
	past := asOf.Add(-time.Hour)
	future := asOf.Add(time.Hour)
	tests := []struct {
		name      string
		validAt   *time.Time
		invalidAt *time.Time
		expiredAt *time.Time
		want      bool
	}{
		{name: "valid_at equals asOf included", validAt: &asOf, want: true},
		{name: "invalid_at equals asOf excluded", invalidAt: &asOf, want: false},
		{name: "future valid_at excluded", validAt: &future, want: false},
		{name: "future invalid_at still current", invalidAt: &future, want: true},
		{name: "past expired_at ignored while window open", expiredAt: &past, want: true},
		{name: "past expired_at ignored with closed window", invalidAt: &past, expiredAt: &past, want: false},
		{name: "both bounds absent is current", want: true},
		{name: "window closed before asOf excluded", validAt: &past, invalidAt: &past, want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			edge := models.EntityEdge{
				ValidAt:   tt.validAt,
				InvalidAt: tt.invalidAt,
				ExpiredAt: tt.expiredAt,
			}
			assert.Equal(t, tt.want, factCurrentAsOf(edge, asOf))
		})
	}
}

func TestSearchNodesClonesDefaultRRFRecipe(t *testing.T) {
	cfg := shapingTestConfig()
	clock := shapingClock()
	port := &fakeSearchPort{nodes: []models.EntityNode{
		{UUID: "node-1", Name: "Ada", Labels: []string{"Entity", "Person"}, Summary: "first entity"},
		{UUID: "node-2", Name: "Belle", Summary: "no labels"},
		{UUID: "node-3", Name: "Cleo", Labels: []string{"Entity"}, Summary: "third entity"},
	}}
	shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

	out, err := shaper.SearchNodes(t.Context(), "42", "who is ada")
	require.NoError(t, err)

	require.Len(t, port.searchInputs, 1)
	in := port.searchInputs[0]
	require.NotNil(t, in.Recipe)
	assert.Equal(t, "node-hybrid-search-rrf", in.Recipe.Name)
	assert.Equal(t, search.ScopeNode, in.Recipe.Scope)
	assert.Equal(t, search.RerankerRRF, in.Recipe.Reranker)
	assert.Equal(t, cfg.NodeCap, in.Recipe.Limit)
	assert.Equal(t, []string{"42"}, in.GroupIDs)
	assert.Equal(t, "who is ada", in.Query)

	// The clone path leaves the package builtins untouched.
	assert.Equal(t, 10, search.NodeHybridRRF.Limit)
	assert.Equal(t, 10, search.EdgeHybridRRF.Limit)

	var env struct {
		Results []struct {
			UUID    string `json:"uuid"`
			Name    string `json:"name"`
			Type    string `json:"type"`
			Summary string `json:"summary"`
		} `json:"results"`
		Truncated bool `json:"truncated"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &env))
	assert.False(t, env.Truncated)
	require.Len(t, env.Results, 3)
	assert.Equal(t, "Ada", env.Results[0].Name)
	assert.Equal(t, "Entity,Person", env.Results[0].Type)
	assert.Equal(t, "Entity", env.Results[1].Type, "a node without labels types as the entity fallback")
	assert.Equal(t, "third entity", env.Results[2].Summary)
	assert.Empty(t, port.hydrationCalls, "search_nodes never hydrates: engine nodes are pre-hydrated")

	t.Run("blank engine result shapes to an empty array", func(t *testing.T) {
		emptyPort := &fakeSearchPort{}
		shaper := NewSearchShaper(emptyPort, cfg, func() time.Time { return clock }, nil)
		out, err := shaper.SearchNodes(t.Context(), "42", "nothing")
		require.NoError(t, err)
		assert.Contains(t, out, `"results":[]`)
		assert.NotContains(t, out, `"results":null`)
		assert.Contains(t, out, `"truncated":false`)
	})
}

// TestSearchShaperCosineFloorPassThrough pins the normalized contract at the
// shaping seam: a configured floor reaches the recipe unchanged, an explicit
// zero is a real floor, and omission leaves the builtin normalized floor.
func TestSearchShaperCosineFloorPassThrough(t *testing.T) {
	tests := []struct {
		name       string
		nodeFloor  *float64
		factsFloor *float64
		wantNode   float64
		wantFacts  float64
	}{
		{name: "configured floors pass through", nodeFloor: new(0.6), factsFloor: new(0.8), wantNode: 0.6, wantFacts: 0.8},
		{name: "explicit zero is a real floor", nodeFloor: new(float64(0)), factsFloor: new(float64(0)), wantNode: 0, wantFacts: 0},
		{name: "omitted inherits the builtin normalized floor", wantNode: 0.6, wantFacts: 0.6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := shapingTestConfig()
			cfg.NodeMinCosineScore = tt.nodeFloor
			cfg.FactsMinCosineScore = tt.factsFloor
			port := &fakeSearchPort{}
			shaper := NewSearchShaper(port, cfg, func() time.Time { return shapingClock() }, nil)

			_, err := shaper.SearchNodes(t.Context(), "42", "node")
			require.NoError(t, err)
			_, err = shaper.SearchMemoryFacts(t.Context(), "42", "fact")
			require.NoError(t, err)

			require.Len(t, port.searchInputs, 2)
			require.InDelta(t, tt.wantNode, port.searchInputs[0].Recipe.MinScore, 1e-12)
			require.InDelta(t, tt.wantFacts, port.searchInputs[1].Recipe.MinScore, 1e-12)
		})
	}

	t.Run("BM25 and reranker mappings stay unchanged", func(t *testing.T) {
		cfg := shapingTestConfig()
		cfg.NodeMinBM25Score = 1.5
		cfg.FactsMinBM25Score = 2.5
		cfg.RerankerEnabled = true
		cfg.RerankerMinScore = new(0.25)
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return shapingClock() }, nil)

		_, err := shaper.SearchNodes(t.Context(), "42", "node")
		require.NoError(t, err)
		_, err = shaper.SearchMemoryFacts(t.Context(), "42", "fact")
		require.NoError(t, err)

		require.Len(t, port.searchInputs, 2)
		assert.Equal(t, 1.5, port.searchInputs[0].Recipe.BM25MinScore)
		assert.Equal(t, 2.5, port.searchInputs[1].Recipe.BM25MinScore)
		for i, in := range port.searchInputs {
			assert.Equal(t, search.RerankerCrossEncoder, in.Recipe.Reranker, "input %d", i)
			assert.Equal(t, 0.25, in.Recipe.RerankerMinScore, "input %d", i)
		}
	})
}

func TestSearchNodesEngineErrorActionable(t *testing.T) {
	port := &fakeSearchPort{searchErr: fmt.Errorf("falkordb connection refused")}
	shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return shapingClock() }, nil)

	_, err := shaper.SearchNodes(t.Context(), "42", "q")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "graph node search failed")
	assert.Contains(t, err.Error(), "falkordb connection refused")
	assert.Contains(t, err.Error(), "retry in a moment or rephrase the query")
}

// futureEdges builds n ranked edges whose validity begins after the
// clock, so none survives the predicate.
func futureEdges(clock time.Time, n int) []models.EntityEdge {
	future := clock.Add(time.Hour)
	edges := make([]models.EntityEdge, n)
	for i := range edges {
		edges[i] = models.EntityEdge{
			UUID:           fmt.Sprintf("edge-%02d", i),
			Fact:           "future fact",
			ValidAt:        &future,
			SourceNodeUUID: "src-uuid",
			TargetNodeUUID: "tgt-uuid",
		}
	}
	return edges
}

func TestSearchFactsOverfetchWindowAndScanLimited(t *testing.T) {
	cfg := shapingTestConfig()
	clock := shapingClock()

	t.Run("scan_limited true with zero survivors", func(t *testing.T) {
		port := &fakeSearchPort{edges: futureEdges(clock, cfg.FactsCap*cfg.OverfetchFactor)}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything")
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.Empty(t, env.Results, "nothing is current at the captured instant")
		assert.Equal(t, cfg.FactsCap*cfg.OverfetchFactor, env.CandidateLimit)
		assert.True(t, env.ScanLimited, "a full ranked window stays scan-limited even with zero survivors")
		assert.False(t, env.Truncated)
		assert.Empty(t, port.hydrationCalls, "no survivors means nothing to hydrate")

		require.Len(t, port.searchInputs, 1)
		in := port.searchInputs[0]
		require.NotNil(t, in.Recipe)
		assert.Equal(t, "edge-hybrid-search-rrf", in.Recipe.Name)
		assert.Equal(t, search.ScopeEdge, in.Recipe.Scope)
		assert.Equal(t, search.RerankerRRF, in.Recipe.Reranker)
		assert.Equal(t, cfg.FactsCap*cfg.OverfetchFactor, in.Recipe.Limit)
		assert.Equal(t, []string{"7"}, in.GroupIDs)
		assert.Equal(t, 10, search.EdgeHybridRRF.Limit, "the builtin recipe value is never mutated")
		assert.Equal(t, 10, search.NodeHybridRRF.Limit)
	})

	t.Run("scan_limited false below the window", func(t *testing.T) {
		edges := make([]models.EntityEdge, cfg.FactsCap*cfg.OverfetchFactor-1)
		for i := range edges {
			edges[i] = models.EntityEdge{
				UUID:           fmt.Sprintf("edge-%02d", i),
				Fact:           "current fact",
				SourceNodeUUID: "src-uuid",
				TargetNodeUUID: "tgt-uuid",
			}
		}
		port := &fakeSearchPort{edges: edges, nodesByUUIDs: map[string]models.EntityNode{
			"src-uuid": {UUID: "src-uuid", Name: "source"},
			"tgt-uuid": {UUID: "tgt-uuid", Name: "target"},
		}}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything")
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.False(t, env.ScanLimited)
		assert.Len(t, env.Results, cfg.FactsCap, "survivors beyond the facts cap are cut")
		assert.True(t, env.Truncated, "the output cap clipped the ranked survivors")
	})

	t.Run("scan_limited true with survivors clipped at the facts cap", func(t *testing.T) {
		edges := futureEdges(clock, cfg.FactsCap*cfg.OverfetchFactor)
		// The first 25 ranked edges are current: 25 survivors, cap 20.
		for i := 0; i < 25; i++ {
			edges[i].ValidAt = nil
		}
		port := &fakeSearchPort{edges: edges}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything")
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.True(t, env.ScanLimited)
		assert.Equal(t, cfg.FactsCap*cfg.OverfetchFactor, env.CandidateLimit)
		require.Len(t, env.Results, cfg.FactsCap)
		assert.True(t, env.Truncated)
		got := make([]string, 0, len(env.Results))
		for _, fact := range env.Results {
			got = append(got, fact.UUID)
		}
		want := make([]string, cfg.FactsCap)
		for i := range want {
			want[i] = fmt.Sprintf("edge-%02d", i)
		}
		assert.Equal(t, want, got, "survivors preserve engine rank order")
	})
}

func TestSearchFactsHydrationTrustedGroupOnly(t *testing.T) {
	cfg := shapingTestConfig()
	clock := shapingClock()
	group := "123456789"
	port := &fakeSearchPort{
		edges: []models.EntityEdge{
			{
				UUID: "fact-1", Fact: "ada likes belle",
				SourceNodeUUID: "uuid-a", TargetNodeUUID: "uuid-b",
				Episodes: []string{"ep-1", "ep-2"},
			},
			{
				UUID: "fact-2", Fact: "belle knows cleo",
				SourceNodeUUID: "uuid-b", TargetNodeUUID: "uuid-c",
			},
			{
				UUID: "fact-3", Fact: "ada met someone unnamed",
				SourceNodeUUID: "uuid-a", TargetNodeUUID: "uuid-d",
			},
		},
		nodesByUUIDs: map[string]models.EntityNode{
			"uuid-a": {UUID: "uuid-a", Name: "node A"},
			"uuid-b": {UUID: "uuid-b", Name: "node B"},
			"uuid-c": {UUID: "uuid-c", Name: "node C"},
		},
	}
	shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

	out, err := shaper.SearchMemoryFacts(t.Context(), group, "who knows whom")
	require.NoError(t, err)

	// Exactly one group-scoped lookup, deduplicated in first-seen order.
	require.Len(t, port.hydrationCalls, 1)
	assert.Equal(t, group, port.hydrationCalls[0].Group)
	assert.Equal(t, []string{"uuid-a", "uuid-b", "uuid-c", "uuid-d"}, port.hydrationCalls[0].UUIDs)

	env := decodeFacts(t, out)
	require.Len(t, env.Results, 3)

	hydrated := decodeEndpoint(t, env.Results[0].Source)
	assert.Equal(t, `"node A"`, string(hydrated.raw["name"]))
	_, hasMissing := hydrated.raw["name_missing"]
	assert.False(t, hasMissing, "a hydrated endpoint carries no missing-name indicator")

	missing := decodeEndpoint(t, env.Results[2].Target)
	assert.Equal(t, `"uuid-d"`, string(missing.raw["uuid"]))
	_, hasName := missing.raw["name"]
	assert.False(t, hasName, "a hydration miss omits the name entirely")
	assert.Equal(t, `true`, string(missing.raw["name_missing"]))

	// Supporting episodes cross as UUID strings only, never content: the
	// fact entries carry no other fields than the envelope contract.
	assert.Equal(t, []string{"ep-1", "ep-2"}, env.Results[0].Episodes)
	assert.Empty(t, env.Results[1].Episodes)
	var rawEnv struct {
		Results []map[string]json.RawMessage `json:"results"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &rawEnv))
	require.Len(t, rawEnv.Results, 3)
	for _, fact := range rawEnv.Results {
		for key := range fact {
			switch key {
			case "uuid", "text", "source", "target", "episodes", "valid_at", "invalid_at":
			default:
				t.Fatalf("fact entry carries unexpected field %q", key)
			}
		}
	}

	t.Run("hydration dispatch error fails the call without retry", func(t *testing.T) {
		port := &fakeSearchPort{
			edges: []models.EntityEdge{{
				UUID: "fact-1", Fact: "ada likes belle",
				SourceNodeUUID: "uuid-a", TargetNodeUUID: "uuid-b",
			}},
			hydrationErr: fmt.Errorf("bucket scan timed out"),
		}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		_, err := shaper.SearchMemoryFacts(t.Context(), group, "q")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph fact endpoint hydration failed")
		assert.Contains(t, err.Error(), "bucket scan timed out")
		assert.Len(t, port.hydrationCalls, 1, "a failed lookup is never retried")
	})
}

func TestSearchFactsAsOfCapturedOnce(t *testing.T) {
	cfg := shapingTestConfig()
	clock := shapingClock()
	nowCalls := 0
	port := &fakeSearchPort{edges: []models.EntityEdge{
		{UUID: "at-boundary", ValidAt: &clock},                              // valid_at == asOf: included
		{UUID: "just-future", ValidAt: ptrTime(clock.Add(time.Nanosecond))}, // excluded
		{UUID: "closes-now", InvalidAt: &clock},                             // invalid_at == asOf: excluded
		{UUID: "closes-later", InvalidAt: ptrTime(clock.Add(time.Hour))},    // included
	}}
	shaper := NewSearchShaper(port, cfg, func() time.Time {
		nowCalls++
		return clock
	}, nil)

	out, err := shaper.SearchMemoryFacts(t.Context(), "7", "boundaries")
	require.NoError(t, err)
	assert.Equal(t, 1, nowCalls, "exactly one clock reading serves the whole request")

	env := decodeFacts(t, out)
	got := make([]string, 0, len(env.Results))
	for _, fact := range env.Results {
		got = append(got, fact.UUID)
	}
	assert.Equal(t, []string{"at-boundary", "closes-later"}, got)
}

func ptrTime(t time.Time) *time.Time { return &t }

func TestGetEpisodesClampAndExplicitBounds(t *testing.T) {
	cfg := shapingTestConfig()
	clock := shapingClock()
	group := "9"
	chronological := []models.EpisodicNode{
		{UUID: "ep-1", Name: "first", CreatedAt: clock.Add(-3 * time.Hour), SourceDescription: `{"kind":"message"}`},
		{UUID: "ep-2", Name: "second", CreatedAt: clock.Add(-2 * time.Hour)},
		{UUID: "ep-3", Name: "third", CreatedAt: clock.Add(-1 * time.Hour)},
		{UUID: "ep-4", Name: "last", CreatedAt: clock.Add(-time.Minute), SourceDescription: `{"kind":"text"}`},
	}
	tests := []struct {
		name          string
		limit         *int
		wantLastN     int
		wantTruncated bool
	}{
		{name: "absent limit defaults to ten", limit: nil, wantLastN: 10, wantTruncated: false},
		{name: "zero limit treated as the default", limit: new(int(0)), wantLastN: 10, wantTruncated: false},
		{name: "request above the hard cap clamps with truncation", limit: new(int(999)), wantLastN: 50, wantTruncated: true},
		{name: "small request passes through", limit: new(int(5)), wantLastN: 5, wantTruncated: false},
		{name: "request at the cap is not truncated", limit: new(int(50)), wantLastN: 50, wantTruncated: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			port := &fakeSearchPort{episodes: chronological}
			shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

			out, err := shaper.ListEpisodes(t.Context(), group, tt.limit)
			require.NoError(t, err)

			// The filter never leans on the engine's silent defaults.
			require.Len(t, port.episodeFilters, 1)
			filter := port.episodeFilters[0]
			require.NotNil(t, filter.LastN)
			assert.Equal(t, tt.wantLastN, *filter.LastN)
			require.NotNil(t, filter.EndTime)
			assert.True(t, filter.EndTime.Equal(clock))
			assert.Equal(t, []string{group}, filter.GroupIDs)

			var env struct {
				Results []struct {
					UUID              string `json:"uuid"`
					Name              string `json:"name"`
					CreatedAt         string `json:"created_at"`
					SourceDescription string `json:"source_description"`
				} `json:"results"`
				Truncated bool `json:"truncated"`
			}
			require.NoError(t, json.Unmarshal([]byte(out), &env))
			assert.Equal(t, tt.wantTruncated, env.Truncated)

			// The engine is oldest-first; presentation is newest-first.
			want := []string{"ep-4", "ep-3", "ep-2", "ep-1"}
			got := make([]string, 0, len(env.Results))
			for _, episode := range env.Results {
				got = append(got, episode.UUID)
			}
			assert.Equal(t, want, got)
			assert.Equal(t, clock.Add(-time.Minute).Format(time.RFC3339), env.Results[0].CreatedAt)
			assert.Equal(t, `{"kind":"text"}`, env.Results[0].SourceDescription, "source description crosses as a plain string")
		})
	}

	t.Run("empty engine result shapes to an empty array", func(t *testing.T) {
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)
		out, err := shaper.ListEpisodes(t.Context(), group, nil)
		require.NoError(t, err)
		assert.Contains(t, out, `"results":[]`)
		assert.Contains(t, out, `"truncated":false`)
	})

	t.Run("engine error is actionable", func(t *testing.T) {
		port := &fakeSearchPort{episodesErr: fmt.Errorf("window query timed out")}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)
		_, err := shaper.ListEpisodes(t.Context(), group, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph episode read failed")
		assert.Contains(t, err.Error(), "window query timed out")
		assert.Contains(t, err.Error(), "retry in a moment")
	})
}

func TestSearchFactsEmptyResultAtExactBudgetFloor(t *testing.T) {
	cfg := shapingTestConfig()
	cfg.ResultBudgetBytes = envelope.MinBudgetBytes(cfg.FactsCap * cfg.OverfetchFactor)
	port := &fakeSearchPort{}
	shaper := NewSearchShaper(port, cfg, func() time.Time { return shapingClock() }, nil)

	out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything")
	require.NoError(t, err, "a budget at the validated floor must encode an empty fact result")
	assert.Contains(t, out, `"results":[]`)
	assert.LessOrEqual(t, len(out), cfg.ResultBudgetBytes, "an empty fact result fits inside the eight-tool floor")
}

// The three primary outcomes of the strict predicate, with fixtures built
// from the production marker constants so the expected format cannot
// silently drift. The exhaustive matrix (null, non-object JSON, non-string
// description, extra keys, caller-authored exact markers, whitespace-only
// description) is extended by the F8 contract test pass.
func TestSourceDescriptionUnwrap(t *testing.T) {
	recognized := func(description string) string {
		return fmt.Sprintf(`{"origin":%q,"via":%q,"description":%q}`,
			sourceOriginCharacterAuthored, sourceViaAddMemory, description)
	}
	tests := []struct {
		name   string
		stored string
		want   string
	}{
		{
			name:   "recognized envelope returns the bare description",
			stored: recognized("asked about the deploy"),
			want:   "asked about the deploy",
		},
		{
			name: "recognized envelope without a description omits the value",
			stored: fmt.Sprintf(`{"origin":%q,"via":%q}`,
				sourceOriginCharacterAuthored, sourceViaAddMemory),
			want: "",
		},
		{
			name:   "malformed value passes through raw",
			stored: "{not json",
			want:   "{not json",
		},
		{
			name:   "value without the host markers passes through raw",
			stored: `{"kind":"text"}`,
			want:   `{"kind":"text"}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, sourceDescription(tt.stored))
		})
	}
}

// captureScoreLogs swaps the logging singleton's core for an observer, the
// same technique the scheduler tests use. The swap mutates a process-wide
// singleton, so the caller must not use t.Parallel. Build the logger with
// zap.New(core).Sugar() and never zap.AddCaller(): a caller field would join
// the exact nine-key set asserted by
// TestScoreLogObserverRecordHasOnlyMeasurementFields.
func captureScoreLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, logs := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { logger.SugaredLogger = original })
	return logs
}

// boundObservation records one call the shaper routed through the recorder.
type boundObservation struct {
	tool        string
	group       string
	observation search.ScoreObservation
}

func TestSearchInputsCarryBoundObserver(t *testing.T) {
	cfg := shapingTestConfig()
	clock := shapingClock()
	var got []boundObservation
	recorder := func(tool, group string, observation search.ScoreObservation) {
		got = append(got, boundObservation{tool: tool, group: group, observation: observation})
	}
	port := &fakeSearchPort{}
	shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, recorder)

	_, err := shaper.SearchNodes(t.Context(), "42", "who is ada")
	require.NoError(t, err)
	_, err = shaper.SearchMemoryFacts(t.Context(), "7", "who knows whom")
	require.NoError(t, err)

	require.Len(t, port.searchInputs, 2)
	for i, in := range port.searchInputs {
		require.NotNilf(t, in.Observer, "search input %d carries no observer", i)
	}

	crafted := search.ScoreObservation{
		Method:          search.MethodCosineSimilarity,
		Count:           4,
		Min:             0.21,
		Max:             0.62,
		CosineConverted: true,
		HasThreshold:    true,
	}
	port.searchInputs[0].Observer(crafted)
	port.searchInputs[1].Observer(crafted)

	require.Len(t, got, 2)
	assert.Equal(t, boundObservation{tool: "nodes", group: "42", observation: crafted}, got[0])
	assert.Equal(t, boundObservation{tool: "facts", group: "7", observation: crafted}, got[1])
}

func TestNilRecorderLeavesSearchInputObserverNil(t *testing.T) {
	cfg := shapingTestConfig()
	port := &fakeSearchPort{}
	shaper := NewSearchShaper(port, cfg, func() time.Time { return shapingClock() }, nil)

	_, err := shaper.SearchNodes(t.Context(), "42", "q")
	require.NoError(t, err)
	_, err = shaper.SearchMemoryFacts(t.Context(), "7", "q")
	require.NoError(t, err)

	require.Len(t, port.searchInputs, 2)
	assert.Nil(t, port.searchInputs[0].Observer, "no recorder means no observer on the node search")
	assert.Nil(t, port.searchInputs[1].Observer, "no recorder means no observer on the fact search")
}

func TestScoreLogObserverRecordShape(t *testing.T) {
	logs := captureScoreLogs(t)
	recorder := NewScoreLogObserver("falkordb")

	recorder("nodes", "42", search.ScoreObservation{
		Method:          search.MethodCosineSimilarity,
		Count:           3,
		Min:             0.2,
		Max:             0.55,
		CosineConverted: true,
		HasThreshold:    true,
	})

	records := logs.All()
	require.Len(t, records, 1)
	record := records[0]
	assert.Equal(t, zapcore.InfoLevel, record.Level)
	assert.Equal(t, "graph memory retrieval scores observed", record.Message)

	fields := record.ContextMap()
	assert.Equal(t, "nodes", fields["tool"])
	assert.Equal(t, "falkordb", fields["provider"])
	assert.Equal(t, "42", fields["group"])
	assert.Equal(t, "cosine_similarity", fields["method"])
	assert.Equal(t, int64(3), fields["candidate_count"])
	assert.Equal(t, true, fields["threshold"])
	assert.Equal(t, "raw_cosine_from_normalized", fields["score_scale"])
	assert.InDelta(t, 0.2, fields["score_min"], 1e-9)
	assert.InDelta(t, 0.55, fields["score_max"], 1e-9)
}

func TestScoreLogObserverOmitsExtremaAtZeroCount(t *testing.T) {
	logs := captureScoreLogs(t)

	NewScoreLogObserver("memgraph")("nodes", "42", search.ScoreObservation{Method: search.MethodBM25})

	records := logs.All()
	require.Len(t, records, 1)
	fields := records[0].ContextMap()
	assert.Equal(t, int64(0), fields["candidate_count"])
	_, hasMin := fields["score_min"]
	_, hasMax := fields["score_max"]
	assert.False(t, hasMin, "zero candidates leave the minimum unobserved, never a zero value")
	assert.False(t, hasMax, "zero candidates leave the maximum unobserved, never a zero value")
}

func TestScoreLogObserverScaleLabels(t *testing.T) {
	logs := captureScoreLogs(t)
	recorder := NewScoreLogObserver("falkordb")

	recorder("nodes", "42", search.ScoreObservation{
		Method:          search.MethodCosineSimilarity,
		Count:           2,
		Min:             0.3,
		Max:             0.7,
		CosineConverted: true,
		HasThreshold:    true,
	})
	recorder("facts", "42", search.ScoreObservation{
		Method: search.MethodBM25,
		Count:  5,
		Min:    1.5,
		Max:    9.25,
	})

	records := logs.All()
	require.Len(t, records, 2)
	cosine := records[0].ContextMap()
	assert.Equal(t, "raw_cosine_from_normalized", cosine["score_scale"])
	assert.Equal(t, true, cosine["threshold"])
	lexical := records[1].ContextMap()
	assert.Equal(t, "provider_raw", lexical["score_scale"])
	assert.Equal(t, false, lexical["threshold"])
	assert.InDelta(t, 9.25, lexical["score_max"], 1e-9, "lexical values cross unconverted")
}

func TestScoreLogObserverRecordHasOnlyMeasurementFields(t *testing.T) {
	logs := captureScoreLogs(t)

	NewScoreLogObserver("falkordb")("facts", "42", search.ScoreObservation{
		Method:       search.MethodCosineSimilarity,
		Count:        2,
		Min:          0.3,
		Max:          0.7,
		HasThreshold: true,
	})

	records := logs.All()
	require.Len(t, records, 1)
	fields := records[0].ContextMap()
	assert.Equal(t,
		[]string{
			"candidate_count", "group", "method", "provider",
			"score_max", "score_min", "score_scale", "threshold", "tool",
		},
		slices.Sorted(maps.Keys(fields)))
	for key, value := range fields {
		switch value.(type) {
		case string, bool, int64, float64:
		default:
			t.Fatalf("field %q carries the non-measurement type %T", key, value)
		}
	}
}

// observingSearchPort runs the call's observer after the scripted answer, so
// an output-identity check measures a search that actually reports.
type observingSearchPort struct {
	*fakeSearchPort
	observation search.ScoreObservation
}

func (p *observingSearchPort) Search(ctx context.Context, in search.SearchInput) (search.Results, error) {
	res, err := p.fakeSearchPort.Search(ctx, in)
	if in.Observer != nil {
		in.Observer(p.observation)
	}
	return res, err
}

func TestShapedOutputIdenticalWithAndWithoutObserver(t *testing.T) {
	logs := captureScoreLogs(t)
	cfg := shapingTestConfig()
	clock := shapingClock()
	script := func() *fakeSearchPort {
		return &fakeSearchPort{
			nodes: []models.EntityNode{
				{UUID: "node-1", Name: "Ada", Labels: []string{"Entity", "Person"}, Summary: "first entity"},
				{UUID: "node-2", Name: "Belle"},
			},
			edges: []models.EntityEdge{{
				UUID: "fact-1", Fact: "ada likes belle",
				SourceNodeUUID: "uuid-a", TargetNodeUUID: "uuid-b",
			}},
			nodesByUUIDs: map[string]models.EntityNode{
				"uuid-a": {UUID: "uuid-a", Name: "node A"},
			},
		}
	}
	observation := search.ScoreObservation{
		Method:          search.MethodCosineSimilarity,
		Count:           2,
		Min:             0.3,
		Max:             0.8,
		CosineConverted: true,
		HasThreshold:    true,
	}
	quiet := NewSearchShaper(script(), cfg, func() time.Time { return clock }, nil)
	measured := NewSearchShaper(
		&observingSearchPort{fakeSearchPort: script(), observation: observation},
		cfg, func() time.Time { return clock }, NewScoreLogObserver("falkordb"),
	)

	const group = "42"
	wantNodes, err := quiet.SearchNodes(t.Context(), group, "who is ada")
	require.NoError(t, err)
	gotNodes, err := measured.SearchNodes(t.Context(), group, "who is ada")
	require.NoError(t, err)
	assert.Equal(t, wantNodes, gotNodes)

	wantFacts, err := quiet.SearchMemoryFacts(t.Context(), group, "who knows whom")
	require.NoError(t, err)
	gotFacts, err := measured.SearchMemoryFacts(t.Context(), group, "who knows whom")
	require.NoError(t, err)
	assert.Equal(t, wantFacts, gotFacts)

	assert.Len(t, logs.All(), 2, "each measured search reported once, so the identity check is not vacuous")
}

// TestSearchNodesNodeType pins the shared node type descriptor on the search
// shaping site: a label-less node types as the entity fallback, custom
// labels join in input order, and an explicit base label is preserved.
// SearchNodes keeps engine order, so the index mapping is stable.
func TestSearchNodesNodeType(t *testing.T) {
	port := &fakeSearchPort{nodes: []models.EntityNode{
		{UUID: "n-1", Name: "bare"},
		{UUID: "n-2", Name: "empty", Labels: []string{}},
		{UUID: "n-3", Name: "typed", Labels: []string{"Person", "Engineer"}},
		{UUID: "n-4", Name: "base", Labels: []string{"Entity", "Person"}},
	}}
	shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return shapingClock() }, nil)

	out, err := shaper.SearchNodes(t.Context(), "42", "anyone")
	require.NoError(t, err)

	var env struct {
		Results []struct {
			UUID string `json:"uuid"`
			Type string `json:"type"`
		} `json:"results"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &env))
	require.Len(t, env.Results, 4)
	wantUUIDs := []string{"n-1", "n-2", "n-3", "n-4"}
	for i, uuid := range wantUUIDs {
		require.Equal(t, uuid, env.Results[i].UUID, "result %d must be node %s", i, uuid)
	}
	assert.Equal(t, "Entity", env.Results[0].Type, "nil labels fall back to the entity type")
	assert.Equal(t, "Entity", env.Results[1].Type, "an empty label slice falls back to the entity type")
	assert.Equal(t, "Person,Engineer", env.Results[2].Type, "custom labels join in input order")
	assert.Equal(t, "Entity,Person", env.Results[3].Type, "an explicit base label is preserved")
}

// TestListEpisodesContentAndSourceDescription drives the episode result
// contract through the shaper and reads the encoded JSON, so an omitted
// field is proven by key absence rather than by a Go zero value. It covers
// the stored-body content field and every source-description predicate
// shape, and it proves origin and via never leak as output fields. One
// episode per case keeps the newest-first reversal out of the assertions.
func TestListEpisodesContentAndSourceDescription(t *testing.T) {
	recognized := func(description string) string {
		return fmt.Sprintf(`{"origin":%q,"via":%q,"description":%q}`,
			sourceOriginCharacterAuthored, sourceViaAddMemory, description)
	}
	descriptionless := fmt.Sprintf(`{"origin":%q,"via":%q}`,
		sourceOriginCharacterAuthored, sourceViaAddMemory)

	tests := []struct {
		name        string
		body        string
		source      string
		wantContent string
		noContent   bool
		wantSource  string
		noSource    bool
	}{
		{name: "stored body is returned verbatim", body: "the stored body", wantContent: "the stored body", noSource: true},
		{name: "blank body omits the content field", body: "", noContent: true, noSource: true},
		{name: "recognized envelope returns the bare description", body: "body text", source: recognized("asked about the deploy"), wantContent: "body text", wantSource: "asked about the deploy"},
		{name: "description-less envelope omits the field", body: "body text", source: descriptionless, wantContent: "body text", noSource: true},
		{name: "legacy value passes through raw", body: "body text", source: `{"kind":"text"}`, wantContent: "body text", wantSource: `{"kind":"text"}`},
		{name: "malformed value passes through raw", body: "body text", source: "{not json", wantContent: "body text", wantSource: "{not json"},
		{name: "wrong origin passes through raw", body: "body text", source: `{"origin":"user","via":"add_memory","description":"d"}`, wantContent: "body text", wantSource: `{"origin":"user","via":"add_memory","description":"d"}`},
		{name: "wrong via passes through raw", body: "body text", source: `{"origin":"character-authored","via":"manual","description":"d"}`, wantContent: "body text", wantSource: `{"origin":"character-authored","via":"manual","description":"d"}`},
		{name: "null passes through raw", body: "body text", source: "null", wantContent: "body text", wantSource: "null"},
		{name: "a JSON array passes through raw", body: "body text", source: "[1,2]", wantContent: "body text", wantSource: "[1,2]"},
		{name: "a non-string description passes through raw", body: "body text", source: `{"origin":"character-authored","via":"add_memory","description":5}`, wantContent: "body text", wantSource: `{"origin":"character-authored","via":"add_memory","description":5}`},
		{name: "extra keys beside exact markers are unwrapped", body: "body text", source: `{"origin":"character-authored","via":"add_memory","description":"hello","extra":1}`, wantContent: "body text", wantSource: "hello"},
		{name: "caller-authored exact markers are unwrapped", body: "body text", source: recognized("hello"), wantContent: "body text", wantSource: "hello"},
		{name: "a whitespace-only description is returned verbatim", body: "body text", source: recognized(" "), wantContent: "body text", wantSource: " "},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			port := &fakeSearchPort{episodes: []models.EpisodicNode{{
				UUID: "ep-1", Name: "first", CreatedAt: shapingClock(),
				Content: tt.body, SourceDescription: tt.source,
			}}}
			shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return shapingClock() }, nil)

			out, err := shaper.ListEpisodes(t.Context(), "9", nil)
			require.NoError(t, err)

			var decoded struct {
				Results []map[string]json.RawMessage `json:"results"`
			}
			require.NoError(t, json.Unmarshal([]byte(out), &decoded))
			require.Len(t, decoded.Results, 1)
			fields := decoded.Results[0]
			assert.Equal(t, `"ep-1"`, string(fields["uuid"]))

			// Only contract keys may appear: origin and via never leak as
			// separate output fields.
			for key := range fields {
				switch key {
				case "uuid", "name", "created_at", "source_description", "content":
				default:
					t.Fatalf("episode result carries unexpected field %q", key)
				}
			}

			if tt.noContent {
				_, present := fields["content"]
				assert.False(t, present, "a blank body must omit the content field")
			} else {
				var got string
				require.NoError(t, json.Unmarshal(fields["content"], &got))
				assert.Equal(t, tt.wantContent, got)
			}

			if tt.noSource {
				_, present := fields["source_description"]
				assert.False(t, present, "an empty source description must be omitted")
			} else {
				var got string
				require.NoError(t, json.Unmarshal(fields["source_description"], &got))
				assert.Equal(t, tt.wantSource, got)
			}
		})
	}
}
