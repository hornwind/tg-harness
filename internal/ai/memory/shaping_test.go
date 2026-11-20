package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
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

// factCurrentAsOf reports whether a fact is current at asOf under the
// half-open valid-time rule: it must have begun (valid_at unset or at or
// before asOf) and not yet ended (invalid_at unset or strictly after
// asOf). expired_at is wall-clock processing bookkeeping, never a
// validity bound, so it never alters the outcome.
func factCurrentAsOf(fact models.EntityEdge, asOf time.Time) bool {
	if fact.ValidAt != nil && fact.ValidAt.After(asOf) {
		return false
	}
	if fact.InvalidAt != nil && !asOf.Before(*fact.InvalidAt) {
		return false
	}
	return true
}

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
// applies date admission to the scripted ranked edges, returns nodes as-is,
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
	var edges []models.EntityEdge
	for _, edge := range f.edges {
		if applyEdgeFilter(in.EdgeFilter, edge) {
			edges = append(edges, edge)
		}
	}
	return search.Results{Nodes: f.nodes, Edges: edges, RerankTruncated: f.rerankTruncated}, nil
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
	ValidityStatus string          `json:"validity_status"`
	UUID           string          `json:"uuid"`
	Text           string          `json:"text"`
	Source         json.RawMessage `json:"source"`
	Target         json.RawMessage `json:"target"`
	Episodes       []string        `json:"episodes"`
	ValidAt        string          `json:"valid_at"`
	InvalidAt      string          `json:"invalid_at"`
}

type decodedFactEnvelope struct {
	EvaluatedAt    string        `json:"evaluated_at"`
	Basis          string        `json:"basis"`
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
			_, err = shaper.SearchMemoryFacts(t.Context(), "42", "fact", nil)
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
		_, err = shaper.SearchMemoryFacts(t.Context(), "42", "fact", nil)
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

	t.Run("excluded facts do not fill the candidate window", func(t *testing.T) {
		port := &fakeSearchPort{edges: futureEdges(clock, cfg.FactsCap*cfg.OverfetchFactor)}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything", nil)
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.Empty(t, env.Results, "nothing is current at the captured instant")
		assert.Equal(t, cfg.FactsCap*cfg.OverfetchFactor, env.CandidateLimit)
		assert.False(t, env.ScanLimited, "excluded facts do not fill the ranked window")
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

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything", nil)
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.False(t, env.ScanLimited)
		assert.Len(t, env.Results, cfg.FactsCap, "survivors beyond the facts cap are cut")
		assert.True(t, env.Truncated, "the output cap clipped the ranked survivors")
	})

	t.Run("eligible window below candidate limit exceeds fact cap", func(t *testing.T) {
		edges := futureEdges(clock, cfg.FactsCap*cfg.OverfetchFactor)
		// The first 25 ranked edges are current: 25 survivors, cap 20.
		for i := 0; i < 25; i++ {
			edges[i].ValidAt = nil
		}
		port := &fakeSearchPort{edges: edges}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything", nil)
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.False(t, env.ScanLimited)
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

	out, err := shaper.SearchMemoryFacts(t.Context(), group, "who knows whom", nil)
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
			case "uuid", "text", "source", "target", "episodes", "valid_at", "invalid_at", "validity_status":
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

		_, err := shaper.SearchMemoryFacts(t.Context(), group, "q", nil)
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

	out, err := shaper.SearchMemoryFacts(t.Context(), "7", "boundaries", nil)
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

			out, err := shaper.ListEpisodes(t.Context(), group, tt.limit, nil)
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
		out, err := shaper.ListEpisodes(t.Context(), group, nil, nil)
		require.NoError(t, err)
		assert.Contains(t, out, `"results":[]`)
		assert.Contains(t, out, `"truncated":false`)
	})

	t.Run("engine error is actionable", func(t *testing.T) {
		port := &fakeSearchPort{episodesErr: fmt.Errorf("window query timed out")}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)
		_, err := shaper.ListEpisodes(t.Context(), group, nil, nil)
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

	out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything", nil)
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
	_, err = shaper.SearchMemoryFacts(t.Context(), "7", "who knows whom", nil)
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
	_, err = shaper.SearchMemoryFacts(t.Context(), "7", "q", nil)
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

	wantFacts, err := quiet.SearchMemoryFacts(t.Context(), group, "who knows whom", nil)
	require.NoError(t, err)
	gotFacts, err := measured.SearchMemoryFacts(t.Context(), group, "who knows whom", nil)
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

			out, err := shaper.ListEpisodes(t.Context(), "9", nil, nil)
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

// describeGroups renders one field's OR-of-AND list as one string per
// alternative ("IS NULL", or operator plus bound instant), so exact
// shape assertions compare readable signatures instead of nested
// pointer structures.
func describeGroups(t *testing.T, groups [][]search.DateFilter) []string {
	t.Helper()
	out := make([]string, 0, len(groups))
	for _, group := range groups {
		parts := make([]string, 0, len(group))
		for _, f := range group {
			if f.Date == nil {
				parts = append(parts, f.Op.String())
				continue
			}
			parts = append(parts, fmt.Sprintf("%s %s", f.Op, f.Date.Format(time.RFC3339Nano)))
		}
		out = append(out, strings.Join(parts, " AND "))
	}
	return out
}

// assertFilterField pins one engine date field: nil when want is nil
// (never empty-but-present), else the exact group signature.
func assertFilterField(t *testing.T, got [][]search.DateFilter, want []string) {
	t.Helper()
	if want == nil {
		assert.Nil(t, got, "an unfiltered field must stay unset, never empty-but-present")
		return
	}
	require.NotNil(t, got)
	assert.Equal(t, want, describeGroups(t, got))
}

// factBounds returns reusable aligned bound instants for the resolution
// tests: April bounds that enclose February..June stored windows.
func factBounds() (lower, upper, reversedLower, asOf time.Time) {
	return time.Date(2026, 4, 1, 0, 0, 0, 0, time.UTC),
		time.Date(2026, 4, 30, 12, 0, 0, 0, time.UTC),
		time.Date(2026, 5, 1, 0, 0, 0, 0, time.UTC),
		time.Date(2026, 4, 15, 6, 0, 0, 0, time.UTC)
}

// TestResolveFactAdmissionRuleMatrix pins one case per interaction-table
// row: rule state, exact filter groups or nil, both rejections, and
// created_at composition on every path.
func TestResolveFactAdmissionRuleMatrix(t *testing.T) {
	lower, upper, _, asOf := factBounds()
	lowerS := lower.Format(time.RFC3339Nano)
	upperS := upper.Format(time.RFC3339Nano)
	asOfS := asOf.Format(time.RFC3339Nano)
	tests := []struct {
		name         string
		temporal     *FactSearchTemporal
		wantImplicit bool
		wantValid    []string
		wantInvalid  []string
		wantCreated  []string
		wantErrIn    string
	}{
		{
			name:         "nil group keeps the implicit rule",
			temporal:     nil,
			wantImplicit: true,
		},
		{
			name:         "all-zero group keeps the implicit rule",
			temporal:     &FactSearchTemporal{},
			wantImplicit: true,
		},
		{
			name:         "explicit false equals omission",
			temporal:     &FactSearchTemporal{IncludeInvalidated: false},
			wantImplicit: true,
		},
		{
			name:         "created-only composes on the implicit rule",
			temporal:     &FactSearchTemporal{CreatedAtAfter: &lower, CreatedAtBefore: &upper},
			wantImplicit: true,
			wantCreated:  []string{fmt.Sprintf(">= %s AND <= %s", lowerS, upperS)},
		},
		{
			name:        "valid_at_after replaces with the explicit rule",
			temporal:    &FactSearchTemporal{ValidAtAfter: &lower, CreatedAtAfter: &lower},
			wantValid:   []string{"IS NULL", fmt.Sprintf(">= %s", lowerS)},
			wantCreated: []string{fmt.Sprintf(">= %s", lowerS)},
		},
		{
			name:      "valid_at range is one conjunction beside the abstain arm",
			temporal:  &FactSearchTemporal{ValidAtAfter: &lower, ValidAtBefore: &upper},
			wantValid: []string{"IS NULL", fmt.Sprintf(">= %s AND <= %s", lowerS, upperS)},
			wantErrIn: "",
		},
		{
			name:        "as_of builds the half-open window",
			temporal:    &FactSearchTemporal{AsOf: &asOf, CreatedAtBefore: &upper},
			wantValid:   []string{"IS NULL", fmt.Sprintf("<= %s", asOfS)},
			wantInvalid: []string{"IS NULL", fmt.Sprintf("> %s", asOfS)},
			wantCreated: []string{fmt.Sprintf("<= %s", upperS)},
		},
		{
			name:      "as_of plus a validity bound is rejected",
			temporal:  &FactSearchTemporal{AsOf: &asOf, ValidAtAfter: &lower},
			wantErrIn: "as_of cannot be combined with explicit validity bounds (valid_at_after supplied)",
		},
		{
			name:      "reversed created_at pair is rejected even alone",
			temporal:  &FactSearchTemporal{CreatedAtAfter: &upper, CreatedAtBefore: &lower},
			wantErrIn: fmt.Sprintf("created_at_after %s is later than created_at_before %s", upperS, lowerS),
		},
		{
			name:        "include_invalidated true lifts validity admission",
			temporal:    &FactSearchTemporal{IncludeInvalidated: true, AsOf: &asOf, CreatedAtAfter: &lower},
			wantCreated: []string{fmt.Sprintf(">= %s", lowerS)},
		},
		{
			name:         "include_invalidated true without created bounds carries no filter",
			temporal:     &FactSearchTemporal{IncludeInvalidated: true},
			wantImplicit: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			admission, err := resolveFactAdmission(tt.temporal)
			if tt.wantErrIn != "" {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.wantErrIn)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.wantImplicit, admission.implicit)
			if tt.wantValid == nil && tt.wantInvalid == nil && tt.wantCreated == nil {
				assert.Nil(t, admission.edgeFilter, "no groups at all means no filter")
				return
			}
			require.NotNil(t, admission.edgeFilter)
			assertFilterField(t, admission.edgeFilter.ValidAt, tt.wantValid)
			assertFilterField(t, admission.edgeFilter.InvalidAt, tt.wantInvalid)
			assertFilterField(t, admission.edgeFilter.CreatedAt, tt.wantCreated)
			assert.Nil(t, admission.edgeFilter.ExpiredAt, "expired_at is never filtered")
		})
	}
}

// TestResolveFactAdmissionIgnoredWarnLog pins the single warn under
// include_invalidated=true: exactly one record naming the ignored
// parameters, and none when nothing was ignored.
func TestResolveFactAdmissionIgnoredWarnLog(t *testing.T) {
	logs := captureScoreLogs(t)
	_, lower, upper, _ := factBounds()
	ignoredMsg := "include_invalidated=true ignores validity parameters"

	_, err := resolveFactAdmission(&FactSearchTemporal{IncludeInvalidated: true, CreatedAtAfter: &lower})
	require.NoError(t, err)
	assert.Equal(t, 0, logs.FilterLevelExact(zapcore.WarnLevel).Len(), "true with nothing ignored stays silent")

	asOf := time.Date(2026, 4, 15, 6, 0, 0, 0, time.UTC)
	_, err = resolveFactAdmission(&FactSearchTemporal{
		IncludeInvalidated: true,
		AsOf:               &asOf,
		ValidAtAfter:       &upper,
		ValidAtBefore:      &lower,
		CreatedAtAfter:     &lower,
	})
	require.NoError(t, err, "a reversed validity pair under true is ignored, not rejected")

	warns := logs.FilterLevelExact(zapcore.WarnLevel).FilterMessage(ignoredMsg)
	require.Len(t, warns.All(), 1, "exactly one warn names the ignored parameters")
	fields := warns.All()[0].ContextMap()
	assert.Equal(t, "graphmemory-shaper", fields["component"])
	names := fmt.Sprintf("%v", fields["ignored_parameters"])
	for _, want := range []string{"valid_at_after", "valid_at_before", "as_of"} {
		assert.Contains(t, names, want)
	}
	assert.NotContains(t, names, "created_at_after", "created_at bounds compose under true and are never ignored")
}

// TestFactSearchTwoStageValidation pins the semantic stage: operative
// reversed pairs reject, validity pairs under include_invalidated=true
// are ignored-and-warned instead, created_at pairs stay operative under
// true, and equal bounds are legal.
func TestFactSearchTwoStageValidation(t *testing.T) {
	lower, upper, reversed, _ := factBounds()
	tests := []struct {
		name      string
		temporal  *FactSearchTemporal
		wantErr   bool
		errIn     string
		wantWarns int
	}{
		{
			name:     "reversed valid_at pair rejects when operative",
			temporal: &FactSearchTemporal{ValidAtAfter: &reversed, ValidAtBefore: &lower},
			wantErr:  true,
			errIn:    "valid_at_after",
		},
		{
			name:     "reversed invalid_at pair rejects when operative",
			temporal: &FactSearchTemporal{InvalidAtAfter: &reversed, InvalidAtBefore: &lower},
			wantErr:  true,
			errIn:    "invalid_at_after",
		},
		{
			name:     "reversed created_at pair rejects",
			temporal: &FactSearchTemporal{CreatedAtAfter: &reversed, CreatedAtBefore: &lower},
			wantErr:  true,
			errIn:    "created_at_after",
		},
		{
			name:      "reversed validity pair under true is ignored and warned",
			temporal:  &FactSearchTemporal{IncludeInvalidated: true, ValidAtAfter: &reversed, ValidAtBefore: &lower},
			wantWarns: 1,
		},
		{
			name:     "reversed created_at pair under true still rejects",
			temporal: &FactSearchTemporal{IncludeInvalidated: true, CreatedAtAfter: &reversed, CreatedAtBefore: &lower},
			wantErr:  true,
			errIn:    "created_at_after",
		},
		{
			name:     "equal valid_at bounds are a legal single-instant range",
			temporal: &FactSearchTemporal{ValidAtAfter: &lower, ValidAtBefore: &lower},
		},
		{
			name:     "equal invalid_at bounds are a legal single-instant range",
			temporal: &FactSearchTemporal{InvalidAtAfter: &upper, InvalidAtBefore: &upper},
		},
		{
			name:     "equal created_at bounds are a legal single-instant range",
			temporal: &FactSearchTemporal{CreatedAtAfter: &lower, CreatedAtBefore: &lower},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logs := captureScoreLogs(t)
			admission, err := resolveFactAdmission(tt.temporal)
			if tt.wantErr {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.errIn)
				assert.Contains(t, err.Error(), "Swap the bounds or omit one and retry")
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.wantWarns,
				logs.FilterLevelExact(zapcore.WarnLevel).FilterMessage("include_invalidated=true ignores validity parameters").Len())
			if tt.wantWarns > 0 && admission.edgeFilter != nil {
				assert.Nil(t, admission.edgeFilter.ValidAt, "ignored validity parameters leave the field unset")
				assert.Nil(t, admission.edgeFilter.InvalidAt, "ignored validity parameters leave the field unset")
			}
		})
	}
}

// TestFactFilterGroupShapes pins every shape-table row against the exact
// OR-of-AND structure: operators, bound values, and null-arm presence or
// absence.
func TestFactFilterGroupShapes(t *testing.T) {
	lower, upper, _, asOf := factBounds()
	lowerS := lower.Format(time.RFC3339Nano)
	upperS := upper.Format(time.RFC3339Nano)
	asOfS := asOf.Format(time.RFC3339Nano)
	tests := []struct {
		name        string
		temporal    *FactSearchTemporal
		wantValid   []string
		wantInvalid []string
		wantCreated []string
	}{
		{
			name:      "valid_at_after",
			temporal:  &FactSearchTemporal{ValidAtAfter: &lower},
			wantValid: []string{"IS NULL", fmt.Sprintf(">= %s", lowerS)},
		},
		{
			name:      "valid_at_before",
			temporal:  &FactSearchTemporal{ValidAtBefore: &upper},
			wantValid: []string{"IS NULL", fmt.Sprintf("<= %s", upperS)},
		},
		{
			name:      "valid_at both bounds",
			temporal:  &FactSearchTemporal{ValidAtAfter: &lower, ValidAtBefore: &upper},
			wantValid: []string{"IS NULL", fmt.Sprintf(">= %s AND <= %s", lowerS, upperS)},
		},
		{
			name:        "invalid_at_after carries the null arm",
			temporal:    &FactSearchTemporal{InvalidAtAfter: &lower},
			wantInvalid: []string{"IS NULL", fmt.Sprintf(">= %s", lowerS)},
		},
		{
			name:        "invalid_at_before carries no null arm",
			temporal:    &FactSearchTemporal{InvalidAtBefore: &upper},
			wantInvalid: []string{fmt.Sprintf("<= %s", upperS)},
		},
		{
			name:        "invalid_at both bounds carry no null arm",
			temporal:    &FactSearchTemporal{InvalidAtAfter: &lower, InvalidAtBefore: &upper},
			wantInvalid: []string{fmt.Sprintf(">= %s AND <= %s", lowerS, upperS)},
		},
		{
			name:        "created_at_after",
			temporal:    &FactSearchTemporal{CreatedAtAfter: &lower},
			wantCreated: []string{fmt.Sprintf(">= %s", lowerS)},
		},
		{
			name:        "created_at_before",
			temporal:    &FactSearchTemporal{CreatedAtBefore: &upper},
			wantCreated: []string{fmt.Sprintf("<= %s", upperS)},
		},
		{
			name:        "created_at both bounds",
			temporal:    &FactSearchTemporal{CreatedAtAfter: &lower, CreatedAtBefore: &upper},
			wantCreated: []string{fmt.Sprintf(">= %s AND <= %s", lowerS, upperS)},
		},
		{
			name:        "as_of half-open window with strict invalid-at arm",
			temporal:    &FactSearchTemporal{AsOf: &asOf},
			wantValid:   []string{"IS NULL", fmt.Sprintf("<= %s", asOfS)},
			wantInvalid: []string{"IS NULL", fmt.Sprintf("> %s", asOfS)},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			admission, err := resolveFactAdmission(tt.temporal)
			require.NoError(t, err)
			require.NotNil(t, admission.edgeFilter)
			assertFilterField(t, admission.edgeFilter.ValidAt, tt.wantValid)
			assertFilterField(t, admission.edgeFilter.InvalidAt, tt.wantInvalid)
			assertFilterField(t, admission.edgeFilter.CreatedAt, tt.wantCreated)
			assert.Nil(t, admission.edgeFilter.ExpiredAt)
		})
	}
}

// dateFilterHolds evaluates one comparison under three-valued logic: a
// null stored value fails every comparison and satisfies only IS NULL.
func dateFilterHolds(f search.DateFilter, value *time.Time) bool {
	if f.Op == search.DateIsNull {
		return value == nil
	}
	if value == nil || f.Date == nil {
		return false
	}
	switch f.Op {
	case search.DateEq:
		return value.Equal(*f.Date)
	case search.DateNeq:
		return !value.Equal(*f.Date)
	case search.DateGt:
		return value.After(*f.Date)
	case search.DateLt:
		return value.Before(*f.Date)
	case search.DateGte:
		return !value.Before(*f.Date)
	case search.DateLte:
		return !value.After(*f.Date)
	default:
		return false
	}
}

// fieldAdmits evaluates one field's OR-of-AND groups; an unfiltered
// field (nil groups) constrains nothing.
func fieldAdmits(groups [][]search.DateFilter, value *time.Time) bool {
	if groups == nil {
		return true
	}
	for _, group := range groups {
		all := true
		for _, f := range group {
			if !dateFilterHolds(f, value) {
				all = false
				break
			}
		}
		if all {
			return true
		}
	}
	return false
}

// TestFactFilterNullSemanticsCorpus evaluates the constructed groups
// against the null lattice with the in-test three-valued predicate; the
// expected outcomes are the spec split rule itself, not engine behavior.
func TestFactFilterNullSemanticsCorpus(t *testing.T) {
	feb := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)
	june := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)
	validL := time.Date(2026, 4, 1, 0, 0, 0, 0, time.UTC)
	validU := time.Date(2026, 4, 30, 0, 0, 0, 0, time.UTC)
	invalL := time.Date(2026, 4, 15, 0, 0, 0, 0, time.UTC)
	invalU := time.Date(2026, 7, 1, 0, 0, 0, 0, time.UTC)
	asOfPast := time.Date(2026, 3, 15, 0, 0, 0, 0, time.UTC)
	asOfAtEnd := june

	fixtures := []struct {
		name      string
		validAt   *time.Time
		invalidAt *time.Time
	}{
		{"both null", nil, nil},
		{"valid set never ended", &feb, nil},
		{"valid null ended june", nil, &june},
		{"dated feb to june", &feb, &june},
		{"begins exactly at june", &june, nil},
	}

	shapes := []struct {
		name     string
		temporal *FactSearchTemporal
		want     map[string]bool
	}{
		{
			name:     "valid_at_after abstains on null",
			temporal: &FactSearchTemporal{ValidAtAfter: &validL},
			want: map[string]bool{
				"both null": true, "valid set never ended": false,
				"valid null ended june": true, "dated feb to june": false,
				"begins exactly at june": true,
			},
		},
		{
			name:     "valid_at_before abstains on null",
			temporal: &FactSearchTemporal{ValidAtBefore: &validU},
			want: map[string]bool{
				"both null": true, "valid set never ended": true,
				"valid null ended june": true, "dated feb to june": true,
				"begins exactly at june": false,
			},
		},
		{
			name:     "valid_at range abstains on null and conjoins bounds",
			temporal: &FactSearchTemporal{ValidAtAfter: &validL, ValidAtBefore: &validU},
			want: map[string]bool{
				"both null": true, "valid set never ended": false,
				"valid null ended june": true, "dated feb to june": false,
				"begins exactly at june": false,
			},
		},
		{
			name:     "invalid_at_after admits never-ended via the null arm",
			temporal: &FactSearchTemporal{InvalidAtAfter: &invalL},
			want: map[string]bool{
				"both null": true, "valid set never ended": true,
				"valid null ended june": true, "dated feb to june": true,
				"begins exactly at june": true,
			},
		},
		{
			name:     "invalid_at_before fails never-ended",
			temporal: &FactSearchTemporal{InvalidAtBefore: &invalU},
			want: map[string]bool{
				"both null": false, "valid set never ended": false,
				"valid null ended june": true, "dated feb to june": true,
				"begins exactly at june": false,
			},
		},
		{
			name:     "invalid_at range fails never-ended",
			temporal: &FactSearchTemporal{InvalidAtAfter: &invalL, InvalidAtBefore: &invalU},
			want: map[string]bool{
				"both null": false, "valid set never ended": false,
				"valid null ended june": true, "dated feb to june": true,
				"begins exactly at june": false,
			},
		},
		{
			name:     "as_of covers a stored window at T",
			temporal: &FactSearchTemporal{AsOf: &asOfPast},
			want: map[string]bool{
				"both null": true, "valid set never ended": true,
				"valid null ended june": true, "dated feb to june": true,
				"begins exactly at june": false,
			},
		},
		{
			name:     "as_of excludes a fact ended exactly at T but includes never-ended",
			temporal: &FactSearchTemporal{AsOf: &asOfAtEnd},
			want: map[string]bool{
				"both null": true, "valid set never ended": true,
				"valid null ended june": false, "dated feb to june": false,
				"begins exactly at june": true,
			},
		},
	}
	for _, shape := range shapes {
		t.Run(shape.name, func(t *testing.T) {
			admission, err := resolveFactAdmission(shape.temporal)
			require.NoError(t, err)
			require.NotNil(t, admission.edgeFilter)
			for _, fx := range fixtures {
				require.Contains(t, shape.want, fx.name, "every fixture needs a hand-derived expectation")
				got := fieldAdmits(admission.edgeFilter.ValidAt, fx.validAt) &&
					fieldAdmits(admission.edgeFilter.InvalidAt, fx.invalidAt)
				assert.Equal(t, shape.want[fx.name], got, "fixture %s", fx.name)
			}
		})
	}
}

// TestFactSearchGroupsReachEngineInput pins the seam: resolved groups
// ride the engine search input's EdgeFilter, an unfiltered call carries
// none, and a semantic rejection makes no engine call at all.
func TestFactSearchGroupsReachEngineInput(t *testing.T) {
	port := &fakeSearchPort{}
	shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return shapingClock() }, nil)
	lower, upper, _, asOf := factBounds()

	t.Run("explicit groups ride the engine input", func(t *testing.T) {
		port.searchInputs = nil
		_, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{ValidAtAfter: &lower, CreatedAtBefore: &upper})
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		in := port.searchInputs[0]
		require.NotNil(t, in.EdgeFilter)
		assertFilterField(t, in.EdgeFilter.ValidAt, []string{"IS NULL", fmt.Sprintf(">= %s", lower.Format(time.RFC3339Nano))})
		assert.Nil(t, in.EdgeFilter.InvalidAt)
		assertFilterField(t, in.EdgeFilter.CreatedAt, []string{fmt.Sprintf("<= %s", upper.Format(time.RFC3339Nano))})
	})

	t.Run("nil group carries current filter", func(t *testing.T) {
		port.searchInputs = nil
		_, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", nil)
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		assert.NotNil(t, port.searchInputs[0].EdgeFilter)
	})

	t.Run("all-zero group carries current filter", func(t *testing.T) {
		port.searchInputs = nil
		_, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{})
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		assert.NotNil(t, port.searchInputs[0].EdgeFilter)
	})

	t.Run("include_invalidated true carries only created groups", func(t *testing.T) {
		port.searchInputs = nil
		_, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{IncludeInvalidated: true, ValidAtAfter: &lower, CreatedAtBefore: &upper})
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		in := port.searchInputs[0]
		require.NotNil(t, in.EdgeFilter)
		assert.Nil(t, in.EdgeFilter.ValidAt, "validity admission is lifted under true")
		assert.Nil(t, in.EdgeFilter.InvalidAt)
		assertFilterField(t, in.EdgeFilter.CreatedAt, []string{fmt.Sprintf("<= %s", upper.Format(time.RFC3339Nano))})
	})

	t.Run("semantic rejection makes no engine call", func(t *testing.T) {
		port.searchInputs = nil
		_, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{AsOf: &asOf, ValidAtAfter: &lower})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "as_of cannot be combined")
		assert.Empty(t, port.searchInputs, "a rejection must reach no seam")
	})
}

// edgeCreatedAt is the deterministic graph-processing stamp every
// datedEdge fixture carries, so created_at-bound simulations compare
// against a real instant instead of the zero time.
var edgeCreatedAt = time.Date(2026, 10, 31, 8, 0, 0, 0, time.UTC)

// datedEdge builds one ranked edge with explicit validity dates; nil
// dates mean unknown attribution. The UUID fixes the rank position.
func datedEdge(uuid string, validAt, invalidAt *time.Time) models.EntityEdge {
	return models.EntityEdge{
		UUID:           uuid,
		Fact:           fmt.Sprintf("fact of %s", uuid),
		ValidAt:        validAt,
		InvalidAt:      invalidAt,
		CreatedAt:      edgeCreatedAt,
		SourceNodeUUID: "src-uuid",
		TargetNodeUUID: "tgt-uuid",
	}
}

// applyEdgeFilter simulates the engine's pre-fusion admission in-test:
// an edge passes when every filtered date field's OR-list holds against
// it. A nil filter admits everything (the unfiltered default input).
func applyEdgeFilter(f *search.EdgeSearchFilter, edge models.EntityEdge) bool {
	if f == nil {
		return true
	}
	return fieldAdmits(f.ValidAt, edge.ValidAt) &&
		fieldAdmits(f.InvalidAt, edge.InvalidAt) &&
		fieldAdmits(f.CreatedAt, &edge.CreatedAt)
}

// filterAdmittedUUIDs applies the recorded filter to a corpus with the
// in-test predicate and returns the admitted UUIDs in rank order — the
// pre-fusion admission the real engine performs inside its candidate
// statements, which the recording fake does not evaluate.
func filterAdmittedUUIDs(t *testing.T, f *search.EdgeSearchFilter, edges []models.EntityEdge) []string {
	t.Helper()
	var out []string
	for _, edge := range edges {
		if applyEdgeFilter(f, edge) {
			out = append(out, edge.UUID)
		}
	}
	return out
}

// currentUUIDs returns the post-ranking default-rule survivors of a
// corpus at asOf, in rank order.
func currentUUIDs(edges []models.EntityEdge, asOf time.Time) []string {
	var out []string
	for _, edge := range edges {
		if factCurrentAsOf(edge, asOf) {
			out = append(out, edge.UUID)
		}
	}
	return out
}

// resultUUIDs extracts the returned envelope's fact UUIDs in order.
func resultUUIDs(env decodedFactEnvelope) []string {
	out := make([]string, 0, len(env.Results))
	for _, r := range env.Results {
		out = append(out, r.UUID)
	}
	return out
}

// mixedFactCorpus is a below-cap ranked corpus spanning the currency
// lattice at the clock: ended-before, current, unknown-dated, and
// future-valid facts, so any wrong cut or filter shape changes the
// admitted set. All-current corpora make set assertions vacuous.
func mixedFactCorpus(clock time.Time) []models.EntityEdge {
	began := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	ended := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)
	future := clock.Add(720 * time.Hour)
	return []models.EntityEdge{
		datedEdge("e-ended", &began, &ended),
		datedEdge("e-current", &began, nil),
		datedEdge("e-null", nil, nil),
		datedEdge("e-future", &future, nil),
		datedEdge("e-current2", &began, nil),
	}
}

// enforceBelowWindowCaps asserts the completeness preconditions the
// set-level placement properties require: the corpus fits the candidate
// window and the fact cap, and the encoded envelope sits strictly
// inside the byte budget (no clipping anywhere).
func enforceBelowWindowCaps(t *testing.T, cfg config.GraphMemorySearchConfig, edges []models.EntityEdge, out string) {
	t.Helper()
	require.LessOrEqual(t, len(edges), cfg.FactsCap*cfg.OverfetchFactor, "corpus must fit the candidate window")
	require.LessOrEqual(t, len(edges), cfg.FactsCap, "corpus must fit the fact cap")
	require.Less(t, len(out), cfg.ResultBudgetBytes, "the budget must admit the full envelope")
}

// TestFactSearchDefaultPathByteIdentical pins the default path: a nil
// temporal group produces today's exact envelope bytes and metadata, on
// both scan_limited branches (reranker disabled: window-count comparison;
// enabled: engine rerank-truncation flag).
func TestFactSearchDefaultPathByteIdentical(t *testing.T) {
	clock := shapingClock()
	began := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	ended := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)
	future := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
	corpus := []models.EntityEdge{
		datedEdge("e-cur-1", nil, nil),
		datedEdge("e-cur-2", nil, nil),
		datedEdge("e-ended", &began, &ended),
		datedEdge("e-future", &future, nil),
	}
	miss := fmt.Sprintf(`{"uuid":%q,"name_missing":true}`, "src-uuid")
	missT := fmt.Sprintf(`{"uuid":%q,"name_missing":true}`, "tgt-uuid")
	golden := fmt.Sprintf(
		`{"evaluated_at":"2026-11-02T12:00:00Z","basis":"server_time","results":[{"uuid":"e-cur-1","text":"fact of e-cur-1","source":%s,"target":%s,"validity_status":"unknown"},{"uuid":"e-cur-2","text":"fact of e-cur-2","source":%s,"target":%s,"validity_status":"unknown"}],"candidate_limit":60,"scan_limited":false,"truncated":false}`,
		miss, missT, miss, missT)

	t.Run("reranker disabled keeps the window-count scan_limited", func(t *testing.T) {
		port := &fakeSearchPort{edges: corpus}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything", nil)
		require.NoError(t, err)
		assert.Equal(t, golden, out, "default path stays byte-identical")
		assert.NotNil(t, port.searchInputs[0].EdgeFilter)
	})

	t.Run("reranker enabled reads the engine truncation flag", func(t *testing.T) {
		cfg := rerankerEnabledConfig(nil)
		port := &fakeSearchPort{edges: corpus}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "anything", nil)
		require.NoError(t, err)
		assert.Equal(t, golden, out, "scan_limited false when the rerank window was not truncated")

		goldenTruncated := fmt.Sprintf(
			`{"evaluated_at":"2026-11-02T12:00:00Z","basis":"server_time","results":[{"uuid":"e-cur-1","text":"fact of e-cur-1","source":%s,"target":%s,"validity_status":"unknown"},{"uuid":"e-cur-2","text":"fact of e-cur-2","source":%s,"target":%s,"validity_status":"unknown"}],"candidate_limit":60,"scan_limited":true,"truncated":false}`,
			miss, missT, miss, missT)
		port2 := &fakeSearchPort{edges: corpus, rerankTruncated: true}
		shaper2 := NewSearchShaper(port2, cfg, func() time.Time { return clock }, nil)
		out2, err := shaper2.SearchMemoryFacts(t.Context(), "7", "anything", nil)
		require.NoError(t, err)
		assert.Equal(t, goldenTruncated, out2, "the truncated branch is byte-identical too: same results and candidate_limit, only scan_limited flips")
	})
}

// TestFactSearchExplicitFiltersPreFusion pins the explicit placement:
// resolved groups ride the engine input, and no post-ranking cut runs —
// a fact the implicit cut would remove survives when the caller's
// explicit rule admits it.
func TestFactSearchExplicitFiltersPreFusion(t *testing.T) {
	clock := shapingClock()
	began := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	ended := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)
	endedLate := time.Date(2026, 7, 1, 0, 0, 0, 0, time.UTC)
	corpus := []models.EntityEdge{
		datedEdge("e-ended", &began, &ended),
		datedEdge("e-current", &began, nil),
	}

	t.Run("invalid_at bounds admit an ended fact with no second cut", func(t *testing.T) {
		port := &fakeSearchPort{edges: corpus}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{
			InvalidAtAfter:  &began,
			InvalidAtBefore: &endedLate,
		})
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		filter := port.searchInputs[0].EdgeFilter
		require.NotNil(t, filter)
		assertFilterField(t, filter.InvalidAt, []string{
			fmt.Sprintf(">= %s AND <= %s", began.Format(time.RFC3339Nano), endedLate.Format(time.RFC3339Nano)),
		})
		env := decodeFacts(t, out)
		assert.Equal(t, []string{"e-ended"}, resultUUIDs(env),
			"the ended fact survives: the explicit rule admits pre-fusion and no post-ranking cut runs")
	})

	t.Run("as_of admits a fact no longer current at the clock", func(t *testing.T) {
		asOf := time.Date(2026, 3, 1, 0, 0, 0, 0, time.UTC)
		port := &fakeSearchPort{edges: corpus}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{AsOf: &asOf})
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		filter := port.searchInputs[0].EdgeFilter
		require.NotNil(t, filter)
		assertFilterField(t, filter.ValidAt, []string{"IS NULL", fmt.Sprintf("<= %s", asOf.Format(time.RFC3339Nano))})
		assertFilterField(t, filter.InvalidAt, []string{"IS NULL", fmt.Sprintf("> %s", asOf.Format(time.RFC3339Nano))})
		env := decodeFacts(t, out)
		assert.Equal(t, []string{"e-ended", "e-current"}, resultUUIDs(env),
			"the fact valid at T but ended before the clock survives the as_of rule")
	})
}

// TestFactSearchCurrentFilterPlacement pins current-validity admission
// before ranking, composed with created_at groups when supplied.
func TestFactSearchCurrentFilterPlacement(t *testing.T) {
	clock := shapingClock()
	corpus := mixedFactCorpus(clock)
	lower := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)

	t.Run("default path admits current candidates", func(t *testing.T) {
		port := &fakeSearchPort{edges: corpus}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", nil)
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.Equal(t, []string{"e-current", "e-null", "e-current2"}, resultUUIDs(env),
			"ended and future-valid facts are removed; unknown-dated facts stay")
		assert.NotNil(t, port.searchInputs[0].EdgeFilter)
	})

	t.Run("created_at composes with current validity", func(t *testing.T) {
		port := &fakeSearchPort{edges: corpus}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{CreatedAtAfter: &lower})
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		filter := port.searchInputs[0].EdgeFilter
		require.NotNil(t, filter)
		assertFilterField(t, filter.CreatedAt, []string{fmt.Sprintf(">= %s", lower.Format(time.RFC3339Nano))})
		assert.NotNil(t, filter.ValidAt)
		assert.NotNil(t, filter.InvalidAt)
		env := decodeFacts(t, out)
		assert.Equal(t, []string{"e-current", "e-null", "e-current2"}, resultUUIDs(env),
			"current admission also applies on the created_at-only path")
	})
}

// TestFactSearchEqualBoundInclusivity pins the inclusive-bound
// convention at exact equality, at admission-rule level: the recorded
// filter is applied to a corpus holding ended, unknown-dated, and
// future-valid facts, so a wrong operator or null arm changes the set.
func TestFactSearchEqualBoundInclusivity(t *testing.T) {
	clock := shapingClock()
	T := clock
	began := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	ended := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)
	future := clock.Add(720 * time.Hour)
	corpus := []models.EntityEdge{
		datedEdge("e-valid-at-T", &T, nil),
		datedEdge("e-invalid-at-T", nil, &T),
		datedEdge("e-ended", &began, &ended),
		datedEdge("e-null", nil, nil),
		datedEdge("e-future", &future, nil),
	}
	admittedFor := func(t *testing.T, temporal *FactSearchTemporal) []string {
		t.Helper()
		port := &fakeSearchPort{edges: corpus}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)
		_, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", temporal)
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		return filterAdmittedUUIDs(t, port.searchInputs[0].EdgeFilter, corpus)
	}

	t.Run("as_of includes valid_at == T and excludes invalid_at == T", func(t *testing.T) {
		got := admittedFor(t, &FactSearchTemporal{AsOf: &T})
		assert.ElementsMatch(t, []string{"e-valid-at-T", "e-null"}, got)
		assert.NotContains(t, got, "e-invalid-at-T", "the invalid-at arm is strictly greater-than")
		assert.NotContains(t, got, "e-ended")
		assert.NotContains(t, got, "e-future")
	})

	t.Run("valid_at_after == T admits the equality case", func(t *testing.T) {
		got := admittedFor(t, &FactSearchTemporal{ValidAtAfter: &T})
		assert.ElementsMatch(t, []string{"e-valid-at-T", "e-invalid-at-T", "e-null", "e-future"}, got,
			"lower bound is at-or-after, so later-valid facts and the null abstention all pass")
	})

	t.Run("valid_at_before == T admits the equality case", func(t *testing.T) {
		got := admittedFor(t, &FactSearchTemporal{ValidAtBefore: &T})
		assert.ElementsMatch(t, []string{"e-valid-at-T", "e-ended", "e-invalid-at-T", "e-null"}, got)
		assert.NotContains(t, got, "e-future")
	})

	t.Run("equal lower and upper bounds are a legal single-instant range", func(t *testing.T) {
		got := admittedFor(t, &FactSearchTemporal{ValidAtAfter: &T, ValidAtBefore: &T})
		assert.ElementsMatch(t, []string{"e-valid-at-T", "e-invalid-at-T", "e-null"}, got,
			"exactly the instant, plus both null-valid_at abstentions, minus the later-valid fact")
	})

	t.Run("date-only bounds mean midnight UTC on both sides", func(t *testing.T) {
		midnight := time.Date(2026, 11, 2, 0, 0, 0, 0, time.UTC)
		noon := time.Date(2026, 11, 2, 12, 0, 0, 0, time.UTC)
		dayCorpus := []models.EntityEdge{
			datedEdge("e-day-ended", &began, &ended),
			datedEdge("F_mid", &midnight, nil),
			datedEdge("F_noon", &noon, nil),
			datedEdge("e-day-future", &future, nil),
		}
		admitted := func(t *testing.T, temporal *FactSearchTemporal) []string {
			t.Helper()
			port := &fakeSearchPort{edges: dayCorpus}
			shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)
			_, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", temporal)
			require.NoError(t, err)
			require.Len(t, port.searchInputs, 1)
			return filterAdmittedUUIDs(t, port.searchInputs[0].EdgeFilter, dayCorpus)
		}

		after := admitted(t, &FactSearchTemporal{ValidAtAfter: &midnight})
		assert.ElementsMatch(t, []string{"F_mid", "F_noon", "e-day-future"}, after,
			"a date-only lower bound includes the whole bound day and every later validity")

		before := admitted(t, &FactSearchTemporal{ValidAtBefore: &midnight})
		assert.Contains(t, before, "F_mid", "midnight itself passes the upper bound at equality")
		assert.NotContains(t, before, "F_noon", "a date-only upper bound includes only the midnight instant")
		assert.Contains(t, before, "e-day-ended")
	})
}

// TestFactSearchAsOfEquivalencePreconditioned pins the cross-placement
// equivalence under enforced completeness preconditions: with the whole
// corpus inside the window, cap, and budget, the explicit as_of=clock
// rule admits the same set as the default post-ranking cut. Above the
// window, equivalence holds at the admission-rule level only.
func TestFactSearchAsOfEquivalencePreconditioned(t *testing.T) {
	clock := shapingClock()
	cfg := shapingTestConfig()
	corpus := mixedFactCorpus(clock)

	port := &fakeSearchPort{edges: corpus}
	shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

	defaultOut, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", nil)
	require.NoError(t, err)
	enforceBelowWindowCaps(t, cfg, corpus, defaultOut)
	defaultEnv := decodeFacts(t, defaultOut)

	asOfPort := &fakeSearchPort{edges: corpus}
	asOfShaper := NewSearchShaper(asOfPort, cfg, func() time.Time { return clock }, nil)
	_, err = asOfShaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{AsOf: &clock})
	require.NoError(t, err)
	require.Len(t, asOfPort.searchInputs, 1)
	explicitSet := filterAdmittedUUIDs(t, asOfPort.searchInputs[0].EdgeFilter, corpus)

	assert.ElementsMatch(t, currentUUIDs(corpus, clock), resultUUIDs(defaultEnv),
		"the default result equals the post-ranking survivors of the corpus")
	assert.ElementsMatch(t, currentUUIDs(corpus, clock), explicitSet,
		"under the preconditions, as_of=clock admits exactly the default cut's set")

	t.Run("above the window equivalence holds at admission-rule level only", func(t *testing.T) {
		began := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
		ended := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)
		above := make([]models.EntityEdge, cfg.FactsCap*cfg.OverfetchFactor+1)
		for i := range above {
			if i%2 == 0 {
				above[i] = datedEdge(fmt.Sprintf("e-big-cur-%02d", i), &began, nil)
			} else {
				above[i] = datedEdge(fmt.Sprintf("e-big-old-%02d", i), &began, &ended)
			}
		}
		// No result-set comparison here: above the window the ranked
		// sample the engine returns legitimately differs between the two
		// placements; only the admission rules must agree.
		admission, err := resolveFactAdmission(&FactSearchTemporal{AsOf: &clock})
		require.NoError(t, err)
		assert.ElementsMatch(t, currentUUIDs(above, clock), filterAdmittedUUIDs(t, admission.edgeFilter, above))
	})
}

// TestFactSearchIncludeInvalidatedSupersetPreconditioned pins the
// superset property under all three preconditions (window, cap, budget
// — no truncation anywhere): every default-result fact also returns
// under include_invalidated=true.
func TestFactSearchIncludeInvalidatedSupersetPreconditioned(t *testing.T) {
	clock := shapingClock()
	cfg := shapingTestConfig()
	corpus := mixedFactCorpus(clock)

	defaultPort := &fakeSearchPort{edges: corpus}
	defaultShaper := NewSearchShaper(defaultPort, cfg, func() time.Time { return clock }, nil)
	defaultOut, err := defaultShaper.SearchMemoryFacts(t.Context(), "7", "q", nil)
	require.NoError(t, err)
	enforceBelowWindowCaps(t, cfg, corpus, defaultOut)
	defaultUUIDs := resultUUIDs(decodeFacts(t, defaultOut))

	historyPort := &fakeSearchPort{edges: corpus}
	historyShaper := NewSearchShaper(historyPort, cfg, func() time.Time { return clock }, nil)
	historyOut, err := historyShaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{IncludeInvalidated: true})
	require.NoError(t, err)
	enforceBelowWindowCaps(t, cfg, corpus, historyOut)
	historyEnv := decodeFacts(t, historyOut)
	historySet := resultUUIDs(historyEnv)

	require.NotEmpty(t, historySet)
	require.Len(t, defaultUUIDs, 3, "the corpus is engineered so the default cut keeps three facts")
	for _, uuid := range defaultUUIDs {
		assert.Contains(t, historySet, uuid, "under the preconditions the history result contains the default result")
	}
	assert.Nil(t, historyPort.searchInputs[0].EdgeFilter,
		"true with no created bounds filters nothing: no validity admission, no created groups")
	assert.ElementsMatch(t, []string{"e-ended", "e-current", "e-null", "e-future", "e-current2"}, historySet,
		"with no cut and no validity filter the whole ranked corpus returns")
}

// TestFactSearchSupersetCounterexample pins the documented rank-order
// counterexample: with the fact cap binding, include_invalidated=true
// is NOT a superset of the default result despite a complete candidate
// window, because the uncapped pages rank differently under the cap.
func TestFactSearchSupersetCounterexample(t *testing.T) {
	clock := shapingClock()
	cfg := shapingTestConfig()
	cfg.FactsCap = 2
	cfg.OverfetchFactor = 2 // candidate limit 4, above the three-fact corpus
	began := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	ended := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)
	corpus := []models.EntityEdge{
		datedEdge("H1", &began, &ended),
		datedEdge("H2", &began, &ended),
		datedEdge("C1", &began, nil),
	}
	require.LessOrEqual(t, len(corpus), cfg.FactsCap*cfg.OverfetchFactor, "the candidate window holds the whole corpus")

	defaultPort := &fakeSearchPort{edges: corpus}
	defaultShaper := NewSearchShaper(defaultPort, cfg, func() time.Time { return clock }, nil)
	defaultOut, err := defaultShaper.SearchMemoryFacts(t.Context(), "7", "q", nil)
	require.NoError(t, err)
	require.Less(t, len(defaultOut), cfg.ResultBudgetBytes)
	defaultEnv := decodeFacts(t, defaultOut)
	assert.Equal(t, []string{"C1"}, resultUUIDs(defaultEnv), "the default cut keeps only the current fact")
	assert.False(t, defaultEnv.Truncated)

	historyPort := &fakeSearchPort{edges: corpus}
	historyShaper := NewSearchShaper(historyPort, cfg, func() time.Time { return clock }, nil)
	historyOut, err := historyShaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{IncludeInvalidated: true})
	require.NoError(t, err)
	require.Less(t, len(historyOut), cfg.ResultBudgetBytes)
	historyEnv := decodeFacts(t, historyOut)
	assert.Equal(t, []string{"H1", "H2"}, resultUUIDs(historyEnv),
		"the cap keeps the two ranked oldest facts and drops the current one")
	assert.True(t, historyEnv.Truncated, "the fact cap bind marks the result truncated")

	assert.NotContains(t, resultUUIDs(historyEnv), "C1",
		"NOT a superset: the default result's only fact is absent despite candidate completeness")

	// Without the precondition, containment holds at admission-rule
	// level only: the lifted rule admits every fact the default rule
	// admits (here: all three).
	admission, err := resolveFactAdmission(&FactSearchTemporal{IncludeInvalidated: true})
	require.NoError(t, err)
	assert.ElementsMatch(t,
		[]string{"H1", "H2", "C1"},
		filterAdmittedUUIDs(t, admission.edgeFilter, corpus),
		"at admission-rule level the lifted rule contains the default rule's set")
}

// episodeWindowAt builds one stored episode fixture with reference
// (ValidAt) and creation times. The engine returns episodes oldest-first;
// fixtures are scripted in that order.
func episodeWindowAt(uuid string, validAt, createdAt time.Time) models.EpisodicNode {
	return models.EpisodicNode{
		UUID:      uuid,
		Name:      fmt.Sprintf("episode %s", uuid),
		Content:   fmt.Sprintf("body of %s", uuid),
		ValidAt:   validAt,
		CreatedAt: createdAt,
	}
}

// decodedEpisodes is the minimal episode envelope view the window tests
// assert on.
type decodedEpisodes struct {
	Results []struct {
		UUID string `json:"uuid"`
	} `json:"results"`
	Truncated bool `json:"truncated"`
}

func decodeEpisodeWindowOutput(t *testing.T, out string) decodedEpisodes {
	t.Helper()
	var env decodedEpisodes
	require.NoError(t, json.Unmarshal([]byte(out), &env))
	return env
}

func episodeUUIDs(env decodedEpisodes) []string {
	out := make([]string, 0, len(env.Results))
	for _, r := range env.Results {
		out = append(out, r.UUID)
	}
	return out
}

// TestEpisodesWindowBeforeClosesEngineWindow pins the engine-native
// close: before supplies the inclusive EndTime at exactly the
// boundary-truncated instant; an absent before keeps the shaper's now.
func TestEpisodesWindowBeforeClosesEngineWindow(t *testing.T) {
	clock := shapingClock()
	// The boundary parser truncated the raw ...123456789 input once; the
	// shaper receives the microsecond-aligned instant and passes it
	// through verbatim — it never truncates a second time.
	want := time.Date(2026, 1, 15, 10, 0, 0, 123456000, time.UTC)

	port := &fakeSearchPort{episodes: []models.EpisodicNode{episodeWindowAt("e1", want.Add(-time.Hour), want.Add(-2*time.Hour))}}
	shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

	_, err := shaper.ListEpisodes(t.Context(), "7", nil, &EpisodeWindow{Before: &want})
	require.NoError(t, err)
	require.Len(t, port.episodeFilters, 1)
	endTime := port.episodeFilters[0].EndTime
	require.NotNil(t, endTime)
	assert.True(t, endTime.Equal(want), "EndTime carries the boundary-truncated instant verbatim: got %s, want %s", endTime.Format(time.RFC3339Nano), want.Format(time.RFC3339Nano))
	assert.Zero(t, endTime.Nanosecond()%int(time.Microsecond))

	port2 := &fakeSearchPort{episodes: []models.EpisodicNode{episodeWindowAt("e1", clock.Add(-time.Hour), clock.Add(-2*time.Hour))}}
	shaper2 := NewSearchShaper(port2, shapingTestConfig(), func() time.Time { return clock }, nil)
	_, err = shaper2.ListEpisodes(t.Context(), "7", nil, nil)
	require.NoError(t, err)
	require.Len(t, port2.episodeFilters, 1)
	endTime2 := port2.episodeFilters[0].EndTime
	require.NotNil(t, endTime2)
	assert.True(t, endTime2.Equal(clock.UTC()), "an absent before keeps the shaper-now close")
}

// TestEpisodesWindowAfterPostFilter pins the exact Go-side post-filter
// on the retrieved window, including the straddling case where the
// newest-N window crosses after.
func TestEpisodesWindowAfterPostFilter(t *testing.T) {
	clock := shapingClock()
	day := time.Date(2026, 1, 15, 0, 0, 0, 0, time.UTC)
	at := func(hour, minute int) time.Time { return time.Date(2026, 1, 15, hour, minute, 0, 0, time.UTC) }

	t.Run("after drops older episodes and keeps newest-first order", func(t *testing.T) {
		// Scripted oldest-first, as the engine returns them.
		episodes := []models.EpisodicNode{
			episodeWindowAt("e-1000", at(10, 0), day),
			episodeWindowAt("e-1100", at(11, 0), day),
			episodeWindowAt("e-1200", at(12, 0), day),
		}
		port := &fakeSearchPort{episodes: episodes}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		after := at(11, 0)
		limit := 3
		out, err := shaper.ListEpisodes(t.Context(), "7", &limit, &EpisodeWindow{After: &after})
		require.NoError(t, err)
		env := decodeEpisodeWindowOutput(t, out)
		assert.Equal(t, []string{"e-1200", "e-1100"}, episodeUUIDs(env), "10:00 drops; the rest reverse to newest-first")
		assert.False(t, env.Truncated, "window filtering never sets truncated")
	})

	t.Run("straddling newest-N window post-filters exactly", func(t *testing.T) {
		episodes := []models.EpisodicNode{
			episodeWindowAt("e-1000", at(10, 0), day),
			episodeWindowAt("e-1200", at(12, 0), day),
		}
		port := &fakeSearchPort{episodes: episodes}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		after := at(11, 0)
		limit := 2
		out, err := shaper.ListEpisodes(t.Context(), "7", &limit, &EpisodeWindow{After: &after})
		require.NoError(t, err)
		env := decodeEpisodeWindowOutput(t, out)
		assert.Equal(t, []string{"e-1200"}, episodeUUIDs(env), "only the episode at/after the bound survives the retrieved window")
		assert.False(t, env.Truncated)
	})
}

// TestEpisodesWindowEqualBoundsSingleInstant pins the legal single-instant
// window: equal bounds reject nothing, close the engine at the instant,
// and the after post-filter keeps exactly the episode referenced there.
func TestEpisodesWindowEqualBoundsSingleInstant(t *testing.T) {
	clock := shapingClock()
	instant := time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)
	episodes := []models.EpisodicNode{
		episodeWindowAt("e-0900", instant.Add(-time.Hour), instant.Add(-2*time.Hour)),
		episodeWindowAt("e-1000", instant, instant.Add(-time.Hour)),
	}
	port := &fakeSearchPort{episodes: episodes}
	shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

	out, err := shaper.ListEpisodes(t.Context(), "7", nil, &EpisodeWindow{Before: &instant, After: &instant})
	require.NoError(t, err, "equal bounds are a legal single-instant window")
	env := decodeEpisodeWindowOutput(t, out)
	assert.Equal(t, []string{"e-1000"}, episodeUUIDs(env), "the earlier-referenced episode drops; exactly the instant survives")
	require.Len(t, port.episodeFilters, 1)
	require.NotNil(t, port.episodeFilters[0].EndTime)
	assert.True(t, port.episodeFilters[0].EndTime.Equal(instant), "the engine window closes at the shared instant")
}

// TestEpisodesWindowAfterBeforeRejected pins the reversed-window
// rejection: after later than before is an actionable error naming both
// values, and no engine call runs.
func TestEpisodesWindowAfterBeforeRejected(t *testing.T) {
	clock := shapingClock()
	before := time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)
	after := time.Date(2026, 1, 15, 12, 0, 0, 0, time.UTC)
	port := &fakeSearchPort{}
	shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

	_, err := shaper.ListEpisodes(t.Context(), "7", nil, &EpisodeWindow{Before: &before, After: &after})
	require.Error(t, err)
	msg := err.Error()
	assert.Contains(t, msg, "after")
	assert.Contains(t, msg, "before")
	assert.Contains(t, msg, before.Format(time.RFC3339Nano))
	assert.Contains(t, msg, after.Format(time.RFC3339Nano))
	assert.Contains(t, msg, "Swap the bounds or omit one and retry")
	assert.Empty(t, port.episodeFilters, "a rejection reaches no engine call")
}

// TestEpisodesWindowSubMicrosecondEquality pins the precision contract
// from the received side: sub-microsecond inputs are truncated exactly
// once at the tool boundary, so two instants differing only below the
// microsecond arrive equal and form a legal single-instant window. The
// fixture instants mirror that boundary output.
func TestEpisodesWindowSubMicrosecondEquality(t *testing.T) {
	clock := shapingClock()
	rawBefore := time.Date(2026, 1, 15, 10, 0, 0, 100, time.UTC)
	rawAfter := time.Date(2026, 1, 15, 10, 0, 0, 900, time.UTC)
	// Mirror the single truncation the tool boundary already applied.
	before := rawBefore.Truncate(time.Microsecond)
	after := rawAfter.Truncate(time.Microsecond)
	assert.True(t, before.Equal(after), "the fixture premise: both truncate to the same microsecond")

	instant := before
	episodes := []models.EpisodicNode{
		episodeWindowAt("e-0900", instant.Add(-time.Hour), instant.Add(-2*time.Hour)),
		episodeWindowAt("e-1000", instant, instant.Add(-time.Hour)),
	}
	port := &fakeSearchPort{episodes: episodes}
	shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

	out, err := shaper.ListEpisodes(t.Context(), "7", nil, &EpisodeWindow{Before: &before, After: &after})
	require.NoError(t, err, "sub-microsecond differences never reach the comparison; equality is legal")
	env := decodeEpisodeWindowOutput(t, out)
	assert.Equal(t, []string{"e-1000"}, episodeUUIDs(env))
}

// TestEpisodesWindowTruncatedDualSemantics pins that truncated keeps its
// dual meaning — cap clamp or budget clip — and that window filtering
// alone never sets it.
func TestEpisodesWindowTruncatedDualSemantics(t *testing.T) {
	clock := shapingClock()
	day := time.Date(2026, 1, 15, 0, 0, 0, 0, time.UTC)
	at := func(hour int) time.Time { return time.Date(2026, 1, 15, hour, 0, 0, 0, time.UTC) }
	episodes := []models.EpisodicNode{
		episodeWindowAt("e-1000", at(10), day),
		episodeWindowAt("e-1100", at(11), day),
		episodeWindowAt("e-1200", at(12), day),
	}

	t.Run("cap clamp sets truncated", func(t *testing.T) {
		port := &fakeSearchPort{episodes: episodes}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		limit := 60 // above the 50 hard cap
		after := at(10)
		out, err := shaper.ListEpisodes(t.Context(), "7", &limit, &EpisodeWindow{After: &after})
		require.NoError(t, err)
		env := decodeEpisodeWindowOutput(t, out)
		assert.Len(t, env.Results, 3, "the window matches every scripted episode")
		assert.True(t, env.Truncated, "the cap clamp still reports truncation alongside a window")
	})

	t.Run("budget clip sets truncated", func(t *testing.T) {
		cfg := shapingTestConfig()
		cfg.ResultBudgetBytes = 200 // holds one result, not two
		port := &fakeSearchPort{episodes: episodes}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		after := at(11)
		out, err := shaper.ListEpisodes(t.Context(), "7", nil, &EpisodeWindow{After: &after})
		require.NoError(t, err)
		env := decodeEpisodeWindowOutput(t, out)
		assert.NotEmpty(t, env.Results)
		assert.True(t, env.Truncated, "the budget clip marks the envelope truncated with a window applied")
	})

	t.Run("window filtering alone never sets truncated", func(t *testing.T) {
		port := &fakeSearchPort{episodes: episodes}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		after := at(11)
		out, err := shaper.ListEpisodes(t.Context(), "7", nil, &EpisodeWindow{After: &after})
		require.NoError(t, err)
		env := decodeEpisodeWindowOutput(t, out)
		assert.Equal(t, []string{"e-1200", "e-1100"}, episodeUUIDs(env), "the window dropped an episode")
		assert.False(t, env.Truncated, "dropping episodes through the window is not truncation")
	})
}

// TestEpisodesWindowDefaultUnchanged pins the default path: an absent
// window and an all-nil window group produce identical bytes, newest-first
// order and limit behavior are unchanged, and fully-tied episodes at the
// limit are asserted at count level only (no unique tie-breaker exists).
func TestEpisodesWindowDefaultUnchanged(t *testing.T) {
	clock := shapingClock()
	day := time.Date(2026, 1, 15, 0, 0, 0, 0, time.UTC)
	at := func(hour int) time.Time { return time.Date(2026, 1, 15, hour, 0, 0, 0, time.UTC) }
	episodes := []models.EpisodicNode{
		episodeWindowAt("e-1000", at(10), day),
		episodeWindowAt("e-1100", at(11), day),
		episodeWindowAt("e-1200", at(12), day),
	}
	run := func(window *EpisodeWindow) string {
		port := &fakeSearchPort{episodes: episodes}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)
		out, err := shaper.ListEpisodes(t.Context(), "7", nil, window)
		require.NoError(t, err)
		return out
	}

	absentOut := run(nil)
	zeroOut := run(&EpisodeWindow{})
	env := decodeEpisodeWindowOutput(t, absentOut)
	assert.Equal(t, []string{"e-1200", "e-1100", "e-1000"}, episodeUUIDs(env), "newest-first order is unchanged")
	assert.False(t, env.Truncated)
	assert.Equal(t, absentOut, zeroOut, "an all-nil window group behaves exactly like an absent window")

	t.Run("fully tied episodes at the limit assert count only", func(t *testing.T) {
		tied := []models.EpisodicNode{
			episodeWindowAt("e-tie-a", at(10), day),
			episodeWindowAt("e-tie-b", at(10), day),
		}
		port := &fakeSearchPort{episodes: tied}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		limit := 1
		out, err := shaper.ListEpisodes(t.Context(), "7", &limit, nil)
		require.NoError(t, err)
		env := decodeEpisodeWindowOutput(t, out)
		require.Len(t, port.episodeFilters, 1)
		require.NotNil(t, port.episodeFilters[0].LastN)
		assert.Equal(t, 1, *port.episodeFilters[0].LastN, "the limit crosses to the engine's LastN")
		// Count-level only: which tied episode fills the limit is the
		// engine's unspecified tie behavior, and the recording fake
		// returns every scripted row — the shaper adds no tie-breaker
		// and no clamping of its own.
		assert.Len(t, env.Results, len(tied))
	})
}
