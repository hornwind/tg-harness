package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"regexp"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/pkg/config"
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

// fakeSearchPort implements EnginePort with canned read data and records
// every call. The write methods are unreachable on the read paths and
// fail the test if reached. Read methods are plain recorders: search
// returns the scripted edges and nodes as-is (the engine's ranking),
// episode retrieval ignores filter semantics, and hydration resolves
// against the scripted UUID map, treating absent keys as misses.
type fakeSearchPort struct {
	searchInputs   []search.SearchInput
	episodeFilters []graphmemory.EpisodeFilter
	hydrationCalls []hydrationCall

	nodes        []models.EntityNode
	edges        []models.EntityEdge
	episodes     []models.EpisodicNode
	nodesByUUIDs map[string]models.EntityNode

	searchErr    error
	hydrationErr error
	episodesErr  error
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
	return search.Results{Nodes: f.nodes, Edges: f.edges}, nil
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
	shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })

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
	assert.Empty(t, env.Results[1].Type, "a node without labels types as the empty string")
	assert.Equal(t, "third entity", env.Results[2].Summary)
	assert.Empty(t, port.hydrationCalls, "search_nodes never hydrates: engine nodes are pre-hydrated")

	t.Run("blank engine result shapes to an empty array", func(t *testing.T) {
		emptyPort := &fakeSearchPort{}
		shaper := NewSearchShaper(emptyPort, cfg, func() time.Time { return clock })
		out, err := shaper.SearchNodes(t.Context(), "42", "nothing")
		require.NoError(t, err)
		assert.Contains(t, out, `"results":[]`)
		assert.NotContains(t, out, `"results":null`)
		assert.Contains(t, out, `"truncated":false`)
	})
}

func TestSearchNodesEngineErrorActionable(t *testing.T) {
	port := &fakeSearchPort{searchErr: fmt.Errorf("falkordb connection refused")}
	shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return shapingClock() })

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
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })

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
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })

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
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })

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
	shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })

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
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })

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
	})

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
			shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })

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
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })
		out, err := shaper.ListEpisodes(t.Context(), group, nil)
		require.NoError(t, err)
		assert.Contains(t, out, `"results":[]`)
		assert.Contains(t, out, `"truncated":false`)
	})

	t.Run("engine error is actionable", func(t *testing.T) {
		port := &fakeSearchPort{episodesErr: fmt.Errorf("window query timed out")}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock })
		_, err := shaper.ListEpisodes(t.Context(), group, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph episode read failed")
		assert.Contains(t, err.Error(), "window query timed out")
		assert.Contains(t, err.Error(), "retry in a moment")
	})
}

func TestEncodeUnderBudgetFitsUnclipped(t *testing.T) {
	budget := 16 * 1024

	t.Run("node envelope", func(t *testing.T) {
		env := nodeEnvelope{Results: []nodeResult{{UUID: "n1", Name: "Ada", Type: "Entity", Summary: "a summary"}}}
		encoded, err := encodeUnderBudget(&env, budget)
		require.NoError(t, err)
		want, err := json.Marshal(env)
		require.NoError(t, err)
		assert.Equal(t, want, encoded)
		assert.False(t, env.Truncated)
	})

	t.Run("fact envelope", func(t *testing.T) {
		env := factEnvelope{
			Results: []factResult{{
				UUID: "f1", Text: "ada likes belle",
				Source:   factEndpoint{UUID: "uuid-a", Name: "node A"},
				Target:   factEndpoint{UUID: "uuid-b", NameMissing: true},
				Episodes: []string{"ep-1", "ep-2"},
			}},
			CandidateLimit: 60,
			ScanLimited:    true,
		}
		encoded, err := encodeUnderBudget(&env, budget)
		require.NoError(t, err)
		want, err := json.Marshal(env)
		require.NoError(t, err)
		assert.Equal(t, want, encoded)
		assert.False(t, env.Truncated)
	})

	t.Run("episode envelope", func(t *testing.T) {
		env := episodeEnvelope{Results: []episodeResult{{
			UUID: "ep-1", Name: "first", CreatedAt: "2026-11-02T12:00:00Z",
			SourceDescription: `{"kind":"message"}`,
		}}}
		encoded, err := encodeUnderBudget(&env, budget)
		require.NoError(t, err)
		want, err := json.Marshal(env)
		require.NoError(t, err)
		assert.Equal(t, want, encoded)
		assert.False(t, env.Truncated)
	})
}

// uuidTokenPattern matches canonical UUIDs in encoded output; every match
// must be a member of the input UUID set, proving no UUID was cut midway.
var uuidTokenPattern = regexp.MustCompile(`[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}`)

func TestEncodeUnderBudgetClipsHostileEnvelope(t *testing.T) {
	hostile := strings.Repeat(`he said "hi" \ and left; line
	tab 🔐🎉 Ωμ𝔘𝔫 -- `, 700) // ~30 KiB of escaping-heavy multibyte text
	factUUID := "123e4567-e89b-12d3-a456-426614174001"
	sourceUUID := "123e4567-e89b-12d3-a456-426614174002"
	targetUUID := "123e4567-e89b-12d3-a456-426614174003"
	env := factEnvelope{
		Results: []factResult{{
			UUID:     factUUID,
			Text:     hostile,
			Source:   factEndpoint{UUID: sourceUUID, Name: "source"},
			Target:   factEndpoint{UUID: targetUUID, Name: "target"},
			Episodes: []string{"123e4567-e89b-12d3-a456-426614174004"},
			ValidAt:  "2026-01-01T00:00:00Z",
		}},
		CandidateLimit: 60,
	}

	encoded, err := encodeUnderBudget(&env, 16*1024)
	require.NoError(t, err)
	assert.LessOrEqual(t, len(encoded), 16*1024)
	assert.True(t, json.Valid(encoded), "clipped output stays valid JSON")

	decoded := decodeFacts(t, string(encoded))
	assert.True(t, decoded.Truncated, "any clip sets the truncation flag")
	require.NotEmpty(t, decoded.Results)
	assert.Less(t, len(decoded.Results[0].Text), len(hostile), "the oversized text was actually clipped")

	inputUUIDs := map[string]bool{
		factUUID: true, sourceUUID: true, targetUUID: true,
		"123e4567-e89b-12d3-a456-426614174004": true,
	}
	for _, token := range uuidTokenPattern.FindAllString(string(encoded), -1) {
		assert.True(t, inputUUIDs[token], "output contains a partial or foreign UUID: %s", token)
	}
}

func TestEncodeUnderBudgetUTF8NeverSplitsRunes(t *testing.T) {
	// Deterministic sweep: multibyte-heavy payloads across a spread of
	// budgets, cycling the three envelope families.
	rng := rand.New(rand.NewPCG(7, 11))
	runes := []rune("あいうえお漢字🔐🎉Ωμ𝔘𝔫🙂家居élève")
	for i := range 300 {
		payload := make([]rune, 1+rng.IntN(400))
		for j := range payload {
			payload[j] = runes[rng.IntN(len(runes))]
		}
		original := string(payload)
		budget := 100 + rng.IntN(2048)

		var encoded []byte
		var err error
		switch i % 3 {
		case 0:
			env := &nodeEnvelope{Results: []nodeResult{{UUID: "n", Name: "name", Summary: original}}}
			encoded, err = encodeUnderBudget(env, budget)
			if err == nil {
				var decoded nodeEnvelope
				require.NoError(t, json.Unmarshal(encoded, &decoded))
				if len(decoded.Results) > 0 {
					assert.True(t, strings.HasPrefix(original, decoded.Results[0].Summary),
						"trimmed summary must stay a prefix of the original")
				}
			}
		case 1:
			env := &factEnvelope{Results: []factResult{{UUID: "f", Text: original, Episodes: []string{"ep"}}}}
			encoded, err = encodeUnderBudget(env, budget)
			if err == nil {
				var decoded factEnvelope
				require.NoError(t, json.Unmarshal(encoded, &decoded))
				if len(decoded.Results) > 0 {
					assert.True(t, strings.HasPrefix(original, decoded.Results[0].Text),
						"trimmed fact text must stay a prefix of the original")
				}
			}
		case 2:
			env := &episodeEnvelope{Results: []episodeResult{{UUID: "e", Name: "name", SourceDescription: original}}}
			encoded, err = encodeUnderBudget(env, budget)
			if err == nil {
				var decoded episodeEnvelope
				require.NoError(t, json.Unmarshal(encoded, &decoded))
				if len(decoded.Results) > 0 {
					assert.True(t, strings.HasPrefix(original, decoded.Results[0].SourceDescription),
						"trimmed source description must stay a prefix of the original")
				}
			}
		}
		require.NoError(t, err, "every swept budget exceeds the minimal envelope")
		assert.True(t, json.Valid(encoded))
		assert.True(t, utf8.ValidString(string(encoded)), "iteration %d split a rune", i)
		assert.LessOrEqual(t, len(encoded), budget, "iteration %d exceeded the budget", i)
	}
}

func TestEncodeUnderBudgetMinimalEnvelopeImpossible(t *testing.T) {
	env := nodeEnvelope{Results: []nodeResult{{
		UUID: "n", Name: strings.Repeat("n", 4096), Summary: strings.Repeat("s", 4096),
	}}}
	_, err := encodeUnderBudget(&env, 10)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "graphmemory.search.result_budget_bytes")
	assert.Contains(t, err.Error(), "cannot hold even the minimal empty result envelope")
}
