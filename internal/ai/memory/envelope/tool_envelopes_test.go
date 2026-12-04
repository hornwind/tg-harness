package envelope

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Hand-written floor literals, typed byte for byte and never produced by
// production constructors: if a field name, tag, or declaration order
// drifts, the max below stops matching MinBudgetBytes and the test fails.
// Field order matches the struct declarations because encoding/json emits
// struct fields in declaration order.
const (
	floorLiteralEpisodeEntities = `{"requested_episodes":50,"nodes":[],"edges":[],"truncated":false}`
	floorLiteralEpisodeDeletion = `{"outcome":"completed-with-warning","uuid":"123e4567-e89b-12d3-a456-426614174001","deleted":1,"affected":{"facts_deleted":9223372036854775807,"facts_updated":9223372036854775807,"entities_deleted":9223372036854775807},"summary_refresh":"incomplete-or-unknown","warnings":[],"truncated":false}`
	floorLiteralTriplet         = `{"outcome":"completed-with-warning","source_node_uuid":"123e4567-e89b-12d3-a456-426614174001","target_node_uuid":"123e4567-e89b-12d3-a456-426614174001","edge_uuid":"123e4567-e89b-12d3-a456-426614174001","affected":{"nodes_saved":9223372036854775807,"edges_saved":9223372036854775807},"nodes":[],"edges":[],"warnings":[],"truncated":false}`
	floorLiteralNodeDeletion    = `{"deleted":9223372036854775807}`
)

// hostileText mirrors the escaping-heavy multibyte pattern of the read
// envelope tests: quotes, backslashes, newlines, tabs, emoji, and
// astral-plane runes force JSON escaping and multibyte cut hazards.
func hostileText(repeats int) string {
	return strings.Repeat(`he said "hi" \ and left; line
tab 🔐🎉 Ωμ𝔘𝔫 -- `, repeats)
}

// worstDeletionCore returns a deletion envelope carrying the widest
// mandatory values and no optional records: its encoding is exactly the
// floor literal.
func worstDeletionCore() *EpisodeDeletionEnvelope {
	return &EpisodeDeletionEnvelope{
		Outcome:        floorWorstOutcome,
		UUID:           floorWorstUUID,
		Deleted:        1,
		Affected:       DeletionAffected{FactsDeleted: floorWorstCount, FactsUpdated: floorWorstCount, EntitiesDeleted: floorWorstCount},
		SummaryRefresh: floorWorstSummaryRefresh,
		Warnings:       []Warning{},
	}
}

// worstTripletCore returns a triplet envelope carrying the widest mandatory
// values and no optional records: its encoding is exactly the floor
// literal.
func worstTripletCore() *TripletEnvelope {
	return &TripletEnvelope{
		Outcome:        floorWorstOutcome,
		SourceNodeUUID: floorWorstUUID,
		TargetNodeUUID: floorWorstUUID,
		EdgeUUID:       floorWorstUUID,
		Affected:       TripletAffected{NodesSaved: floorWorstCount, EdgesSaved: floorWorstCount},
		Nodes:          []NodeResult{},
		Edges:          []FactResult{},
		Warnings:       []Warning{},
	}
}

func TestMinBudgetBytesNineTools(t *testing.T) {
	tests := []struct {
		name           string
		candidateLimit int
	}{
		{"single digit limit", 6},
		{"default limit", 60},
		{"three digit limit", 600},
		{"ten digit limit at the overflow bound", math.MaxInt32 - 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// The read floors are recomputed per candidate limit because
			// only they vary with it; the four mandatory-minimal literals
			// are limit-independent.
			want := max(
				emptyEncodedLen(&NodeEnvelope{Results: []NodeResult{}}),
				emptyEncodedLen(&FactEnvelope{Results: []FactResult{}, CandidateLimit: tt.candidateLimit, EvaluatedAt: "9999-12-31T23:59:59.999999999Z", Basis: "server_time"}),
				emptyEncodedLen(&EpisodeEnvelope{Results: []EpisodeResult{}}),
				len(floorLiteralEpisodeEntities),
				len(floorLiteralEpisodeDeletion),
				len(floorLiteralTriplet),
				len(floorLiteralNodeDeletion),
			)
			assert.Equal(t, want, MinBudgetBytes(tt.candidateLimit))
		})
	}

	t.Run("default floor sanity bracket", func(t *testing.T) {
		floor := MinBudgetBytes(60)
		assert.GreaterOrEqual(t, floor, 300)
		assert.LessOrEqual(t, floor, 400)
	})

	// The ninth fixed-shape tool's mandatory-minimal response must fit the
	// floor the configuration validator derives.
	t.Run("ninth count-only shape fits the floor", func(t *testing.T) {
		assert.GreaterOrEqual(t, MinBudgetBytes(60), len(floorLiteralNodeDeletion))
	})
}

// TestFloorVocabularyDrift pins the codec-local worst-case spellings to
// the engine's frozen vocabulary: the floor must spell the longest outcome
// and the longest summary-refresh state, so a future engine vocabulary
// change that lengthens either breaks this test instead of silently
// understating the floor.
func TestFloorVocabularyDrift(t *testing.T) {
	outcomes := []graphmemory.MutationOutcome{
		graphmemory.OutcomePredispatchFailed,
		graphmemory.OutcomeCompleted,
		graphmemory.OutcomeCompletedWithWarning,
		graphmemory.OutcomePartialOrUnknown,
	}
	longest := ""
	for _, outcome := range outcomes {
		if len(string(outcome)) > len(longest) {
			longest = string(outcome)
		}
	}
	assert.Equal(t, longest, floorWorstOutcome, "the floor must spell the longest engine outcome")
	assert.Equal(t, string(graphmemory.OutcomeCompletedWithWarning), floorWorstOutcome)

	states := []graphmemory.SummaryRefreshState{
		graphmemory.SummaryRefreshComplete,
		graphmemory.SummaryRefreshStaleKept,
		graphmemory.SummaryRefreshIncompleteOrUnknown,
		graphmemory.SummaryRefreshStaleAndIncomplete,
	}
	longestState := ""
	for _, state := range states {
		if len(string(state)) > len(longestState) {
			longestState = string(state)
		}
	}
	assert.Equal(t, longestState, floorWorstSummaryRefresh, "the floor must spell the longest engine summary-refresh state")
	assert.Equal(t, string(graphmemory.SummaryRefreshIncompleteOrUnknown), floorWorstSummaryRefresh)

	// The floor stays put because the incomplete spelling is the widest one;
	// this assertion documents why no production floor edit lands.
	assert.Greater(t, len(floorWorstSummaryRefresh), len(string(graphmemory.SummaryRefreshStaleAndIncomplete)))
}

func TestMutationEnvelopeSurvival(t *testing.T) {
	t.Run("deletion core fits exactly unclipped", func(t *testing.T) {
		env := worstDeletionCore()
		encoded, err := EncodeUnderBudget(env, len(floorLiteralEpisodeDeletion))
		require.NoError(t, err)
		assert.False(t, env.Truncated)
		assert.Equal(t, floorLiteralEpisodeDeletion, string(encoded))
	})

	t.Run("triplet core fits exactly unclipped", func(t *testing.T) {
		env := worstTripletCore()
		encoded, err := EncodeUnderBudget(env, len(floorLiteralTriplet))
		require.NoError(t, err)
		assert.False(t, env.Truncated)
		assert.Equal(t, floorLiteralTriplet, string(encoded))
	})

	t.Run("deletion one byte above the core clips warnings only", func(t *testing.T) {
		env := worstDeletionCore()
		env.Warnings = []Warning{{Code: "codec-test-warning"}}
		encoded, err := EncodeUnderBudget(env, len(floorLiteralEpisodeDeletion)+1)
		require.NoError(t, err, "a confirmed write must never fail for size above its core")
		assert.True(t, env.Truncated)

		var decoded EpisodeDeletionEnvelope
		require.NoError(t, json.Unmarshal(encoded, &decoded))
		assert.NotNil(t, decoded.Warnings, "warnings must encode as [] never null")
		assert.Empty(t, decoded.Warnings)
		assert.Equal(t, floorWorstOutcome, decoded.Outcome)
		assert.Equal(t, floorWorstUUID, decoded.UUID)
		assert.Equal(t, 1, decoded.Deleted)
		assert.Equal(t, DeletionAffected{FactsDeleted: floorWorstCount, FactsUpdated: floorWorstCount, EntitiesDeleted: floorWorstCount}, decoded.Affected)
		assert.Equal(t, floorWorstSummaryRefresh, decoded.SummaryRefresh)
	})

	t.Run("triplet one byte above the core clips every optional array", func(t *testing.T) {
		env := worstTripletCore()
		env.Warnings = []Warning{{Code: "codec-test-warning"}}
		env.Edges = []FactResult{{UUID: floorWorstUUID, Text: "edge text"}}
		env.Nodes = []NodeResult{{UUID: floorWorstUUID, Name: "node", Type: "Entity"}}
		encoded, err := EncodeUnderBudget(env, len(floorLiteralTriplet)+1)
		require.NoError(t, err, "a confirmed write must never fail for size above its core")
		assert.True(t, env.Truncated)

		var decoded TripletEnvelope
		require.NoError(t, json.Unmarshal(encoded, &decoded))
		assert.NotNil(t, decoded.Warnings, "warnings must encode as [] never null")
		assert.NotNil(t, decoded.Edges, "edges must encode as [] never null")
		assert.NotNil(t, decoded.Nodes, "nodes must encode as [] never null")
		assert.Empty(t, decoded.Warnings)
		assert.Empty(t, decoded.Edges)
		assert.Empty(t, decoded.Nodes)
		assert.Equal(t, floorWorstOutcome, decoded.Outcome)
		assert.Equal(t, floorWorstUUID, decoded.SourceNodeUUID)
		assert.Equal(t, floorWorstUUID, decoded.TargetNodeUUID)
		assert.Equal(t, floorWorstUUID, decoded.EdgeUUID)
		assert.Equal(t, TripletAffected{NodesSaved: floorWorstCount, EdgesSaved: floorWorstCount}, decoded.Affected)
	})

	t.Run("deletion optional payload that cannot fit still succeeds", func(t *testing.T) {
		env := worstDeletionCore()
		env.Warnings = []Warning{{Code: hostileText(2300)}} // ~100 KiB of multibyte text
		encoded, err := EncodeUnderBudget(env, 16*1024)
		require.NoError(t, err)
		assert.True(t, env.Truncated)

		var decoded EpisodeDeletionEnvelope
		require.NoError(t, json.Unmarshal(encoded, &decoded))
		assert.NotNil(t, decoded.Warnings)
		assert.Empty(t, decoded.Warnings)
		assert.Equal(t, floorWorstOutcome, decoded.Outcome)
		assert.Equal(t, floorWorstUUID, decoded.UUID)
	})

	t.Run("triplet oversized optional fact still succeeds", func(t *testing.T) {
		env := worstTripletCore()
		env.Edges = []FactResult{{
			UUID:   floorWorstUUID,
			Name:   "RELATES_TO",
			Text:   hostileText(2300), // ~100 KiB of escaping-heavy text
			Source: FactEndpoint{UUID: floorWorstUUID},
			Target: FactEndpoint{UUID: floorWorstUUID},
		}}
		encoded, err := EncodeUnderBudget(env, 16*1024)
		require.NoError(t, err)
		assert.True(t, env.Truncated)

		var decoded TripletEnvelope
		require.NoError(t, json.Unmarshal(encoded, &decoded))
		assert.NotNil(t, decoded.Edges)
		assert.Empty(t, decoded.Edges)
		assert.Equal(t, floorWorstOutcome, decoded.Outcome)
		assert.Equal(t, floorWorstUUID, decoded.EdgeUUID)
	})

	t.Run("deletion one byte below the core is a configuration error", func(t *testing.T) {
		env := worstDeletionCore()
		_, err := EncodeUnderBudget(env, len(floorLiteralEpisodeDeletion)-1)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph_memory.search.result_budget_bytes")
		assert.Contains(t, err.Error(), "cannot hold even the minimal mandatory result envelope")
	})

	t.Run("triplet one byte below the core is a configuration error", func(t *testing.T) {
		env := worstTripletCore()
		_, err := EncodeUnderBudget(env, len(floorLiteralTriplet)-1)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph_memory.search.result_budget_bytes")
		assert.Contains(t, err.Error(), "cannot hold even the minimal mandatory result envelope")
	})
}

func TestNewEnvelopesClipHostilePayload(t *testing.T) {
	hostile := hostileText(700) // ~30 KiB of escaping-heavy multibyte text
	factUUID := "123e4567-e89b-12d3-a456-426614174001"
	sourceUUID := "123e4567-e89b-12d3-a456-426614174002"
	targetUUID := "123e4567-e89b-12d3-a456-426614174003"

	t.Run("episode entities", func(t *testing.T) {
		env := &EpisodeEntitiesEnvelope{
			RequestedEpisodes: 7,
			Nodes: []NodeResult{{
				UUID: floorWorstUUID, Name: hostile, Type: "Entity", Summary: hostile,
			}},
			Edges: []FactResult{{
				UUID: factUUID, Text: hostile,
				Source: FactEndpoint{UUID: sourceUUID, Name: hostile},
				Target: FactEndpoint{UUID: targetUUID, Name: hostile},
			}},
		}
		encoded, err := EncodeUnderBudget(env, 700)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(encoded), 700)
		assert.True(t, json.Valid(encoded), "clipped output stays valid JSON")

		var decoded EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal(encoded, &decoded))
		assert.True(t, decoded.Truncated, "any clip sets the truncation flag")
		assert.Equal(t, 7, decoded.RequestedEpisodes, "requested_episodes is mandatory")
		assert.NotNil(t, decoded.Nodes, "nodes must encode as [] never null")
		assert.NotNil(t, decoded.Edges, "edges must encode as [] never null")

		allowedUUIDs := []string{floorWorstUUID, factUUID, sourceUUID, targetUUID}
		for _, token := range uuidTokenPattern.FindAllString(string(encoded), -1) {
			assert.Contains(t, allowedUUIDs, token, "output contains a partial or foreign UUID: %s", token)
		}
	})

	t.Run("episode deletion", func(t *testing.T) {
		env := worstDeletionCore()
		env.Warnings = []Warning{{Code: hostile}}
		encoded, err := EncodeUnderBudget(env, 420)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(encoded), 420)
		assert.True(t, json.Valid(encoded), "clipped output stays valid JSON")

		var decoded EpisodeDeletionEnvelope
		require.NoError(t, json.Unmarshal(encoded, &decoded))
		assert.True(t, decoded.Truncated, "any clip sets the truncation flag")
		assert.NotNil(t, decoded.Warnings, "warnings must encode as [] never null")
		assert.Equal(t, floorWorstOutcome, decoded.Outcome)
		assert.Equal(t, floorWorstUUID, decoded.UUID)
		assert.Equal(t, 1, decoded.Deleted)

		for _, token := range uuidTokenPattern.FindAllString(string(encoded), -1) {
			assert.Equal(t, floorWorstUUID, token, "output contains a partial or foreign UUID: %s", token)
		}
	})

	t.Run("triplet", func(t *testing.T) {
		env := worstTripletCore()
		env.Warnings = []Warning{{Code: hostile}}
		env.Edges = []FactResult{{
			UUID: factUUID, Text: hostile,
			Source: FactEndpoint{UUID: sourceUUID, Name: hostile},
			Target: FactEndpoint{UUID: targetUUID, Name: hostile},
		}}
		env.Nodes = []NodeResult{{UUID: floorWorstUUID, Name: hostile, Type: "Entity", Summary: hostile}}
		encoded, err := EncodeUnderBudget(env, 420)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(encoded), 420)
		assert.True(t, json.Valid(encoded), "clipped output stays valid JSON")

		var decoded TripletEnvelope
		require.NoError(t, json.Unmarshal(encoded, &decoded))
		assert.True(t, decoded.Truncated, "any clip sets the truncation flag")
		assert.NotNil(t, decoded.Warnings, "warnings must encode as [] never null")
		assert.NotNil(t, decoded.Edges, "edges must encode as [] never null")
		assert.NotNil(t, decoded.Nodes, "nodes must encode as [] never null")
		assert.Equal(t, floorWorstOutcome, decoded.Outcome)
		assert.Equal(t, floorWorstUUID, decoded.SourceNodeUUID)
		assert.Equal(t, floorWorstUUID, decoded.TargetNodeUUID)
		assert.Equal(t, floorWorstUUID, decoded.EdgeUUID)

		allowedUUIDs := []string{floorWorstUUID, factUUID, sourceUUID, targetUUID}
		for _, token := range uuidTokenPattern.FindAllString(string(encoded), -1) {
			assert.Contains(t, allowedUUIDs, token, "output contains a partial or foreign UUID: %s", token)
		}
	})
}

func TestNewEnvelopesUTF8Sweep(t *testing.T) {
	// Deterministic sweep: multibyte-heavy payloads across a spread of
	// budgets, cycling the three new kinds. Budgets stay above each
	// mandatory core so every iteration succeeds; the assertions then
	// prove UTF-8 safety, budget honesty, prefix-order clipping, and
	// repeat determinism.
	rng := rand.New(rand.NewPCG(13, 17))
	runes := []rune("あいうえお漢字🔐🎉Ωμ𝔘𝔫🙂家居élève")
	for i := range 300 {
		payload := make([]rune, 1+rng.IntN(400))
		for j := range payload {
			payload[j] = runes[rng.IntN(len(runes))]
		}
		original := string(payload)
		budget := 600 + rng.IntN(2048)

		var encoded []byte
		var err error
		switch i % 3 {
		case 0:
			uuids := make([]string, 1+rng.IntN(8))
			for j := range uuids {
				uuids[j] = fmt.Sprintf("n%03d", j)
			}
			build := func() *EpisodeEntitiesEnvelope {
				nodes := make([]NodeResult, len(uuids))
				for j, id := range uuids {
					nodes[j] = NodeResult{UUID: id, Name: "name", Type: "Entity", Summary: original}
				}
				return &EpisodeEntitiesEnvelope{
					RequestedEpisodes: len(uuids),
					Nodes:             nodes,
					Edges:             []FactResult{{UUID: fmt.Sprintf("f%03d", len(uuids)), Text: original}},
				}
			}
			encoded, err = EncodeUnderBudget(build(), budget)
			require.NoError(t, err)
			again, err2 := EncodeUnderBudget(build(), budget)
			require.NoError(t, err2)
			assert.Equal(t, string(again), string(encoded), "iteration %d is not deterministic", i)

			var decoded EpisodeEntitiesEnvelope
			require.NoError(t, json.Unmarshal(encoded, &decoded))
			survivorUUIDs := make([]string, len(decoded.Nodes))
			for j, node := range decoded.Nodes {
				survivorUUIDs[j] = node.UUID
			}
			assert.Equal(t, uuids[:len(survivorUUIDs)], survivorUUIDs,
				"iteration %d: survivors must keep input order as a prefix", i)
		case 1:
			build := func() *EpisodeDeletionEnvelope {
				return &EpisodeDeletionEnvelope{
					Outcome:        "completed",
					UUID:           fmt.Sprintf("d%03d", i),
					Deleted:        1,
					Affected:       DeletionAffected{FactsDeleted: i, FactsUpdated: 0, EntitiesDeleted: 0},
					SummaryRefresh: "complete",
					Warnings:       []Warning{{Code: original}, {Code: original}},
				}
			}
			encoded, err = EncodeUnderBudget(build(), budget)
			require.NoError(t, err)
			again, err2 := EncodeUnderBudget(build(), budget)
			require.NoError(t, err2)
			assert.Equal(t, string(again), string(encoded), "iteration %d is not deterministic", i)

			var decoded EpisodeDeletionEnvelope
			require.NoError(t, json.Unmarshal(encoded, &decoded))
			assert.LessOrEqual(t, len(decoded.Warnings), 2, "iteration %d clipped into a record", i)
		case 2:
			edgeUUIDs := make([]string, 1+rng.IntN(6))
			for j := range edgeUUIDs {
				edgeUUIDs[j] = fmt.Sprintf("e%03d", j)
			}
			build := func() *TripletEnvelope {
				edges := make([]FactResult, len(edgeUUIDs))
				for j, id := range edgeUUIDs {
					edges[j] = FactResult{UUID: id, Text: original}
				}
				return &TripletEnvelope{
					Outcome:        "completed",
					SourceNodeUUID: "source",
					TargetNodeUUID: "target",
					EdgeUUID:       edgeUUIDs[0],
					Affected:       TripletAffected{NodesSaved: 2, EdgesSaved: len(edges)},
					Nodes:          []NodeResult{{UUID: "node-a", Name: "A"}, {UUID: "node-b", Name: "B"}},
					Edges:          edges,
					Warnings:       []Warning{{Code: original}},
				}
			}
			encoded, err = EncodeUnderBudget(build(), budget)
			require.NoError(t, err)
			again, err2 := EncodeUnderBudget(build(), budget)
			require.NoError(t, err2)
			assert.Equal(t, string(again), string(encoded), "iteration %d is not deterministic", i)

			var decoded TripletEnvelope
			require.NoError(t, json.Unmarshal(encoded, &decoded))
			survivorUUIDs := make([]string, len(decoded.Edges))
			for j, edge := range decoded.Edges {
				survivorUUIDs[j] = edge.UUID
			}
			assert.Equal(t, edgeUUIDs[:len(survivorUUIDs)], survivorUUIDs,
				"iteration %d: survivors must keep input order as a prefix", i)
		}
		assert.True(t, json.Valid(encoded), "iteration %d", i)
		assert.True(t, utf8.ValidString(string(encoded)), "iteration %d split a rune", i)
		assert.LessOrEqual(t, len(encoded), budget, "iteration %d exceeded the budget", i)
	}
}

func TestNodeTypeDescriptor(t *testing.T) {
	tests := []struct {
		name   string
		labels []string
		want   string
	}{
		{name: "nil labels fall back to the entity type", labels: nil, want: "Entity"},
		{name: "empty labels fall back to the entity type", labels: []string{}, want: "Entity"},
		{name: "single custom label is the type", labels: []string{"Person"}, want: "Person"},
		{name: "labels join in input order", labels: []string{"Person", "Engineer"}, want: "Person,Engineer"},
		{name: "an explicit base label is preserved verbatim", labels: []string{"Entity", "Person"}, want: "Entity,Person"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, NodeType(tt.labels))
		})
	}
	require.Equal(t, "Entity", entityTypeFallback)
}

// Codec-level field contract only: content is populated and omitted by the
// tag, and it encodes after source_description. The halving order and the
// item drop are asserted once, by the trim-order and floor cases below.
func TestEpisodeContentFields(t *testing.T) {
	t.Run("content is omitted when blank", func(t *testing.T) {
		env := &EpisodeEnvelope{Results: []EpisodeResult{{
			UUID: "e-1", Name: "n", SourceDescription: "d", Content: "",
		}}}
		encoded, err := env.encode()
		require.NoError(t, err)
		require.NotContains(t, string(encoded), `"content"`)
	})

	t.Run("content is populated after source_description", func(t *testing.T) {
		env := &EpisodeEnvelope{Results: []EpisodeResult{{
			UUID: "e-1", Name: "n", SourceDescription: "d", Content: "body",
		}}}
		encoded, err := env.encode()
		require.NoError(t, err)
		require.Contains(t, string(encoded), `"source_description":"d","content":"body"`,
			"content follows source_description in the encoded key order")
	})

	t.Run("the empty episode envelope still defines the floor", func(t *testing.T) {
		require.Equal(t, len(`{"results":[],"truncated":false}`),
			emptyEncodedLen(&EpisodeEnvelope{Results: []EpisodeResult{}}))
	})
}

// episodeFixtures returns count episodes of identical shape and size, so a
// budget measured over a two-item envelope fits two items exactly.
func episodeFixtures(count int) []EpisodeResult {
	results := make([]EpisodeResult, count)
	for i := range results {
		results[i] = EpisodeResult{
			UUID:              fmt.Sprintf("e-%02d", i),
			Name:              strings.Repeat("n", 64),
			CreatedAt:         "2026-11-09T00:00:00Z",
			SourceDescription: strings.Repeat("s", 64),
			Content:           strings.Repeat("c", 64),
		}
	}
	return results
}

// TestEpisodeTrimOrderAndFloor drives EncodeUnderBudget, so it proves the
// clipping loop honors the episode trim order rather than testing trimStep in
// isolation: trailing entries drop first, then the last surviving entry
// halves its source description, name, and content before it drops. It also
// pins that a very large stored body encodes without error and that the
// optional content field leaves the empty-envelope floor byte-identical.
func TestEpisodeTrimOrderAndFloor(t *testing.T) {
	floor := emptyEncodedLen(&EpisodeEnvelope{Results: []EpisodeResult{}})

	t.Run("trailing episodes drop before any field is halved", func(t *testing.T) {
		twoItems := episodeFixtures(3)[:2]
		twoEncoded, err := (&EpisodeEnvelope{Results: twoItems}).encode()
		require.NoError(t, err)

		env := &EpisodeEnvelope{Results: episodeFixtures(3)}
		encoded, err := EncodeUnderBudget(env, len(twoEncoded))
		require.NoError(t, err)
		require.True(t, env.Truncated)
		require.Len(t, env.Results, 2, "the third episode drops before any string is halved")
		require.Equal(t, twoItems, env.Results, "surviving episodes stay byte-identical")
		assert.LessOrEqual(t, len(encoded), len(twoEncoded))
	})

	t.Run("the final retained episode halves source description first", func(t *testing.T) {
		item := EpisodeResult{
			UUID: "e-1", Name: strings.Repeat("n", 200), CreatedAt: "2026-11-09T00:00:00Z",
			SourceDescription: strings.Repeat("s", 200), Content: strings.Repeat("c", 200),
		}
		env := &EpisodeEnvelope{Results: []EpisodeResult{item}}
		size, err := env.encode()
		require.NoError(t, err)

		_, err = EncodeUnderBudget(env, len(size)-1)
		require.NoError(t, err)
		require.Len(t, env.Results, 1)
		require.Len(t, env.Results[0].SourceDescription, 100)
		require.Equal(t, item.Name, env.Results[0].Name)
		require.Equal(t, item.Content, env.Results[0].Content)
	})

	t.Run("an exhausted source description moves the trim to the name", func(t *testing.T) {
		item := EpisodeResult{
			UUID: "e-1", Name: strings.Repeat("n", 200), CreatedAt: "2026-11-09T00:00:00Z",
			Content: strings.Repeat("c", 200),
		}
		env := &EpisodeEnvelope{Results: []EpisodeResult{item}}
		size, err := env.encode()
		require.NoError(t, err)

		_, err = EncodeUnderBudget(env, len(size)-1)
		require.NoError(t, err)
		require.Len(t, env.Results[0].Name, 100)
		require.Equal(t, item.Content, env.Results[0].Content)
	})

	t.Run("an exhausted name moves the trim to the content", func(t *testing.T) {
		item := EpisodeResult{
			UUID: "e-1", CreatedAt: "2026-11-09T00:00:00Z",
			Content: strings.Repeat("c", 200),
		}
		env := &EpisodeEnvelope{Results: []EpisodeResult{item}}
		size, err := env.encode()
		require.NoError(t, err)

		_, err = EncodeUnderBudget(env, len(size)-1)
		require.NoError(t, err)
		require.Len(t, env.Results, 1)
		require.Len(t, env.Results[0].Content, 100)
	})

	t.Run("the final item drops only at the floor", func(t *testing.T) {
		env := &EpisodeEnvelope{Results: []EpisodeResult{{
			UUID: "e-1", CreatedAt: "2026-11-09T00:00:00Z",
		}}}
		encoded, err := EncodeUnderBudget(env, floor)
		require.NoError(t, err)
		require.True(t, env.Truncated)
		require.Empty(t, env.Results)
		assert.LessOrEqual(t, len(encoded), floor)
		assert.JSONEq(t, `{"results":[],"truncated":true}`, string(encoded))
	})

	t.Run("a huge body never fails the encoding", func(t *testing.T) {
		env := &EpisodeEnvelope{Results: []EpisodeResult{{
			UUID: "e-1", Name: "n", CreatedAt: "2026-11-09T00:00:00Z",
			Content: strings.Repeat("x", 100_000),
		}}}
		encoded, err := EncodeUnderBudget(env, floor)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(encoded), floor)
	})

	t.Run("the optional content field leaves the floor unchanged", func(t *testing.T) {
		const emptyEpisodeEnvelope = `{"results":[],"truncated":false}`
		encoded, err := (&EpisodeEnvelope{Results: []EpisodeResult{}}).encode()
		require.NoError(t, err)
		assert.Equal(t, emptyEpisodeEnvelope, string(encoded))
		assert.NotContains(t, string(encoded), `"content"`)
	})
}
