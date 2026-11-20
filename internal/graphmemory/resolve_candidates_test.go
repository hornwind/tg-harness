package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func TestTemporalReuseCompatible(t *testing.T) {
	t.Parallel()
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	middle := start.AddDate(0, 1, 0)
	end := start.AddDate(0, 2, 0)
	after := start.AddDate(0, 3, 0)
	for _, tc := range []struct {
		name                       string
		incomingStart, incomingEnd *time.Time
		storedStart, storedEnd     *time.Time
		want                       bool
	}{
		{"same_interval", &start, &end, &start, &end, true},
		{"within_closed_interval", &middle, nil, &start, &end, true},
		{"continuing_open_interval", &middle, nil, &start, nil, true},
		{"at_end_is_distinct", &end, nil, &start, &end, false},
		{"after_end_is_distinct", &after, nil, &start, &end, false},
		{"earlier_start_preserved", &start, nil, &middle, nil, false},
		{"known_start_not_discarded", &start, nil, nil, nil, false},
		{"explicit_end_not_discarded", &start, &end, &start, nil, false},
		{"different_explicit_end", &start, &middle, &start, &end, false},
		{"undated_repeat_keeps_closed_interval", nil, nil, &start, &end, true},
		{"undated_repeat_keeps_unknown_interval", nil, nil, nil, nil, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			incoming := models.EntityEdge{ValidAt: tc.incomingStart, InvalidAt: tc.incomingEnd}
			stored := models.EntityEdge{ValidAt: tc.storedStart, InvalidAt: tc.storedEnd}
			if got := temporalReuseCompatible(incoming, stored); got != tc.want {
				t.Fatalf("compatible = %v, want %v", got, tc.want)
			}
		})
	}
}

type candidateIncidentReader struct {
	pipelineRemoval
	edges []models.EntityEdge
	err   error
	nodes []string
}

func (r *candidateIncidentReader) IncidentEntityEdges(_ context.Context, nodes []string) ([]models.EntityEdge, error) {
	r.nodes = slices.Clone(nodes)
	return r.edges, r.err
}

func TestSupplementEdgeCandidates(t *testing.T) {
	t.Parallel()
	edge := models.EntityEdge{UUID: "incoming", GroupID: testGroupID, Name: "ROLE", SourceNodeUUID: "a", TargetNodeUUID: "b"}
	makeEdge := func(uuid, group, name, source, target string) models.EntityEdge {
		return models.EntityEdge{UUID: uuid, GroupID: group, Name: name, SourceNodeUUID: source, TargetNodeUUID: target}
	}
	reader := &candidateIncidentReader{edges: []models.EntityEdge{
		makeEdge("same-pair", testGroupID, "ROLE", "a", "b"),
		makeEdge("same-source", testGroupID, "ROLE", "a", "c"),
		makeEdge("same-target", testGroupID, "ROLE", "c", "b"),
		makeEdge("same-target", testGroupID, "ROLE", "c", "b"),
		makeEdge("reversed", testGroupID, "ROLE", "b", "a"),
		makeEdge("wrong-role", testGroupID, "ROLE", "b", "c"),
		makeEdge("wrong-type", testGroupID, "OTHER", "a", "b"),
		makeEdge("wrong-group", "other", "ROLE", "a", "b"),
		makeEdge("semantic", testGroupID, "ROLE", "c", "b"),
		edge,
	}}
	bound := boundStorage{group: testGroupID, ops: scopedStorage{removal: reader}}
	semantic := makeEdge("semantic", testGroupID, "ROLE", "c", "b")
	g := &GraphMemory{}
	related, existing, err := g.supplementEdgeCandidates(t.Context(), bound, edge, nil, []models.EntityEdge{semantic})
	requireNoError(t, err)
	if !slices.Equal(reader.nodes, []string{"a", "b"}) {
		t.Fatalf("incident endpoint lookup = %v", reader.nodes)
	}
	if len(related) != 1 || related[0].UUID != "same-pair" {
		t.Fatalf("duplicate candidates = %+v, want only same-pair", related)
	}
	var ids []string
	for _, candidate := range existing {
		ids = append(ids, candidate.UUID)
	}
	if !slices.Equal(ids, []string{"semantic", "same-source", "same-target"}) {
		t.Fatalf("invalidation candidates = %v", ids)
	}
	reader.err = errors.New("incident read failed")
	_, _, err = g.supplementEdgeCandidates(t.Context(), bound, edge, nil, nil)
	if !errors.Is(err, reader.err) {
		t.Fatalf("lookup error = %v, want %v", err, reader.err)
	}
}

func TestSupplementEdgeCandidatesBudgetPreservesSemanticResults(t *testing.T) {
	t.Parallel()
	edge := models.EntityEdge{UUID: "incoming", Name: "ROLE", SourceNodeUUID: "a", TargetNodeUUID: "b"}
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	reader := &candidateIncidentReader{}
	for i := 0; i < structuralEdgeCandidateLimit+3; i++ {
		at := start.AddDate(0, 0, i)
		reader.edges = append(reader.edges, models.EntityEdge{
			UUID: fmt.Sprintf("candidate-%02d", i), GroupID: testGroupID, Name: "ROLE",
			SourceNodeUUID: "a", TargetNodeUUID: "other", ValidAt: &at,
		})
	}
	// A closed edge with a newer start must not displace an open tenure.
	later := start.AddDate(1, 0, 0)
	reader.edges = append(reader.edges, models.EntityEdge{
		UUID: "closed", GroupID: testGroupID, Name: "ROLE", SourceNodeUUID: "a", TargetNodeUUID: "other",
		ValidAt: &later, InvalidAt: &later,
	})
	bound := boundStorage{group: testGroupID, ops: scopedStorage{removal: reader}}
	semantic := []models.EntityEdge{{UUID: "semantic"}}
	g := &GraphMemory{}
	_, first, err := g.supplementEdgeCandidates(t.Context(), bound, edge, nil, semantic)
	requireNoError(t, err)
	slices.Reverse(reader.edges)
	_, second, err := g.supplementEdgeCandidates(t.Context(), bound, edge, nil, semantic)
	requireNoError(t, err)
	if len(first) != structuralEdgeCandidateLimit+1 || first[0].UUID != "semantic" {
		t.Fatalf("candidate budget displaced semantic results: %+v", first)
	}
	for i := range first {
		if first[i].UUID != second[i].UUID {
			t.Fatalf("result depends on storage order: %v versus %v", first, second)
		}
		if i > 0 && first[i].UUID != fmt.Sprintf("candidate-%02d", structuralEdgeCandidateLimit+3-i) {
			t.Fatalf("candidate[%d] = %q, want recent open tenure", i, first[i].UUID)
		}
	}
}

func TestSupplementEdgeCandidatesPromotesGlobalSamePair(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	incoming := models.EntityEdge{UUID: "incoming", GroupID: testGroupID, Name: "ROLE", Fact: "A holds role",
		SourceNodeUUID: "a", TargetNodeUUID: "b", ValidAt: &start}
	stored := incoming
	stored.UUID = "stored"
	reader := &candidateIncidentReader{edges: []models.EntityEdge{stored}}
	bound := boundStorage{group: testGroupID, ops: scopedStorage{removal: reader}}
	related, existing, err := env.g.supplementEdgeCandidates(t.Context(), bound, incoming, nil, []models.EntityEdge{stored})
	requireNoError(t, err)
	if len(related) != 1 || related[0].UUID != "stored" || len(existing) != 0 {
		t.Fatalf("global same-pair candidate was not uniquely promoted: related=%+v existing=%+v", related, existing)
	}
	outcome, err := env.g.dedupeDatedEdge(t.Context(), models.EpisodicNode{UUID: "ep"}, incoming, related, existing)
	requireNoError(t, err)
	if outcome.resolved.UUID != "stored" {
		t.Fatalf("global-only same-pair candidate could not be reused: %+v", outcome.resolved)
	}
}

func TestResolveExtractedEdgesStructuralCandidates(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	oldStart := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	newStart := oldStart.AddDate(0, 1, 0)
	helperSeedEdge(env.store, models.EntityEdge{
		UUID: "old-holder", GroupID: testGroupID, Name: "ROLE", Fact: "Old holder",
		SourceNodeUUID: "old", TargetNodeUUID: "shop", ValidAt: &oldStart,
	})
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`
	bound, err := env.g.bound(t.Context(), nil)
	requireNoError(t, err)
	resolved, invalidated, _, err := env.g.resolveExtractedEdges(t.Context(), bound,
		models.EpisodicNode{UUID: "new-episode", GroupID: testGroupID, ValidAt: newStart},
		[]models.EntityEdge{{UUID: "new-holder", GroupID: testGroupID, Name: "ROLE", Fact: "New holder",
			SourceNodeUUID: "new", TargetNodeUUID: "shop", ValidAt: &newStart}},
		[]models.EntityNode{{UUID: "new"}, {UUID: "shop"}})
	requireNoError(t, err)
	if len(resolved) != 1 || resolved[0].UUID != "new-holder" || len(invalidated) != 1 {
		t.Fatalf("resolution = %+v, invalidated = %+v", resolved, invalidated)
	}
	requireInvalidated(t, invalidated[0], "structurally retrieved holder", "old-holder", newStart)
}

func TestAddTripletStructuralCandidates(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	helperSeedNode(env.store, "new", "New holder", "")
	helperSeedNode(env.store, "shop", "Shop", "")
	oldStart := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	newStart := oldStart.AddDate(0, 1, 0)
	helperSeedEdge(env.store, models.EntityEdge{
		UUID: "old-holder", GroupID: testGroupID, Name: "ROLE", Fact: "Old holder",
		SourceNodeUUID: "old", TargetNodeUUID: "shop", ValidAt: &oldStart,
	})
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`
	result, err := env.g.AddTriplet(t.Context(),
		models.EntityNode{UUID: "new", Name: "New holder"}, models.EntityNode{UUID: "shop", Name: "Shop"},
		models.EntityEdge{UUID: "new-holder", GroupID: testGroupID, Name: "ROLE", Fact: "New holder", ValidAt: &newStart}, nil)
	requireNoError(t, err)
	if len(result.Edges) != 2 {
		t.Fatalf("saved edges = %+v, want incoming and closed old holder", result.Edges)
	}
	requireInvalidated(t, result.Edges[1], "structurally retrieved holder", "old-holder", newStart)
}

func TestDedupeExtractedEdgeSkipsStaleDuplicateChoice(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 1, 0)
	returned := start.AddDate(0, 2, 0)
	incoming := models.EntityEdge{UUID: "incoming", Fact: "New wording", ValidAt: &returned}
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0,1],"contradicted_facts":[]}`
	outcome, err := env.g.dedupeExtractedEdge(t.Context(), models.EpisodicNode{UUID: "ep"}, incoming,
		[]models.EntityEdge{{UUID: "old", Fact: "Old wording", ValidAt: &start, InvalidAt: &end},
			{UUID: "current", Fact: "Current wording", ValidAt: &returned}}, nil)
	requireNoError(t, err)
	if outcome.resolved.UUID != "current" {
		t.Fatalf("duplicate selection = %q, want current", outcome.resolved.UUID)
	}
}

func TestResolveExtractedEdgesPreservesDistinctIntervals(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 1, 0)
	returned := start.AddDate(0, 2, 0)
	bound, err := env.g.bound(t.Context(), nil)
	requireNoError(t, err)
	first := models.EntityEdge{UUID: "first", GroupID: testGroupID, Name: "ROLE", Fact: "A holds the role",
		SourceNodeUUID: "a", TargetNodeUUID: "b", ValidAt: &start, InvalidAt: &end}
	second := first
	second.UUID, second.ValidAt, second.InvalidAt = "second", &returned, nil
	resolved, _, fresh, err := env.g.resolveExtractedEdges(t.Context(), bound,
		models.EpisodicNode{UUID: "ep", ValidAt: returned}, []models.EntityEdge{first, second},
		[]models.EntityNode{{UUID: "a"}, {UUID: "b"}})
	requireNoError(t, err)
	if len(resolved) != 2 || len(fresh) != 2 || resolved[0].UUID != "first" || resolved[1].UUID != "second" {
		t.Fatalf("distinct in-message intervals collapsed: %+v", resolved)
	}
}

func TestBulkDedupePreservesTemporalEvidence(t *testing.T) {
	t.Parallel()
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 1, 0)
	returned := start.AddDate(0, 2, 0)
	for _, tc := range []struct {
		name                   string
		middleStart, middleEnd *time.Time
	}{
		{"disjoint_tenures", &returned, nil},
		{"unknown_dates_cannot_bridge_distinct_tenures", nil, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := newScriptedEnv(t)
			env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0,1],"contradicted_facts":[]}`
			first := models.EntityEdge{UUID: "a-first", GroupID: testGroupID, Name: "ROLE", Fact: "A holds role",
				SourceNodeUUID: "a", TargetNodeUUID: "b", ValidAt: &start, InvalidAt: &end}
			middle := first
			middle.UUID, middle.Fact, middle.ValidAt, middle.InvalidAt = "b-middle", "A serves role", tc.middleStart, tc.middleEnd
			last := first
			last.UUID, last.Fact, last.ValidAt, last.InvalidAt = "c-return", "A returns to role", &returned, nil
			out, err := env.g.dedupeEdgesBulk(t.Context(), []models.EpisodicNode{{}, {}, {}},
				[][]models.EntityEdge{{first}, {middle}, {last}})
			requireNoError(t, err)
			if out[0][0].UUID != "a-first" || out[2][0].UUID == "a-first" {
				t.Fatalf("bulk merged separated tenures: %+v", out)
			}
			if out[0][0].InvalidAt == nil || !out[0][0].InvalidAt.Equal(end) || out[2][0].InvalidAt != nil {
				t.Fatalf("bulk lost temporal bounds: %+v", out)
			}
		})
	}
}

func TestResolveExtractedEdgesStructuralCandidatesRequireVerdict(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	helperSeedEdge(env.store, models.EntityEdge{UUID: "co-holder", GroupID: testGroupID, Name: "ROLE", Fact: "Another holder",
		SourceNodeUUID: "other", TargetNodeUUID: "shop", ValidAt: &start})
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[]}`
	bound, err := env.g.bound(t.Context(), nil)
	requireNoError(t, err)
	_, invalidated, _, err := env.g.resolveExtractedEdges(t.Context(), bound,
		models.EpisodicNode{UUID: "ep", ValidAt: start},
		[]models.EntityEdge{{UUID: "incoming", GroupID: testGroupID, Name: "ROLE", Fact: "A holder",
			SourceNodeUUID: "a", TargetNodeUUID: "shop", ValidAt: &start}},
		[]models.EntityNode{{UUID: "a"}, {UUID: "shop"}})
	requireNoError(t, err)
	if len(invalidated) != 0 {
		t.Fatalf("structural collision forced invalidation without model verdict: %+v", invalidated)
	}
}

func TestDedupeExtractedEdgeDatesBeforeReuse(t *testing.T) {
	t.Parallel()
	for _, fact := range []string{"A holds role", "A has returned to the role"} {
		t.Run(fact, func(t *testing.T) {
			t.Parallel()
			env := newScriptedEnv(t)
			start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
			end := start.AddDate(0, 1, 0)
			returned := start.AddDate(0, 2, 0)
			old := models.EntityEdge{UUID: "first", Fact: "A holds role", SourceNodeUUID: "a", TargetNodeUUID: "shop",
				ValidAt: &start, InvalidAt: &end}
			incoming := models.EntityEdge{UUID: "return", Fact: fact, SourceNodeUUID: "a", TargetNodeUUID: "shop"}
			successor := models.EntityEdge{UUID: "successor", ValidAt: &end}
			env.llm.responses["EdgeTimestamps"] = `{"valid_at":"2025-03-01T00:00:00Z","invalid_at":""}`
			env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[1]}`
			outcome, err := env.g.dedupeExtractedEdge(t.Context(), models.EpisodicNode{UUID: "ep", ValidAt: returned},
				incoming, []models.EntityEdge{old}, []models.EntityEdge{successor})
			requireNoError(t, err)
			if outcome.resolved.UUID != "return" || outcome.resolved.ValidAt == nil || !outcome.resolved.ValidAt.Equal(returned) {
				t.Fatalf("timestamp-derived return lost to stale reuse: %+v", outcome.resolved)
			}
			_, invalidated := applyTemporalInvalidation(outcome.resolved, outcome.candidates, fixedNow)
			if len(invalidated) != 1 {
				t.Fatalf("successor was not closed: %+v", invalidated)
			}
			requireInvalidated(t, invalidated[0], "successor", "successor", returned)
			if got := env.llm.schemaOrder(); !slices.Equal(got, []string{"EdgeTimestamps", "EdgeDuplicate"}) {
				t.Fatalf("dating must precede reuse exactly once, got %v", got)
			}
			if old.InvalidAt == nil || !old.InvalidAt.Equal(end) {
				t.Fatal("historical interval changed")
			}
		})
	}
}

func TestDedupeExtractedEdgeUndatedRepeatDoesNotReopen(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"empty", "failure", "malformed"} {
		t.Run(mode, func(t *testing.T) {
			t.Parallel()
			env := newScriptedEnv(t)
			start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
			end := start.AddDate(0, 1, 0)
			old := models.EntityEdge{UUID: "first", Fact: "A holds role", SourceNodeUUID: "a", TargetNodeUUID: "shop",
				ValidAt: &start, InvalidAt: &end}
			incoming := models.EntityEdge{UUID: "repeat", Fact: old.Fact, SourceNodeUUID: "a", TargetNodeUUID: "shop"}
			env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
			if mode == "failure" {
				env.llm.fail = func(call llmCall, _ int) error {
					if call.Schema == "EdgeTimestamps" {
						return errors.New("timestamp model unavailable")
					}
					return nil
				}
			} else if mode == "malformed" {
				env.llm.responses["EdgeTimestamps"] = "not JSON"
			}
			outcome, err := env.g.dedupeExtractedEdge(t.Context(), models.EpisodicNode{UUID: "ep", ValidAt: fixedNow},
				incoming, []models.EntityEdge{old}, nil)
			requireNoError(t, err)
			if outcome.resolved.UUID != "first" || outcome.resolved.InvalidAt == nil || !outcome.resolved.InvalidAt.Equal(end) {
				t.Fatalf("undated repetition reopened historical interval: %+v", outcome.resolved)
			}
			if got := env.llm.schemaOrder(); !slices.Equal(got, []string{"EdgeTimestamps"}) {
				t.Fatalf("timestamp extraction must be attempted once, got %v", got)
			}
		})
	}
}

func TestBulkTimestampFallbackPrecedesTemporalDedupe(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	start := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	end := start.AddDate(0, 1, 0)
	returned := start.AddDate(0, 2, 0)
	for _, node := range []models.EntityNode{
		helperSeedNode(env.store, "marta", "Marta", ""),
		helperSeedNode(env.store, "shop", "Shop", ""),
	} {
		env.queries.nameCandidates[normalizeNameExact(node.Name)] = []models.EntityNode{node}
	}
	helperSeedEdge(env.store, models.EntityEdge{UUID: "first-tenure", GroupID: testGroupID, Name: "ROLE",
		SourceNodeUUID: "marta", TargetNodeUUID: "shop", Fact: "Marta holds the role at Shop", ValidAt: &start, InvalidAt: &end})
	helperSeedEdge(env.store, models.EntityEdge{UUID: "successor", GroupID: testGroupID, Name: "ROLE",
		SourceNodeUUID: "dmitri", TargetNodeUUID: "shop", Fact: "Dmitri holds the role at Shop", ValidAt: &end})
	env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[{"name":"Marta","entity_type_id":0},{"name":"Shop","entity_type_id":0}],"edges":[{"source_entity_name":"Marta","target_entity_name":"Shop","relation_type":"ROLE","fact":"Marta holds the role at Shop","episode_indices":[0]}]}`
	env.llm.responses["BatchEdgeTimestamps"] = `{"timestamps":[]}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[1]}`
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "EdgeTimestamps" {
			return "", false
		}
		if strings.Contains(call.User, "2025-03-01") {
			return `{"valid_at":"2025-03-01T00:00:00Z","invalid_at":""}`, true
		}
		return `{"valid_at":"2025-01-01T00:00:00Z","invalid_at":""}`, true
	}
	inputs := bulkInputs("historical confirmation", "Marta returned")
	inputs[0].ReferenceTime, inputs[1].ReferenceTime = &start, &returned
	result, err := env.g.BulkAddEpisodes(t.Context(), nil, inputs)
	requireNoError(t, err)
	var returnedEdge *models.EntityEdge
	for i := range result.Edges {
		edge := &result.Edges[i]
		if edge.SourceNodeUUID == "marta" && edge.UUID != "first-tenure" && edge.ValidAt != nil && edge.ValidAt.Equal(returned) {
			returnedEdge = edge
		}
	}
	if returnedEdge == nil || returnedEdge.InvalidAt != nil {
		t.Fatalf("bulk fallback failed to preserve separate return: %+v", result.Edges)
	}
	old, ok := helperStoredEdge(env.store, "first-tenure")
	if !ok || old.InvalidAt == nil || !old.InvalidAt.Equal(end) {
		t.Fatalf("bulk return changed first tenure: %+v", old)
	}
	successor, ok := helperStoredEdge(env.store, "successor")
	if !ok {
		t.Fatal("successor disappeared")
	}
	requireInvalidated(t, successor, "successor", "successor", returned)
	var timestampCalls int
	for _, schema := range env.llm.schemaOrder() {
		if schema == "EdgeTimestamps" {
			timestampCalls++
		}
	}
	if timestampCalls != 2 {
		t.Fatalf("single-edge timestamp fallback calls = %d, want one per undated fact", timestampCalls)
	}
}
