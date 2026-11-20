package graphmemory

import (
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// The edge dedupe response schema leaves both idx lists optional, so a
// model that omits them must still complete both dedupe paths. Each test
// counts the EdgeDuplicate calls: without the count a skipped dedupe
// stage would make the tolerance assertion vacuous.

// TestResolveEdgeDedupeAcceptsAbsentLists drives the per-resolution path
// with a scripted model that omits both dedupe lists. Omission means no
// duplicate and no contradiction, so the call succeeds and the extracted
// edge is returned unchanged.
func TestResolveEdgeDedupeAcceptsAbsentLists(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	store := env.store
	helperSeedNode(store, "node-src", "Amsterdam", "stored summary")
	// The first injected UUID becomes the new target endpoint, so the
	// stored duplicate and the contradiction carry real endpoints.
	newTargetUUID := "00000000-0000-4000-8000-000000000001"
	january := helperTimeBase.Add(31 * 24 * time.Hour)
	february := helperTimeBase.Add(62 * 24 * time.Hour)
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-dup", GroupID: testGroupID,
		SourceNodeUUID: "node-src", TargetNodeUUID: newTargetUUID,
		Name: "HOSTS", Fact: "Amsterdam hosts a famous museum",
		Episodes: []string{"ep-old"}, ValidAt: &january,
	})
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-later", GroupID: testGroupID,
		SourceNodeUUID: "node-p", TargetNodeUUID: "node-q",
		Name: "CLOSED", Fact: "The museum closed for renovation",
		Episodes: []string{"ep-old"}, ValidAt: &february,
	})
	env.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		if hasEndpointFilter {
			return []search.Candidate{{UUID: "edge-dup"}}, nil
		}
		return []search.Candidate{{UUID: "edge-dup"}, {UUID: "edge-later"}}, nil
	}
	env.llm.responses["EdgeDuplicate"] = `{}`

	res, err := env.g.AddTriplet(t.Context(),
		models.EntityNode{UUID: "node-src", GroupID: testGroupID, Name: "Amsterdam"},
		models.EntityNode{GroupID: testGroupID, Name: "Rotterdam"},
		models.EntityEdge{UUID: "edge-new", GroupID: testGroupID, Name: "HOSTS",
			Fact: "Amsterdam hosts the Rijksmuseum", Episodes: []string{"ep-caller"}},
		nil)
	requireNoError(t, err)

	var dedupeCalls int
	for _, call := range env.llm.callList() {
		if call.Schema == "EdgeDuplicate" {
			dedupeCalls++
		}
	}
	if dedupeCalls == 0 {
		t.Fatal("the dedupe stage never ran, so the omitted-list tolerance was not exercised")
	}
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want only the extracted edge", len(res.Edges))
	}
	got := res.Edges[0]
	if got.UUID != "edge-new" || got.InvalidAt != nil {
		t.Fatalf("returned edge = {uuid %s, invalid_at %v}, want the extracted edge unchanged with no invalidation", got.UUID, got.InvalidAt)
	}
}

// TestBulkEdgeDedupeAcceptsAbsentLists drives the bulk path the same way:
// both parked candidates still reach the dedupe stage, but an omitted
// list reports no duplicate, so the pair stays unmerged.
func TestBulkEdgeDedupeAcceptsAbsentLists(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	const episodeA = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0},
		{"name":"Vondelpark","entity_type_id":0},
		{"name":"Rijksmuseum","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Rijksmuseum","relation_type":"VISITED","fact":"Lin Zhao visited the Rijksmuseum","episode_indices":[0]}]}`
	const episodeB = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0},
		{"name":"Vondelpark","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bike at Vondelpark","episode_indices":[0]}]}`
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "CombinedExtraction" {
			return "", false
		}
		if strings.Contains(call.User, "departure brief") {
			return episodeA, true
		}
		return episodeB, true
	}
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(2)
	env.llm.responses["EdgeDuplicate"] = `{}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs(
		"departure brief: two facts.",
		"return brief: one fact.",
	))
	requireNoError(t, err)

	var duplicateCalls, smallTiers int
	for _, call := range env.llm.callList() {
		if call.Schema == "EdgeDuplicate" {
			duplicateCalls++
			if call.Tier == llm.TierSmall {
				smallTiers++
			}
		}
	}
	// Only the parked pair shares endpoints across episodes; the museum
	// fact has no candidate and must not reach the resolution call.
	if duplicateCalls != 2 || smallTiers != 2 {
		t.Fatalf("edge dedupe calls = %d (%d small tier), want exactly the parked pair both ways", duplicateCalls, smallTiers)
	}
	var parked, visited int
	for _, edge := range res.Edges {
		switch {
		case strings.Contains(edge.Fact, "parked"):
			parked++
		case strings.Contains(edge.Fact, "visited"):
			visited++
		}
	}
	if parked != 2 || visited != 1 {
		t.Fatalf("edges = %d parked / %d visited, want both parked facts kept unmerged and the museum fact kept", parked, visited)
	}
}
