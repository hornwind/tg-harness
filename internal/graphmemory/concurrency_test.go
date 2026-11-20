package graphmemory

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// The global-peak scenario: a scripted bulk run whose worst nesting
// (episode fan-out times per-edge dedupe fan-out) saturates against a
// rendezvous gate, so the observed peak proves the formula instead of
// racing the scheduler. The scenario script is committed beside this test
// and carries its own provenance note.

const bulkPeakFixture = "testdata/scripts/bulk_peak.json"

type bulkPeakScript struct {
	Provenance        string `json:"provenance"`
	MaxCoroutines     int    `json:"max_coroutines"`
	ExpectedPeak      int    `json:"expected_global_peak"`
	ExpectedPeakNotes string `json:"expected_peak_derivation"`
}

// The park pair reaches the store edge whose fact differs from the
// extraction but shares its endpoints; the searcher keys candidates on
// the query text.
const (
	factParked      = "Lin Zhao parked her bicycle at Vondelpark"
	factSketched    = "Lin Zhao sketched the Rijksmuseum facade"
	factCeramics    = "Marisol Beckett teaches ceramics at Cafe Corner"
	factRents       = "Marisol Beckett rents Studio West"
	factOldParked   = "Lin Zhao left her bicycle at the Vondelpark gate"
	factOldSketch   = "Lin Zhao drew the Rijksmuseum tower"
	factOldCeramics = "Marisol Beckett runs the Cafe Corner studio class"
	factOldRents    = "Marisol Beckett hired Studio West"
)

const peakEpisodePark = `{"extracted_entities":[
	{"name":"Lin Zhao","entity_type_id":0},
	{"name":"Vondelpark","entity_type_id":0},
	{"name":"Rijksmuseum","entity_type_id":0}],
	"edges":[
	{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]},
	{"source_entity_name":"Lin Zhao","target_entity_name":"Rijksmuseum","relation_type":"SKETCHED","fact":"Lin Zhao sketched the Rijksmuseum facade","episode_indices":[0]}]}`

const peakEpisodeCafe = `{"extracted_entities":[
	{"name":"Marisol Beckett","entity_type_id":0},
	{"name":"Cafe Corner","entity_type_id":0},
	{"name":"Studio West","entity_type_id":0}],
	"edges":[
	{"source_entity_name":"Marisol Beckett","target_entity_name":"Cafe Corner","relation_type":"TEACHES_AT","fact":"Marisol Beckett teaches ceramics at Cafe Corner","episode_indices":[0]},
	{"source_entity_name":"Marisol Beckett","target_entity_name":"Studio West","relation_type":"RENTS","fact":"Marisol Beckett rents Studio West","episode_indices":[0]}]}`

// The third episode fills the batch past the bound (three episodes, two
// slots) without adding dedupe traffic: none of its facts match a store
// candidate, so the peak stays a two-episode product.
const peakEpisodeGarden = `{"extracted_entities":[
	{"name":"Noor Hassan","entity_type_id":0},
	{"name":"Botanic Garden","entity_type_id":0}],
	"edges":[
	{"source_entity_name":"Noor Hassan","target_entity_name":"Botanic Garden","relation_type":"WATERS","fact":"Noor Hassan waters the Botanic Garden","episode_indices":[0]}]}`

func TestBulkGlobalPeakMatchesFormula(t *testing.T) {
	t.Parallel()
	script, err := os.ReadFile(bulkPeakFixture)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	var peakScript bulkPeakScript
	if err := json.Unmarshal(script, &peakScript); err != nil {
		t.Fatalf("parse fixture: %v", err)
	}
	if peakScript.MaxCoroutines != 2 || peakScript.ExpectedPeak != 4 {
		t.Fatalf("fixture = bound %d peak %d, want the documented 2 and 4", peakScript.MaxCoroutines, peakScript.ExpectedPeak)
	}

	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.MaxCoroutines = peakScript.MaxCoroutines
	}))
	// Every batch node resolves onto a store node, so the store-search
	// candidates can reference store UUIDs that are known before the run
	// and survive the pointer remaps.
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	storeNodes := make([]models.EntityNode, 0, 6)
	for i, name := range []string{"Lin Zhao", "Vondelpark", "Rijksmuseum", "Marisol Beckett", "Cafe Corner", "Studio West"} {
		node := models.EntityNode{
			UUID:      fmt.Sprintf("cccc0000-0000-4000-8000-0000000000%02d", i),
			GroupID:   testGroupID,
			Name:      name,
			Labels:    []string{"Entity"},
			CreatedAt: janFirst,
		}
		storeNodes = append(storeNodes, node)
		env.queries.nameCandidates[normalizeNameExact(name)] = []models.EntityNode{node}
	}
	oldEdge := func(uuid string, source, target models.EntityNode, fact string) models.EntityEdge {
		return models.EntityEdge{
			UUID: uuid, GroupID: testGroupID,
			SourceNodeUUID: source.UUID, TargetNodeUUID: target.UUID,
			Name: "RELATES_TO", Fact: fact, CreatedAt: janFirst,
		}
	}
	for _, edge := range []models.EntityEdge{
		oldEdge("old-parked", storeNodes[0], storeNodes[1], factOldParked),
		oldEdge("old-sketched", storeNodes[0], storeNodes[2], factOldSketch),
		oldEdge("old-ceramics", storeNodes[3], storeNodes[4], factOldCeramics),
		oldEdge("old-rents", storeNodes[3], storeNodes[5], factOldRents),
	} {
		env.store.edges[edge.UUID] = edge
	}
	env.searcher.candidates = func(_ search.Method, q search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		if !hasEndpointFilter {
			return nil, nil
		}
		switch {
		case strings.Contains(q.Text, factParked):
			return []search.Candidate{{UUID: "old-parked", Score: 0.9}}, nil
		case strings.Contains(q.Text, factSketched):
			return []search.Candidate{{UUID: "old-sketched", Score: 0.9}}, nil
		case strings.Contains(q.Text, factCeramics):
			return []search.Candidate{{UUID: "old-ceramics", Score: 0.9}}, nil
		case strings.Contains(q.Text, factRents):
			return []search.Candidate{{UUID: "old-rents", Score: 0.9}}, nil
		}
		return nil, nil
	}

	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "CombinedExtraction" {
			return "", false
		}
		switch {
		case strings.Contains(call.User, "park episode"):
			return peakEpisodePark, true
		case strings.Contains(call.User, "garden episode"):
			return peakEpisodeGarden, true
		default:
			return peakEpisodeCafe, true
		}
	}
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(2)
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	// Hold the four per-edge dedupe calls until all of them are in
	// flight: two episode slots times two edge slots.
	env.llm.gateSchema = "EdgeDuplicate"
	env.llm.gateCount = peakScript.ExpectedPeak

	inputs := bulkInputs(
		"park episode: Lin Zhao out and about.",
		"cafe episode: Marisol teaches.",
		"garden episode: Noor waters.",
	)
	res, err := env.g.BulkAddEpisodes(t.Context(), nil, inputs)
	requireNoError(t, err)

	peak := env.llm.peakInFlight()
	want := WorstCaseConcurrentLLMRequests(len(inputs), peakScript.MaxCoroutines)
	if want != peakScript.ExpectedPeak {
		t.Fatalf("formula = %d, want the fixture's hand-recorded %d", want, peakScript.ExpectedPeak)
	}
	if peak > int64(want) {
		t.Fatalf("observed peak %d exceeds the formula %d", peak, want)
	}
	if peak < int64(peakScript.MaxCoroutines) {
		t.Fatalf("observed peak %d never reached the per-site bound %d; the script must bind it", peak, peakScript.MaxCoroutines)
	}
	if peak != int64(peakScript.ExpectedPeak) {
		t.Fatalf("observed peak %d, want the scenario's documented %d (a smaller peak means a fan-out site stopped nesting)", peak, peakScript.ExpectedPeak)
	}
	if len(res.Edges) != 5 {
		t.Fatalf("edges = %d, want the five resolved extractions", len(res.Edges))
	}
}
