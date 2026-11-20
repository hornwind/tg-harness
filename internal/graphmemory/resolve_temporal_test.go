package graphmemory

import (
	"slices"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Temporal-invalidation regressions: the resolved edge's own
// invalid_at/expired_at stamps must survive dedupe into the RETURNED and
// STORED values on every shared resolution path (AddTriplet, AddEpisode,
// bulk), a completed dedupe with zero selected contradictions still runs
// temporal processing, and only the genuine no-candidate early return
// skips it. All scenarios ride the scripted env; no live backend.

// fixedNow is the scripted env's injected clock time.
var fixedNow = time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)

// requireInvalidated asserts one edge carries the required invalid_at and
// expired_at bounds.
func requireInvalidated(t *testing.T, edge models.EntityEdge, what, uuid string, invalidAt time.Time) {
	t.Helper()
	if edge.UUID != uuid {
		t.Fatalf("%s uuid = %s, want %s", what, edge.UUID, uuid)
	}
	if edge.InvalidAt == nil || !edge.InvalidAt.Equal(invalidAt) {
		t.Fatalf("%s invalid_at = %v, want %v", what, edge.InvalidAt, invalidAt)
	}
	if edge.ExpiredAt == nil || !edge.ExpiredAt.Equal(fixedNow) {
		t.Fatalf("%s expired_at = %v, want the injected now %v", what, edge.ExpiredAt, fixedNow)
	}
}

func TestAddTripletTemporalInvalidationPersisted(t *testing.T) {
	t.Parallel()

	t.Run("backdated_contradiction_via_duplicate", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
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
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[1]}`

		res, err := env.g.AddTriplet(t.Context(),
			models.EntityNode{UUID: "node-src", GroupID: testGroupID, Name: "Amsterdam"},
			models.EntityNode{GroupID: testGroupID, Name: "Rotterdam"},
			models.EntityEdge{UUID: "edge-new", GroupID: testGroupID, Name: "HOSTS",
				Fact: "Amsterdam hosts the Rijksmuseum", Episodes: []string{"ep-caller"}},
			nil)
		requireNoError(t, err)

		// The resolved duplicate must carry the later candidate's start as
		// its own invalid bound, in the result and in the store.
		requireInvalidated(t, res.Edges[0], "returned resolved edge", "edge-dup", february)
		stored, ok := helperStoredEdge(store, "edge-dup")
		if !ok {
			t.Fatal("the resolved duplicate must be saved")
		}
		requireInvalidated(t, stored, "stored resolved edge", "edge-dup", february)
	})

	t.Run("explicit_invalid_at_stamped_after_completed_zero_selections", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		store := env.store
		helperSeedNode(store, "node-src", "Amsterdam", "stored summary")
		newTargetUUID := "00000000-0000-4000-8000-000000000001"
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-old", GroupID: testGroupID,
			SourceNodeUUID: "node-src", TargetNodeUUID: newTargetUUID,
			Name: "HOSTS", Fact: "Amsterdam hosts a cheese market",
			Episodes: []string{"ep-old"},
		})
		env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
			return []search.Candidate{{UUID: "edge-old"}}, nil
		}
		// A completed dedupe whose response selects nothing: an empty
		// contradiction list is not the early return, so the already
		// historical edge still gets its expired_at stamp.
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[]}`
		end := helperTimeBase.Add(90 * 24 * time.Hour)

		res, err := env.g.AddTriplet(t.Context(),
			models.EntityNode{UUID: "node-src", GroupID: testGroupID, Name: "Amsterdam"},
			models.EntityNode{GroupID: testGroupID, Name: "Rotterdam"},
			models.EntityEdge{UUID: "edge-new", GroupID: testGroupID, Name: "HOSTS",
				InvalidAt: &end, Fact: "Amsterdam hosts the Rijksmuseum"},
			nil)
		requireNoError(t, err)

		returned := res.Edges[0]
		if returned.UUID != "edge-new" || returned.InvalidAt == nil || !returned.InvalidAt.Equal(end) {
			t.Fatalf("returned edge = %+v, want the caller edge keeping its invalid_at", returned)
		}
		if returned.ExpiredAt == nil || !returned.ExpiredAt.Equal(fixedNow) {
			t.Fatalf("a completed dedupe with zero selections must stamp expired_at, got %v", returned.ExpiredAt)
		}
		stored, ok := helperStoredEdge(store, "edge-new")
		if !ok {
			t.Fatal("the resolved edge must be saved")
		}
		if stored.ExpiredAt == nil || !stored.ExpiredAt.Equal(fixedNow) {
			t.Fatalf("stored expired_at = %v, want the injected now %v", stored.ExpiredAt, fixedNow)
		}
	})

	t.Run("no_candidates_early_return_skips_stamping", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		helperSeedNode(env.store, "node-src", "Amsterdam", "stored summary")
		end := helperTimeBase.Add(90 * 24 * time.Hour)

		res, err := env.g.AddTriplet(t.Context(),
			models.EntityNode{UUID: "node-src", GroupID: testGroupID, Name: "Amsterdam"},
			models.EntityNode{GroupID: testGroupID, Name: "Rotterdam"},
			models.EntityEdge{UUID: "edge-new", GroupID: testGroupID, Name: "HOSTS",
				InvalidAt: &end, Fact: "Amsterdam hosts the Rijksmuseum"},
			nil)
		requireNoError(t, err)

		// No candidates anywhere is the genuine early return: temporal
		// processing never runs, so expired_at stays unset, matching
		// upstream's None return.
		returned := res.Edges[0]
		if returned.InvalidAt == nil || !returned.InvalidAt.Equal(end) {
			t.Fatalf("the caller's invalid_at must survive, got %+v", returned)
		}
		if returned.ExpiredAt != nil {
			t.Fatalf("the no-candidate early return must not stamp expired_at, got %v", returned.ExpiredAt)
		}
		if got := env.llm.schemaOrder(); len(got) != 0 {
			t.Fatalf("the early return runs no LLM call, got %v", got)
		}
	})
}

// TestAddEpisodeTemporalInvalidationPersisted runs the backdated
// contradiction through the standard extraction path: the extracted fact
// starts in January, the stored contradicting fact starts in February, and
// the returned and persisted resolved edge must end at the stored start.
func TestAddEpisodeTemporalInvalidationPersisted(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	store := env.store
	storeLin := helperSeedNode(store, "node-lin", "Lin Zhao", "stored lin summary")
	storePark := helperSeedNode(store, "node-park", "Vondelpark", "stored park summary")
	env.queries.nameCandidates[normalizeNameExact("Lin Zhao")] = []models.EntityNode{storeLin}
	env.queries.nameCandidates[normalizeNameExact("Vondelpark")] = []models.EntityNode{storePark}
	january := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	february := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-stored", GroupID: testGroupID,
		SourceNodeUUID: storeLin.UUID, TargetNodeUUID: storePark.UUID,
		Name: "PARKED_AT", Fact: "Lin Zhao parked a horse at Vondelpark",
		Episodes: []string{"ep-old"}, ValidAt: &february,
	})
	env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
		return []search.Candidate{{UUID: "edge-stored"}}, nil
	}
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]}]}`
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`
	env.llm.responses["EdgeTimestamps"] = `{"valid_at":"2026-01-01T00:00:00Z","invalid_at":""}`

	res, err := env.add()
	requireNoError(t, err)

	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the single resolved edge", len(res.Edges))
	}
	requireInvalidated(t, res.Edges[0], "returned resolved edge", res.Edges[0].UUID, february)
	if !res.Edges[0].ValidAt.Equal(january) {
		t.Fatalf("resolved valid_at = %v, want the extracted January start", res.Edges[0].ValidAt)
	}
	stored, ok := helperStoredEdge(store, res.Edges[0].UUID)
	if !ok {
		t.Fatal("the resolved edge must be saved")
	}
	requireInvalidated(t, stored, "stored resolved edge", res.Edges[0].UUID, february)
}

// TestBulkTemporalInvalidationPersisted proves the bulk pipeline shares
// the fixed resolution path: the extracted fact starts before the stored
// contradiction, and the persisted resolved edge ends at the stored start.
func TestBulkTemporalInvalidationPersisted(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	store := env.store
	storeLin := helperSeedNode(store, "node-lin", "Lin Zhao", "stored lin summary")
	storePark := helperSeedNode(store, "node-park", "Vondelpark", "stored park summary")
	env.queries.nameCandidates[normalizeNameExact("Lin Zhao")] = []models.EntityNode{storeLin}
	env.queries.nameCandidates[normalizeNameExact("Vondelpark")] = []models.EntityNode{storePark}
	february := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-stored", GroupID: testGroupID,
		SourceNodeUUID: storeLin.UUID, TargetNodeUUID: storePark.UUID,
		Name: "PARKED_AT", Fact: "Lin Zhao parked a horse at Vondelpark",
		Episodes: []string{"ep-old"}, ValidAt: &february,
	})
	env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
		return []search.Candidate{{UUID: "edge-stored"}}, nil
	}
	env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first content"))
	requireNoError(t, err)

	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the single resolved edge", len(res.Edges))
	}
	if !slices.Contains(res.Edges[0].Episodes, res.Episodes[0].UUID) {
		t.Fatalf("resolved edge episodes = %v, want the batch episode attributed", res.Edges[0].Episodes)
	}
	requireInvalidated(t, res.Edges[0], "returned resolved edge", res.Edges[0].UUID, february)
	stored, ok := helperStoredEdge(store, res.Edges[0].UUID)
	if !ok {
		t.Fatal("the resolved edge must be saved")
	}
	requireInvalidated(t, stored, "stored resolved edge", res.Edges[0].UUID, february)
}
