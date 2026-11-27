package graphmemory

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"go.uber.org/zap/zapcore"
)

// These pins exercise the valid_at composition chain the nightly memory-repair
// pass depends on, through the real extraction and resolution pipeline with a
// scripted generation client: the episode carries the caller's reference time,
// but an edge's validity start comes only from a date the extraction supplies,
// a future-assertion bound is clamped by the shared normalizer, invalidation
// stamps a superseded edge from the incoming edge's start, and an unparseable or
// absent date leaves the edge undated and closes nothing. They verify plumbing,
// not model judgment: the scripted responses stand in for what a model would
// extract, and no assertion measures semantic quality.

// seedTemporalScene wires one stored Lin Zhao -> Vondelpark fact edge as the
// resolution candidate for a freshly extracted fact between the same two nodes.
// It seeds the endpoint nodes and their exact-name lookups, stores the candidate
// edge with the given start, scripts the edge searcher to return it, and scripts
// the node and edge extraction. extractedValidAt is the valid_at string the
// extraction supplies for the incoming fact; an empty string supplies none.
func seedTemporalScene(t *testing.T, env *scriptedEnv, storedValidAt *time.Time, extractedFact, extractedValidAt string) {
	t.Helper()
	storeLin := helperSeedNode(env.store, "node-lin", "Lin Zhao", "stored lin summary")
	storePark := helperSeedNode(env.store, "node-park", "Vondelpark", "stored park summary")
	env.queries.nameCandidates[normalizeNameExact("Lin Zhao")] = []models.EntityNode{storeLin}
	env.queries.nameCandidates[normalizeNameExact("Vondelpark")] = []models.EntityNode{storePark}
	helperSeedEdge(env.store, models.EntityEdge{
		UUID: "edge-stored", GroupID: testGroupID,
		SourceNodeUUID: storeLin.UUID, TargetNodeUUID: storePark.UUID,
		Name: "PARKED_AT", Fact: "Lin Zhao parked a horse at Vondelpark",
		Episodes: []string{"ep-old"}, ValidAt: storedValidAt,
	})
	env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
		return []search.Candidate{{UUID: "edge-stored"}}, nil
	}
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = fmt.Sprintf(`{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":%q,"valid_at":%q,"episode_indices":[0]}]}`, extractedFact, extractedValidAt)
}

// requireOpenCandidate asserts the stored candidate edge kept its open validity
// bound: nothing closed it.
func requireOpenCandidate(t *testing.T, env *scriptedEnv) {
	t.Helper()
	stored, ok := helperStoredEdge(env.store, "edge-stored")
	if !ok {
		t.Fatal("the candidate edge must remain stored")
	}
	if stored.InvalidAt != nil {
		t.Fatalf("candidate invalid_at = %v, want nil: an undated incoming edge closes nothing", stored.InvalidAt)
	}
}

// TestTemporalReferenceTimeAloneDoesNotClose pins that the caller's reference
// time lands on the episode but supplies the incoming edge no validity start and
// closes nothing: episode validity and edge validity are separate, and a
// reference time alone is not a dated fact.
func TestTemporalReferenceTimeAloneDoesNotClose(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	february := new(time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC))
	seedTemporalScene(t, env, february,
		"Lin Zhao parked a bicycle at Vondelpark", "")
	env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`

	req := env.request()
	res, err := env.g.AddEpisode(t.Context(), req)
	requireNoError(t, err)

	if !res.Episode.ValidAt.Equal(*req.ReferenceTime) {
		t.Fatalf("episode valid_at = %v, want the request reference time %v", res.Episode.ValidAt, *req.ReferenceTime)
	}
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the single incoming edge", len(res.Edges))
	}
	if res.Edges[0].ValidAt != nil {
		t.Fatalf("incoming edge valid_at = %v, want nil: reference_time alone supplies no edge bound", res.Edges[0].ValidAt)
	}
	requireOpenCandidate(t, env)
}

// TestTemporalTextCessationDateDrivesValidAt pins that an explicit, parseable
// cessation date phrased in the fact text drives extraction to a resolvable
// validity start: the extracted valid_at the date yields becomes the edge's own
// start.
func TestTemporalTextCessationDateDrivesValidAt(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao stopped parking at Vondelpark on 2026-03-14","valid_at":"2026-03-14","episode_indices":[0]}]}`

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the single dated edge", len(res.Edges))
	}
	edge := res.Edges[0]
	want := time.Date(2026, 3, 14, 0, 0, 0, 0, time.UTC)
	if edge.ValidAt == nil || !edge.ValidAt.Equal(want) {
		t.Fatalf("edge valid_at = %v, want the cessation date %v parsed from the fact text", edge.ValidAt, want)
	}
	if !strings.Contains(edge.Fact, "2026-03-14") {
		t.Fatalf("edge fact %q must phrase the cessation date in text", edge.Fact)
	}
}

// TestTemporalInvalidationStampsFromIncomingValidAt pins that a superseded edge
// ends at the incoming edge's validity start: the old fact starts earlier, the
// incoming fact starts later, and the old edge's invalid_at is stamped from the
// incoming valid_at, with the injected clock as its expired_at.
func TestTemporalInvalidationStampsFromIncomingValidAt(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	january := new(time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC))
	february := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)
	seedTemporalScene(t, env, january,
		"Lin Zhao stopped parking at Vondelpark on 2026-02-01", "2026-02-01T00:00:00Z")
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`

	res, err := env.add()
	requireNoError(t, err)

	stored, ok := helperStoredEdge(env.store, "edge-stored")
	if !ok {
		t.Fatal("the superseded edge must remain stored")
	}
	if stored.InvalidAt == nil || !stored.InvalidAt.Equal(february) {
		t.Fatalf("old edge invalid_at = %v, want the incoming valid_at %v", stored.InvalidAt, february)
	}
	if stored.ExpiredAt == nil || !stored.ExpiredAt.Equal(fixedNow) {
		t.Fatalf("old edge expired_at = %v, want the injected now %v", stored.ExpiredAt, fixedNow)
	}

	var incoming *models.EntityEdge
	for i := range res.Edges {
		if res.Edges[i].UUID != "edge-stored" {
			incoming = &res.Edges[i]
		}
	}
	if incoming == nil || incoming.ValidAt == nil || !incoming.ValidAt.Equal(february) {
		t.Fatalf("incoming edge = %+v, want its own valid_at %v", incoming, february)
	}
}

// TestTemporalUnparseableDateSkipsRetainsBound pins the warn-and-skip path: an
// extracted date that does not parse is logged and skipped, the edge keeps its
// previous (unset) bound, and no closure happens.
func TestTemporalUnparseableDateSkipsRetainsBound(t *testing.T) {
	t.Parallel()
	env, obs := observedEnv(t, nil)
	february := new(time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC))
	seedTemporalScene(t, env, february,
		"Lin Zhao parked a bicycle at Vondelpark", "")
	env.llm.responses["EdgeTimestamps"] = `{"valid_at":"not-a-date","invalid_at":""}`
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`

	res, err := env.add()
	requireNoError(t, err)

	warns := obs.FilterMessage("extracted valid_at did not parse; the edge keeps its previous bound").All()
	if len(warns) != 1 {
		t.Fatalf("unparseable-date warn count = %d, want 1", len(warns))
	}
	if warns[0].Level != zapcore.WarnLevel {
		t.Fatalf("unparseable-date level = %v, want warn", warns[0].Level)
	}
	if len(res.Edges) != 1 || res.Edges[0].ValidAt != nil {
		t.Fatalf("incoming edge must stay undated after the skip, got %+v", res.Edges)
	}
	requireOpenCandidate(t, env)
}

// TestTemporalNoDateDefersClosure pins that with no date at all the closure is
// deferred: the edge stays undated, the run time is never substituted for an
// event time, and the contradiction candidate keeps its open bound.
func TestTemporalNoDateDefersClosure(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	february := new(time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC))
	seedTemporalScene(t, env, february,
		"Lin Zhao parked a bicycle at Vondelpark", "")
	env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the single incoming edge", len(res.Edges))
	}
	edge := res.Edges[0]
	if edge.ValidAt != nil {
		t.Fatalf("edge valid_at = %v, want nil: no date defers closure and the run time %v is never substituted", edge.ValidAt, fixedNow)
	}
	requireOpenCandidate(t, env)
}
