package graphmemory

import (
	"context"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/codec"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

func applyEdgeWriteAttrs(stored models.Attributes, rows []models.EntityEdge) (models.Attributes, error) {
	attrs := stored
	for _, row := range rows {
		var err error
		attrs, err = codec.MergeAdditive(attrs, row.Attributes, codec.EdgeBaseKeys, "entity edge")
		if err != nil {
			return nil, err
		}
	}
	return attrs, nil
}

// capturingEdgeWrites records every entity-edge batch the add dispatches
// while delegating to the scripted store.
type capturingEdgeWrites struct {
	storeEdges
	mu      sync.Mutex
	batches [][]models.EntityEdge
}

func (c *capturingEdgeWrites) SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error {
	c.mu.Lock()
	c.batches = append(c.batches, slices.Clone(edges))
	c.mu.Unlock()
	return c.storeEdges.SaveEntityEdgeBatch(ctx, edges)
}

func (c *capturingEdgeWrites) recorded() [][]models.EntityEdge {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([][]models.EntityEdge, len(c.batches))
	for i, batch := range c.batches {
		out[i] = slices.Clone(batch)
	}
	return out
}

func captureEdgeWrites(env *scriptedEnv) *capturingEdgeWrites {
	cap := &capturingEdgeWrites{}
	env.wrapOps(func(b scopedStorage) scopedStorage {
		cap.storeEdges = b.edges
		b.edges = cap
		return b
	})
	return cap
}

func seedReconcileNodes(env *scriptedEnv) (string, string) {
	sourceUUID := "cccc0000-0000-4000-8000-00000000000c"
	targetUUID := "dddd0000-0000-4000-8000-00000000000d"
	created := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	for _, node := range []models.EntityNode{
		{UUID: sourceUUID, GroupID: testGroupID, Name: "Lin Zhao", Labels: []string{"Entity"}, CreatedAt: created},
		{UUID: targetUUID, GroupID: testGroupID, Name: "Vondelpark", Labels: []string{"Entity"}, CreatedAt: created},
	} {
		env.queries.nameCandidates[normalizeNameExact(node.Name)] = []models.EntityNode{node}
	}
	return sourceUUID, targetUUID
}

// reconcileEdgeFacts finds the extracted facts in result order and returns
// each edge's UUID grouped by identity check.
func edgeIdentityCounts(edges []models.EntityEdge) map[string]int {
	counts := make(map[string]int, len(edges))
	for _, edge := range edges {
		counts[edge.UUID]++
	}
	return counts
}

func TestAddEpisodeReconcilesInvalidatedCopiesOrderIndependent(t *testing.T) {
	t.Parallel()
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	janFifteenth := time.Date(2026, 1, 15, 0, 0, 0, 0, time.UTC)
	febTenth := time.Date(2026, 2, 10, 0, 0, 0, 0, time.UTC)
	existingAttrs := models.Attributes{"role": "old", "tags": []string{"a"}}

	for _, tc := range []struct {
		name      string
		edgesJSON string
		wantFacts []string
	}{
		{
			name: "early_then_late",
			edgesJSON: `{"edges":[
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked early","valid_at":"2026-02-10T00:00:00Z","episode_indices":[0]},
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked late","valid_at":"2026-02-20T00:00:00Z","episode_indices":[0]}]}`,
			wantFacts: []string{"Lin parked early", "Lin parked late"},
		},
		{
			name: "late_then_early",
			edgesJSON: `{"edges":[
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked late","valid_at":"2026-02-20T00:00:00Z","episode_indices":[0]},
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked early","valid_at":"2026-02-10T00:00:00Z","episode_indices":[0]}]}`,
			wantFacts: []string{"Lin parked late", "Lin parked early"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newScriptedEnv(t)
			writes := captureEdgeWrites(env)
			sourceUUID, targetUUID := seedReconcileNodes(env)
			existing := models.EntityEdge{
				UUID:           "eeee0000-0000-4000-8000-00000000000e",
				GroupID:        testGroupID,
				SourceNodeUUID: sourceUUID,
				TargetNodeUUID: targetUUID,
				Name:           "PARKED_AT",
				Fact:           "Lin parked her bicycle at Vondelpark in January",
				Episodes:       []string{"aaaa0000-0000-4000-8000-00000000000a"},
				ValidAt:        &janFirst,
				ExpiredAt:      &janFifteenth,
				Attributes:     existingAttrs,
				CreatedAt:      janFirst,
			}
			env.store.edges[existing.UUID] = existing
			env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
				{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
				{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
			env.llm.responses["ExtractedEdges"] = tc.edgesJSON
			env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`
			env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

			res, err := env.add()
			requireNoError(t, err)

			if counts := edgeIdentityCounts(res.Edges); len(counts) != 3 {
				t.Fatalf("edge identities = %v, want three unique identities", counts)
			}
			if len(res.Edges) != 3 {
				t.Fatalf("result edges = %d (%v), want one row per identity", len(res.Edges), res.Edges)
			}
			// First-seen order keeps the two resolved edges in extraction
			// order, then the single reconciled invalidated edge.
			wantFacts := append(slices.Clone(tc.wantFacts), existing.Fact)
			for i, want := range wantFacts {
				if res.Edges[i].Fact != want {
					t.Fatalf("result[%d].Fact = %q, want %q", i, res.Edges[i].Fact, want)
				}
			}
			got := res.Edges[2]
			if got.UUID != existing.UUID {
				t.Fatalf("reconciled edge uuid = %s, want %s", got.UUID, existing.UUID)
			}
			if got.InvalidAt == nil || !got.InvalidAt.Equal(febTenth) {
				t.Fatalf("reconciled invalid_at = %v, want the earliest justified boundary %v", got.InvalidAt, febTenth)
			}
			if got.ExpiredAt == nil || !got.ExpiredAt.Equal(janFifteenth) {
				t.Fatalf("reconciled expired_at = %v, want the preexisting expiry %v", got.ExpiredAt, janFifteenth)
			}
			if got.ValidAt == nil || !got.ValidAt.Equal(janFirst) {
				t.Fatalf("reconciled valid_at = %v, want the stored %v", got.ValidAt, janFirst)
			}
			if got.Name != existing.Name || got.Fact != existing.Fact ||
				got.SourceNodeUUID != existing.SourceNodeUUID || got.TargetNodeUUID != existing.TargetNodeUUID ||
				!got.CreatedAt.Equal(existing.CreatedAt) {
				t.Fatalf("reconciled base fields changed: got %+v", got)
			}
			if !reflect.DeepEqual(got.Attributes, existingAttrs) {
				t.Fatalf("reconciled attributes = %v, want preserved %v", got.Attributes, existingAttrs)
			}
			if !slices.Equal(got.Episodes, existing.Episodes) {
				t.Fatalf("reconciled episodes = %v, want preserved %v", got.Episodes, existing.Episodes)
			}
			if len(res.Episode.EntityEdges) != 3 {
				t.Fatalf("episode references = %v, want three unique edge UUIDs", res.Episode.EntityEdges)
			}
			if !slices.Equal(res.Episode.EntityEdges, []string{res.Edges[0].UUID, res.Edges[1].UUID, res.Edges[2].UUID}) {
				t.Fatalf("episode references = %v, want result order %v", res.Episode.EntityEdges, res.Edges)
			}
			batches := writes.recorded()
			if len(batches) != 1 || len(batches[0]) != 4 {
				t.Fatalf("edge write batches = %v, want one batch with both invalidated-only rows staged", batches)
			}
			for _, row := range batches[0][2:] {
				if row.UUID != existing.UUID || !slices.Equal(row.Episodes, existing.Episodes) ||
					row.InvalidAt == nil || !row.InvalidAt.Equal(febTenth) ||
					row.ExpiredAt == nil || !row.ExpiredAt.Equal(janFifteenth) {
					t.Fatalf("persisted edge = %+v, want reconciled bounds and episodes on every row", row)
				}
			}
		})
	}
}

func TestAddEpisodeReconcilesReuseAndInvalidation(t *testing.T) {
	t.Parallel()
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	febTenth := time.Date(2026, 2, 10, 0, 0, 0, 0, time.UTC)
	now := time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)
	existingAttrs := models.Attributes{"role": "old", "tags": []string{"a"}}

	for _, tc := range []struct {
		name      string
		edgesJSON string
	}{
		{
			name: "reuse_then_invalidate",
			edgesJSON: `{"edges":[
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked her bicycle at Vondelpark","valid_at":"2026-01-01T00:00:00Z","episode_indices":[0]},
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked at Rijksmuseum","valid_at":"2026-02-10T00:00:00Z","episode_indices":[0]}]}`,
		},
		{
			name: "invalidate_then_reuse",
			edgesJSON: `{"edges":[
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked at Rijksmuseum","valid_at":"2026-02-10T00:00:00Z","episode_indices":[0]},
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked her bicycle at Vondelpark","valid_at":"2026-01-01T00:00:00Z","episode_indices":[0]}]}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newScriptedEnv(t)
			writes := captureEdgeWrites(env)
			sourceUUID, targetUUID := seedReconcileNodes(env)
			existing := models.EntityEdge{
				UUID:           "eeee0000-0000-4000-8000-00000000000e",
				GroupID:        testGroupID,
				SourceNodeUUID: sourceUUID,
				TargetNodeUUID: targetUUID,
				Name:           "PARKED_AT",
				Fact:           "Lin parked her bicycle at Vondelpark",
				Episodes:       []string{"aaaa0000-0000-4000-8000-00000000000a"},
				ValidAt:        &janFirst,
				Attributes:     existingAttrs,
				CreatedAt:      janFirst,
			}
			env.store.edges[existing.UUID] = existing
			env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
				{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
				{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
			env.llm.responses["ExtractedEdges"] = tc.edgesJSON
			env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`
			env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

			res, err := env.add()
			requireNoError(t, err)

			if len(res.Edges) != 2 {
				t.Fatalf("result edges = %d (%+v), want reuse identity plus the new edge", len(res.Edges), res.Edges)
			}
			if counts := edgeIdentityCounts(res.Edges); len(counts) != 2 {
				t.Fatalf("edge identities = %v, want unique result rows", counts)
			}
			var got models.EntityEdge
			found := false
			for _, edge := range res.Edges {
				if edge.UUID == existing.UUID {
					got = edge
					found = true
				}
			}
			if !found {
				t.Fatal("the stored edge is missing from the result")
			}
			if got.Fact != existing.Fact || got.Name != existing.Name ||
				got.SourceNodeUUID != sourceUUID || got.TargetNodeUUID != targetUUID ||
				!got.CreatedAt.Equal(existing.CreatedAt) {
				t.Fatalf("resolved base fields were replaced: %+v", got)
			}
			wantEmbedding := vectorFor(embedder.PrepareSingle(existing.Fact))
			if !slices.Equal(got.FactEmbedding, wantEmbedding) {
				t.Fatalf("fact embedding = %v, want the resolved fact embedding %v", got.FactEmbedding, wantEmbedding)
			}
			wantEpisodes := []string{"aaaa0000-0000-4000-8000-00000000000a", res.Episode.UUID}
			if !slices.Equal(got.Episodes, wantEpisodes) {
				t.Fatalf("episodes = %v, want stored episodes then the current episode %v", got.Episodes, wantEpisodes)
			}
			if !reflect.DeepEqual(got.Attributes, existingAttrs) {
				t.Fatalf("attributes = %v, want preserved %v", got.Attributes, existingAttrs)
			}
			if got.InvalidAt == nil || !got.InvalidAt.Equal(febTenth) {
				t.Fatalf("invalid_at = %v, want %v", got.InvalidAt, febTenth)
			}
			if got.ExpiredAt == nil || !got.ExpiredAt.Equal(now) {
				t.Fatalf("expired_at = %v, want invalidation expiry %v", got.ExpiredAt, now)
			}
			if len(res.Episode.EntityEdges) != 2 || len(edgeIdentityCountsFromUUIDs(res.Episode.EntityEdges)) != 2 {
				t.Fatalf("episode references = %v, want two unique identities", res.Episode.EntityEdges)
			}
			batches := writes.recorded()
			if len(batches) != 1 || len(batches[0]) != 2 || len(edgeIdentityCounts(batches[0])) != 2 {
				t.Fatalf("edge writes = %v, want one batch with two unique identities", batches)
			}
			stored := env.store.edges[existing.UUID]
			if !slices.Equal(stored.Episodes, wantEpisodes) ||
				stored.InvalidAt == nil || !stored.InvalidAt.Equal(febTenth) ||
				stored.Fact != existing.Fact || !reflect.DeepEqual(stored.Attributes, existingAttrs) {
				t.Fatalf("stored edge = %+v, want resolved provenance and bounds retained", stored)
			}
		})
	}
}

func edgeIdentityCountsFromUUIDs(uuids []string) map[string]int {
	counts := make(map[string]int, len(uuids))
	for _, uuid := range uuids {
		counts[uuid]++
	}
	return counts
}

func withReconcileEdgeTypes(c *Config) {
	c.EdgeTypes = map[string]string{
		"WORKS_AT": "Employment relation.",
	}
	c.CustomEdgeTypes = map[string][]models.FieldDescriptor{
		"WORKS_AT": {
			{Name: "role", Type: models.FieldString},
			{Name: "tools", Type: models.FieldStringArray},
			{Name: "since", Type: models.FieldString},
		},
	}
}

func TestAddEpisodeReconcilesResolvedAttributesWithoutStaleInvalidation(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(withReconcileEdgeTypes))
	writes := captureEdgeWrites(env)
	sourceUUID, targetUUID := seedReconcileNodes(env)
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	existing := models.EntityEdge{
		UUID:           "eeee0000-0000-4000-8000-00000000000e",
		GroupID:        testGroupID,
		SourceNodeUUID: sourceUUID,
		TargetNodeUUID: targetUUID,
		Name:           "WORKS_AT",
		Fact:           "Lin works at Vondelpark",
		Episodes:       []string{"aaaa0000-0000-4000-8000-00000000000a"},
		ValidAt:        &janFirst,
		Attributes:     models.Attributes{"role": "intern", "tools": []string{"Old"}},
		CreatedAt:      janFirst,
	}
	env.store.edges[existing.UUID] = existing
	env.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		if hasEndpointFilter {
			return []search.Candidate{{UUID: existing.UUID, Score: 0.9}}, nil
		}
		return nil, nil
	}
	// Vondelpark is the target node; replace its display name so the
	// custom relation keeps the same endpoints under a different label.
	target := env.queries.nameCandidates[normalizeNameExact("Vondelpark")][0]
	target.Name = "Acme Corp"
	env.queries.nameCandidates[normalizeNameExact("Acme Corp")] = []models.EntityNode{target}
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Acme Corp","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Acme Corp","relation_type":"WORKS_AT","fact":"Lin works for Acme Corp","valid_at":"2026-01-01T00:00:00Z","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Acme Corp","relation_type":"LEFT","fact":"Lin left Acme Corp","valid_at":"2026-02-10T00:00:00Z","episode_indices":[0]}]}`
	env.llm.respond = func(call llmCall) (string, bool) {
		switch call.Schema {
		case "EdgeDuplicate":
			if strings.Contains(call.User, "Lin works for Acme Corp") {
				return `{"duplicate_facts":[0],"contradicted_facts":[]}`, true
			}
			return `{"duplicate_facts":[],"contradicted_facts":[0]}`, true
		case "WORKS_AT":
			return `{"role":"engineer","tools":["Go","Python"]}`, true
		case "SummarizedEntities":
			return `{"summaries":[]}`, true
		}
		return "", false
	}
	env.llm.responses["WORKS_AT"] = `{"role":"engineer","tools":["Go","Python"]}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 2 || len(edgeIdentityCounts(res.Edges)) != 2 {
		t.Fatalf("result edges = %+v, want the resolved identity plus the new edge", res.Edges)
	}
	var got models.EntityEdge
	for _, edge := range res.Edges {
		if edge.UUID == existing.UUID {
			got = edge
		}
	}
	if got.UUID == "" {
		t.Fatal("resolved stored edge is missing from the result")
	}
	wantAttrs := models.Attributes{"role": "engineer", "tools": []string{"Go", "Python"}}
	if !reflect.DeepEqual(got.Attributes, wantAttrs) {
		t.Fatalf("resolved attributes = %v, want the updated resolved set %v", got.Attributes, wantAttrs)
	}
	if got.Fact != existing.Fact {
		t.Fatalf("resolved fact = %q, want stored fact %q", got.Fact, existing.Fact)
	}
	wantEpisodes := []string{"aaaa0000-0000-4000-8000-00000000000a", res.Episode.UUID}
	if !slices.Equal(got.Episodes, wantEpisodes) {
		t.Fatalf("resolved episodes = %v, want %v", got.Episodes, wantEpisodes)
	}
	if got.InvalidAt == nil || !got.InvalidAt.Equal(time.Date(2026, 2, 10, 0, 0, 0, 0, time.UTC)) {
		t.Fatalf("invalid_at = %v, want invalidation boundary", got.InvalidAt)
	}
	stored := env.store.edges[existing.UUID]
	if !reflect.DeepEqual(stored.Attributes, wantAttrs) || !slices.Equal(stored.Episodes, wantEpisodes) {
		t.Fatalf("stored edge = %+v, want resolved attributes and provenance retained", stored)
	}
	batches := writes.recorded()
	if len(batches) != 1 || len(batches[0]) != 2 || len(edgeIdentityCounts(batches[0])) != 2 {
		t.Fatalf("edge writes = %v, want one batch with two unique identities", batches)
	}
}

func TestAddEpisodeReconcilesResolvedAttributeOrder(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		withReconcileEdgeTypes(c)
		c.MaxCoroutines = 1
	}))
	writes := captureEdgeWrites(env)
	sourceUUID, targetUUID := seedReconcileNodes(env)
	target := env.queries.nameCandidates[normalizeNameExact("Vondelpark")][0]
	target.Name = "Acme Corp"
	env.queries.nameCandidates[normalizeNameExact("Acme Corp")] = []models.EntityNode{target}
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	existing := models.EntityEdge{
		UUID:           "eeee0000-0000-4000-8000-00000000000e",
		GroupID:        testGroupID,
		SourceNodeUUID: sourceUUID,
		TargetNodeUUID: targetUUID,
		Name:           "WORKS_AT",
		Fact:           "Lin works at Acme Corp",
		Episodes:       []string{"aaaa0000-0000-4000-8000-00000000000a"},
		ValidAt:        &janFirst,
		Attributes:     models.Attributes{"role": "intern", "tools": []string{"Base"}},
		CreatedAt:      janFirst,
	}
	env.store.edges[existing.UUID] = existing
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Acme Corp","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Acme Corp","relation_type":"WORKS_AT","fact":"Lin joined Acme Corp","valid_at":"2026-01-01T00:00:00Z","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Acme Corp","relation_type":"WORKS_AT","fact":"Lin promoted at Acme Corp","valid_at":"2026-01-01T00:00:00Z","episode_indices":[0]}]}`
	attrCalls := 0
	var attrMu sync.Mutex
	env.llm.respond = func(call llmCall) (string, bool) {
		switch call.Schema {
		case "EdgeDuplicate":
			return `{"duplicate_facts":[0],"contradicted_facts":[]}`, true
		case "WORKS_AT":
			attrMu.Lock()
			attrCalls++
			callIndex := attrCalls
			attrMu.Unlock()
			if callIndex == 1 {
				return `{"role":"engineer","tools":["Go"],"since":"2021"}`, true
			}
			return `{"role":"senior","tools":["Rust"],"since":"2022"}`, true
		case "SummarizedEntities":
			return `{"summaries":[]}`, true
		}
		return "", false
	}
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 1 || res.Edges[0].UUID != existing.UUID {
		t.Fatalf("result edges = %+v, want one canonical stored edge", res.Edges)
	}
	if !slices.Equal(res.Episode.EntityEdges, []string{existing.UUID}) {
		t.Fatalf("episode references = %v, want one canonical UUID", res.Episode.EntityEdges)
	}
	wantCanonicalAttrs := models.Attributes{"role": "senior", "tools": []string{"Rust"}, "since": "2022"}
	if !reflect.DeepEqual(res.Edges[0].Attributes, wantCanonicalAttrs) {
		t.Fatalf("canonical attributes = %v, want the last resolved delta %v", res.Edges[0].Attributes, wantCanonicalAttrs)
	}
	wantEpisodes := []string{"aaaa0000-0000-4000-8000-00000000000a", res.Episode.UUID}
	if !slices.Equal(res.Edges[0].Episodes, wantEpisodes) {
		t.Fatalf("canonical episodes = %v, want stored episode then the current episode once", res.Edges[0].Episodes)
	}
	batches := writes.recorded()
	if len(batches) != 1 || len(batches[0]) != 2 {
		t.Fatalf("edge writes = %v, want one batch preserving both resolved delta rows", batches)
	}
	wantRows := []models.Attributes{
		{"role": "engineer", "tools": []string{"Go"}, "since": "2021"},
		{"role": "senior", "tools": []string{"Rust"}, "since": "2022"},
	}
	for i, want := range wantRows {
		row := batches[0][i]
		if row.UUID != existing.UUID || !reflect.DeepEqual(row.Attributes, want) {
			t.Fatalf("write row %d = %+v, want attrs %v", i, row, want)
		}
		if !slices.Equal(row.Episodes, wantEpisodes) {
			t.Fatalf("write row %d episodes = %v, want %v", i, row.Episodes, wantEpisodes)
		}
	}
	persisted, err := applyEdgeWriteAttrs(existing.Attributes, batches[0])
	requireNoError(t, err)
	wantPersisted := models.Attributes{"role": "senior", "tools": []string{"Base", "Go", "Rust"}, "since": "2022"}
	if !reflect.DeepEqual(persisted, wantPersisted) {
		t.Fatalf("persisted attributes = %v, want additive result %v", persisted, wantPersisted)
	}
}

func TestAddEpisodeReconcilesResolvedAttributeConflictPreservedForStorage(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		withReconcileEdgeTypes(c)
		c.MaxCoroutines = 1
	}))
	writes := captureEdgeWrites(env)
	sourceUUID, targetUUID := seedReconcileNodes(env)
	target := env.queries.nameCandidates[normalizeNameExact("Vondelpark")][0]
	target.Name = "Acme Corp"
	env.queries.nameCandidates[normalizeNameExact("Acme Corp")] = []models.EntityNode{target}
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	existing := models.EntityEdge{
		UUID:           "eeee0000-0000-4000-8000-00000000000e",
		GroupID:        testGroupID,
		SourceNodeUUID: sourceUUID,
		TargetNodeUUID: targetUUID,
		Name:           "WORKS_AT",
		Fact:           "Lin works at Acme Corp",
		Episodes:       []string{"aaaa0000-0000-4000-8000-00000000000a"},
		ValidAt:        &janFirst,
		Attributes:     models.Attributes{"role": "intern"},
		CreatedAt:      janFirst,
	}
	env.store.edges[existing.UUID] = existing
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Acme Corp","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Acme Corp","relation_type":"WORKS_AT","fact":"Lin joined Acme Corp","valid_at":"2026-01-01T00:00:00Z","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Acme Corp","relation_type":"WORKS_AT","fact":"Lin promoted at Acme Corp","valid_at":"2026-01-01T00:00:00Z","episode_indices":[0]}]}`
	attrCalls := 0
	var attrMu sync.Mutex
	env.llm.respond = func(call llmCall) (string, bool) {
		switch call.Schema {
		case "EdgeDuplicate":
			return `{"duplicate_facts":[0],"contradicted_facts":[]}`, true
		case "WORKS_AT":
			attrMu.Lock()
			attrCalls++
			callIndex := attrCalls
			attrMu.Unlock()
			if callIndex == 1 {
				return `{"role":"engineer","extra":["a"]}`, true
			}
			return `{"role":"senior","extra":[1]}`, true
		case "SummarizedEntities":
			return `{"summaries":[]}`, true
		}
		return "", false
	}

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 1 || res.Edges[0].UUID != existing.UUID {
		t.Fatalf("result edges = %+v, want one canonical stored edge", res.Edges)
	}
	batches := writes.recorded()
	if len(batches) != 1 || len(batches[0]) != 2 {
		t.Fatalf("edge writes = %v, want both resolved deltas preserved for storage", batches)
	}
	_, mergeErr := applyEdgeWriteAttrs(existing.Attributes, batches[0])
	if mergeErr == nil || !strings.Contains(mergeErr.Error(), `"extra"`) {
		t.Fatalf("storage additive merge error = %v, want the conflicting attribute named", mergeErr)
	}
}

func TestReconcileEpisodeEdgesPreservesAttributeDeltas(t *testing.T) {
	t.Parallel()
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	febTenth := time.Date(2026, 2, 10, 0, 0, 0, 0, time.UTC)
	marFirst := time.Date(2026, 3, 1, 0, 0, 0, 0, time.UTC)
	now := time.Date(2026, 3, 2, 0, 0, 0, 0, time.UTC)
	base := models.EntityEdge{
		UUID:           "eeee0000-0000-4000-8000-00000000000e",
		GroupID:        testGroupID,
		SourceNodeUUID: "cccc0000-0000-4000-8000-00000000000c",
		TargetNodeUUID: "dddd0000-0000-4000-8000-00000000000d",
		Name:           "WORKS_AT",
		Fact:           "Lin works at Acme Corp",
		ValidAt:        &janFirst,
		CreatedAt:      janFirst,
	}
	resolvedFirst := base
	resolvedFirst.Attributes = models.Attributes{"tags": nil, "mode": "updated"}
	resolvedFirst.Episodes = []string{"ep-new"}
	resolvedSecond := base
	resolvedSecond.Attributes = models.Attributes{"tags": []string{"new"}}
	resolvedSecond.Episodes = []string{"ep-new"}

	staleInvalidated := base
	staleInvalidated.Attributes = models.Attributes{"role": "intern", "tags": []string{"old"}}
	staleInvalidated.Episodes = []string{"ep-old"}
	staleInvalidated.InvalidAt = &febTenth
	staleInvalidated.ExpiredAt = &now

	other := base
	other.UUID = "ffff0000-0000-4000-8000-00000000000f"
	other.Fact = "other fact"
	other.Attributes = models.Attributes{"role": "old"}
	invalidatedOnlyFirst := other
	invalidatedOnlyFirst.Episodes = []string{"ep-one"}
	invalidatedOnlyFirst.InvalidAt = &febTenth
	invalidatedOnlyFirst.ExpiredAt = &now
	invalidatedOnlySecond := other
	invalidatedOnlySecond.Episodes = []string{"ep-two"}
	invalidatedOnlySecond.InvalidAt = &marFirst
	laterExpiry := now.Add(time.Hour)
	invalidatedOnlySecond.ExpiredAt = &laterExpiry

	canonical, writes := reconcileEpisodeEdges(
		[]models.EntityEdge{resolvedFirst, resolvedSecond},
		[]models.EntityEdge{staleInvalidated, invalidatedOnlyFirst, invalidatedOnlySecond},
	)
	if len(canonical) != 2 || canonical[0].UUID != base.UUID || canonical[1].UUID != other.UUID {
		t.Fatalf("canonical = %+v, want first-seen identity order without duplicates", canonical)
	}
	got := canonical[0]
	wantEpisodes := []string{"ep-new", "ep-old"}
	if !slices.Equal(got.Episodes, wantEpisodes) || got.InvalidAt == nil || !got.InvalidAt.Equal(febTenth) ||
		got.ExpiredAt == nil || !got.ExpiredAt.Equal(now) {
		t.Fatalf("canonical metadata = %+v, want episodes %v and earliest bounds", got, wantEpisodes)
	}
	if !reflect.DeepEqual(got.Attributes, resolvedSecond.Attributes) {
		t.Fatalf("canonical attributes = %v, want last resolved payload %v", got.Attributes, resolvedSecond.Attributes)
	}
	if got := canonical[1]; !slices.Equal(got.Episodes, []string{"ep-one", "ep-two"}) ||
		got.InvalidAt == nil || !got.InvalidAt.Equal(febTenth) ||
		got.ExpiredAt == nil || !got.ExpiredAt.Equal(now) {
		t.Fatalf("invalidated-only canonical = %+v, want unioned episodes and earliest bounds", got)
	}

	if len(writes) != 4 {
		t.Fatalf("writes = %+v, want two resolved deltas plus both invalidated-only rows", writes)
	}
	wantAttrs := []models.Attributes{
		{"tags": nil, "mode": "updated"},
		{"tags": []string{"new"}},
		{"role": "old"},
		{"role": "old"},
	}
	for i, want := range wantAttrs {
		if !reflect.DeepEqual(writes[i].Attributes, want) {
			t.Fatalf("write row %d attributes = %v, want %v", i, writes[i].Attributes, want)
		}
	}
	if writes[0].UUID != base.UUID || writes[1].UUID != base.UUID ||
		writes[2].UUID != other.UUID || writes[3].UUID != other.UUID {
		t.Fatalf("write identities = %v, %v, %v, %v, want staged resolved rows then invalidated-only rows",
			writes[0].UUID, writes[1].UUID, writes[2].UUID, writes[3].UUID)
	}
	canonicalByUUID := make(map[string]models.EntityEdge, len(canonical))
	for _, edge := range canonical {
		canonicalByUUID[edge.UUID] = edge
	}
	for _, row := range writes {
		meta := canonicalByUUID[row.UUID]
		if !slices.Equal(row.Episodes, meta.Episodes) || row.InvalidAt == nil || !row.InvalidAt.Equal(*meta.InvalidAt) ||
			row.ExpiredAt == nil || !row.ExpiredAt.Equal(*meta.ExpiredAt) {
			t.Fatalf("write row lost canonical metadata: row=%+v canonical=%+v", row, meta)
		}
	}

	stored := models.Attributes{"tags": []string{"old"}, "role": "intern"}
	persisted, err := applyEdgeWriteAttrs(stored, writes[:2])
	requireNoError(t, err)
	wantPersisted := models.Attributes{"tags": []string{"new"}, "mode": "updated", "role": "intern"}
	if !reflect.DeepEqual(persisted, wantPersisted) {
		t.Fatalf("persisted attributes = %v, want nil/scalar then array sequence %v", persisted, wantPersisted)
	}

	t.Run("invalidated_only_differing_payload_uses_last_and_earliest_cutoff", func(t *testing.T) {
		first := base
		first.Fact = "first payload"
		first.Attributes = models.Attributes{"role": "first"}
		first.Episodes = []string{"ep-first"}
		first.InvalidAt = &marFirst
		first.ExpiredAt = &laterExpiry
		second := base
		second.Fact = "second payload"
		second.Attributes = models.Attributes{"role": "second"}
		second.Episodes = []string{"ep-second"}
		second.InvalidAt = &febTenth
		second.ExpiredAt = &now

		gotCanonical, gotWrites := reconcileEpisodeEdges(nil, []models.EntityEdge{first, second})
		if len(gotCanonical) != 1 {
			t.Fatalf("canonical = %+v, want one identity", gotCanonical)
		}
		gotEdge := gotCanonical[0]
		if gotEdge.Fact != "second payload" || !reflect.DeepEqual(gotEdge.Attributes, models.Attributes{"role": "second"}) {
			t.Fatalf("canonical payload = %+v, want last invalidated payload", gotEdge)
		}
		if !slices.Equal(gotEdge.Episodes, []string{"ep-first", "ep-second"}) ||
			gotEdge.InvalidAt == nil || !gotEdge.InvalidAt.Equal(febTenth) ||
			gotEdge.ExpiredAt == nil || !gotEdge.ExpiredAt.Equal(now) {
			t.Fatalf("canonical metadata = %+v, want union episodes and earliest bounds", gotEdge)
		}
		if len(gotWrites) != 2 || gotWrites[0].Fact != "first payload" || gotWrites[1].Fact != "second payload" {
			t.Fatalf("writes = %+v, want original invalidated-only rows in order", gotWrites)
		}
		for _, row := range gotWrites {
			if !slices.Equal(row.Episodes, gotEdge.Episodes) ||
				row.InvalidAt == nil || !row.InvalidAt.Equal(febTenth) ||
				row.ExpiredAt == nil || !row.ExpiredAt.Equal(now) {
				t.Fatalf("write row = %+v, want canonical metadata", row)
			}
		}
	})
}
