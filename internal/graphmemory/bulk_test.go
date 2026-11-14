package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"go.uber.org/zap/zapcore"
)

// Bulk scenario tests over the scripted environment: one combined
// extraction per episode, in-batch dedupe, persistence points and saga
// chaining, all without a live backend.

// bulkCombinedSimple extracts two nodes joined by one fact.
const bulkCombinedSimple = `{"extracted_entities":[
	{"name":"Lin Zhao","entity_type_id":0},
	{"name":"Vondelpark","entity_type_id":0}],
	"edges":[
	{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]}]}`

// bulkInputs builds reference times one day apart in input order.
func bulkInputs(contents ...string) []BulkEpisodeInput {
	inputs := make([]BulkEpisodeInput, len(contents))
	for i, content := range contents {
		reference := time.Date(2026, 1, 15+i, 10, 0, 0, 0, time.UTC)
		inputs[i] = BulkEpisodeInput{
			Name:              fmt.Sprintf("episode-%d", i),
			Content:           content,
			Source:            models.SourceMessage,
			SourceDescription: "fixture conversation",
			ReferenceTime:     &reference,
		}
	}
	return inputs
}

// bulkTimestamps builds a batch timestamp response with n rows so every
// fact of a group gets one.
func bulkTimestamps(n int) string {
	rows := make([]string, n)
	for i := range n {
		rows[i] = `{"valid_at":"2026-01-15T10:00:00Z","invalid_at":""}`
	}
	return fmt.Sprintf(`{"timestamps":[%s]}`, strings.Join(rows, ","))
}

// storedEpisodes lists the recorded episodes sorted by UUID.
func storedEpisodes(r *recordingStores) []models.EpisodicNode {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]models.EpisodicNode, 0, len(r.episodes))
	for _, episode := range r.episodes {
		out = append(out, episode)
	}
	slices.SortFunc(out, func(a, b models.EpisodicNode) int {
		return strings.Compare(a.UUID, b.UUID)
	})
	return out
}

// storedEntityByName maps recorded entity names to their nodes.
func storedEntityByName(r *recordingStores) map[string]models.EntityNode {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make(map[string]models.EntityNode, len(r.entities))
	for _, node := range r.entities {
		out[node.Name] = node
	}
	return out
}

// bulkEmbedder adds three scenario knobs to the fake embedder: a short
// count (cardinality mismatch), a wrong width (dimension mismatch) and a
// non-finite value, each keyed on the batched text.
type bulkEmbedder struct {
	*fakeEmbedder
	shortFor    func(text string) bool
	badWidthFor func(text string) bool
	nanFor      func(text string) bool
}

func (b *bulkEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if b.shortFor != nil {
		for _, text := range texts {
			if b.shortFor(text) {
				if len(texts) == 0 {
					return nil, nil
				}
				return make([][]float32, len(texts)-1), nil
			}
		}
	}
	vectors, err := b.fakeEmbedder.EmbedBatch(ctx, texts)
	if err != nil {
		return nil, err
	}
	if b.badWidthFor != nil {
		for i, text := range texts {
			if b.badWidthFor(text) {
				vectors[i] = []float32{0.5, 0.5, 0.5}
			}
		}
	}
	if b.nanFor != nil {
		for i, text := range texts {
			if b.nanFor(text) {
				vectors[i] = []float32{float32(math.NaN()), 0, 0, 0}
			}
		}
	}
	return vectors, nil
}

// withBulkEmbedder swaps the env's embedder for the instrumented one.
func withBulkEmbedder(mutate func(*bulkEmbedder)) envOption {
	return func(env *scriptedEnv) {
		fake, ok := env.emb.(*fakeEmbedder)
		if !ok {
			env.t.Fatal("withBulkEmbedder requires the plain fake embedder")
		}
		embedded := &bulkEmbedder{fakeEmbedder: fake}
		mutate(embedded)
		env.emb = embedded
		env.rebuild(*env.baseConfig())
	}
}

// bulkEntityStore wraps the entity repository with a save hook.
type bulkEntityStore struct {
	storeEntities
	onSave func([]models.EntityNode) error
}

func (s bulkEntityStore) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	if s.onSave != nil {
		if err := s.onSave(nodes); err != nil {
			return err
		}
	}
	return s.storeEntities.SaveBatch(ctx, nodes)
}

func requireValidationError(t *testing.T, err error) *grapherr.Error {
	t.Helper()
	if err == nil {
		t.Fatal("expected a validation failure, got nil")
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindValidation {
		t.Fatalf("error = %v, want a Validation-kind failure", err)
	}
	return ge
}

// namedNode returns the result node with a name.
func namedNode(nodes []models.EntityNode, name string) (models.EntityNode, bool) {
	for _, node := range nodes {
		if node.Name == name {
			return node, true
		}
	}
	return models.EntityNode{}, false
}

func TestBulkEmptyInputs(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	res, err := env.g.BulkAddEpisodes(t.Context(), nil, nil)
	requireNoError(t, err)
	if res == nil || len(res.Episodes) != 0 || len(res.Nodes) != 0 || len(res.Edges) != 0 {
		t.Fatalf("empty bulk returned %+v, want an empty result", res)
	}
	if calls := env.llm.callList(); len(calls) != 0 {
		t.Fatalf("empty bulk reached the LLM: %v", calls)
	}
	if order := env.store.writeOrder(); len(order) != 0 {
		t.Fatalf("empty bulk wrote %v, want nothing", order)
	}
}

func TestBulkCombinedExtractionPerEpisode(t *testing.T) {
	t.Parallel()

	t.Run("one_default_tier_call_per_episode", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first content", "second content"))
		requireNoError(t, err)
		var combined int
		for _, call := range env.llm.callList() {
			if call.Schema == "CombinedExtraction" {
				combined++
				if call.Tier != llm.TierDefault {
					t.Fatalf("combined extraction served by tier %d, want the default tier", call.Tier)
				}
			}
		}
		if combined != 2 {
			t.Fatalf("combined extraction calls = %d, want one per episode", combined)
		}
		if len(res.Episodes) != 2 {
			t.Fatalf("episodes = %d, want 2", len(res.Episodes))
		}
	})

	t.Run("orphans_drop_and_dangling_endpoints_materialize", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
			{"name":"Lin Zhao","entity_type_id":0},
			{"name":"Vondelpark","entity_type_id":0},
			{"name":"Lonely Orphan","entity_type_id":0}],
			"edges":[
			{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]},
			{"source_entity_name":"Lin Zhao","target_entity_name":"Ghost Node","relation_type":"SAW","fact":"Lin Zhao saw the Ghost Node","episode_indices":[0]}]}`
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(2)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("only content"))
		requireNoError(t, err)
		if len(res.Nodes) != 3 {
			t.Fatalf("nodes = %d (%v), want the three edge-connected names only", len(res.Nodes), res.Nodes)
		}
		if _, ok := namedNode(res.Nodes, "Lonely Orphan"); ok {
			t.Fatal("an orphan node with no connecting edge must drop")
		}
		ghost, ok := namedNode(res.Nodes, "Ghost Node")
		if !ok {
			t.Fatal("a dangling edge endpoint must materialize as a node")
		}
		var ghostEdge int
		for _, edge := range res.Edges {
			if edge.TargetNodeUUID == ghost.UUID {
				ghostEdge++
			}
		}
		if ghostEdge != 1 {
			t.Fatalf("ghost endpoint referenced by %d edges, want the saw fact", ghostEdge)
		}
	})
}

func TestBulkContextWindow3(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
	requireNoError(t, err)
	calls := env.queries.priorCallLog()
	if len(calls) != 2 {
		t.Fatalf("context queries = %d, want one per episode", len(calls))
	}
	for i, call := range calls {
		if call.Limit != 3 {
			t.Fatalf("context query %d window = %d, want the bulk window of 3", i, call.Limit)
		}
		if call.Source != models.SourceMessage {
			t.Fatalf("context query %d source = %q, want the episode source", i, call.Source)
		}
	}
}

func TestBulkDirectedNodeDedupMap(t *testing.T) {
	t.Parallel()

	t.Run("directed_map_resolves_chains_and_leaves_unknowns", func(t *testing.T) {
		t.Parallel()
		directed := buildDirectedUUIDMap([][2]string{
			{"uuid-a", "uuid-b"},
			{"uuid-b", "uuid-c"},
		})
		for _, uuid := range []string{"uuid-a", "uuid-b"} {
			if got := directed.resolve(uuid); got != "uuid-c" {
				t.Fatalf("resolve(%s) = %s, want the chain target uuid-c", uuid, got)
			}
		}
		if got := directed.resolve("uuid-c"); got != "uuid-c" {
			t.Fatalf("resolve(canonical) = %s, want itself", got)
		}
		if got := directed.resolve("uuid-unknown"); got != "uuid-unknown" {
			t.Fatalf("resolve(unknown) = %s, want itself", got)
		}
	})

	t.Run("lexicographic_compression_picks_smallest", func(t *testing.T) {
		t.Parallel()
		compressed := compressUUIDMap([][2]string{
			{"uuid-b", "uuid-a"},
			{"uuid-c", "uuid-a"},
		})
		for _, uuid := range []string{"uuid-a", "uuid-b", "uuid-c"} {
			if got := compressed[uuid]; got != "uuid-a" {
				t.Fatalf("compressed[%s] = %s, want the lexicographically smallest uuid-a", uuid, got)
			}
		}
	})

	t.Run("same_name_across_episodes_collapses", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
		requireNoError(t, err)
		lin, ok := namedNode(res.Nodes, "Lin Zhao")
		if !ok {
			t.Fatal("Lin Zhao missing from the result")
		}
		if len(res.Nodes) != 2 {
			t.Fatalf("nodes = %d, want the two deduped entities", len(res.Nodes))
		}
		var linEdges int
		for _, edge := range res.Edges {
			if edge.SourceNodeUUID != lin.UUID {
				t.Fatalf("edge source %s does not point at the canonical Lin Zhao %s", edge.SourceNodeUUID, lin.UUID)
			}
			linEdges++
		}
		if linEdges != 2 {
			t.Fatalf("edges = %d, want one surviving extraction per episode", linEdges)
		}
	})
}

func TestBulkEdgeDedupWordOverlap(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	const parkedShort = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0},
		{"name":"Vondelpark","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]}]}`
	const parkedLong = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0},
		{"name":"Vondelpark","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at the Vondelpark entrance","episode_indices":[0]}]}`
	const museum = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0},
		{"name":"Rijksmuseum","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Rijksmuseum","relation_type":"VISITED","fact":"Lin Zhao visited the Rijksmuseum","episode_indices":[0]}]}`
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "CombinedExtraction" {
			return "", false
		}
		switch {
		case strings.Contains(call.User, "gamma episode"):
			return parkedLong, true
		case strings.Contains(call.User, "alpha episode"):
			return parkedShort, true
		default:
			return museum, true
		}
	}
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	inputs := bulkInputs(
		"alpha episode: Lin Zhao went out.",
		"beta episode: Lin Zhao went out.",
		"gamma episode: Lin Zhao went out.",
	)
	res, err := env.g.BulkAddEpisodes(t.Context(), nil, inputs)
	requireNoError(t, err)

	var duplicateCalls int
	for _, call := range env.llm.callList() {
		if call.Schema == "EdgeDuplicate" {
			duplicateCalls++
			if call.Tier != llm.TierSmall {
				t.Fatalf("edge dedupe served by tier %d, want the small tier", call.Tier)
			}
		}
	}
	if duplicateCalls != 2 {
		t.Fatalf("edge dedupe calls = %d, want one per non-adjacent parked pair direction", duplicateCalls)
	}

	var parked []models.EntityEdge
	var museumEdges int
	for _, edge := range res.Edges {
		if strings.Contains(edge.Fact, "parked") {
			parked = append(parked, edge)
		} else {
			museumEdges++
		}
	}
	if len(parked) != 1 || museumEdges != 1 {
		t.Fatalf("edges = %d parked / %d museum, want the parked pair merged into one", len(parked), museumEdges)
	}
	if !slices.Contains(parked[0].Episodes, res.Episodes[0].UUID) ||
		!slices.Contains(parked[0].Episodes, res.Episodes[2].UUID) {
		t.Fatalf("merged parked edge episodes = %v, want both non-adjacent episodes", parked[0].Episodes)
	}
}

func TestBulkEdgeDedupCosineThreshold06(t *testing.T) {
	t.Parallel()
	const factA = "alpha beta gamma"
	const factB = "delta epsilon zeta"
	base := models.EntityEdge{
		UUID: "edge-a", SourceNodeUUID: "node-s", TargetNodeUUID: "node-t",
		Fact: factA, FactEmbedding: []float32{3, 4},
	}
	samePair := func(fact string, embedding []float32) models.EntityEdge {
		return models.EntityEdge{
			UUID: "edge-other", SourceNodeUUID: "node-s", TargetNodeUUID: "node-t", Fact: fact, FactEmbedding: embedding,
		}
	}

	// cos([3,4],[1,0]) = 3/5 = 0.6 exactly: the boundary deduplicates.
	if got := cosineSimilarity([]float32{3, 4}, []float32{1, 0}); got != 0.6 {
		t.Fatalf("boundary cosine = %v, want exactly 0.6", got)
	}
	if candidates := edgeDedupCandidates(base, []models.EntityEdge{samePair(factB, []float32{1, 0})}); len(candidates) != 1 {
		t.Fatalf("cosine exactly 0.6 must qualify the pair, got %d candidates", len(candidates))
	}
	// Just below the boundary: the vector's direction sits about 0.55
	// away from the base direction.
	if candidates := edgeDedupCandidates(base, []models.EntityEdge{samePair(factB, []float32{0.99, -0.055})}); len(candidates) != 0 {
		t.Fatalf("cosine just below 0.6 must not qualify the pair, got %d candidates", len(candidates))
	}
	// Missing embeddings compare as zero.
	if candidates := edgeDedupCandidates(base, []models.EntityEdge{samePair(factB, nil)}); len(candidates) != 0 {
		t.Fatal("a missing embedding must not qualify the pair")
	}
	// Endpoint mismatch disqualifies regardless of similarity.
	mismatched := samePair(factB, []float32{1, 0})
	mismatched.TargetNodeUUID = "node-u"
	if candidates := edgeDedupCandidates(base, []models.EntityEdge{mismatched}); len(candidates) != 0 {
		t.Fatal("mismatched endpoints must not qualify the pair")
	}
}

func TestBulkEdgeDedupThresholdBindsCosineOnly(t *testing.T) {
	t.Parallel()

	t.Run("unit_shared_word_qualifies_at_zero_cosine", func(t *testing.T) {
		t.Parallel()
		base := models.EntityEdge{
			UUID: "edge-a", SourceNodeUUID: "node-s", TargetNodeUUID: "node-t",
			Fact: "the shared token appears here", FactEmbedding: []float32{1, 0},
		}
		other := models.EntityEdge{
			UUID: "edge-b", SourceNodeUUID: "node-s", TargetNodeUUID: "node-t",
			Fact: "the shared token disappears there", FactEmbedding: []float32{0, 1},
		}
		if got := cosineSimilarity(base.FactEmbedding, other.FactEmbedding); got != 0 {
			t.Fatalf("precondition: orthogonal vectors cosine = %v, want 0", got)
		}
		if candidates := edgeDedupCandidates(base, []models.EntityEdge{other}); len(candidates) != 1 {
			t.Fatal("a shared word must qualify the pair at any similarity")
		}
	})

	t.Run("integration_low_cosine_overlap_still_dedups", func(t *testing.T) {
		t.Parallel()
		const factDepart = "Falcon nests above the old windmill"
		const factReturn = "Falcon winters beside the quiet lagoon"
		if got := cosineSimilarity(vectorFor(factDepart), vectorFor(factReturn)); got >= 0.6 {
			t.Fatalf("fixture drift: the scripted facts embed at cosine %v, want below the 0.6 threshold", got)
		}
		env := newScriptedEnv(t)
		respondWith := func(fact string) string {
			return fmt.Sprintf(`{"extracted_entities":[
				{"name":"Lin Zhao","entity_type_id":0},
				{"name":"Vondelpark","entity_type_id":0}],
				"edges":[
				{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"RIDES","fact":%q,"episode_indices":[0]}]}`, fact)
		}
		env.llm.respond = func(call llmCall) (string, bool) {
			if call.Schema != "CombinedExtraction" {
				return "", false
			}
			if strings.Contains(call.User, "departure brief") {
				return respondWith(factDepart), true
			}
			return respondWith(factReturn), true
		}
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs(
			"departure brief: the ferry leaves.",
			"return brief: the ferry comes back.",
		))
		requireNoError(t, err)
		var ridings int
		for _, edge := range res.Edges {
			if strings.Contains(edge.Fact, "Falcon") {
				ridings++
			}
		}
		if ridings != 1 {
			t.Fatalf("Falcon facts = %d, want the overlapping pair merged into one", ridings)
		}
		if len(env.llm.schemaOrder()) == 0 || !slices.Contains(env.llm.schemaOrder(), "EdgeDuplicate") {
			t.Fatal("the overlap pair must reach the LLM resolution stage")
		}
	})
}

func TestBulkEdgeDedupLLMResolutionStage(t *testing.T) {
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
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`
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
	if parked != 1 || visited != 1 {
		t.Fatalf("edges = %d parked / %d visited, want the pair merged and the museum fact kept", parked, visited)
	}
	if !slices.Contains(res.Edges[0].Episodes, res.Episodes[0].UUID) && !slices.Contains(res.Edges[1].Episodes, res.Episodes[0].UUID) {
		t.Fatal("merged provenance must include the first episode")
	}
}

func TestBulkResolveEdgePointersCollapseDrop(t *testing.T) {
	t.Parallel()

	t.Run("unit_collapse_rule", func(t *testing.T) {
		t.Parallel()
		edges := []models.EntityEdge{
			{UUID: "e1", SourceNodeUUID: "uuid-b", TargetNodeUUID: "uuid-c", Fact: "survives remapped"},
			{UUID: "e2", SourceNodeUUID: "uuid-b", TargetNodeUUID: "uuid-a", Fact: "distinct endpoints collapse"},
			{UUID: "e3", SourceNodeUUID: "uuid-a", TargetNodeUUID: "uuid-a", Fact: "extracted self loop"},
		}
		surviving := resolveEdgePointers(edges, map[string]string{"uuid-b": "uuid-a"})
		if len(surviving) != 2 {
			t.Fatalf("surviving = %d, want the remapped edge and the extracted self loop", len(surviving))
		}
		if surviving[0].UUID != "e1" || surviving[0].SourceNodeUUID != "uuid-a" {
			t.Fatalf("first survivor = %+v, want e1 remapped onto uuid-a", surviving[0])
		}
		if surviving[1].UUID != "e3" {
			t.Fatalf("second survivor = %s, want the extracted self loop kept", surviving[1].UUID)
		}
		mentions := []models.MentionsEdge{
			{UUID: "m1", SourceNodeUUID: "ep-1", TargetNodeUUID: "uuid-b"},
			{UUID: "m2", SourceNodeUUID: "ep-1", TargetNodeUUID: "uuid-a"},
		}
		remapped := mentionsResolveEdgePointers(mentions, map[string]string{"uuid-b": "uuid-a"})
		if len(remapped) != 2 || remapped[0].TargetNodeUUID != "uuid-a" {
			t.Fatalf("mentions remap = %+v, want both targets on uuid-a", remapped)
		}
	})

	t.Run("batch_site_drop", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		storeLin := models.EntityNode{
			UUID: "cccc0000-0000-4000-8000-00000000000c", GroupID: testGroupID,
			Name: "Lin Zhao", Labels: []string{"Entity"},
			CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		}
		env.queries.nameCandidates[normalizeNameExact("Lin Zhao")] = []models.EntityNode{storeLin}
		// The alias has no exact-name candidate; the semantic candidates
		// surface the store node and the dedupe prompt maps it there.
		env.queries.similarity = func([]float32) []models.EntityNode {
			return []models.EntityNode{storeLin}
		}
		env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
			{"name":"Lin Zhao","entity_type_id":0},
			{"name":"Lin Z.","entity_type_id":0}],
			"edges":[
			{"source_entity_name":"Lin Zhao","target_entity_name":"Lin Z.","relation_type":"KNOWS","fact":"Lin Zhao knows Lin Z.","episode_indices":[0]},
			{"source_entity_name":"Lin Zhao","target_entity_name":"Lin Zhao","relation_type":"RIDES","fact":"Lin Zhao rides a bicycle","episode_indices":[0]}]}`
		env.llm.responses["NodeResolutions"] = `{"entity_resolutions":[
			{"id":0,"name":"Lin Z.","duplicate_candidate_id":0}]}`
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(2)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

		res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("one episode"))
		requireNoError(t, err)
		if len(res.Edges) != 1 || res.Edges[0].Fact != "Lin Zhao rides a bicycle" {
			t.Fatalf("edges = %+v, want only the extracted self loop; the alias edge must drop at the batch site", res.Edges)
		}
		if len(res.Nodes) != 1 || res.Nodes[0].UUID != storeLin.UUID {
			t.Fatalf("nodes = %+v, want the single store node", res.Nodes)
		}
	})

	t.Run("store_resolution_site_drop_and_mentions_remap", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		storePark := models.EntityNode{
			UUID: "dddd0000-0000-4000-8000-00000000000d", GroupID: testGroupID,
			Name: "Vondelpark", Labels: []string{"Entity"},
			CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		}
		storeMuseum := models.EntityNode{
			UUID: "eeee0000-0000-4000-8000-00000000000e", GroupID: testGroupID,
			Name: "Rijksmuseum", Labels: []string{"Entity"},
			CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		}
		env.queries.nameCandidates[normalizeNameExact("Rijksmuseum")] = []models.EntityNode{storeMuseum}
		// The semantic candidates stay empty during the batch node pass
		// (calls 1-3) and surface the park only during store resolution
		// (calls 4 onward), so the park alias pair collapses at the
		// store-resolution site, not earlier.
		var similarityCalls atomic.Int64
		env.queries.similarity = func([]float32) []models.EntityNode {
			if n := similarityCalls.Add(1); n > 3 {
				return []models.EntityNode{storePark}
			}
			return nil
		}
		env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
			{"name":"Vondelpark","entity_type_id":0},
			{"name":"Vondelpark Amsterdam","entity_type_id":0},
			{"name":"Rijksmuseum","entity_type_id":0}],
			"edges":[
			{"source_entity_name":"Vondelpark","target_entity_name":"Vondelpark Amsterdam","relation_type":"BORDERS","fact":"Vondelpark borders Vondelpark Amsterdam","episode_indices":[0]},
			{"source_entity_name":"Rijksmuseum","target_entity_name":"Rijksmuseum","relation_type":"HOSTS","fact":"Rijksmuseum hosts night tours","episode_indices":[0]}]}`
		env.llm.responses["NodeResolutions"] = `{"entity_resolutions":[
			{"id":0,"name":"Vondelpark","duplicate_candidate_id":0},
			{"id":1,"name":"Vondelpark Amsterdam","duplicate_candidate_id":0}]}`
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(2)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

		res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("one episode"))
		requireNoError(t, err)
		if len(res.Edges) != 1 || res.Edges[0].Fact != "Rijksmuseum hosts night tours" {
			t.Fatalf("edges = %+v, want only the self loop; the alias border edge must drop at the store-resolution site", res.Edges)
		}
		uuids := make(map[string]int)
		for _, node := range res.Nodes {
			uuids[node.UUID]++
		}
		if len(uuids) != 2 || uuids[storePark.UUID] == 0 || uuids[storeMuseum.UUID] == 0 {
			t.Fatalf("resolved node uuids = %v, want the park and museum store nodes", uuids)
		}
		for _, mention := range res.EpisodicEdges {
			if mention.TargetNodeUUID != storePark.UUID && mention.TargetNodeUUID != storeMuseum.UUID {
				t.Fatalf("mention target %s was not remapped onto a store node", mention.TargetNodeUUID)
			}
		}
		if similarityCalls.Load() != 6 {
			t.Fatalf("similarity queries = %d, want three per resolution pass", similarityCalls.Load())
		}
	})
}

func TestBulkSagaChainAndWatermarks(t *testing.T) {
	t.Parallel()

	// Input order deliberately shuffles the reference times.
	reference := func(day int) *time.Time {
		at := time.Date(2026, 1, day, 9, 0, 0, 0, time.UTC)
		return &at
	}
	inputs := []BulkEpisodeInput{
		{Name: "episode-mid", Content: "mid", Source: models.SourceMessage, ReferenceTime: reference(20)},
		{Name: "episode-first", Content: "first", Source: models.SourceMessage, ReferenceTime: reference(10)},
		{Name: "episode-last", Content: "last", Source: models.SourceMessage, ReferenceTime: reference(30)},
	}

	t.Run("chain_over_sorted_episodes", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withConfig(func(c *Config) {
			c.Saga = &SagaInput{Name: "amsterdam-trip"}
		}))
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		res, err := env.g.BulkAddEpisodes(t.Context(), nil, inputs)
		requireNoError(t, err)

		byTime := make(map[int]string)
		for _, episode := range res.Episodes {
			byTime[episode.ValidAt.Day()] = episode.UUID
		}
		saga, ok := env.store.saga("amsterdam-trip")
		if !ok {
			t.Fatal("saga node not created")
		}
		if !saga.CreatedAt.Equal(time.Date(2026, 1, 10, 9, 0, 0, 0, time.UTC)) {
			t.Fatalf("saga created_at = %v, want the earliest reference time in the batch", saga.CreatedAt)
		}
		if saga.FirstEpisodeUUID != byTime[10] || saga.LastEpisodeUUID != byTime[30] {
			t.Fatalf("watermarks = %s/%s, want %s/%s", saga.FirstEpisodeUUID, saga.LastEpisodeUUID, byTime[10], byTime[30])
		}
		if len(env.store.hasEdges) != 3 {
			t.Fatalf("HAS_EPISODE writes = %d, want one per episode", len(env.store.hasEdges))
		}
		if len(env.store.nextEdges) != 2 {
			t.Fatalf("NEXT_EPISODE writes = %d, want one per chain link", len(env.store.nextEdges))
		}
		if env.store.nextEdges[0].SourceNodeUUID != byTime[10] || env.store.nextEdges[0].TargetNodeUUID != byTime[20] {
			t.Fatalf("first chain link = %s -> %s, want the sorted order", env.store.nextEdges[0].SourceNodeUUID, env.store.nextEdges[0].TargetNodeUUID)
		}
		if env.store.nextEdges[1].SourceNodeUUID != byTime[20] || env.store.nextEdges[1].TargetNodeUUID != byTime[30] {
			t.Fatalf("second chain link = %s -> %s, want the sorted order", env.store.nextEdges[1].SourceNodeUUID, env.store.nextEdges[1].TargetNodeUUID)
		}
		if env.store.sagaCount() != 1 {
			t.Fatalf("saga count = %d, want the single get-or-created saga", env.store.sagaCount())
		}
	})

	t.Run("pinned_previous_extends_the_chain", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withConfig(func(c *Config) {
			c.Saga = &SagaInput{Name: "amsterdam-trip", PreviousEpisodeUUID: "prior-episode"}
		}))
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		_, err := env.g.BulkAddEpisodes(t.Context(), nil, inputs)
		requireNoError(t, err)
		if len(env.store.nextEdges) != 3 || env.store.nextEdges[0].SourceNodeUUID != "prior-episode" {
			t.Fatalf("NEXT_EPISODE chain = %+v, want the pinned predecessor first", env.store.nextEdges)
		}
	})
}

func TestBulkPersistencePoint1EpisodesFirst(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	env.llm.before = func(call llmCall, _ int) {
		env.store.record(fmt.Sprintf("llm:%s", call.Schema))
	}
	_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
	requireNoError(t, err)
	order := env.store.writeOrder()
	if len(order) == 0 || order[0] != "episode" {
		t.Fatalf("write order = %v, want the episode batch first", order)
	}
	firstLLM := slices.IndexFunc(order, func(kind string) bool {
		return strings.HasPrefix(kind, "llm:")
	})
	if firstLLM < 0 {
		t.Fatal("extraction never ran")
	}
	if firstLLM != 1 {
		t.Fatalf("write order = %v, want exactly the episode batch before the first LLM call", order)
	}
	if !strings.HasPrefix(order[firstLLM], "llm:CombinedExtraction") {
		t.Fatalf("first LLM call = %s, want the combined extraction", order[firstLLM])
	}
}

func TestBulkMidFailureLeavesEpisodesPersisted(t *testing.T) {
	t.Parallel()

	t.Run("extraction_failure", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		env.llm.fail = func(call llmCall, _ int) error {
			if call.Schema == "CombinedExtraction" {
				return errors.New("extraction model unavailable")
			}
			return nil
		}
		_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
		if err == nil {
			t.Fatal("expected the extraction failure to fail the bulk")
		}
		stored := storedEpisodes(env.store)
		if len(stored) != 2 {
			t.Fatalf("persisted episodes = %d, want both from persistence point 1", len(stored))
		}

		// Re-run with the persisted UUIDs pinned: the same bulk
		// get-or-updates instead of duplicating.
		env.llm.fail = nil
		retried := make([]BulkEpisodeInput, len(stored))
		for i, episode := range stored {
			pinned := episode.UUID
			retried[i] = BulkEpisodeInput{
				EpisodeUUID:       &pinned,
				Name:              fmt.Sprintf("caller-renamed-%d", i),
				Content:           "caller content",
				Source:            models.SourceMessage,
				SourceDescription: "fixture conversation",
				ReferenceTime:     &episode.ValidAt,
			}
		}
		res, err := env.g.BulkAddEpisodes(t.Context(), nil, retried)
		requireNoError(t, err)
		if final := storedEpisodes(env.store); len(final) != 2 {
			t.Fatalf("episodes after re-run = %d, want the same two, no duplicates", len(final))
		}
		for i, episode := range res.Episodes {
			if episode.UUID != stored[i].UUID {
				t.Fatalf("re-run episode %d uuid = %s, want the pinned %s", i, episode.UUID, stored[i].UUID)
			}
			if episode.Name == retried[i].Name {
				t.Fatalf("re-run adopted the caller name %q; the stored episode wins", episode.Name)
			}
		}
	})

	t.Run("final_write_failure", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		base := env.g.bindScope
		env.wrapOps(func(bundle scopedStorage) scopedStorage {
			bundle.entities = bulkEntityStore{storeEntities: bundle.entities, onSave: func([]models.EntityNode) error {
				return errors.New("entity write rejected: store read-only")
			}}
			return bundle
		})
		_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
		if err == nil || !strings.Contains(err.Error(), "read-only") {
			t.Fatalf("error = %v, want the final-write failure surfaced", err)
		}
		stored := storedEpisodes(env.store)
		if len(stored) != 2 {
			t.Fatalf("persisted episodes = %d, want both from persistence point 1", len(stored))
		}
		if entities := storedEntityByName(env.store); len(entities) != 0 {
			t.Fatalf("partial entity writes = %v, want none before the failing statement", entities)
		}

		env.g.bindScope = base
		retried := make([]BulkEpisodeInput, len(stored))
		for i, episode := range stored {
			pinned := episode.UUID
			retried[i] = BulkEpisodeInput{
				EpisodeUUID:       &pinned,
				Name:              episode.Name,
				Content:           "caller content",
				Source:            models.SourceMessage,
				SourceDescription: "fixture conversation",
				ReferenceTime:     &episode.ValidAt,
			}
		}
		_, err = env.g.BulkAddEpisodes(t.Context(), nil, retried)
		requireNoError(t, err)
		if final := storedEpisodes(env.store); len(final) != 2 {
			t.Fatalf("episodes after re-run = %d, want the same two", len(final))
		}
	})
}

func TestBulkReAddGetOrUpdate(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	stored := models.EpisodicNode{
		UUID:              "aaaa0000-0000-4000-8000-00000000000a",
		Name:              "stored-name",
		Content:           "stored content",
		GroupID:           testGroupID,
		Source:            models.SourceMessage,
		SourceDescription: "fixture conversation",
		ValidAt:           time.Date(2026, 1, 2, 8, 0, 0, 0, time.UTC),
		CreatedAt:         time.Date(2026, 1, 2, 8, 0, 0, 0, time.UTC),
	}
	requireNoError(t, env.store.SaveBatch(t.Context(), []models.EpisodicNode{stored}))

	pinned := stored.UUID
	res, err := env.g.BulkAddEpisodes(t.Context(), nil, []BulkEpisodeInput{{
		EpisodeUUID:       &pinned,
		Name:              "caller-name",
		Content:           "caller content",
		Source:            models.SourceMessage,
		SourceDescription: "fixture conversation",
		ReferenceTime:     &stored.ValidAt,
	}})
	requireNoError(t, err)
	if len(res.Episodes) != 1 {
		t.Fatalf("episodes = %d, want 1", len(res.Episodes))
	}
	episode := res.Episodes[0]
	if episode.UUID != stored.UUID || episode.Name != stored.Name || episode.Content != stored.Content {
		t.Fatalf("re-add episode = %+v, want the stored episode adopted verbatim", episode)
	}
	if final := storedEpisodes(env.store); len(final) != 1 {
		t.Fatalf("episodes after re-add = %d, want the pinned one without duplicates", len(final))
	}
}

// TestBulkRawContentIndependentOfFlag pins that the bulk path persists the
// caller-supplied bodies whether or not single-writer raw storage is
// enabled: it builds episodes from the inputs directly and never consults
// the flag.
func TestBulkRawContentIndependentOfFlag(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.StoreRawEpisodeContent = false
	}))
	env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first body", "second body"))
	requireNoError(t, err)
	if len(res.Episodes) != 2 {
		t.Fatalf("episodes = %d, want 2", len(res.Episodes))
	}

	got := make([]string, 0, len(res.Episodes))
	for _, episode := range res.Episodes {
		stored, ok := env.store.getEpisode(episode.UUID)
		if !ok {
			t.Fatalf("bulk episode %s not persisted", episode.UUID)
		}
		if episode.Content == "" || stored.Content == "" {
			t.Fatalf("bulk episode %s stored a blank body while the single-writer flag was disabled", episode.UUID)
		}
		if episode.Content != stored.Content {
			t.Fatalf("bulk episode %s content = %q, stored %q", episode.UUID, episode.Content, stored.Content)
		}
		got = append(got, stored.Content)
	}
	want := []string{"first body", "second body"}
	slices.Sort(got)
	slices.Sort(want)
	if !slices.Equal(got, want) {
		t.Fatalf("stored bulk contents = %v, want %v", got, want)
	}
}

func TestBulkPrevalidationZeroWrites(t *testing.T) {
	t.Parallel()

	t.Run("nil_reference_time_fails_before_anything", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		inputs := bulkInputs("first", "second")
		inputs[1].ReferenceTime = nil
		_, err := env.g.BulkAddEpisodes(t.Context(), nil, inputs)
		ge := requireValidationError(t, err)
		if !strings.Contains(ge.Error(), "ReferenceTime") {
			t.Fatalf("error must name the parameter: %v", err)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("rejected batch wrote %v, want nothing", order)
		}
		if calls := env.llm.callList(); len(calls) != 0 {
			t.Fatalf("rejected batch reached the LLM: %v", calls)
		}
	})

	t.Run("bad_embedding_width_fails_before_the_final_write", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withBulkEmbedder(func(be *bulkEmbedder) {
			be.badWidthFor = func(text string) bool { return text == "Vondelpark" }
		}))
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
		ge := requireValidationError(t, err)
		if !strings.Contains(ge.Error(), "Vondelpark") || !strings.Contains(ge.Error(), "width") {
			t.Fatalf("error must name the offending entity and the width rule: %v", err)
		}
		for _, kind := range env.store.writeOrder() {
			if kind != "episode" {
				t.Fatalf("write order = %v, want only the persistence-point-1 episode batch", env.store.writeOrder())
			}
		}
	})

	t.Run("nonfinite_final_vector_fails_before_all_final_writes", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withBulkEmbedder(func(be *bulkEmbedder) {
			// Valid vectors serve every earlier stage; the final node
			// hydration embeds the NaN vector.
			be.nanFor = func(text string) bool { return text == "Vondelpark" }
		}))
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
		ge := requireValidationError(t, err)
		if !strings.Contains(ge.Error(), "Vondelpark") {
			t.Fatalf("error must name the offending entity: %v", err)
		}
		// Exactly the one intentional pre-extraction episode save happened;
		// the rejected batch rewrote no episode metadata, nodes or edges.
		if order := env.store.writeOrder(); !slices.Equal(order, []string{"episode"}) {
			t.Fatalf("write order = %v, want only the persistence-point-1 episode batch", order)
		}
		if entities := storedEntityByName(env.store); len(entities) != 0 {
			t.Fatalf("rejected batch wrote entities: %v", entities)
		}
	})

	t.Run("shared_batch_width_off_configured_dimension_fails", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withBulkEmbedder(func(be *bulkEmbedder) {
			// Every vector shares one width that is not the configured 4:
			// a consistent-but-wrong batch must still fail prevalidation.
			be.badWidthFor = func(string) bool { return true }
		}))
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
		_ = requireValidationError(t, err)
		if order := env.store.writeOrder(); !slices.Equal(order, []string{"episode"}) {
			t.Fatalf("write order = %v, want only the persistence-point-1 episode batch", order)
		}
	})

	t.Run("invalid_label_in_final_batch_fails_before_all_final_writes", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		// A store-resolved entity carrying a label the driver's batch
		// validator would reject: the root prevalidation must fail on the
		// same rule before the final episode rewrite.
		storeLin := models.EntityNode{
			UUID: "cccc0000-0000-4000-8000-00000000000c", GroupID: testGroupID,
			Name: "Lin Zhao", Labels: []string{"Bad Label!"},
			CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		}
		env.queries.nameCandidates[normalizeNameExact("Lin Zhao")] = []models.EntityNode{storeLin}
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

		_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
		ge := requireValidationError(t, err)
		if !strings.Contains(ge.Error(), "Lin Zhao") || !strings.Contains(ge.Error(), "Bad Label!") {
			t.Fatalf("error must name the offending entity and label: %v", err)
		}
		if order := env.store.writeOrder(); !slices.Equal(order, []string{"episode"}) {
			t.Fatalf("write order = %v, want only the persistence-point-1 episode batch", order)
		}
		if entities := storedEntityByName(env.store); len(entities) != 0 {
			t.Fatalf("rejected batch wrote entities: %v", entities)
		}
	})
}

func TestBulkCommunityResultsAlwaysEmpty(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
	requireNoError(t, err)
	if len(res.Communities) != 0 || len(res.CommunityEdges) != 0 {
		t.Fatalf("community results = %d/%d, want structurally present and empty", len(res.Communities), len(res.CommunityEdges))
	}
}

func TestBulkEmbeddingCardinalityMismatchAborts(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withBulkEmbedder(func(be *bulkEmbedder) {
		be.shortFor = func(text string) bool { return strings.Contains(text, "Zeewijk") }
	}))
	const ferryFact = "Zeewijk ferry docked at Vondelpark"
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "CombinedExtraction" {
			return "", false
		}
		return fmt.Sprintf(`{"extracted_entities":[
			{"name":"Lin Zhao","entity_type_id":0},
			{"name":"Vondelpark","entity_type_id":0}],
			"edges":[
			{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"DOCKS","fact":%q,"episode_indices":[0]}]}`, ferryFact), true
	}
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
	if err == nil {
		t.Fatal("expected the cardinality mismatch to abort the bulk")
	}
	if !strings.Contains(err.Error(), "edge facts") {
		t.Fatalf("error = %v, want the embedding batch cardinality check", err)
	}
	for _, kind := range env.store.writeOrder() {
		if kind != "episode" {
			t.Fatalf("write order = %v, want the abort before any final write", env.store.writeOrder())
		}
	}
}

func TestBulkDeterministicOrdering(t *testing.T) {
	t.Parallel()
	run := func() string {
		// The serial bound pins the extraction order, so the injected
		// UUID sequence assigns identities identically in both runs and
		// the comparison is purely about ordering.
		env := newScriptedEnv(t, withConfig(func(c *Config) {
			c.MaxCoroutines = 1
		}))
		env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
		env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
		res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first", "second"))
		requireNoError(t, err)
		var parts []string
		for _, episode := range res.Episodes {
			parts = append(parts, fmt.Sprintf("ep:%s:%s", episode.UUID, episode.Name))
		}
		for _, mention := range res.EpisodicEdges {
			parts = append(parts, fmt.Sprintf("mention:%s:%s", mention.SourceNodeUUID, mention.TargetNodeUUID))
		}
		for _, node := range res.Nodes {
			parts = append(parts, fmt.Sprintf("node:%s:%s", node.UUID, node.Name))
		}
		for _, edge := range res.Edges {
			parts = append(parts, fmt.Sprintf("edge:%s:%s:%s", edge.UUID, edge.SourceNodeUUID, edge.Fact))
		}
		return strings.Join(parts, "\n")
	}
	first, second := run(), run()
	if first != second {
		t.Fatalf("two identical scripted runs diverged:\n%s\n%s", first, second)
	}
}

// excludedEdgeSkipWarnMsg pins the excluded-endpoint skip message of the
// shared combined conversion (the fourth per-skip warn; the other three
// are pinned in addepisode_empty_extraction_test.go).
const excludedEdgeSkipWarnMsg = "extracted edge names an excluded endpoint; the item is skipped"

// withPersonType retains one custom Person type beside the built-in Entity.
func withPersonType(c *Config) {
	c.CustomEntityTypes = map[string][]models.FieldDescriptor{"Person": {}}
}

// excludeEntity retains the custom Person type and excludes the built-in
// Entity, so an out-of-range entity_type_id falls back to the excluded
// Entity and hits the exclusion skip.
func excludeEntity(c *Config) {
	withPersonType(c)
	c.ExcludedEntityTypes = []string{"Entity"}
}

func TestCombinedExtractionHelperStatsAndInstructions(t *testing.T) {
	t.Parallel()

	// One blank-name node, one out-of-range type id falling back to the
	// retained built-in Entity, one Person-typed node, one blank-target
	// edge, one valid edge joining the two surviving nodes.
	const fixture = `{"extracted_entities":[
		{"name":"   ","entity_type_id":0},
		{"name":"Fallback Entity","entity_type_id":7},
		{"name":"Lin Zhao","entity_type_id":1}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"   ","relation_type":"PARKED_AT","fact":"a fact with a blank target","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Fallback Entity","relation_type":"KNOWS","fact":"Lin Zhao knows Fallback Entity","episode_indices":[0]}]}`
	episode := models.EpisodicNode{
		UUID:    "helper-episode-uuid",
		GroupID: testGroupID,
		ValidAt: time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC),
	}

	t.Run("empty instructions render no section", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withConfig(withPersonType))
		env.llm.responses["CombinedExtraction"] = fixture
		stats := extractionStats{}
		out, err := env.g.combinedExtraction(t.Context(), episode, nil, "", &stats)
		requireNoError(t, err)
		if len(out.nodes) != 2 || len(out.edges) != 1 {
			t.Fatalf("helper extraction = %d nodes / %d edges, want the Person node, the Entity-fallback node and the valid edge", len(out.nodes), len(out.edges))
		}
		fallback, ok := namedNode(out.nodes, "Fallback Entity")
		if !ok {
			t.Fatal("the Entity-fallback node is missing from the helper result")
		}
		if !slices.Equal(fallback.Labels, []string{"Entity"}) {
			t.Fatalf("fallback labels = %v, want the bare built-in Entity fallback", fallback.Labels)
		}
		if stats.nodesParsed != 3 || stats.edgesParsed != 2 ||
			stats.nodesSkipped != 1 || stats.edgesSkipped != 1 {
			t.Fatalf("stats = parsed %d/%d skipped %d/%d, want 3/2 parsed and 1/1 skipped",
				stats.nodesParsed, stats.edgesParsed, stats.nodesSkipped, stats.edgesSkipped)
		}
		calls := env.llm.callList()
		if len(calls) != 1 || calls[0].Schema != "CombinedExtraction" {
			t.Fatalf("llm calls = %v, want the single combined extraction call", calls)
		}
		if strings.Contains(calls[0].User, "<CUSTOM INSTRUCTIONS>") {
			t.Fatal("empty custom instructions must render no custom-instructions section")
		}
	})

	t.Run("marker instructions appear verbatim inside the section", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withConfig(withPersonType))
		env.llm.responses["CombinedExtraction"] = fixture
		stats := extractionStats{}
		_, err := env.g.combinedExtraction(t.Context(), episode, nil, "MARKER custom instruction text", &stats)
		requireNoError(t, err)
		calls := env.llm.callList()
		if len(calls) != 1 || calls[0].Schema != "CombinedExtraction" {
			t.Fatalf("llm calls = %v, want the single combined extraction call", calls)
		}
		if !strings.Contains(calls[0].User, "<CUSTOM INSTRUCTIONS>") ||
			!strings.Contains(calls[0].User, "MARKER custom instruction text") {
			t.Fatal("custom instructions must appear verbatim inside the rendered custom-instructions section")
		}
	})
}

func TestBulkCombinedConversionSkipsAreWarned(t *testing.T) {
	t.Parallel()
	env, obs := observedEnv(t, excludeEntity)
	env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
		{"name":"   ","entity_type_id":0},
		{"name":"Fallback Entity","entity_type_id":7},
		{"name":"Lin Zhao","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"   ","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Fallback Entity","relation_type":"KNOWS","fact":"Lin Zhao knows Fallback Entity","episode_indices":[0]}]}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("one episode"))
	requireNoError(t, err)

	episodeUUID := res.Episodes[0].UUID
	blankName := obs.FilterMessage(blankNameSkipWarnMsg).All()
	if len(blankName) != 1 {
		t.Fatalf("blank-name warn count = %d, want 1", len(blankName))
	}
	fields := blankName[0].ContextMap()
	if blankName[0].Level != zapcore.WarnLevel {
		t.Fatalf("blank-name level = %v, want warn", blankName[0].Level)
	}
	if fields["op"] != "extract-combined" || fields["episode_uuid"] != episodeUUID || fields["index"] != int64(0) {
		t.Fatalf("blank-name fields = %v, want typed op/episode_uuid/index", fields)
	}

	excludedType := obs.FilterMessage(excludedTypeSkipWarnMsg).All()
	if len(excludedType) != 1 {
		t.Fatalf("excluded-type warn count = %d, want 1", len(excludedType))
	}
	fields = excludedType[0].ContextMap()
	if fields["op"] != "extract-combined" || fields["episode_uuid"] != episodeUUID ||
		fields["index"] != int64(1) || fields["entity_type"] != "Entity" {
		t.Fatalf("excluded-type fields = %v, want typed op/episode_uuid/index and the excluded fallback type Entity", fields)
	}

	blankEdge := obs.FilterMessage(blankEdgeSkipWarnMsg).All()
	if len(blankEdge) != 1 {
		t.Fatalf("blank-edge warn count = %d, want 1", len(blankEdge))
	}
	fields = blankEdge[0].ContextMap()
	if fields["op"] != "extract-combined" || fields["episode_uuid"] != episodeUUID || fields["index"] != int64(0) {
		t.Fatalf("blank-edge fields = %v, want typed op/episode_uuid/index", fields)
	}

	excludedEdge := obs.FilterMessage(excludedEdgeSkipWarnMsg).All()
	if len(excludedEdge) != 1 {
		t.Fatalf("excluded-endpoint warn count = %d, want 1", len(excludedEdge))
	}
	fields = excludedEdge[0].ContextMap()
	if fields["op"] != "extract-combined" || fields["episode_uuid"] != episodeUUID || fields["index"] != int64(1) {
		t.Fatalf("excluded-endpoint fields = %v, want typed op/episode_uuid/index", fields)
	}

	// Privacy: none of the skip warns carries names or fact text.
	for _, entry := range slices.Concat(blankName, excludedType, blankEdge, excludedEdge) {
		requireNoContentLeak(t, entry, "Fallback Entity", "Lin Zhao", "Vondelpark", "Lin Zhao knows Fallback Entity")
	}

	// The valid remainder persists and no graph content is written: the
	// surviving node is removed by the orphan drop because no kept edge
	// references it.
	if len(res.Nodes) != 0 || len(res.Edges) != 0 {
		t.Fatalf("all-edge-skip bulk produced nodes=%d edges=%d, want 0/0 after the orphan drop", len(res.Nodes), len(res.Edges))
	}
	for _, kind := range env.store.writeOrder() {
		if kind != "episode" {
			t.Fatalf("write order = %v, want episode batches only", env.store.writeOrder())
		}
	}
	if !helperStoredEpisode(env.store, episodeUUID) {
		t.Fatal("the episode itself must persist at persistence point 1")
	}
}

func TestBulkCombinedExclusionsBeforeMaterialization(t *testing.T) {
	t.Parallel()
	env, obs := observedEnv(t, excludeEntity)
	// The dropped node is an out-of-range-type-id node falling back to
	// the excluded Entity; the edge names it, so a materialization-first
	// order would resurrect the name as a generic endpoint.
	env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
		{"name":"Fallback Entity","entity_type_id":7},
		{"name":"Lin Zhao","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Fallback Entity","relation_type":"KNOWS","fact":"Lin Zhao knows Fallback Entity","episode_indices":[0]}]}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("one episode"))
	requireNoError(t, err)

	if len(res.Edges) != 0 {
		t.Fatalf("edges = %d, want the excluded-endpoint edge dropped", len(res.Edges))
	}
	if _, ok := namedNode(res.Nodes, "Fallback Entity"); ok {
		t.Fatal("the excluded name reappeared as a result node")
	}
	if _, stored := storedEntityByName(env.store)["Fallback Entity"]; stored {
		t.Fatal("the excluded name reappeared as a stored or materialized endpoint node")
	}
	if got := obs.FilterMessage(excludedEdgeSkipWarnMsg).Len(); got != 1 {
		t.Fatalf("excluded-endpoint warn count = %d, want the dropped edge counted and warned once", got)
	}
}

func TestBulkCombinedExactCollapseAndProvenanceFallback(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(withPersonType))
	// Two same-name nodes of different type specificity, plus one edge
	// whose episode index is out of range.
	env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":1},
		{"name":"Lin Zhao","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[9]}]}`
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("one episode"))
	requireNoError(t, err)

	lin, ok := namedNode(res.Nodes, "Lin Zhao")
	if !ok {
		t.Fatal("the collapsed Lin Zhao node is missing from the result")
	}
	if !slices.Equal(lin.Labels, []string{"Entity", "Person"}) {
		t.Fatalf("collapsed labels = %v, want the more specific Entity+Person set kept", lin.Labels)
	}
	if len(res.Nodes) != 2 {
		t.Fatalf("nodes = %d, want the collapsed node plus the materialized endpoint", len(res.Nodes))
	}
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the single surviving fact", len(res.Edges))
	}
	edge := res.Edges[0]
	if !slices.Equal(edge.Episodes, []string{res.Episodes[0].UUID}) {
		t.Fatalf("edge episodes = %v, want the out-of-range index resolved to the current episode", edge.Episodes)
	}
	if edge.ReferenceTime == nil || !edge.ReferenceTime.Equal(res.Episodes[0].ValidAt) {
		t.Fatalf("edge reference time = %v, want the episode's valid_at %v", edge.ReferenceTime, res.Episodes[0].ValidAt)
	}
}

func TestBulkCombinedEmptyTypesContextEarlyReturn(t *testing.T) {
	t.Parallel()
	// Excluding the built-in Entity with no custom types empties the
	// type context; no combined response is scripted, so any LLM call
	// would fail the scenario outright.
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.ExcludedEntityTypes = []string{"Entity"}
	}))
	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("one episode"))
	requireNoError(t, err)
	if calls := env.llm.callList(); len(calls) != 0 {
		t.Fatalf("empty type context reached the LLM: %v", calls)
	}
	if len(res.Nodes) != 0 || len(res.Edges) != 0 {
		t.Fatalf("empty type context produced nodes=%d edges=%d, want 0/0", len(res.Nodes), len(res.Edges))
	}
	if stored := storedEpisodes(env.store); len(stored) != 1 {
		t.Fatalf("persisted episodes = %d, want the persistence-point-1 episode", len(stored))
	}
}

func TestBulkCombinedMalformedTopLevelFails(t *testing.T) {
	t.Parallel()

	t.Run("missing top-level edges list fails the bulk", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[]}`
		_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("one episode"))
		if err == nil {
			t.Fatal("a response missing the top-level edges list must fail the bulk")
		}
		if !strings.Contains(err.Error(), `"edges"`) {
			t.Fatalf("error = %v, want the missing edges list named", err)
		}
		if order := env.store.writeOrder(); !slices.Equal(order, []string{"episode"}) {
			t.Fatalf("write order = %v, want only the persistence-point-1 episode batch", order)
		}
	})

	t.Run("individually malformed items keep parser warnings visible", func(t *testing.T) {
		t.Parallel()
		env, obs := observedEnv(t, nil)
		env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
			{"entity_type_id":0},
			"not an object"],
			"edges":[
			{"source_entity_name":"Lin Zhao"}]}`
		env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

		res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("one episode"))
		requireNoError(t, err)
		if len(res.Nodes) != 0 || len(res.Edges) != 0 {
			t.Fatalf("malformed-item bulk produced nodes=%d edges=%d, want 0/0", len(res.Nodes), len(res.Edges))
		}
		parserWarns := obs.FilterMessageSnippet("skipping malformed response item").All()
		if len(parserWarns) != 3 {
			t.Fatalf("parser per-item warns = %d, want one per malformed item", len(parserWarns))
		}
		for _, entry := range parserWarns {
			if got := entry.ContextMap()["op"]; got != "prompts-parse-combined" {
				t.Fatalf("parser warn op = %v, want the combined parse operation", got)
			}
		}
	})
}
