package driver

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// The node BM25 statement addresses the Entity label, applies the label
// filter and the group membership condition, and orders by score
// descending under the limit.
func TestProductionNodeBM25Statement(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, []string{"g1"}, false)
	exec.views = []map[string]any{{"uuid": "n1", "score": 2.5}}
	got, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "quick fox"}, 10, 0, &search.NodeSearchFilter{NodeLabels: []string{"Person"}})
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	if len(got) != 1 || got[0].UUID != "n1" || got[0].Score != 2.5 {
		t.Fatalf("candidates = %+v, want the dispatched row verbatim", got)
	}
	call := exec.calls[0]
	// The exact clause order: the filter WHERE attaches to the YIELD and
	// precedes the projection WITH with its ORDER BY and LIMIT; a filter
	// rendered after the WITH is a server-side parse error.
	const want = "\nCALL db.idx.fulltext.queryNodes('Entity', $query)\nYIELD node AS n, score\nWHERE n:Person AND n.group_id IN $group_ids\nWITH n, score\nORDER BY score DESC\nLIMIT $limit\nRETURN n.uuid AS uuid, score AS score"
	if call.query != want {
		t.Fatalf("node BM25 statement:\n%s\nwant:\n%s", call.query, want)
	}
	if call.params["query"] != `(@group_id:"g1") (quick | fox)` {
		t.Fatalf("fulltext param = %v, want the group-prefixed sanitized body", call.params["query"])
	}
	if call.params["limit"] != 10 {
		t.Fatalf("limit param = %v, want the caller's budget", call.params["limit"])
	}
	// A sanitized-empty query dispatches nothing.
	exec.calls = nil
	if got, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "the and of"}, 10, 0, nil); err != nil || got != nil {
		t.Fatalf("empty sanitized query: candidates=%v err=%v, want no dispatch", got, err)
	}
	if len(exec.calls) != 0 {
		t.Fatalf("empty sanitized query dispatched %d statements", len(exec.calls))
	}
}

// The node cosine scan rescales the pinned cosine distance, applies the
// minimum after the transform, and keeps the filter's label condition.
func TestProductionNodeSimilarityStatement(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, nil, true)
	exec.views = []map[string]any{{"uuid": "n1", "score": 0.75}}
	got, err := searcher.NodeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.6, &search.NodeSearchFilter{NodeLabels: []string{"Place"}})
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	if len(got) != 1 || got[0].Score != 0.75 {
		t.Fatalf("candidates = %+v", got)
	}
	call := exec.calls[0]
	for _, want := range []string{
		"MATCH (n:Entity)",
		"WITH n, (2 - vec.cosineDistance(n.name_embedding, vecf32($search_vector)))/2 AS score",
		"WHERE score > $min_score",
		"ORDER BY score DESC",
	} {
		if !strings.Contains(call.query, want) {
			t.Fatalf("node similarity statement missing %q:\n%s", want, call.query)
		}
	}
	if call.params["min_score"] != 0.6 || call.params["limit"] != 5 {
		t.Fatalf("params = %v, want the minimum and limit threaded", call.params)
	}
	// The executor receives the client-safe widened shape; the raw float32
	// slice was converted before dispatch.
	vector, ok := call.params["search_vector"].([]any)
	if !ok || len(vector) != 4 {
		t.Fatalf("search vector param = %T(%v), want the widened four-element vector", call.params["search_vector"], call.params["search_vector"])
	}
}

// The node breadth-first method expands from the origins over the pinned
// multi-hop pattern, group-tied to each origin; no origins dispatch
// nothing.
func TestProductionNodeBFSStatement(t *testing.T) {
	t.Parallel()
	exec := &embeddingRowsExecutor{sets: [][]map[string]any{{{"uuid": "n1"}, {"uuid": "n2"}}}}
	searcher, err := NewFalkorSearcher(exec, fakeView{key: testDefaultKey}, []string{"g1"}, func() bool { return false })
	if err != nil {
		t.Fatalf("NewFalkorSearcher: %v", err)
	}
	got, err := searcher.NodeCandidates(t.Context(), search.MethodBFS, search.Query{BFSOriginNodeUUIDs: []string{"o1", "o2"}}, 8, 0, nil)
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	if len(got) != 2 {
		t.Fatalf("candidates = %+v, want both uuid-only rows", got)
	}
	if got[0].Score != 0 {
		t.Fatalf("BFS candidates carry no score, got %v", got[0].Score)
	}
	call := exec.calls[0]
	for _, want := range []string{
		"UNWIND $bfs_origin_node_uuids AS origin_uuid",
		"MATCH (origin {uuid: origin_uuid})-[:RELATES_TO|MENTIONS*1..3]->(n:Entity)",
		"WHERE n.group_id = origin.group_id",
		"AND n.group_id IN $group_ids",
		"AND origin.group_id IN $group_ids",
		"RETURN n.uuid AS uuid",
		"LIMIT $limit",
	} {
		if !strings.Contains(call.query, want) {
			t.Fatalf("node BFS statement missing %q:\n%s", want, call.query)
		}
	}
	if !slices.Equal(call.params["bfs_origin_node_uuids"].([]string), []string{"o1", "o2"}) {
		t.Fatalf("origin param = %v", call.params["bfs_origin_node_uuids"])
	}
	exec.calls = nil
	if _, err := searcher.NodeCandidates(t.Context(), search.MethodBFS, search.Query{}, 8, 0, nil); err != nil {
		t.Fatalf("no-origin BFS: %v", err)
	}
	if len(exec.calls) != 0 {
		t.Fatalf("no-origin BFS dispatched %d statements", len(exec.calls))
	}
	// The unknown-method rejection names the node scope.
	if _, err := searcher.NodeCandidates(t.Context(), search.Method(9), search.Query{}, 8, 0, nil); err == nil {
		t.Fatal("unknown node method must fail")
	}
}

// The episode scope is fulltext-only over the Episodic label, re-matched
// to the typed node for the group condition.
func TestProductionEpisodeCandidatesStatement(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, []string{"g1"}, false)
	exec.views = []map[string]any{{"uuid": "e1", "score": 1.5}}
	got, err := searcher.EpisodeCandidates(t.Context(), search.Query{Text: "bicycle"}, 7)
	if err != nil {
		t.Fatalf("EpisodeCandidates: %v", err)
	}
	if len(got) != 1 || got[0].UUID != "e1" {
		t.Fatalf("candidates = %+v", got)
	}
	call := exec.calls[0]
	for _, want := range []string{
		"CALL db.idx.fulltext.queryNodes('Episodic', $query)",
		"YIELD node AS episode, score",
		"MATCH (e:Episodic)",
		"WHERE e.uuid = episode.uuid",
		"AND e.group_id IN $group_ids",
		"ORDER BY score DESC",
	} {
		if !strings.Contains(call.query, want) {
			t.Fatalf("episode statement missing %q:\n%s", want, call.query)
		}
	}
	if call.params["limit"] != 7 {
		t.Fatalf("limit param = %v", call.params["limit"])
	}
}

// The community scope's fixed method pair: BM25 over the Community label
// with the standalone group WHERE, and cosine similarity over the
// Community vector index. This is the community candidate retrieval the
// public recipe surface consumes.
func TestProductionCommunityCandidatesStatements(t *testing.T) {
	t.Parallel()
	t.Run("bm25", func(t *testing.T) {
		t.Parallel()
		searcher, exec := testSearcher(t, []string{"g1"}, false)
		exec.views = []map[string]any{{"uuid": "c1", "score": 3.25}}
		got, err := searcher.CommunityCandidates(t.Context(), search.MethodBM25, search.Query{Text: "neighbors"}, 4, 0)
		if err != nil {
			t.Fatalf("CommunityCandidates: %v", err)
		}
		if len(got) != 1 || got[0].Score != 3.25 {
			t.Fatalf("candidates = %+v", got)
		}
		call := exec.calls[0]
		// The exact statement, the projection line included: the row reader
		// is keyed by the returned column names, so an alias that moves
		// behind a clause reorder must fail here instead of on the server.
		const want = "\nCALL db.idx.fulltext.queryNodes('Community', $query)\nYIELD node AS c, score\nWITH c, score\nWHERE c.group_id IN $group_ids\nRETURN c.uuid AS uuid, score AS score\nORDER BY score DESC\nLIMIT $limit"
		if call.query != want {
			t.Fatalf("community BM25 statement:\n%s\nwant:\n%s", call.query, want)
		}
	})
	t.Run("cosine", func(t *testing.T) {
		t.Parallel()
		searcher, exec := testSearcher(t, nil, false)
		exec.views = []map[string]any{{"uuid": "c1", "score": 0.2}}
		got, err := searcher.CommunityCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 6, 0.6)
		if err != nil {
			t.Fatalf("CommunityCandidates: %v", err)
		}
		if len(got) != 1 || got[0].Score != 0.9 {
			t.Fatalf("candidates = %+v, want the raw distance 0.2 converted to similarity 0.9", got)
		}
		call := exec.calls[0]
		const want = "\nCALL db.idx.vector.queryNodes('Community', 'name_embedding', $k, vecf32($search_vector))\nYIELD node AS c, score\nRETURN c.uuid AS uuid, score AS score"
		if call.query != want {
			t.Fatalf("community similarity statement:\n%s\nwant:\n%s", call.query, want)
		}
		if call.params["k"] != 6 {
			t.Fatalf("k param = %v, want the caller's candidate budget", call.params["k"])
		}
		if strings.Contains(call.query, "group_id IN") {
			t.Fatalf("no group supplied: the community statements carry no group condition, got\n%s", call.query)
		}
	})
	t.Run("cosine_zero_vector", func(t *testing.T) {
		t.Parallel()
		searcher, exec := testSearcher(t, nil, false)
		got, err := searcher.CommunityCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: make([]float32, 4)}, 6, 0.6)
		if err != nil {
			t.Fatalf("CommunityCandidates: %v", err)
		}
		if len(got) != 0 {
			t.Fatalf("candidates = %+v, want none: a zero query vector carries no direction", got)
		}
		if len(exec.calls) != 0 {
			t.Fatalf("the zero query vector dispatched %d statements, want none", len(exec.calls))
		}
	})
	t.Run("unknown_method", func(t *testing.T) {
		t.Parallel()
		searcher, _ := testSearcher(t, nil, false)
		if _, err := searcher.CommunityCandidates(t.Context(), search.MethodBFS, search.Query{}, 6, 0); err == nil {
			t.Fatal("community retrieval is the fixed bm25+cosine pair; BFS must fail")
		}
	})
}

// The production searcher factory fills all four scopes with one searcher
// and propagates group validation.
func TestProductionScopeSearchers(t *testing.T) {
	t.Parallel()
	factory, err := NewProductionScopeSearchers(&fakeExecutor{}, fakeView{key: testDefaultKey}, nil)
	if err != nil {
		t.Fatalf("NewProductionScopeSearchers: %v", err)
	}
	set, err := factory.Searchers([]string{"g1"})
	if err != nil {
		t.Fatalf("Searchers: %v", err)
	}
	if set.Edge == nil || set.Node == nil || set.Community == nil || set.Episode == nil {
		t.Fatalf("every scope must be bound, got %+v", set)
	}
	if _, err := factory.Searchers([]string{"bad group!"}); err == nil {
		t.Fatal("invalid group IDs must fail the searcher binding")
	}
	if _, err := NewProductionScopeSearchers(nil, fakeView{key: testDefaultKey}, nil); err == nil {
		t.Fatal("nil executor must fail construction")
	}
	if _, err := NewProductionScopeSearchers(&fakeExecutor{}, nil, nil); err == nil {
		t.Fatal("nil view must fail construction")
	}
	// A nil relVectorSupported function reports unsupported, the exact-path
	// direction: the edge similarity route stays exact.
	set, err = factory.Searchers(nil)
	if err != nil {
		t.Fatalf("Searchers (default groups): %v", err)
	}
	if similarityRoute(nil, set.Edge.(*FalkorSearcher).relVectors()) != RouteExact {
		t.Fatal("nil relationship-vector support must route edge similarity exact")
	}
}

// embeddingRowsExecutor answers each statement with one queued row set.
type embeddingRowsExecutor struct {
	calls []execCall
	sets  [][]map[string]any
}

func (f *embeddingRowsExecutor) Execute(_ context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	f.calls = append(f.calls, execCall{key: key, query: query, params: params})
	if len(f.sets) == 0 {
		return nil, nil
	}
	rows := f.sets[0]
	f.sets = f.sets[1:]
	return rows, nil
}

// The stored-vector loader skips rows without a vector and accepts the
// client's float32 slice, float64 slice and widened any-list shapes.
func TestProductionEmbeddingsDecoding(t *testing.T) {
	t.Parallel()
	exec := &embeddingRowsExecutor{sets: [][]map[string]any{{
		{"uuid": "a", "name_embedding": []float32{1, 2}},
		{"uuid": "b", "name_embedding": []float64{3, 4}},
		{"uuid": "c", "name_embedding": []any{float64(5), float64(6)}},
		{"uuid": "d", "name_embedding": nil},
	}}}
	loader, err := NewProductionEmbeddings(exec, fakeView{key: testDefaultKey})
	if err != nil {
		t.Fatalf("NewProductionEmbeddings: %v", err)
	}
	vectors, err := loader.NodeEmbeddingsByUUIDs(t.Context(), []string{"a", "b", "c", "d"})
	if err != nil {
		t.Fatalf("NodeEmbeddingsByUUIDs: %v", err)
	}
	want := map[string][]float64{"a": {1, 2}, "b": {3, 4}, "c": {5, 6}}
	for uuid, vector := range want {
		if !slices.Equal(vectors[uuid], vector) {
			t.Fatalf("vector %q = %v, want %v", uuid, vectors[uuid], vector)
		}
	}
	if _, present := vectors["d"]; present {
		t.Fatal("a row without a stored vector must drop out")
	}
	if !strings.Contains(exec.calls[0].query, "MATCH (n:Entity)") ||
		!strings.Contains(exec.calls[0].query, "n.name_embedding AS name_embedding") {
		t.Fatalf("node embedding statement:\n%s", exec.calls[0].query)
	}
	// Empty candidate lists dispatch nothing.
	exec.calls = nil
	if vectors, err := loader.EdgeEmbeddingsByUUIDs(t.Context(), nil); err != nil || vectors != nil {
		t.Fatalf("empty uuids: %v %v, want no dispatch", vectors, err)
	}
	if len(exec.calls) != 0 {
		t.Fatalf("empty uuids dispatched %d statements", len(exec.calls))
	}
	// A non-numeric element is a named validation failure, not a panic.
	exec.sets = [][]map[string]any{{{"uuid": "a", "fact_embedding": []any{"x"}}}}
	if _, err := loader.EdgeEmbeddingsByUUIDs(t.Context(), []string{"a"}); err == nil {
		t.Fatal("non-numeric vector element must fail")
	} else if _, ok := err.(*grapherr.Error); !ok {
		t.Fatalf("failure must be the taxonomy error, got %T", err)
	}
}

// The distance ranker scores the supplied center at 10 (1/0.1), direct
// RELATES_TO neighbors at 1 and unreachable nodes at 0, orders ascending
// and drops entries below the minimum.
func TestProductionDistancesRanking(t *testing.T) {
	t.Parallel()
	exec := &embeddingRowsExecutor{sets: [][]map[string]any{{
		{"uuid": "neighbor1", "score": int64(1)},
		{"uuid": "neighbor2", "score": int64(1)},
	}}}
	ranker, err := NewProductionDistances(exec, fakeView{key: testDefaultKey})
	if err != nil {
		t.Fatalf("NewProductionDistances: %v", err)
	}
	ranked, err := ranker.RankByDistance(t.Context(), []string{"far1", "neighbor1", "center", "neighbor2", "far2"}, "center", 0)
	if err != nil {
		t.Fatalf("RankByDistance: %v", err)
	}
	want := []utils.ScoredID{
		{ID: "center", Score: 10},
		{ID: "neighbor1", Score: 1},
		{ID: "neighbor2", Score: 1},
		{ID: "far1", Score: 0},
		{ID: "far2", Score: 0},
	}
	if !slices.EqualFunc(ranked, want, func(a, b utils.ScoredID) bool { return a.ID == b.ID && a.Score == b.Score }) {
		t.Fatalf("ranked = %+v, want %+v", ranked, want)
	}
	// The minimum drops the zero-scored unreachable tail.
	exec.sets = [][]map[string]any{{{"uuid": "neighbor1", "score": int64(1)}}}
	ranked, err = ranker.RankByDistance(t.Context(), []string{"far1", "neighbor1"}, "center", 0.5)
	if err != nil {
		t.Fatalf("RankByDistance (min): %v", err)
	}
	if len(ranked) != 1 || ranked[0].ID != "neighbor1" {
		t.Fatalf("ranked = %+v, want only the direct neighbor above 0.5", ranked)
	}
	// An empty candidate list dispatches nothing.
	exec.calls = nil
	if ranked, err = ranker.RankByDistance(t.Context(), nil, "center", 0); err != nil || ranked != nil {
		t.Fatalf("empty candidates: %v %v, want no dispatch", ranked, err)
	}
	if len(exec.calls) != 0 {
		t.Fatalf("empty candidates dispatched %d statements", len(exec.calls))
	}
	// An unsupplied center among no candidates ranks nothing.
	if ranked, err = ranker.RankByDistance(t.Context(), []string{"center"}, "center", 0); err != nil || len(ranked) != 1 || ranked[0].Score != 10 {
		t.Fatalf("center-only ranking = %+v err=%v", ranked, err)
	}
}

// The mention counter maps rows to counts; nodes without a row carry no
// entry and read as zero mentions consumer-side.
func TestProductionMentionCounts(t *testing.T) {
	t.Parallel()
	exec := &embeddingRowsExecutor{sets: [][]map[string]any{{
		{"uuid": "n1", "score": int64(3)},
		{"uuid": "n2", "score": int64(1)},
	}}}
	counter, err := NewProductionMentions(exec, fakeView{key: testDefaultKey})
	if err != nil {
		t.Fatalf("NewProductionMentions: %v", err)
	}
	counts, err := counter.MentionCounts(t.Context(), []string{"n1", "n2", "n3"})
	if err != nil {
		t.Fatalf("MentionCounts: %v", err)
	}
	if counts["n1"] != 3 || counts["n2"] != 1 {
		t.Fatalf("counts = %v", counts)
	}
	if _, present := counts["n3"]; present {
		t.Fatal("a node with no MENTIONS row carries no entry")
	}
	if !strings.Contains(exec.calls[0].query, "MATCH (episode:Episodic)-[r:MENTIONS]->(n:Entity {uuid: node_uuid})") {
		t.Fatalf("mention statement:\n%s", exec.calls[0].query)
	}
	exec.calls = nil
	if counts, err = counter.MentionCounts(t.Context(), nil); err != nil || counts != nil {
		t.Fatalf("empty list: %v %v, want no dispatch", counts, err)
	}
	if len(exec.calls) != 0 {
		t.Fatalf("empty list dispatched %d statements", len(exec.calls))
	}
}
