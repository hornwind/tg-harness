package driver

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// execCall is one recorded statement dispatch.
type execCall struct {
	key    string
	query  string
	params map[string]any
}

// fakeExecutor records every statement and answers with queued row sets,
// one per call.
type fakeExecutor struct {
	calls []execCall
	views []map[string]any
}

func (f *fakeExecutor) Execute(_ context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	f.calls = append(f.calls, execCall{key: key, query: query, params: params})
	if len(f.views) == 0 {
		return nil, nil
	}
	view := f.views[0]
	f.views = f.views[1:]
	return []map[string]any{view}, nil
}

// fakeView satisfies the View seam with a fixed graph key.
type fakeView struct {
	key string
}

func (v fakeView) GraphKey() string                    { return v.key }
func (v fakeView) EnsureReady(_ context.Context) error { return nil }

const testDefaultKey = "default_db"

func testSearcher(t *testing.T, groupIDs []string, relVectors bool) (*FalkorSearcher, *fakeExecutor) {
	t.Helper()
	exec := &fakeExecutor{}
	searcher, err := NewFalkorSearcher(exec, fakeView{key: testDefaultKey}, groupIDs, func() bool { return relVectors })
	if err != nil {
		t.Fatalf("NewFalkorSearcher: %v", err)
	}
	return searcher, exec
}

func testVector(dim int) []float32 {
	vector := make([]float32, dim)
	for i := range dim {
		vector[i] = float32(i)
	}
	return vector
}

// An unfiltered similarity query with relationship vector support takes
// the approximate path: the vector index call with k equal to the
// candidate budget, no cosine distance function, and no group membership
// condition (it is graph-key-redundant under routing). Distances come
// back transformed to the similarity scale, the minimum score applies
// after the transform, and the survivors order by similarity descending.
func TestDispatchEligibleUnfilteredUsesHNSW(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, []string{"g1"}, true)
	exec.views = []map[string]any{
		{"uuid": "identical", "score": 0.0},
		{"uuid": "orthogonal", "score": 1.0},
		{"uuid": "opposite", "score": 2.0},
	}
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.6, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(exec.calls) != 1 {
		t.Fatalf("dispatched %d statements, want 1", len(exec.calls))
	}
	call := exec.calls[0]
	if !strings.Contains(call.query, "db.idx.vector.queryRelationships('RELATES_TO', 'fact_embedding'") {
		t.Errorf("query must call the relationship vector index:\n%s", call.query)
	}
	if strings.Contains(call.query, "vec.cosineDistance") {
		t.Errorf("eligible query must not run the exact cosine scan:\n%s", call.query)
	}
	if strings.Contains(call.query, "group_id IN") {
		t.Errorf("group membership condition must be omitted on the approximate path:\n%s", call.query)
	}
	if call.params["k"] != 5 {
		t.Errorf("k = %v, want the candidate budget 5", call.params["k"])
	}
	if call.key != testDefaultKey {
		t.Errorf("dispatched on graph key %q, want %q", call.key, testDefaultKey)
	}
	// distance 0 -> similarity 1 survives 0.6; distances 1 and 2 (0.5, 0)
	// are postfiltered away.
	if len(got) != 1 || got[0].UUID != "identical" || got[0].Score != 1 {
		t.Errorf("candidates = %v, want the transformed survivor [identical 1]", got)
	}
}

// Any set filter field forces the exact brute-force scan: the cosine
// distance function scores server-side, the filter clauses and group
// conditions apply, and no vector index call is made.
func TestDispatchAnySetFilterUsesExact(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, []string{"g1"}, true)
	filter := &search.EdgeSearchFilter{EdgeTypes: []string{"RELATES_TO"}}
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.6, filter)
	if err != nil {
		t.Fatal(err)
	}
	if len(exec.calls) != 1 {
		t.Fatalf("dispatched %d statements, want 1", len(exec.calls))
	}
	call := exec.calls[0]
	if !strings.Contains(call.query, "vec.cosineDistance(e.fact_embedding, vecf32($search_vector))") {
		t.Errorf("filtered query must run the exact cosine scan:\n%s", call.query)
	}
	if strings.Contains(call.query, "db.idx.vector.queryRelationships") {
		t.Errorf("filtered query must not call the vector index:\n%s", call.query)
	}
	if !strings.Contains(call.query, "e.name in $edge_types") {
		t.Errorf("filter clause missing from the exact path:\n%s", call.query)
	}
	if !strings.Contains(call.query, "e.group_id IN $group_ids") {
		t.Errorf("group condition missing on the exact path:\n%s", call.query)
	}
	if !strings.Contains(call.query, "WHERE score > $min_score") {
		t.Errorf("minimum score must apply server-side after the transform:\n%s", call.query)
	}
	if len(got) != 0 {
		t.Errorf("fake returned no rows, want no candidates, got %v", got)
	}
}

// Without relationship vector support, relationship similarity takes the
// exact path even when the query is otherwise eligible.
func TestDispatchRelationshipVectorFallbackUsesExact(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, []string{"g1"}, false)
	if _, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.6, nil); err != nil {
		t.Fatal(err)
	}
	if len(exec.calls) != 1 {
		t.Fatalf("dispatched %d statements, want 1", len(exec.calls))
	}
	if !strings.Contains(exec.calls[0].query, "vec.cosineDistance") {
		t.Errorf("unsupported relationship vectors must force the exact path:\n%s", exec.calls[0].query)
	}
	if similarityRoute(nil, false) != RouteExact {
		t.Error("similarityRoute(nil, false) must be exact")
	}
	if similarityRoute(nil, true) != RouteHNSW {
		t.Error("similarityRoute(nil, true) must be HNSW")
	}
	set := &search.EdgeSearchFilter{EdgeUUIDs: []string{"u"}}
	if similarityRoute(set, true) != RouteExact {
		t.Error("any set filter must force exact even with vector support")
	}
}

// The distance-to-similarity transform is exactly (2 - d) / 2 and
// monotonic decreasing, which is what permits the post-retrieval minimum
// score.
func TestSimilarityTransformMonotonic(t *testing.T) {
	t.Parallel()
	fixed := map[float64]float64{0: 1, 1: 0.5, 2: 0, 0.5: 0.75, 1.5: 0.25}
	for distance, want := range fixed {
		if got := SimilarityFromDistance(distance); got != want {
			t.Errorf("SimilarityFromDistance(%v) = %v, want %v", distance, got, want)
		}
	}
	previous := SimilarityFromDistance(0)
	for step := 1; step <= 40; step++ {
		distance := float64(step) * 0.05
		current := SimilarityFromDistance(distance)
		if current >= previous {
			t.Fatalf("transform not monotonic decreasing at distance %v: %v then %v", distance, previous, current)
		}
		previous = current
	}
}

// The center-node endpoint restrictions apply ONLY when group IDs are
// supplied; without them the endpoint UUIDs are silently ignored, and no
// group condition appears either. Both ways are pinned.
func TestCenterNodeFilterOnlyWithGroupIDs(t *testing.T) {
	t.Parallel()
	withGroups, params, err := edgeExactSimilarityStatement(10, 0.6, nil, []string{"g1"}, "src-uuid", "tgt-uuid")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"n.uuid = $source_uuid",
		"m.uuid = $target_uuid",
		"e.group_id IN $group_ids",
	} {
		if !strings.Contains(withGroups, want) {
			t.Errorf("group-supplied statement must carry %q:\n%s", want, withGroups)
		}
	}
	if params["source_uuid"] != "src-uuid" || params["target_uuid"] != "tgt-uuid" {
		t.Errorf("endpoint parameters must bind inside the group-supplied branch, got %v", params)
	}

	withoutGroups, params, err := edgeExactSimilarityStatement(10, 0.6, nil, nil, "src-uuid", "tgt-uuid")
	if err != nil {
		t.Fatal(err)
	}
	for _, forbidden := range []string{
		"n.uuid = $source_uuid",
		"m.uuid = $target_uuid",
		"group_id IN",
	} {
		if strings.Contains(withoutGroups, forbidden) {
			t.Errorf("no-group statement must not carry %q (endpoint UUIDs are ignored without group IDs):\n%s", forbidden, withoutGroups)
		}
	}
	for _, key := range []string{"source_uuid", "target_uuid", "group_ids"} {
		if _, present := params[key]; present {
			t.Errorf("parameter %q must stay unbound without group IDs", key)
		}
	}
}

// An empty group-ID list and the singleton [""] list both normalize to
// "no group supplied": no group prefix in the fulltext query, no group
// membership condition, and the search runs on the view's graph key -
// for the default view that is the default graph.
func TestEmptyGroupListAndSingletonEmptyMeanDefaultGraph(t *testing.T) {
	t.Parallel()
	for name, groupIDs := range map[string][]string{
		"nil":       nil,
		"empty":     {},
		"singleton": {""},
	} {
		if got := normalizeSearchGroups(groupIDs); got != nil {
			t.Errorf("%s: normalizeSearchGroups = %v, want nil", name, got)
		}
	}
	if got := normalizeSearchGroups([]string{"g1"}); !slices.Equal(got, []string{"g1"}) {
		t.Errorf("a real group list must pass through, got %v", got)
	}
	for _, groupIDs := range [][]string{nil, {}, {""}} {
		searcher, exec := testSearcher(t, groupIDs, false)
		if _, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.6, nil); err != nil {
			t.Fatalf("%v: %v", groupIDs, err)
		}
		if len(exec.calls) != 1 {
			t.Fatalf("%v: dispatched %d statements, want 1", groupIDs, len(exec.calls))
		}
		call := exec.calls[0]
		if call.key != testDefaultKey {
			t.Errorf("%v: graph key %q, want the default %q", groupIDs, call.key, testDefaultKey)
		}
		if strings.Contains(call.query, "group_id IN") {
			t.Errorf("%v: no group condition may apply for a no-group list:\n%s", groupIDs, call.query)
		}
	}
	// The fulltext query carries no group prefix for a no-group list
	// (the unprefixed body keeps the pinned builder's leading space).
	if got := buildFulltextQuery("fox", normalizeSearchGroups([]string{""})); got != " (fox)" {
		t.Errorf("singleton [\"\"] must build the unprefixed query, got %q", got)
	}
}

// BFS expands over RELATES_TO|MENTIONS to exactly depth 3, keeps only
// RELATES_TO relationships, and returns unscored candidates; no origins
// means no dispatch at all.
func TestEdgeBFSQueryDepthIsThree(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, []string{"g1"}, false)
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodBFS, search.Query{}, 10, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 || len(exec.calls) != 0 {
		t.Fatalf("no origins must return nothing without dispatching, got %v candidates and %d calls", got, len(exec.calls))
	}
	exec.views = []map[string]any{{"uuid": "edge-1"}}
	got, err = searcher.EdgeCandidates(t.Context(), search.MethodBFS, search.Query{BFSOriginNodeUUIDs: []string{"origin"}}, 10, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(exec.calls) != 1 {
		t.Fatalf("dispatched %d statements, want 1", len(exec.calls))
	}
	query := exec.calls[0].query
	if !strings.Contains(query, "[:RELATES_TO|MENTIONS*1..3]") {
		t.Errorf("BFS must expand to exactly depth 3:\n%s", query)
	}
	if !strings.Contains(query, "WHERE type(e) = 'RELATES_TO'") {
		t.Errorf("BFS must keep only RELATES_TO relationships:\n%s", query)
	}
	if strings.Contains(query, "ORDER BY") {
		t.Errorf("BFS is unscored; no ORDER BY belongs in it:\n%s", query)
	}
	if len(got) != 1 || got[0].UUID != "edge-1" || got[0].Score != 0 {
		t.Errorf("BFS candidates = %v, want the unscored [edge-1 0]", got)
	}
}

// BM25 dispatches the fulltext statement with the plan workaround shape
// and the group prefix inside the query parameter; a query that
// sanitizes to empty skips dispatch entirely.
func TestBM25StatementAndEmptyShortCircuit(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, []string{"g1"}, false)
	if _, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "the and of"}, 10, 0, nil); err != nil {
		t.Fatal(err)
	}
	if len(exec.calls) != 0 {
		t.Fatalf("all-stopword query must not dispatch, got %d calls", len(exec.calls))
	}
	exec.views = []map[string]any{{"uuid": "edge-1", "score": 2.0}}
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "fox hen"}, 10, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(exec.calls) != 1 {
		t.Fatalf("dispatched %d statements, want 1", len(exec.calls))
	}
	call := exec.calls[0]
	if !strings.Contains(call.query, "CALL db.idx.fulltext.queryRelationships('RELATES_TO', $query)") {
		t.Errorf("BM25 must call the relationship fulltext index:\n%s", call.query)
	}
	if !strings.Contains(call.query, "WITH rel AS e, score, startNode(rel) AS n, endNode(rel) AS m") {
		t.Errorf("BM25 must use the endpoint-projection workaround:\n%s", call.query)
	}
	if !strings.Contains(call.query, "WHERE n:Entity AND m:Entity") {
		t.Errorf("BM25 must keep the label predicate of the replaced pattern:\n%s", call.query)
	}
	if !strings.Contains(call.query, "ORDER BY score DESC") {
		t.Errorf("BM25 must order by score descending:\n%s", call.query)
	}
	if call.params["query"] != `(@group_id:"g1") (fox | hen)` {
		t.Errorf("fulltext parameter = %#v, want the prefixed OR-joined body", call.params["query"])
	}
	if len(got) != 1 || got[0].UUID != "edge-1" || got[0].Score != 2 {
		t.Errorf("BM25 candidates = %v, want [edge-1 2]", got)
	}
}

// Construction rejects a missing executor or view and validates group
// IDs before any graph-key selection; a nil relationship-vector probe
// defaults to unsupported.
func TestNewFalkorSearcherValidation(t *testing.T) {
	t.Parallel()
	if _, err := NewFalkorSearcher(nil, fakeView{key: testDefaultKey}, nil, nil); err == nil {
		t.Error("nil executor must be rejected")
	} else if graphErr, ok := err.(*grapherr.Error); !ok || graphErr.Kind != grapherr.KindValidation {
		t.Errorf("want a validation error, got %v", err)
	}
	if _, err := NewFalkorSearcher(&fakeExecutor{}, nil, nil, nil); err == nil {
		t.Error("nil view must be rejected")
	}
	if _, err := NewFalkorSearcher(&fakeExecutor{}, fakeView{key: testDefaultKey}, []string{"bad group!"}, nil); err == nil {
		t.Error("an invalid group ID must be rejected")
	}
	searcher, err := NewFalkorSearcher(&fakeExecutor{}, fakeView{key: testDefaultKey}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if searcher.relVectors() {
		t.Error("a nil relationship-vector probe must default to unsupported")
	}
	// Unknown methods are validation errors; a filter with a value
	// operator without a date never dispatches.
	if _, err := searcher.EdgeCandidates(t.Context(), search.Method(9), search.Query{}, 10, 0, nil); err == nil {
		t.Error("unknown method must be rejected")
	}
	bad := &search.EdgeSearchFilter{CreatedAt: dateGroups(search.DateFilter{Op: search.DateEq})}
	if _, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "fox"}, 10, 0, bad); err == nil {
		t.Error("invalid filter must be rejected before dispatch")
	}
}
