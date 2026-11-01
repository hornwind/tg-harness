package graphmemory

import (
	"slices"
	"strings"
	"testing"
)

// The ingestion dedup similarity query is group-scoped with no filter
// fields, so its dispatch selects the approximate Entity vector index:
// the statement carries the label and property, k equal to the candidate
// budget, no group membership condition and no cosine distance function.
func TestNodeSimilarityDispatchSelectsAnnForEligibleQueries(t *testing.T) {
	t.Parallel()
	query, params, exact := nodeSimilarityDispatch(true, make([]float32, 4), "g1", 15, 0.6)
	if exact {
		t.Fatal("an eligible query must not take the exact path")
	}
	for _, want := range []string{
		"db.idx.vector.queryNodes('Entity', 'name_embedding'",
		"$k, vecf32($search_vector)",
		"labels(n) AS labels",
		"properties(n) AS attributes",
		"score AS score",
	} {
		if !strings.Contains(query, want) {
			t.Fatalf("approximate statement missing %q:\n%s", want, query)
		}
	}
	if strings.Contains(query, "group_id IN") || strings.Contains(query, "vec.cosineDistance") {
		t.Fatalf("the approximate statement must omit the group condition and the exact scoring:\n%s", query)
	}
	if params["k"] != 15 {
		t.Fatalf("k = %v, want the caller's candidate budget", params["k"])
	}
	if _, present := params["group_ids"]; present {
		t.Fatalf("the approximate path must not bind group IDs: %v", params)
	}
	if _, present := params["min_score"]; present {
		t.Fatalf("the minimum applies after retrieval on the approximate path: %v", params)
	}
	vector, ok := params["search_vector"].([]float32)
	if !ok || len(vector) != 4 {
		t.Fatalf("search vector param = %T, want the raw four-element query vector", params["search_vector"])
	}
}

// The exact scan stays the filtered/fallback dispatch: the group
// membership condition and minimum score apply inside the statement and
// the brute-force scan scores with the cosine distance function.
func TestNodeSimilarityDispatchKeepsExactFallback(t *testing.T) {
	t.Parallel()
	query, params, exact := nodeSimilarityDispatch(false, make([]float32, 4), "g1", 15, 0.6)
	if !exact {
		t.Fatal("an ineligible query must take the exact path")
	}
	for _, want := range []string{
		"MATCH (n:Entity)",
		"WHERE n.group_id IN $group_ids",
		"vec.cosineDistance",
		"WHERE score > $min_score",
		"LIMIT $limit",
	} {
		if !strings.Contains(query, want) {
			t.Fatalf("exact statement missing %q:\n%s", want, query)
		}
	}
	if !slices.Equal(params["group_ids"].([]string), []string{"g1"}) {
		t.Fatalf("group ids param = %v, want the query's group", params["group_ids"])
	}
	if params["limit"] != 15 || params["min_score"] != 0.6 {
		t.Fatalf("params = %v, want the limit and minimum threaded", params)
	}
}

// Approximate rows carry the raw index distance in the score column: the
// monotonic transform to the similarity scale runs client-side, the
// minimum applies strictly after it, and the server's order survives.
func TestKeepRowsAboveSimilarityPostfilter(t *testing.T) {
	t.Parallel()
	rows := []map[string]any{
		{"uuid": "near", "score": 0.0},
		{"uuid": "boundary", "score": 1.0},
		{"uuid": "far", "score": 2.0},
	}
	kept, err := keepRowsAboveSimilarity(rows, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	// distance 0 -> similarity 1 survives; distance 1 -> exactly 0.5 is
	// not strictly above; distance 2 -> 0 drops out.
	if len(kept) != 1 || kept[0]["uuid"] != "near" {
		t.Fatalf("kept = %v, want only [near]", kept)
	}
	if _, err := keepRowsAboveSimilarity([]map[string]any{{"uuid": "bad", "score": "x"}}, 0); err == nil {
		t.Fatal("a non-numeric score column must fail decoding")
	}
}

// The pinned client types integer score cells as int64 (VALUE_INTEGER) and
// hand-built rows may carry int: the postfilter must read every numeric
// shape the search path's rowFloat accepts, not float64 alone, or one
// integer-typed score fails the whole ingestion dedup query.
func TestKeepRowsAboveSimilarityReadsIntegerDistances(t *testing.T) {
	t.Parallel()
	rows := []map[string]any{
		{"uuid": "float", "score": 0.5},
		{"uuid": "int64", "score": int64(0)},
		{"uuid": "int", "score": 0},
		{"uuid": "far", "score": int64(2)},
	}
	kept, err := keepRowsAboveSimilarity(rows, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	// Similarity is 1 - distance/2: 0.5 -> 0.75 and 0 -> 1 survive the
	// 0.5 minimum; 2 -> 0 drops out.
	got := make([]string, 0, len(kept))
	for _, row := range kept {
		got = append(got, row["uuid"].(string))
	}
	if !slices.Equal(got, []string{"float", "int64", "int"}) {
		t.Fatalf("kept = %v, want the float and integer distances above the minimum", got)
	}
	if _, err := keepRowsAboveSimilarity([]map[string]any{{"uuid": "none"}}, 0); err == nil {
		t.Fatal("a missing score column must fail decoding")
	}
}
