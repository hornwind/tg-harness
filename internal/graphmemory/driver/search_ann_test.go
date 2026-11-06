package driver

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// An unfiltered node similarity query takes the approximate Entity vector
// index regardless of relationship-vector support: the node index is a
// readiness requirement, not a server capability. The statement carries
// the label and property, k equal to the candidate budget, no group
// membership condition (graph-key-redundant under routing), and no cosine
// distance function. The raw distances convert to the similarity scale
// and the minimum applies after the transform.
func TestProductionNodeSimilarityUsesHNSWWhenEligible(t *testing.T) {
	t.Parallel()
	for name, relVectors := range map[string]bool{"rel-supported": true, "rel-unsupported": false} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			searcher, exec := testSearcher(t, []string{"g1"}, relVectors)
			exec.views = []map[string]any{
				{"uuid": "identical", "score": 0.0},
				{"uuid": "orthogonal", "score": 1.0},
				{"uuid": "opposite", "score": 2.0},
			}
			got, err := searcher.NodeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 7, 0.6, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(exec.calls) != 1 {
				t.Fatalf("dispatched %d statements, want 1", len(exec.calls))
			}
			call := exec.calls[0]
			if !strings.Contains(call.query, "db.idx.vector.queryNodes('Entity', 'name_embedding'") {
				t.Errorf("query must call the Entity name vector index:\n%s", call.query)
			}
			if strings.Contains(call.query, "vec.cosineDistance") {
				t.Errorf("eligible query must not run the exact cosine scan:\n%s", call.query)
			}
			if strings.Contains(call.query, "group_id IN") {
				t.Errorf("group membership condition must be omitted on the approximate path:\n%s", call.query)
			}
			if call.params["k"] != 7 {
				t.Errorf("k = %v, want the candidate budget 7", call.params["k"])
			}
			// distance 0 -> similarity 1 survives 0.6; distances 1 and 2
			// (0.5, 0) are postfiltered away.
			if len(got) != 1 || got[0].UUID != "identical" || got[0].Score != 1 {
				t.Errorf("candidates = %v, want the transformed survivor [identical 1]", got)
			}
		})
	}
	// A typed-nil filter is a no-fields-set filter: still eligible.
	searcher, exec := testSearcher(t, nil, false)
	if _, err := searcher.NodeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 7, 0, (*search.NodeSearchFilter)(nil)); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(exec.calls[0].query, "db.idx.vector.queryNodes('Entity', 'name_embedding'") {
		t.Fatalf("typed-nil filter must stay on the approximate path:\n%s", exec.calls[0].query)
	}
}

// Any set node filter field keeps the exact brute-force scan, whose WHERE
// applies the filter server-side.
func TestProductionNodeSimilarityFilterStaysExact(t *testing.T) {
	t.Parallel()
	searcher, exec := testSearcher(t, []string{"g1"}, true)
	filter := &search.NodeSearchFilter{NodeLabels: []string{"Person"}}
	if _, err := searcher.NodeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 7, 0.6, filter); err != nil {
		t.Fatal(err)
	}
	call := exec.calls[0]
	if strings.Contains(call.query, "db.idx.vector.queryNodes") {
		t.Fatalf("filtered query must not use the vector index:\n%s", call.query)
	}
	for _, want := range []string{
		"MATCH (n:Entity)",
		"vec.cosineDistance(n.name_embedding, vecf32($search_vector))",
		"n:Person",
		"n.group_id IN $group_ids",
	} {
		if !strings.Contains(call.query, want) {
			t.Fatalf("exact node similarity statement missing %q:\n%s", want, call.query)
		}
	}
}

// Community similarity has no filter surface, so it always takes the
// approximate Community vector index, group-scoped or not: the group
// membership condition is graph-key-redundant under per-graph routing.
func TestProductionCommunitySimilarityAlwaysUsesHNSW(t *testing.T) {
	t.Parallel()
	for name, groups := range map[string][]string{"group-scoped": {"g1"}, "no-group": nil} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			searcher, exec := testSearcher(t, groups, false)
			exec.views = []map[string]any{{"uuid": "c1", "score": 0.5}}
			got, err := searcher.CommunityCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 9, 0.5)
			if err != nil {
				t.Fatal(err)
			}
			if len(exec.calls) != 1 {
				t.Fatalf("dispatched %d statements, want 1", len(exec.calls))
			}
			call := exec.calls[0]
			if !strings.Contains(call.query, "db.idx.vector.queryNodes('Community', 'name_embedding'") {
				t.Fatalf("query must call the Community name vector index:\n%s", call.query)
			}
			if strings.Contains(call.query, "vec.cosineDistance") {
				t.Fatalf("community similarity must not run the exact cosine scan:\n%s", call.query)
			}
			if strings.Contains(call.query, "group_id IN") {
				t.Fatalf("group membership condition must be omitted on the approximate path:\n%s", call.query)
			}
			if call.params["k"] != 9 {
				t.Fatalf("k = %v, want the candidate budget 9", call.params["k"])
			}
			// distance 0.5 -> similarity 0.75 survives 0.5.
			if len(got) != 1 || got[0].UUID != "c1" || got[0].Score != 0.75 {
				t.Fatalf("candidates = %v, want the transformed survivor [c1 0.75]", got)
			}
		})
	}
}
