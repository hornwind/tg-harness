package search

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"testing"
)

// The pinned recipe value carries exactly the upstream definition: the
// two-method set in the upstream task-build order (fulltext first, then
// similarity), the edge scope, the RRF reranker, and a zero
// reranker-min-score (the upstream reranker_min_score default of 0).
func TestEdgeHybridRRFMethodSet(t *testing.T) {
	t.Parallel()
	if !slices.Equal(EdgeHybridRRF.Methods, []Method{MethodBM25, MethodCosineSimilarity}) {
		t.Errorf("methods = %v, want [bm25 cosine_similarity] in the upstream task order", EdgeHybridRRF.Methods)
	}
	if EdgeHybridRRF.Scope != ScopeEdge {
		t.Errorf("scope = %v, want ScopeEdge", EdgeHybridRRF.Scope)
	}
	if EdgeHybridRRF.Reranker != RerankerRRF {
		t.Errorf("reranker = %v, want RerankerRRF", EdgeHybridRRF.Reranker)
	}
	if EdgeHybridRRF.Name != "edge-hybrid-search-rrf" {
		t.Errorf("name = %q, want the upstream recipe name", EdgeHybridRRF.Name)
	}
	if EdgeHybridRRF.RerankerMinScore != 0 {
		t.Errorf("reranker min score = %v, want the upstream default 0", EdgeHybridRRF.RerankerMinScore)
	}
}

// Limit 10 is DEFAULT_SEARCH_LIMIT (search_config.py:26) and min score
// 0.6 is DEFAULT_MIN_SCORE (search_utils.py:65): neither lives in the
// upstream recipe definition, both are pinned here. These literals
// ground the budget test's derivation from EdgeHybridRRF.Limit.
func TestEdgeHybridRRFPinnedValues(t *testing.T) {
	t.Parallel()
	if EdgeHybridRRF.Limit != 10 {
		t.Errorf("Limit = %d, want 10 (DEFAULT_SEARCH_LIMIT)", EdgeHybridRRF.Limit)
	}
	if EdgeHybridRRF.MinScore != 0.6 {
		t.Errorf("MinScore = %v, want 0.6 (DEFAULT_MIN_SCORE)", EdgeHybridRRF.MinScore)
	}
}

// The recipe value is never written back: a deep copy taken before any
// run equals the shared value afterward, and two concurrent runs of the
// same value produce byte-equal snapshots - each run also re-checks the
// value against the copy taken before the concurrent phase.
func TestRecipeValueNeverMutated(t *testing.T) {
	t.Parallel()
	fake := &fakeSearcher{responses: map[Method][]Candidate{
		MethodBM25:             candidatesOf("e1", "e2"),
		MethodCosineSimilarity: candidatesOf("e2", "e3"),
	}}
	q := Query{Text: "alice", Embedding: testVector(4)}
	before := cloneRecipe(EdgeHybridRRF)

	// Sequential baseline: the concurrent snapshots compare against its
	// bytes, so the two runs are byte-equal to each other transitively.
	baseline, err := Run(t.Context(), fake, EdgeHybridRRF, q, nil)
	if err != nil {
		t.Fatal(err)
	}
	want, err := json.Marshal(baseline)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(EdgeHybridRRF, before) {
		t.Fatal("the shared recipe value changed during the baseline run")
	}

	for i := range 2 {
		t.Run(fmt.Sprintf("concurrent-%d", i), func(t *testing.T) {
			t.Parallel()
			got, err := Run(t.Context(), fake, EdgeHybridRRF, q, nil)
			if err != nil {
				t.Fatal(err)
			}
			snapshot, err := json.Marshal(got)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(snapshot, want) {
				t.Errorf("concurrent run snapshot %s, want the baseline bytes %s", snapshot, want)
			}
			if !reflect.DeepEqual(EdgeHybridRRF, before) {
				t.Errorf("the shared recipe value changed during a concurrent run")
			}
		})
	}
}
