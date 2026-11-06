package driver

import (
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// Score oracle. The approximate path receives the raw cosine distance in
// the score column and converts caller-side with (2 - d) / 2, so known
// vectors land on the similarity scale as identical -> 1.0, orthogonal ->
// 0.5, opposed -> 0.0, in descending order. The floor sits below zero
// only so the strict threshold cannot hide the opposed vector; the exact
// path computes the same scale server-side.
func TestScoreOracleAnnAndExactPaths(t *testing.T) {
	t.Parallel()
	const floorBelowZero = -1.0
	annExec := &embeddingRowsExecutor{sets: [][]map[string]any{{
		{"uuid": "identical", "score": 0.0},
		{"uuid": "orthogonal", "score": 1.0},
		{"uuid": "opposed", "score": 2.0},
	}}}
	searcher, err := NewFalkorSearcher(annExec, fakeView{key: testDefaultKey}, []string{"g1"}, func() bool { return true })
	if err != nil {
		t.Fatalf("NewFalkorSearcher: %v", err)
	}
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 3, floorBelowZero, nil)
	if err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	want := []search.Candidate{
		{UUID: "identical", Score: 1.0},
		{UUID: "orthogonal", Score: 0.5},
		{UUID: "opposed", Score: 0.0},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("approximate candidates = %v, want the similarity scale %v", got, want)
	}

	exactExec := &fakeExecutor{}
	exactSearcher, err := NewFalkorSearcher(exactExec, fakeView{key: testDefaultKey}, []string{"g1"}, func() bool { return true })
	if err != nil {
		t.Fatalf("NewFalkorSearcher: %v", err)
	}
	filter := &search.EdgeSearchFilter{EdgeTypes: []string{"RELATES_TO"}}
	if _, err := exactSearcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 3, 0.6, filter); err != nil {
		t.Fatalf("EdgeCandidates exact: %v", err)
	}
	if len(exactExec.calls) != 1 {
		t.Fatalf("dispatched %d exact statements, want 1", len(exactExec.calls))
	}
	call := exactExec.calls[0]
	if !strings.Contains(call.query, "(2 - vec.cosineDistance(e.fact_embedding, vecf32($search_vector)))/2 AS score") {
		t.Errorf("exact scan must score on the same similarity scale server-side:\n%s", call.query)
	}
	if !strings.Contains(call.query, "WHERE score > $min_score") {
		t.Errorf("exact scan must apply the strict threshold server-side:\n%s", call.query)
	}
	if call.params["min_score"] != 0.6 {
		t.Errorf("min_score = %v, want the caller's threshold", call.params["min_score"])
	}
}

// The similarity surface compares strictly: a candidate whose transformed
// score equals the minimum is excluded, while a score just above it
// survives.
func TestSimilarityThresholdStrictEqualityExcluded(t *testing.T) {
	t.Parallel()
	const minScore = 0.5
	exec := &embeddingRowsExecutor{sets: [][]map[string]any{{
		{"uuid": "above", "score": 0.5},
		{"uuid": "equal", "score": 1.0},
	}}}
	searcher, err := NewFalkorSearcher(exec, fakeView{key: testDefaultKey}, []string{"g1"}, func() bool { return true })
	if err != nil {
		t.Fatalf("NewFalkorSearcher: %v", err)
	}
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 3, minScore, nil)
	if err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	want := []search.Candidate{{UUID: "above", Score: 0.75}}
	if !slices.Equal(got, want) {
		t.Fatalf("candidates = %v, want only the score strictly above the minimum %v", got, want)
	}
}

// The reranker distance surface keeps equality: RankByDistance retains an
// entry whose score equals the minimum, unlike the strict similarity
// threshold above, and still drops lower scores.
func TestRankByDistanceKeepsEqualityAtMinScore(t *testing.T) {
	t.Parallel()
	const minScore = 1.0
	exec := &embeddingRowsExecutor{sets: [][]map[string]any{{
		{"uuid": "neighbor", "score": int64(1)},
	}}}
	ranker, err := NewProductionDistances(exec, fakeView{key: testDefaultKey})
	if err != nil {
		t.Fatalf("NewProductionDistances: %v", err)
	}
	ranked, err := ranker.RankByDistance(t.Context(), []string{"center", "neighbor", "unreachable"}, "center", minScore)
	if err != nil {
		t.Fatalf("RankByDistance: %v", err)
	}
	want := []utils.ScoredID{
		{ID: "center", Score: 10},
		{ID: "neighbor", Score: 1},
	}
	if !slices.Equal(ranked, want) {
		t.Fatalf("ranked = %+v, want the equality entry kept and the unreachable dropped %+v", ranked, want)
	}
}
