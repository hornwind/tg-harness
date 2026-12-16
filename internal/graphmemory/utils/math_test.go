package utils

import (
	"cmp"
	"encoding/json"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"gonum.org/v1/gonum/floats"
)

// numericTolerance covers low-order-bit divergence between runtimes and from
// float32-derived inputs, the tolerance the math fixtures flag; tie ORDER is
// not covered by it and is always asserted exactly.
const numericTolerance = 1e-9

func almostEqual(a, b float64) bool {
	return math.Abs(a-b) <= numericTolerance
}

// minScoreFilter keeps score-order-confirmed entries at or above min,
// mirroring the caller-side post-filter the reference rerankers apply.
func minScoreFilter(scored []ScoredID, min float64) []ScoredID {
	kept := make([]ScoredID, 0, len(scored))
	for _, s := range scored {
		if s.Score >= min {
			kept = append(kept, s)
		}
	}
	return kept
}

type rrfDoc struct {
	RankConst float64 `json:"rank_const"`
	Cases     []struct {
		ID       string     `json:"id"`
		Lists    [][]string `json:"lists"`
		MinScore float64    `json:"min_score"`
		UUIDs    []string   `json:"expected_uuids"`
		Scores   []float64  `json:"expected_scores"`
	} `json:"cases"`
}

func loadRRFDoc(t *testing.T) rrfDoc {
	t.Helper()
	raw, err := os.ReadFile("../testdata/parity/math/rrf.json")
	if err != nil {
		t.Fatalf("read fixture: %s", err)
	}
	var doc rrfDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode fixture: %s", err)
	}
	return doc
}

func TestRRFScoreConstant(t *testing.T) {
	t.Parallel()
	doc := loadRRFDoc(t)
	if doc.RankConst != rrfRankConstant {
		t.Fatalf("fixture rank constant drifted: %v", doc.RankConst)
	}
	for _, c := range []struct {
		rank int
		want float64
	}{
		{0, 1},
		{1, 0.5},
		{2, 1.0 / 3.0},
		{9, 1.0 / 10.0},
		{99, 1.0 / 100.0},
	} {
		if got := RRFScore(c.rank); got != c.want {
			t.Errorf("RRFScore(%d) = %v, want %v", c.rank, got, c.want)
		}
	}
}

func TestFuseRRFTieOrder(t *testing.T) {
	t.Parallel()
	for _, c := range loadRRFDoc(t).Cases {
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			got := FuseRRF(c.Lists)
			kept := minScoreFilter(got, c.MinScore)
			if len(kept) != len(c.UUIDs) {
				t.Fatalf("after min_score %v: got %d ids, want %d", c.MinScore, len(kept), len(c.UUIDs))
			}
			for i, s := range kept {
				if s.ID != c.UUIDs[i] {
					t.Errorf("order mismatch at %d: got %s, want %s (tie order is exact)", i, s.ID, c.UUIDs[i])
				}
				if s.Score != c.Scores[i] {
					t.Errorf("score mismatch for %s: got %v, want %v (accumulation is bit-identical)", s.ID, s.Score, c.Scores[i])
				}
			}
		})
	}
}

type mmrDoc struct {
	DefaultLambda   float64 `json:"default_lambda"`
	DefaultMinScore float64 `json:"default_min_score"`
	Cases           []struct {
		ID               string               `json:"id"`
		Candidates       []string             `json:"candidates"`
		MmrLambda        float64              `json:"mmr_lambda"`
		MinScore         float64              `json:"min_score"`
		QueryVector      []float64            `json:"query_vector"`
		CandidateVectors map[string][]float64 `json:"candidate_vectors"`
		ExpectedUUIDs    []string             `json:"expected_uuids"`
		ExpectedScores   []float64            `json:"expected_scores"`
	} `json:"cases"`
}

func loadMMRDoc(t *testing.T) mmrDoc {
	t.Helper()
	raw, err := os.ReadFile("../testdata/parity/math/mmr.json")
	if err != nil {
		t.Fatalf("read fixture: %s", err)
	}
	var doc mmrDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode fixture: %s", err)
	}
	return doc
}

func TestMMROneShotAllPairsPenalty(t *testing.T) {
	t.Parallel()
	doc := loadMMRDoc(t)
	if doc.DefaultLambda != DefaultMMRLambda {
		t.Errorf("fixture default lambda drifted: %v", doc.DefaultLambda)
	}
	if doc.DefaultMinScore != -2 {
		t.Errorf("fixture default min_score drifted: %v", doc.DefaultMinScore)
	}
	for _, c := range doc.Cases {
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			cands := make([][]float64, len(c.Candidates))
			for i, id := range c.Candidates {
				cands[i] = c.CandidateVectors[id]
			}
			got, err := MMRScore(c.QueryVector, cands, c.MmrLambda)
			if err != nil {
				t.Fatal(err)
			}
			kept := minScoreFilter(got, c.MinScore)
			if len(kept) != len(c.ExpectedUUIDs) {
				t.Fatalf("after min_score %v: got %d ids, want %d", c.MinScore, len(kept), len(c.ExpectedUUIDs))
			}
			for i, id := range c.ExpectedUUIDs {
				wantID := strconv.Itoa(slices.Index(c.Candidates, id))
				if kept[i].ID != wantID {
					t.Errorf("order mismatch at %d: got candidate %s, want %s (%s)", i, kept[i].ID, wantID, id)
				}
				if !almostEqual(kept[i].Score, c.ExpectedScores[i]) {
					t.Errorf("score mismatch for %s: got %v, want %v", id, kept[i].Score, c.ExpectedScores[i])
				}
			}
		})
	}
	// One-shot proof: candidate 1's penalty includes its similarity to
	// candidate 2, which sits LATER in the input. A selected-set-grows loop
	// would leave candidate 1's penalty at 0 (only candidate 0 precedes it)
	// and its score at exactly 0, not -0.4.
	q := []float64{1, 0, 0}
	got, err := MMRScore(q, [][]float64{{1, 0, 0}, {0, 1, 0}, {0.6, 0.8, 0}}, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	byID := make(map[string]float64, len(got))
	for _, s := range got {
		byID[s.ID] = s.Score
	}
	if diff := math.Abs(byID["1"] + 0.4); diff > 1e-12 {
		t.Errorf("candidate 1 score %v: one-shot penalty must include the later candidate (want -0.4)", byID["1"])
	}
	wantOrder := []string{"0", "2", "1"}
	for i, id := range wantOrder {
		if got[i].ID != id {
			t.Errorf("order at %d: got %s, want %s", i, got[i].ID, id)
		}
	}
}

// referenceMMR scores with the former all-pairs matrix and Gonum's Max so
// the running-maximum implementation can be checked against it directly,
// including non-finite similarities and the zero diagonal.
func referenceMMR(query []float64, candidates [][]float64, lambda float64) []ScoredID {
	normed := make([][]float64, len(candidates))
	for i, c := range candidates {
		normed[i] = L2Normalize(c)
	}
	sim := make([][]float64, len(candidates))
	for i := range sim {
		sim[i] = make([]float64, len(candidates))
	}
	for i := 1; i < len(sim); i++ {
		for j := range i {
			s := floats.Dot(normed[i], normed[j])
			sim[i][j] = s
			sim[j][i] = s
		}
	}
	out := make([]ScoredID, len(candidates))
	for i := range candidates {
		out[i] = ScoredID{
			ID:    strconv.Itoa(i),
			Score: lambda*floats.Dot(query, normed[i]) + (lambda-1)*floats.Max(sim[i]),
		}
	}
	slices.SortStableFunc(out, func(a, b ScoredID) int {
		return cmp.Compare(b.Score, a.Score)
	})
	return out
}

// TestMMRMatchesQuadraticReference covers zero vectors, negative
// similarities, and NaN/Inf values whose pairwise similarities Gonum's
// Max ignores.
func TestMMRMatchesQuadraticReference(t *testing.T) {
	t.Parallel()
	nan, inf := math.NaN(), math.Inf(1)
	cases := []struct {
		name       string
		query      []float64
		candidates [][]float64
		lambda     float64
	}{
		{
			name:       "zero vectors",
			query:      []float64{1, 0},
			candidates: [][]float64{{0, 0}, {1, 0}, {0, 1}},
			lambda:     0.5,
		},
		{
			name:       "negative similarities",
			query:      []float64{1, 0},
			candidates: [][]float64{{1, 0}, {-1, 0}, {0, 1}},
			lambda:     0.5,
		},
		{
			name:       "nan candidate ignored by row max",
			query:      []float64{1, 0},
			candidates: [][]float64{{1, 0}, {nan, 0}, {0, 1}},
			lambda:     0.5,
		},
		{
			name:       "infinite candidate normalization",
			query:      []float64{1, 0},
			candidates: [][]float64{{inf, 0}, {1, 0}, {-1, 0}},
			lambda:     0.5,
		},
		{
			name:       "non-finite query",
			query:      []float64{inf, 0},
			candidates: [][]float64{{1, 0}, {0, 1}},
			lambda:     0.5,
		},
	}
	sameScore := func(a, b float64) bool {
		return a == b || math.IsNaN(a) && math.IsNaN(b)
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got, err := MMRScore(tc.query, tc.candidates, tc.lambda)
			if err != nil {
				t.Fatal(err)
			}
			want := referenceMMR(tc.query, tc.candidates, tc.lambda)
			if len(got) != len(want) {
				t.Fatalf("got %d results, want %d", len(got), len(want))
			}
			for i := range want {
				if got[i].ID != want[i].ID {
					t.Errorf("order at %d: got %s, want %s", i, got[i].ID, want[i].ID)
				}
				if !sameScore(got[i].Score, want[i].Score) {
					t.Errorf("score for %s: got %v, want %v", got[i].ID, got[i].Score, want[i].Score)
				}
			}
		})
	}
}

// TestMMRZeroDiagonalAndQueryScaling pins the non-negative penalty base
// (opposite vectors never produce a negative maximum), that the query is
// not normalized, and the exact stable order on tied scores.
func TestMMRZeroDiagonalAndQueryScaling(t *testing.T) {
	t.Parallel()
	got, err := MMRScore(
		[]float64{2, 0},
		[][]float64{{1, 0}, {0, 0}, {-1, 0}},
		0.5,
	)
	if err != nil {
		t.Fatal(err)
	}
	wantIDs := []string{"0", "1", "2"}
	wantScores := []float64{1, 0, -1}
	for i := range wantIDs {
		if got[i].ID != wantIDs[i] {
			t.Errorf("order at %d: got %s, want %s", i, got[i].ID, wantIDs[i])
		}
		if got[i].Score != wantScores[i] {
			t.Errorf("score for %s: got %v, want %v", got[i].ID, got[i].Score, wantScores[i])
		}
	}
}

func TestMMRTieOrderStable(t *testing.T) {
	t.Parallel()
	// candidates 0 and 2 are identical vectors, so their scores tie exactly
	// and the sort must keep the earlier candidate first
	got, err := MMRScore([]float64{1, 0}, [][]float64{{0, 1}, {1, 0}, {0, 1}}, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	wantIDs := []string{"1", "0", "2"}
	for i, id := range wantIDs {
		if got[i].ID != id {
			t.Fatalf("tie order unstable: position %d got candidate %s, want %s", i, got[i].ID, id)
		}
	}
	if got[1].Score != got[2].Score {
		t.Errorf("identical candidates must tie exactly: %v vs %v", got[1].Score, got[2].Score)
	}
	if got, err := MMRScore(nil, nil, DefaultMMRLambda); err != nil || len(got) != 0 {
		t.Errorf("zero candidates: got (%v, %v), want empty result and no error", got, err)
	}
}

type cosineDoc struct {
	Tolerance string `json:"numeric_tolerance"`
	Cases     []struct {
		ID       string    `json:"id"`
		Left     []float64 `json:"left"`
		Right    []float64 `json:"right"`
		Expected *float64  `json:"expected"`
		Err      *string   `json:"error"`
	} `json:"cases"`
}

func loadCosineDoc(t *testing.T) cosineDoc {
	t.Helper()
	raw, err := os.ReadFile("../testdata/parity/math/cosine.json")
	if err != nil {
		t.Fatalf("read fixture: %s", err)
	}
	var doc cosineDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode fixture: %s", err)
	}
	return doc
}

func TestCosineAgainstFixtures(t *testing.T) {
	t.Parallel()
	doc := loadCosineDoc(t)
	for _, c := range doc.Cases {
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			got, err := CosineSimilarity(c.Left, c.Right)
			if c.Err != nil {
				if err == nil {
					t.Fatalf("expected a dimension error, got %v", got)
				}
				if !strings.Contains(err.Error(), "different lengths") {
					t.Errorf("error is not actionable: %s", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !almostEqual(got, *c.Expected) {
				t.Errorf("cosine = %v, want %v (tolerance: %s)", got, *c.Expected, doc.Tolerance)
			}
		})
	}
	// zero-length vectors score 0 instead of dividing by zero; an empty
	// vector against a non-empty one stays a length mismatch
	got, err := CosineSimilarity(nil, nil)
	if err != nil || got != 0 {
		t.Errorf("nil vectors: got (%v, %v), want (0, no error)", got, err)
	}
	got, err = CosineSimilarity([]float64{}, []float64{})
	if err != nil || got != 0 {
		t.Errorf("empty vectors: got (%v, %v), want (0, no error)", got, err)
	}
	if _, err := CosineSimilarity([]float64{1}, nil); err == nil {
		t.Error("expected a length-mismatch error for an empty/non-empty pair")
	}
}
