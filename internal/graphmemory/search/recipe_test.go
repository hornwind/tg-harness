package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"slices"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// fakeCall records one EdgeCandidates invocation.
type fakeCall struct {
	method   Method
	query    Query
	limit    int
	minScore float64
	filter   *EdgeSearchFilter
}

// fakeSearcher answers EdgeCandidates from per-method scripted responses
// and records every call. The same response replays on every call for a
// method, so concurrent runs against one fake stay deterministic. It is
// safe for concurrent use.
type fakeSearcher struct {
	mu        sync.Mutex
	calls     []fakeCall
	responses map[Method][]Candidate
	errs      map[Method]error
}

func (f *fakeSearcher) EdgeCandidates(_ context.Context, method Method, q Query, limit int, minScore float64, filter *EdgeSearchFilter) ([]Candidate, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, fakeCall{method: method, query: q, limit: limit, minScore: minScore, filter: filter})
	if err, ok := f.errs[method]; ok {
		return nil, err
	}
	return slices.Clone(f.responses[method]), nil
}

// allCalls returns every recorded call in recording order.
func (f *fakeSearcher) allCalls() []fakeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.calls)
}

// callsFor returns the recorded calls of one method in recording order.
func (f *fakeSearcher) callsFor(method Method) []fakeCall {
	var out []fakeCall
	for _, call := range f.allCalls() {
		if call.method == method {
			out = append(out, call)
		}
	}
	return out
}

// requestedBudgets maps each invoked method to the candidate budget of
// its first recorded call.
func (f *fakeSearcher) requestedBudgets() map[Method]int {
	f.mu.Lock()
	defer f.mu.Unlock()
	budgets := make(map[Method]int, len(f.calls))
	for _, call := range f.calls {
		if _, seen := budgets[call.method]; !seen {
			budgets[call.method] = call.limit
		}
	}
	return budgets
}

// candidatesOf builds an ordered candidate list from UUIDs; per-method
// scores are irrelevant to fusion, which consumes rank order only.
func candidatesOf(uuids ...string) []Candidate {
	out := make([]Candidate, len(uuids))
	for i, uuid := range uuids {
		out[i] = Candidate{UUID: uuid}
	}
	return out
}

// cloneRecipe deep-copies a recipe so a before/after comparison detects
// any write-back into the shared value.
func cloneRecipe(r Recipe) Recipe {
	return Recipe{
		Name:             r.Name,
		Scope:            r.Scope,
		Methods:          slices.Clone(r.Methods),
		Reranker:         r.Reranker,
		Limit:            r.Limit,
		MinScore:         r.MinScore,
		RerankerMinScore: r.RerankerMinScore,
		MMRLambda:        r.MMRLambda,
	}
}

type rrfDoc struct {
	Cases []struct {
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

// Each method receives the recipe limit doubled as its candidate budget -
// the upstream search call sites pass 2 * limit to every method.
func TestRecipeCandidateBudgetTwoTimesLimit(t *testing.T) {
	t.Parallel()
	fake := &fakeSearcher{responses: map[Method][]Candidate{
		MethodBM25:             candidatesOf("b1"),
		MethodCosineSimilarity: candidatesOf("c1"),
	}}
	if _, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, nil); err != nil {
		t.Fatal(err)
	}
	want := 2 * EdgeHybridRRF.Limit
	if want != 20 {
		t.Fatalf("2 * EdgeHybridRRF.Limit = %d, want the literal 20 (Limit is pinned to 10)", want)
	}
	budgets := fake.requestedBudgets()
	if len(budgets) != 2 {
		t.Fatalf("%d methods invoked, want both bm25 and cosine_similarity", len(budgets))
	}
	for method, got := range budgets {
		if got != want {
			t.Errorf("%v budget = %d, want %d", method, got, want)
		}
	}
}

// A UUID ranked by both methods fuses into ONE entry carrying the summed
// reciprocal-rank score, ordered ahead of the single-list survivor.
func TestRecipeUUIDDedup(t *testing.T) {
	t.Parallel()
	fake := &fakeSearcher{responses: map[Method][]Candidate{
		MethodBM25:             candidatesOf("shared", "bm25-only"),
		MethodCosineSimilarity: candidatesOf("shared"),
	}}
	got, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []Candidate{
		{UUID: "shared", Score: 2},     // rank 1 in both lists: 1 + 1
		{UUID: "bm25-only", Score: .5}, // rank 2 in the bm25 list
	}
	if !slices.EqualFunc(got, want, func(a, b Candidate) bool {
		return a.UUID == b.UUID && a.Score == b.Score
	}) {
		t.Errorf("fused candidates = %v, want %v", got, want)
	}
	var sharedCount int
	for _, candidate := range got {
		if candidate.UUID == "shared" {
			sharedCount++
		}
	}
	if sharedCount != 1 {
		t.Errorf("shared UUID must appear exactly once, got %d occurrences in %v", sharedCount, got)
	}
}

// The final limit truncates the fused list to the recipe limit, keeping
// the highest fused scores in rank order.
func TestRecipeFinalLimitApplied(t *testing.T) {
	t.Parallel()
	var twelve []string
	for i := range 12 {
		twelve = append(twelve, fmt.Sprintf("m%02d", i))
	}
	fake := &fakeSearcher{responses: map[Method][]Candidate{
		MethodBM25: candidatesOf(twelve...),
	}}
	got, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != EdgeHybridRRF.Limit {
		t.Fatalf("%d candidates returned, want the recipe limit %d", len(got), EdgeHybridRRF.Limit)
	}
	for i, candidate := range got {
		wantUUID := fmt.Sprintf("m%02d", i)
		if candidate.UUID != wantUUID || candidate.Score != utils.RRFScore(i) {
			t.Errorf("candidate %d = {%s %v}, want {%s %v} (rank order preserved)", i, candidate.UUID, candidate.Score, wantUUID, utils.RRFScore(i))
		}
	}
}

// Tied fused scores keep first-seen order, reproducibly: the bm25
// singleton was seen first, so it leads. A UUID-ascending final sort
// would emit the opposite order and diverge from upstream on ties.
func TestRecipeDeterministicTieOrder(t *testing.T) {
	t.Parallel()
	newFake := func() *fakeSearcher {
		return &fakeSearcher{responses: map[Method][]Candidate{
			MethodBM25:             candidatesOf("zz-bm25-first"),
			MethodCosineSimilarity: candidatesOf("aa-cosine-second"),
		}}
	}
	want := []string{"zz-bm25-first", "aa-cosine-second"}
	var previous []Candidate
	for run := range 2 {
		fake := newFake()
		got, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 2 || got[0].UUID != want[0] || got[1].UUID != want[1] {
			t.Fatalf("run %d order = %v, want %v (first-seen, not UUID-ascending)", run, got, want)
		}
		if got[0].Score != 1 || got[1].Score != 1 {
			t.Errorf("run %d: singleton ties must both score 1, got %v", run, got)
		}
		if run > 0 && !slices.Equal(previous, got) {
			t.Errorf("run %d output %v differs from previous run %v", run, got, previous)
		}
		previous = got
	}
}

// The fused output matches the parity fixtures exactly: UUID order and
// fused scores are bit-identical, and the fixture min_score drops fused
// entries below the threshold through RerankerMinScore before the final
// limit. Two-list cases map list 0 to bm25 and list 1 to cosine; the
// recipe always runs exactly two methods, so other case shapes are not
// exercised through this layer.
func TestRecipeFusionMatchesParityFixtures(t *testing.T) {
	t.Parallel()
	for _, c := range loadRRFDoc(t).Cases {
		if len(c.Lists) != 2 {
			continue
		}
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			fake := &fakeSearcher{responses: map[Method][]Candidate{
				MethodBM25:             candidatesOf(c.Lists[0]...),
				MethodCosineSimilarity: candidatesOf(c.Lists[1]...),
			}}
			recipe := EdgeHybridRRF
			recipe.RerankerMinScore = c.MinScore
			got, err := Run(t.Context(), fake, recipe, Query{Text: "fixture", Embedding: testVector(4)}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(c.UUIDs) {
				t.Fatalf("after min_score %v: %d candidates, want %d (%v)", c.MinScore, len(got), len(c.UUIDs), got)
			}
			for i, candidate := range got {
				if candidate.UUID != c.UUIDs[i] {
					t.Errorf("order mismatch at %d: got %s, want %s (tie order is exact)", i, candidate.UUID, c.UUIDs[i])
				}
				if candidate.Score != c.Scores[i] {
					t.Errorf("fused score for %s = %v, want %v (accumulation is bit-identical)", candidate.UUID, candidate.Score, c.Scores[i])
				}
			}
		})
	}
}

// One failing method fails the whole recipe: the error comes back
// verbatim, no partial fusion runs, and the started sibling still runs
// to completion.
func TestRecipeMethodErrorFailsWhole(t *testing.T) {
	t.Parallel()
	boom := errors.New("falkordb fulltext query refused: index RELATES_TO missing; build indices before searching")
	fake := &fakeSearcher{
		responses: map[Method][]Candidate{MethodCosineSimilarity: candidatesOf("c1")},
		errs:      map[Method]error{MethodBM25: boom},
	}
	got, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, nil)
	if got != nil {
		t.Errorf("candidates = %v, want nil on error (no partial fusion)", got)
	}
	if !errors.Is(err, boom) {
		t.Fatalf("error = %v, want the bm25 failure verbatim", err)
	}
	if len(fake.callsFor(MethodCosineSimilarity)) != 1 {
		t.Errorf("the started cosine sibling must still run, got %d calls", len(fake.callsFor(MethodCosineSimilarity)))
	}
}

// An empty candidate union returns an empty result without error.
func TestRecipeEmptyCandidateUnion(t *testing.T) {
	t.Parallel()
	fake := &fakeSearcher{}
	got, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Errorf("candidates = %v, want empty", got)
	}
}

// The filter passes through to every method untouched: a populated
// filter arrives as the same value, and the nil (no-fields-set,
// HNSW-eligible) shape arrives as nil - ingestion edge-dedup needs both.
func TestRecipeFilterForwarded(t *testing.T) {
	t.Parallel()
	methods := []Method{MethodBM25, MethodCosineSimilarity}
	filter := &EdgeSearchFilter{EdgeSourceNodeUUIDs: []string{"src-1"}}
	filtered := &fakeSearcher{}
	if _, err := Run(t.Context(), filtered, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, filter); err != nil {
		t.Fatal(err)
	}
	for _, method := range methods {
		calls := filtered.callsFor(method)
		if len(calls) != 1 {
			t.Fatalf("%v: %d calls, want 1", method, len(calls))
		}
		if calls[0].filter != filter {
			t.Errorf("%v: filter %v forwarded, want the caller's filter value", method, calls[0].filter)
		}
	}
	unfiltered := &fakeSearcher{}
	if _, err := Run(t.Context(), unfiltered, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, nil); err != nil {
		t.Fatal(err)
	}
	for _, method := range methods {
		calls := unfiltered.callsFor(method)
		if len(calls) != 1 || calls[0].filter != nil {
			t.Errorf("%v: unfiltered call must forward a nil filter, got %d calls, filter %v", method, len(calls), calls)
		}
	}
}

// The blank-query short-circuit lives at the public search entry, which
// returns before any embedding request; this layer forwards the empty
// text to the fulltext method regardless, and the searcher decides what
// an empty sanitized query returns.
func TestRecipeEmptyTextStillRunsFulltextMethod(t *testing.T) {
	t.Parallel()
	fake := &fakeSearcher{}
	if _, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "", Embedding: testVector(4)}, nil); err != nil {
		t.Fatal(err)
	}
	calls := fake.callsFor(MethodBM25)
	if len(calls) != 1 {
		t.Fatalf("%d fulltext calls, want 1 (no recipe-layer text re-check)", len(calls))
	}
	if calls[0].query.Text != "" {
		t.Errorf("fulltext received text %q, want the caller's empty text", calls[0].query.Text)
	}
}

// The recipe holds no embedder seam: the searcher is the only dependency
// it touches, and the cosine method receives the caller-provided
// embedding unchanged as its query vector - no embedding request happens
// inside the recipe.
func TestRecipeUsesCallerEmbedding(t *testing.T) {
	t.Parallel()
	vector := testVector(4)
	fake := &fakeSearcher{}
	if _, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "alice", Embedding: vector}, nil); err != nil {
		t.Fatal(err)
	}
	all := fake.allCalls()
	if len(all) != 2 {
		t.Fatalf("%d searcher calls total, want exactly the two methods (no other seam exists)", len(all))
	}
	var cosine []fakeCall
	for _, call := range all {
		if call.method == MethodCosineSimilarity {
			cosine = append(cosine, call)
		}
	}
	if len(cosine) != 1 || !slices.Equal(cosine[0].query.Embedding, vector) {
		t.Errorf("cosine query vector = %v, want the caller-provided embedding %v", cosine, vector)
	}
}

// The recipe's score threshold routes to the similarity method only, as
// the upstream sim_min_score does; fulltext and BFS carry no threshold.
func TestRecipeMinScoreRouting(t *testing.T) {
	t.Parallel()
	fake := &fakeSearcher{}
	if _, err := Run(t.Context(), fake, EdgeHybridRRF, Query{Text: "alice", Embedding: testVector(4)}, nil); err != nil {
		t.Fatal(err)
	}
	bm25 := fake.callsFor(MethodBM25)
	cosine := fake.callsFor(MethodCosineSimilarity)
	if len(bm25) != 1 || bm25[0].minScore != 0 {
		t.Errorf("bm25 min score = %v (calls %v), want 0 (fulltext has no threshold)", bm25, bm25)
	}
	if len(cosine) != 1 || cosine[0].minScore != EdgeHybridRRF.MinScore {
		t.Errorf("cosine min score = %v (calls %v), want the recipe MinScore %v", cosine, cosine, EdgeHybridRRF.MinScore)
	}
}

// A positive BM25 floor admits candidates strictly above it, in provider
// score units; a zero floor disables lexical filtering.
func TestRecipeBM25FloorStrictlyGreater(t *testing.T) {
	t.Parallel()
	responses := func() map[Method][]Candidate {
		return map[Method][]Candidate{
			MethodBM25: {
				{UUID: "at-floor", Score: 1.0},
				{UUID: "above-floor", Score: 1.5},
			},
		}
	}
	for _, tc := range []struct {
		name  string
		floor float64
		want  []string
	}{
		{name: "floor drops the candidate exactly at the floor", floor: 1.0, want: []string{"above-floor"}},
		{name: "zero floor disables lexical filtering", floor: 0, want: []string{"at-floor", "above-floor"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			recipe := EdgeHybridRRF
			recipe.BM25MinScore = tc.floor
			fake := &fakeSearcher{responses: responses()}
			got, err := Run(t.Context(), fake, recipe, Query{Text: "alice", Embedding: testVector(4)}, nil)
			if err != nil {
				t.Fatal(err)
			}
			uuids := make([]string, len(got))
			for i, candidate := range got {
				uuids[i] = candidate.UUID
			}
			if !slices.Equal(uuids, tc.want) {
				t.Errorf("admitted UUIDs = %v, want %v", uuids, tc.want)
			}
		})
	}
}

// The reranker floor is inclusive: a fused score exactly at the floor
// survives, while a score just below it drops.
func TestRecipeRerankerFloorInclusive(t *testing.T) {
	t.Parallel()
	responses := func() map[Method][]Candidate {
		return map[Method][]Candidate{
			MethodBM25: {
				{UUID: "top", Score: 3.0},
				{UUID: "at-half", Score: 2.0},
			},
		}
	}
	for _, tc := range []struct {
		name   string
		floor  float64
		uuids  []string
		scores []float64
	}{
		{
			name:   "score exactly at the floor survives",
			floor:  0.5,
			uuids:  []string{"top", "at-half"},
			scores: []float64{1, 0.5},
		},
		{
			name:   "score just below the floor drops",
			floor:  0.5000001,
			uuids:  []string{"top"},
			scores: []float64{1},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			recipe := EdgeHybridRRF
			recipe.RerankerMinScore = tc.floor
			fake := &fakeSearcher{responses: responses()}
			got, err := Run(t.Context(), fake, recipe, Query{Text: "alice", Embedding: testVector(4)}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(tc.uuids) {
				t.Fatalf("candidates = %v, want %v", got, tc.uuids)
			}
			for i, candidate := range got {
				if candidate.UUID != tc.uuids[i] || candidate.Score != tc.scores[i] {
					t.Errorf("candidate %d = {%s %v}, want {%s %v}", i, candidate.UUID, candidate.Score, tc.uuids[i], tc.scores[i])
				}
			}
		})
	}
}

// Scopes and rerankers beyond the edge + RRF path refuse to run with a
// validation error naming what to pass instead.
func TestRecipeUnsupportedScopeAndReranker(t *testing.T) {
	t.Parallel()
	nodeScope := EdgeHybridRRF
	nodeScope.Scope = ScopeNode
	mmr := EdgeHybridRRF
	mmr.Reranker = RerankerMMR
	for name, recipe := range map[string]Recipe{"node scope": nodeScope, "mmr reranker": mmr} {
		_, err := Run(t.Context(), &fakeSearcher{}, recipe, Query{Text: "alice", Embedding: testVector(4)}, nil)
		if err == nil {
			t.Fatalf("%s: must be rejected", name)
		}
		if graphErr, ok := errors.AsType[*grapherr.Error](err); !ok || graphErr.Kind != grapherr.KindValidation {
			t.Errorf("%s: error = %v, want a validation error", name, err)
		}
	}
}

// A negative limit is rejected before any searcher work: it would reach
// the output capacity computation as a negative make capacity and panic.
// Zero stays valid and answers empty.
func TestRecipeRunRejectsNegativeLimit(t *testing.T) {
	t.Parallel()
	negative := EdgeHybridRRF
	negative.Limit = -1
	fake := &fakeSearcher{responses: map[Method][]Candidate{
		MethodBM25: candidatesOf("nl-1"),
	}}
	got, err := Run(t.Context(), fake, negative, Query{Text: "alice", Embedding: testVector(4)}, nil)
	if got != nil {
		t.Errorf("candidates = %v, want nil on rejection", got)
	}
	graphErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || graphErr.Kind != grapherr.KindValidation {
		t.Fatalf("error = %v, want a validation error", err)
	}
	if len(fake.allCalls()) != 0 {
		t.Errorf("the rejection must land before any searcher call, got %d", len(fake.allCalls()))
	}

	zero := EdgeHybridRRF
	zero.Limit = 0
	zeroFake := &fakeSearcher{responses: map[Method][]Candidate{
		MethodBM25: candidatesOf("zl-1"),
	}}
	got, err = Run(t.Context(), zeroFake, zero, Query{Text: "alice", Embedding: testVector(4)}, nil)
	if err != nil {
		t.Fatalf("zero limit is valid, not an error: %v", err)
	}
	if len(got) != 0 {
		t.Errorf("zero limit must answer empty, got %v", got)
	}
}
