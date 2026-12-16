package bolt

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// factDocument is one native match of the fact index: the canonical
// relationship UUID its projection mirrors, the score the index reports and
// whether the canonical join's filter surface accepts it. The window model uses
// it to answer a statement the way the pinned server does: count first, then
// filter, deduplicate and slice.
type factDocument struct {
	uuid   string
	score  float64
	passes bool
}

// scriptFactSearch models one fact statement. The raw count is taken over the
// whole fixture before anything else, so a saturated window answers with no
// candidates at all; a complete window applies the filter, the maximum-score
// deduplication by canonical UUID, the descending order and the top-K slice in
// the order the statement text places them.
func (r *searchRecorder) scriptFactSearch(docs []factDocument, filterMarker string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.script = func(cypher string) ([]map[string]any, error) {
		window, limit := r.factWindowAndLimit()
		raw := min(len(docs), window)
		if raw == window {
			return []map[string]any{factEnvelopeRow(raw, nil)}, nil
		}
		selected := slices.Clone(docs)
		sliceAt := strings.Index(cypher, memgraphFactSliceMarker)
		filterAt := -1
		if filterMarker != "" {
			filterAt = strings.Index(cypher, filterMarker)
		}
		if filterAt >= 0 && sliceAt >= 0 && filterAt > sliceAt {
			// The statement placed the filter after the final slice: model
			// exactly that, so a regression is observable.
			selected = truncateFactDocuments(selected, limit)
			selected = passingFactDocuments(selected)
		} else {
			selected = passingFactDocuments(selected)
		}
		selected = maxScoreFactDocuments(selected)
		slices.SortStableFunc(selected, func(a, b factDocument) int {
			switch {
			case a.score > b.score:
				return -1
			case a.score < b.score:
				return 1
			default:
				return 0
			}
		})
		selected = truncateFactDocuments(selected, limit)
		return []map[string]any{factEnvelopeRow(raw, selected)}, nil
	}
}

// factWindowAndLimit reads the window and the requested limit of the attempt
// currently being answered.
func (r *searchRecorder) factWindowAndLimit() (window, limit int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.statements) == 0 {
		return 0, 0
	}
	last := r.statements[len(r.statements)-1]
	window, _ = last.params["search_limit"].(int)
	limit, _ = last.params["limit"].(int)
	return window, limit
}

// factEnvelopeRow renders one control envelope.
func factEnvelopeRow(rawCount int, candidates []factDocument) map[string]any {
	rows := make([]any, len(candidates))
	for i, candidate := range candidates {
		rows[i] = map[string]any{"uuid": candidate.uuid, "score": candidate.score}
	}
	return map[string]any{"raw_count": int64(rawCount), "candidates": rows}
}

// passingFactDocuments keeps the documents the join's filters accept.
func passingFactDocuments(docs []factDocument) []factDocument {
	out := make([]factDocument, 0, len(docs))
	for _, doc := range docs {
		if doc.passes {
			out = append(out, doc)
		}
	}
	return out
}

// maxScoreFactDocuments collapses repeated canonical identities keeping the
// maximum score.
func maxScoreFactDocuments(docs []factDocument) []factDocument {
	order := make([]string, 0, len(docs))
	scores := make(map[string]float64, len(docs))
	for _, doc := range docs {
		if _, seen := scores[doc.uuid]; !seen {
			order = append(order, doc.uuid)
		}
		scores[doc.uuid] = max(scores[doc.uuid], doc.score)
	}
	out := make([]factDocument, 0, len(order))
	for _, uuid := range order {
		out = append(out, factDocument{uuid: uuid, score: scores[uuid], passes: true})
	}
	return out
}

// truncateFactDocuments applies the top-K bound.
func truncateFactDocuments(docs []factDocument, limit int) []factDocument {
	if limit < 0 || len(docs) <= limit {
		return docs
	}
	return docs[:limit]
}

// linearFactDocuments builds count documents with descending scores.
func linearFactDocuments(count int) []factDocument {
	docs := make([]factDocument, count)
	for i := range docs {
		docs[i] = factDocument{uuid: factUUID(i), score: float64(count - i), passes: true}
	}
	return docs
}

// factUUID renders a stable UUID for one fixture document.
func factUUID(index int) string {
	return fmt.Sprintf("fact-%04d", index)
}

// TestMemgraphFactCompletionDoublesUntilUnsaturated pins the completion loop:
// a saturated attempt is discarded whole, the window doubles, and only the
// unsaturated attempt supplies candidates.
func TestMemgraphFactCompletionDoublesUntilUnsaturated(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	docs := linearFactDocuments(memgraphFactSearchWindow + 1000)
	recorder.scriptFactSearch(docs, "")

	candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, len(docs), 0, nil)
	if err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	if len(candidates) != len(docs) {
		t.Fatalf("candidates = %d, want %d", len(candidates), len(docs))
	}
	dispatched := recorder.dispatched()
	if len(dispatched) != 2 {
		t.Fatalf("the completion loop dispatched %d statements, want two", len(dispatched))
	}
	wantWindows := []int{memgraphFactSearchWindow, memgraphFactSearchWindow * 2}
	for i, statement := range dispatched {
		if got := statement.params["search_limit"]; got != wantWindows[i] {
			t.Fatalf("attempt %d searched the window %v, want %d", i, got, wantWindows[i])
		}
	}
	if candidates[0].UUID != factUUID(0) {
		t.Fatalf("the ranking did not come from the unsaturated attempt: %v", candidates[:1])
	}
}

// TestMemgraphFactCompletionBoundaries pins the count boundaries: a count below
// the window is complete, a count equal to it is saturated, and a count above
// it contradicts the procedure contract.
func TestMemgraphFactCompletionBoundaries(t *testing.T) {
	t.Parallel()
	t.Run("window minus one is complete", func(t *testing.T) {
		t.Parallel()
		searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
		recorder.scriptRows(factEnvelopeRow(memgraphFactSearchWindow-1, []factDocument{{uuid: "fact-a", score: 1, passes: true}}))
		candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
		if err != nil {
			t.Fatalf("EdgeCandidates: %v", err)
		}
		if len(candidates) != 1 || candidates[0].UUID != "fact-a" {
			t.Fatalf("candidates = %v", candidates)
		}
		if dispatched := recorder.count(); dispatched != 1 {
			t.Fatalf("a complete attempt dispatched %d statements", dispatched)
		}
	})
	t.Run("window exactly is saturated", func(t *testing.T) {
		t.Parallel()
		searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
		recorder.scriptFactSearch(linearFactDocuments(memgraphFactSearchWindow), "")
		candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
		if err != nil {
			t.Fatalf("EdgeCandidates: %v", err)
		}
		if len(candidates) != 10 {
			t.Fatalf("candidates = %d, want the second attempt's ten", len(candidates))
		}
		if dispatched := recorder.count(); dispatched != 2 {
			t.Fatalf("a saturated attempt dispatched %d statements, want two", dispatched)
		}
	})
	t.Run("count above the window is contradictory", func(t *testing.T) {
		t.Parallel()
		searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
		recorder.scriptRows(map[string]any{"raw_count": int64(memgraphFactSearchWindow + 1), "candidates": []any{}})
		if _, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil); err == nil {
			t.Fatal("a count above the window was accepted")
		}
	})
}

// TestMemgraphFactCompletionRejectsSaturatedCandidates pins the discard: an
// envelope claiming saturation while carrying candidates is a contradiction,
// and no candidate of it may reach the caller.
func TestMemgraphFactCompletionRejectsSaturatedCandidates(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(map[string]any{
		"raw_count": int64(memgraphFactSearchWindow),
		"candidates": []any{
			map[string]any{"uuid": "leaked", "score": 99.0},
		},
	})
	candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
	if err == nil {
		t.Fatal("a saturated envelope carrying candidates was accepted")
	}
	if candidates != nil {
		t.Fatalf("the rejected attempt returned candidates: %v", candidates)
	}
}

// TestMemgraphFactCompletionLimits pins the limit boundary: zero is a real
// request that keeps the control observation, and a negative limit is rejected
// before any dispatch because the final slice would read it from the end.
func TestMemgraphFactCompletionLimits(t *testing.T) {
	t.Parallel()
	t.Run("zero limit keeps the envelope", func(t *testing.T) {
		t.Parallel()
		searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
		recorder.scriptFactSearch(linearFactDocuments(3), "")
		candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 0, 0, nil)
		if err != nil {
			t.Fatalf("EdgeCandidates: %v", err)
		}
		if len(candidates) != 0 {
			t.Fatalf("zero limit returned %v", candidates)
		}
		if dispatched := recorder.count(); dispatched != 1 {
			t.Fatalf("zero limit dispatched %d statements, want one", dispatched)
		}
	})
	t.Run("negative limit is rejected before dispatch", func(t *testing.T) {
		t.Parallel()
		searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
		recorder.scriptFactSearch(linearFactDocuments(3), "")
		candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, -1, 0, nil)
		if err == nil {
			t.Fatal("a negative limit was dispatched")
		}
		if candidates != nil {
			t.Fatalf("the rejected call returned %v", candidates)
		}
		if dispatched := recorder.count(); dispatched != 0 {
			t.Fatalf("a negative limit dispatched %d statements", dispatched)
		}
	})
}

// TestMemgraphFactEnvelopeDecodeRejectsMalformedMetadata pins the decoder: one
// row, an integer count inside the window, a candidate list inside the limit
// and no candidates on a saturated attempt.
func TestMemgraphFactEnvelopeDecodeRejectsMalformedMetadata(t *testing.T) {
	t.Parallel()
	validCandidate := map[string]any{"uuid": "fact-a", "score": 1.0}
	cases := map[string]struct {
		rows   []map[string]any
		window int
		limit  int
	}{
		"no envelope row":            {rows: nil, window: 5000, limit: 10},
		"two envelope rows":          {rows: []map[string]any{factEnvelopeRow(1, nil), factEnvelopeRow(1, nil)}, window: 5000, limit: 10},
		"missing raw count":          {rows: []map[string]any{{"candidates": []any{}}}, window: 5000, limit: 10},
		"non-integer raw count":      {rows: []map[string]any{{"raw_count": 1.5, "candidates": []any{}}}, window: 5000, limit: 10},
		"negative raw count":         {rows: []map[string]any{{"raw_count": int64(-1), "candidates": []any{}}}, window: 5000, limit: 10},
		"raw count above window":     {rows: []map[string]any{{"raw_count": int64(5001), "candidates": []any{}}}, window: 5000, limit: 10},
		"missing candidates":         {rows: []map[string]any{{"raw_count": int64(1)}}, window: 5000, limit: 10},
		"null candidates":            {rows: []map[string]any{{"raw_count": int64(1), "candidates": nil}}, window: 5000, limit: 10},
		"candidates not a list":      {rows: []map[string]any{{"raw_count": int64(1), "candidates": "fact-a"}}, window: 5000, limit: 10},
		"candidate not a row":        {rows: []map[string]any{{"raw_count": int64(1), "candidates": []any{"fact-a"}}}, window: 5000, limit: 10},
		"candidate without a uuid":   {rows: []map[string]any{{"raw_count": int64(1), "candidates": []any{map[string]any{"score": 1.0}}}}, window: 5000, limit: 10},
		"more candidates than limit": {rows: []map[string]any{{"raw_count": int64(2), "candidates": []any{validCandidate, validCandidate}}}, window: 5000, limit: 1},
		"saturated with candidates":  {rows: []map[string]any{{"raw_count": int64(5000), "candidates": []any{validCandidate}}}, window: 5000, limit: 10},
	}
	for name, test := range cases {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			envelope, err := decodeLexicalEnvelope("fact", test.rows, test.window, test.limit)
			if err == nil {
				t.Fatalf("%s decoded without an error: %+v", name, envelope)
			}
			if envelope.candidates != nil || envelope.rawCount != 0 {
				t.Fatalf("%s returned a partial envelope: %+v", name, envelope)
			}
		})
	}
	envelope, err := decodeLexicalEnvelope("fact", []map[string]any{factEnvelopeRow(2, []factDocument{{uuid: "fact-a", score: 3, passes: true}})}, 5000, 10)
	if err != nil {
		t.Fatalf("a valid envelope was rejected: %v", err)
	}
	if envelope.rawCount != 2 || len(envelope.candidates) != 1 || envelope.candidates[0].UUID != "fact-a" {
		t.Fatalf("envelope = %+v", envelope)
	}
}

// TestMemgraphFactCompletionCancellation pins the cancellation boundary: a dead
// caller context stops before the next attempt and returns no partial
// candidates.
func TestMemgraphFactCompletionCancellation(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptFactSearch(linearFactDocuments(3), "")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	candidates, err := searcher.EdgeCandidates(ctx, search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
	if err == nil {
		t.Fatal("a canceled context dispatched")
	}
	if candidates != nil {
		t.Fatalf("the canceled call returned %v", candidates)
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("a canceled call dispatched %d statements", dispatched)
	}
}

// TestMemgraphFactCompletionStopsAfterMidAttemptCancellation pins the loop's
// cancellation check between attempts: the caller cancels while the first,
// saturated attempt is being answered, and the loop stops there. No statement
// after the cancellation is ever dispatched, and the call returns the
// classified cancellation instead of a partial candidate set.
func TestMemgraphFactCompletionStopsAfterMidAttemptCancellation(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	dispatches := 0
	recorder.mu.Lock()
	recorder.script = func(string) ([]map[string]any, error) {
		dispatches++
		if dispatches > 1 {
			return nil, fmt.Errorf("statement %d was dispatched after the caller canceled", dispatches)
		}
		// Cancel while the first attempt is in flight: the attempt saturates,
		// so the loop would ask for a second one if it ignored the context.
		cancel()
		return []map[string]any{factEnvelopeRow(memgraphFactSearchWindow, nil)}, nil
	}
	recorder.mu.Unlock()

	candidates, err := searcher.factLexicalCompletion(ctx, search.Query{Text: "alpha"}, 10, nil)
	classified, ok := errors.AsType[*grapherr.Error](err)
	if !ok || classified.Kind != grapherr.KindCancelled {
		t.Fatalf("the call returned %v, want a classified cancellation", err)
	}
	if candidates != nil {
		t.Fatalf("the canceled call returned %v", candidates)
	}
	dispatched := recorder.dispatched()
	if len(dispatched) != 1 {
		t.Fatalf("the loop dispatched %d statements, want only the one canceled while in flight", len(dispatched))
	}
	if got := dispatched[0].params["search_limit"]; got != memgraphFactSearchWindow {
		t.Fatalf("the observed attempt searched the window %v, want %d", got, memgraphFactSearchWindow)
	}
}

// TestMemgraphFactFilterBeforeSlice pins the truncation order through the
// adapter: more filter-failing documents than the limit rank above one passing
// candidate, and that candidate still survives, which is only possible when the
// filter runs before the final slice.
func TestMemgraphFactFilterBeforeSlice(t *testing.T) {
	t.Parallel()
	const distractors = 200
	docs := make([]factDocument, 0, distractors+1)
	for i := range distractors {
		docs = append(docs, factDocument{uuid: fmt.Sprintf("doc-%04d", i), score: 10 - float64(i)/1000, passes: false})
	}
	docs = append(docs, factDocument{uuid: "fact-target", score: 1, passes: true})

	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptFactSearch(docs, "n:PilotTag")
	filter := &search.EdgeSearchFilter{NodeLabels: []string{"PilotTag"}}
	candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 5, 0, filter)
	if err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	if len(candidates) != 1 || candidates[0].UUID != "fact-target" {
		t.Fatalf("candidates = %v, want the single filtered target", candidates)
	}
	statement := recorder.last(t).cypher
	filterAt := strings.Index(statement, "n:PilotTag")
	sliceAt := strings.Index(statement, memgraphFactSliceMarker)
	if filterAt < 0 || sliceAt < 0 || filterAt > sliceAt {
		t.Fatalf("the filter is not placed before the final slice:\n%s", statement)
	}
}

// TestMemgraphFactDedupeKeepsMaximumScore pins the deduplication of the fact
// scope: several documents of one canonical identity collapse into one
// candidate carrying the maximum score, and the returned identity is the
// canonical relationship UUID.
func TestMemgraphFactDedupeKeepsMaximumScore(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptFactSearch([]factDocument{
		{uuid: "fact-a", score: 1, passes: true},
		{uuid: "fact-a", score: 9, passes: true},
		{uuid: "fact-b", score: 4, passes: true},
	}, "")
	candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
	if err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	if len(candidates) != 2 {
		t.Fatalf("candidates = %v, want two deduplicated positions", candidates)
	}
	if candidates[0].UUID != "fact-a" || candidates[0].Score != 9 {
		t.Fatalf("the maximum score of the repeated identity was lost: %v", candidates)
	}
}

// TestMemgraphFactStatementKeepsPropertyDocumentsCounted pins the register row:
// the raw count precedes deduplication, so a node matching through several
// properties cannot make an attempt look complete.
func TestMemgraphFactStatementKeepsPropertyDocumentsCounted(t *testing.T) {
	t.Parallel()
	statement, _, err := MemgraphFactFulltextStatement("all:(alpha)", 10, nil, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphFactFulltextStatement: %v", err)
	}
	countAt := strings.Index(statement, "size(hits) AS raw_count")
	dedupeAt := strings.Index(statement, "max(score)")
	if countAt < 0 || dedupeAt < 0 || countAt > dedupeAt {
		t.Fatalf("the raw count does not precede the deduplication:\n%s", statement)
	}
}

// TestNextFactWindow pins the overflow boundary of the completion loop.
func TestNextFactWindow(t *testing.T) {
	t.Parallel()
	if next, ok := nextFactWindow(memgraphFactSearchWindow); !ok || next != 2*memgraphFactSearchWindow {
		t.Fatalf("nextFactWindow(%d) = %d, %v", memgraphFactSearchWindow, next, ok)
	}
	if _, ok := nextFactWindow(math.MaxInt/2 + 1); ok {
		t.Fatal("a window that would overflow doubled")
	}
	if next, ok := nextFactWindow(math.MaxInt / 2); !ok || next != math.MaxInt/2*2 {
		t.Fatalf("the last representable doubling was rejected: %d, %v", next, ok)
	}
}
