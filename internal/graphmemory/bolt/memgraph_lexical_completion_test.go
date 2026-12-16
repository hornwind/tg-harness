package bolt

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// scopedEnvelopeRow renders one control envelope of an entity, episode or
// community lexical attempt.
func scopedEnvelopeRow(rawCount int, candidates ...map[string]any) map[string]any {
	rows := make([]any, len(candidates))
	for i, candidate := range candidates {
		rows[i] = candidate
	}
	return map[string]any{"raw_count": int64(rawCount), "candidates": rows}
}

// memgraphLexicalScope is one native lexical candidate surface under test.
type memgraphLexicalScope struct {
	name string
	call func(t *testing.T, searcher *MemgraphSearcher, ctx context.Context, limit int) ([]search.Candidate, error)
}

func memgraphLexicalScopes() []memgraphLexicalScope {
	return []memgraphLexicalScope{
		{
			name: "entity",
			call: func(t *testing.T, searcher *MemgraphSearcher, ctx context.Context, limit int) ([]search.Candidate, error) {
				t.Helper()
				return searcher.NodeCandidates(ctx, search.MethodBM25, search.Query{Text: "alpha"}, limit, 0, nil)
			},
		},
		{
			name: "episode",
			call: func(t *testing.T, searcher *MemgraphSearcher, ctx context.Context, limit int) ([]search.Candidate, error) {
				t.Helper()
				return searcher.EpisodeCandidates(ctx, search.Query{Text: "alpha"}, limit)
			},
		},
		{
			name: "community",
			call: func(t *testing.T, searcher *MemgraphSearcher, ctx context.Context, limit int) ([]search.Candidate, error) {
				t.Helper()
				return searcher.CommunityCandidates(ctx, search.MethodBM25, search.Query{Text: "alpha"}, limit, 0)
			},
		},
	}
}

// recorderSearchLimit reads the window of the statement currently being
// answered.
func recorderSearchLimit(recorder *searchRecorder) int {
	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	if len(recorder.statements) == 0 {
		return 0
	}
	window, _ := recorder.statements[len(recorder.statements)-1].params["search_limit"].(int)
	return window
}

// TestMemgraphNativeLexicalNormalCompletesInOneDispatch pins the unsaturated
// path: a complete envelope keeps ranking order and completes in one dispatch.
func TestMemgraphNativeLexicalNormalCompletesInOneDispatch(t *testing.T) {
	t.Parallel()
	for _, scope := range memgraphLexicalScopes() {
		t.Run(scope.name, func(t *testing.T) {
			t.Parallel()
			searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
			recorder.scriptRows(scopedEnvelopeRow(2,
				map[string]any{"uuid": "cand-b", "score": 4.5},
				map[string]any{"uuid": "cand-a", "score": 2.0},
			))
			candidates, err := scope.call(t, searcher, t.Context(), 10)
			if err != nil {
				t.Fatalf("%s candidates: %v", scope.name, err)
			}
			if len(candidates) != 2 || candidates[0].UUID != "cand-b" || candidates[0].Score != 4.5 ||
				candidates[1].UUID != "cand-a" || candidates[1].Score != 2.0 {
				t.Fatalf("%s candidates = %v, want the envelope ranking preserved", scope.name, candidates)
			}
			dispatched := recorder.dispatched()
			if len(dispatched) != 1 {
				t.Fatalf("%s normal search dispatched %d statements, want one", scope.name, len(dispatched))
			}
			if got := dispatched[0].params["search_limit"]; got != memgraphSearchLimit {
				t.Fatalf("%s normal search used window %v, want %d", scope.name, got, memgraphSearchLimit)
			}
		})
	}
}

// TestMemgraphNativeLexicalSaturatedThenComplete pins the completion loop: an
// empty saturated attempt is discarded, the window doubles, and the next
// unsaturated attempt supplies the candidates.
func TestMemgraphNativeLexicalSaturatedThenComplete(t *testing.T) {
	t.Parallel()
	for _, scope := range memgraphLexicalScopes() {
		t.Run(scope.name, func(t *testing.T) {
			t.Parallel()
			searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
			calls := 0
			recorder.mu.Lock()
			recorder.script = func(string) ([]map[string]any, error) {
				calls++
				if calls == 1 {
					return []map[string]any{scopedEnvelopeRow(memgraphSearchLimit)}, nil
				}
				return []map[string]any{scopedEnvelopeRow(3,
					map[string]any{"uuid": "late", "score": 9.0},
				)}, nil
			}
			recorder.mu.Unlock()

			candidates, err := scope.call(t, searcher, t.Context(), 10)
			if err != nil {
				t.Fatalf("%s candidates: %v", scope.name, err)
			}
			if len(candidates) != 1 || candidates[0].UUID != "late" || candidates[0].Score != 9.0 {
				t.Fatalf("%s candidates = %v, want the unsaturated attempt's candidate", scope.name, candidates)
			}
			dispatched := recorder.dispatched()
			if len(dispatched) != 2 {
				t.Fatalf("%s completion dispatched %d statements, want two", scope.name, len(dispatched))
			}
			wantWindows := []int{memgraphSearchLimit, memgraphSearchLimit * 2}
			for i, statement := range dispatched {
				if got := statement.params["search_limit"]; got != wantWindows[i] {
					t.Fatalf("%s attempt %d searched window %v, want %d", scope.name, i, got, wantWindows[i])
				}
			}
		})
	}
}

// TestMemgraphNativeLexicalPropagatesCancellationAndErrors pins failure
// propagation across the completion loop: a deadline stops before dispatch, a
// mid-attempt cancellation stops before the next attempt, and a backend error
// on a retry returns no partial candidates.
func TestMemgraphNativeLexicalPropagatesCancellationAndErrors(t *testing.T) {
	t.Parallel()
	t.Run("expired deadline rejects before dispatch", func(t *testing.T) {
		t.Parallel()
		for _, scope := range memgraphLexicalScopes() {
			searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
			ctx, cancel := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
			defer cancel()
			candidates, err := scope.call(t, searcher, ctx, 10)
			if classified, ok := errors.AsType[*grapherr.Error](err); !ok || classified.Kind != grapherr.KindCancelled {
				t.Fatalf("%s returned %v, want a classified cancellation", scope.name, err)
			}
			if candidates != nil {
				t.Fatalf("%s returned candidates after the deadline: %v", scope.name, candidates)
			}
			if dispatched := recorder.count(); dispatched != 0 {
				t.Fatalf("%s dispatched %d statements after the deadline", scope.name, dispatched)
			}
		}
	})
	t.Run("mid-attempt cancellation stops before retry", func(t *testing.T) {
		t.Parallel()
		for _, scope := range memgraphLexicalScopes() {
			searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			calls := 0
			recorder.mu.Lock()
			recorder.script = func(string) ([]map[string]any, error) {
				calls++
				if calls > 1 {
					return nil, fmt.Errorf("statement %d was dispatched after cancellation", calls)
				}
				cancel()
				return []map[string]any{scopedEnvelopeRow(memgraphSearchLimit)}, nil
			}
			recorder.mu.Unlock()

			candidates, err := scope.call(t, searcher, ctx, 10)
			if classified, ok := errors.AsType[*grapherr.Error](err); !ok || classified.Kind != grapherr.KindCancelled {
				t.Fatalf("%s returned %v, want a classified cancellation", scope.name, err)
			}
			if candidates != nil {
				t.Fatalf("%s returned partial candidates after cancellation: %v", scope.name, candidates)
			}
			if dispatched := recorder.count(); dispatched != 1 {
				t.Fatalf("%s dispatched %d statements, want only the in-flight attempt", scope.name, dispatched)
			}
		}
	})
	t.Run("retry error propagates without partial candidates", func(t *testing.T) {
		t.Parallel()
		for _, scope := range memgraphLexicalScopes() {
			searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
			sentinel := errors.New("backend unavailable")
			calls := 0
			recorder.mu.Lock()
			recorder.script = func(string) ([]map[string]any, error) {
				calls++
				if calls == 1 {
					return []map[string]any{scopedEnvelopeRow(memgraphSearchLimit)}, nil
				}
				return nil, sentinel
			}
			recorder.mu.Unlock()

			candidates, err := scope.call(t, searcher, t.Context(), 10)
			if !errors.Is(err, sentinel) {
				t.Fatalf("%s returned %v, want the backend error", scope.name, err)
			}
			if candidates != nil {
				t.Fatalf("%s returned partial candidates with the error: %v", scope.name, candidates)
			}
			if dispatched := recorder.count(); dispatched != 2 {
				t.Fatalf("%s dispatched %d statements, want two attempts", scope.name, dispatched)
			}
		}
	})
	t.Run("window overflow propagates instead of returning partial results", func(t *testing.T) {
		t.Parallel()
		for _, scope := range memgraphLexicalScopes() {
			searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
			recorder.mu.Lock()
			recorder.script = func(string) ([]map[string]any, error) {
				return []map[string]any{scopedEnvelopeRow(recorderSearchLimit(recorder))}, nil
			}
			recorder.mu.Unlock()

			candidates, err := scope.call(t, searcher, t.Context(), 10)
			if err == nil || !strings.Contains(err.Error(), "cannot double again without overflowing") {
				t.Fatalf("%s returned %v, want an overflow error", scope.name, err)
			}
			if candidates != nil {
				t.Fatalf("%s returned candidates after overflow: %v", scope.name, candidates)
			}
			if dispatched := recorder.count(); dispatched < 2 {
				t.Fatalf("%s overflow stopped after %d statements", scope.name, dispatched)
			}
		}
	})
}

// TestMemgraphNativeLexicalAcceptsExplicitEmptyCandidateLists pins the list
// boundary: explicit empty lists, including typed nil slices, are valid empty
// results; only an absent or untyped-null column is malformed.
func TestMemgraphNativeLexicalAcceptsExplicitEmptyCandidateLists(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name       string
		candidates any
	}{
		{name: "empty any list", candidates: []any{}},
		{name: "typed nil row slice", candidates: []map[string]any(nil)},
		{name: "typed nil any slice", candidates: []any(nil)},
	}
	for _, scope := range memgraphLexicalScopes() {
		for _, test := range cases {
			t.Run(scope.name+"/"+test.name, func(t *testing.T) {
				t.Parallel()
				searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
				recorder.scriptRows(map[string]any{"raw_count": int64(0), "candidates": test.candidates})
				candidates, err := scope.call(t, searcher, t.Context(), 10)
				if err != nil {
					t.Fatalf("%s rejected %s: %v", scope.name, test.name, err)
				}
				if len(candidates) != 0 {
					t.Fatalf("%s returned %v for %s, want no candidates", scope.name, candidates, test.name)
				}
				if dispatched := recorder.count(); dispatched != 1 {
					t.Fatalf("%s dispatched %d statements for %s, want one", scope.name, dispatched, test.name)
				}
			})
		}
	}
}

// TestMemgraphNativeLexicalRejectsMalformedEnvelope pins the envelope decoder
// for the three scopes: malformed control metadata is rejected before any
// partial candidate set can reach the caller.
func TestMemgraphNativeLexicalRejectsMalformedEnvelope(t *testing.T) {
	t.Parallel()
	validCandidate := map[string]any{"uuid": "cand-a", "score": 1.0}
	cases := []struct {
		name  string
		rows  []map[string]any
		limit int
	}{
		{name: "no envelope row", rows: nil, limit: 10},
		{name: "two envelope rows", rows: []map[string]any{scopedEnvelopeRow(1), scopedEnvelopeRow(1)}, limit: 10},
		{name: "missing raw count", rows: []map[string]any{{"candidates": []any{}}}, limit: 10},
		{name: "non-integer raw count", rows: []map[string]any{{"raw_count": 1.5, "candidates": []any{}}}, limit: 10},
		{name: "negative raw count", rows: []map[string]any{{"raw_count": int64(-1), "candidates": []any{}}}, limit: 10},
		{name: "raw count above window", rows: []map[string]any{{"raw_count": int64(memgraphSearchLimit + 1), "candidates": []any{}}}, limit: 10},
		{name: "missing candidates", rows: []map[string]any{{"raw_count": int64(1)}}, limit: 10},
		{name: "null candidates", rows: []map[string]any{{"raw_count": int64(1), "candidates": nil}}, limit: 10},
		{name: "candidates not a list", rows: []map[string]any{{"raw_count": int64(1), "candidates": "cand-a"}}, limit: 10},
		{name: "candidate not a row", rows: []map[string]any{{"raw_count": int64(1), "candidates": []any{"cand-a"}}}, limit: 10},
		{name: "candidate without a uuid", rows: []map[string]any{{"raw_count": int64(1), "candidates": []any{map[string]any{"score": 1.0}}}}, limit: 10},
		{name: "more candidates than limit", rows: []map[string]any{{"raw_count": int64(2), "candidates": []any{validCandidate, validCandidate}}}, limit: 1},
		{name: "saturated with candidates", rows: []map[string]any{{"raw_count": int64(memgraphSearchLimit), "candidates": []any{validCandidate}}}, limit: 10},
	}
	for _, scope := range memgraphLexicalScopes() {
		for _, test := range cases {
			t.Run(scope.name+"/"+test.name, func(t *testing.T) {
				t.Parallel()
				searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
				recorder.scriptRows(test.rows...)
				candidates, err := scope.call(t, searcher, t.Context(), test.limit)
				if err == nil {
					t.Fatalf("%s accepted %s without an error: %v", scope.name, test.name, candidates)
				}
				if candidates != nil {
					t.Fatalf("%s returned partial candidates for %s: %v", scope.name, test.name, candidates)
				}
				if dispatched := recorder.count(); dispatched != 1 {
					t.Fatalf("%s dispatched %d statements for %s, want one", scope.name, dispatched, test.name)
				}
			})
		}
	}
}
