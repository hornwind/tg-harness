package bolt

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestMemgraphScopeSearchersBindsTheReservedPartition pins the no-filter
// singleton: one binding on the reserved default partition, executed once,
// with the partition predicate carrying it - the isolation is logical here,
// so it has to be explicit.
func TestMemgraphScopeSearchersBindsTheReservedPartition(t *testing.T) {
	t.Parallel()
	root, recorder := newSearchRoot(t)
	factory, err := NewMemgraphScopeSearchers(root)
	if err != nil {
		t.Fatalf("NewMemgraphScopeSearchers: %v", err)
	}
	set, err := factory.Searchers(nil)
	if err != nil {
		t.Fatalf("Searchers(nil): %v", err)
	}
	if set.Edge == nil || set.Node == nil || set.Community == nil || set.Episode == nil {
		t.Fatalf("the no-filter binding left a scope unbound: %+v", set)
	}
	recorder.scriptRows(scopedEnvelopeRow(0))
	if _, err := set.Node.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil); err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	dispatched := recorder.last(t)
	if got := dispatched.params["group_id"]; got != reservedPartition {
		t.Fatalf("the no-filter binding queried the partition %v, want %q", got, reservedPartition)
	}
	if count := strings.Count(dispatched.cypher, ".group_id = $group_id"); count != 1 {
		t.Fatalf("the statement carries %d partition predicates:\n%s", count, dispatched.cypher)
	}
	if strings.Contains(dispatched.cypher, "IN $group_ids") {
		t.Fatalf("the statement carries a fused multi-group predicate:\n%s", dispatched.cypher)
	}
}

// TestMemgraphScopeSearchersBindsOneGroup pins the group-scoped binding: the
// statement carries exactly that partition.
func TestMemgraphScopeSearchersBindsOneGroup(t *testing.T) {
	t.Parallel()
	root, recorder := newSearchRoot(t)
	factory, err := NewMemgraphScopeSearchers(root)
	if err != nil {
		t.Fatalf("NewMemgraphScopeSearchers: %v", err)
	}
	set, err := factory.Searchers([]string{"g2"})
	if err != nil {
		t.Fatalf("Searchers: %v", err)
	}
	recorder.scriptRows(map[string]any{"raw_count": int64(0), "candidates": []any{}})
	if _, err := set.Edge.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil); err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	dispatched := recorder.last(t)
	if got := dispatched.params["group_id"]; got != "g2" {
		t.Fatalf("the binding queried the partition %v, want g2", got)
	}
	if count := strings.Count(dispatched.cypher, ".group_id = $group_id"); count != 1 {
		t.Fatalf("the statement carries %d partition predicates:\n%s", count, dispatched.cypher)
	}
}

// TestMemgraphScopeSearchersNormalizesTheEmptySingleton pins the defensive
// mirror of the caller-side normalization.
func TestMemgraphScopeSearchersNormalizesTheEmptySingleton(t *testing.T) {
	t.Parallel()
	root, recorder := newSearchRoot(t)
	factory, err := NewMemgraphScopeSearchers(root)
	if err != nil {
		t.Fatalf("NewMemgraphScopeSearchers: %v", err)
	}
	set, err := factory.Searchers([]string{""})
	if err != nil {
		t.Fatalf("Searchers([\"\"]): %v", err)
	}
	recorder.scriptRows(scopedEnvelopeRow(0))
	if _, err := set.Episode.EpisodeCandidates(t.Context(), search.Query{Text: "alpha"}, 10); err != nil {
		t.Fatalf("EpisodeCandidates: %v", err)
	}
	dispatched := recorder.last(t)
	if got := dispatched.params["group_id"]; got != reservedPartition {
		t.Fatalf("the empty singleton queried the partition %v, want %q", got, reservedPartition)
	}
}

// TestMemgraphScopeSearchersRejectsMultiGroupCalls pins the routing boundary:
// a multi-group call never reaches a ranked statement, because each binding
// carries one partition and the concatenation belongs to the provider-neutral
// entry.
func TestMemgraphScopeSearchersRejectsMultiGroupCalls(t *testing.T) {
	t.Parallel()
	root, recorder := newSearchRoot(t)
	factory, err := NewMemgraphScopeSearchers(root)
	if err != nil {
		t.Fatalf("NewMemgraphScopeSearchers: %v", err)
	}
	if _, err := factory.Searchers([]string{"g1", "g2"}); err == nil {
		t.Fatal("a multi-group call was bound into one searcher set")
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched by a rejected binding", dispatched)
	}
	if _, err := NewMemgraphScopeSearchers(nil); err == nil {
		t.Fatal("a nil root built a factory")
	}
}

// TestMemgraphEmptyQueryDispatchesNothing pins the emptiness bridge at the
// adapter: a stopword-only query returns no candidates and no statement.
func TestMemgraphEmptyQueryDispatchesNothing(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	for _, text := range []string{"", "   ", "the and of with", "AND OR NOT"} {
		if candidates, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: text}, 10, 0, nil); err != nil || candidates != nil {
			t.Fatalf("node scope with %q returned %v, %v", text, candidates, err)
		}
		if candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: text}, 10, 0, nil); err != nil || candidates != nil {
			t.Fatalf("edge scope with %q returned %v, %v", text, candidates, err)
		}
		if candidates, err := searcher.EpisodeCandidates(t.Context(), search.Query{Text: text}, 10); err != nil || candidates != nil {
			t.Fatalf("episode scope with %q returned %v, %v", text, candidates, err)
		}
		if candidates, err := searcher.CommunityCandidates(t.Context(), search.MethodBM25, search.Query{Text: text}, 10, 0); err != nil || candidates != nil {
			t.Fatalf("community scope with %q returned %v, %v", text, candidates, err)
		}
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched for empty queries", dispatched)
	}
}

// TestMemgraphVectorSeamFailsExplicitly pins the excluded vector paths: every
// similarity method reports the missing wiring instead of returning an empty
// result that would read as "nothing matched".
func TestMemgraphVectorSeamFailsExplicitly(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	calls := map[string]func() error{
		"edge": func() error {
			_, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: []float32{1}}, 10, 0.5, nil)
			return err
		},
		"node": func() error {
			_, err := searcher.NodeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: []float32{1}}, 10, 0.5, nil)
			return err
		},
		"community": func() error {
			_, err := searcher.CommunityCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: []float32{1}}, 10, 0.5)
			return err
		},
	}
	for scope, call := range calls {
		err := call()
		if err == nil {
			t.Fatalf("the %s similarity method succeeded without a vector seam", scope)
		}
		classified, ok := errors.AsType[*grapherr.Error](err)
		if !ok || classified.Kind != grapherr.KindValidation {
			t.Fatalf("the %s failure is not a classified validation error: %v", scope, err)
		}
		if !strings.Contains(err.Error(), "not wired") {
			t.Fatalf("the %s message does not name the missing wiring: %v", scope, err)
		}
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched by a missing vector seam", dispatched)
	}
}

// TestMemgraphUnknownMethodIsReported pins the method-set guard of each scope.
func TestMemgraphUnknownMethodIsReported(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	if _, err := searcher.NodeCandidates(t.Context(), search.Method(9), search.Query{Text: "alpha"}, 10, 0, nil); err == nil {
		t.Fatal("an unknown node method was accepted")
	}
	if _, err := searcher.CommunityCandidates(t.Context(), search.MethodBFS, search.Query{Text: "alpha"}, 10, 0); err == nil {
		t.Fatal("the community scope accepted a traversal method")
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched for unknown methods", dispatched)
	}
}

// TestMemgraphTieOrderIsPreserved pins the tie contract: rows of equal score
// keep the order the statement returned, because the adapter never re-sorts a
// tie it cannot break.
func TestMemgraphTieOrderIsPreserved(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(scopedEnvelopeRow(3,
		map[string]any{"uuid": "ent-a-3", "score": 2.5},
		map[string]any{"uuid": "ent-a-1", "score": 2.5},
		map[string]any{"uuid": "ent-a-2", "score": 2.5},
	))
	candidates, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	wantOrder := []string{"ent-a-3", "ent-a-1", "ent-a-2"}
	for i, candidate := range candidates {
		if candidate.UUID != wantOrder[i] {
			t.Fatalf("the tie order changed: %v", candidates)
		}
		if candidate.Score != 2.5 {
			t.Fatalf("the tie scores differ: %v", candidates)
		}
	}
}

// TestMemgraphUnambiguousOrderIsPreserved pins the full order of an
// unambiguous score fixture.
func TestMemgraphUnambiguousOrderIsPreserved(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(scopedEnvelopeRow(3,
		map[string]any{"uuid": "ent-a-1", "score": 7.25},
		map[string]any{"uuid": "ent-a-3", "score": 3.5},
		map[string]any{"uuid": "ent-a-2", "score": 1.0},
	))
	candidates, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	wantOrder := []string{"ent-a-1", "ent-a-3", "ent-a-2"}
	wantScores := []float64{7.25, 3.5, 1}
	for i, candidate := range candidates {
		if candidate.UUID != wantOrder[i] || candidate.Score != wantScores[i] {
			t.Fatalf("candidate %d = %v, want %q at %v", i, candidate, wantOrder[i], wantScores[i])
		}
	}
}

// TestMemgraphCancelledContextIsClassified pins the error taxonomy: a caller
// that already gave up gets a cancellation, and nothing is dispatched.
func TestMemgraphCancelledContextIsClassified(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err := searcher.NodeCandidates(ctx, search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
	if err == nil {
		t.Fatal("a canceled caller received candidates")
	}
	classified, ok := errors.AsType[*grapherr.Error](err)
	if !ok || classified.Kind != grapherr.KindCancelled {
		t.Fatalf("the failure is not a classified cancellation: %v", err)
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched for a canceled caller", dispatched)
	}
}
