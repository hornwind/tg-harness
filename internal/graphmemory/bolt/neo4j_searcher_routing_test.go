package bolt

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestNeo4jScopeSearchersBindsTheReservedPartition pins the no-filter
// singleton.
func TestNeo4jScopeSearchersBindsTheReservedPartition(t *testing.T) {
	t.Parallel()
	root, recorder := newSearchRoot(t)
	factory, err := NewNeo4jScopeSearchers(root)
	if err != nil {
		t.Fatalf("NewNeo4jScopeSearchers: %v", err)
	}
	set, err := factory.Searchers(nil)
	if err != nil {
		t.Fatalf("Searchers(nil): %v", err)
	}
	if set.Edge == nil || set.Node == nil || set.Community == nil || set.Episode == nil {
		t.Fatalf("the no-filter binding left a scope unbound: %+v", set)
	}
	if _, err := set.Node.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil); err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	dispatched := recorder.last(t)
	if got := dispatched.params["group_id"]; got != reservedPartition {
		t.Fatalf("the no-filter binding queried the partition %v, want %q", got, reservedPartition)
	}
	if count := strings.Count(dispatched.cypher, "n.group_id = $group_id"); count != 1 {
		t.Fatalf("the statement carries %d partition predicates:\n%s", count, dispatched.cypher)
	}
	if strings.Contains(dispatched.cypher, "IN $group_ids") {
		t.Fatalf("the statement carries a fused multi-group predicate:\n%s", dispatched.cypher)
	}
}

// TestNeo4jScopeSearchersBindsOneGroup pins the group-scoped binding on the
// fact scope, whose partition rides the relationship.
func TestNeo4jScopeSearchersBindsOneGroup(t *testing.T) {
	t.Parallel()
	root, recorder := newSearchRoot(t)
	factory, err := NewNeo4jScopeSearchers(root)
	if err != nil {
		t.Fatalf("NewNeo4jScopeSearchers: %v", err)
	}
	set, err := factory.Searchers([]string{"g2"})
	if err != nil {
		t.Fatalf("Searchers: %v", err)
	}
	if _, err := set.Edge.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil); err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	dispatched := recorder.last(t)
	if got := dispatched.params["group_id"]; got != "g2" {
		t.Fatalf("the binding queried the partition %v, want g2", got)
	}
	if count := strings.Count(dispatched.cypher, "e.group_id = $group_id"); count != 1 {
		t.Fatalf("the statement carries %d partition predicates:\n%s", count, dispatched.cypher)
	}
}

// TestNeo4jScopeSearchersNormalizesTheEmptySingleton pins the defensive
// normalization of the empty singleton.
func TestNeo4jScopeSearchersNormalizesTheEmptySingleton(t *testing.T) {
	t.Parallel()
	root, recorder := newSearchRoot(t)
	factory, err := NewNeo4jScopeSearchers(root)
	if err != nil {
		t.Fatalf("NewNeo4jScopeSearchers: %v", err)
	}
	set, err := factory.Searchers([]string{""})
	if err != nil {
		t.Fatalf("Searchers([\"\"]): %v", err)
	}
	if _, err := set.Community.CommunityCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0); err != nil {
		t.Fatalf("CommunityCandidates: %v", err)
	}
	if got := recorder.last(t).params["group_id"]; got != reservedPartition {
		t.Fatalf("the empty singleton queried the partition %v, want %q", got, reservedPartition)
	}
}

// TestNeo4jScopeSearchersRejectsMultiGroupCalls pins the routing boundary.
func TestNeo4jScopeSearchersRejectsMultiGroupCalls(t *testing.T) {
	t.Parallel()
	root, recorder := newSearchRoot(t)
	factory, err := NewNeo4jScopeSearchers(root)
	if err != nil {
		t.Fatalf("NewNeo4jScopeSearchers: %v", err)
	}
	if _, err := factory.Searchers([]string{"g1", "g2"}); err == nil {
		t.Fatal("a multi-group call was bound into one searcher set")
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched by a rejected binding", dispatched)
	}
	if _, err := NewNeo4jScopeSearchers(nil); err == nil {
		t.Fatal("a nil root built a factory")
	}
}

// TestNeo4jEmptyQueryDispatchesNothing pins the emptiness bridge at the
// adapter.
func TestNeo4jEmptyQueryDispatchesNothing(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	for _, text := range []string{"", "the and of with", "AND OR NOT"} {
		if candidates, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: text}, 10, 0, nil); err != nil || candidates != nil {
			t.Fatalf("node scope with %q returned %v, %v", text, candidates, err)
		}
		if candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: text}, 10, 0, nil); err != nil || candidates != nil {
			t.Fatalf("edge scope with %q returned %v, %v", text, candidates, err)
		}
		if candidates, err := searcher.EpisodeCandidates(t.Context(), search.Query{Text: text}, 10); err != nil || candidates != nil {
			t.Fatalf("episode scope with %q returned %v, %v", text, candidates, err)
		}
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched for empty queries", dispatched)
	}
}

// TestNeo4jVectorSeamFailsExplicitly pins the excluded vector paths.
func TestNeo4jVectorSeamFailsExplicitly(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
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

// TestNeo4jUnknownMethodIsReported pins the method-set guard.
func TestNeo4jUnknownMethodIsReported(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	if _, err := searcher.EdgeCandidates(t.Context(), search.Method(9), search.Query{Text: "alpha"}, 10, 0, nil); err == nil {
		t.Fatal("an unknown edge method was accepted")
	}
	if _, err := searcher.CommunityCandidates(t.Context(), search.MethodBFS, search.Query{Text: "alpha"}, 10, 0); err == nil {
		t.Fatal("the community scope accepted a traversal method")
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched for unknown methods", dispatched)
	}
}

// TestNeo4jTieOrderIsPreserved pins the tie contract.
func TestNeo4jTieOrderIsPreserved(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptRows(
		map[string]any{"uuid": "ent-a-2", "score": 4.5},
		map[string]any{"uuid": "ent-a-3", "score": 4.5},
		map[string]any{"uuid": "ent-a-1", "score": 4.5},
	)
	candidates, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	wantOrder := []string{"ent-a-2", "ent-a-3", "ent-a-1"}
	for i, candidate := range candidates {
		if candidate.UUID != wantOrder[i] {
			t.Fatalf("the tie order changed: %v", candidates)
		}
	}
}

// TestNeo4jUnambiguousOrderIsPreserved pins the full order of an unambiguous
// score fixture.
func TestNeo4jUnambiguousOrderIsPreserved(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptRows(
		map[string]any{"uuid": "com-a-2", "score": 6.0},
		map[string]any{"uuid": "com-a-1", "score": 2.5},
	)
	candidates, err := searcher.CommunityCandidates(t.Context(), search.MethodBM25, search.Query{Text: "council"}, 10, 0)
	if err != nil {
		t.Fatalf("CommunityCandidates: %v", err)
	}
	wantOrder := []string{"com-a-2", "com-a-1"}
	wantScores := []float64{6, 2.5}
	for i, candidate := range candidates {
		if candidate.UUID != wantOrder[i] || candidate.Score != wantScores[i] {
			t.Fatalf("candidate %d = %v, want %q at %v", i, candidate, wantOrder[i], wantScores[i])
		}
	}
}

// TestNeo4jCancelledContextIsClassified pins the error taxonomy.
func TestNeo4jCancelledContextIsClassified(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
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
