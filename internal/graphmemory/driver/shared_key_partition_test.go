package driver

import (
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

func sharedGraphView(t *testing.T, groupID *string) (*Root, *GraphView) {
	t.Helper()
	root, err := New(Config{
		Addr:            "unused-local",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })
	root.initializer = &scriptedInitializer{}
	return root, root.View(groupID)
}

func wantValidationError(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		t.Fatal("expected a validation error, got nil")
	}
	graphErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || graphErr.Kind != grapherr.KindValidation {
		t.Fatalf("expected Validation-kind grapherr, got %v", err)
	}
}

// Public search on the shared default key must constrain every retrieval
// path to the view's logical partition, including the no-filter spelling.
func TestSharedKeySearchScopesLogicalPartition(t *testing.T) {
	t.Parallel()

	_, view := sharedGraphView(t, nil)
	exec := &fakeExecutor{}
	searcher, err := NewFalkorSearcher(exec, view, nil, func() bool { return true })
	if err != nil {
		t.Fatalf("NewFalkorSearcher: %v", err)
	}

	if _, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "fox"}, 5, 0, nil); err != nil {
		t.Fatalf("edge BM25: %v", err)
	}
	if got := exec.calls[0].params["query"]; got != `(@group_id:"\_") (fox)` {
		t.Fatalf("edge BM25 query = %q, want the reserved partition prefix", got)
	}
	if got := exec.calls[0].params["group_ids"]; !slices.Equal(got.([]string), []string{"_"}) {
		t.Fatalf("edge BM25 group_ids = %v, want [_]", got)
	}

	for name, call := range map[string]func() error{
		"edge similarity": func() error {
			_, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.5, nil)
			return err
		},
		"node similarity": func() error {
			_, err := searcher.NodeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.5, nil)
			return err
		},
		"community similarity": func() error {
			_, err := searcher.CommunityCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.5)
			return err
		},
	} {
		exec.calls = nil
		if err := call(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(exec.calls) != 1 {
			t.Fatalf("%s dispatched %d statements, want 1", name, len(exec.calls))
		}
		dispatched := exec.calls[0]
		if !strings.Contains(dispatched.query, "vec.cosineDistance") {
			t.Fatalf("%s must use the exact scan on the shared key:\n%s", name, dispatched.query)
		}
		if strings.Contains(dispatched.query, "db.idx.vector.query") {
			t.Fatalf("%s must not use the unfiltered vector index on the shared key:\n%s", name, dispatched.query)
		}
		if !strings.Contains(dispatched.query, "group_id IN $group_ids") {
			t.Fatalf("%s must carry the partition predicate:\n%s", name, dispatched.query)
		}
		if got := dispatched.params["group_ids"]; !slices.Equal(got.([]string), []string{"_"}) {
			t.Fatalf("%s group_ids = %v, want [_]", name, got)
		}
	}

	// The literal default_db logical group is distinct from the reserved one.
	literal := "default_db"
	_, literalView := sharedGraphView(t, &literal)
	literalExec := &fakeExecutor{}
	literalSearcher, err := NewFalkorSearcher(literalExec, literalView, []string{literal}, func() bool { return true })
	if err != nil {
		t.Fatalf("NewFalkorSearcher literal: %v", err)
	}
	if _, err := literalSearcher.NodeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.5, nil); err != nil {
		t.Fatalf("literal node similarity: %v", err)
	}
	if got := literalExec.calls[0].params["group_ids"]; !slices.Equal(got.([]string), []string{literal}) {
		t.Fatalf("literal group_ids = %v, want [%s]", got, literal)
	}

	// A dedicated chat graph keeps its existing ANN route.
	chat := "chat-123"
	_, chatView := sharedGraphView(t, &chat)
	chatExec := &fakeExecutor{}
	chatSearcher, err := NewFalkorSearcher(chatExec, chatView, []string{chat}, func() bool { return true })
	if err != nil {
		t.Fatalf("NewFalkorSearcher chat: %v", err)
	}
	if _, err := chatSearcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: testVector(4)}, 5, 0.5, nil); err != nil {
		t.Fatalf("chat edge similarity: %v", err)
	}
	if !strings.Contains(chatExec.calls[0].query, "db.idx.vector.queryRelationships") {
		t.Fatalf("dedicated chat graph must keep the ANN route:\n%s", chatExec.calls[0].query)
	}
}

// Ingestion dedup similarity on the shared key must not use the unfiltered
// vector index; it routes through the exact group-scoped scan.
func TestSharedKeyIngestionSimilarityUsesExactPartition(t *testing.T) {
	t.Parallel()

	root, conn := newDispatchRoot(t, time.Second)
	root.initializer = &scriptedInitializer{}
	view := root.View(nil)
	if _, err := root.IngestionNodeSimilarity(t.Context(), view, testVector(4), view.GroupID(), 5, 0.5); err != nil {
		t.Fatalf("IngestionNodeSimilarity: %v", err)
	}
	calls := conn.doCalls()
	if len(calls) != 1 {
		t.Fatalf("wire calls = %d, want 1", len(calls))
	}
	query, _ := calls[0][2].(string)
	if strings.Contains(query, "db.idx.vector.queryNodes") {
		t.Fatalf("shared-key ingestion similarity must not use the vector index:\n%s", query)
	}
	if !strings.Contains(query, "group_id IN $group_ids") {
		t.Fatalf("shared-key ingestion similarity must carry the partition predicate:\n%s", query)
	}
	if !strings.Contains(query, "group_ids=") || !strings.Contains(query, `"_"`) {
		t.Fatalf("shared-key ingestion similarity must bind the reserved partition:\n%s", query)
	}
}

// Reads, hydration and UUID-keyed mutations on the shared key must be
// partition-scoped at the provider boundary.
func TestSharedKeyHydrationAndMutationsScopePartition(t *testing.T) {
	t.Parallel()

	_, view := sharedGraphView(t, nil)
	exec := newRecordingExecutor()
	entityRepo := &EntityNodeRepo{view: view, exec: exec}
	if _, err := entityRepo.GetByUUIDs(t.Context(), []string{"n1"}); err != nil {
		t.Fatalf("GetByUUIDs: %v", err)
	}
	stmt := exec.statements[len(exec.statements)-1]
	if !strings.Contains(stmt.query, "n.group_id = $group_id") || stmt.params["group_id"] != "_" {
		t.Fatalf("GetByUUIDs must scope to the view partition: query=%s params=%v", stmt.query, stmt.params)
	}

	edgeExec := newRecordingExecutor()
	edgeRepo := &EdgeRepo{view: view, exec: edgeExec}
	if _, err := edgeRepo.GetEntityEdgeByUUIDs(t.Context(), []string{"e1"}); err != nil {
		t.Fatalf("GetEntityEdgeByUUIDs: %v", err)
	}
	stmt = edgeExec.statements[len(edgeExec.statements)-1]
	if !strings.Contains(stmt.query, "e.group_id = $group_id") || stmt.params["group_id"] != "_" {
		t.Fatalf("GetEntityEdgeByUUIDs must scope to the view partition: query=%s params=%v", stmt.query, stmt.params)
	}

	incidentExec := newRecordingExecutor()
	incidentRepo := &EdgeRepo{view: view, exec: incidentExec}
	if _, err := incidentRepo.GetIncidentByNodeUUIDs(t.Context(), []string{"n1"}); err != nil {
		t.Fatalf("GetIncidentByNodeUUIDs: %v", err)
	}
	stmt = incidentExec.statements[len(incidentExec.statements)-1]
	if !strings.Contains(stmt.query, "e.group_id = $group_id") || stmt.params["group_id"] != "_" {
		t.Fatalf("GetIncidentByNodeUUIDs must scope to the view partition: query=%s params=%v", stmt.query, stmt.params)
	}

	// Writes keep partition identity so the same UUID in the other logical
	// group is not overwritten.
	writeExec := newRecordingExecutor()
	writeExec.respond = respondEntityReads(nil)
	writeRepo := &EntityNodeRepo{view: view, exec: writeExec}
	node := validNode("n1")
	node.GroupID = "_"
	if err := writeRepo.Save(t.Context(), node); err != nil {
		t.Fatalf("Save entity: %v", err)
	}
	saves := writeExec.writes()
	if len(saves) != 1 || !strings.Contains(saves[0].query, "MERGE (n:Entity {uuid: node.uuid, group_id: node.group_id})") {
		t.Fatalf("shared-key node write must keep the partition identity: %+v", saves)
	}

	edgeWriteExec := newRecordingExecutor()
	edgeWriteRepo := &EdgeRepo{view: view, exec: edgeWriteExec}
	edge := validEdge("e1")
	edge.GroupID = "_"
	if err := edgeWriteRepo.SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{edge}); err != nil {
		t.Fatalf("SaveEntityEdgeBatch: %v", err)
	}
	edgeSaves := edgeWriteExec.writes()
	if len(edgeSaves) != 1 || !strings.Contains(edgeSaves[0].query, "group_id: edge.group_id") {
		t.Fatalf("shared-key edge write must scope endpoints and identity by partition: %+v", edgeSaves)
	}
}

// DeleteGroup refuses to drop the shared physical key because that would
// destroy both logical partitions. The rejection happens before any server
// dispatch and leaves readiness untouched.
func TestSharedKeyDeleteGroupRejectedBeforeDispatch(t *testing.T) {
	t.Parallel()

	h := newTestHarness(t)
	h.ops.graphs = []string{defaultGraphKey}
	view := h.root.View(nil)
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	for _, groupID := range []string{"_", defaultGraphKey} {
		err := h.root.DeleteGroup(t.Context(), groupID)
		wantValidationError(t, err)
		if got := h.ops.connects.Load(); got != 0 {
			t.Fatalf("DeleteGroup(%q) connected %d times, want 0", groupID, got)
		}
		if got := h.ops.lists.Load(); got != 0 {
			t.Fatalf("DeleteGroup(%q) listed %d times, want 0", groupID, got)
		}
		if got := h.ops.drops.Load(); got != 0 {
			t.Fatalf("DeleteGroup(%q) dropped %d times, want 0", groupID, got)
		}
	}
	if state := h.root.Readiness(defaultGraphKey).State; state != StateReady {
		t.Fatalf("readiness state = %s, want the rejected deletion to leave it ready", state)
	}
}

// Explicitly empty label lists are rejected before dispatch; nil and
// non-empty label lists preserve their existing behavior.
func TestFalkorEmptyLabelFiltersRejectedBeforeDispatch(t *testing.T) {
	t.Parallel()

	nodeCases := []struct {
		name         string
		filter       *search.NodeSearchFilter
		wantErr      bool
		wantDispatch bool
	}{
		{name: "unset", filter: nil, wantDispatch: true},
		{name: "non-empty", filter: &search.NodeSearchFilter{NodeLabels: []string{"Person"}}, wantDispatch: true},
		{name: "empty", filter: &search.NodeSearchFilter{NodeLabels: []string{}}, wantErr: true},
	}
	for _, tc := range nodeCases {
		t.Run("node "+tc.name, func(t *testing.T) {
			searcher, exec := testSearcher(t, []string{"g1"}, false)
			_, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "fox"}, 5, 0, tc.filter)
			if tc.wantErr {
				wantValidationError(t, err)
				if len(exec.calls) != 0 {
					t.Fatalf("empty node labels must not dispatch, got %d calls", len(exec.calls))
				}
			} else if err != nil {
				t.Fatalf("NodeCandidates: %v", err)
			} else if !tc.wantDispatch || len(exec.calls) != 1 {
				t.Fatalf("dispatched %d calls, want 1", len(exec.calls))
			}
		})
	}

	edgeCases := []struct {
		name         string
		filter       *search.EdgeSearchFilter
		wantErr      bool
		wantDispatch bool
	}{
		{name: "unset", filter: nil, wantDispatch: true},
		{name: "non-empty", filter: &search.EdgeSearchFilter{NodeLabels: []string{"Person"}}, wantDispatch: true},
		{name: "empty", filter: &search.EdgeSearchFilter{NodeLabels: []string{}}, wantErr: true},
	}
	for _, tc := range edgeCases {
		t.Run("edge "+tc.name, func(t *testing.T) {
			searcher, exec := testSearcher(t, []string{"g1"}, false)
			_, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "fox"}, 5, 0, tc.filter)
			if tc.wantErr {
				wantValidationError(t, err)
				if len(exec.calls) != 0 {
					t.Fatalf("empty edge labels must not dispatch, got %d calls", len(exec.calls))
				}
			} else if err != nil {
				t.Fatalf("EdgeCandidates: %v", err)
			} else if !tc.wantDispatch || len(exec.calls) != 1 {
				t.Fatalf("dispatched %d calls, want 1", len(exec.calls))
			}
		})
	}
}
