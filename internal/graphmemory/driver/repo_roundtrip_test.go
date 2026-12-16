package driver

import (
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// mustRepoRoot builds a fresh root with the scripted initializer attached
// and returned, so tests can assert how many initialization attempts ran.
func mustRepoRoot(t *testing.T) (*Root, *scriptedInitializer) {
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
	init := &scriptedInitializer{}
	root.initializer = init
	return root, init
}

// communityReadRow shapes a stored-community row exactly as the pinned
// client returns one. embedding mirrors one of the vecf32 read-back shapes:
// []any of float64 (generic list reply), []float32 or []float64.
func communityReadRow(uuid string, embedding any) map[string]any {
	return map[string]any{
		"uuid":           uuid,
		"name":           fmt.Sprintf("community-%s", uuid),
		"group_id":       "repo-test",
		"created_at":     "2026-10-31T09:00:00+00:00",
		"name_embedding": embedding,
		"summary":        fmt.Sprintf("summary of %s", uuid),
	}
}

// respondCommunityReads serves the community by-UUID read; every other
// statement (the MERGE write) answers empty.
func respondCommunityReads(rows []map[string]any) func(repoStatement) ([]map[string]any, error) {
	return func(stmt repoStatement) ([]map[string]any, error) {
		if strings.Contains(stmt.query, "MATCH (c:Community {uuid: $uuid})") {
			return rows, nil
		}
		return nil, nil
	}
}

// entityEdgeReadRow shapes a stored-entity-edge row exactly as the pinned
// client returns one: attributes under properties(e) as a map, lists as
// []any.
func entityEdgeReadRow(edge models.EntityEdge) map[string]any {
	attributes := map[string]any{}
	maps.Copy(attributes, edge.Attributes)
	return map[string]any{
		"uuid":             edge.UUID,
		"group_id":         edge.GroupID,
		"source_node_uuid": edge.SourceNodeUUID,
		"target_node_uuid": edge.TargetNodeUUID,
		"created_at":       utils.FormatPythonISO(edge.CreatedAt),
		"name":             edge.Name,
		"fact":             edge.Fact,
		"episodes":         []any{"ep-1"},
		"attributes":       attributes,
	}
}

// respondEntityEdgeReads serves the tolerant single-edge read every merge
// performs before writing.
func respondEntityEdgeReads(rows []map[string]any) func(repoStatement) ([]map[string]any, error) {
	return func(stmt repoStatement) ([]map[string]any, error) {
		if strings.Contains(stmt.query, "RELATES_TO {uuid: $uuid}") {
			return rows, nil
		}
		return nil, nil
	}
}

// Every community read variant returns the stored name embedding, in each
// list shape the pinned client can hand back, so a read node keeps the
// vector its save-side validation requires.
func TestCommunityReadsReturnStoredEmbedding(t *testing.T) {
	t.Parallel()
	want := []float32{0.1, 0.2, 0.3, 0.4}
	cases := []struct {
		name      string
		embedding any
	}{
		{"any-list", []any{float64(0.1), float64(0.2), float64(0.3), float64(0.4)}},
		{"float32-list", []float32{0.1, 0.2, 0.3, 0.4}},
		{"float64-list", []float64{0.1, 0.2, 0.3, 0.4}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			exec := newRecordingExecutor()
			row := communityReadRow("c-1", tc.embedding)
			exec.respond = func(repoStatement) ([]map[string]any, error) {
				return []map[string]any{row}, nil
			}
			factory := repoWith(t, exec)
			communities := &CommunityNodeRepo{view: factory.view, exec: factory.exec}

			byUUID, err := communities.GetByUUID(t.Context(), "c-1")
			if err != nil {
				t.Fatalf("GetByUUID: %v", err)
			}
			if !slices.Equal(byUUID.NameEmbedding, want) {
				t.Fatalf("GetByUUID must return the stored vector, got %v", byUUID.NameEmbedding)
			}

			byUUIDs, err := communities.GetByUUIDs(t.Context(), []string{"c-1"})
			if err != nil || len(byUUIDs) != 1 {
				t.Fatalf("GetByUUIDs: %v %v", byUUIDs, err)
			}
			if !slices.Equal(byUUIDs[0].NameEmbedding, want) {
				t.Fatalf("GetByUUIDs must return the stored vector, got %v", byUUIDs[0].NameEmbedding)
			}

			byGroup, err := communities.GetByGroupIDs(t.Context(), []string{"repo-test"}, -1)
			if err != nil || len(byGroup) != 1 {
				t.Fatalf("GetByGroupIDs: %v %v", byGroup, err)
			}
			if !slices.Equal(byGroup[0].NameEmbedding, want) {
				t.Fatalf("GetByGroupIDs must return the stored vector, got %v", byGroup[0].NameEmbedding)
			}
		})
	}
}

// A community read through GetByUUID flows straight back through
// SaveBatch: the decoded vector passes the save-side dimension validation
// unchanged and the dispatched write carries the same values.
func TestCommunityReadThenSaveRoundTripsEmbedding(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	exec.respond = respondCommunityReads([]map[string]any{
		communityReadRow("c-rt", []any{float64(1), float64(0), float64(0), float64(0)}),
	})
	factory := repoWith(t, exec)
	communities := &CommunityNodeRepo{view: factory.view, exec: factory.exec}

	read, err := communities.GetByUUID(t.Context(), "c-rt")
	if err != nil {
		t.Fatalf("GetByUUID: %v", err)
	}
	if !slices.Equal(read.NameEmbedding, repoVec()) {
		t.Fatalf("read must carry the stored vector, got %v", read.NameEmbedding)
	}
	if err := communities.SaveBatch(t.Context(), []models.CommunityNode{read}); err != nil {
		t.Fatalf("SaveBatch after a read must succeed, got %v", err)
	}
	writes := exec.writes()
	if len(writes) != 1 {
		t.Fatalf("expected one write statement, got %d", len(writes))
	}
	got, ok := writes[0].params["name_embedding"].([]any)
	if !ok || len(got) != len(read.NameEmbedding) {
		t.Fatalf("write must carry the read vector, got %T %v", writes[0].params["name_embedding"], writes[0].params)
	}
	for i, value := range got {
		if value != float64(read.NameEmbedding[i]) {
			t.Fatalf("write vector element %d = %v, want %v", i, value, read.NameEmbedding[i])
		}
	}
}

// A directly constructed view with an invalid group ID is rejected at the
// shared dispatch seam before readiness and any statement: neither the
// initializer nor the executor may run for that key.
func TestInvalidGroupViewRejectedBeforeReadinessAndDispatch(t *testing.T) {
	t.Parallel()
	root, init := mustRepoRoot(t)
	exec := newRecordingExecutor()
	repo := &EntityNodeRepo{view: root.View(strPtr("bad group")), exec: exec}
	err := repo.Save(t.Context(), validNode("gate-invalid"))
	if err == nil {
		t.Fatal("saving through an invalid group view must fail")
	}
	assertValidationKind(t, err)
	if !strings.Contains(err.Error(), "bad group") {
		t.Fatalf("rejection must name the offending group ID, got: %v", err)
	}
	if init.attempts.Load() != 0 {
		t.Fatalf("invalid group must not reach initialization, got %d attempts", init.attempts.Load())
	}
	if exec.statementCount() != 0 {
		t.Fatalf("invalid group must dispatch no statements, got %d", exec.statementCount())
	}
}

// A direct EnsureReady call on an invalid view is rejected before any
// initialization attempt, while a valid group still initializes once.
func TestInvalidGroupViewEnsureReadyRejectedBeforeInitialization(t *testing.T) {
	t.Parallel()
	root, init := mustRepoRoot(t)
	err := root.View(strPtr("bad group")).EnsureReady(t.Context())
	if err == nil {
		t.Fatal("EnsureReady through an invalid group view must fail")
	}
	assertValidationKind(t, err)
	if !strings.Contains(err.Error(), "bad group") {
		t.Fatalf("rejection must name the offending group ID, got: %v", err)
	}
	if init.attempts.Load() != 0 {
		t.Fatalf("invalid group must not reach initialization, got %d attempts", init.attempts.Load())
	}
	if err := root.View(strPtr("group-ok")).EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady through a valid group must succeed, got %v", err)
	}
	if init.attempts.Load() != 1 {
		t.Fatalf("valid group must initialize once, got %d attempts", init.attempts.Load())
	}
}

// The documented group-to-key mapping survives dispatch validation: unset
// and underscore route to default_db, an explicit empty string stays its
// own key, and a normal group ID is its own key.
func TestValidGroupVariantsKeepDispatchMapping(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		group   *string
		wantKey string
	}{
		{"unset", nil, "default_db"},
		{"underscore", strPtr("_"), "default_db"},
		{"explicit-empty", strPtr(""), ""},
		{"named", strPtr("group-A"), "group-A"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			root, _ := mustRepoRoot(t)
			exec := newRecordingExecutor()
			exec.respond = respondEntityReads(nil)
			view := root.View(tc.group)
			repo := &EntityNodeRepo{view: view, exec: exec}
			node := validNode("map-ok")
			node.GroupID = view.GroupID()
			if err := repo.Save(t.Context(), node); err != nil {
				t.Fatalf("save through the %s group must dispatch, got %v", tc.name, err)
			}
			writes := exec.writes()
			if len(writes) != 1 {
				t.Fatalf("expected one write statement, got %d", len(writes))
			}
			if writes[0].key != tc.wantKey {
				t.Fatalf("the %s group must write through key %q, got %q", tc.name, tc.wantKey, writes[0].key)
			}
		})
	}
}

// A node batch repeating one UUID merges in submission order: the second
// row prepares against the first row's staged merged attributes instead of
// the same pre-batch read, so the later full-replace write keeps every
// attribute the earlier row added. The final row matches what two
// sequential Save calls would leave.
func TestDuplicateUUIDNodeBatchMergesInOrder(t *testing.T) {
	t.Parallel()
	stored := validNode("dupe-1")
	stored.Attributes = map[string]any{
		"stored": "kept-value",
		"tags":   []string{"old"},
		"doomed": "removed-by-later-row",
	}
	exec := newRecordingExecutor()
	exec.respond = respondEntityReads([]map[string]any{entityNodeReadRow(stored)})

	first := validNode("dupe-1")
	first.Attributes = map[string]any{
		"earlier": "keep",
		"tier":    int64(1),
		"tags":    []string{"first"},
	}
	second := validNode("dupe-1")
	second.Attributes = map[string]any{
		"later":  "new",
		"tier":   int64(2),
		"doomed": nil,
	}
	if err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), []models.EntityNode{first, second}); err != nil {
		t.Fatalf("SaveBatch: %v", err)
	}
	writes := exec.writes()
	if len(writes) != 2 {
		t.Fatalf("one write per row must be dispatched in order, got %d", len(writes))
	}
	firstRow := writes[0].params["nodes"].([]any)[0].(map[string]any)
	if firstRow["tier"] != int64(1) || firstRow["earlier"] != "keep" {
		t.Fatalf("the first row must carry the first submission's merge, got %v", firstRow)
	}
	final := writes[1].params["nodes"].([]any)[0].(map[string]any)
	if final["uuid"] != "dupe-1" {
		t.Fatalf("the final write must target the repeated UUID, got %v", final["uuid"])
	}
	if final["earlier"] != "keep" {
		t.Fatalf("an attribute the earlier row added must survive the later write, got %v", final["earlier"])
	}
	if final["later"] != "new" {
		t.Fatalf("the later row's new key must land, got %v", final["later"])
	}
	if final["tier"] != int64(2) {
		t.Fatalf("a repeated scalar must take the later value, got %v", final["tier"])
	}
	if got := final["tags"].([]string); !slices.Equal(got, []string{"old", "first"}) {
		t.Fatalf("arrays must union across both rows with the later row omitted, got %v", got)
	}
	if final["stored"] != "kept-value" {
		t.Fatalf("a stored key untouched by both rows must survive, got %v", final["stored"])
	}
	if value, present := final["doomed"]; present {
		t.Fatalf("the later row's explicit nil must remove the property, got %v", value)
	}
}

// An edge batch repeating one UUID merges in submission order the same
// way: inside the single UNWIND, the later row's SET r = edge full replace
// carries the union of the stored set and both rows' additive attributes,
// matching sequential saves.
func TestDuplicateUUIDEdgeBatchMergesInOrder(t *testing.T) {
	t.Parallel()
	stored := validEdge("dupe-e")
	stored.Attributes = map[string]any{
		"stored": "kept-value",
		"tags":   []string{"old"},
		"doomed": "removed-by-later-row",
	}
	exec := newRecordingExecutor()
	exec.respond = respondEntityEdgeReads([]map[string]any{entityEdgeReadRow(stored)})

	first := validEdge("dupe-e")
	first.Attributes = map[string]any{
		"earlier": "keep",
		"tags":    []string{"first"},
	}
	second := validEdge("dupe-e")
	second.Attributes = map[string]any{
		"later":  "new",
		"doomed": nil,
	}
	if err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{first, second}); err != nil {
		t.Fatalf("SaveEntityEdgeBatch: %v", err)
	}
	writes := exec.writes()
	if len(writes) != 1 {
		t.Fatalf("an edge batch rides one UNWIND statement, got %d", len(writes))
	}
	rows, ok := writes[0].params["entity_edges"].([]any)
	if !ok || len(rows) != 2 {
		t.Fatalf("the UNWIND must carry both rows, got %T %v", writes[0].params["entity_edges"], writes[0].params)
	}
	firstRow := rows[0].(map[string]any)
	if firstRow["earlier"] != "keep" {
		t.Fatalf("the first row must carry the first submission's merge, got %v", firstRow)
	}
	final := rows[1].(map[string]any)
	if final["uuid"] != "dupe-e" {
		t.Fatalf("the final row must target the repeated UUID, got %v", final["uuid"])
	}
	if final["earlier"] != "keep" {
		t.Fatalf("an attribute the earlier row added must survive the later replace, got %v", final["earlier"])
	}
	if final["later"] != "new" {
		t.Fatalf("the later row's new key must land, got %v", final["later"])
	}
	if got := final["tags"].([]string); !slices.Equal(got, []string{"old", "first"}) {
		t.Fatalf("arrays must union across both rows, got %v", got)
	}
	if final["stored"] != "kept-value" {
		t.Fatalf("a stored key untouched by both rows must survive, got %v", final["stored"])
	}
	if value, present := final["doomed"]; present {
		t.Fatalf("the later row's explicit nil must remove the property, got %v", value)
	}
}

// An invalid edge batch still dispatches nothing: prevalidation runs before
// any read or write, so a bad row rejects the whole batch up front.
func TestInvalidEdgeBatchDispatchesNoWrites(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	bad := validEdge("bad-e")
	bad.Attributes = map[string]any{"bad": map[string]any{"inner": "v"}}
	err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{validEdge("ok-e"), bad})
	if err == nil {
		t.Fatal("invalid edge batch must fail")
	}
	assertValidationKind(t, err)
	if exec.statementCount() != 0 {
		t.Fatalf("invalid edge batch must dispatch nothing, got %d statements", exec.statementCount())
	}
}
