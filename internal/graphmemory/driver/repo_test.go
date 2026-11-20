package driver

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// repoStatement is one dispatched statement as the recording fake saw it.
type repoStatement struct {
	key    string
	query  string
	params map[string]any
}

// repoRecordingExecutor is the repository test scaffolding: it records every
// statement (graph key, query text, parameters) and answers from a scripted
// responder. It never touches a server.
type repoRecordingExecutor struct {
	mu         sync.Mutex
	statements []repoStatement
	respond    func(stmt repoStatement) ([]map[string]any, error)
}

func newRecordingExecutor() *repoRecordingExecutor {
	return &repoRecordingExecutor{}
}

func (e *repoRecordingExecutor) Execute(_ context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	e.mu.Lock()
	stmt := repoStatement{key: key, query: query, params: params}
	e.statements = append(e.statements, stmt)
	e.mu.Unlock()
	if e.respond != nil {
		return e.respond(stmt)
	}
	return nil, nil
}

func (e *repoRecordingExecutor) statementCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.statements)
}

func (e *repoRecordingExecutor) writes() []repoStatement {
	e.mu.Lock()
	defer e.mu.Unlock()
	var writes []repoStatement
	for _, stmt := range e.statements {
		if strings.Contains(stmt.query, "MERGE") {
			writes = append(writes, stmt)
		}
	}
	return writes
}

// repoFactory wires repositories of a fresh, readiness-initialized root to
// the supplied executor, mirroring what View gives production callers.
type repoFactory struct {
	root *Root
	view *GraphView
	exec statementExecutor
}

func repoWith(t *testing.T, exec statementExecutor) repoFactory {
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
	view := root.View(strPtr("repo-test"))
	return repoFactory{root: root, view: view, exec: exec}
}

func (f repoFactory) EntityNodes() *EntityNodeRepo {
	return &EntityNodeRepo{view: f.view, exec: f.exec}
}

func (f repoFactory) Episodes() *EpisodicNodeRepo {
	return &EpisodicNodeRepo{view: f.view, exec: f.exec}
}

func (f repoFactory) Edges() *EdgeRepo {
	return &EdgeRepo{view: f.view, exec: f.exec}
}

func repoVec() []float32 { return []float32{1, 0, 0, 0} }

func validNode(uuid string) models.EntityNode {
	return models.EntityNode{
		UUID:          uuid,
		GroupID:       "repo-test",
		Name:          fmt.Sprintf("node-%s", uuid),
		Summary:       fmt.Sprintf("summary of %s", uuid),
		NameEmbedding: repoVec(),
		Labels:        []string{"Person"},
		Attributes:    map[string]any{"tier": int64(1)},
		CreatedAt:     time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC),
	}
}

func nodeWithNestedAttr() models.EntityNode {
	node := validNode("nested-bad")
	node.Attributes = map[string]any{"bad": map[string]any{"inner": "v"}}
	return node
}

// entityNodeReadRow shapes a stored-entity row exactly as the pinned client
// returns one: attributes flattened into the property map, arrays as []any.
func entityNodeReadRow(node models.EntityNode) map[string]any {
	attributes := map[string]any{}
	for key, value := range node.Attributes {
		attributes[key] = value
	}
	return map[string]any{
		"uuid":       node.UUID,
		"name":       node.Name,
		"group_id":   node.GroupID,
		"created_at": utils.FormatPythonISO(node.CreatedAt),
		"summary":    node.Summary,
		"labels":     []any{"Entity"},
		"attributes": attributes,
	}
}

func validEdge(uuid string) models.EntityEdge {
	return models.EntityEdge{
		UUID:           uuid,
		GroupID:        "repo-test",
		SourceNodeUUID: fmt.Sprintf("src-%s", uuid),
		TargetNodeUUID: fmt.Sprintf("tgt-%s", uuid),
		Name:           "relates to",
		Fact:           "src relates to tgt",
		FactEmbedding:  repoVec(),
		Episodes:       []string{"ep-1"},
		CreatedAt:      time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC),
	}
}

// respondEntityReads serves the tolerant single-node read every merge
// performs before writing.
func respondEntityReads(rows []map[string]any) func(repoStatement) ([]map[string]any, error) {
	return func(stmt repoStatement) ([]map[string]any, error) {
		if strings.Contains(stmt.query, "MATCH (n:Entity {uuid: $uuid})") {
			return rows, nil
		}
		return nil, nil
	}
}

// One invalid item rejects the whole batch before the first statement: the
// recording executor must have seen nothing at all.
func TestBatchPrevalidationZeroWritesOnInvalid(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	batch := []models.EntityNode{validNode("ok-1"), nodeWithNestedAttr()}
	err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), batch)
	if err == nil {
		t.Fatal("invalid batch must fail")
	}
	assertValidationKind(t, err)
	if exec.statementCount() != 0 {
		t.Fatalf("prevalidation must precede first write; got %d statements", exec.statementCount())
	}
}

// An empty batch is a no-op: success, zero statements, no gate dispatch.
func TestSaveBatchEmptyIsNoop(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	if err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), nil); err != nil {
		t.Fatalf("empty batch: %v", err)
	}
	if exec.statementCount() != 0 {
		t.Fatalf("empty batch must not dispatch, got %d statements", exec.statementCount())
	}
}

// A missing get-by-UUID is a Query-kind error with recovery guidance.
func TestGetByUUIDMissingErrors(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	_, err := repoWith(t, exec).EntityNodes().GetByUUID(t.Context(), "ghost")
	if err == nil {
		t.Fatal("missing UUID must error")
	}
	graphErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || graphErr.Kind != grapherr.KindQuery {
		t.Fatalf("missing UUID must be Query kind, got %v", err)
	}
	if !strings.Contains(err.Error(), "not found") || !strings.Contains(err.Error(), "deleted") {
		t.Fatalf("error must be actionable about the missing record, got: %v", err)
	}
}

// The not-found sentinel rides the cause chain: IsNotFound matches the
// missing-UUID error through grapherr wrapping, and stays false for a
// genuine executor failure.
func TestGetByUUIDNotFoundSentinel(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	factory := repoWith(t, exec)

	_, missingErr := factory.Episodes().GetByUUID(t.Context(), "ghost")
	if missingErr == nil {
		t.Fatal("missing UUID must error")
	}
	if !IsNotFound(missingErr) {
		t.Fatalf("missing UUID must carry the not-found sentinel, got %v", missingErr)
	}

	exec.respond = func(repoStatement) ([]map[string]any, error) {
		return nil, errors.New("connection refused")
	}
	_, failedErr := factory.Episodes().GetByUUID(t.Context(), "present-or-not")
	if failedErr == nil {
		t.Fatal("executor failure must error")
	}
	if IsNotFound(failedErr) {
		t.Fatalf("executor failure must not read as not-found, got %v", failedErr)
	}
}

// Empty results are tolerated everywhere EXCEPT the two documented edge
// variants: episodic (MENTIONS) get-by-UUIDs and both edge get-by-group-IDs
// raise on empty; every node variant and the entity-edge UUID variant stay
// tolerant, including with an empty UUID list.
func TestGetByUUIDsEmptyToleratedExceptVariants(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	factory := repoWith(t, exec)

	nodes, err := factory.EntityNodes().GetByUUIDs(t.Context(), []string{"ghost"})
	if err != nil || len(nodes) != 0 {
		t.Fatalf("entity nodes get-by-UUIDs must tolerate empty, got %v %v", nodes, err)
	}
	nodes, err = factory.EntityNodes().GetByUUIDs(t.Context(), nil)
	if err != nil || len(nodes) != 0 {
		t.Fatalf("entity nodes get-by-UUIDs must tolerate an empty list, got %v %v", nodes, err)
	}

	edges, err := factory.Edges().GetEntityEdgeByUUIDs(t.Context(), []string{"ghost"})
	if err != nil || len(edges) != 0 {
		t.Fatalf("entity edges get-by-UUIDs must tolerate empty, got %v %v", edges, err)
	}

	if _, err := factory.Edges().GetMentionsByUUIDs(t.Context(), []string{"ghost"}); err == nil {
		t.Fatal("mentions get-by-UUIDs must raise on empty results")
	} else if graphErr, ok := errors.AsType[*grapherr.Error](err); !ok || graphErr.Kind != grapherr.KindQuery {
		t.Fatalf("mentions empty raise must be Query kind, got %v", err)
	}
}

// GetByGroupIDs fans out one statement per group ID against that group's
// own graph key, merges in group order, sorts by UUID descending with plain
// byte-wise comparison ("9" before "10"), and applies the limit in package
// code on top of the per-graph LIMIT.
func TestGetByGroupIDsMergeSortLimit(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	byGroup := map[string][]map[string]any{
		"g1": {entityNodeReadRow(validNode("10")), entityNodeReadRow(validNode("2"))},
		"g2": {entityNodeReadRow(validNode("9")), entityNodeReadRow(validNode("1"))},
	}
	exec.respond = func(stmt repoStatement) ([]map[string]any, error) {
		return byGroup[stmt.params["group_ids"].([]string)[0]], nil
	}
	nodes, err := repoWith(t, exec).EntityNodes().GetByGroupIDs(t.Context(), []string{"g1", "g2"}, 3)
	if err != nil {
		t.Fatalf("GetByGroupIDs: %v", err)
	}
	if exec.statementCount() != 2 {
		t.Fatalf("expected one statement per group ID, got %d", exec.statementCount())
	}
	first := exec.statements[0]
	if first.key != "g1" || !slices.Equal(first.params["group_ids"].([]string), []string{"g1"}) {
		t.Fatalf("per-group statement must target that group's key, got key=%q params=%v", first.key, first.params)
	}
	if !strings.Contains(first.query, "ORDER BY n.uuid DESC") || !strings.Contains(first.query, "LIMIT $limit") {
		t.Fatalf("per-group query must sort descending and carry the limit, got:\n%s", first.query)
	}
	if first.params["limit"] != 3 {
		t.Fatalf("per-graph limit must ride the query, got %v", first.params["limit"])
	}
	got := make([]string, len(nodes))
	for i, node := range nodes {
		got[i] = node.UUID
	}
	// Byte-wise descending: "9" > "2" > "10" > "1"; limit 3 keeps the first
	// three. A numeric sort would place "10" above "9".
	want := []string{"9", "2", "10"}
	if !slices.Equal(got, want) {
		t.Fatalf("merge/sort/limit wrong: got %v want %v", got, want)
	}

	// The node variants tolerate an empty merged result; the edge variants
	// raise.
	exec.respond = nil
	if nodes, err := repoWith(t, exec).EntityNodes().GetByGroupIDs(t.Context(), []string{"empty-group"}, -1); err != nil || len(nodes) != 0 {
		t.Fatalf("node group read must tolerate empty, got %v %v", nodes, err)
	}
	if _, err := repoWith(t, exec).Edges().GetByGroupIDs(t.Context(), []string{"empty-group"}, -1); err == nil {
		t.Fatal("entity edge group read must raise on empty")
	}
	if _, err := repoWith(t, exec).Edges().GetMentionsByGroupIDs(t.Context(), []string{"empty-group"}, -1); err == nil {
		t.Fatal("mentions group read must raise on empty")
	}
}

// The entity edge write path always persists reference_time: an ISO string
// when the edge carries one, an explicit null (property removal) when it
// does not, where the pinned server operations would simply omit the key.
// The ISO value must be byte-identical to utils.FormatPythonISO output.
func TestEntityEdgePersistsReferenceTimeAlways(t *testing.T) {
	t.Parallel()
	reference := time.Date(2026, 10, 31, 8, 30, 15, 500000000, time.UTC)
	set := validEdge("ref-set")
	set.ReferenceTime = &reference
	exec := newRecordingExecutor()
	exec.respond = respondEntityReads(nil)
	if err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{set}); err != nil {
		t.Fatalf("SaveEntityEdgeBatch: %v", err)
	}
	writes := exec.writes()
	if len(writes) != 1 {
		t.Fatalf("expected one write statement, got %d", len(writes))
	}
	row := writeEdgeRow(t, writes[0], "ref-set")
	got, ok := row["reference_time"].(string)
	if !ok {
		t.Fatalf("reference_time must be persisted as a string, got %T", row["reference_time"])
	}
	if want := utils.FormatPythonISO(reference); got != want {
		t.Fatalf("reference_time ISO encoding mismatch:\ngot  %q\nwant %q", got, want)
	}

	// The nil path: the key is present with a null parameter instead of
	// being omitted from the row.
	unset := validEdge("ref-nil")
	exec2 := newRecordingExecutor()
	exec2.respond = respondEntityReads(nil)
	if err := repoWith(t, exec2).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{unset}); err != nil {
		t.Fatalf("SaveEntityEdgeBatch: %v", err)
	}
	row = writeEdgeRow(t, exec2.writes()[0], "ref-nil")
	value, present := row["reference_time"]
	if !present || value != nil {
		t.Fatalf("unset reference_time must be an explicit null parameter (removal), got present=%v value=%v", present, value)
	}
}

func writeEdgeRow(t *testing.T, stmt repoStatement, uuid string) map[string]any {
	t.Helper()
	rows, ok := stmt.params["entity_edges"].([]any)
	if !ok || len(rows) != 1 {
		t.Fatalf("write must carry one edge row, got %T %v", stmt.params["entity_edges"], stmt.params)
	}
	row, ok := rows[0].(map[string]any)
	if !ok {
		t.Fatalf("edge row must be a map, got %T", rows[0])
	}
	if row["uuid"] != uuid {
		t.Fatalf("wrong edge row carried: %v", row["uuid"])
	}
	return row
}

// Saving a node whose attributes extend a stored node's keys preserves the
// prior values the incoming set omits and adds the new ones on the write
// path: repeated scalars overlay (incoming wins, one save can update),
// scalar arrays union across old and new, explicit nil removes. The test
// goes through SaveBatch, not the merge helper.
func TestAttributeMergeAdditiveOnWritePaths(t *testing.T) {
	t.Parallel()
	stored := validNode("merge-1")
	stored.Attributes = map[string]any{
		"tier":   int64(1),
		"tags":   []string{"old"},
		"stored": "kept-value",
	}
	exec := newRecordingExecutor()
	exec.respond = respondEntityReads([]map[string]any{entityNodeReadRow(stored)})

	incoming := validNode("merge-1")
	incoming.Attributes = map[string]any{
		"tier":  int64(2),        // repeated scalar: incoming value wins
		"tags":  []string{"new"}, // union with stored
		"fresh": "added",         // new key: added
		"gone":  nil,             // explicit nil: removal channel
	}
	if err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), []models.EntityNode{incoming}); err != nil {
		t.Fatalf("SaveBatch: %v", err)
	}
	writes := exec.writes()
	if len(writes) != 1 {
		t.Fatalf("expected one write statement, got %d", len(writes))
	}
	rows := writes[0].params["nodes"].([]any)
	row := rows[0].(map[string]any)
	if row["tier"] != int64(2) {
		t.Fatalf("repeated scalar must take the incoming value, got %v", row["tier"])
	}
	if got := row["tags"].([]string); !slices.Equal(got, []string{"old", "new"}) {
		t.Fatalf("scalar arrays must union stored-first, got %v", got)
	}
	if row["fresh"] != "added" {
		t.Fatalf("new key must be added, got %v", row["fresh"])
	}
	if row["stored"] != "kept-value" {
		t.Fatalf("untouched stored key must survive, got %v", row["stored"])
	}
	if value, present := row["gone"]; present && value != nil {
		t.Fatalf("explicit nil must remove the property, got present=%v value=%v", present, value)
	}
	// Base fields come from the incoming node; an attribute named like a
	// base field is never persisted.
	if row["summary"] != incoming.Summary {
		t.Fatalf("base summary must be written from the incoming node, got %v", row["summary"])
	}
}

// Arrays whose element kinds disagree across stored and incoming sets are
// rejected with a clear error instead of coerced, and no write is issued
// (the pre-write read may have run).
func TestAttributeMergeRejectsMixedScalarArrays(t *testing.T) {
	t.Parallel()
	stored := validNode("mix-1")
	stored.Attributes = map[string]any{"tags": []any{"a"}}
	exec := newRecordingExecutor()
	exec.respond = respondEntityReads([]map[string]any{entityNodeReadRow(stored)})

	incoming := validNode("mix-1")
	incoming.Attributes = map[string]any{"tags": []int64{1}}
	err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), []models.EntityNode{incoming})
	if err == nil {
		t.Fatal("mixed scalar array types must be rejected")
	}
	assertValidationKind(t, err)
	if !strings.Contains(err.Error(), `"tags"`) {
		t.Fatalf("rejection must name the offending attribute, got: %v", err)
	}
	if len(exec.writes()) != 0 {
		t.Fatalf("rejected merge must not write, got %d write statements", len(exec.writes()))
	}
}

// The episode re-add primitive: stored content wins, caller fields are
// discarded, and the persisted entity_edges list is REPLACED with the new
// extraction's UUIDs, not merged. A new UUID stores the caller's episode.
func TestSaveEpisodeGetOrUpdateReplacesEntityEdges(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	storedRow := map[string]any{
		"uuid":               "ep-1",
		"name":               "stored-name",
		"group_id":           "repo-test",
		"source":             "message",
		"source_description": "stored-desc",
		"content":            "stored content wins",
		"created_at":         "2026-10-30T09:00:00+00:00",
		"valid_at":           "2026-10-30T08:00:00+00:00",
		"entity_edges":       []any{"stale-edge"},
	}
	exec.respond = func(stmt repoStatement) ([]map[string]any, error) {
		if strings.Contains(stmt.query, "MATCH (e:Episodic {uuid: $uuid})") {
			return []map[string]any{storedRow}, nil
		}
		return nil, nil
	}
	caller := models.EpisodicNode{
		UUID:        "ep-1",
		GroupID:     "repo-test",
		Name:        "caller-name",
		Content:     "caller content discarded",
		Source:      models.SourceText,
		ValidAt:     time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC),
		CreatedAt:   time.Date(2026, 10, 31, 9, 0, 1, 0, time.UTC),
		EntityEdges: []string{"new-edge-1", "new-edge-2"},
	}
	got, err := repoWith(t, exec).Edges().SaveEpisodeGetOrUpdate(t.Context(), caller)
	if err != nil {
		t.Fatalf("SaveEpisodeGetOrUpdate: %v", err)
	}
	if got.Name != "stored-name" || got.Content != "stored content wins" {
		t.Fatalf("stored episode content must win, got name=%q content=%q", got.Name, got.Content)
	}
	if !slices.Equal(got.EntityEdges, []string{"new-edge-1", "new-edge-2"}) {
		t.Fatalf("entity edges must be replaced, got %v", got.EntityEdges)
	}
	var writeRow map[string]any
	for _, stmt := range exec.writes() {
		if rows, ok := stmt.params["episodes"].([]any); ok {
			writeRow = rows[0].(map[string]any)
		}
	}
	if writeRow == nil {
		t.Fatal("episode write must have been dispatched")
	}
	if writeRow["content"] != "stored content wins" || writeRow["name"] != "stored-name" {
		t.Fatalf("persisted row must carry stored content, got %v", writeRow)
	}
	if !slices.Equal(writeRow["entity_edges"].([]string), []string{"new-edge-1", "new-edge-2"}) {
		t.Fatalf("persisted entity_edges must be the replaced list, got %v", writeRow["entity_edges"])
	}

	// New UUID: the caller's episode is stored as given.
	exec2 := newRecordingExecutor()
	exec2.respond = func(stmt repoStatement) ([]map[string]any, error) {
		return nil, nil
	}
	fresh := caller
	fresh.UUID = "ep-2"
	got, err = repoWith(t, exec2).Edges().SaveEpisodeGetOrUpdate(t.Context(), fresh)
	if err != nil {
		t.Fatalf("SaveEpisodeGetOrUpdate (new): %v", err)
	}
	if got.UUID != "ep-2" || got.Content != caller.Content {
		t.Fatalf("new episode must keep caller content, got %+v", got)
	}
}

// GetByUUIDs passes the UUID list through verbatim, duplicates included:
// the server matches each node once, and no client-side dedup reorders or
// shrinks the request.
func TestGetByUUIDsDuplicateUUIDsPreserved(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	_, err := repoWith(t, exec).EntityNodes().GetByUUIDs(t.Context(), []string{"a", "a", "b"})
	if err != nil {
		t.Fatalf("GetByUUIDs: %v", err)
	}
	if exec.statementCount() != 1 {
		t.Fatalf("expected one statement, got %d", exec.statementCount())
	}
	got := exec.statements[0].params["uuids"].([]string)
	if !slices.Equal(got, []string{"a", "a", "b"}) {
		t.Fatalf("UUID list must pass through verbatim, got %v", got)
	}
}

// Every repository operation crosses the readiness gate before any
// statement dispatch: the first dispatching call initializes the graph key,
// a failed initialization rejects with zero statements, and the
// initialization event strictly precedes the first statement.
func TestRepositoryOpsGateReadinessBeforeDispatch(t *testing.T) {
	t.Parallel()

	var events []string
	var eventsMu sync.Mutex
	record := func(event string) {
		eventsMu.Lock()
		defer eventsMu.Unlock()
		events = append(events, event)
	}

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
	init.hook = func(context.Context, string) { record("init") }
	root.initializer = init

	exec := &sequencedExecutor{record: record}
	repo := &EntityNodeRepo{view: root.View(strPtr("gate-test")), exec: exec}

	if err := repo.SaveBatch(t.Context(), []models.EntityNode{validNode("gated-1")}); err != nil {
		t.Fatalf("SaveBatch: %v", err)
	}
	if init.attempts.Load() != 1 {
		t.Fatalf("first dispatching operation must initialize the key, got %d attempts", init.attempts.Load())
	}
	eventsMu.Lock()
	defer eventsMu.Unlock()
	if len(events) < 2 || events[0] != "init" {
		t.Fatalf("readiness must be consulted before any dispatch, got events %v", events)
	}
	for _, event := range events[1:] {
		if event != "stmt" {
			t.Fatalf("only statements may follow initialization, got %v", events)
		}
	}

	// A failed initialization rejects the operation with zero statements:
	// the gate blocks dispatch, the operation never reaches the executor.
	root2, err := New(Config{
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
	t.Cleanup(func() { _ = root2.Close() })
	failing := &scriptedInitializer{}
	failing.fail = func(int32) error { return errors.New("index build failed") }
	root2.initializer = failing
	blocked := newRecordingExecutor()
	repo2 := &EntityNodeRepo{view: root2.View(strPtr("gate-fail")), exec: blocked}
	err = repo2.SaveBatch(t.Context(), []models.EntityNode{validNode("blocked-1")})
	if err == nil {
		t.Fatal("failed initialization must reject the save")
	}
	if graphErr, ok := errors.AsType[*grapherr.Error](err); !ok || graphErr.Kind != grapherr.KindReadiness {
		t.Fatalf("failed initialization must surface as Readiness kind, got %v", err)
	}
	if blocked.statementCount() != 0 {
		t.Fatalf("a failed gate must dispatch zero statements, got %d", blocked.statementCount())
	}
}

// sequencedExecutor records statements into the shared event log the gate
// test uses to prove initialization strictly precedes dispatch.
type sequencedExecutor struct {
	record func(string)
}

func (e *sequencedExecutor) Execute(_ context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	e.record("stmt")
	return nil, nil
}

// Optional string lists (episode entity_edges, edge episodes) encode a nil
// slice as the null that removes the property, and a present empty slice as
// an explicit empty list; neither may trip the parameter boundary's
// nil-slice rejection.
func TestOptionalListsWriteNullWhenNil(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	exec.respond = respondEntityReads(nil)
	edge := validEdge("opt-1")
	edge.Episodes = nil
	if err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{edge}); err != nil {
		t.Fatalf("SaveEntityEdgeBatch with nil episodes: %v", err)
	}
	row := writeEdgeRow(t, exec.writes()[0], "opt-1")
	if value, present := row["episodes"]; !present || value != nil {
		t.Fatalf("nil episodes must write an explicit null parameter, got present=%v value=%v", present, value)
	}

	exec2 := newRecordingExecutor()
	episode := models.EpisodicNode{
		UUID:      "opt-ep-1",
		GroupID:   "repo-test",
		Name:      "no edges yet",
		Content:   "content",
		Source:    models.SourceText,
		ValidAt:   time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC),
		CreatedAt: time.Date(2026, 10, 31, 9, 0, 1, 0, time.UTC),
	}
	if err := repoWith(t, exec2).Episodes().SaveBatch(t.Context(), []models.EpisodicNode{episode}); err != nil {
		t.Fatalf("SaveBatch with nil entity_edges: %v", err)
	}
	var episodeRow map[string]any
	for _, stmt := range exec2.writes() {
		if rows, ok := stmt.params["episodes"].([]any); ok {
			episodeRow = rows[0].(map[string]any)
		}
	}
	if episodeRow == nil {
		t.Fatal("episode write must have been dispatched")
	}
	if value, present := episodeRow["entity_edges"]; !present || value != nil {
		t.Fatalf("nil entity_edges must write an explicit null parameter, got present=%v value=%v", present, value)
	}
}
