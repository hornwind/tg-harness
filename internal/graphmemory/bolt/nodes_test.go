package bolt

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// recordedStatement is one statement observed at the session seam.
type recordedStatement struct {
	query  string
	params map[string]any
}

// nodeFake is a recording transport seam: every dispatch keeps its query text
// and parameters, and an optional responder scripts the rows a statement
// returns.
type nodeFake struct {
	mu       sync.Mutex
	recorded []recordedStatement
	respond  func(query string, params map[string]any) ([]map[string]any, error)
	inFlight atomic.Int32
	peak     atomic.Int32
}

func (f *nodeFake) newSession(context.Context) (sessionHandle, error) {
	return &nodeFakeSession{fake: f}, nil
}

func (f *nodeFake) beginTx(context.Context) (txHandle, error) {
	return &nodeFakeTx{fake: f}, nil
}

func (f *nodeFake) close(context.Context) error { return nil }

// record keeps one dispatch and answers it.
func (f *nodeFake) record(query string, params map[string]any) ([]map[string]any, error) {
	active := f.inFlight.Add(1)
	defer f.inFlight.Add(-1)
	for {
		peak := f.peak.Load()
		if active <= peak || f.peak.CompareAndSwap(peak, active) {
			break
		}
	}
	f.mu.Lock()
	f.recorded = append(f.recorded, recordedStatement{query: query, params: params})
	f.mu.Unlock()
	if f.respond == nil {
		return nil, nil
	}
	return f.respond(query, params)
}

// statements copies the recorded dispatches in order.
func (f *nodeFake) statements() []recordedStatement {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]recordedStatement(nil), f.recorded...)
}

// writes returns the recorded statements that write: every node save merges.
func (f *nodeFake) writes() []recordedStatement {
	var out []recordedStatement
	for _, statement := range f.statements() {
		if strings.Contains(statement.query, "MERGE") {
			out = append(out, statement)
		}
	}
	return out
}

// reset forgets the recorded dispatches.
func (f *nodeFake) reset() {
	f.mu.Lock()
	f.recorded = nil
	f.mu.Unlock()
}

// nodeFakeSession is one session over the recording seam.
type nodeFakeSession struct {
	fake   *nodeFake
	closed atomic.Bool
}

func (s *nodeFakeSession) runStatement(_ context.Context, query string, params map[string]any) ([]map[string]any, error) {
	if s.closed.Load() {
		return nil, errors.New("statement dispatched on a closed session")
	}
	return s.fake.record(query, params)
}

func (s *nodeFakeSession) close(context.Context) error {
	s.closed.Store(true)
	return nil
}

// nodeFakeTx is one transaction over the recording seam.
type nodeFakeTx struct {
	fake *nodeFake
}

func (t *nodeFakeTx) runStatement(_ context.Context, query string, params map[string]any) ([]map[string]any, error) {
	return t.fake.record(query, params)
}

func (t *nodeFakeTx) commit(context.Context) error   { return nil }
func (t *nodeFakeTx) rollback(context.Context) error { return nil }
func (t *nodeFakeTx) close(context.Context) error    { return nil }

// nodeHarness wires a store to the recording seam with readiness already
// satisfied.
type nodeHarness struct {
	store *Store
	fake  *nodeFake
}

func newNodeHarness(t *testing.T) *nodeHarness {
	t.Helper()
	root, err := newRoot(testConfig(), readyDialect())
	if err != nil {
		t.Fatalf("newRoot: %v", err)
	}
	fake := &nodeFake{}
	root.connect = func(context.Context, targetSpec) (driverHandle, error) { return fake, nil }
	t.Cleanup(func() { _ = root.Close() })
	// First use installs the schema through this seam; the scripted dialect
	// plans no statement, so the recording starts empty.
	if err := root.EnsureReady(context.Background()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	return &nodeHarness{store: NewStore(root), fake: fake}
}

// testVector builds a stored embedding of the configured width.
func testVector(dim int, first float32) []float32 {
	vec := make([]float32, dim)
	vec[0] = first
	return vec
}

// testTime is one fixed instant, so scripted rows and expectations agree.
func testTime() time.Time { return time.Unix(1700000000, 0).UTC() }

// entityRow scripts one entity node read row.
func entityRow(uuid, groupID string) map[string]any {
	return map[string]any{
		"uuid":       uuid,
		"name":       uuid,
		"group_id":   groupID,
		"created_at": utils.FormatPythonISO(testTime()),
		"summary":    "",
		"labels":     []any{string(kindEntityNode)},
		"attributes": map[string]any{},
	}
}

// episodeRow scripts one episodic node read row.
func episodeRow(uuid, groupID string) map[string]any {
	return map[string]any{
		"uuid":               uuid,
		"name":               uuid,
		"group_id":           groupID,
		"created_at":         utils.FormatPythonISO(testTime()),
		"source":             string(models.SourceMessage),
		"source_description": "",
		"content":            "",
		"valid_at":           utils.FormatPythonISO(testTime()),
		"entity_edges":       []any{},
	}
}

// communityRow scripts one community node read row.
func communityRow(uuid, groupID string) map[string]any {
	return map[string]any{
		"uuid":           uuid,
		"name":           uuid,
		"group_id":       groupID,
		"created_at":     utils.FormatPythonISO(testTime()),
		"name_embedding": nil,
		"summary":        "",
	}
}

// sagaRow scripts one saga node read row.
func sagaRow(uuid, groupID string) map[string]any {
	return map[string]any{
		"uuid":                             uuid,
		"name":                             uuid,
		"group_id":                         groupID,
		"created_at":                       utils.FormatPythonISO(testTime()),
		"summary":                          "",
		"first_episode_uuid":               "",
		"last_episode_uuid":                "",
		"last_summarized_at":               nil,
		"last_summarized_episode_valid_at": nil,
	}
}

// scriptedRow answers any typed read with one row of the kind the statement
// selects, so a read under test succeeds and its query text becomes assertable.
func scriptedRow(query string, params map[string]any) []map[string]any {
	uuid, _ := params["uuid"].(string)
	groupID, _ := params["group_id"].(string)
	if uuid == "" {
		uuid = fmt.Sprintf("%s-row", groupID)
	}
	switch {
	case strings.Contains(query, ":Episodic"):
		return []map[string]any{episodeRow(uuid, groupID)}
	case strings.Contains(query, ":Community"):
		return []map[string]any{communityRow(uuid, groupID)}
	case strings.Contains(query, ":Saga"):
		return []map[string]any{sagaRow(uuid, groupID)}
	default:
		return []map[string]any{entityRow(uuid, groupID)}
	}
}

// mustValidation fails the test unless err is a validation-kind rejection.
func mustValidation(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		t.Fatal("expected a validation rejection, got nil")
	}
	typed, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("error is not a typed graph error: %v", err)
	}
	if typed.Kind != grapherr.KindValidation {
		t.Fatalf("error kind = %d, want validation: %v", typed.Kind, err)
	}
}

// savedRow returns the single row map of a one-node save statement.
func savedRow(t *testing.T, statement recordedStatement) map[string]any {
	t.Helper()
	nodes, ok := statement.params["nodes"].([]any)
	if !ok || len(nodes) != 1 {
		t.Fatalf("save statement carries %T, want one node row: %v", statement.params["nodes"], statement.params)
	}
	row, ok := nodes[0].(map[string]any)
	if !ok {
		t.Fatalf("saved node row is %T, want a property map", nodes[0])
	}
	return row
}

func TestGroupPartitionBehavior(t *testing.T) {
	ctx := context.Background()

	t.Run("nil scope saves the reserved partition", func(t *testing.T) {
		h := newNodeHarness(t)
		node := models.EntityNode{
			UUID:          "n1",
			GroupID:       ResolvePartition(nil),
			Name:          "alpha",
			NameEmbedding: testVector(testConfig().VectorDimension, 0.5),
			CreatedAt:     testTime(),
		}
		if err := h.store.SaveEntityNode(ctx, node); err != nil {
			t.Fatalf("SaveEntityNode: %v", err)
		}
		write := h.fake.writes()
		if len(write) != 1 {
			t.Fatalf("recorded %d writes, want one", len(write))
		}
		if got := savedRow(t, write[0])["group_id"]; got != reservedPartition {
			t.Fatalf("persisted group_id = %v, want the reserved partition %q", got, reservedPartition)
		}
		// The merge pattern carries the complete identity, so a repeated UUID
		// in another partition is a different node.
		for _, fragment := range []string{"MERGE (n:Entity {uuid: node.uuid, group_id: node.group_id})"} {
			if !strings.Contains(write[0].query, fragment) {
				t.Fatalf("save statement lacks %q: %s", fragment, write[0].query)
			}
		}
	})

	t.Run("scan runs one statement per partition in input order", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = func(_ string, params map[string]any) ([]map[string]any, error) {
			groupID, _ := params["group_id"].(string)
			switch groupID {
			case "g1":
				return []map[string]any{entityRow("b", "g1"), entityRow("a", "g1")}, nil
			case "g2":
				return []map[string]any{entityRow("d", "g2"), entityRow("c", "g2")}, nil
			default:
				return nil, nil
			}
		}

		nodes, err := h.store.GetEntityNodesByGroups(ctx, []string{"g1", "g2"}, -1)
		if err != nil {
			t.Fatalf("GetEntityNodesByGroups: %v", err)
		}
		statements := h.fake.statements()
		if len(statements) != 2 {
			t.Fatalf("recorded %d statements, want one per partition: %v", len(statements), statements)
		}
		for i, want := range []string{"g1", "g2"} {
			if got := statements[i].params["group_id"]; got != want {
				t.Fatalf("statement %d partition param = %v, want %q (input order)", i, got, want)
			}
			for _, fragment := range []string{"MATCH (n:Entity", "group_id: $group_id", "ORDER BY n.uuid DESC"} {
				if !strings.Contains(statements[i].query, fragment) {
					t.Fatalf("statement %d lacks %q: %s", i, fragment, statements[i].query)
				}
			}
		}

		// Input order would be b, a, d, c; the merged result is UUID descending.
		if got := nodeUUIDs(nodes); !slices.Equal(got, []string{"d", "c", "b", "a"}) {
			t.Fatalf("merged UUIDs = %v, want descending d, c, b, a", got)
		}

		limited, err := h.store.GetEntityNodesByGroups(ctx, []string{"g1", "g2"}, 2)
		if err != nil {
			t.Fatalf("GetEntityNodesByGroups with a limit: %v", err)
		}
		if got := nodeUUIDs(limited); !slices.Equal(got, []string{"d", "c"}) {
			t.Fatalf("limited UUIDs = %v, want the two highest UUIDs", got)
		}

		none, err := h.store.GetEntityNodesByGroups(ctx, []string{"g1", "g2"}, 0)
		if err != nil {
			t.Fatalf("GetEntityNodesByGroups with a zero limit: %v", err)
		}
		if len(none) != 0 {
			t.Fatalf("zero limit returned %d rows, want none", len(none))
		}
	})
}

// nodeUUIDs projects the UUIDs of a node slice.
func nodeUUIDs(nodes []models.EntityNode) []string {
	out := make([]string, len(nodes))
	for i, node := range nodes {
		out[i] = node.UUID
	}
	return out
}

func TestTypedIdentityPredicates(t *testing.T) {
	ctx := context.Background()
	cases := []struct {
		name     string
		run      func(store *Store) error
		kindText string
	}{
		{
			name:     "entity by uuid",
			run:      func(s *Store) error { _, err := s.GetEntityNodeByUUID(ctx, "g1", "n1"); return err },
			kindText: "(n:Entity",
		},
		{
			name:     "entity by uuids",
			run:      func(s *Store) error { _, err := s.GetEntityNodeByUUIDs(ctx, "g1", []string{"n1"}); return err },
			kindText: "(n:Entity",
		},
		{
			name:     "entity scan by groups",
			run:      func(s *Store) error { _, err := s.GetEntityNodesByGroups(ctx, []string{"g1"}, -1); return err },
			kindText: "(n:Entity",
		},
		{
			name:     "entity by names",
			run:      func(s *Store) error { _, err := s.GetEntityNodesByNames(ctx, "g1", []string{"alpha"}); return err },
			kindText: "(n:Entity",
		},
		{
			name:     "saga by name",
			run:      func(s *Store) error { _, _, err := s.GetSagaByName(ctx, "g1", "chain"); return err },
			kindText: "(s:Saga",
		},
		{
			name:     "episode by uuid",
			run:      func(s *Store) error { _, err := s.GetEpisodeByUUID(ctx, "g1", "e1"); return err },
			kindText: "(e:Episodic",
		},
		{
			name:     "episode by uuids",
			run:      func(s *Store) error { _, err := s.GetEpisodeByUUIDs(ctx, "g1", []string{"e1"}); return err },
			kindText: "(e:Episodic",
		},
		{
			name:     "episode scan by groups",
			run:      func(s *Store) error { _, err := s.GetEpisodesByGroups(ctx, []string{"g1"}, -1); return err },
			kindText: "(e:Episodic",
		},
		{
			name:     "community by uuid",
			run:      func(s *Store) error { _, err := s.GetCommunityByUUID(ctx, "g1", "c1"); return err },
			kindText: "(c:Community",
		},
		{
			name:     "community by uuids",
			run:      func(s *Store) error { _, err := s.GetCommunityByUUIDs(ctx, "g1", []string{"c1"}); return err },
			kindText: "(c:Community",
		},
		{
			name:     "community scan by groups",
			run:      func(s *Store) error { _, err := s.GetCommunitiesByGroups(ctx, []string{"g1"}, -1); return err },
			kindText: "(c:Community",
		},
		{
			name:     "saga by uuid",
			run:      func(s *Store) error { _, err := s.GetSagaByUUID(ctx, "g1", "s1"); return err },
			kindText: "(s:Saga",
		},
		{
			name:     "saga by uuids",
			run:      func(s *Store) error { _, err := s.GetSagaByUUIDs(ctx, "g1", []string{"s1"}); return err },
			kindText: "(s:Saga",
		},
		{
			name:     "saga scan by groups",
			run:      func(s *Store) error { _, err := s.GetSagasByGroups(ctx, []string{"g1"}, -1); return err },
			kindText: "(s:Saga",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newNodeHarness(t)
			h.fake.respond = func(query string, params map[string]any) ([]map[string]any, error) {
				return scriptedRow(query, params), nil
			}
			if err := tc.run(h.store); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			statements := h.fake.statements()
			if len(statements) == 0 {
				t.Fatal("the read dispatched nothing")
			}
			for _, statement := range statements {
				// The positive control proves the matcher reads the real text.
				if !strings.Contains(statement.query, "MATCH") {
					t.Fatalf("positive control failed: the recorded text is not a read: %s", statement.query)
				}
				if !strings.Contains(statement.query, tc.kindText) {
					t.Fatalf("query lacks the kind label %q: %s", tc.kindText, statement.query)
				}
				if !strings.Contains(statement.query, "group_id") {
					t.Fatalf("query lacks the partition predicate: %s", statement.query)
				}
				if !strings.Contains(statement.query, "uuid") {
					t.Fatalf("query lacks the uuid predicate: %s", statement.query)
				}
			}
		})
	}
}

func TestBatchPrevalidationDispatchesNothing(t *testing.T) {
	ctx := context.Background()
	dim := testConfig().VectorDimension
	valid := func(uuid string) models.EntityNode {
		return models.EntityNode{
			UUID:          uuid,
			GroupID:       "g1",
			Name:          uuid,
			NameEmbedding: testVector(dim, 0.25),
			CreatedAt:     testTime(),
		}
	}
	cases := []struct {
		name string
		rows func() []models.EntityNode
	}{
		{
			name: "second row has a wrong-dimension embedding",
			rows: func() []models.EntityNode {
				bad := valid("n2")
				bad.NameEmbedding = []float32{1, 2, 3}
				return []models.EntityNode{valid("n1"), bad}
			},
		},
		{
			name: "second row has a heterogeneous attribute value",
			rows: func() []models.EntityNode {
				bad := valid("n2")
				bad.Attributes = models.Attributes{"nested": map[string]any{"a": 1}}
				return []models.EntityNode{valid("n1"), bad}
			},
		},
		{
			name: "second row fails only at canonical value conversion",
			rows: func() []models.EntityNode {
				bad := valid("n2")
				bad.Attributes = models.Attributes{"count": json.Number("1")}
				return []models.EntityNode{valid("n1"), bad}
			},
		},
		{
			name: "second row carries a label that names another kind",
			rows: func() []models.EntityNode {
				bad := valid("n2")
				bad.Labels = []string{string(kindEpisodicNode)}
				return []models.EntityNode{valid("n1"), bad}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newNodeHarness(t)
			err := h.store.SaveEntityNodeBatch(ctx, tc.rows())
			mustValidation(t, err)
			if got := h.fake.statements(); len(got) != 0 {
				t.Fatalf("rejection dispatched %d statements, want none: %v", len(got), got)
			}
		})
	}

	t.Run("empty batch is a no-op", func(t *testing.T) {
		h := newNodeHarness(t)
		if err := h.store.SaveEntityNodeBatch(ctx, nil); err != nil {
			t.Fatalf("SaveEntityNodeBatch on an empty batch: %v", err)
		}
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("empty batch dispatched %d statements", len(got))
		}
	})
}

func TestByUUIDsParamsVerbatim(t *testing.T) {
	ctx := context.Background()
	input := []string{"u2", "u1", "u2"}

	t.Run("entity", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = func(query string, params map[string]any) ([]map[string]any, error) {
			return scriptedRow(query, params), nil
		}
		if _, err := h.store.GetEntityNodeByUUIDs(ctx, "g1", input); err != nil {
			t.Fatalf("GetEntityNodeByUUIDs: %v", err)
		}
		statement := h.fake.statements()[0]
		got, ok := statement.params["uuids"].([]string)
		if !ok || !slices.Equal(got, input) {
			t.Fatalf("uuids param = %v, want the input verbatim %v", statement.params["uuids"], input)
		}
		if statement.params["group_id"] != "g1" {
			t.Fatalf("group_id param = %v, want g1", statement.params["group_id"])
		}
	})

	readers := []struct {
		name string
		call func(store *Store) error
	}{
		{name: "episode", call: func(s *Store) error { _, err := s.GetEpisodeByUUIDs(ctx, "g1", input); return err }},
		{name: "community", call: func(s *Store) error { _, err := s.GetCommunityByUUIDs(ctx, "g1", input); return err }},
		{name: "saga", call: func(s *Store) error { _, err := s.GetSagaByUUIDs(ctx, "g1", input); return err }},
	}
	for _, reader := range readers {
		t.Run(reader.name, func(t *testing.T) {
			h := newNodeHarness(t)
			h.fake.respond = func(query string, params map[string]any) ([]map[string]any, error) {
				return scriptedRow(query, params), nil
			}
			if err := reader.call(h.store); err != nil {
				t.Fatalf("%s by uuids: %v", reader.name, err)
			}
			statement := h.fake.statements()[0]
			got, ok := statement.params["uuids"].([]string)
			if !ok || !slices.Equal(got, input) {
				t.Fatalf("uuids param = %v, want the input verbatim %v", statement.params["uuids"], input)
			}
		})
	}
}

func TestCodecRoundTripThroughAdapter(t *testing.T) {
	ctx := context.Background()
	dim := testConfig().VectorDimension

	t.Run("narrow widths save in canonical form", func(t *testing.T) {
		h := newNodeHarness(t)
		node := models.EntityNode{
			UUID:          "n1",
			GroupID:       "g1",
			Name:          "alpha",
			NameEmbedding: testVector(dim, 0.5),
			CreatedAt:     testTime(),
			Attributes:    models.Attributes{"score": int32(7), "weight": float32(1.5), "tags": []string{"a"}},
		}
		if err := h.store.SaveEntityNode(ctx, node); err != nil {
			t.Fatalf("SaveEntityNode: %v", err)
		}
		row := savedRow(t, h.fake.writes()[0])
		if got, ok := row["score"].(int64); !ok || got != 7 {
			t.Fatalf("score param = %#v, want int64(7)", row["score"])
		}
		if got, ok := row["weight"].(float64); !ok || got != 1.5 {
			t.Fatalf("weight param = %#v, want float64(1.5)", row["weight"])
		}
		if got, ok := row["tags"].([]string); !ok || !slices.Equal(got, []string{"a"}) {
			t.Fatalf("tags param = %#v, want []string{a}", row["tags"])
		}
	})

	t.Run("decoded record hydrates typed attributes", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = func(query string, params map[string]any) ([]map[string]any, error) {
			row := scriptedRow(query, params)[0]
			row["attributes"] = map[string]any{"hits": []any{int64(9)}}
			return []map[string]any{row}, nil
		}
		node, err := h.store.GetEntityNodeByUUID(ctx, "g1", "n1")
		if err != nil {
			t.Fatalf("GetEntityNodeByUUID: %v", err)
		}
		got, ok := node.Attributes["hits"].([]int64)
		if !ok || !slices.Equal(got, []int64{9}) {
			t.Fatalf("hydrated hits = %#v, want []int64{9}", node.Attributes["hits"])
		}
	})
}

func TestEmbeddingPersistence(t *testing.T) {
	ctx := context.Background()
	dim := testConfig().VectorDimension

	t.Run("entity embedding persists as a plain float list", func(t *testing.T) {
		h := newNodeHarness(t)
		node := models.EntityNode{
			UUID:          "n1",
			GroupID:       "g1",
			Name:          "alpha",
			NameEmbedding: testVector(dim, 0.5),
			CreatedAt:     testTime(),
		}
		if err := h.store.SaveEntityNode(ctx, node); err != nil {
			t.Fatalf("SaveEntityNode: %v", err)
		}
		statement := h.fake.writes()[0]
		row := savedRow(t, statement)
		vec, ok := row["name_embedding"].([]float64)
		if !ok {
			t.Fatalf("name_embedding param is %T, want []float64", row["name_embedding"])
		}
		if len(vec) != dim || vec[0] != float64(node.NameEmbedding[0]) {
			t.Fatalf("name_embedding param = len %d first %v, want len %d first %v", len(vec), vec[0], dim, node.NameEmbedding[0])
		}
		// The positive control proves the text really is inspected.
		if !strings.Contains(statement.query, "MERGE") {
			t.Fatalf("positive control failed: %s is not a save statement", statement.query)
		}
		if strings.Contains(statement.query, "vecf32") {
			t.Fatalf("save statement wraps the embedding in a vector-index function this adapter never uses: %s", statement.query)
		}
	})

	t.Run("community embedding persists as a plain float list", func(t *testing.T) {
		h := newNodeHarness(t)
		node := models.CommunityNode{
			UUID:          "c1",
			GroupID:       "g1",
			Name:          "cluster",
			NameEmbedding: testVector(dim, 0.125),
			CreatedAt:     testTime(),
		}
		if err := h.store.SaveCommunity(ctx, node); err != nil {
			t.Fatalf("SaveCommunity: %v", err)
		}
		statement := h.fake.writes()[0]
		vec, ok := statement.params["name_embedding"].([]float64)
		if !ok || len(vec) != dim {
			t.Fatalf("name_embedding param = %T of len %d, want []float64 of len %d", statement.params["name_embedding"], len(vec), dim)
		}
		if !strings.Contains(statement.query, "MERGE") {
			t.Fatalf("positive control failed: %s is not a save statement", statement.query)
		}
		if strings.Contains(statement.query, "vecf32") {
			t.Fatalf("save statement wraps the embedding in a vector-index function this adapter never uses: %s", statement.query)
		}
	})

	rejections := []struct {
		name string
		vec  []float32
	}{
		{name: "wrong dimension", vec: []float32{1, 2, 3}},
		{name: "non-finite value", vec: testVector(dim, float32(math.NaN()))},
	}
	for _, tc := range rejections {
		t.Run(tc.name, func(t *testing.T) {
			h := newNodeHarness(t)
			node := models.EntityNode{UUID: "n1", GroupID: "g1", Name: "alpha", NameEmbedding: tc.vec, CreatedAt: testTime()}
			mustValidation(t, h.store.SaveEntityNode(ctx, node))
			if got := h.fake.statements(); len(got) != 0 {
				t.Fatalf("rejection dispatched %d statements, want none", len(got))
			}
		})
	}
}

func TestEntitySaveStagedDuplicates(t *testing.T) {
	ctx := context.Background()
	dim := testConfig().VectorDimension
	node := func(tags []string) models.EntityNode {
		return models.EntityNode{
			UUID:          "n1",
			GroupID:       "g1",
			Name:          "alpha",
			NameEmbedding: testVector(dim, 0.5),
			CreatedAt:     testTime(),
			Attributes:    models.Attributes{"tags": tags},
		}
	}

	t.Run("repeated identity merges in submission order", func(t *testing.T) {
		h := newNodeHarness(t)
		if err := h.store.SaveEntityNodeBatch(ctx, []models.EntityNode{node([]string{"a"}), node([]string{"b"})}); err != nil {
			t.Fatalf("SaveEntityNodeBatch: %v", err)
		}
		statements := h.fake.statements()
		writes := h.fake.writes()
		if len(writes) != 2 {
			t.Fatalf("recorded %d writes, want one per row", len(writes))
		}
		if reads := len(statements) - len(writes); reads != 1 {
			t.Fatalf("recorded %d identity reads, want one for the repeated identity", reads)
		}
		first, _ := savedRow(t, writes[0])["tags"].([]string)
		if !slices.Equal(first, []string{"a"}) {
			t.Fatalf("first write tags = %v, want [a]", first)
		}
		second, _ := savedRow(t, writes[1])["tags"].([]string)
		if !slices.Equal(second, []string{"a", "b"}) {
			t.Fatalf("second write tags = %v, want the staged union [a b]", second)
		}
	})

	t.Run("same uuid in another partition is another identity", func(t *testing.T) {
		h := newNodeHarness(t)
		other := node([]string{})
		other.GroupID = "g2"
		if err := h.store.SaveEntityNodeBatch(ctx, []models.EntityNode{node([]string{}), other}); err != nil {
			t.Fatalf("SaveEntityNodeBatch: %v", err)
		}
		writes := h.fake.writes()
		if len(writes) != 2 {
			t.Fatalf("recorded %d writes, want two", len(writes))
		}
		if reads := len(h.fake.statements()) - len(writes); reads != 2 {
			t.Fatalf("recorded %d identity reads, want one per partition", reads)
		}
	})
}

func TestGetSagaByNameAbsent(t *testing.T) {
	h := newNodeHarness(t)
	saga, found, err := h.store.GetSagaByName(context.Background(), "g1", "missing")
	if err != nil {
		t.Fatalf("GetSagaByName: %v", err)
	}
	if found {
		t.Fatal("a missing saga name reported found")
	}
	if saga != (models.SagaNode{}) {
		t.Fatalf("missing saga returned %+v, want the zero value", saga)
	}
}

func TestEntityNodesByNamesNormalization(t *testing.T) {
	ctx := context.Background()

	h := newNodeHarness(t)
	h.fake.respond = func(query string, params map[string]any) ([]map[string]any, error) {
		return scriptedRow(query, params), nil
	}
	if _, err := h.store.GetEntityNodesByNames(ctx, "g1", []string{"beta", "", "alpha", "beta"}); err != nil {
		t.Fatalf("GetEntityNodesByNames: %v", err)
	}
	statement := h.fake.statements()[0]
	names, ok := statement.params["names"].([]string)
	if !ok || !slices.Equal(names, []string{"alpha", "beta"}) {
		t.Fatalf("names param = %v, want deduplicated and sorted", statement.params["names"])
	}

	h.fake.reset()
	nodes, err := h.store.GetEntityNodesByNames(ctx, "g1", []string{"", ""})
	if err != nil {
		t.Fatalf("GetEntityNodesByNames on an empty name set: %v", err)
	}
	if nodes != nil {
		t.Fatalf("empty name set returned %v, want nil", nodes)
	}
	if got := h.fake.statements(); len(got) != 0 {
		t.Fatalf("empty name set dispatched %d statements", len(got))
	}
}
