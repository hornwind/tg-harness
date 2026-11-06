package bolt

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// graphState is a scripted graph behind the recording fake: it keeps node and
// relationship records keyed by complete identity and interprets the adapter's
// own statement shapes, so a save is observable as stored state and a later
// read sees what the adapter itself wrote. Statements it does not recognize
// answer with no rows.
type graphState struct {
	mu    sync.Mutex
	nodes map[nodeKey]map[string]any
	rels  map[relKey]map[string]any
	// hold runs inside every interpreted statement before it answers. The
	// concurrency tests use it as a rendezvous at the statement boundary.
	hold func()
}

func newGraphState() *graphState {
	return &graphState{nodes: map[nodeKey]map[string]any{}, rels: map[relKey]map[string]any{}}
}

// addNode seeds one node fixture by its complete identity. Endpoint existence
// is a property of the graph, not of the write path under test, so a test may
// place a node directly; stored relationships always come from the adapter's
// own save.
func (g *graphState) addNode(key nodeKey) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.nodes[key] = map[string]any{
		"uuid":       key.uuid,
		"group_id":   key.groupID,
		"name":       key.uuid,
		"created_at": utils.FormatPythonISO(testTime()),
	}
}

// nodeProps copies the stored properties of one node identity.
func (g *graphState) nodeProps(key nodeKey) (map[string]any, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	props, ok := g.nodes[key]
	if !ok {
		return nil, false
	}
	return cloneProps(props), true
}

// relProps copies the stored properties of one relationship identity.
func (g *graphState) relProps(key relKey) (map[string]any, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	props, ok := g.rels[key]
	if !ok {
		return nil, false
	}
	return cloneProps(props), true
}

// respond answers one statement from the state.
func (g *graphState) respond(query string, params map[string]any) ([]map[string]any, error) {
	if g.hold != nil {
		g.hold()
	}
	switch {
	case strings.Contains(query, "UNWIND $nodes"):
		return g.storeBatch(kindEntityNode, params, "nodes"), nil
	case strings.Contains(query, "UNWIND $episodes"):
		return g.storeBatch(kindEpisodicNode, params, "episodes"), nil
	case strings.Contains(query, "UNWIND $entity_edges"):
		return g.storeRelBatch(relRelatesTo, params, "entity_edges"), nil
	case strings.Contains(query, "UNWIND $episodic_edges"):
		return g.storeRelBatch(relMentions, params, "episodic_edges"), nil
	case strings.Contains(query, "[e:HAS_MEMBER") && strings.Contains(query, "MERGE"):
		return nil, g.storeFlat(relHasMember, params, "community_uuid", "entity_uuid")
	case strings.Contains(query, "[e:HAS_EPISODE") && strings.Contains(query, "MERGE"):
		return nil, g.storeFlat(relHasEpisode, params, "saga_uuid", "episode_uuid")
	case strings.Contains(query, "[e:NEXT_EPISODE") && strings.Contains(query, "MERGE"):
		return nil, g.storeFlat(relNextEpisode, params, "source_episode_uuid", "target_episode_uuid")
	case strings.Contains(query, "endNode(e).uuid AS target_node_uuid") && !strings.Contains(query, "properties(e)"):
		return g.readStoredPair(query, params), nil
	case strings.Contains(query, "RETURN n.uuid AS uuid"):
		return g.readNodeExistence(query, params), nil
	case strings.Contains(query, "properties(e) AS attributes"):
		return g.readRels(relRelatesTo, params), nil
	case strings.Contains(query, "e.entity_edges AS entity_edges"):
		return g.readNodes(kindEpisodicNode, params, episodeReadRow), nil
	case strings.Contains(query, "properties(n) AS attributes"):
		return g.readNodes(kindFromQuery(query), params, nodeReadRow), nil
	default:
		return nil, nil
	}
}

func (g *graphState) storeBatch(kind nodeKind, params map[string]any, key string) []map[string]any {
	rows, _ := params[key].([]any)
	g.mu.Lock()
	defer g.mu.Unlock()
	out := make([]map[string]any, 0, len(rows))
	for _, raw := range rows {
		row, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		props := cloneProps(row)
		g.nodes[nodeKey{kind: kind, groupID: rowString(props, "group_id"), uuid: rowString(props, "uuid")}] = props
		out = append(out, map[string]any{"uuid": props["uuid"]})
	}
	return out
}

func (g *graphState) storeRelBatch(kind relKind, params map[string]any, key string) []map[string]any {
	rows, _ := params[key].([]any)
	g.mu.Lock()
	defer g.mu.Unlock()
	out := make([]map[string]any, 0, len(rows))
	for _, raw := range rows {
		row, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		props := cloneProps(row)
		g.rels[relKey{kind: kind, groupID: rowString(props, "group_id"), uuid: rowString(props, "uuid")}] = props
		out = append(out, map[string]any{"uuid": props["uuid"]})
	}
	return out
}

func (g *graphState) storeFlat(kind relKind, params map[string]any, sourceKey, targetKey string) error {
	props := map[string]any{
		"uuid":             params["uuid"],
		"group_id":         params["group_id"],
		"source_node_uuid": params[sourceKey],
		"target_node_uuid": params[targetKey],
		"created_at":       params["created_at"],
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.rels[relKey{kind: kind, groupID: rowString(props, "group_id"), uuid: rowString(props, "uuid")}] = props
	return nil
}

func (g *graphState) readStoredPair(query string, params map[string]any) []map[string]any {
	kind, ok := relKindFromQuery(query)
	if !ok {
		return nil
	}
	key := relKey{kind: kind, groupID: rowString(params, "group_id"), uuid: rowString(params, "uuid")}
	g.mu.Lock()
	defer g.mu.Unlock()
	props, present := g.rels[key]
	if !present {
		return nil
	}
	return []map[string]any{{
		"source_node_uuid": props["source_node_uuid"],
		"target_node_uuid": props["target_node_uuid"],
	}}
}

func (g *graphState) readNodeExistence(query string, params map[string]any) []map[string]any {
	kind := kindFromQuery(query)
	key := nodeKey{kind: kind, groupID: rowString(params, "group_id"), uuid: rowString(params, "uuid")}
	g.mu.Lock()
	defer g.mu.Unlock()
	props, present := g.nodes[key]
	if !present {
		return nil
	}
	return []map[string]any{{"uuid": props["uuid"]}}
}

func (g *graphState) readRels(kind relKind, params map[string]any) []map[string]any {
	wanted := uuidFilter(params)
	g.mu.Lock()
	defer g.mu.Unlock()
	var out []map[string]any
	for key, props := range g.rels {
		if key.kind != kind || key.groupID != rowString(params, "group_id") || !wanted(key.uuid) {
			continue
		}
		out = append(out, relReadRow(props))
	}
	return out
}

func (g *graphState) readNodes(kind nodeKind, params map[string]any, project func(map[string]any) map[string]any) []map[string]any {
	wanted := uuidFilter(params)
	g.mu.Lock()
	defer g.mu.Unlock()
	var out []map[string]any
	for key, props := range g.nodes {
		if key.kind != kind || key.groupID != rowString(params, "group_id") || !wanted(key.uuid) {
			continue
		}
		out = append(out, project(props))
	}
	return out
}

// uuidFilter builds the UUID predicate of one read: a single uuid parameter, a
// UUID list, or no constraint when the statement carries neither.
func uuidFilter(params map[string]any) func(string) bool {
	if single, ok := params["uuid"].(string); ok {
		return func(uuid string) bool { return uuid == single }
	}
	if list, ok := params["uuids"].([]string); ok {
		return func(uuid string) bool { return slices.Contains(list, uuid) }
	}
	return func(string) bool { return true }
}

// nodeReadRow projects one stored node the way the adapter's read statements do:
// the flattened property map travels as the attributes column and the record
// decoding subtracts the base keys itself.
func nodeReadRow(props map[string]any) map[string]any {
	return map[string]any{
		"uuid":       props["uuid"],
		"name":       props["name"],
		"group_id":   props["group_id"],
		"created_at": props["created_at"],
		"summary":    props["summary"],
		"labels":     []any{string(kindEntityNode)},
		"attributes": props,
	}
}

// episodeReadRow projects one stored episodic node the way the adapter's
// episode read statements do.
func episodeReadRow(props map[string]any) map[string]any {
	return map[string]any{
		"uuid":               props["uuid"],
		"name":               props["name"],
		"group_id":           props["group_id"],
		"created_at":         props["created_at"],
		"source":             props["source"],
		"source_description": props["source_description"],
		"content":            props["content"],
		"valid_at":           props["valid_at"],
		"entity_edges":       anyList(props["entity_edges"]),
	}
}

// relReadRow is the relationship counterpart of nodeReadRow.
func relReadRow(props map[string]any) map[string]any {
	return map[string]any{
		"uuid":             props["uuid"],
		"source_node_uuid": props["source_node_uuid"],
		"target_node_uuid": props["target_node_uuid"],
		"group_id":         props["group_id"],
		"created_at":       props["created_at"],
		"name":             props["name"],
		"fact":             props["fact"],
		"episodes":         anyList(props["episodes"]),
		"expired_at":       props["expired_at"],
		"valid_at":         props["valid_at"],
		"invalid_at":       props["invalid_at"],
		"reference_time":   props["reference_time"],
		"attributes":       props,
	}
}

// anyList renders a stored list as the shape a driver hands back: a list of
// untyped elements.
func anyList(value any) any {
	values, ok := value.([]string)
	if !ok {
		return value
	}
	out := make([]any, len(values))
	for i, item := range values {
		out[i] = item
	}
	return out
}

// kindFromQuery finds the node kind a statement selects.
func kindFromQuery(query string) nodeKind {
	for kind := range qNodeExistsByKind {
		if strings.Contains(query, ":"+string(kind)) {
			return kind
		}
	}
	return ""
}

// relKindFromQuery finds the relationship type a statement selects.
func relKindFromQuery(query string) (relKind, bool) {
	for kind := range qStoredPairByKind {
		if strings.Contains(query, ":"+string(kind)) {
			return kind, true
		}
	}
	return "", false
}

// cloneProps copies one property map so a stored record never aliases the
// caller's row.
func cloneProps(props map[string]any) map[string]any {
	out := make(map[string]any, len(props))
	for key, value := range props {
		out[key] = value
	}
	return out
}

// mustValidationNaming asserts a validation rejection whose message names every
// given fragment, so a test proves the rejection is actionable rather than only
// present.
func mustValidationNaming(t *testing.T, err error, fragments ...string) {
	t.Helper()
	mustValidation(t, err)
	for _, fragment := range fragments {
		if !strings.Contains(err.Error(), fragment) {
			t.Fatalf("rejection message lacks %q: %v", fragment, err)
		}
	}
}

// entityEdgeBuilder builds one entity edge of the test partition.
func entityEdgeBuilder(uuid, source, target string) models.EntityEdge {
	return models.EntityEdge{
		UUID:           uuid,
		GroupID:        "g1",
		SourceNodeUUID: source,
		TargetNodeUUID: target,
		Name:           uuid,
		Fact:           uuid,
		FactEmbedding:  testVector(testConfig().VectorDimension, 0.5),
		CreatedAt:      testTime(),
	}
}

func TestEndpointRejectionTable(t *testing.T) {
	ctx := context.Background()

	t.Run("dangling source endpoint", func(t *testing.T) {
		state := newGraphState()
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "t1"})
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{entityEdgeBuilder("r1", "s1", "t1")})
		mustValidationNaming(t, err, "save-entity-edges", "r1", "source", "Entity", "s1")
		if writes := h.fake.writes(); len(writes) != 0 {
			t.Fatalf("rejection dispatched %d writes, want none", len(writes))
		}
	})

	t.Run("dangling target endpoint", func(t *testing.T) {
		state := newGraphState()
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "s1"})
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{entityEdgeBuilder("r1", "s1", "t1")})
		mustValidationNaming(t, err, "save-entity-edges", "r1", "target", "Entity", "t1")
		if writes := h.fake.writes(); len(writes) != 0 {
			t.Fatalf("rejection dispatched %d writes, want none", len(writes))
		}
	})

	t.Run("cross-group endpoint", func(t *testing.T) {
		// The source node exists, but under another group partition: the typed
		// lookup misses and the endpoint is rejected as dangling. An existence
		// check by UUID alone would have accepted it.
		state := newGraphState()
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g2", uuid: "s1"})
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "t1"})
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{entityEdgeBuilder("r1", "s1", "t1")})
		mustValidationNaming(t, err, "save-entity-edges", "r1", "source", "Entity", "s1", `"g1"`)
		if writes := h.fake.writes(); len(writes) != 0 {
			t.Fatalf("rejection dispatched %d writes, want none", len(writes))
		}
	})

	t.Run("cross-kind endpoint", func(t *testing.T) {
		// A node of the required UUID under another kind is another node, so a
		// typed lookup misses it.
		state := newGraphState()
		state.addNode(nodeKey{kind: kindEpisodicNode, groupID: "g1", uuid: "s1"})
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "t1"})
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{entityEdgeBuilder("r1", "s1", "t1")})
		mustValidationNaming(t, err, "r1", "source", "Entity", "s1")
		if writes := h.fake.writes(); len(writes) != 0 {
			t.Fatalf("rejection dispatched %d writes, want none", len(writes))
		}
	})

	t.Run("moved endpoint versus stored state", func(t *testing.T) {
		state := newGraphState()
		for _, uuid := range []string{"s1", "s2", "t1"} {
			state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: uuid})
		}
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		// The stored relationship exists only because this adapter wrote it.
		if err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{entityEdgeBuilder("r1", "s1", "t1")}); err != nil {
			t.Fatalf("seeding the stored edge: %v", err)
		}
		if _, ok := state.relProps(relKey{kind: relRelatesTo, groupID: "g1", uuid: "r1"}); !ok {
			t.Fatal("the seeding save stored no relationship")
		}
		h.fake.reset()

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{entityEdgeBuilder("r1", "s2", "t1")})
		mustValidationNaming(t, err, "save-entity-edges", "r1", "s1", "s2", "t1")
		if writes := h.fake.writes(); len(writes) != 0 {
			t.Fatalf("rejection dispatched %d writes, want none", len(writes))
		}
		if reads := len(h.fake.statements()); reads == 0 {
			t.Fatal("the stored-state check dispatched no read, so it cannot have found the stored edge")
		}
	})

	t.Run("in-batch conflicting duplicates", func(t *testing.T) {
		state := newGraphState()
		for _, uuid := range []string{"s1", "t1", "t2"} {
			state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: uuid})
		}
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{
			entityEdgeBuilder("r1", "s1", "t1"),
			entityEdgeBuilder("r1", "s1", "t2"),
		})
		mustValidationNaming(t, err, "r1", "s1", "t1", "t2")
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("the pure in-batch conflict dispatched %d statements, want none: %v", len(got), got)
		}
	})

	t.Run("same-endpoint duplicates merge", func(t *testing.T) {
		state := newGraphState()
		for _, uuid := range []string{"s1", "t1"} {
			state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: uuid})
		}
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		first := entityEdgeBuilder("r1", "s1", "t1")
		first.Attributes = models.Attributes{"tags": []string{"a"}}
		second := entityEdgeBuilder("r1", "s1", "t1")
		second.Attributes = models.Attributes{"tags": []string{"b"}}
		if err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{first, second}); err != nil {
			t.Fatalf("SaveEntityEdgeBatch: %v", err)
		}
		writes := h.fake.writes()
		if len(writes) != 1 {
			t.Fatalf("recorded %d writes, want the batch as one statement", len(writes))
		}
		rows, ok := writes[0].params["entity_edges"].([]any)
		if !ok || len(rows) != 2 {
			t.Fatalf("write carries %T, want two rows", writes[0].params["entity_edges"])
		}
		secondRow, ok := rows[1].(map[string]any)
		if !ok {
			t.Fatalf("second row is %T, want a property map", rows[1])
		}
		tags, ok := secondRow["tags"].([]string)
		if !ok || !slices.Equal(tags, []string{"a", "b"}) {
			t.Fatalf("second row tags = %#v, want the staged union [a b]", secondRow["tags"])
		}
		stored, present := state.relProps(relKey{kind: relRelatesTo, groupID: "g1", uuid: "r1"})
		if !present {
			t.Fatal("the successful save stored no relationship")
		}
		if storedTags, ok := stored["tags"].([]string); !ok || !slices.Equal(storedTags, []string{"a", "b"}) {
			t.Fatalf("persisted tags = %#v, want the staged union [a b]", stored["tags"])
		}
	})
}

func TestEntityEdgeSaveRow(t *testing.T) {
	ctx := context.Background()
	state := newGraphState()
	for _, uuid := range []string{"s1", "t1"} {
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: uuid})
	}
	h := newNodeHarness(t)
	h.fake.respond = state.respond

	reference := testTime().Add(time.Hour)
	edge := entityEdgeBuilder("r1", "s1", "t1")
	edge.ReferenceTime = &reference
	edge.Episodes = []string{"e1"}
	if err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{edge}); err != nil {
		t.Fatalf("SaveEntityEdgeBatch: %v", err)
	}
	writes := h.fake.writes()
	if len(writes) != 1 {
		t.Fatalf("recorded %d writes, want one UNWIND statement", len(writes))
	}
	for _, fragment := range []string{
		"UNWIND $entity_edges AS edge",
		"MERGE (source)-[r:RELATES_TO {uuid: edge.uuid, group_id: edge.group_id}]->(target)",
		"group_id: edge.group_id",
	} {
		if !strings.Contains(writes[0].query, fragment) {
			t.Fatalf("save statement lacks %q: %s", fragment, writes[0].query)
		}
	}
	rows, _ := writes[0].params["entity_edges"].([]any)
	row, ok := rows[0].(map[string]any)
	if !ok {
		t.Fatalf("row is %T, want a property map", rows[0])
	}
	vec, ok := row["fact_embedding"].([]float64)
	if !ok || len(vec) != testConfig().VectorDimension {
		t.Fatalf("fact_embedding param = %T of len %d, want a plain float list", row["fact_embedding"], len(vec))
	}
	if got := row["reference_time"]; got != utils.FormatPythonISO(reference) {
		t.Fatalf("reference_time param = %v, want the ISO string", got)
	}
	if strings.Contains(writes[0].query, "vecf32") {
		t.Fatalf("save statement wraps the embedding in a vector-index function this adapter never uses: %s", writes[0].query)
	}

	// An unset reference time still writes the key, as null, so the property is
	// removed instead of left stale.
	h.fake.reset()
	plain := entityEdgeBuilder("r2", "s1", "t1")
	if err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{plain}); err != nil {
		t.Fatalf("SaveEntityEdgeBatch: %v", err)
	}
	plainRows, _ := h.fake.writes()[0].params["entity_edges"].([]any)
	plainRow, ok := plainRows[0].(map[string]any)
	if !ok {
		t.Fatalf("row is %T, want a property map", plainRows[0])
	}
	if value, present := plainRow["reference_time"]; !present || value != nil {
		t.Fatalf("reference_time key = %v (present %t), want a present null", value, present)
	}
}

func TestEntityEdgeBatchPrevalidation(t *testing.T) {
	ctx := context.Background()
	valid := func(uuid string) models.EntityEdge {
		return entityEdgeBuilder(uuid, "s1", "t1")
	}
	cases := []struct {
		name string
		rows func() []models.EntityEdge
	}{
		{
			name: "second row has a wrong-dimension embedding",
			rows: func() []models.EntityEdge {
				bad := valid("r2")
				bad.FactEmbedding = []float32{1, 2, 3}
				return []models.EntityEdge{valid("r1"), bad}
			},
		},
		{
			name: "second row has a non-finite embedding",
			rows: func() []models.EntityEdge {
				bad := valid("r2")
				bad.FactEmbedding = testVector(testConfig().VectorDimension, float32(math.Inf(1)))
				return []models.EntityEdge{valid("r1"), bad}
			},
		},
		{
			name: "second row has an empty episode attribution uuid",
			rows: func() []models.EntityEdge {
				bad := valid("r2")
				bad.Episodes = []string{"e1", ""}
				return []models.EntityEdge{valid("r1"), bad}
			},
		},
		{
			name: "second row has a heterogeneous attribute value",
			rows: func() []models.EntityEdge {
				bad := valid("r2")
				bad.Attributes = models.Attributes{"nested": map[string]any{"a": 1}}
				return []models.EntityEdge{valid("r1"), bad}
			},
		},
		{
			name: "second row has an empty uuid",
			rows: func() []models.EntityEdge {
				bad := valid("")
				return []models.EntityEdge{valid("r1"), bad}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			state := newGraphState()
			for _, uuid := range []string{"s1", "t1"} {
				state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: uuid})
			}
			h := newNodeHarness(t)
			h.fake.respond = state.respond
			mustValidation(t, h.store.SaveEntityEdgeBatch(ctx, tc.rows()))
			if got := h.fake.statements(); len(got) != 0 {
				t.Fatalf("rejection dispatched %d statements, want none: %v", len(got), got)
			}
		})
	}

	t.Run("empty batch is a no-op", func(t *testing.T) {
		h := newNodeHarness(t)
		if err := h.store.SaveEntityEdgeBatch(ctx, nil); err != nil {
			t.Fatalf("SaveEntityEdgeBatch on an empty batch: %v", err)
		}
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("empty batch dispatched %d statements", len(got))
		}
	})
}

func TestBaseEdgeSaves(t *testing.T) {
	ctx := context.Background()

	t.Run("mentions writes one unwind with base fields only", func(t *testing.T) {
		state := newGraphState()
		state.addNode(nodeKey{kind: kindEpisodicNode, groupID: "g1", uuid: "e1"})
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "t1"})
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		edge := models.MentionsEdge{UUID: "m1", GroupID: "g1", SourceNodeUUID: "e1", TargetNodeUUID: "t1", CreatedAt: testTime()}
		if err := h.store.SaveMentionsBatch(ctx, []models.MentionsEdge{edge}); err != nil {
			t.Fatalf("SaveMentionsBatch: %v", err)
		}
		writes := h.fake.writes()
		if len(writes) != 1 {
			t.Fatalf("recorded %d writes, want one UNWIND statement", len(writes))
		}
		for _, fragment := range []string{
			"UNWIND $episodic_edges AS edge",
			"MATCH (episode:Episodic {uuid: edge.source_node_uuid, group_id: edge.group_id})",
			"MERGE (episode)-[e:MENTIONS {uuid: edge.uuid, group_id: edge.group_id}]->(node)",
		} {
			if !strings.Contains(writes[0].query, fragment) {
				t.Fatalf("save statement lacks %q: %s", fragment, writes[0].query)
			}
		}
		rows, _ := writes[0].params["episodic_edges"].([]any)
		row, _ := rows[0].(map[string]any)
		for _, key := range []string{"uuid", "group_id", "source_node_uuid", "target_node_uuid", "created_at"} {
			if _, present := row[key]; !present {
				t.Fatalf("mentions row lacks the base field %q: %v", key, row)
			}
		}
		if _, present := row["tags"]; present {
			t.Fatalf("mentions row carries a custom attribute: %v", row)
		}
	})

	t.Run("mentions rejects an endpoint of the wrong kind", func(t *testing.T) {
		state := newGraphState()
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "e1"})
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "t1"})
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		edge := models.MentionsEdge{UUID: "m1", GroupID: "g1", SourceNodeUUID: "e1", TargetNodeUUID: "t1", CreatedAt: testTime()}
		err := h.store.SaveMentionsBatch(ctx, []models.MentionsEdge{edge})
		mustValidationNaming(t, err, "m1", "source", "Episodic", "e1")
		if writes := h.fake.writes(); len(writes) != 0 {
			t.Fatalf("rejection dispatched %d writes, want none", len(writes))
		}
	})

	wholeKinds := []struct {
		name     string
		source   nodeKind
		target   nodeKind
		fragment string
		params   []string
		save     func(*Store, context.Context, string, string) error
	}{
		{
			name:     "membership",
			source:   kindCommunityNode,
			target:   kindEntityNode,
			fragment: `SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}`,
			params:   []string{"community_uuid", "entity_uuid"},
			save: func(s *Store, ctx context.Context, source, target string) error {
				return s.SaveMembershipBatch(ctx, []models.CommunityMembershipEdge{
					{UUID: "w1", GroupID: "g1", SourceNodeUUID: source, TargetNodeUUID: target, CreatedAt: testTime()},
					{UUID: "w2", GroupID: "g1", SourceNodeUUID: source, TargetNodeUUID: target, CreatedAt: testTime()},
				})
			},
		},
		{
			name:     "has-episode",
			source:   kindSagaNode,
			target:   kindEpisodicNode,
			fragment: `SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}`,
			params:   []string{"saga_uuid", "episode_uuid"},
			save: func(s *Store, ctx context.Context, source, target string) error {
				return s.SaveHasEpisodeBatch(ctx, []models.HasEpisodeEdge{
					{UUID: "h1", GroupID: "g1", SourceNodeUUID: source, TargetNodeUUID: target, CreatedAt: testTime()},
					{UUID: "h2", GroupID: "g1", SourceNodeUUID: source, TargetNodeUUID: target, CreatedAt: testTime()},
				})
			},
		},
		{
			name:     "next-episode",
			source:   kindEpisodicNode,
			target:   kindEpisodicNode,
			fragment: `SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}`,
			params:   []string{"source_episode_uuid", "target_episode_uuid"},
			save: func(s *Store, ctx context.Context, source, target string) error {
				return s.SaveNextEpisodeBatch(ctx, []models.NextEpisodeEdge{
					{UUID: "x1", GroupID: "g1", SourceNodeUUID: source, TargetNodeUUID: target, CreatedAt: testTime()},
					{UUID: "x2", GroupID: "g1", SourceNodeUUID: source, TargetNodeUUID: target, CreatedAt: testTime()},
				})
			},
		},
	}
	for _, tc := range wholeKinds {
		t.Run(tc.name+" writes one statement per edge with base fields only", func(t *testing.T) {
			state := newGraphState()
			state.addNode(nodeKey{kind: tc.source, groupID: "g1", uuid: "s1"})
			state.addNode(nodeKey{kind: tc.target, groupID: "g1", uuid: "t1"})
			h := newNodeHarness(t)
			h.fake.respond = state.respond

			if err := tc.save(h.store, ctx, "s1", "t1"); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			writes := h.fake.writes()
			if len(writes) != 2 {
				t.Fatalf("recorded %d writes, want one per edge", len(writes))
			}
			for _, write := range writes {
				// The positive control proves the text really is inspected.
				if !strings.Contains(write.query, "MERGE") {
					t.Fatalf("positive control failed: %s is not a save statement", write.query)
				}
				if !strings.Contains(write.query, tc.fragment) {
					t.Fatalf("save statement lacks the base-field write %q: %s", tc.fragment, write.query)
				}
				if !strings.Contains(write.query, "group_id: $group_id") {
					t.Fatalf("save statement lacks the partition predicate: %s", write.query)
				}
				for _, key := range tc.params {
					if write.params[key] != "s1" && write.params[key] != "t1" {
						t.Fatalf("param %q = %v, want the endpoint UUID", key, write.params[key])
					}
				}
			}
		})
	}
}

func TestEntityEdgeReads(t *testing.T) {
	ctx := context.Background()

	t.Run("by uuid missing is a not-found query error", func(t *testing.T) {
		h := newNodeHarness(t)
		_, err := h.store.GetEntityEdgeByUUID(ctx, "g1", "missing")
		if err == nil {
			t.Fatal("a missing relationship returned no error")
		}
		if !errors.Is(err, grapherr.ErrNotFound) {
			t.Fatalf("error does not wrap the not-found cause: %v", err)
		}
		statement := h.fake.statements()[0]
		for _, fragment := range []string{"MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid, group_id: $group_id}]->(m:Entity)", "properties(e) AS attributes"} {
			if !strings.Contains(statement.query, fragment) {
				t.Fatalf("read statement lacks %q: %s", fragment, statement.query)
			}
		}
	})

	t.Run("by uuids passes the list verbatim", func(t *testing.T) {
		h := newNodeHarness(t)
		input := []string{"r2", "r1", "r2"}
		if _, err := h.store.GetEntityEdgeByUUIDs(ctx, "g1", input); err != nil {
			t.Fatalf("GetEntityEdgeByUUIDs: %v", err)
		}
		statement := h.fake.statements()[0]
		got, ok := statement.params["uuids"].([]string)
		if !ok || !slices.Equal(got, input) {
			t.Fatalf("uuids param = %v, want the input verbatim %v", statement.params["uuids"], input)
		}
	})

	t.Run("group scan sorts, limits and runs per partition", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = func(_ string, params map[string]any) ([]map[string]any, error) {
			switch params["group_id"] {
			case "g1":
				return []map[string]any{relReadRow(map[string]any{"uuid": "b", "group_id": "g1"})}, nil
			case "g2":
				return []map[string]any{relReadRow(map[string]any{"uuid": "d", "group_id": "g2"})}, nil
			default:
				return nil, nil
			}
		}
		edges, err := h.store.GetEntityEdgesByGroups(ctx, []string{"g1", "g2"}, -1)
		if err != nil {
			t.Fatalf("GetEntityEdgesByGroups: %v", err)
		}
		if len(edges) != 2 || edges[0].UUID != "d" || edges[1].UUID != "b" {
			t.Fatalf("merged UUIDs = %v, want descending d, b", edgeUUIDsOf(edges))
		}
		statements := h.fake.statements()
		if len(statements) != 2 {
			t.Fatalf("recorded %d statements, want one per partition", len(statements))
		}
		for i, want := range []string{"g1", "g2"} {
			if got := statements[i].params["group_id"]; got != want {
				t.Fatalf("statement %d partition = %v, want %q", i, got, want)
			}
			if !strings.Contains(statements[i].query, "ORDER BY e.uuid DESC") {
				t.Fatalf("statement %d lacks the descending order: %s", i, statements[i].query)
			}
		}

		limited, err := h.store.GetEntityEdgesByGroups(ctx, []string{"g1", "g2"}, 1)
		if err != nil {
			t.Fatalf("GetEntityEdgesByGroups with a limit: %v", err)
		}
		if got := edgeUUIDsOf(limited); !slices.Equal(got, []string{"d"}) {
			t.Fatalf("limited UUIDs = %v, want the highest UUID", got)
		}
		none, err := h.store.GetEntityEdgesByGroups(ctx, []string{"g1", "g2"}, 0)
		if err != nil {
			t.Fatalf("GetEntityEdgesByGroups with a zero limit: %v", err)
		}
		if len(none) != 0 {
			t.Fatalf("zero limit returned %d edges, want none", len(none))
		}
	})

	t.Run("group scan empty result is a query error", func(t *testing.T) {
		h := newNodeHarness(t)
		_, err := h.store.GetEntityEdgesByGroups(ctx, []string{"g1"}, -1)
		if err == nil {
			t.Fatal("an empty group scan returned no error")
		}
		typed, ok := errors.AsType[*grapherr.Error](err)
		if !ok || typed.Kind != grapherr.KindQuery {
			t.Fatalf("empty group scan error kind = %v, want query: %v", typed, err)
		}
		if !strings.Contains(err.Error(), "g1") {
			t.Fatalf("error does not name the partition: %v", err)
		}
	})

	t.Run("mentions raises on an empty input and an empty result", func(t *testing.T) {
		h := newNodeHarness(t)
		if _, err := h.store.GetMentionsByUUIDs(ctx, "g1", nil); err == nil {
			t.Fatal("an empty mentions input returned no error")
		}
		h.fake.reset()
		if _, err := h.store.GetMentionsByUUIDs(ctx, "g1", []string{"m1"}); err == nil {
			t.Fatal("an empty mentions result returned no error")
		}
		if got := h.fake.writes(); len(got) != 0 {
			t.Fatalf("a read dispatched %d writes", len(got))
		}
	})

	t.Run("mentions by uuids returns rows", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = func(_ string, params map[string]any) ([]map[string]any, error) {
			uuids, _ := params["uuids"].([]string)
			rows := make([]map[string]any, len(uuids))
			for i, uuid := range uuids {
				rows[i] = map[string]any{
					"uuid":             uuid,
					"group_id":         "g1",
					"source_node_uuid": "e1",
					"target_node_uuid": "n1",
					"created_at":       utils.FormatPythonISO(testTime()),
				}
			}
			return rows, nil
		}
		edges, err := h.store.GetMentionsByUUIDs(ctx, "g1", []string{"m1", "m2"})
		if err != nil {
			t.Fatalf("GetMentionsByUUIDs: %v", err)
		}
		if len(edges) != 2 {
			t.Fatalf("returned %d mentions, want two", len(edges))
		}
		statement := h.fake.statements()[0]
		for _, fragment := range []string{"MATCH (n:Episodic)-[e:MENTIONS {group_id: $group_id}]->(m:Entity)", "WHERE e.uuid IN $uuids"} {
			if !strings.Contains(statement.query, fragment) {
				t.Fatalf("mentions read lacks %q: %s", fragment, statement.query)
			}
		}
	})
}

func TestIncidentEntityEdges(t *testing.T) {
	ctx := context.Background()

	t.Run("empty list dispatches nothing", func(t *testing.T) {
		h := newNodeHarness(t)
		edges, err := h.store.GetIncidentEntityEdges(ctx, "g1", nil)
		if err != nil {
			t.Fatalf("GetIncidentEntityEdges: %v", err)
		}
		if edges != nil {
			t.Fatalf("empty list returned %v, want nil", edges)
		}
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("empty list dispatched %d statements", len(got))
		}
	})

	t.Run("either orientation within one partition", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = func(_ string, params map[string]any) ([]map[string]any, error) {
			return []map[string]any{relReadRow(map[string]any{
				"uuid":             "r1",
				"group_id":         params["group_id"],
				"source_node_uuid": "n1",
				"target_node_uuid": "n2",
			})}, nil
		}
		edges, err := h.store.GetIncidentEntityEdges(ctx, "g1", []string{"n1"})
		if err != nil {
			t.Fatalf("GetIncidentEntityEdges: %v", err)
		}
		if len(edges) != 1 || edges[0].SourceNodeUUID != "n1" {
			t.Fatalf("incident edges = %+v, want the touching edge", edges)
		}
		statement := h.fake.statements()[0]
		for _, fragment := range []string{
			"MATCH (n:Entity)-[e:RELATES_TO {group_id: $group_id}]->(m:Entity)",
			"WHERE n.uuid IN $uuids OR m.uuid IN $uuids",
		} {
			if !strings.Contains(statement.query, fragment) {
				t.Fatalf("incident read lacks %q: %s", fragment, statement.query)
			}
		}
		if got := statement.params["group_id"]; got != "g1" {
			t.Fatalf("group_id param = %v, want g1", got)
		}
	})
}

// edgeUUIDsOf projects the UUIDs of an edge slice.
func edgeUUIDsOf(edges []models.EntityEdge) []string {
	out := make([]string, len(edges))
	for i, edge := range edges {
		out[i] = edge.UUID
	}
	return out
}
