package bolt

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestMemgraphEdgeBFSStatement pins the edge traversal statement: the fixed
// depth, the relationship-kind walk, the direct-relationship retention, and a
// typed, partition-tied origin plus partition predicates on every projected
// element.
func TestMemgraphEdgeBFSStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphEdgeBFSStatement(10, nil, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphEdgeBFSStatement: %v", err)
	}
	want := `
UNWIND $bfs_origin_node_uuids AS origin_uuid
MATCH path = (origin:Entity {uuid: origin_uuid, group_id: $group_id})-[:RELATES_TO|MENTIONS*1..3]->(:Entity {group_id: $group_id})
UNWIND relationships(path) AS rel
WITH rel AS e, startNode(rel) AS n, endNode(rel) AS m
WHERE type(e) = 'RELATES_TO'
WITH e, n, m
WHERE e.group_id = $group_id AND n.group_id = $group_id AND m.group_id = $group_id
RETURN DISTINCT e.uuid AS uuid
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["limit"] != 10 || params["group_id"] != "g1" {
		t.Fatalf("params = %v", params)
	}
	if strings.Contains(statement, "score") {
		t.Fatal("the traversal statement carries a score; traversal contributes order alone")
	}
}

// TestMemgraphNodeBFSStatement pins the node traversal statement: the same
// typed, partition-tied origin, the reached entity in the same partition, and
// the node filter surface.
func TestMemgraphNodeBFSStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphNodeBFSStatement(10, &search.NodeSearchFilter{NodeLabels: []string{"PilotTag"}}, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphNodeBFSStatement: %v", err)
	}
	want := `
UNWIND $bfs_origin_node_uuids AS origin_uuid
MATCH (origin:Entity {uuid: origin_uuid, group_id: $group_id})-[:RELATES_TO|MENTIONS*1..3]->(n:Entity {group_id: $group_id})
WHERE (n:PilotTag)
RETURN DISTINCT n.uuid AS uuid
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["group_id"] != "g1" {
		t.Fatalf("params = %v", params)
	}
}

// TestMemgraphBFSWithoutOriginsDispatchesNothing pins the early return: the
// adapter never self-seeds, because origin auto-seeding belongs to the
// executor above it.
func TestMemgraphBFSWithoutOriginsDispatchesNothing(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	edgeCandidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBFS, search.Query{}, 10, 0, nil)
	if err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	if edgeCandidates != nil {
		t.Fatalf("edge traversal without origins returned %v", edgeCandidates)
	}
	nodeCandidates, err := searcher.NodeCandidates(t.Context(), search.MethodBFS, search.Query{}, 10, 0, nil)
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	if nodeCandidates != nil {
		t.Fatalf("node traversal without origins returned %v", nodeCandidates)
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched without origins", dispatched)
	}
}

// TestMemgraphBFSCandidatesCarryOrderOnly pins the row mapping of traversal:
// uuid-only rows map to unscored candidates in the returned order.
func TestMemgraphBFSCandidatesCarryOrderOnly(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(
		map[string]any{"uuid": "fact-a-2"},
		map[string]any{"uuid": "fact-a-1"},
	)
	candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBFS,
		search.Query{BFSOriginNodeUUIDs: []string{"ent-a-1"}}, 10, 0, nil)
	if err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	if len(candidates) != 2 || candidates[0].UUID != "fact-a-2" || candidates[1].UUID != "fact-a-1" {
		t.Fatalf("candidates = %v, want the scripted order", candidates)
	}
	for _, candidate := range candidates {
		if candidate.Score != 0 {
			t.Fatalf("a traversal candidate carried the score %v", candidate.Score)
		}
	}
	dispatched := recorder.last(t)
	origins, ok := dispatched.params["bfs_origin_node_uuids"].([]string)
	if !ok || len(origins) != 1 || origins[0] != "ent-a-1" {
		t.Fatalf("the origin parameter is %v", dispatched.params["bfs_origin_node_uuids"])
	}
}
