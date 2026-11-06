package bolt

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestNeo4jEdgeBFSStatement pins the edge traversal statement: the fixed
// depth, the relationship-kind walk, the direct-relationship retention, and a
// typed, partition-tied origin plus partition predicates on every projected
// element.
func TestNeo4jEdgeBFSStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := Neo4jEdgeBFSStatement(10, nil, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jEdgeBFSStatement: %v", err)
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

// TestNeo4jNodeBFSStatement pins the node traversal statement.
func TestNeo4jNodeBFSStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := Neo4jNodeBFSStatement(10, &search.NodeSearchFilter{NodeLabels: []string{"PilotTag"}}, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jNodeBFSStatement: %v", err)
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

// TestNeo4jBFSWithoutOriginsDispatchesNothing pins the early return for both
// traversal shapes.
func TestNeo4jBFSWithoutOriginsDispatchesNothing(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	edges, err := searcher.EdgeCandidates(t.Context(), search.MethodBFS, search.Query{}, 10, 0, nil)
	if err != nil || edges != nil {
		t.Fatalf("edge traversal without origins returned %v, %v", edges, err)
	}
	nodes, err := searcher.NodeCandidates(t.Context(), search.MethodBFS, search.Query{}, 10, 0, nil)
	if err != nil || nodes != nil {
		t.Fatalf("node traversal without origins returned %v, %v", nodes, err)
	}
	if dispatched := recorder.count(); dispatched != 0 {
		t.Fatalf("%d statements were dispatched without origins", dispatched)
	}
}

// TestNeo4jBFSCandidatesCarryOrderOnly pins the traversal row mapping.
func TestNeo4jBFSCandidatesCarryOrderOnly(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptRows(
		map[string]any{"uuid": "fact-a-3"},
		map[string]any{"uuid": "fact-a-1"},
	)
	candidates, err := searcher.EdgeCandidates(t.Context(), search.MethodBFS,
		search.Query{BFSOriginNodeUUIDs: []string{"ent-a-1", "ent-a-2"}}, 10, 0, nil)
	if err != nil {
		t.Fatalf("EdgeCandidates: %v", err)
	}
	if len(candidates) != 2 || candidates[0].UUID != "fact-a-3" || candidates[1].UUID != "fact-a-1" {
		t.Fatalf("candidates = %v, want the scripted order", candidates)
	}
	for _, candidate := range candidates {
		if candidate.Score != 0 {
			t.Fatalf("a traversal candidate carried the score %v", candidate.Score)
		}
	}
	origins, ok := recorder.last(t).params["bfs_origin_node_uuids"].([]string)
	if !ok || len(origins) != 2 {
		t.Fatalf("the origin parameter is %v", recorder.last(t).params["bfs_origin_node_uuids"])
	}
}
