package bolt

import (
	"fmt"
	"maps"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Memgraph traversal statements. Both walk at most the fixed search depth
// from a caller-supplied origin set: the edge shape keeps only direct
// relationships of the walks it traverses, while the node shape returns the
// reached entities. Neither carries a score; traversal contributes order
// alone.
//
// Every binding is typed and partition-tied. An origin is an Entity of this
// binding's partition, so the walk cannot start from another group's node;
// the reached entity carries the same partition; and the relationship shape
// the edge statement projects is partition-scoped on both endpoints.
// The pinned implementation expresses this tie as the reached node sharing
// the origin's group, which a single-partition binding states directly.

// MemgraphEdgeBFSStatement assembles the edge breadth-first statement: the
// walk from the origins, every traversed relationship projected with its
// endpoints, the direct-relationship retention, then the filter surface and
// the distinct edge projection.
func MemgraphEdgeBFSStatement(limit int, filter *search.EdgeSearchFilter, partition SearchPartition) (string, map[string]any, error) {
	clauses, filterParams, err := EdgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{"limit": limit}
	maps.Copy(params, filterParams)
	scope := []string{
		PartitionPredicate(params, partition, "e"),
		PartitionPredicate(params, partition, "n"),
		PartitionPredicate(params, partition, "m"),
	}
	var b strings.Builder
	_, _ = fmt.Fprintf(&b, `
UNWIND $bfs_origin_node_uuids AS origin_uuid
MATCH path = (origin:Entity {uuid: origin_uuid, group_id: $group_id})-[:RELATES_TO|MENTIONS*1..%d]->(:Entity {group_id: $group_id})
UNWIND relationships(path) AS rel
WITH rel AS e, startNode(rel) AS n, endNode(rel) AS m
WHERE type(e) = 'RELATES_TO'
WITH e, n, m`, maxSearchDepth)
	_, _ = fmt.Fprintf(&b, "\nWHERE %s", strings.Join(append(clauses, scope...), " AND "))
	b.WriteString(`
RETURN DISTINCT e.uuid AS uuid
LIMIT $limit`)
	return b.String(), params, nil
}

// MemgraphNodeBFSStatement assembles the node breadth-first statement: the
// walk from the origins, the node filter surface, then the distinct reached
// entity.
func MemgraphNodeBFSStatement(limit int, filter *search.NodeSearchFilter, partition SearchPartition) (string, map[string]any, error) {
	clauses, filterParams, err := NodeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{"limit": limit}
	maps.Copy(params, filterParams)
	bindPartition(params, partition)
	var b strings.Builder
	_, _ = fmt.Fprintf(&b, `
UNWIND $bfs_origin_node_uuids AS origin_uuid
MATCH (origin:Entity {uuid: origin_uuid, group_id: $group_id})-[:RELATES_TO|MENTIONS*1..%d]->(n:Entity {group_id: $group_id})`, maxSearchDepth)
	if len(clauses) > 0 {
		_, _ = fmt.Fprintf(&b, "\nWHERE %s", strings.Join(clauses, " AND "))
	}
	b.WriteString(`
RETURN DISTINCT n.uuid AS uuid
LIMIT $limit`)
	return b.String(), params, nil
}
