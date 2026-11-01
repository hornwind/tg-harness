// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

import (
	"context"
	"fmt"
	"strings"
)

// maxSearchDepth is the fixed BFS depth of the search surface
// (MAX_SEARCH_DEPTH in graphiti_core/search/search_utils.py:67).
const maxSearchDepth = 3

// edgeBFSStatement assembles the breadth-first statement: expand from the
// origin UUIDs over RELATES_TO|MENTIONS up to the fixed depth, keep only
// RELATES_TO relationships (the path may traverse MENTIONS hops), then
// apply the filter and group conditions and return distinct edge UUIDs
// limited. The statement carries no score: BFS contributes order only.
func edgeBFSStatement(limit int, filter *EdgeSearchFilter, groupIDs []string) (string, map[string]any, error) {
	params := map[string]any{"limit": limit}
	clauses, filterParams, err := edgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	for key, value := range filterParams {
		params[key] = value
	}
	clauses = appendGroupClause(clauses, params, groupIDs, "e")
	var b strings.Builder
	_, _ = fmt.Fprintf(&b, `
UNWIND $bfs_origin_node_uuids AS origin_uuid
MATCH path = (origin {uuid: origin_uuid})-[:RELATES_TO|MENTIONS*1..%d]->(:Entity)
UNWIND relationships(path) AS rel
WITH rel AS e, startNode(rel) AS n, endNode(rel) AS m
WHERE type(e) = 'RELATES_TO'
WITH e, n, m`, maxSearchDepth)
	if len(clauses) > 0 {
		_, _ = fmt.Fprintf(&b, "\nWHERE %s", strings.Join(clauses, " AND "))
	}
	b.WriteString(`
RETURN DISTINCT e.uuid AS uuid
LIMIT $limit`)
	return b.String(), params, nil
}

// edgeBFS runs the BFS method. No origin UUIDs return no candidates
// without dispatching anything, matching the pinned early return.
func (s *FalkorSearcher) edgeBFS(ctx context.Context, q Query, limit int, filter *EdgeSearchFilter) ([]Candidate, error) {
	if len(q.BFSOriginNodeUUIDs) == 0 {
		return nil, nil
	}
	query, params, err := edgeBFSStatement(limit, filter, s.groupIDs)
	if err != nil {
		return nil, err
	}
	params["bfs_origin_node_uuids"] = q.BFSOriginNodeUUIDs
	rows, err := s.execQuery(ctx, query, params)
	if err != nil {
		return nil, err
	}
	return uuidsFromRows(rows)
}
