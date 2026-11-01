// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

import (
	"context"
	"fmt"
	"strings"
)

// qEdgeExactSimilarityHead matches every entity edge and scores it with
// the cosine distance function already rescaled to the similarity scale:
// (2 - vec.cosineDistance(embedding, vecf32(vector)))/2, the same
// transform the approximate path applies caller-side. The minimum-score
// filter runs server-side right after the scoring, per the pinned
// semantics.
const qEdgeExactSimilarityHead = `
MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)`

const qEdgeExactSimilarityTail = `
WITH DISTINCT e, n, m, (2 - vec.cosineDistance(e.fact_embedding, vecf32($search_vector)))/2 AS score
WHERE score > $min_score
RETURN e.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`

// edgeExactSimilarityStatement assembles the exact filtered brute-force
// statement: the edge match, the filter plus scope conditions, then the
// scored projection.
func edgeExactSimilarityStatement(limit int, minScore float64, filter *EdgeSearchFilter, groupIDs []string, sourceUUID, targetUUID string) (string, map[string]any, error) {
	params := map[string]any{"limit": limit, "min_score": minScore}
	clauses, filterParams, err := edgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	for key, value := range filterParams {
		params[key] = value
	}
	// Center-node restrictions are call arguments, not filter fields. The
	// pinned implementation appends them ONLY inside its group-supplied
	// branch (graphiti_core/search/search_utils.py:334-344), so without
	// group IDs the endpoint UUIDs are silently ignored - preserved here.
	if len(groupIDs) > 0 {
		clauses = appendGroupClause(clauses, params, groupIDs, "e")
		if sourceUUID != "" {
			params["source_uuid"] = sourceUUID
			clauses = append(clauses, "n.uuid = $source_uuid")
		}
		if targetUUID != "" {
			params["target_uuid"] = targetUUID
			clauses = append(clauses, "m.uuid = $target_uuid")
		}
	}
	var b strings.Builder
	b.WriteString(qEdgeExactSimilarityHead)
	if len(clauses) > 0 {
		_, _ = fmt.Fprintf(&b, "\nWHERE %s", strings.Join(clauses, " AND "))
	}
	b.WriteString(qEdgeExactSimilarityTail)
	return b.String(), params, nil
}

// edgeExactSimilarity runs the exact path for one similarity query. The
// endpoint UUID arguments flow through the center-node quirk above; this
// layer has no endpoint restriction of its own, so both stay empty.
func (s *FalkorSearcher) edgeExactSimilarity(ctx context.Context, q Query, limit int, minScore float64, filter *EdgeSearchFilter) ([]Candidate, error) {
	query, params, err := edgeExactSimilarityStatement(limit, minScore, filter, s.groupIDs, "", "")
	if err != nil {
		return nil, err
	}
	params["search_vector"] = q.Embedding
	rows, err := s.execQuery(ctx, query, params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows)
}
