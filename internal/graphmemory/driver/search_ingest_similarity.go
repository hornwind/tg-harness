package driver

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// This file carries the ingestion dedup similarity lookup: the fixed
// group-scoped statement pair, the exact/approximate dispatch between
// them and the caller-side distance postfilter. Rows decode through the
// shared pipeline decoder. The consumer package keeps the query's width
// validation and call surface.

const opNodeSimilarity = "node-similarity"

// qIngestNodeSimilarity is the exact dedup scan: every Entity's stored
// name vector scored with the pinned rescaling, the group and minimum
// conditions applied server-side, projected onto the node columns the
// ingestion pipeline hydrates.
const qIngestNodeSimilarity = `
MATCH (n:Entity)
WHERE n.group_id IN $group_ids
WITH n, (2 - vec.cosineDistance(n.name_embedding, vecf32($search_vector)))/2 AS score
WHERE score > $min_score
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes
ORDER BY score DESC
LIMIT $limit`

// qIngestNodeSimilarityANN is the approximate dispatch of the ingestion
// dedup similarity query over the Entity name vector index: the server
// returns at most k rows ordered by distance ascending, the score column
// is that raw distance, and the similarity minimum applies to the
// converted score after retrieval. The group membership condition of the
// exact scan is omitted: it is graph-key-redundant under routing, which
// keeps the group-scoped dedup query HNSW-eligible.
const qIngestNodeSimilarityANN = `
CALL db.idx.vector.queryNodes('Entity', 'name_embedding', $k, vecf32($search_vector))
YIELD node AS n, score
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes,
score AS score`

// nodeSimilarityDispatch resolves the ingestion dedup similarity query's
// statement and parameters. The approximate path takes k equal to the
// caller's candidate budget, returns the raw index distance in the score
// column and omits the group membership condition; the exact path scores
// with the cosine distance function server-side and applies the group and
// minimum-score conditions inside the statement.
func nodeSimilarityDispatch(eligible bool, vector []float32, groupID string, limit int, minScore float64) (string, map[string]any, bool) {
	if eligible {
		return qIngestNodeSimilarityANN, map[string]any{
			"k":             limit,
			"search_vector": vector,
		}, false
	}
	return qIngestNodeSimilarity, map[string]any{
		"search_vector": vector,
		"group_ids":     []string{groupID},
		"limit":         limit,
		"min_score":     minScore,
	}, true
}

// keepRowsAboveSimilarity postfilters approximate rows by the similarity
// minimum: the score column holds the raw index distance, the monotonic
// transform to the similarity scale runs here, and the server's
// distance-ascending order equals similarity-descending, so filtering
// preserves the ranking.
func keepRowsAboveSimilarity(rows []map[string]any, minScore float64) ([]map[string]any, error) {
	out := make([]map[string]any, 0, len(rows))
	for i, row := range rows {
		distance, err := rowDistance(row, i)
		if err != nil {
			return nil, err
		}
		if SimilarityFromDistance(distance) > minScore {
			out = append(out, row)
		}
	}
	return out, nil
}

// rowDistance reads one approximate row's score column as the raw index
// distance. Like the search path's rowFloat, every numeric cell shape the
// pinned client returns converts - falkordb-go hands integer cells back as
// int64 - so an integer-typed score does not fail the whole dedup query.
func rowDistance(row map[string]any, i int) (float64, error) {
	value, present := row["score"]
	if !present {
		return 0, fmt.Errorf("row %d has no score column; the projection and the row reader disagree, report the full statement", i)
	}
	switch typed := value.(type) {
	case float64:
		return typed, nil
	case int64:
		return float64(typed), nil
	case int:
		return float64(typed), nil
	default:
		return 0, fmt.Errorf("row %d score column is %T, not a numeric distance; the projection and the row reader disagree, report the full statement", i, value)
	}
}

// IngestionNodeSimilarity runs the ingestion dedup similarity query for one
// group: HNSW when eligible (raw distance postfiltered caller-side through
// the similarity transform, strict >), exact server-side score scan
// otherwise. The query is group-scoped with no filter fields, which makes
// it HNSW-eligible under the exact/ANN dispatch contract; the exact scan
// stays the path for filter-carrying callers should this seam grow a
// filter surface. Returns the decoded entity nodes of the surviving rows.
func (r *Root) IngestionNodeSimilarity(ctx context.Context, view *GraphView, vector []float32, groupID string, limit int, minScore float64) ([]models.EntityNode, error) {
	const op = opNodeSimilarity
	shared := view != nil && view.sharedKey()
	if shared {
		groupID = view.GroupID()
	}
	query, params, exact := nodeSimilarityDispatch(!shared && search.Eligible(nil), vector, groupID, limit, minScore)
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(op, err)
	}
	if err := view.EnsureReady(ctx); err != nil {
		return nil, err
	}
	converted, err := ToParams(params)
	if err != nil {
		return nil, err
	}
	rows, err := r.Execute(ctx, view.GraphKey(), query, converted)
	if err != nil {
		return nil, err
	}
	if !exact {
		rows, err = keepRowsAboveSimilarity(rows, minScore)
		if err != nil {
			return nil, grapherr.QueryError(op, err)
		}
	}
	// The pipeline decoder is strict: a row missing a datetime fails the
	// lookup instead of yielding a zero timestamp, and a legacy dynamic
	// group label is stripped on the way out.
	nodes, err := pipelineEntityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	return nodes, nil
}
