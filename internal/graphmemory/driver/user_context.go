package driver

import (
	"context"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/usercontext"
)

const opUserContext = "read-user-context"

// FindUserContextNodes returns at most two distinct participant UUIDs.
func (o lookupOps) FindUserContextNodes(ctx context.Context, namePattern string) ([]string, error) {
	rows, err := o.execViewQuery(ctx, opUserContext, usercontext.FalkorIdentityQuery, map[string]any{"group_id": o.view.GroupID(), "name_pattern": namePattern})
	if err != nil {
		return nil, err
	}
	uuids := make([]string, 0, len(rows))
	for _, row := range rows {
		uuid := rowStringDefault(row, "uuid")
		if uuid == "" {
			return nil, grapherr.NewValidationError(opUserContext, "participant lookup returned an empty UUID")
		}
		uuids = append(uuids, uuid)
	}
	return uuids, nil
}

// ReadUserContextFacts bounds current, either-direction fact reads in storage.
func (r *EdgeRepo) ReadUserContextFacts(ctx context.Context, nodeUUID string, evaluatedAt time.Time, limit int, vector []float32, minScore float64) ([]models.EntityEdge, error) {
	if nodeUUID == "" || limit <= 0 || evaluatedAt.IsZero() {
		return nil, grapherr.NewValidationError(opUserContext, "a participant UUID, positive limit and evaluation time are required")
	}
	query := fmt.Sprintf("%s\nWITH DISTINCT e\n%s\nRETURN%s", usercontext.FalkorFactsHead(), usercontext.RecencyOrder(), qEntityEdgeReturn)
	params := map[string]any{
		"group_id": r.view.GroupID(), "node_uuid": nodeUUID,
		"evaluated_at": usercontext.EvaluationKey(evaluatedAt), "candidate_limit": limit,
		"time_pattern": usercontext.TimePattern,
	}
	if len(vector) != 0 {
		values := make([]float64, len(vector))
		for i, value := range vector {
			values[i] = float64(value)
		}
		params["search_vector"] = values
		params["min_score"] = minScore
		// Native vectors have no dimension accessor in the pinned FalkorDB.
		// A corrupt stored dimension fails this branch; the caller retains
		// nickname facts. Supported writes already validate dimensions.
		query = fmt.Sprintf(`%s
AND e.fact_embedding IS NOT NULL
WITH DISTINCT e, vec.cosineDistance(e.fact_embedding, e.fact_embedding) AS self_distance
WHERE self_distance = 0
WITH e, (2.0 - vec.cosineDistance(e.fact_embedding, vecf32($search_vector))) / 2.0 AS score
WHERE score >= 0 AND score <= 1 AND score > $min_score
WITH e, score
%s
RETURN%s`, usercontext.FalkorFactsHead(), usercontext.SemanticOrder(), qEntityEdgeReturn)
	}
	rows, err := execStatement(ctx, r.view, r.exec, opUserContext, query, params)
	if err != nil {
		return nil, err
	}
	return entityEdgesFromRows(rows)
}
