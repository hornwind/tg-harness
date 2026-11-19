package bolt

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/usercontext"
)

const opUserContext = "read-user-context"

// FindUserContextNodes returns at most two distinct participant UUIDs.
func (s *Store) FindUserContextNodes(ctx context.Context, groupID, namePattern string) ([]string, error) {
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opUserContext, usercontext.IdentityQuery, map[string]any{"group_id": groupID, "name_pattern": namePattern})
	if err != nil {
		return nil, err
	}
	uuids := make([]string, 0, len(rows))
	for _, row := range rows {
		uuid := rowString(row, "uuid")
		if uuid == "" {
			return nil, grapherr.NewValidationError(opUserContext, "participant lookup returned an empty UUID")
		}
		uuids = append(uuids, uuid)
	}
	return uuids, nil
}

// ReadUserContextFacts bounds current, either-direction fact reads in storage.
func (s *Store) ReadUserContextFacts(ctx context.Context, groupID, nodeUUID string, evaluatedAt time.Time, limit int, vector []float32, minScore float64) ([]models.EntityEdge, error) {
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	if nodeUUID == "" || limit <= 0 || evaluatedAt.IsZero() {
		return nil, grapherr.NewValidationError(opUserContext, "a participant UUID, positive limit and evaluation time are required")
	}
	query := fmt.Sprintf("%s\nWITH DISTINCT e\n%s\nRETURN%s", usercontext.FactsHead(), usercontext.RecencyOrder(), qEntityEdgeReturn)
	params := map[string]any{
		"group_id": groupID, "node_uuid": nodeUUID,
		"evaluated_at": usercontext.EvaluationKey(evaluatedAt), "candidate_limit": limit,
		"time_pattern": usercontext.TimePattern,
	}
	if len(vector) != 0 {
		values := make([]float64, len(vector))
		for i, value := range vector {
			values[i] = float64(value)
		}
		params["search_vector"] = values
		params["dimension"] = len(values)
		params["max_float32"] = float64(math.MaxFloat32)
		params["min_score"] = minScore
		// Persistence stores these providers' vectors as float lists. Score
		// the admitted population before LIMIT, rather than scanning it in Go.
		query = fmt.Sprintf(`%s
AND e.fact_embedding IS NOT NULL AND size(e.fact_embedding) = $dimension
AND all(value IN e.fact_embedding WHERE abs(value) <= $max_float32)
WITH DISTINCT e,
reduce(dot = 0.0, i IN range(0, $dimension - 1) | dot + e.fact_embedding[i] * $search_vector[i]) AS dot,
reduce(norm = 0.0, value IN e.fact_embedding | norm + value * value) AS squared_norm
WHERE squared_norm > 0
WITH e, dot / sqrt(squared_norm) AS raw_cosine
WITH e, CASE WHEN raw_cosine < -1 THEN 0.0 WHEN raw_cosine > 1 THEN 1.0 ELSE (1.0 + raw_cosine) / 2.0 END AS score
WHERE score > $min_score
WITH e, score
%s
RETURN%s`, usercontext.FactsHead(), usercontext.SemanticOrder(), qEntityEdgeReturn)
	}
	rows, err := s.query(ctx, opUserContext, query, params)
	if err != nil {
		return nil, err
	}
	return entityEdgesFromRows(rows)
}
