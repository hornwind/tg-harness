package driver

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// This file carries the reranker-support queries the search dependency set
// binds: the stored-vector loaders, the node-distance ranker and the
// mention counter. Every statement is the pinned FalkorDB branch of the
// corresponding upstream support function.

const (
	opEmbeddingLoad = "load-embeddings"
	opDistanceRank  = "rank-by-distance"
	opMentionCount  = "count-mentions"
)

// ProductionEmbeddings loads the stored vectors of the MMR reranker's
// candidates over one graph view: the port of the upstream per-scope
// embedding loaders, whose rows without a stored vector drop out
// (search_utils.py:1953-2075).
type ProductionEmbeddings struct {
	exec Executor
	view View
}

// NewProductionEmbeddings binds the loader to one view.
func NewProductionEmbeddings(exec Executor, view View) (*ProductionEmbeddings, error) {
	if exec == nil || view == nil {
		return nil, grapherr.NewValidationError(opEmbeddingLoad, "cannot build the production embedding loader without both an executor and a view")
	}
	return &ProductionEmbeddings{exec: exec, view: view}, nil
}

// loadVectors dispatches one uuid-projection statement and maps the rows
// into uuid-to-vector, skipping rows whose vector is absent.
func (p *ProductionEmbeddings) loadVectors(ctx context.Context, op, query string, params map[string]any, vectorColumn string) (map[string][]float64, error) {
	if uuids, _ := params["uuids"].([]string); len(uuids) == 0 {
		return nil, nil //nolint:nilnil // no uuids is the valid empty vector map
	}
	rows, err := p.execQuery(ctx, op, query, params)
	if err != nil {
		return nil, err
	}
	out := make(map[string][]float64, len(rows))
	for i, row := range rows {
		uuid, err := rowString(row, i)
		if err != nil {
			return nil, err
		}
		switch typed := row[vectorColumn].(type) {
		case nil:
			continue
		case []float32:
			widened := make([]float64, len(typed))
			for j, value := range typed {
				widened[j] = float64(value)
			}
			out[uuid] = widened
		case []float64:
			out[uuid] = typed
		case []any:
			widened := make([]float64, 0, len(typed))
			ok := true
			for _, element := range typed {
				value, isNumber := element.(float64)
				if !isNumber {
					ok = false
					break
				}
				widened = append(widened, value)
			}
			if !ok {
				return nil, grapherr.NewValidationError(op, fmt.Sprintf(
					"row %d column %q holds a non-numeric element; the projection and the row reader disagree, report the full statement",
					i, vectorColumn,
				))
			}
			out[uuid] = widened
		default:
			return nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"row %d column %q is %T, not a float vector; the projection and the row reader disagree, report the full statement",
				i, vectorColumn, row[vectorColumn],
			))
		}
	}
	return out, nil
}

func (p *ProductionEmbeddings) execQuery(ctx context.Context, op, query string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(op, err)
	}
	if err := p.view.EnsureReady(ctx); err != nil {
		return nil, err
	}
	clientParams, err := ToParams(params)
	if err != nil {
		return nil, err
	}
	return p.exec.Execute(ctx, p.view.GraphKey(), query, clientParams)
}

// NodeEmbeddingsByUUIDs loads Entity name vectors.
func (p *ProductionEmbeddings) NodeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	params := map[string]any{"uuids": uuids}
	query := `
MATCH (n:Entity)
WHERE n.uuid IN $uuids
RETURN DISTINCT
n.uuid AS uuid,
n.name_embedding AS name_embedding`
	if group, shared := sharedViewPartition(p.view); shared {
		params["group_id"] = group
		query = `
MATCH (n:Entity)
WHERE n.uuid IN $uuids AND n.group_id = $group_id
RETURN DISTINCT
n.uuid AS uuid,
n.name_embedding AS name_embedding`
	}
	return p.loadVectors(ctx, opEmbeddingLoad, query, params, "name_embedding")
}

// CommunityEmbeddingsByUUIDs loads Community name vectors.
func (p *ProductionEmbeddings) CommunityEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	params := map[string]any{"uuids": uuids}
	query := `
MATCH (c:Community)
WHERE c.uuid IN $uuids
RETURN DISTINCT
c.uuid AS uuid,
c.name_embedding AS name_embedding`
	if group, shared := sharedViewPartition(p.view); shared {
		params["group_id"] = group
		query = `
MATCH (c:Community)
WHERE c.uuid IN $uuids AND c.group_id = $group_id
RETURN DISTINCT
c.uuid AS uuid,
c.name_embedding AS name_embedding`
	}
	return p.loadVectors(ctx, opEmbeddingLoad, query, params, "name_embedding")
}

// EdgeEmbeddingsByUUIDs loads RELATES_TO fact vectors. The undirected
// Entity bracket is the upstream projection; the relationship is located
// by its own uuid.
func (p *ProductionEmbeddings) EdgeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	params := map[string]any{"uuids": uuids}
	query := `
MATCH (n:Entity)-[e:RELATES_TO]-(m:Entity)
WHERE e.uuid IN $uuids
RETURN DISTINCT
e.uuid AS uuid,
e.fact_embedding AS fact_embedding`
	if group, shared := sharedViewPartition(p.view); shared {
		params["group_id"] = group
		query = `
MATCH (n:Entity)-[e:RELATES_TO]-(m:Entity)
WHERE e.uuid IN $uuids AND e.group_id = $group_id
RETURN DISTINCT
e.uuid AS uuid,
e.fact_embedding AS fact_embedding`
	}
	return p.loadVectors(ctx, opEmbeddingLoad, query, params, "fact_embedding")
}

// ProductionDistances orders node UUIDs by graph distance from a center
// node over one graph view: the port of the upstream node-distance
// reranker's query and scoring (search_utils.py:1804-1863). The center
// itself ranks first when supplied among the candidates, direct
// RELATES_TO neighbors follow at distance 1, everything else sits at
// infinite distance; each survivor carries 1/distance and entries below
// the minimum drop out.
type ProductionDistances struct {
	exec Executor
	view View
}

// NewProductionDistances binds the ranker to one view.
func NewProductionDistances(exec Executor, view View) (*ProductionDistances, error) {
	if exec == nil || view == nil {
		return nil, grapherr.NewValidationError(opDistanceRank, "cannot build the production distance ranker without both an executor and a view")
	}
	return &ProductionDistances{exec: exec, view: view}, nil
}

// RankByDistance implements NodeDistanceRanker.
func (p *ProductionDistances) RankByDistance(ctx context.Context, nodeUUIDs []string, centerNodeUUID string, minScore float64) ([]utils.ScoredID, error) {
	filtered := make([]string, 0, len(nodeUUIDs))
	suppliedCenter := false
	for _, uuid := range nodeUUIDs {
		if uuid == centerNodeUUID {
			suppliedCenter = true
			continue
		}
		filtered = append(filtered, uuid)
	}
	if len(filtered) == 0 && !suppliedCenter {
		return nil, nil
	}
	// distance 0 for the center, 1 for direct RELATES_TO neighbors,
	// infinite for everything the neighbor query does not return.
	distances := make(map[string]float64, len(filtered)+1)
	distances[centerNodeUUID] = 0
	if len(filtered) > 0 {
		params := map[string]any{
			"node_uuids":  filtered,
			"center_uuid": centerNodeUUID,
		}
		query := `
UNWIND $node_uuids AS node_uuid
MATCH (center:Entity {uuid: $center_uuid})-[:RELATES_TO]-(n:Entity {uuid: node_uuid})
RETURN 1 AS score, node_uuid AS uuid`
		if group, shared := sharedViewPartition(p.view); shared {
			params["group_id"] = group
			query = `
UNWIND $node_uuids AS node_uuid
MATCH (center:Entity {uuid: $center_uuid, group_id: $group_id})-[r:RELATES_TO]-(n:Entity {uuid: node_uuid, group_id: $group_id})
WHERE r.group_id = $group_id
RETURN 1 AS score, node_uuid AS uuid`
		}
		rows, err := p.execQuery(ctx, query, params)
		if err != nil {
			return nil, err
		}
		for i, row := range rows {
			uuid, err := rowString(row, i)
			if err != nil {
				return nil, err
			}
			score, err := rowFloat(row, "score", i)
			if err != nil {
				return nil, err
			}
			distances[uuid] = score
		}
	}
	for _, uuid := range filtered {
		if _, found := distances[uuid]; !found {
			distances[uuid] = math.Inf(1)
		}
	}
	// Ascending distance, stable over the candidate order; the supplied
	// center is prepended at the pinned 0.1 so its score reads 10.
	slices.SortStableFunc(filtered, func(a, b string) int {
		return cmp.Compare(distances[a], distances[b])
	})
	if suppliedCenter {
		distances[centerNodeUUID] = 0.1
		filtered = slices.Concat([]string{centerNodeUUID}, filtered)
	}
	out := make([]utils.ScoredID, 0, len(filtered))
	for _, uuid := range filtered {
		score := 1 / distances[uuid]
		if score >= minScore {
			out = append(out, utils.ScoredID{ID: uuid, Score: score})
		}
	}
	return out, nil
}

func (p *ProductionDistances) execQuery(ctx context.Context, query string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opDistanceRank, err)
	}
	if err := p.view.EnsureReady(ctx); err != nil {
		return nil, err
	}
	clientParams, err := ToParams(params)
	if err != nil {
		return nil, err
	}
	return p.exec.Execute(ctx, p.view.GraphKey(), query, clientParams)
}

// ProductionMentions counts how many episodes mention each entity node
// over one graph view: the upstream mention-count query behind the
// episode-mentions reranker (search_utils.py:1866-1911). A node with no
// row counts as zero.
type ProductionMentions struct {
	exec Executor
	view View
}

// NewProductionMentions binds the counter to one view.
func NewProductionMentions(exec Executor, view View) (*ProductionMentions, error) {
	if exec == nil || view == nil {
		return nil, grapherr.NewValidationError(opMentionCount, "cannot build the production mention counter without both an executor and a view")
	}
	return &ProductionMentions{exec: exec, view: view}, nil
}

// MentionCounts implements MentionCounter.
func (p *ProductionMentions) MentionCounts(ctx context.Context, nodeUUIDs []string) (map[string]int, error) {
	if len(nodeUUIDs) == 0 {
		return nil, nil //nolint:nilnil // no nodes is the valid empty count map
	}
	params := map[string]any{"node_uuids": nodeUUIDs}
	query := `
UNWIND $node_uuids AS node_uuid
MATCH (episode:Episodic)-[r:MENTIONS]->(n:Entity {uuid: node_uuid})
RETURN count(*) AS score, n.uuid AS uuid`
	if group, shared := sharedViewPartition(p.view); shared {
		params["group_id"] = group
		query = `
UNWIND $node_uuids AS node_uuid
MATCH (episode:Episodic {group_id: $group_id})-[r:MENTIONS]->(n:Entity {uuid: node_uuid, group_id: $group_id})
WHERE r.group_id = $group_id
RETURN count(*) AS score, n.uuid AS uuid`
	}
	rows, err := p.execQuery(ctx, query, params)
	if err != nil {
		return nil, err
	}
	counts := make(map[string]int, len(rows))
	for i, row := range rows {
		uuid, err := rowString(row, i)
		if err != nil {
			return nil, err
		}
		score, err := rowFloat(row, "score", i)
		if err != nil {
			return nil, err
		}
		counts[uuid] = int(score)
	}
	return counts, nil
}

func (p *ProductionMentions) execQuery(ctx context.Context, query string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opMentionCount, err)
	}
	if err := p.view.EnsureReady(ctx); err != nil {
		return nil, err
	}
	clientParams, err := ToParams(params)
	if err != nil {
		return nil, err
	}
	return p.exec.Execute(ctx, p.view.GraphKey(), query, clientParams)
}
