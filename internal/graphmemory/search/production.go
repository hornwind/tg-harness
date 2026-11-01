// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// This file is the production wiring of the public search surface: the
// node, episode and community candidate retrieval on the shared FalkorDB
// searcher, plus the scope-searcher factory and the reranker-support
// queries (stored-vector loaders, the node-distance ranker and the mention
// counter) the dependency set carries. Every statement is the pinned
// FalkorDB branch of the corresponding upstream retrieval function,
// projected down to the candidate columns; hydration stays with the entity
// reader seam.

const (
	opNodeCandidates      = "node-candidates"
	opCommunityCandidates = "community-candidates"
	opEpisodeCandidates   = "episode-candidates"
	opEmbeddingLoad       = "load-embeddings"
	opDistanceRank        = "rank-by-distance"
	opMentionCount        = "count-mentions"
)

// qNodeFulltext is the BM25 head over the Entity fulltext index. FalkorDB
// fulltext queries address the LABEL, so the upstream index name
// node_name_and_summary arrives here as Entity
// (search_utils.py:572-667, graph_queries.py label mapping).
const qNodeFulltext = `
CALL db.idx.fulltext.queryNodes('Entity', $query)
YIELD node AS n, score`

// nodeFulltextStatement assembles the node BM25 statement in the pinned
// clause order: the fulltext call, the filter and group conditions as the
// yield's WHERE, then the projection WITH ordered descending and limited.
// The WHERE must attach to the YIELD, not the WITH: in Cypher's WITH
// clause WHERE follows ORDER BY and LIMIT, so a filter rendered before
// them is a parse error on the server.
func nodeFulltextStatement(limit int, filter *NodeSearchFilter, groupIDs []string) (string, map[string]any, error) {
	params := map[string]any{"limit": limit}
	clauses, filterParams, err := nodeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	maps.Copy(params, filterParams)
	clauses = appendGroupClause(clauses, params, groupIDs, "n")
	var b strings.Builder
	b.WriteString(qNodeFulltext)
	if len(clauses) > 0 {
		fmt.Fprintf(&b, "\nWHERE %s", strings.Join(clauses, " AND "))
	}
	b.WriteString(`
WITH n, score
ORDER BY score DESC
LIMIT $limit
RETURN n.uuid AS uuid, score AS score`)
	return b.String(), params, nil
}

// qNodeSimilarity is the exact node cosine scan, the filtered path of the
// node similarity dispatch: score every Entity's stored name vector with
// the pinned rescaling, keep what clears the minimum, order and limit
// (search_utils.py:668-786). Any set filter field routes here, because
// the approximate index applies no filter before its top-k.
const qNodeSimilarity = `
MATCH (n:Entity)`

// qNodeVectorANN queries the Entity name vector index, the HNSW path of
// the node similarity dispatch: the server returns at most k rows ordered
// by distance ascending, the score column is that raw distance, and the
// similarity transform runs caller-side. The group membership condition
// is omitted: it is graph-key-redundant under routing.
const qNodeVectorANN = `
CALL db.idx.vector.queryNodes('Entity', 'name_embedding', $k, vecf32($search_vector))
YIELD node AS n, score
RETURN n.uuid AS uuid, score AS score`

// nodeSimilarityStatement assembles the exact node similarity scan with
// the label filter and group conditions folded into the match's WHERE.
func nodeSimilarityStatement(filter *NodeSearchFilter, groupIDs []string) (string, map[string]any, error) {
	params := map[string]any{}
	clauses, filterParams, err := nodeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	maps.Copy(params, filterParams)
	clauses = appendGroupClause(clauses, params, groupIDs, "n")
	var b strings.Builder
	b.WriteString(qNodeSimilarity)
	if len(clauses) > 0 {
		fmt.Fprintf(&b, "\nWHERE %s", strings.Join(clauses, " AND "))
	}
	b.WriteString(`
WITH n, (2 - vec.cosineDistance(n.name_embedding, vecf32($search_vector)))/2 AS score
WHERE score > $min_score
RETURN n.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`)
	return b.String(), params, nil
}

// nodeBFSStatement assembles the node breadth-first expansion from the
// caller's origin UUIDs over RELATES_TO|MENTIONS up to the fixed depth,
// group-tied to each origin (search_utils.py:786-881).
func nodeBFSStatement(filter *NodeSearchFilter, groupIDs []string) (string, map[string]any, error) {
	params := map[string]any{}
	clauses, filterParams, err := nodeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	maps.Copy(params, filterParams)
	// Group conditions bind BOTH the reached node and the origin, the
	// upstream shape; the origin tie keeps cross-group expansions out.
	clauses = appendGroupClause(clauses, params, groupIDs, "n")
	clauses = appendGroupClause(clauses, params, groupIDs, "origin")
	var b strings.Builder
	fmt.Fprintf(&b, `
UNWIND $bfs_origin_node_uuids AS origin_uuid
MATCH (origin {uuid: origin_uuid})-[:RELATES_TO|MENTIONS*1..%d]->(n:Entity)
WHERE n.group_id = origin.group_id`, maxSearchDepth)
	if len(clauses) > 0 {
		fmt.Fprintf(&b, "\nAND %s", strings.Join(clauses, " AND "))
	}
	b.WriteString(`
RETURN n.uuid AS uuid
LIMIT $limit`)
	return b.String(), params, nil
}

// qEpisodeFulltext is the episode BM25 statement: the fulltext call over
// the Episodic label, re-matched to the typed node so the group condition
// has an identifier to bind (search_utils.py:882-972).
const qEpisodeFulltext = `
CALL db.idx.fulltext.queryNodes('Episodic', $query)
YIELD node AS episode, score
MATCH (e:Episodic)
WHERE e.uuid = episode.uuid`

// qCommunityFulltext is the community BM25 statement head over the
// Community label (search_utils.py:973-1066).
const qCommunityFulltext = `
CALL db.idx.fulltext.queryNodes('Community', $query)
YIELD node AS c, score
WITH c, score`

// qCommunityVectorANN queries the Community name vector index: the same
// approximate shape as the node path over the Community label. Community
// similarity has no filter surface, so the approximate path is its only
// dispatch and the group membership condition is graph-key-redundant
// under routing.
const qCommunityVectorANN = `
CALL db.idx.vector.queryNodes('Community', 'name_embedding', $k, vecf32($search_vector))
YIELD node AS c, score
RETURN c.uuid AS uuid, score AS score`

// groupWhereClause renders the group membership condition of the community
// fulltext statement, whose upstream shape is a standalone WHERE clause
// rather than a conjunction appended to an existing one.
func groupWhereClause(params map[string]any, groupIDs []string) string {
	if len(groupIDs) == 0 {
		return ""
	}
	params["group_ids"] = groupIDs
	return "\nWHERE c.group_id IN $group_ids"
}

// NodeCandidates implements the node scope's retrieval methods.
func (s *FalkorSearcher) NodeCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64, filter *NodeSearchFilter) ([]Candidate, error) {
	switch method {
	case MethodBM25:
		return s.nodeBM25(ctx, q, limit, filter)
	case MethodCosineSimilarity:
		return s.nodeSimilarity(ctx, q, limit, minScore, filter)
	case MethodBFS:
		return s.nodeBFS(ctx, q, limit, filter)
	default:
		return nil, grapherr.NewValidationError(opNodeCandidates, fmt.Sprintf(
			"unknown node search method %d: pass MethodBM25, MethodCosineSimilarity or MethodBFS",
			uint8(method),
		))
	}
}

func (s *FalkorSearcher) nodeBM25(ctx context.Context, q Query, limit int, filter *NodeSearchFilter) ([]Candidate, error) {
	fulltext := buildFulltextQuery(q.Text, s.groupIDs)
	if fulltext == "" {
		return nil, nil
	}
	query, params, err := nodeFulltextStatement(limit, filter, s.groupIDs)
	if err != nil {
		return nil, err
	}
	params["query"] = fulltext
	rows, err := s.execQuery(ctx, query, params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows)
}

// nodeSimilarity routes between the approximate node index and the exact
// scan. The Entity name vector index is a readiness requirement, not a
// server capability, so the filter question alone decides: any set filter
// field keeps the exact scan, whose WHERE applies it server-side.
func (s *FalkorSearcher) nodeSimilarity(ctx context.Context, q Query, limit int, minScore float64, filter *NodeSearchFilter) ([]Candidate, error) {
	if Eligible(filter) {
		return s.vectorANN(ctx, qNodeVectorANN, q, limit, minScore)
	}
	query, params, err := nodeSimilarityStatement(filter, s.groupIDs)
	if err != nil {
		return nil, err
	}
	params["search_vector"] = q.Embedding
	params["min_score"] = minScore
	params["limit"] = limit
	rows, err := s.execQuery(ctx, query, params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows)
}

func (s *FalkorSearcher) nodeBFS(ctx context.Context, q Query, limit int, filter *NodeSearchFilter) ([]Candidate, error) {
	if len(q.BFSOriginNodeUUIDs) == 0 {
		return nil, nil
	}
	query, params, err := nodeBFSStatement(filter, s.groupIDs)
	if err != nil {
		return nil, err
	}
	params["bfs_origin_node_uuids"] = q.BFSOriginNodeUUIDs
	params["limit"] = limit
	rows, err := s.execQuery(ctx, query, params)
	if err != nil {
		return nil, err
	}
	return uuidsFromRows(rows)
}

// EpisodeCandidates implements the episode scope's fulltext-only
// retrieval; the scope carries no other method upstream
// (search.py:707-714).
func (s *FalkorSearcher) EpisodeCandidates(ctx context.Context, q Query, limit int) ([]Candidate, error) {
	fulltext := buildFulltextQuery(q.Text, s.groupIDs)
	if fulltext == "" {
		return nil, nil
	}
	params := map[string]any{"limit": limit}
	var b strings.Builder
	b.WriteString(qEpisodeFulltext)
	if len(s.groupIDs) > 0 {
		params["group_ids"] = s.groupIDs
		b.WriteString("\nAND e.group_id IN $group_ids")
	}
	b.WriteString(`
RETURN e.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`)
	params["query"] = fulltext
	rows, err := s.execQuery(ctx, b.String(), params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows)
}

// CommunityCandidates implements the community scope's fixed method pair:
// fulltext plus cosine similarity, no filter input
// (search.py:778-891).
func (s *FalkorSearcher) CommunityCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64) ([]Candidate, error) {
	switch method {
	case MethodBM25:
		return s.communityBM25(ctx, q, limit)
	case MethodCosineSimilarity:
		return s.communitySimilarity(ctx, q, limit, minScore)
	default:
		return nil, grapherr.NewValidationError(opCommunityCandidates, fmt.Sprintf(
			"unknown community search method %d: community retrieval is the fixed pair MethodBM25 + MethodCosineSimilarity",
			uint8(method),
		))
	}
}

func (s *FalkorSearcher) communityBM25(ctx context.Context, q Query, limit int) ([]Candidate, error) {
	fulltext := buildFulltextQuery(q.Text, s.groupIDs)
	if fulltext == "" {
		return nil, nil
	}
	params := map[string]any{"limit": limit}
	var b strings.Builder
	b.WriteString(qCommunityFulltext)
	b.WriteString(groupWhereClause(params, s.groupIDs))
	b.WriteString(`
RETURN c.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`)
	params["query"] = fulltext
	rows, err := s.execQuery(ctx, b.String(), params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows)
}

// communitySimilarity always takes the approximate Community vector
// index: communities take no filter input, so nothing can force the exact
// scan, and the group membership condition is graph-key-redundant under
// routing.
func (s *FalkorSearcher) communitySimilarity(ctx context.Context, q Query, limit int, minScore float64) ([]Candidate, error) {
	return s.vectorANN(ctx, qCommunityVectorANN, q, limit, minScore)
}

// ProductionScopeSearchers builds the per-call scope searchers over one
// graph view: every scope is served by one shared FalkorDB searcher bound
// to the call's group scope.
type ProductionScopeSearchers struct {
	exec       Executor
	view       View
	relVectors func() bool
}

// NewProductionScopeSearchers binds the factory to one view. A nil
// relVectorSupported reports unsupported, routing relationship similarity
// through the exact path.
func NewProductionScopeSearchers(exec Executor, view View, relVectorSupported func() bool) (*ProductionScopeSearchers, error) {
	if exec == nil {
		return nil, grapherr.NewValidationError(opEdgeCandidates, "cannot build the production scope searchers without an executor: pass the graph driver's dispatch adapter")
	}
	if view == nil {
		return nil, grapherr.NewValidationError(opEdgeCandidates, "cannot build the production scope searchers without a view: pass the graph view identifying the graph key to query")
	}
	if relVectorSupported == nil {
		relVectorSupported = func() bool { return false }
	}
	return &ProductionScopeSearchers{exec: exec, view: view, relVectors: relVectorSupported}, nil
}

// Searchers implements ScopeSearchers: one FalkorSearcher per call, serving
// all four scopes, bound to the normalized group list.
func (p *ProductionScopeSearchers) Searchers(groupIDs []string) (ScopeSearcherSet, error) {
	searcher, err := NewFalkorSearcher(p.exec, p.view, groupIDs, p.relVectors)
	if err != nil {
		return ScopeSearcherSet{}, err
	}
	return ScopeSearcherSet{
		Edge:      searcher,
		Node:      searcher,
		Community: searcher,
		Episode:   searcher,
	}, nil
}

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
func (p *ProductionEmbeddings) loadVectors(ctx context.Context, op, query string, uuids []string, vectorColumn string) (map[string][]float64, error) {
	if len(uuids) == 0 {
		return nil, nil //nolint:nilnil // no uuids is the valid empty vector map
	}
	rows, err := p.execQuery(ctx, op, query, map[string]any{"uuids": uuids})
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
	clientParams, err := driver.ToParams(params)
	if err != nil {
		return nil, err
	}
	return p.exec.Execute(ctx, p.view.GraphKey(), query, clientParams)
}

// NodeEmbeddingsByUUIDs loads Entity name vectors.
func (p *ProductionEmbeddings) NodeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	return p.loadVectors(ctx, opEmbeddingLoad, `
MATCH (n:Entity)
WHERE n.uuid IN $uuids
RETURN DISTINCT
n.uuid AS uuid,
n.name_embedding AS name_embedding`, uuids, "name_embedding")
}

// CommunityEmbeddingsByUUIDs loads Community name vectors.
func (p *ProductionEmbeddings) CommunityEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	return p.loadVectors(ctx, opEmbeddingLoad, `
MATCH (c:Community)
WHERE c.uuid IN $uuids
RETURN DISTINCT
c.uuid AS uuid,
c.name_embedding AS name_embedding`, uuids, "name_embedding")
}

// EdgeEmbeddingsByUUIDs loads RELATES_TO fact vectors. The undirected
// Entity bracket is the upstream projection; the relationship is located
// by its own uuid.
func (p *ProductionEmbeddings) EdgeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	return p.loadVectors(ctx, opEmbeddingLoad, `
MATCH (n:Entity)-[e:RELATES_TO]-(m:Entity)
WHERE e.uuid IN $uuids
RETURN DISTINCT
e.uuid AS uuid,
e.fact_embedding AS fact_embedding`, uuids, "fact_embedding")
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
		rows, err := p.execQuery(ctx, `
UNWIND $node_uuids AS node_uuid
MATCH (center:Entity {uuid: $center_uuid})-[:RELATES_TO]-(n:Entity {uuid: node_uuid})
RETURN 1 AS score, node_uuid AS uuid`, map[string]any{
			"node_uuids":  filtered,
			"center_uuid": centerNodeUUID,
		})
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
	clientParams, err := driver.ToParams(params)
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
	rows, err := p.execQuery(ctx, `
UNWIND $node_uuids AS node_uuid
MATCH (episode:Episodic)-[r:MENTIONS]->(n:Entity {uuid: node_uuid})
RETURN count(*) AS score, n.uuid AS uuid`, map[string]any{"node_uuids": nodeUUIDs})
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
	clientParams, err := driver.ToParams(params)
	if err != nil {
		return nil, err
	}
	return p.exec.Execute(ctx, p.view.GraphKey(), query, clientParams)
}
