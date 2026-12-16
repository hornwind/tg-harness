package driver

import (
	"context"
	"fmt"
	"maps"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// This file is the production wiring of the public search surface: the
// node, episode and community candidate retrieval on the shared FalkorDB
// searcher, plus the scope-searcher factory. Every statement is the pinned
// FalkorDB branch of the corresponding upstream retrieval function,
// projected down to the candidate columns; hydration stays with the entity
// reader seam.

const (
	opNodeCandidates      = "node-candidates"
	opCommunityCandidates = "community-candidates"
	opEpisodeCandidates   = "episode-candidates"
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
func nodeFulltextStatement(limit int, filter *search.NodeSearchFilter, groupIDs []string) (string, map[string]any, error) {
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
func nodeSimilarityStatement(filter *search.NodeSearchFilter, groupIDs []string) (string, map[string]any, error) {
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
func nodeBFSStatement(filter *search.NodeSearchFilter, groupIDs []string) (string, map[string]any, error) {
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
func (s *FalkorSearcher) NodeCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	if filter != nil && filter.NodeLabels != nil {
		if err := validateLabels(filter.NodeLabels); err != nil {
			return nil, err
		}
	}
	switch method {
	case search.MethodBM25:
		return s.nodeBM25(ctx, q, limit, filter)
	case search.MethodCosineSimilarity:
		return s.nodeSimilarity(ctx, q, limit, minScore, filter)
	case search.MethodBFS:
		return s.nodeBFS(ctx, q, limit, filter)
	default:
		return nil, grapherr.NewValidationError(opNodeCandidates, fmt.Sprintf(
			"unknown node search method %d: pass MethodBM25, MethodCosineSimilarity or MethodBFS",
			uint8(method),
		))
	}
}

func (s *FalkorSearcher) nodeBM25(ctx context.Context, q search.Query, limit int, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	groups := s.scopedGroups()
	fulltext := buildFulltextQuery(q.Text, groups)
	if fulltext == "" {
		return nil, nil
	}
	query, params, err := nodeFulltextStatement(limit, filter, groups)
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
// field keeps the exact scan, whose WHERE applies it server-side. On the
// shared default key the approximate index cannot apply the logical
// partition before its top-k, so that key always takes the exact scan.
func (s *FalkorSearcher) nodeSimilarity(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	groups := s.scopedGroups()
	if !s.sharedKey() && search.Eligible(filter) {
		return s.vectorANN(ctx, qNodeVectorANN, q, limit, minScore)
	}
	query, params, err := nodeSimilarityStatement(filter, groups)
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

func (s *FalkorSearcher) nodeBFS(ctx context.Context, q search.Query, limit int, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	if len(q.BFSOriginNodeUUIDs) == 0 {
		return nil, nil
	}
	query, params, err := nodeBFSStatement(filter, s.scopedGroups())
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
func (s *FalkorSearcher) EpisodeCandidates(ctx context.Context, q search.Query, limit int) ([]search.Candidate, error) {
	groups := s.scopedGroups()
	fulltext := buildFulltextQuery(q.Text, groups)
	if fulltext == "" {
		return nil, nil
	}
	params := map[string]any{"limit": limit}
	var b strings.Builder
	b.WriteString(qEpisodeFulltext)
	if len(groups) > 0 {
		params["group_ids"] = groups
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
func (s *FalkorSearcher) CommunityCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	switch method {
	case search.MethodBM25:
		return s.communityBM25(ctx, q, limit)
	case search.MethodCosineSimilarity:
		return s.communitySimilarity(ctx, q, limit, minScore)
	default:
		return nil, grapherr.NewValidationError(opCommunityCandidates, fmt.Sprintf(
			"unknown community search method %d: community retrieval is the fixed pair MethodBM25 + MethodCosineSimilarity",
			uint8(method),
		))
	}
}

func (s *FalkorSearcher) communityBM25(ctx context.Context, q search.Query, limit int) ([]search.Candidate, error) {
	groups := s.scopedGroups()
	fulltext := buildFulltextQuery(q.Text, groups)
	if fulltext == "" {
		return nil, nil
	}
	params := map[string]any{"limit": limit}
	var b strings.Builder
	b.WriteString(qCommunityFulltext)
	b.WriteString(groupWhereClause(params, groups))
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

// qCommunitySimilarity is the exact community cosine scan used on the
// shared default key, where the unfiltered Community vector index cannot
// apply the logical partition before its top-k.
const qCommunitySimilarity = `
MATCH (c:Community)
WHERE c.group_id IN $group_ids
WITH c, (2 - vec.cosineDistance(c.name_embedding, vecf32($search_vector)))/2 AS score
WHERE score > $min_score
RETURN c.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`

// communitySimilarity takes the approximate Community vector index on a
// dedicated key: communities take no filter input, so nothing can force
// the exact scan, and the group membership condition is graph-key-redundant
// under routing. On the shared default key it uses the exact scan with the
// view's partition predicate instead. A call whose active recipes consume no
// vector leaves the query embedding at the zero vector, the search entry's
// no-embedding signal. Cosine distance against a zero vector is undefined:
// the server answers a non-finite distance the pinned client cannot parse,
// which would fail the whole community search. No candidate can survive a
// non-finite similarity anyway, so the arm returns empty without dispatching.
func (s *FalkorSearcher) communitySimilarity(ctx context.Context, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	if zeroEmbedding(q.Embedding) {
		return nil, nil
	}
	if !s.sharedKey() {
		return s.vectorANN(ctx, qCommunityVectorANN, q, limit, minScore)
	}
	params := map[string]any{
		"group_ids":     s.scopedGroups(),
		"search_vector": q.Embedding,
		"min_score":     minScore,
		"limit":         limit,
	}
	rows, err := s.execQuery(ctx, qCommunitySimilarity, params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows)
}

// zeroEmbedding reports whether a query vector carries no direction: every
// component is zero, the shape the search entry uses when no active scope
// asked for an embedding. Nil and empty slices are covered too: they carry
// no direction either, so this predicate answers them instead of letting
// the parameter layer reject them (no production caller supplies one).
func zeroEmbedding(vector []float32) bool {
	for _, value := range vector {
		if value != 0 {
			return false
		}
	}
	return true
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

// Searchers implements search.ScopeSearchers: one FalkorSearcher per call,
// serving all four scopes, bound to the normalized group list.
func (p *ProductionScopeSearchers) Searchers(groupIDs []string) (search.ScopeSearcherSet, error) {
	searcher, err := NewFalkorSearcher(p.exec, p.view, groupIDs, p.relVectors)
	if err != nil {
		return search.ScopeSearcherSet{}, err
	}
	return search.ScopeSearcherSet{
		Edge:      searcher,
		Node:      searcher,
		Community: searcher,
		Episode:   searcher,
	}, nil
}
