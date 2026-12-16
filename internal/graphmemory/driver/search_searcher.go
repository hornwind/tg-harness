// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package driver

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

const opEdgeCandidates = "edge-candidates"

// Executor dispatches one Cypher statement to one graph key and returns
// the resulting rows as column-name-to-value maps. It mirrors the graph
// driver's dispatch seam: production wiring adapts the driver's client,
// tests substitute recording fakes. Parameters arrive already converted
// to the pinned client's safe shapes (null sentinel resolved, vectors
// widened), so an executor hands them to the client unchanged.
type Executor interface {
	Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error)
}

// View identifies the one graph a searcher queries: the concrete key for
// dispatch, readiness gating before every statement.
type View interface {
	GraphKey() string
	EnsureReady(ctx context.Context) error
}

// Route names a similarity query's execution path.
type Route uint8

const (
	// RouteExact is the filtered brute-force scan: match, score with the
	// cosine distance function, filter, order, limit.
	RouteExact Route = iota
	// RouteHNSW is the approximate vector index with k equal to the
	// caller's candidate budget; no filter can apply before its top-k.
	RouteHNSW
)

// similarityRoute selects the execution path of one similarity query: the
// approximate index only when the filter sets no field and, for
// relationship similarity, the server's relationship vector index is
// supported; any set filter field forces the exact scan, because the
// pinned server applies no filter before the vector index's top-k and no
// oversampling factor restores exact filtered parity.
func similarityRoute(filter search.Filter, relVectorSupported bool) Route {
	if search.Eligible(filter) && relVectorSupported {
		return RouteHNSW
	}
	return RouteExact
}

// SimilarityFromDistance converts a FalkorDB cosine distance (1 - cosine
// similarity, range [0, 2]) to the similarity scale the search surface
// exposes: (2 - distance) / 2. The transform is monotonic decreasing, so
// distance-ascending order equals similarity-descending order and a
// minimum-score filter may run after retrieval without changing the
// result set.
func SimilarityFromDistance(distance float64) float64 {
	return (2 - distance) / 2
}

// FalkorSearcher is the FalkorDB-backed search.Searcher bound to one graph
// view. The group-ID list is the caller's graph-scope routing input, not a
// filter: an empty list and the singleton [""] both normalize to "no
// group conditions" (the caller then holds the default graph's view),
// and any other list applies the group prefix and membership conditions
// against those group IDs.
type FalkorSearcher struct {
	exec       Executor
	view       View
	groupIDs   []string
	relVectors func() bool
}

// NewFalkorSearcher binds a searcher to one view. relVectorSupported is
// consulted per similarity query to route relationship similarity; a nil
// function reports unsupported, the safe direction that always takes the
// exact path.
func NewFalkorSearcher(exec Executor, view View, groupIDs []string, relVectorSupported func() bool) (*FalkorSearcher, error) {
	if exec == nil {
		return nil, grapherr.NewValidationError(opEdgeCandidates, "cannot build a searcher without an executor: pass the graph driver's dispatch adapter (or a test double)")
	}
	if view == nil {
		return nil, grapherr.NewValidationError(opEdgeCandidates, "cannot build a searcher without a view: pass the graph view identifying the graph key to query")
	}
	for _, groupID := range groupIDs {
		if err := models.ValidateGroupID(groupID); err != nil {
			return nil, err
		}
	}
	if relVectorSupported == nil {
		relVectorSupported = func() bool { return false }
	}
	return &FalkorSearcher{
		exec:       exec,
		view:       view,
		groupIDs:   normalizeSearchGroups(groupIDs),
		relVectors: relVectorSupported,
	}, nil
}

// normalizeSearchGroups applies the group rule the pinned recipe layer
// applies before any method call: an empty group-ID list and the
// singleton [""] list both mean "no group supplied", so no group
// conditions are applied and the search runs on the default graph. Any
// other list passes through verbatim. The consumer-side entry normalizes
// the same invariant before binding search groups; both copies enforce
// one rule.
func normalizeSearchGroups(groupIDs []string) []string {
	if len(groupIDs) == 0 || (len(groupIDs) == 1 && groupIDs[0] == "") {
		return nil
	}
	return groupIDs
}

// scopedGroups returns the group IDs every statement of this searcher
// filters on: on the shared default key the view's logical partition is
// mandatory, while dedicated graph keys keep the caller's routing input.
func (s *FalkorSearcher) scopedGroups() []string {
	if group, shared := sharedViewPartition(s.view); shared {
		return []string{group}
	}
	return s.groupIDs
}

func (s *FalkorSearcher) sharedKey() bool {
	_, shared := sharedViewPartition(s.view)
	return shared
}

// EdgeCandidates implements search.Searcher.
func (s *FalkorSearcher) EdgeCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if err := filter.Validate(); err != nil {
		return nil, err
	}
	if filter != nil && filter.NodeLabels != nil {
		if err := validateLabels(filter.NodeLabels); err != nil {
			return nil, err
		}
	}
	switch method {
	case search.MethodBM25:
		return s.edgeBM25(ctx, q, limit, filter)
	case search.MethodCosineSimilarity:
		return s.edgeSimilarity(ctx, q, limit, minScore, filter)
	case search.MethodBFS:
		return s.edgeBFS(ctx, q, limit, filter)
	default:
		return nil, grapherr.NewValidationError(opEdgeCandidates, fmt.Sprintf(
			"unknown search method %d: pass MethodBM25, MethodCosineSimilarity or MethodBFS",
			uint8(method),
		))
	}
}

// edgeBM25 runs the fulltext path: assemble the sanitized query, return
// early when it renders empty, then dispatch the scored statement.
func (s *FalkorSearcher) edgeBM25(ctx context.Context, q search.Query, limit int, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	groups := s.scopedGroups()
	fulltext := buildFulltextQuery(q.Text, groups)
	if fulltext == "" {
		return nil, nil
	}
	query, params, err := edgeFulltextStatement(limit, filter, groups)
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

// edgeSimilarity routes between the approximate index and the exact scan.
// The group membership condition is omitted on the approximate path: it
// is graph-key-redundant under routing, which keeps group-scoped
// ingestion dedup searches HNSW-eligible. On the shared default key the
// unfiltered index cannot apply the logical partition before top-k, so the
// exact scan carries the partition predicate instead.
func (s *FalkorSearcher) edgeSimilarity(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if !s.sharedKey() && similarityRoute(filter, s.relVectors()) == RouteHNSW {
		return s.edgeANN(ctx, q, limit, minScore)
	}
	return s.edgeExactSimilarity(ctx, q, limit, minScore, filter)
}

// qEdgeVectorANN queries the relationship vector index. The server
// returns at most k rows ordered by distance ascending with distance =
// 1 - cosine similarity; the score column is that raw distance, and the
// transformation to the similarity scale happens caller-side.
const qEdgeVectorANN = `
CALL db.idx.vector.queryRelationships('RELATES_TO', 'fact_embedding', $k, vecf32($search_vector))
YIELD relationship AS e, score
RETURN e.uuid AS uuid, score AS score`

// edgeANN runs the approximate path over the relationship vector index.
func (s *FalkorSearcher) edgeANN(ctx context.Context, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	return s.vectorANN(ctx, qEdgeVectorANN, q, limit, minScore)
}

// vectorANN dispatches one approximate vector-index statement: k equals
// the caller's candidate budget and the returned distances convert to
// ranked candidates.
func (s *FalkorSearcher) vectorANN(ctx context.Context, query string, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	rows, err := s.execQuery(ctx, query, map[string]any{"k": limit, "search_vector": q.Embedding})
	if err != nil {
		return nil, err
	}
	return annCandidates(rows, minScore)
}

// annCandidates converts approximate rows to ranked candidates: the
// server's score column is the raw cosine distance in distance-ascending
// row order, the transform to the similarity scale and the minimum-score
// filter run after retrieval (the transform is monotonic, so
// postfiltering cannot change which items qualify), and the stable sort
// preserves the server's distance order on ties.
func annCandidates(rows []map[string]any, minScore float64) ([]search.Candidate, error) {
	candidates, err := candidatesFromRows(rows)
	if err != nil {
		return nil, err
	}
	kept := make([]search.Candidate, 0, len(candidates))
	for _, candidate := range candidates {
		candidate.Score = SimilarityFromDistance(candidate.Score)
		if candidate.Score > minScore {
			kept = append(kept, candidate)
		}
	}
	slices.SortStableFunc(kept, func(a, b search.Candidate) int { return cmp.Compare(b.Score, a.Score) })
	return kept, nil
}

// execQuery runs one statement through the view: cancellation check,
// readiness gate, parameter conversion to the client-safe shapes, then
// dispatch on the view's graph key.
func (s *FalkorSearcher) execQuery(ctx context.Context, query string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opEdgeCandidates, err)
	}
	if err := s.view.EnsureReady(ctx); err != nil {
		return nil, err
	}
	clientParams, err := ToParams(params)
	if err != nil {
		return nil, err
	}
	return s.exec.Execute(ctx, s.view.GraphKey(), query, clientParams)
}

// candidatesFromRows maps uuid/score rows to candidates, preserving the
// server's row order (the statements already order by score descending).
func candidatesFromRows(rows []map[string]any) ([]search.Candidate, error) {
	candidates := make([]search.Candidate, 0, len(rows))
	for i, row := range rows {
		uuid, err := rowString(row, i)
		if err != nil {
			return nil, err
		}
		score, err := rowFloat(row, "score", i)
		if err != nil {
			return nil, err
		}
		candidates = append(candidates, search.Candidate{UUID: uuid, Score: score})
	}
	return candidates, nil
}

// uuidsFromRows maps uuid-only rows to zero-scored candidates (the BFS
// projection), preserving row order.
func uuidsFromRows(rows []map[string]any) ([]search.Candidate, error) {
	candidates := make([]search.Candidate, 0, len(rows))
	for i, row := range rows {
		uuid, err := rowString(row, i)
		if err != nil {
			return nil, err
		}
		candidates = append(candidates, search.Candidate{UUID: uuid})
	}
	return candidates, nil
}

func rowString(row map[string]any, index int) (string, error) {
	value, present := row["uuid"]
	if !present {
		return "", grapherr.NewValidationError(opEdgeCandidates, fmt.Sprintf(
			"search result row %d has no %q column: the statement's projection and the row reader disagree; report the full statement",
			index, "uuid",
		))
	}
	text, ok := value.(string)
	if !ok {
		return "", grapherr.NewValidationError(opEdgeCandidates, fmt.Sprintf(
			"search result row %d column %q is %T, not the expected string: the projection changed or the row reader is mismatched",
			index, "uuid", value,
		))
	}
	return text, nil
}

func rowFloat(row map[string]any, column string, index int) (float64, error) {
	value, present := row[column]
	if !present {
		return 0, grapherr.NewValidationError(opEdgeCandidates, fmt.Sprintf(
			"search result row %d has no %q column: the statement's projection and the row reader disagree; report the full statement",
			index, column,
		))
	}
	switch typed := value.(type) {
	case float64:
		return typed, nil
	case int64:
		return float64(typed), nil
	case int:
		return float64(typed), nil
	default:
		return 0, grapherr.NewValidationError(opEdgeCandidates, fmt.Sprintf(
			"search result row %d column %q is %T, not a number: the projection changed or the row reader is mismatched",
			index, column, value,
		))
	}
}

// maxSearchDepth is the fixed BFS depth of the search surface
// (MAX_SEARCH_DEPTH in graphiti_core/search/search_utils.py:67).
const maxSearchDepth = 3

// edgeBFSStatement assembles the breadth-first statement: expand from the
// origin UUIDs over RELATES_TO|MENTIONS up to the fixed depth, keep only
// RELATES_TO relationships (the path may traverse MENTIONS hops), then
// apply the filter and group conditions and return distinct edge UUIDs
// limited. The statement carries no score: BFS contributes order only.
func edgeBFSStatement(limit int, filter *search.EdgeSearchFilter, groupIDs []string) (string, map[string]any, error) {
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
func (s *FalkorSearcher) edgeBFS(ctx context.Context, q search.Query, limit int, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if len(q.BFSOriginNodeUUIDs) == 0 {
		return nil, nil
	}
	query, params, err := edgeBFSStatement(limit, filter, s.scopedGroups())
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
func edgeExactSimilarityStatement(limit int, minScore float64, filter *search.EdgeSearchFilter, groupIDs []string, sourceUUID, targetUUID string) (string, map[string]any, error) {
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
func (s *FalkorSearcher) edgeExactSimilarity(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	query, params, err := edgeExactSimilarityStatement(limit, minScore, filter, s.scopedGroups(), "", "")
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
