package search

import (
	"cmp"
	"context"
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opEdgeCandidates = "edge-candidates"

// Filter is the per-scope filters' shared predicate: AnySet reports
// whether any field of the scope's filter is set, which drives the
// exact/HNSW dispatch.
type Filter interface {
	AnySet() bool
}

// Eligible reports whether a similarity query may use the approximate
// index: the scope's filter sets no fields, leaving graph-key routing as
// the only scoping. A nil filter is eligible, and so is a typed nil
// pointer (no fields set). Group-ID scoping is graph-key routing, never a
// filter, so a group-scoped query stays eligible.
func Eligible(filter Filter) bool {
	if filter == nil {
		return true
	}
	return !filter.AnySet()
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

// Method enumerates the retrieval methods. Episode-mentions ranking is a
// reranker over bm25+cosine results upstream, not a retrieval method, so
// it does not appear here.
type Method uint8

const (
	MethodBM25 Method = iota
	MethodCosineSimilarity
	MethodBFS
)

// String names the method for error messages.
func (m Method) String() string {
	switch m {
	case MethodBM25:
		return "bm25"
	case MethodCosineSimilarity:
		return "cosine_similarity"
	case MethodBFS:
		return "bfs"
	default:
		return fmt.Sprintf("Method(%d)", uint8(m))
	}
}

// Query is the shared retrieval input: text drives BM25, the embedding
// drives cosine similarity, and the origin UUIDs drive BFS. Each method
// reads the fields it needs.
type Query struct {
	Text               string
	Embedding          []float32
	BFSOriginNodeUUIDs []string
}

// Candidate is one retrieved item with its similarity-scale score. BFS
// results carry no intrinsic score (Score 0); their ranking contribution
// is order alone, matching upstream.
type Candidate struct {
	UUID  string
	Score float64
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
func similarityRoute(filter Filter, relVectorSupported bool) Route {
	if Eligible(filter) && relVectorSupported {
		return RouteHNSW
	}
	return RouteExact
}

// Searcher executes candidate retrieval for the search methods on one
// graph. The concrete FalkorDB-backed implementation is FalkorSearcher;
// composition layers and tests substitute fakes. Implementations must be
// safe for concurrent use.
type Searcher interface {
	// EdgeCandidates retrieves up to limit scored edge candidates for one
	// method. limit is the caller's per-method candidate budget (the
	// upstream recipes pass twice the recipe limit; the HNSW path uses it
	// as k directly). minScore bounds similarity results only and is
	// applied after the distance-to-similarity transform. A nil filter
	// means no fields set. An empty sanitized fulltext query returns no
	// candidates without dispatching anything.
	EdgeCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64, filter *EdgeSearchFilter) ([]Candidate, error)
}

// Executor dispatches one Cypher statement to one graph key and returns
// the resulting rows as column-name-to-value maps. It mirrors the graph
// driver's dispatch seam: production wiring adapts the driver's client,
// tests substitute recording fakes. Parameters arrive already converted
// to the pinned client's safe shapes (null sentinel resolved, vectors
// widened), so an executor hands them to the client unchanged.
type Executor interface {
	Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error)
}

// View identifies the one graph a searcher queries. The driver's graph
// view satisfies it: the concrete key for dispatch, readiness gating
// before every statement.
type View interface {
	GraphKey() string
	EnsureReady(ctx context.Context) error
}

// FalkorSearcher is the FalkorDB-backed Searcher bound to one graph view.
// The group-ID list is the caller's graph-scope routing input, not a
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
// other list passes through verbatim.
func normalizeSearchGroups(groupIDs []string) []string {
	if len(groupIDs) == 0 || (len(groupIDs) == 1 && groupIDs[0] == "") {
		return nil
	}
	return groupIDs
}

// EdgeCandidates implements Searcher.
func (s *FalkorSearcher) EdgeCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64, filter *EdgeSearchFilter) ([]Candidate, error) {
	if err := filter.Validate(); err != nil {
		return nil, err
	}
	switch method {
	case MethodBM25:
		return s.edgeBM25(ctx, q, limit, filter)
	case MethodCosineSimilarity:
		return s.edgeSimilarity(ctx, q, limit, minScore, filter)
	case MethodBFS:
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
func (s *FalkorSearcher) edgeBM25(ctx context.Context, q Query, limit int, filter *EdgeSearchFilter) ([]Candidate, error) {
	fulltext := buildFulltextQuery(q.Text, s.groupIDs)
	if fulltext == "" {
		return nil, nil
	}
	query, params, err := edgeFulltextStatement(limit, filter, s.groupIDs)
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
// ingestion dedup searches HNSW-eligible.
func (s *FalkorSearcher) edgeSimilarity(ctx context.Context, q Query, limit int, minScore float64, filter *EdgeSearchFilter) ([]Candidate, error) {
	if similarityRoute(filter, s.relVectors()) == RouteHNSW {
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
func (s *FalkorSearcher) edgeANN(ctx context.Context, q Query, limit int, minScore float64) ([]Candidate, error) {
	return s.vectorANN(ctx, qEdgeVectorANN, q, limit, minScore)
}

// vectorANN dispatches one approximate vector-index statement: k equals
// the caller's candidate budget and the returned distances convert to
// ranked candidates.
func (s *FalkorSearcher) vectorANN(ctx context.Context, query string, q Query, limit int, minScore float64) ([]Candidate, error) {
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
func annCandidates(rows []map[string]any, minScore float64) ([]Candidate, error) {
	candidates, err := candidatesFromRows(rows)
	if err != nil {
		return nil, err
	}
	kept := make([]Candidate, 0, len(candidates))
	for _, candidate := range candidates {
		candidate.Score = SimilarityFromDistance(candidate.Score)
		if candidate.Score > minScore {
			kept = append(kept, candidate)
		}
	}
	slices.SortStableFunc(kept, func(a, b Candidate) int { return cmp.Compare(b.Score, a.Score) })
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
	clientParams, err := driver.ToParams(params)
	if err != nil {
		return nil, err
	}
	return s.exec.Execute(ctx, s.view.GraphKey(), query, clientParams)
}

// candidatesFromRows maps uuid/score rows to candidates, preserving the
// server's row order (the statements already order by score descending).
func candidatesFromRows(rows []map[string]any) ([]Candidate, error) {
	candidates := make([]Candidate, 0, len(rows))
	for i, row := range rows {
		uuid, err := rowString(row, i)
		if err != nil {
			return nil, err
		}
		score, err := rowFloat(row, "score", i)
		if err != nil {
			return nil, err
		}
		candidates = append(candidates, Candidate{UUID: uuid, Score: score})
	}
	return candidates, nil
}

// uuidsFromRows maps uuid-only rows to zero-scored candidates (the BFS
// projection), preserving row order.
func uuidsFromRows(rows []map[string]any) ([]Candidate, error) {
	candidates := make([]Candidate, 0, len(rows))
	for i, row := range rows {
		uuid, err := rowString(row, i)
		if err != nil {
			return nil, err
		}
		candidates = append(candidates, Candidate{UUID: uuid})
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
