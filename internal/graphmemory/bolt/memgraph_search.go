package bolt

import (
	"context"
	"fmt"
	"maps"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Memgraph search adapters: the candidate operations of every non-vector
// scope for one group partition of the configured database, plus the
// factory that binds a partition.
//
// Backend lexical contract (Memgraph text search, Tantivy). The
// identifiers are the accepted rows of the project decision record's
// lexical-deviation slot; see memgraph_deviations.go for the machine-
// checked register.
//
//	id                  | example                                   | effect downstream
//	--------------------+-------------------------------------------+--------------------------------------------------------------
//	memgraph-all-field  | name:alpha                                | FAILS: Field does not exist. Every body renders as all:(...), so no property-qualified body is ever built.
//	memgraph-or-body    | (a | b)                                   | Not Tantivy syntax. The sanitized OR meaning is re-rendered as all:(a OR b) from the token list.
//	memgraph-default-limit | (no explicit limit)                     | The procedure default of 1000 truncates BEFORE predicates. Every statement passes an explicit window, and every lexical scope treats its window as an observation to complete, never as a bound.
//	memgraph-property-documents | one node matching two properties   | The node yields once per matching document. Each statement aggregates by identity keeping the maximum score, so a candidate occupies one position.
//	shared-tokenization | C++ / O'Brien / foo(bar)                  | Engines tokenize on non-alphanumerics, which the sanitizer already strips; the sanitized form needs no further escaping.
//	shared-token-budget | 63 words with three groups                | The budget is client-side and includes the group count; a composition reaching it is never dispatched.
//
// One structural fact decides the shape of the fact scope: this provider
// cannot create a relationship text index, so no relationship is lexically
// indexed. Every canonical RELATES_TO edge therefore carries a derived
// GraphMemoryFact node whose name, fact and group_id the fact_ft text index
// covers; the fact statement matches that projection natively and joins it
// back to the canonical edge by partition, relationship UUID, both exact
// endpoints and the reserved-label isolation predicate, and the edge filter
// surface runs inside that join. The fact text is what matches, so a fact
// whose source endpoint does not match is still reachable, and the live
// acceptance matrix verifies that coverage as a pass.
//
// The join cannot assume the native match set fits one procedure window, and
// no native lexical scope can assume its match set fits either, so every
// lexical scope completes its match set: each attempt reports its raw
// pre-filter document count, a count equal to the window discards the attempt
// and doubles the window, and only the unsaturated attempt supplies
// candidates. The other provider keeps its true relationship index and needs
// no such loop; the two dialects differ in physical index layout, not in
// fact-text coverage.

// Operations named by the Memgraph search failures.
const (
	opMemgraphSearch  = "memgraph-search"
	opMemgraphSupport = "memgraph-search-support"
	opMemgraphScopes  = "memgraph-scope-searchers"
)

// MemgraphSearcher implements the edge, node, community and episode
// candidate contracts for one partition. Every statement it dispatches
// carries that partition's predicate and typed identity predicates; the
// lexical statements follow the query forms proved on the pinned server,
// with the Tantivy rendering in memgraph_fulltext.go.
type MemgraphSearcher struct {
	root      *Root
	partition SearchPartition
	// groups is the caller's normalized group list. It is empty for the
	// no-filter scope and holds exactly one identifier for a group-scoped
	// call. It feeds the group-count term of the empty-query budget, which
	// counts supplied group identifiers even though group scope reaches the
	// server as a predicate.
	groups []string
	vector VectorCandidates
}

// Compile-time proof that the searcher satisfies every consumer contract it
// serves.
var (
	_ search.Searcher           = (*MemgraphSearcher)(nil)
	_ search.NodeSearcher       = (*MemgraphSearcher)(nil)
	_ search.CommunitySearcher  = (*MemgraphSearcher)(nil)
	_ search.EpisodeSearcher    = (*MemgraphSearcher)(nil)
	_ search.EmbeddingReader    = (*MemgraphSearcher)(nil)
	_ search.NodeDistanceRanker = (*MemgraphSearcher)(nil)
	_ search.MentionCounter     = (*MemgraphSearcher)(nil)
)

// EdgeCandidates implements the edge-scope contract: lexical search through
// the native fact index and its completion loop, breadth-first expansion
// through the traversal statement, and similarity through the vector seam when
// it is bound.
func (s *MemgraphSearcher) EdgeCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if err := filter.Validate(); err != nil {
		return nil, err
	}
	switch method {
	case search.MethodBM25:
		return s.edgeLexical(ctx, q, limit, filter)
	case search.MethodBFS:
		return s.edgeBFS(ctx, q, limit, filter)
	case search.MethodCosineSimilarity:
		if s.vector == nil {
			return nil, vectorSeamError(opMemgraphSearch)
		}
		return s.vector.EdgeCandidates(ctx, q, limit, minScore, filter)
	default:
		return nil, unknownMethodError(opMemgraphSearch, method)
	}
}

// NodeCandidates implements the node scope's retrieval methods.
func (s *MemgraphSearcher) NodeCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	switch method {
	case search.MethodBM25:
		return s.nodeLexical(ctx, q, limit, filter)
	case search.MethodBFS:
		return s.nodeBFS(ctx, q, limit, filter)
	case search.MethodCosineSimilarity:
		if s.vector == nil {
			return nil, vectorSeamError(opMemgraphSearch)
		}
		return s.vector.NodeCandidates(ctx, q, limit, minScore, filter)
	default:
		return nil, unknownMethodError(opMemgraphSearch, method)
	}
}

// CommunityCandidates implements the community scope's fixed method pair:
// lexical search plus similarity. The scope carries no filter surface, so
// its only predicate is the partition.
func (s *MemgraphSearcher) CommunityCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	switch method {
	case search.MethodBM25:
		return s.communityLexical(ctx, q, limit)
	case search.MethodCosineSimilarity:
		if s.vector == nil {
			return nil, vectorSeamError(opMemgraphSearch)
		}
		return s.vector.CommunityCandidates(ctx, q, limit, minScore)
	default:
		return nil, unknownMethodError(opMemgraphSearch, method)
	}
}

// EpisodeCandidates implements the episode scope's lexical retrieval, the
// scope's only method, through the shared native window completion loop.
func (s *MemgraphSearcher) EpisodeCandidates(ctx context.Context, q search.Query, limit int) ([]search.Candidate, error) {
	if err := lexicalLimitError("episode", limit); err != nil {
		return nil, err
	}
	if s.queryIsEmpty(q) {
		return nil, nil
	}
	statement, params, err := MemgraphEpisodeFulltextStatement(RenderTantivyBody(SurvivingTokens(q.Text)), limit, s.partition)
	if err != nil {
		return nil, err
	}
	return s.lexicalCompletion(ctx, "episode", statement, params, memgraphSearchLimit, limit)
}

// edgeLexical runs the fact-scope lexical path. The completion helper owns the
// window, the envelope decoding and the empty-query and limit decisions, so
// this adapter keeps no second copy of them.
func (s *MemgraphSearcher) edgeLexical(ctx context.Context, q search.Query, limit int, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	return s.factLexicalCompletion(ctx, q, limit, filter)
}

// nodeLexical runs the node-scope lexical path through the shared native
// window completion loop.
func (s *MemgraphSearcher) nodeLexical(ctx context.Context, q search.Query, limit int, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	if err := lexicalLimitError("entity", limit); err != nil {
		return nil, err
	}
	if s.queryIsEmpty(q) {
		return nil, nil
	}
	statement, params, err := MemgraphEntityFulltextStatement(RenderTantivyBody(SurvivingTokens(q.Text)), limit, filter, s.partition)
	if err != nil {
		return nil, err
	}
	return s.lexicalCompletion(ctx, "entity", statement, params, memgraphSearchLimit, limit)
}

// communityLexical runs the community-scope lexical path through the shared
// native window completion loop.
func (s *MemgraphSearcher) communityLexical(ctx context.Context, q search.Query, limit int) ([]search.Candidate, error) {
	if err := lexicalLimitError("community", limit); err != nil {
		return nil, err
	}
	if s.queryIsEmpty(q) {
		return nil, nil
	}
	statement, params, err := MemgraphCommunityFulltextStatement(RenderTantivyBody(SurvivingTokens(q.Text)), limit, s.partition)
	if err != nil {
		return nil, err
	}
	return s.lexicalCompletion(ctx, "community", statement, params, memgraphSearchLimit, limit)
}

// edgeBFS runs the breadth-first expansion. No caller origins return no
// candidates without dispatching anything: the origin auto-seeding belongs
// to the executor above this adapter, so self-seeding here would change the
// recipe's method fan-out.
func (s *MemgraphSearcher) edgeBFS(ctx context.Context, q search.Query, limit int, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if len(q.BFSOriginNodeUUIDs) == 0 {
		return nil, nil
	}
	statement, params, err := MemgraphEdgeBFSStatement(limit, filter, s.partition)
	if err != nil {
		return nil, err
	}
	params["bfs_origin_node_uuids"] = q.BFSOriginNodeUUIDs
	rows, err := s.query(ctx, opMemgraphSearch, statement, params)
	if err != nil {
		return nil, err
	}
	return uuidCandidatesFromRows(rows, opMemgraphSearch)
}

// nodeBFS runs the node breadth-first expansion.
func (s *MemgraphSearcher) nodeBFS(ctx context.Context, q search.Query, limit int, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	if len(q.BFSOriginNodeUUIDs) == 0 {
		return nil, nil
	}
	statement, params, err := MemgraphNodeBFSStatement(limit, filter, s.partition)
	if err != nil {
		return nil, err
	}
	params["bfs_origin_node_uuids"] = q.BFSOriginNodeUUIDs
	rows, err := s.query(ctx, opMemgraphSearch, statement, params)
	if err != nil {
		return nil, err
	}
	return uuidCandidatesFromRows(rows, opMemgraphSearch)
}

// queryIsEmpty applies the pinned empty-query decision to this binding: the
// caller's group list supplies the budget's group-count term.
func (s *MemgraphSearcher) queryIsEmpty(q search.Query) bool {
	return QueryIsEmptyMirrored(q.Text, s.groups)
}

// query runs one statement on a fresh session. It is the only dispatch path
// of this adapter: the shared transport owns readiness, admission, the
// per-statement bound and the translation of execution failures, so no
// statement here opens a session or sees a vendor error type.
func (s *MemgraphSearcher) query(ctx context.Context, op, cypher string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(op, err)
	}
	var rows []map[string]any
	err := s.root.withSession(ctx, op, func(ctx context.Context, session sessionHandle) error {
		var err error
		rows, err = session.runStatement(ctx, cypher, params)
		return err
	})
	if err != nil {
		return nil, err
	}
	return rows, nil
}

// MemgraphScopeSearchers binds one partition per call and serves every
// scope from a single searcher, the shape the FalkorDB adapter has. Each call
// also binds a vector engine to the partition it resolved, so the similarity
// methods of every searcher set this factory produces are wired: one factory
// serves many partitions, and the engine's partition is part of its identity.
type MemgraphScopeSearchers struct {
	root *Root
}

// NewMemgraphScopeSearchers binds the factory to one transport root.
func NewMemgraphScopeSearchers(root *Root) (*MemgraphScopeSearchers, error) {
	if root == nil {
		return nil, grapherr.NewValidationError(opMemgraphScopes, "cannot build the Memgraph scope searchers without a transport root: pass the root the provider constructor returned")
	}
	return &MemgraphScopeSearchers{root: root}, nil
}

// Searchers implements the scope-searcher factory contract. The empty list
// and the singleton list holding the empty string both mean the reserved
// default partition, executed once; a single explicit group binds that
// group's partition.
//
// A list naming two or more groups is rejected, and this is the intended
// contract rather than a gap: group concatenation is provider-neutral and
// lives upstream, in the entry that routes each group to its own binding and
// concatenates the outcomes in caller order. A ranked statement here carries
// exactly one partition predicate, so binding a multi-group list would have
// to either fuse the group predicates into one ranked statement or silently
// serve only part of the request.
func (f *MemgraphScopeSearchers) Searchers(groupIDs []string) (search.ScopeSearcherSet, error) {
	partitions, err := ResolveSearchPartitions(groupIDs)
	if err != nil {
		return search.ScopeSearcherSet{}, err
	}
	if len(partitions) != 1 {
		return search.ScopeSearcherSet{}, grapherr.NewValidationError(opMemgraphScopes, fmt.Sprintf(
			"one search call requested %d group partitions: a searcher binding covers exactly one partition, and ranked statements never fuse group predicates. Route each group through its own binding and concatenate the results in group order", len(partitions)))
	}
	vector, err := NewMemgraphVectorCandidates(f.root, partitions[0])
	if err != nil {
		return search.ScopeSearcherSet{}, err
	}
	searcher := &MemgraphSearcher{
		root:      f.root,
		partition: partitions[0],
		groups:    searchGroupsOf(groupIDs),
		vector:    vector,
	}
	return search.ScopeSearcherSet{
		Edge:      searcher,
		Node:      searcher,
		Community: searcher,
		Episode:   searcher,
	}, nil
}

// partitionParams assembles a parameter map carrying this binding's
// partition, for the support statements whose patterns reference it
// inline.
func (s *MemgraphSearcher) partitionParams(extra map[string]any) map[string]any {
	params := make(map[string]any, len(extra)+1)
	maps.Copy(params, extra)
	bindPartition(params, s.partition)
	return params
}
