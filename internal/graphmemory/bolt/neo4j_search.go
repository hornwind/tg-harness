package bolt

import (
	"context"
	"fmt"
	"maps"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Neo4j search adapters: the candidate operations of every non-vector scope
// for one group partition of the configured database, plus the factory that
// binds a partition.
//
// Backend lexical contract (Neo4j fulltext, Lucene). The identifiers are
// the accepted rows of the project decision record's lexical-deviation slot;
// see neo4j_deviations.go for the machine-checked register.
//
//	id                        | example                            | effect downstream
//	--------------------------+------------------------------------+------------------------------------------------------------
//	neo4j-operator-word       | raw AND                            | ParseException. The sanitizer's stopword list removes operator words, so none reaches the parser.
//	neo4j-group-field         | group_id:"g1"                      | Matches by tokenization, not by exact value. Group scope rides as a post-yield partition predicate instead.
//	neo4j-procedure-limit     | {limit: 5} options map             | Truncates the yield BEFORE downstream predicates. Every statement omits the options map and lets the Cypher limit run after the filters.
//	shared-tokenization       | C++ / O'Brien / foo(bar)           | Engines tokenize on non-alphanumerics, which the sanitizer already strips; the sanitized form needs no further escaping.
//	shared-token-budget       | 63 words with three groups         | The budget is client-side and counts group identifiers; a composition reaching it is never dispatched.
//
// Relationship fulltext is a first-class path on this provider, so the fact
// scope searches fact text directly through the relationship index. The other
// provider cannot index relationships and reaches fact text through a derived
// node projection instead; both match fact text, and they differ in the
// physical index layout and in the completion step that layout requires.

// Operations named by the Neo4j search failures.
const (
	opNeo4jSearch  = "neo4j-search"
	opNeo4jSupport = "neo4j-search-support"
	opNeo4jScopes  = "neo4j-scope-searchers"
)

// Neo4jSearcher implements the edge, node, community and episode candidate
// contracts for one partition. Every statement it dispatches carries that
// partition's predicate and typed identity predicates; the lexical
// statements follow the query forms proved on the pinned server, with the
// Lucene rendering in neo4j_fulltext.go.
type Neo4jSearcher struct {
	root      *Root
	partition SearchPartition
	// groups is the caller's normalized group list, the group-count term of
	// the empty-query budget: empty for the no-filter scope, one identifier
	// for a group-scoped call.
	groups []string
	vector VectorCandidates
}

// Compile-time proof that the searcher satisfies every consumer contract it
// serves.
var (
	_ search.Searcher           = (*Neo4jSearcher)(nil)
	_ search.NodeSearcher       = (*Neo4jSearcher)(nil)
	_ search.CommunitySearcher  = (*Neo4jSearcher)(nil)
	_ search.EpisodeSearcher    = (*Neo4jSearcher)(nil)
	_ search.EmbeddingReader    = (*Neo4jSearcher)(nil)
	_ search.NodeDistanceRanker = (*Neo4jSearcher)(nil)
	_ search.MentionCounter     = (*Neo4jSearcher)(nil)
)

// EdgeCandidates implements the edge-scope contract: lexical search over the
// relationship fulltext index, breadth-first expansion, and similarity
// through the vector seam when it is bound.
func (s *Neo4jSearcher) EdgeCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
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
			return nil, vectorSeamError(opNeo4jSearch)
		}
		return s.vector.EdgeCandidates(ctx, q, limit, minScore, filter)
	default:
		return nil, unknownMethodError(opNeo4jSearch, method)
	}
}

// NodeCandidates implements the node scope's retrieval methods.
func (s *Neo4jSearcher) NodeCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	switch method {
	case search.MethodBM25:
		return s.nodeLexical(ctx, q, limit, filter)
	case search.MethodBFS:
		return s.nodeBFS(ctx, q, limit, filter)
	case search.MethodCosineSimilarity:
		if s.vector == nil {
			return nil, vectorSeamError(opNeo4jSearch)
		}
		return s.vector.NodeCandidates(ctx, q, limit, minScore, filter)
	default:
		return nil, unknownMethodError(opNeo4jSearch, method)
	}
}

// CommunityCandidates implements the community scope's fixed method pair.
func (s *Neo4jSearcher) CommunityCandidates(ctx context.Context, method search.Method, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	switch method {
	case search.MethodBM25:
		return s.communityLexical(ctx, q, limit)
	case search.MethodCosineSimilarity:
		if s.vector == nil {
			return nil, vectorSeamError(opNeo4jSearch)
		}
		return s.vector.CommunityCandidates(ctx, q, limit, minScore)
	default:
		return nil, unknownMethodError(opNeo4jSearch, method)
	}
}

// EpisodeCandidates implements the episode scope's lexical retrieval.
func (s *Neo4jSearcher) EpisodeCandidates(ctx context.Context, q search.Query, limit int) ([]search.Candidate, error) {
	if s.queryIsEmpty(q) {
		return nil, nil
	}
	statement, params, err := Neo4jEpisodeFulltextStatement(RenderLuceneBody(SurvivingTokens(q.Text)), limit, s.partition)
	if err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opNeo4jSearch, statement, params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows, opNeo4jSearch)
}

// edgeLexical runs the fact-scope lexical path over the relationship index.
func (s *Neo4jSearcher) edgeLexical(ctx context.Context, q search.Query, limit int, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if s.queryIsEmpty(q) {
		return nil, nil
	}
	statement, params, err := Neo4jFactFulltextStatement(RenderLuceneBody(SurvivingTokens(q.Text)), limit, filter, s.partition)
	if err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opNeo4jSearch, statement, params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows, opNeo4jSearch)
}

// nodeLexical runs the node-scope lexical path.
func (s *Neo4jSearcher) nodeLexical(ctx context.Context, q search.Query, limit int, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	if s.queryIsEmpty(q) {
		return nil, nil
	}
	statement, params, err := Neo4jEntityFulltextStatement(RenderLuceneBody(SurvivingTokens(q.Text)), limit, filter, s.partition)
	if err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opNeo4jSearch, statement, params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows, opNeo4jSearch)
}

// communityLexical runs the community-scope lexical path.
func (s *Neo4jSearcher) communityLexical(ctx context.Context, q search.Query, limit int) ([]search.Candidate, error) {
	if s.queryIsEmpty(q) {
		return nil, nil
	}
	statement, params, err := Neo4jCommunityFulltextStatement(RenderLuceneBody(SurvivingTokens(q.Text)), limit, s.partition)
	if err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opNeo4jSearch, statement, params)
	if err != nil {
		return nil, err
	}
	return candidatesFromRows(rows, opNeo4jSearch)
}

// edgeBFS runs the breadth-first expansion. No caller origins return no
// candidates without dispatching anything: origin auto-seeding belongs to
// the executor above this adapter.
func (s *Neo4jSearcher) edgeBFS(ctx context.Context, q search.Query, limit int, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if len(q.BFSOriginNodeUUIDs) == 0 {
		return nil, nil
	}
	statement, params, err := Neo4jEdgeBFSStatement(limit, filter, s.partition)
	if err != nil {
		return nil, err
	}
	params["bfs_origin_node_uuids"] = q.BFSOriginNodeUUIDs
	rows, err := s.query(ctx, opNeo4jSearch, statement, params)
	if err != nil {
		return nil, err
	}
	return uuidCandidatesFromRows(rows, opNeo4jSearch)
}

// nodeBFS runs the node breadth-first expansion.
func (s *Neo4jSearcher) nodeBFS(ctx context.Context, q search.Query, limit int, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	if len(q.BFSOriginNodeUUIDs) == 0 {
		return nil, nil
	}
	statement, params, err := Neo4jNodeBFSStatement(limit, filter, s.partition)
	if err != nil {
		return nil, err
	}
	params["bfs_origin_node_uuids"] = q.BFSOriginNodeUUIDs
	rows, err := s.query(ctx, opNeo4jSearch, statement, params)
	if err != nil {
		return nil, err
	}
	return uuidCandidatesFromRows(rows, opNeo4jSearch)
}

// queryIsEmpty applies the pinned empty-query decision to this binding.
func (s *Neo4jSearcher) queryIsEmpty(q search.Query) bool {
	return QueryIsEmptyMirrored(q.Text, s.groups)
}

// query runs one statement on a fresh session, the only dispatch path of
// this adapter: the shared transport owns readiness, admission, the
// per-statement bound and the translation of execution failures.
func (s *Neo4jSearcher) query(ctx context.Context, op, cypher string, params map[string]any) ([]map[string]any, error) {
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

// Neo4jScopeSearchers binds one partition per call and serves every scope from
// a single searcher. Each call also binds a vector engine to the partition it
// resolved, so the similarity methods of every searcher set this factory
// produces are wired: one factory serves many partitions, and the engine's
// partition is part of its identity.
type Neo4jScopeSearchers struct {
	root *Root
}

// NewNeo4jScopeSearchers binds the factory to one transport root.
func NewNeo4jScopeSearchers(root *Root) (*Neo4jScopeSearchers, error) {
	if root == nil {
		return nil, grapherr.NewValidationError(opNeo4jScopes, "cannot build the Neo4j scope searchers without a transport root: pass the root the provider constructor returned")
	}
	return &Neo4jScopeSearchers{root: root}, nil
}

// Searchers implements the scope-searcher factory contract. The empty list
// and the singleton list holding the empty string both mean the reserved
// default partition, executed once; a single explicit group binds that
// group's partition. A list naming two or more groups is rejected, and this
// is the intended contract rather than a gap: group concatenation is
// provider-neutral and lives upstream, in the entry that routes each group
// to its own binding and concatenates the outcomes in caller order. A ranked
// statement here carries exactly one partition predicate, so binding a
// multi-group list would have to either fuse the group predicates into one
// ranked statement or silently serve only part of the request.
func (f *Neo4jScopeSearchers) Searchers(groupIDs []string) (search.ScopeSearcherSet, error) {
	partitions, err := ResolveSearchPartitions(groupIDs)
	if err != nil {
		return search.ScopeSearcherSet{}, err
	}
	if len(partitions) != 1 {
		return search.ScopeSearcherSet{}, grapherr.NewValidationError(opNeo4jScopes, fmt.Sprintf(
			"one search call requested %d group partitions: a searcher binding covers exactly one partition, and ranked statements never fuse group predicates. Route each group through its own binding and concatenate the results in group order", len(partitions)))
	}
	vector, err := NewNeo4jVectorCandidates(f.root, partitions[0])
	if err != nil {
		return search.ScopeSearcherSet{}, err
	}
	searcher := &Neo4jSearcher{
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
// partition, for the support statements whose patterns reference it inline.
func (s *Neo4jSearcher) partitionParams(extra map[string]any) map[string]any {
	params := make(map[string]any, len(extra)+1)
	maps.Copy(params, extra)
	bindPartition(params, s.partition)
	return params
}
