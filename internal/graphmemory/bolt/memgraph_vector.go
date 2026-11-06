package bolt

import (
	"context"
	"maps"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Memgraph vector candidate operations. The exact form is the one the
// capability evidence recorded for the pinned server: a single statement
// streams every eligible candidate with its stored embedding, the eligibility
// predicates sit inside that statement, and the adapter scores the stream in
// Go. The server's native vector procedures are approximate paths and stay
// unused until a release gate accepts one; no approximate statement text
// exists here.
//
// The statement carries no limit clause. Every eligible row reaches the
// adapter, which is what makes the top-k a ranking decision rather than a
// storage decision: the server cannot truncate before the caller's threshold
// is known.
//
// Storage holds embeddings as plain float lists, so the projection reads them
// back as they were written; no vector wrapping function is involved on either
// side.

const (
	// opMemgraphVector names the Memgraph vector candidate failures.
	opMemgraphVector = "memgraph-vector-candidates"
	// opMemgraphPipeline names the Memgraph pipeline similarity failures.
	opMemgraphPipeline = "memgraph-pipeline-queries"
)

const (
	// memgraphEntityVectorPattern matches the entity scope by typed identity:
	// the entity label is the kind component the partition predicate cannot
	// express.
	memgraphEntityVectorPattern = "MATCH (n:Entity)"
	// memgraphEntityVectorProjection returns the candidate identity and its
	// stored embedding, the two columns the scorer needs.
	memgraphEntityVectorProjection = "n.uuid AS uuid, n.name_embedding AS embedding"

	// memgraphFactVectorPattern matches the fact scope over the fixed endpoint
	// shape of the RELATES_TO kind: both endpoints are entities, so a
	// relationship between other kinds can never enter the scan.
	memgraphFactVectorPattern = "MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)"
	// memgraphFactVectorProjection returns the relationship identity and its
	// stored fact embedding.
	memgraphFactVectorProjection = "e.uuid AS uuid, e.fact_embedding AS embedding"

	// memgraphCommunityVectorPattern matches the community scope by typed
	// identity.
	memgraphCommunityVectorPattern = "MATCH (c:Community)"
	// memgraphCommunityVectorProjection returns the community identity and its
	// stored name embedding.
	memgraphCommunityVectorProjection = "c.uuid AS uuid, c.name_embedding AS embedding"
)

// memgraphAnnGate is this provider's release-gate evidence record. It stays a
// zero value until the gate publishes a measured run: dataset, filter shape,
// K, eligible exact oracle, accepted recall threshold, measured recall and
// measured latency.
var memgraphAnnGate annGateEvidence

// memgraphAnnAccepted is this provider's approximate-path acceptance switch.
// It is manual: nothing derives it from memgraphAnnGate, so flipping it
// before that record holds a measured run enables an unproved path. The engine
// then refuses the query rather than dispatching an exact scan under an
// approximate label.
var memgraphAnnAccepted = false

// memgraphVectorDialect implements vectorDialect with the Memgraph statement
// forms above.
type memgraphVectorDialect struct{}

// annAccepted reports this provider's approximate-path acceptance.
func (memgraphVectorDialect) annAccepted() bool { return memgraphAnnAccepted }

// nodeExactStatement assembles the entity exact scan.
func (memgraphVectorDialect) nodeExactStatement(partition SearchPartition, filter *search.NodeSearchFilter) (string, map[string]any, error) {
	clauses, filterParams, err := NodeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{}
	maps.Copy(params, filterParams)
	predicates := exactScanPredicates(params, partition, "n", clauses)
	return exactScanStatement(memgraphEntityVectorPattern, predicates, memgraphEntityVectorProjection), params, nil
}

// edgeExactStatement assembles the fact exact scan.
func (memgraphVectorDialect) edgeExactStatement(partition SearchPartition, filter *search.EdgeSearchFilter) (string, map[string]any, error) {
	clauses, filterParams, err := EdgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{}
	maps.Copy(params, filterParams)
	predicates := exactScanPredicates(params, partition, "e", clauses)
	return exactScanStatement(memgraphFactVectorPattern, predicates, memgraphFactVectorProjection), params, nil
}

// communityExactStatement assembles the community exact scan. The scope has no
// filter surface, so the partition predicate is its whole WHERE body.
func (memgraphVectorDialect) communityExactStatement(partition SearchPartition) (string, map[string]any) {
	params := map[string]any{}
	predicates := exactScanPredicates(params, partition, "c", nil)
	return exactScanStatement(memgraphCommunityVectorPattern, predicates, memgraphCommunityVectorProjection), params
}

// MemgraphVectorCandidates is the partition-bound Memgraph exact candidate set.
// One engine serves all three scopes because their statements differ only in
// the match pattern and the projection.
type MemgraphVectorCandidates struct {
	engine vectorEngine
}

// The engine fills the shared candidate seam; this assertion fails
// compilation if either side drifts.
var _ VectorCandidates = (*MemgraphVectorCandidates)(nil)

// NewMemgraphVectorCandidates binds the Memgraph exact vector engine to one
// partition of the configured database.
func NewMemgraphVectorCandidates(root *Root, partition SearchPartition) (*MemgraphVectorCandidates, error) {
	if err := validateVectorBinding(opMemgraphVector, root, partition); err != nil {
		return nil, err
	}
	return &MemgraphVectorCandidates{engine: vectorEngine{
		root:      root,
		partition: partition,
		dialect:   memgraphVectorDialect{},
	}}, nil
}

// EdgeCandidates implements the fact-scope similarity method.
func (c *MemgraphVectorCandidates) EdgeCandidates(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	return c.engine.EdgeCandidates(ctx, q, limit, minScore, filter)
}

// NodeCandidates implements the entity-scope similarity method.
func (c *MemgraphVectorCandidates) NodeCandidates(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	return c.engine.NodeCandidates(ctx, q, limit, minScore, filter)
}

// CommunityCandidates implements the community-scope similarity method.
func (c *MemgraphVectorCandidates) CommunityCandidates(ctx context.Context, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	return c.engine.CommunityCandidates(ctx, q, limit, minScore)
}

// MemgraphPipelineQueries serves the extraction pipeline's similarity lookup
// for one Memgraph partition. The lookup is group-scoped and filter-free, so
// it rides the exact entity scan and the partition predicate is its only
// eligibility condition.
type MemgraphPipelineQueries struct {
	similarityQueries
}

// The storage contract is satisfied structurally; this assertion fails
// compilation if the signature drifts from the seam the pipeline consumes.
var _ pipelineSimilarity = (*MemgraphPipelineQueries)(nil)

// NewMemgraphPipelineQueries binds the Memgraph vector engine and the entity
// hydration seam to the ingestion similarity lookup of one partition.
func NewMemgraphPipelineQueries(root *Root, partition SearchPartition, reader search.EntityReader) (*MemgraphPipelineQueries, error) {
	if err := validateVectorBinding(opMemgraphPipeline, root, partition); err != nil {
		return nil, err
	}
	if err := validateReader(opMemgraphPipeline, reader); err != nil {
		return nil, err
	}
	return &MemgraphPipelineQueries{similarityQueries: similarityQueries{
		engine: vectorEngine{
			root:      root,
			partition: partition,
			dialect:   memgraphVectorDialect{},
		},
		reader: reader,
	}}, nil
}
