package bolt

import (
	"context"
	"maps"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Neo4j vector candidate operations. The exact form is the one the capability
// evidence recorded for the pinned server: a single statement streams every
// eligible candidate with its stored embedding, the eligibility predicates sit
// inside that statement, and the adapter scores the stream in Go. This
// provider keeps a fulltext index per relationship type but creates no vector
// index, so the native approximate family has nothing to query and no
// approximate statement text exists here.
//
// The statement carries no limit clause, for the same reason as on the other
// provider: the server cannot truncate before the caller's threshold is known,
// and a truncated eligible stream would silently narrow the ranking.
//
// Storage holds embeddings as plain float lists, so the projection reads them
// back as they were written.

const (
	// opNeo4jVector names the Neo4j vector candidate failures.
	opNeo4jVector = "neo4j-vector-candidates"
	// opNeo4jPipeline names the Neo4j pipeline similarity failures.
	opNeo4jPipeline = "neo4j-pipeline-queries"
)

const (
	// neo4jEntityVectorPattern matches the entity scope by typed identity: the
	// entity label is the kind component the partition predicate cannot
	// express.
	neo4jEntityVectorPattern = "MATCH (n:Entity)"
	// neo4jEntityVectorProjection returns the candidate identity and its
	// stored embedding, the two columns the scorer needs.
	neo4jEntityVectorProjection = "n.uuid AS uuid, n.name_embedding AS embedding"

	// neo4jFactVectorPattern matches the fact scope over the fixed endpoint
	// shape of the RELATES_TO kind: both endpoints are entities, so a
	// relationship between other kinds can never enter the scan.
	neo4jFactVectorPattern = "MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)"
	// neo4jFactVectorProjection returns the relationship identity and its
	// stored fact embedding.
	neo4jFactVectorProjection = "e.uuid AS uuid, e.fact_embedding AS embedding"

	// neo4jCommunityVectorPattern matches the community scope by typed
	// identity.
	neo4jCommunityVectorPattern = "MATCH (c:Community)"
	// neo4jCommunityVectorProjection returns the community identity and its
	// stored name embedding.
	neo4jCommunityVectorProjection = "c.uuid AS uuid, c.name_embedding AS embedding"
)

// neo4jAnnGate is this provider's release-gate evidence record. It stays a
// zero value until the gate publishes a measured run: dataset, filter shape,
// K, eligible exact oracle, accepted recall threshold, measured recall and
// measured latency.
var neo4jAnnGate annGateEvidence

// neo4jAnnAccepted is this provider's approximate-path acceptance switch.
// It is manual: nothing derives it from neo4jAnnGate, so flipping it
// before that record holds a measured run enables an unproved path. The engine
// then refuses the query rather than dispatching an exact scan under an
// approximate label.
var neo4jAnnAccepted = false

// neo4jVectorDialect implements vectorDialect with the Neo4j statement forms
// above. It is an independent implementation, not a configuration of the other
// provider's dialect: the two share the engine's scoring pipeline, never the
// query text.
type neo4jVectorDialect struct{}

// annAccepted reports this provider's approximate-path acceptance.
func (neo4jVectorDialect) annAccepted() bool { return neo4jAnnAccepted }

// nodeExactStatement assembles the entity exact scan.
func (neo4jVectorDialect) nodeExactStatement(partition SearchPartition, filter *search.NodeSearchFilter) (string, map[string]any, error) {
	clauses, filterParams, err := NodeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{}
	maps.Copy(params, filterParams)
	predicates := exactScanPredicates(params, partition, "n", clauses)
	return exactScanStatement(neo4jEntityVectorPattern, predicates, neo4jEntityVectorProjection), params, nil
}

// edgeExactStatement assembles the fact exact scan.
func (neo4jVectorDialect) edgeExactStatement(partition SearchPartition, filter *search.EdgeSearchFilter) (string, map[string]any, error) {
	clauses, filterParams, err := EdgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{}
	maps.Copy(params, filterParams)
	predicates := exactScanPredicates(params, partition, "e", clauses)
	return exactScanStatement(neo4jFactVectorPattern, predicates, neo4jFactVectorProjection), params, nil
}

// communityExactStatement assembles the community exact scan. The scope has no
// filter surface, so the partition predicate is its whole WHERE body.
func (neo4jVectorDialect) communityExactStatement(partition SearchPartition) (string, map[string]any) {
	params := map[string]any{}
	predicates := exactScanPredicates(params, partition, "c", nil)
	return exactScanStatement(neo4jCommunityVectorPattern, predicates, neo4jCommunityVectorProjection), params
}

// Neo4jVectorCandidates is the partition-bound Neo4j exact candidate set. One
// engine serves all three scopes because their statements differ only in the
// match pattern and the projection.
type Neo4jVectorCandidates struct {
	engine vectorEngine
}

// The engine fills the shared candidate seam; this assertion fails
// compilation if either side drifts.
var _ VectorCandidates = (*Neo4jVectorCandidates)(nil)

// NewNeo4jVectorCandidates binds the Neo4j exact vector engine to one
// partition of the configured database.
func NewNeo4jVectorCandidates(root *Root, partition SearchPartition) (*Neo4jVectorCandidates, error) {
	if err := validateVectorBinding(opNeo4jVector, root, partition); err != nil {
		return nil, err
	}
	return &Neo4jVectorCandidates{engine: vectorEngine{
		root:      root,
		partition: partition,
		dialect:   neo4jVectorDialect{},
	}}, nil
}

// EdgeCandidates implements the fact-scope similarity method.
func (c *Neo4jVectorCandidates) EdgeCandidates(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	return c.engine.EdgeCandidates(ctx, q, limit, minScore, filter)
}

// NodeCandidates implements the entity-scope similarity method.
func (c *Neo4jVectorCandidates) NodeCandidates(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	return c.engine.NodeCandidates(ctx, q, limit, minScore, filter)
}

// CommunityCandidates implements the community-scope similarity method.
func (c *Neo4jVectorCandidates) CommunityCandidates(ctx context.Context, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	return c.engine.CommunityCandidates(ctx, q, limit, minScore)
}

// Neo4jPipelineQueries serves the extraction pipeline's similarity lookup for
// one Neo4j partition. The lookup is group-scoped and filter-free, so it rides
// the exact entity scan and the partition predicate is its only eligibility
// condition.
type Neo4jPipelineQueries struct {
	similarityQueries
}

// The storage contract is satisfied structurally; this assertion fails
// compilation if the signature drifts from the seam the pipeline consumes.
var _ pipelineSimilarity = (*Neo4jPipelineQueries)(nil)

// NewNeo4jPipelineQueries binds the Neo4j vector engine and the entity
// hydration seam to the ingestion similarity lookup of one partition.
func NewNeo4jPipelineQueries(root *Root, partition SearchPartition, reader search.EntityReader) (*Neo4jPipelineQueries, error) {
	if err := validateVectorBinding(opNeo4jPipeline, root, partition); err != nil {
		return nil, err
	}
	if err := validateReader(opNeo4jPipeline, reader); err != nil {
		return nil, err
	}
	return &Neo4jPipelineQueries{similarityQueries: similarityQueries{
		engine: vectorEngine{
			root:      root,
			partition: partition,
			dialect:   neo4jVectorDialect{},
		},
		reader: reader,
	}}, nil
}
