package bolt

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Vector candidate operations shared by both providers. Each provider owns
// its exact statement text in its own dialect file; this file owns the
// scoring pipeline, the single-statement scan, the route decision and the
// ingestion-dedup similarity seam both providers build on.
//
// The exact path on these providers is the client-side form the capability
// evidence recorded: one statement streams every eligible candidate with its
// stored embedding, and the adapter scores that stream in Go. No vector index
// exists on either provider, so no cosine metric is pinned here or anywhere
// else in this package; an approximate path may only appear once a release
// gate accepts one, and until then every similarity query routes exact.
//
// Scoring contract: raw cosine in float64 over widened vectors, exposed as
// (1 + raw cosine) / 2, so identical vectors score 1, orthogonal 0.5 and
// opposed 0. A candidate is kept only when its score is strictly greater than
// the caller's minimum, the survivors keep a stable descending order, and the
// caller's limit is applied last, over survivors.
//
// Nothing provider-specific belongs in this file, and no vector content is
// ever logged: a log line may name a record identity, never its components.

const opVectorCandidates = "bolt-vector-candidates"

// annGateEvidence is the record a provider's release gate fills before that
// provider's approximate vector path may be enabled: the published dataset,
// the filter shape it was measured under, the K it retrieved, the reference
// to the eligible exact oracle it was scored against, the accepted recall
// threshold, the measured recall and the measured latency. Every field stays
// unset until the gate runs, and an unset record means the path is unproven.
type annGateEvidence struct {
	dataset                 string
	filterShape             string
	k                       int
	eligibleExactOracle     string
	acceptedRecallThreshold float64
	measuredRecall          float64
	measuredLatency         time.Duration
}

// vectorRouteKind names the execution path of one similarity query.
type vectorRouteKind uint8

const (
	routeVectorExact vectorRouteKind = iota
	routeVectorANN
)

// vectorRoute selects one similarity query's path: the approximate index only
// when the provider's gate acceptance holds AND the scope's filter sets no
// field. A set filter field always forces the exact scan, because the
// approximate path applies no filter before its top-k, so a filtered
// approximate query would filter an already truncated window. Acceptance is
// false on every provider today, so every query routes exact.
func vectorRoute(dialect vectorDialect, filter search.Filter) vectorRouteKind {
	if dialect.annAccepted() && search.Eligible(filter) {
		return routeVectorANN
	}
	return routeVectorExact
}

// normalizedScore converts a raw cosine in [-1, 1] to the exposed similarity
// scale: (1 + raw cosine) / 2. Identical vectors map to 1, orthogonal to 0.5,
// opposed to 0. Thresholds compare strictly on this scale.
func normalizedScore(rawCosine float64) float64 {
	return (1 + rawCosine) / 2
}

// cosine computes the raw cosine of two vectors of equal length. A zero-norm
// vector on either side scores as orthogonal: the choice is deterministic and
// keeps a stored zero vector from turning the ranking into NaN. Lengths must
// already agree; the scan rejects a mismatched row before scoring.
func cosine(a, b []float64) float64 {
	var dot, aSquared, bSquared float64
	for i := range a {
		dot += a[i] * b[i]
		aSquared += a[i] * a[i]
		bSquared += b[i] * b[i]
	}
	if aSquared == 0 || bSquared == 0 {
		return 0
	}
	return dot / (math.Sqrt(aSquared) * math.Sqrt(bSquared))
}

// widenVector converts a query embedding to the float64 arithmetic the score
// is computed in. The widening is exact, so the score never depends on the
// storage width.
func widenVector(vector []float32) []float64 {
	widened := make([]float64, len(vector))
	for i, value := range vector {
		widened[i] = float64(value)
	}
	return widened
}

// vectorScanRow is one eligible candidate with the stored embedding the
// statement projected for it.
type vectorScanRow struct {
	UUID      string
	Embedding []float64
}

// validateScoredVector rejects a stored vector the scorer cannot use: a width
// that disagrees with the query means the record was written under another
// embedding configuration, and a non-finite component would poison the whole
// ranking. Both are malformed records, rejected instead of skipped or scored.
func validateScoredVector(op string, row vectorScanRow, width int) error {
	if len(row.Embedding) != width {
		return grapherr.NewValidationError(op, fmt.Sprintf(
			"the stored embedding of candidate %s carries %d components while the query carries %d: the record is malformed, so it is rejected instead of scored. Re-embed the record at the configured width and retry the search",
			row.UUID, len(row.Embedding), width))
	}
	for _, value := range row.Embedding {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"the stored embedding of candidate %s carries a non-finite component: the record is malformed, so it is rejected instead of scored. Re-embed the record and retry the search",
				row.UUID))
		}
	}
	return nil
}

// scoreVectorCandidates scores the complete eligible stream against the
// widened query vector: strict minimum-score exclusion, stable descending
// order, then the caller's limit. The caller has already excluded a
// non-positive limit. Every row is scored regardless of the limit, so no
// candidate can be dropped before its score is known.
func scoreVectorCandidates(op string, rows []vectorScanRow, query []float64, minScore float64, limit int) ([]search.Candidate, error) {
	scored := make([]search.Candidate, 0, len(rows))
	for _, row := range rows {
		if err := validateScoredVector(op, row, len(query)); err != nil {
			return nil, err
		}
		if score := normalizedScore(cosine(query, row.Embedding)); score > minScore {
			scored = append(scored, search.Candidate{UUID: row.UUID, Score: score})
		}
	}
	slices.SortStableFunc(scored, func(a, b search.Candidate) int {
		return cmp.Compare(b.Score, a.Score)
	})
	return scored[:min(limit, len(scored))], nil
}

// exactScanPredicates assembles one exact scan's predicate list: the binding's
// partition first, then the scope's filter clauses. The partition value is the
// only value bound here; every filter clause binds its own parameters.
func exactScanPredicates(params map[string]any, partition SearchPartition, bound string, filterClauses []string) []string {
	return slices.Concat([]string{PartitionPredicate(params, partition, bound)}, filterClauses)
}

// exactScanStatement assembles one exact similarity scan from its match
// pattern, the eligibility predicates that scope it and the projection. The
// statement carries no limit clause by construction: it returns every
// eligible row, and the adapter truncates only after scoring, so no candidate
// cap can drop a row before it is scored.
func exactScanStatement(pattern string, predicates []string, projection string) string {
	var b strings.Builder
	b.WriteString(pattern)
	_, _ = fmt.Fprintf(&b, "\nWHERE %s", strings.Join(predicates, " AND "))
	_, _ = fmt.Fprintf(&b, "\nRETURN %s", projection)
	return b.String()
}

// vectorDialect is the provider-owned surface of the vector engine: the exact
// statement forms, whose literals follow each provider's pinned-version
// evidence record, and the release-gate acceptance of that provider's
// approximate path. The engine owns scoring, ordering, thresholds and
// truncation for both providers.
type vectorDialect interface {
	// nodeExactStatement assembles the entity exact scan: the partition
	// predicate, the typed entity match and the node filter clauses inside
	// the statement, projecting uuid and the stored name embedding.
	nodeExactStatement(partition SearchPartition, filter *search.NodeSearchFilter) (string, map[string]any, error)
	// edgeExactStatement assembles the fact exact scan over typed entity
	// endpoints with the full edge filter surface inside the statement,
	// projecting uuid and the stored fact embedding.
	edgeExactStatement(partition SearchPartition, filter *search.EdgeSearchFilter) (string, map[string]any, error)
	// communityExactStatement assembles the community exact scan: the typed
	// community match and the partition predicate alone, because the scope
	// has no filter surface.
	communityExactStatement(partition SearchPartition) (string, map[string]any)
	// annAccepted reports whether this provider's approximate path passed its
	// release gate. It is false until that provider's gate evidence record is
	// filled and its measured path ships.
	annAccepted() bool
}

// vectorEngine executes one provider's exact candidate operations bound to one
// partition of the configured database. One candidate operation dispatches
// exactly one statement: the statement evaluates eligibility (partition, typed
// identity and filters), and the adapter decodes, scores, thresholds, orders
// and truncates its complete result. Those two together are the declared
// observation point, so a mutation committed after the statement was
// dispatched cannot reach the returned set, and no second read is issued.
type vectorEngine struct {
	root      *Root
	partition SearchPartition
	dialect   vectorDialect
}

// validateVectorBinding rejects a binding the engine cannot serve before any
// statement exists: the transport root owns readiness and the configured
// vector width, and the partition is the statement's only scope.
func validateVectorBinding(op string, root *Root, partition SearchPartition) error {
	if root == nil {
		return grapherr.NewValidationError(op, "cannot bind the vector candidate engine without a transport root: pass the root the provider constructor returned")
	}
	if partition.GroupID == "" {
		return grapherr.NewValidationError(op, "cannot bind the vector candidate engine to an empty partition: resolve the caller's group scope first, because an empty partition would leave the statement's scope ambiguous")
	}
	return nil
}

// validateReader rejects a similarity lookup without the entity hydration seam
// it returns through.
func validateReader(op string, reader search.EntityReader) error {
	if reader == nil {
		return grapherr.NewValidationError(op, "cannot bind the pipeline similarity lookup without an entity reader: pass the reader that hydrates candidate UUIDs into stored entities")
	}
	return nil
}

// checkVectorContext rejects a call whose caller already gave up, before any
// dispatch.
func checkVectorContext(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opVectorCandidates, err)
	}
	return nil
}

// requireExactRoute confirms the query takes the exact path. No approximate
// statement exists in this package, so a query routed approximate means a
// provider's gate acceptance was flipped without the measured path that
// justifies it; failing loudly keeps the accepted path and the dispatched path
// the same one.
func requireExactRoute(dialect vectorDialect, filter search.Filter) error {
	if vectorRoute(dialect, filter) == routeVectorExact {
		return nil
	}
	return grapherr.QueryError(opVectorCandidates, errors.New(
		"the approximate vector path is marked accepted but this adapter carries no measured approximate statement: keep the acceptance false until the gated query text ships with its published evidence"))
}

// scan runs one statement through a fresh session and decodes every result
// row. It is the only dispatch path of the engine, which is what makes one
// candidate operation one dispatch. A statement failure or an interrupted
// stream discards the rows already decoded and fails classified; it never
// returns a truncated result as success.
func (v *vectorEngine) scan(ctx context.Context, statement string, params map[string]any) ([]vectorScanRow, error) {
	var rows []vectorScanRow
	err := v.root.withSession(ctx, opVectorCandidates, func(ctx context.Context, session sessionHandle) error {
		records, err := session.runStatement(ctx, statement, params)
		if err != nil {
			return err
		}
		decoded := make([]vectorScanRow, 0, len(records))
		for i, record := range records {
			uuid, err := rowUUID(record, i, opVectorCandidates)
			if err != nil {
				return err
			}
			embedding, stored, err := rowFloatVector(record, "embedding", i, opVectorCandidates)
			if err != nil {
				return err
			}
			if !stored {
				return grapherr.NewValidationError(opVectorCandidates, fmt.Sprintf(
					"candidate %s was selected by the scan but carries no stored embedding, so it cannot be scored: the record is malformed. Re-embed the record and retry the search", uuid))
			}
			decoded = append(decoded, vectorScanRow{UUID: uuid, Embedding: embedding})
		}
		rows = decoded
		return nil
	})
	if err != nil {
		return nil, vectorScanFailure(err)
	}
	return rows, nil
}

// vectorScanFailure keeps the transport's classification of an interrupted
// scan and adds what the caller needs to know: no candidate is returned, and
// the rows already read are discarded. Exhaustion therefore never reads as an
// empty or short result set.
func vectorScanFailure(err error) error {
	classified, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		return grapherr.QueryError(opVectorCandidates, err)
	}
	switch classified.Kind {
	case grapherr.KindQuery, grapherr.KindCancelled, grapherr.KindTransport:
		return &grapherr.Error{
			Kind:   classified.Kind,
			Op:     opVectorCandidates,
			Detail: "the exact vector scan was dispatched and did not complete, so no candidates are returned and the rows read so far are discarded: the result is not a silently truncated set. Retry the search, and widen or relax the bound if it expires again",
			Cause:  err,
		}
	default:
		return err
	}
}

// NodeCandidates implements the entity-scope similarity method: validate the
// query, route, then the exact scan and the shared scoring pipeline.
func (v *vectorEngine) NodeCandidates(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.NodeSearchFilter) ([]search.Candidate, error) {
	if err := checkVectorContext(ctx); err != nil {
		return nil, err
	}
	if err := embedder.CheckQuery(q.Embedding, v.root.VectorDimension()); err != nil {
		return nil, err
	}
	if err := requireExactRoute(v.dialect, filter); err != nil {
		return nil, err
	}
	statement, params, err := v.dialect.nodeExactStatement(v.partition, filter)
	if err != nil {
		return nil, err
	}
	return v.run(ctx, statement, params, q.Embedding, minScore, limit)
}

// EdgeCandidates implements the fact-scope similarity method. The edge filter
// surface is validated before any query text is built.
func (v *vectorEngine) EdgeCandidates(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if err := checkVectorContext(ctx); err != nil {
		return nil, err
	}
	if err := filter.Validate(); err != nil {
		return nil, err
	}
	if err := embedder.CheckQuery(q.Embedding, v.root.VectorDimension()); err != nil {
		return nil, err
	}
	if err := requireExactRoute(v.dialect, filter); err != nil {
		return nil, err
	}
	statement, params, err := v.dialect.edgeExactStatement(v.partition, filter)
	if err != nil {
		return nil, err
	}
	return v.run(ctx, statement, params, q.Embedding, minScore, limit)
}

// CommunityCandidates implements the community-scope similarity method. The
// scope carries no filter surface by contract, so its only eligibility
// predicate is the partition.
func (v *vectorEngine) CommunityCandidates(ctx context.Context, q search.Query, limit int, minScore float64) ([]search.Candidate, error) {
	if err := checkVectorContext(ctx); err != nil {
		return nil, err
	}
	if err := embedder.CheckQuery(q.Embedding, v.root.VectorDimension()); err != nil {
		return nil, err
	}
	if err := requireExactRoute(v.dialect, nil); err != nil {
		return nil, err
	}
	statement, params := v.dialect.communityExactStatement(v.partition)
	return v.run(ctx, statement, params, q.Embedding, minScore, limit)
}

// run dispatches one exact statement and scores its complete result.
// A non-positive limit returns no candidates without dispatching anything,
// which is what a server-side zero limit would mean: the caller asked for no
// result, so no scan is spent producing one.
func (v *vectorEngine) run(ctx context.Context, statement string, params map[string]any, query []float32, minScore float64, limit int) ([]search.Candidate, error) {
	if limit <= 0 {
		return nil, nil
	}
	rows, err := v.scan(ctx, statement, params)
	if err != nil {
		return nil, err
	}
	return scoreVectorCandidates(opVectorCandidates, rows, widenVector(query), minScore, limit)
}

// pipelineSimilarity mirrors the similarity member of the extraction
// pipeline's queries seam. That seam is an unexported interface in the package
// that consumes it and is satisfied structurally, so the signature is
// restated here and both provider types assert it at compile time.
type pipelineSimilarity interface {
	NodeSimilarity(ctx context.Context, vector []float32, limit int, minScore float64) ([]models.EntityNode, error)
}

// similarityQueries serves that lookup for one partition: the exact entity
// scan without filter fields, then hydration through the entity reader.
type similarityQueries struct {
	engine vectorEngine
	reader search.EntityReader
}

// NodeSimilarity returns the stored entities most similar to the query vector:
// the exact entity scan under the partition predicate and the typed entity
// match alone (the dedup lookup is group-scoped and sets no filter fields),
// strict minimum-score exclusion, descending order and the limit, then
// hydration in candidate order. Readers return entities in any order, so the
// scored candidate sequence drives the result order.
func (q *similarityQueries) NodeSimilarity(ctx context.Context, vector []float32, limit int, minScore float64) ([]models.EntityNode, error) {
	candidates, err := q.engine.NodeCandidates(ctx, search.Query{Embedding: vector}, limit, minScore, nil)
	if err != nil {
		return nil, err
	}
	if len(candidates) == 0 {
		return nil, nil
	}
	uuids := make([]string, len(candidates))
	for i, candidate := range candidates {
		uuids[i] = candidate.UUID
	}
	stored, err := q.reader.NodesByUUIDs(ctx, uuids)
	if err != nil {
		return nil, err
	}
	byUUID := make(map[string]models.EntityNode, len(stored))
	for _, node := range stored {
		byUUID[node.UUID] = node
	}
	hydrated := make([]models.EntityNode, 0, len(candidates))
	for _, candidate := range candidates {
		node, present := byUUID[candidate.UUID]
		if !present {
			continue
		}
		hydrated = append(hydrated, node)
	}
	return hydrated, nil
}
