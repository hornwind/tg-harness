// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package driver

import (
	"context"
	"errors"
	"fmt"
	"net"
	"strings"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

const opInitialize = "initialize-indexes"

// Server-reported entity types and index kinds, as observed on the wire by
// the capability gate (index-introspection check,
// features/graph-pkg/evidence/capability-gate.md).
const (
	entityTypeNode         = "NODE"
	entityTypeRelationship = "RELATIONSHIP"

	kindNameRange    = "RANGE"
	kindNameFulltext = "FULLTEXT"
	kindNameVector   = "VECTOR"
)

// pinnedIgnore carries the exact upstream idempotency substrings: a failed
// statement is swallowed only when its error text CONTAINS one of these
// strings, case-sensitively. A wrapped server error such as
// "Attribute 'uuid' is already indexed" matches; a case variant like
// "Already indexed" does not and fails initialization. The stopwords
// substring is the upstream pin and is kept for parity even though the
// pinned server surfaces a stopwords conflict as
// "Can not override index configuration", which does NOT match either
// substring and therefore always surfaces.
var pinnedIgnore = []string{"already indexed", "Stopwords are already set"}

// stopwordsRepr is the byte-exact Python list repr of the upstream stopword
// list, str(STOPWORDS) from the pinned source file
// graphiti_core/driver/falkordb/__init__.py (single quotes, comma-space).
// The upstream fulltext statements embed this repr verbatim in
// OPTIONS {stopwords: ...}; the accepted option syntax is the one the
// capability gate verified (ddl-fulltext-stopwords check).
const stopwordsRepr = "['a', 'is', 'the', 'an', 'and', 'are', 'as', 'at', 'be', 'but', 'by', 'for', 'if', 'in', 'into', 'it', 'no', 'not', 'of', 'on', 'or', 'such', 'that', 'their', 'then', 'there', 'these', 'they', 'this', 'to', 'was', 'will', 'with']"

// VectorSettings is the dimension/metric pair every vector index of a graph
// key is built with. It is taken from the driver config, which receives both
// values before the first index initialization.
type VectorSettings struct {
	Dimension int
	Metric    string
}

// indexKind orders the statement kinds by their required issuing order:
// range indexes before fulltext indexes, vector DDL last.
type indexKind uint8

const (
	kindRange indexKind = iota
	kindFulltext
	kindVector
)

// String names the kind for readiness detail and error messages.
func (k indexKind) String() string {
	switch k {
	case kindRange:
		return "range"
	case kindFulltext:
		return "fulltext"
	case kindVector:
		return "vector"
	default:
		return fmt.Sprintf("unknown-index-kind-%d", uint8(k))
	}
}

// serverName is the kind string db.indexes() reports.
func (k indexKind) serverName() string {
	switch k {
	case kindRange:
		return kindNameRange
	case kindFulltext:
		return kindNameFulltext
	case kindVector:
		return kindNameVector
	default:
		return ""
	}
}

// ddlStatement is one idempotent index statement plus the exact error
// substrings it may safely ignore. Label, EntityType and Attrs carry the
// introspection identity used to skip satisfied statements and to verify the
// inventory after the run.
type ddlStatement struct {
	Name       string   // logical index name for snapshot detail
	Cypher     string   // statement text
	Ignore     []string // exact pinned error substrings safe to ignore
	Kind       indexKind
	Label      string
	EntityType string
	Attrs      []string

	// DeclaresStopwords marks the node fulltext statements: a label that
	// already has fulltext coverage must never receive a second
	// stopwords-declaring statement, because the conflict error the server
	// then returns must surface, not be swallowed.
	DeclaresStopwords bool

	// FallbackEligible marks the relationship vector statement: a server
	// rejection (anything but a network failure) latches the exact-similarity
	// fallback instead of failing readiness.
	FallbackEligible bool
}

// indexPlan returns the ordered DDL statements for one graph key: nine range
// indexes, then four fulltext indexes, then the vector DDL. The range and
// fulltext statements are a mechanical port of the pinned upstream constants
// (graphiti_core/graph_queries.py, FalkorDB provider block), including the
// two single-property range indexes on Community n.uuid and HAS_MEMBER
// e.uuid; the vector statements follow the syntax the capability gate
// verified against the pinned image. The graph key never enters the
// statement text: the pinned client routes every statement to its graph, so
// there is no identifier interpolation to validate in this plan. The only
// interpolated values are the vector dimension and metric, which the
// constructor already restricted to a positive integer and "cosine".
func indexPlan(vector VectorSettings) []ddlStatement {
	rangeStmts := []ddlStatement{
		{Name: "entity_range", Kind: kindRange, Label: "Entity", EntityType: entityTypeNode,
			Attrs:  []string{"uuid", "group_id", "name", "created_at"},
			Cypher: "CREATE INDEX FOR (n:Entity) ON (n.uuid, n.group_id, n.name, n.created_at)", Ignore: pinnedIgnore},
		{Name: "episodic_range", Kind: kindRange, Label: "Episodic", EntityType: entityTypeNode,
			Attrs:  []string{"uuid", "group_id", "created_at", "valid_at"},
			Cypher: "CREATE INDEX FOR (n:Episodic) ON (n.uuid, n.group_id, n.created_at, n.valid_at)", Ignore: pinnedIgnore},
		{Name: "community_range", Kind: kindRange, Label: "Community", EntityType: entityTypeNode,
			Attrs:  []string{"uuid"},
			Cypher: "CREATE INDEX FOR (n:Community) ON (n.uuid)", Ignore: pinnedIgnore},
		{Name: "saga_range", Kind: kindRange, Label: "Saga", EntityType: entityTypeNode,
			Attrs:  []string{"uuid", "group_id", "name"},
			Cypher: "CREATE INDEX FOR (n:Saga) ON (n.uuid, n.group_id, n.name)", Ignore: pinnedIgnore},
		{Name: "relates_to_range", Kind: kindRange, Label: "RELATES_TO", EntityType: entityTypeRelationship,
			Attrs:  []string{"uuid", "group_id", "name", "created_at", "expired_at", "valid_at", "invalid_at"},
			Cypher: "CREATE INDEX FOR ()-[e:RELATES_TO]-() ON (e.uuid, e.group_id, e.name, e.created_at, e.expired_at, e.valid_at, e.invalid_at)", Ignore: pinnedIgnore},
		{Name: "mentions_range", Kind: kindRange, Label: "MENTIONS", EntityType: entityTypeRelationship,
			Attrs:  []string{"uuid", "group_id"},
			Cypher: "CREATE INDEX FOR ()-[e:MENTIONS]-() ON (e.uuid, e.group_id)", Ignore: pinnedIgnore},
		{Name: "has_member_range", Kind: kindRange, Label: "HAS_MEMBER", EntityType: entityTypeRelationship,
			Attrs:  []string{"uuid"},
			Cypher: "CREATE INDEX FOR ()-[e:HAS_MEMBER]-() ON (e.uuid)", Ignore: pinnedIgnore},
		{Name: "has_episode_range", Kind: kindRange, Label: "HAS_EPISODE", EntityType: entityTypeRelationship,
			Attrs:  []string{"uuid", "group_id"},
			Cypher: "CREATE INDEX FOR ()-[e:HAS_EPISODE]-() ON (e.uuid, e.group_id)", Ignore: pinnedIgnore},
		{Name: "next_episode_range", Kind: kindRange, Label: "NEXT_EPISODE", EntityType: entityTypeRelationship,
			Attrs:  []string{"uuid", "group_id"},
			Cypher: "CREATE INDEX FOR ()-[e:NEXT_EPISODE]-() ON (e.uuid, e.group_id)", Ignore: pinnedIgnore},
	}
	fulltextStmts := []ddlStatement{
		{Name: "episode_content", Kind: kindFulltext, Label: "Episodic", EntityType: entityTypeNode,
			Attrs:             []string{"content", "source", "source_description", "group_id"},
			DeclaresStopwords: true,
			Cypher: fmt.Sprintf("CREATE FULLTEXT INDEX FOR (n:Episodic) ON (n.content, n.source, n.source_description, n.group_id) OPTIONS {stopwords: %s}",
				stopwordsRepr),
			Ignore: pinnedIgnore},
		{Name: "node_name_and_summary", Kind: kindFulltext, Label: "Entity", EntityType: entityTypeNode,
			Attrs:             []string{"name", "summary", "group_id"},
			DeclaresStopwords: true,
			Cypher: fmt.Sprintf("CREATE FULLTEXT INDEX FOR (n:Entity) ON (n.name, n.summary, n.group_id) OPTIONS {stopwords: %s}",
				stopwordsRepr),
			Ignore: pinnedIgnore},
		{Name: "community_name", Kind: kindFulltext, Label: "Community", EntityType: entityTypeNode,
			Attrs:             []string{"name", "group_id"},
			DeclaresStopwords: true,
			Cypher: fmt.Sprintf("CREATE FULLTEXT INDEX FOR (n:Community) ON (n.name, n.group_id) OPTIONS {stopwords: %s}",
				stopwordsRepr),
			Ignore: pinnedIgnore},
		{Name: "edge_name_and_fact", Kind: kindFulltext, Label: "RELATES_TO", EntityType: entityTypeRelationship,
			Attrs:  []string{"name", "fact", "group_id"},
			Cypher: "CREATE FULLTEXT INDEX FOR ()-[e:RELATES_TO]-() ON (e.name, e.fact, e.group_id)", Ignore: pinnedIgnore},
	}
	vectorStmts := []ddlStatement{
		{Name: "entity_name_embedding", Kind: kindVector, Label: "Entity", EntityType: entityTypeNode,
			Attrs:  []string{"name_embedding"},
			Cypher: fmt.Sprintf("CREATE VECTOR INDEX FOR (n:Entity) ON (n.name_embedding) OPTIONS {dimension: %d, similarityFunction: '%s'}", vector.Dimension, vector.Metric),
			Ignore: pinnedIgnore},
		{Name: "community_name_embedding", Kind: kindVector, Label: "Community", EntityType: entityTypeNode,
			Attrs:  []string{"name_embedding"},
			Cypher: fmt.Sprintf("CREATE VECTOR INDEX FOR (n:Community) ON (n.name_embedding) OPTIONS {dimension: %d, similarityFunction: '%s'}", vector.Dimension, vector.Metric),
			Ignore: pinnedIgnore},
		{Name: "relates_to_fact_embedding", Kind: kindVector, Label: "RELATES_TO", EntityType: entityTypeRelationship,
			Attrs:            []string{"fact_embedding"},
			FallbackEligible: true,
			Cypher:           fmt.Sprintf("CREATE VECTOR INDEX FOR ()-[e:RELATES_TO]-() ON (e.fact_embedding) OPTIONS {dimension: %d, similarityFunction: '%s'}", vector.Dimension, vector.Metric),
			Ignore:           pinnedIgnore},
	}
	plan := make([]ddlStatement, 0, len(rangeStmts)+len(fulltextStmts)+len(vectorStmts))
	plan = append(plan, rangeStmts...)
	plan = append(plan, fulltextStmts...)
	plan = append(plan, vectorStmts...)
	return plan
}

// introspectCypher reports one row per label and entity type with the
// attribute-to-kind map and the per-attribute vector options.
const introspectCypher = "CALL db.indexes() YIELD label, entitytype, types, options"

// indexRecord is one CALL db.indexes() row restricted to the columns the
// index layer uses. types maps attribute name to the reported kind list;
// options maps attribute name to the vector options map (dimension,
// similarityFunction).
type indexRecord struct {
	label      string
	entityType string
	types      map[string]any
	options    map[string]any
}

// falkorIndexInitializer implements IndexInitializer against the low-level
// control path. Its dispatch functions are the DDL seam: production
// installs the pinned-client implementations, tests swap them to script
// server responses without a server. Every dispatch receives the
// configured per-query timeout options, which production forwards verbatim
// to the client. The pinned client accepts no per-call context, so
// cancellation is honored between dispatches only.
type falkorIndexInitializer struct {
	root       *Root
	run        func(ctx context.Context, client *falkordb.FalkorDB, key, cypher string, options *falkordb.QueryOptions) error
	introspect func(ctx context.Context, client *falkordb.FalkorDB, key string, options *falkordb.QueryOptions) ([]indexRecord, error)
}

func newFalkorIndexInitializer(root *Root) *falkorIndexInitializer {
	return &falkorIndexInitializer{
		root: root,
		run: func(_ context.Context, client *falkordb.FalkorDB, key, cypher string, options *falkordb.QueryOptions) error {
			_, err := client.SelectGraph(key).Query(cypher, nil, options)
			return err
		},
		introspect: listGraphIndexes,
	}
}

// listGraphIndexes decodes the db.indexes() rows of one graph key.
func listGraphIndexes(_ context.Context, client *falkordb.FalkorDB, key string, options *falkordb.QueryOptions) ([]indexRecord, error) {
	res, err := client.SelectGraph(key).Query(introspectCypher, nil, options)
	if err != nil {
		return nil, err
	}
	var records []indexRecord
	for res.Next() {
		rec := res.Record()
		row := indexRecord{types: map[string]any{}, options: map[string]any{}}
		if v, ok := rec.Get("label"); ok {
			row.label, _ = v.(string)
		}
		if v, ok := rec.Get("entitytype"); ok {
			row.entityType, _ = v.(string)
		}
		if v, ok := rec.Get("types"); ok {
			if m, isMap := v.(map[string]any); isMap {
				row.types = m
			}
		}
		if v, ok := rec.Get("options"); ok {
			if m, isMap := v.(map[string]any); isMap {
				row.options = m
			}
		}
		records = append(records, row)
	}
	return records, nil
}

// Initialize brings one graph key to its full index inventory. Introspection
// runs first and is the SOLE source of incompatible classification: an
// existing vector index whose dimension or metric differs from the
// configuration fails the attempt before any DDL is issued, and existing
// indexes are never dropped or recreated. The plan then runs in order (range,
// fulltext, vector), skipping statements the introspection already shows
// satisfied and ignoring only the pinned idempotency substrings. A final
// introspection proves every required index is present; a missing required
// fulltext or node vector index is a readiness error, while a missing
// relationship vector index latches the exact-similarity fallback. The
// caller holds drain admission through the root's control path.
func (f *falkorIndexInitializer) Initialize(ctx context.Context, key string) (map[string]IndexState, error) {
	client, err := f.root.control(ctx)
	if err != nil {
		return nil, err
	}
	// One options value serves every dispatch of this attempt: the
	// configured per-query timeout applies to introspection and DDL alike.
	options := f.root.queryOptions()
	settings := VectorSettings{Dimension: f.root.cfg.VectorDimension, Metric: f.root.cfg.Metric}
	plan := indexPlan(settings)
	states := make(map[string]IndexState, len(plan))

	records, err := f.introspect(ctx, client, key, options)
	if err != nil {
		return states, dispatchError(opInitialize, fmt.Sprintf(
			"reading the existing indexes of graph key %q before index initialization", key), err)
	}
	for _, st := range plan {
		if st.Kind != kindVector {
			continue
		}
		dim, metric, found := vectorOptions(records, st)
		if !found {
			continue
		}
		if dim != int64(settings.Dimension) || !strings.EqualFold(metric, settings.Metric) {
			states[st.Name] = IndexIncompatible
			return states, grapherr.NewReadinessError(opInitialize, fmt.Sprintf(
				"graph key %q already has a vector index on :%s(%s) reporting dimension %d and similarity function %q, which does not match the configured dimension %d and metric %q: the driver never drops or recreates an existing index. Rebuild the indexes administratively with the delete-existing mode, or reconfigure the driver to match the existing index",
				key, st.Label, st.Attrs[0], dim, metric, settings.Dimension, settings.Metric), nil)
		}
	}

	for _, st := range plan {
		if ctx.Err() != nil {
			return states, grapherr.NewCancelledError(opInitialize, ctx.Err())
		}
		if coveredBy(records, st) {
			// Already present and, for vector statements, validated above.
			// Re-issuing a stopwords-declaring fulltext statement on a
			// configured label is forbidden: its conflict error must
			// surface, never be swallowed.
			states[st.Name] = IndexReady
			if st.FallbackEligible {
				f.root.setRelationshipVectorSupport(true)
			}
			continue
		}
		if st.FallbackEligible && f.root.relationshipVectorKnownUnsupported() {
			// An earlier attempt proved the server lacks relationship vector
			// indexing; retrying the statement every initialization would
			// only collect the same rejection.
			states[st.Name] = IndexAbsent
			continue
		}
		err := f.run(ctx, client, key, st.Cypher, options)
		switch {
		case err == nil:
			states[st.Name] = IndexReady
		case containsAny(err.Error(), st.Ignore):
			states[st.Name] = IndexReady
		case st.FallbackEligible && !isTransportCause(err):
			// The server rejected the relationship vector DDL itself: a
			// network failure or server-side timeout would be a transport
			// cause and fail the attempt instead, so this is missing server
			// capability.
			f.root.setRelationshipVectorSupport(false)
			states[st.Name] = IndexAbsent
		default:
			states[st.Name] = IndexFailed
			return states, dispatchError(opInitialize, fmt.Sprintf(
				"creating the %s index %s on graph key %q", st.Kind, st.Name, key), err)
		}
	}

	// The verification read is one more server dispatch: a Close that
	// stopped admission while the last DDL statement was still in flight
	// must not have this read leave the package afterwards.
	if err := f.root.checkDispatchBoundary(ctx, opInitialize); err != nil {
		return states, err
	}
	after, err := f.introspect(ctx, client, key, options)
	if err != nil {
		return states, dispatchError(opInitialize, fmt.Sprintf(
			"re-reading the indexes of graph key %q to verify the built inventory", key), err)
	}
	for _, st := range plan {
		present := coveredBy(after, st)
		if st.FallbackEligible {
			if present {
				states[st.Name] = IndexReady
				f.root.setRelationshipVectorSupport(true)
			} else {
				states[st.Name] = IndexAbsent
				f.root.setRelationshipVectorSupport(false)
			}
			continue
		}
		if !present {
			states[st.Name] = IndexAbsent
			return states, grapherr.NewReadinessError(opInitialize, fmt.Sprintf(
				"the required %s index %s is missing on graph key %q after initialization reported no failure: the server accepted the statement but does not report the index. Retry the initialization; if it keeps failing, rebuild the indexes administratively with the delete-existing mode",
				st.Kind, st.Name, key), nil)
		}
	}
	return states, nil
}

// RelationshipVectorSupported reports whether relationship-side vector
// indexing proved usable on the connected server. It reads false until an
// initialization attempt observed support, which routes relationship
// similarity through the exact-similarity fallback; callers reach it after
// readiness gating, which always leaves an observation behind.
func (r *Root) RelationshipVectorSupported() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.relVectorSupported
}

// relationshipVectorKnownUnsupported reports whether an attempt already
// proved the server lacks relationship vector indexing.
func (r *Root) relationshipVectorKnownUnsupported() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.relVectorKnown && !r.relVectorSupported
}

// setRelationshipVectorSupport records one observation; the latest wins.
func (r *Root) setRelationshipVectorSupport(supported bool) {
	r.mu.Lock()
	r.relVectorKnown, r.relVectorSupported = true, supported
	r.mu.Unlock()
}

// coveredBy reports whether the introspection already shows the statement's
// full attribute coverage: every attribute carries the statement's index
// kind on the statement's label and entity type.
func coveredBy(records []indexRecord, st ddlStatement) bool {
	rec := findRecord(records, st.Label, st.EntityType)
	if rec == nil {
		return false
	}
	for _, attr := range st.Attrs {
		if !attrHasKind(*rec, attr, st.Kind.serverName()) {
			return false
		}
	}
	return true
}

// vectorOptions returns the dimension and similarity function an existing
// vector index reports for the statement's attribute, and whether a vector
// index is present at all.
func vectorOptions(records []indexRecord, st ddlStatement) (dimension int64, metric string, found bool) {
	rec := findRecord(records, st.Label, st.EntityType)
	if rec == nil || !attrHasKind(*rec, st.Attrs[0], kindNameVector) {
		return 0, "", false
	}
	opts, ok := rec.options[st.Attrs[0]].(map[string]any)
	if !ok {
		// A vector kind without readable options cannot be trusted; report
		// it found with empty values so the caller classifies it
		// incompatible rather than silently rebuilding.
		return 0, "", true
	}
	dimension, _ = opts["dimension"].(int64)
	metric, _ = opts["similarityFunction"].(string)
	return dimension, metric, true
}

// findRecord returns the row for one label and entity type, if reported.
func findRecord(records []indexRecord, label, entityType string) *indexRecord {
	for i := range records {
		if records[i].label == label && records[i].entityType == entityType {
			return &records[i]
		}
	}
	return nil
}

// attrHasKind reports whether the attribute carries the index kind.
func attrHasKind(rec indexRecord, attr, kind string) bool {
	declared, ok := rec.types[attr].([]any)
	if !ok {
		return false
	}
	for _, item := range declared {
		if name, isStr := item.(string); isStr && name == kind {
			return true
		}
	}
	return false
}

// containsAny is the case-sensitive substring containment the pinned
// idempotency policy uses: only an exact-case substring match is ignored.
func containsAny(message string, substrings []string) bool {
	for _, substring := range substrings {
		if strings.Contains(message, substring) {
			return true
		}
	}
	return false
}

// serverQueryTimeoutText is the exact reply the pinned server returns when
// a query outlives its per-query timeout argument (capability gate,
// timeouts check, features/graph-pkg/evidence/capability-gate.md). The
// reply arrives as a bare error string with no typed representation, so
// the classifier matches this one recorded text exactly; every other
// classification stays structural.
const serverQueryTimeoutText = "Query timed out"

// isTransportCause classifies a dispatch failure as connection or
// timeout-class: network errors structurally, plus the pinned server's
// per-query timeout reply by its exact recorded text.
func isTransportCause(err error) bool {
	if _, ok := errors.AsType[net.Error](err); ok {
		return true
	}
	for cause := err; cause != nil; cause = errors.Unwrap(cause) {
		if cause.Error() == serverQueryTimeoutText {
			return true
		}
	}
	return false
}
