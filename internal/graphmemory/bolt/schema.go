package bolt

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// indexKind is the neutral index vocabulary shared by the engine and the
// dialects. A dialect decodes its server's own kind names into these
// values, so the engine never compares a provider literal.
type indexKind uint8

const (
	kindRange indexKind = iota
	kindFulltext
	kindVector
)

// String names the kind for readiness details, and doubles as the token a
// dialect must use when it reports an attribute's index kinds.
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

// indexState classifies one required index after an install attempt.
type indexState uint8

const (
	indexReady indexState = iota
	indexFailed
	indexAbsent
	indexIncompatible
)

// String names the index state for readiness details.
func (s indexState) String() string {
	switch s {
	case indexReady:
		return "ready"
	case indexFailed:
		return "failed"
	case indexAbsent:
		return "absent"
	case indexIncompatible:
		return "incompatible"
	default:
		return fmt.Sprintf("unknown-index-state-%d", uint8(s))
	}
}

// VectorSettings is the dimension/metric pair every vector index is built
// with and every stored embedding is checked against.
type VectorSettings struct {
	Dimension int
	Metric    string
}

// indexRecord is one decoded introspection row: one index, identified by the
// name the server reports for it, with the attributes carrying each index kind
// on its label and entity type and the vector options when present. Decoding is
// dialect-owned; this is the neutral form the shared engine validates against.
type indexRecord struct {
	name       string
	label      string
	entityType string
	types      map[string][]string
	vectorOpts map[string]VectorSettings
}

// ddlStatement is one idempotent schema statement plus its introspection
// identity. Cypher is a static constant in the dialect: neither the database
// name nor any group identifier ever enters statement text.
type ddlStatement struct {
	Name       string
	Cypher     string
	Kind       indexKind
	Label      string
	EntityType string
	Attrs      []string
}

// schemaDialect is the provider-owned surface the shared engine drives.
// Implementations live in the provider dialect files; everything they
// return is transcribed from the pinned-version evidence records.
type schemaDialect interface {
	// name reports the provider name for logs and error details.
	name() string
	// defaultDatabase is the database name used when configuration leaves it
	// empty.
	defaultDatabase() string
	// plan returns the ordered DDL statements for the whole database.
	plan(vector VectorSettings) []ddlStatement
	// introspect reads the server's existing index inventory.
	introspect(ctx context.Context, s sessionHandle) ([]indexRecord, error)
	// postInstall runs the provider's post-DDL barrier before the installed
	// inventory is verified, so a database whose indexes are populated
	// asynchronously reports ready only once they are usable. It is a no-op
	// for a provider that creates indexes synchronously.
	postInstall(ctx context.Context, s sessionHandle) error
	// alreadyExists reports whether an error is the provider's documented
	// equivalent-index-exists condition, and nothing else.
	alreadyExists(err error) bool
	// checkCapabilities verifies the server capabilities the inventory
	// requires.
	checkCapabilities(ctx context.Context, s sessionHandle) error
	// factProjection reports the dialect's private derived-record policy. A
	// provider that persists no derived record returns the zero policy, and
	// this package then behaves exactly as it did without one.
	factProjection() factProjection
	// validateConsistency is the read-only check of derived records that runs
	// before readiness is published. It never mutates, never backfills and
	// never adopts; a dialect without derived records returns nil.
	validateConsistency(ctx context.Context, s sessionHandle) error
}

// installSchema brings the database to its full index inventory:
// capabilities, introspect, validate every existing index the plan
// requires, skip the statements introspection shows satisfied, run the rest
// in plan order while recognizing only the dialect's documented
// already-exists condition, run the dialect's post-install barrier, then
// re-introspect and verify.
//
// It never drops, rebuilds or mutates application data, and it runs through
// an ungated control session so installation cannot recurse into the
// readiness gate.
func (r *Root) installSchema(ctx context.Context) (map[string]indexState, error) {
	sess, err := r.openSession(ctx, opInstall)
	if err != nil {
		return nil, err
	}
	defer r.closeSession(sess)

	settings := VectorSettings{Dimension: r.cfg.VectorDimension, Metric: r.cfg.Metric}
	plan := r.dialect.plan(settings)
	states := make(map[string]indexState, len(plan))

	if err := r.dialect.checkCapabilities(ctx, sess); err != nil {
		return states, grapherr.NewReadinessError(opInstall, fmt.Sprintf(
			"the %s server failed the capability check the index inventory requires on %s: the adapter can neither install nor verify the required indexes without it. Upgrade the server or correct its configuration, then retry initialization",
			r.dialect.name(), r.sanitized), err)
	}

	records, err := r.dialect.introspect(ctx, sess)
	if err != nil {
		return states, grapherr.NewReadinessError(opInstall, fmt.Sprintf(
			"reading the existing indexes of %s failed: the adapter cannot tell which indexes are already present, so it installs nothing", r.sanitized), err)
	}

	// Introspection is the sole source of incompatible classification: a
	// mismatch fails the attempt before any DDL is issued.
	for _, st := range plan {
		if st.Kind != kindVector {
			continue
		}
		dimension, metric, found := vectorOptions(records, st)
		if !found {
			continue
		}
		if dimension != settings.Dimension || !strings.EqualFold(metric, settings.Metric) {
			states[st.Name] = indexIncompatible
			return states, grapherr.NewReadinessError(opInstall, fmt.Sprintf(
				"%s already has a vector index %s on (:%s) reporting dimension %d and similarity function %q, which does not match the configured dimension %d and metric %q: the adapter never drops or rebuilds an existing index. Reconfigure the adapter to match the existing index, or rebuild the indexes by hand, then retry initialization",
				r.sanitized, st.Name, st.Label, dimension, metric, settings.Dimension, settings.Metric), nil)
		}
	}

	for _, st := range plan {
		if err := ctx.Err(); err != nil {
			return states, grapherr.NewCancelledError(opInstall, err)
		}
		if coveredBy(records, st) {
			states[st.Name] = indexReady
			continue
		}
		if err := r.runSchemaStatement(ctx, sess, st.Cypher); err != nil {
			if r.dialect.alreadyExists(err) {
				// The documented idempotency condition is success-equivalent;
				// nothing else is swallowed.
				states[st.Name] = indexReady
				continue
			}
			states[st.Name] = indexFailed
			return states, grapherr.NewReadinessError(opInstall, fmt.Sprintf(
				"creating the %s index %s on %s failed and the server did not report its documented already-exists condition: inspect the cause, correct the index definition or the server configuration, then retry initialization",
				st.Kind, st.Name, r.sanitized), err)
		}
		states[st.Name] = indexReady
	}

	if err := r.dialect.postInstall(ctx, sess); err != nil {
		return states, grapherr.NewReadinessError(opInstall, fmt.Sprintf(
			"waiting for the %s indexes of %s to become ready failed: the server accepted the index statements but did not confirm the indexes are usable, so the adapter cannot verify the inventory. Retry initialization, and if it keeps failing check the server's index support",
			r.dialect.name(), r.sanitized), err)
	}

	after, err := r.dialect.introspect(ctx, sess)
	if err != nil {
		return states, grapherr.NewReadinessError(opInstall, fmt.Sprintf(
			"re-reading the indexes of %s to verify the installed inventory failed: the adapter cannot confirm the inventory it just built", r.sanitized), err)
	}
	for _, st := range plan {
		if coveredBy(after, st) {
			continue
		}
		states[st.Name] = indexAbsent
		return states, grapherr.NewReadinessError(opInstall, fmt.Sprintf(
			"the required %s index %s is missing on %s after installation reported no failure: the server accepted the statement but does not report the index. Retry initialization, and if it keeps failing check the server's index support",
			st.Kind, st.Name, r.sanitized), nil)
	}
	// The hook reads whole-database aggregates, so it runs on the bounded
	// handle: an unbounded scan would outlive the per-statement ceiling and the
	// caller's deadline. The session is still the ungated one, so validation
	// never recurses into the readiness gate it is part of.
	if err := r.dialect.validateConsistency(ctx, r.boundedSession(sess)); err != nil {
		return states, grapherr.NewReadinessError(opInstall, fmt.Sprintf(
			"initialization refuses to publish ready for %s because its derived records are not consistent with the data they mirror; the failure stays recorded until an explicit retry validates a repaired database",
			r.sanitized), err)
	}
	return states, nil
}

// runSchemaStatement dispatches one schema statement under the per-statement
// bound.
func (r *Root) runSchemaStatement(ctx context.Context, sess sessionHandle, cypher string) error {
	stmtCtx, cancel, err := statementBound(ctx, r.cfg.QueryTimeout)
	if err != nil {
		return err
	}
	defer cancel()
	_, err = sess.runStatement(stmtCtx, cypher, nil)
	return err
}

// coveredBy reports whether introspection already shows the statement's
// full attribute coverage: every attribute carries the statement's index
// kind on the statement's label and entity type.
func coveredBy(records []indexRecord, st ddlStatement) bool {
	rec := findRecord(records, st)
	if rec == nil {
		return false
	}
	for _, attr := range st.Attrs {
		if !slices.Contains(rec.types[attr], st.Kind.String()) {
			return false
		}
	}
	return true
}

// vectorOptions returns the dimension and similarity function an existing
// vector index reports for the statement's attribute, and whether a vector
// index is present at all. A vector kind without readable options is
// reported found with empty values, so the caller classifies it
// incompatible instead of silently rebuilding.
func vectorOptions(records []indexRecord, st ddlStatement) (dimension int, metric string, found bool) {
	rec := findRecord(records, st)
	if rec == nil {
		return 0, "", false
	}
	attr := st.Attrs[0]
	if !slices.Contains(rec.types[attr], kindVector.String()) {
		return 0, "", false
	}
	settings, ok := rec.vectorOpts[attr]
	if !ok {
		return 0, "", true
	}
	return settings.Dimension, settings.Metric, true
}

// findRecord returns the row for the statement's index identity: the reported
// index name on the statement's label and entity type. The name is part of the
// identity because a database can hold several indexes over one label, and
// only the planned index makes the planned statement redundant. A foreign index
// over the same attributes must not silence the plan: dependents address the
// planned name, so a missing index under that name is a missing index.
func findRecord(records []indexRecord, st ddlStatement) *indexRecord {
	for i := range records {
		if records[i].name == st.Name &&
			records[i].label == st.Label &&
			records[i].entityType == st.EntityType {
			return &records[i]
		}
	}
	return nil
}
