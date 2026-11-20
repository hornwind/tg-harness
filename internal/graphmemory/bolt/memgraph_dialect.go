package bolt

import (
	"context"
	"fmt"
	"strings"
)

// NewMemgraph constructs the lazy Memgraph transport: direct Bolt addresses,
// an empty database resolving to "memgraph", and the Memgraph index plan,
// introspection and classification.
func NewMemgraph(cfg Config) (*Root, error) {
	dialect := memgraphDialect{}
	root, err := newRoot(cfg, dialect)
	if err != nil {
		return nil, err
	}
	root.connect = newConnectSDK(cfg)
	return root, nil
}

// memgraphDialect owns every Memgraph-specific literal: the index DDL, the
// catalog statement and its decoding, the already-exists classification, the
// capability probe and the post-DDL barrier. Each literal is transcribed from
// the pinned-version evidence captures in
// features/graphmemory-db-backends/evidence, never composed from vendor
// documentation.
type memgraphDialect struct{}

func (memgraphDialect) name() string            { return "memgraph" }
func (memgraphDialect) defaultDatabase() string { return "memgraph" }

// factProjection reports the node-side fact projection: this provider cannot
// index relationship text, so every canonical fact edge carries a derived node
// record that its text index covers.
func (memgraphDialect) factProjection() factProjection { return factProjection{enabled: true} }

// validateConsistency proves the stored projections mirror the canonical fact
// edges before readiness is published.
func (memgraphDialect) validateConsistency(ctx context.Context, s sessionHandle) error {
	return memgraphValidateFactConsistency(ctx, s)
}

// Catalog columns the pinned server reports, spelled as it spells them (the
// index-type column name contains a space).
const (
	memgraphCatalogTypeColumn     = "index type"
	memgraphCatalogLabelColumn    = "label"
	memgraphCatalogPropertyColumn = "property"
)

// memgraphTextIndexType is the index-type token the pinned server reports for
// a text index. The index name rides inside the same value, rendered as
// "label_text (name: <index>)": the token, then the recorded name clause.
const (
	memgraphTextIndexType     = "label_text"
	memgraphTextIndexNameOpen = " (name: "
)

// memgraphIndexCatalogCypher reads the whole index inventory: one row per
// index with the type carrying its name, the label, the indexed property list
// and a document count.
const memgraphIndexCatalogCypher = "SHOW INDEX INFO"

// memgraphProcedureCatalogCypher lists the text search procedures the index
// inventory is queried through.
const memgraphProcedureCatalogCypher = "CALL mg.procedures() YIELD name, signature, is_write, path WHERE name STARTS WITH 'text_search' RETURN name, signature, is_write, path ORDER BY name"

// memgraphRequiredProcedure is the procedure every node text index is queried
// through; an index the server cannot query is not a usable schema.
const memgraphRequiredProcedure = "text_search.search"

// memgraphCapabilityTextSearch names the capability the probe reports, so a
// failure states which capability the server lacks.
const memgraphCapabilityTextSearch = "text search procedure family"

// memgraphIndexAwaitCypher is the server's own barrier for asynchronously
// built text indexes: it returns once the indexes are usable.
const memgraphIndexAwaitCypher = "CALL mgps.await_indexes(30000)"

// memgraphPlan returns the ordered index statements the pinned server needs.
// It carries no vector index: the proven exact-vector path on this server is a
// client-side scan over stored embeddings, and the server's native vector
// procedures are approximate-index paths that stay unused until an ANN gate
// accepts them.
//
// It carries no relationship text index either: every relationship DDL form on
// the pinned server fails or silently registers a node index. Fact text reaches
// the lexical engine through a derived node projection instead, and fact_ft is
// that projection's text index; the projection label is private to this
// package and never joins the exported reserved namespace.
func memgraphPlan() []ddlStatement {
	return []ddlStatement{
		{
			Name:       "ent_ft",
			Cypher:     "CREATE TEXT INDEX ent_ft ON :Entity (name, summary, group_id)",
			Kind:       kindFulltext,
			Label:      "Entity",
			EntityType: entityTypeNode,
			Attrs:      []string{"name", "summary", "group_id"},
		},
		{
			Name:       "epi_ft",
			Cypher:     "CREATE TEXT INDEX epi_ft ON :Episodic (content, source, source_description, group_id)",
			Kind:       kindFulltext,
			Label:      "Episodic",
			EntityType: entityTypeNode,
			Attrs:      []string{"content", "source", "source_description", "group_id"},
		},
		{
			Name:       "com_ft",
			Cypher:     "CREATE TEXT INDEX com_ft ON :Community (name, group_id)",
			Kind:       kindFulltext,
			Label:      "Community",
			EntityType: entityTypeNode,
			Attrs:      []string{"name", "group_id"},
		},
		{
			Name:       "fact_ft",
			Cypher:     "CREATE TEXT INDEX fact_ft ON :GraphMemoryFact (name, fact, group_id)",
			Kind:       kindFulltext,
			Label:      factProjectionLabel,
			EntityType: entityTypeNode,
			Attrs:      []string{"name", "fact", "group_id"},
		},
	}
}

// plan returns the ordered DDL statements for the whole database.
func (memgraphDialect) plan(VectorSettings) []ddlStatement {
	return memgraphPlan()
}

// introspect decodes the catalog into the neutral record form the engine
// validates against.
func (memgraphDialect) introspect(ctx context.Context, s sessionHandle) ([]indexRecord, error) {
	rows, err := s.runStatement(ctx, memgraphIndexCatalogCypher, nil)
	if err != nil {
		return nil, err
	}
	records := make([]indexRecord, 0, len(rows))
	for _, row := range rows {
		if record, ok := memgraphIndexRecord(row); ok {
			records = append(records, record)
		}
	}
	return records, nil
}

// memgraphTextIndexName reads the index name out of the recorded type value.
// The pinned server renders a text index exactly as
// "label_text (name: <index>)", so the name is what sits between the recorded
// name clause and the closing parenthesis; anything else is not a text index.
func memgraphTextIndexName(typeText string) (string, bool) {
	rest, ok := strings.CutPrefix(typeText, memgraphTextIndexType)
	if !ok {
		return "", false
	}
	rest, ok = strings.CutPrefix(rest, memgraphTextIndexNameOpen)
	if !ok {
		return "", false
	}
	name, ok := strings.CutSuffix(rest, ")")
	if !ok || name == "" {
		return "", false
	}
	return name, true
}

// memgraphIndexRecord decodes one catalog row that describes a text index. A
// row describing any other index type is reported as not decodable and is
// skipped: it can never satisfy a plan entry, and guessing at what it indexes
// would let an unrelated index look like coverage.
func memgraphIndexRecord(row map[string]any) (indexRecord, bool) {
	typeText, ok := row[memgraphCatalogTypeColumn].(string)
	if !ok {
		return indexRecord{}, false
	}
	name, ok := memgraphTextIndexName(typeText)
	if !ok {
		return indexRecord{}, false
	}
	label, ok := row[memgraphCatalogLabelColumn].(string)
	if !ok || label == "" {
		return indexRecord{}, false
	}
	attrs := stringList(row[memgraphCatalogPropertyColumn])
	if len(attrs) == 0 {
		return indexRecord{}, false
	}
	record := indexRecord{
		name:       name,
		label:      label,
		entityType: entityTypeNode,
		types:      make(map[string][]string, len(attrs)),
	}
	for _, attr := range attrs {
		record.types[attr] = append(record.types[attr], kindFulltext.String())
	}
	return record, true
}

// postInstall waits for the asynchronously built text indexes through the
// server's own barrier, so verification reads a settled inventory instead of
// racing index population.
func (memgraphDialect) postInstall(ctx context.Context, s sessionHandle) error {
	if _, err := s.runStatement(ctx, memgraphIndexAwaitCypher, nil); err != nil {
		return fmt.Errorf("the index population barrier failed: %w", err)
	}
	return nil
}

// alreadyExists reports false for every error. The pinned server never rejects
// a repeated index create: a duplicate create is a silent no-op that keeps the
// first definition, so no error condition exists to treat as
// success-equivalent. Idempotence comes from introspection skipping the
// statements already satisfied, and a create that changes nothing leaves the
// verification stage to report any definition the plan still lacks.
func (memgraphDialect) alreadyExists(error) bool {
	return false
}

// checkCapabilities proves the server provides the text search procedure the
// index inventory is queried through. A server without it accepts the DDL and
// then cannot search the installed indexes, so readiness fails here instead of
// at the first search.
func (memgraphDialect) checkCapabilities(ctx context.Context, s sessionHandle) error {
	rows, err := s.runStatement(ctx, memgraphProcedureCatalogCypher, nil)
	if err != nil {
		return fmt.Errorf("the %q capability is unavailable: reading the procedure inventory failed: %w", memgraphCapabilityTextSearch, err)
	}
	for _, row := range rows {
		if name, _ := row["name"].(string); name == memgraphRequiredProcedure {
			return nil
		}
	}
	return fmt.Errorf("the %q capability is unavailable: the server does not provide the %s procedure the installed indexes are queried through; use a server build that ships it, then retry initialization", memgraphCapabilityTextSearch, memgraphRequiredProcedure)
}
