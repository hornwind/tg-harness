package bolt

import (
	"context"
	"fmt"
	"slices"
	"strings"
)

// Server-reported entity-type tokens. A plan entry and an introspection record
// describe the same server object, so both dialects and their decoding share
// this vocabulary.
const (
	entityTypeNode         = "NODE"
	entityTypeRelationship = "RELATIONSHIP"
)

// NewNeo4j constructs the lazy Neo4j transport: direct Bolt addresses, an
// empty database resolving to "neo4j", and the Neo4j index plan, introspection
// and classification.
func NewNeo4j(cfg Config) (*Root, error) {
	dialect := neo4jDialect{}
	root, err := newRoot(cfg, dialect)
	if err != nil {
		return nil, err
	}
	root.connect = newConnectSDK(cfg)
	return root, nil
}

// neo4jDialect owns every Neo4j-specific literal: the index DDL, the catalog
// statement and its decoding, the already-exists classification and the
// capability probe. Each literal is transcribed from the pinned-version
// evidence captures in features/graphmemory-db-backends/evidence, never
// composed from vendor documentation.
type neo4jDialect struct{}

func (neo4jDialect) name() string            { return "neo4j" }
func (neo4jDialect) defaultDatabase() string { return "neo4j" }

// factProjection reports the baseline policy: this provider indexes relationship
// text natively, so it persists no derived record and its namespace stays
// exactly the exported reserved one.
func (neo4jDialect) factProjection() factProjection { return factProjection{} }

// validateConsistency has nothing to check: this provider derives no record, so
// there is no bijection to prove.
func (neo4jDialect) validateConsistency(context.Context, sessionHandle) error { return nil }

// neo4jIndexCatalogCypher reads the whole index inventory, including the
// definition columns the engine validates.
const neo4jIndexCatalogCypher = "SHOW INDEXES YIELD name, state, type, entityType, labelsOrTypes, properties RETURN name, state, type, entityType, labelsOrTypes, properties"

// neo4jIndexOnline is the catalog state a usable index reports.
const neo4jIndexOnline = "ONLINE"

// neo4jIndexFulltextType is the catalog type token a fulltext index reports.
const neo4jIndexFulltextType = "FULLTEXT"

// The pinned duplicate-index conditions. Only the equivalent-index condition
// means the planned index is already installed; the server reports a
// conflicting name and a conflicting schema under separate codes, and those
// describe someone else's index, not ours.
const (
	neo4jEquivalentIndexCode    = "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists"
	neo4jEquivalentIndexMessage = "An equivalent index already exists"
)

// neo4jProcedureCatalogCypher lists the fulltext procedures the index
// inventory is queried through.
const neo4jProcedureCatalogCypher = "SHOW PROCEDURES YIELD name, signature WHERE name STARTS WITH 'db.index.fulltext' RETURN name, signature ORDER BY name"

// neo4jCapabilityFulltext names the capability the probe reports, so a failure
// states which capability the server lacks.
const neo4jCapabilityFulltext = "fulltext procedure family"

// neo4jRequiredProcedures are the procedures the planned node and relationship
// indexes are queried through; an index the server cannot query is not a
// usable schema.
var neo4jRequiredProcedures = []string{
	"db.index.fulltext.queryNodes",
	"db.index.fulltext.queryRelationships",
}

// neo4jPlan returns the ordered index statements the pinned server needs. It
// carries no vector index: the proven exact-vector path on this server is a
// client-side scan over stored embeddings, so no similarity index is created
// and no cosine option exists to pin in DDL.
func neo4jPlan() []ddlStatement {
	return []ddlStatement{
		{
			Name:       "ent_ft",
			Cypher:     "CREATE FULLTEXT INDEX ent_ft FOR (n:Entity) ON EACH [n.name, n.summary, n.group_id]",
			Kind:       kindFulltext,
			Label:      "Entity",
			EntityType: entityTypeNode,
			Attrs:      []string{"name", "summary", "group_id"},
		},
		{
			Name:       "epi_ft",
			Cypher:     "CREATE FULLTEXT INDEX epi_ft FOR (n:Episodic) ON EACH [n.content, n.source, n.source_description, n.group_id]",
			Kind:       kindFulltext,
			Label:      "Episodic",
			EntityType: entityTypeNode,
			Attrs:      []string{"content", "source", "source_description", "group_id"},
		},
		{
			Name:       "com_ft",
			Cypher:     "CREATE FULLTEXT INDEX com_ft FOR (n:Community) ON EACH [n.name, n.group_id]",
			Kind:       kindFulltext,
			Label:      "Community",
			EntityType: entityTypeNode,
			Attrs:      []string{"name", "group_id"},
		},
		{
			Name:       "rel_ft",
			Cypher:     "CREATE FULLTEXT INDEX rel_ft FOR ()-[r:RELATES_TO]-() ON EACH [r.name, r.fact, r.group_id]",
			Kind:       kindFulltext,
			Label:      "RELATES_TO",
			EntityType: entityTypeRelationship,
			Attrs:      []string{"name", "fact", "group_id"},
		},
	}
}

// plan returns the ordered DDL statements for the whole database.
func (neo4jDialect) plan(VectorSettings) []ddlStatement {
	return neo4jPlan()
}

// introspect reports the planned indexes the catalog shows installed with the
// planned definition. An index whose name matches but whose state, kind,
// entity type, label or property list differs is reported as absent: the
// engine then issues the planned statement, the server rejects the conflict
// under its own code, and readiness fails instead of accepting a foreign
// index as ours.
func (neo4jDialect) introspect(ctx context.Context, s sessionHandle) ([]indexRecord, error) {
	rows, err := s.runStatement(ctx, neo4jIndexCatalogCypher, nil)
	if err != nil {
		return nil, err
	}
	catalog := make(map[string]neo4jCatalogIndex, len(rows))
	for _, row := range rows {
		name, _ := row["name"].(string)
		if name == "" {
			continue
		}
		catalog[name] = neo4jCatalogIndex{
			state:      stringValue(row["state"]),
			kind:       stringValue(row["type"]),
			entityType: stringValue(row["entityType"]),
			label:      singleString(row["labelsOrTypes"]),
			attrs:      stringList(row["properties"]),
		}
	}
	plan := neo4jPlan()
	records := make([]indexRecord, 0, len(plan))
	for _, statement := range plan {
		index, ok := catalog[statement.Name]
		if !ok || !index.covers(statement) {
			continue
		}
		types := make(map[string][]string, len(index.attrs))
		for _, attr := range index.attrs {
			types[attr] = []string{statement.Kind.String()}
		}
		records = append(records, indexRecord{
			name:       statement.Name,
			label:      index.label,
			entityType: index.entityType,
			types:      types,
		})
	}
	return records, nil
}

// neo4jCatalogIndex is one decoded catalog row.
type neo4jCatalogIndex struct {
	state      string
	kind       string
	entityType string
	label      string
	attrs      []string
}

// covers reports whether the row is exactly the planned index: online, of the
// planned kind, on the planned entity type and label, over the planned
// property list.
func (c neo4jCatalogIndex) covers(statement ddlStatement) bool {
	return c.state == neo4jIndexOnline &&
		c.kind == neo4jIndexFulltextType &&
		c.entityType == statement.EntityType &&
		c.label == statement.Label &&
		sameStrings(c.attrs, statement.Attrs)
}

// postInstall needs no work: this server creates its indexes synchronously, so
// the catalog the verification stage reads already reflects the DDL.
func (neo4jDialect) postInstall(context.Context, sessionHandle) error {
	return nil
}

// alreadyExists reports whether the server refused a create because the exact
// planned index is already present. That is the pinned equivalent-index
// condition and nothing broader: a name conflict or a schema conflict means
// some other index occupies the place the plan describes, which the operator
// has to resolve, so those stay readiness failures.
func (neo4jDialect) alreadyExists(err error) bool {
	message := err.Error()
	return strings.Contains(message, neo4jEquivalentIndexCode) &&
		strings.Contains(message, neo4jEquivalentIndexMessage)
}

// checkCapabilities proves the server provides the fulltext procedures the
// index inventory is queried through. A server without them accepts the DDL
// and then cannot search the installed indexes, so readiness fails here
// instead of at the first search.
func (neo4jDialect) checkCapabilities(ctx context.Context, s sessionHandle) error {
	rows, err := s.runStatement(ctx, neo4jProcedureCatalogCypher, nil)
	if err != nil {
		return fmt.Errorf("the %q capability is unavailable: reading the procedure inventory failed: %w", neo4jCapabilityFulltext, err)
	}
	provided := make(map[string]bool, len(rows))
	for _, row := range rows {
		if name, _ := row["name"].(string); name != "" {
			provided[name] = true
		}
	}
	missing := make([]string, 0, len(neo4jRequiredProcedures))
	for _, procedure := range neo4jRequiredProcedures {
		if !provided[procedure] {
			missing = append(missing, procedure)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("the %q capability is unavailable: the server does not provide %v, which the installed indexes are queried through; use a server build that ships them, then retry initialization", neo4jCapabilityFulltext, missing)
	}
	return nil
}

// stringValue reads a catalog string column, tolerating an absent value.
func stringValue(value any) string {
	text, _ := value.(string)
	return text
}

// stringList reads a catalog list column of strings, whatever slice type the
// driver hands back.
func stringList(value any) []string {
	switch typed := value.(type) {
	case []string:
		return typed
	case []any:
		names := make([]string, 0, len(typed))
		for _, item := range typed {
			name, ok := item.(string)
			if !ok {
				return nil
			}
			names = append(names, name)
		}
		return names
	default:
		return nil
	}
}

// singleString reads a catalog list column that must hold exactly one value.
func singleString(value any) string {
	names := stringList(value)
	if len(names) != 1 {
		return ""
	}
	return names[0]
}

// sameStrings reports whether two string lists hold the same elements,
// regardless of order.
func sameStrings(got, want []string) bool {
	if len(got) != len(want) {
		return false
	}
	sortedGot := slices.Clone(got)
	slices.Sort(sortedGot)
	sortedWant := slices.Clone(want)
	slices.Sort(sortedWant)
	return slices.Equal(sortedGot, sortedWant)
}
