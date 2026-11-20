package bolt

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// memgraphCatalogServer answers the Memgraph catalog, procedure inventory and
// index barrier statements from the DDL the fake has accepted. A repeated
// create is a silent no-op that keeps the first definition, matching the pinned
// server.
func memgraphCatalogServer() statementScript {
	return memgraphCatalogServerWith(nil)
}

// memgraphCatalogServerWith seeds extra catalog rows, so a test can describe a
// database that already holds an index.
func memgraphCatalogServerWith(seed []map[string]any) statementScript {
	var mu sync.Mutex
	indexes := make(map[string]map[string]any, len(seed))
	for i, row := range seed {
		key := memgraphRowName(row)
		if key == "" {
			key = fmt.Sprintf("seed-%d", i)
		}
		indexes[key] = row
	}
	return func(_ context.Context, cypher string) ([]map[string]any, error) {
		mu.Lock()
		defer mu.Unlock()
		switch cypher {
		case memgraphIndexCatalogCypher:
			rows := make([]map[string]any, 0, len(indexes))
			for _, name := range slices.Sorted(maps.Keys(indexes)) {
				rows = append(rows, indexes[name])
			}
			return rows, nil
		case memgraphProcedureCatalogCypher:
			return memgraphProcedureRows(), nil
		case memgraphIndexAwaitCypher:
			return nil, nil
		case qFactEdgeConsistency:
			return []map[string]any{cleanEdgeConsistency()}, nil
		case qFactProjectionConsistency:
			return []map[string]any{cleanProjectionConsistency()}, nil
		}
		for _, statement := range memgraphPlan() {
			if statement.Cypher != cypher {
				continue
			}
			if _, exists := indexes[statement.Name]; !exists {
				indexes[statement.Name] = memgraphCatalogRow(statement)
			}
			return nil, nil
		}
		return nil, fmt.Errorf("the fake Memgraph server received an unexpected statement: %s", cypher)
	}
}

// cleanEdgeConsistency is the edge-side consistency answer of a database whose
// projections are all present, correctly copied and isolated.
func cleanEdgeConsistency() map[string]any {
	return map[string]any{"missing": int64(0), "ambiguous": int64(0), "nonisolated": int64(0), "stale": int64(0)}
}

// cleanProjectionConsistency is the projection-side consistency answer of the
// same clean database.
func cleanProjectionConsistency() map[string]any {
	return map[string]any{"orphaned": int64(0), "duplicated": int64(0), "ambiguous": int64(0), "nonisolated": int64(0)}
}

// memgraphRowName reads the index name out of the catalog type value, which
// renders it as "label_text (name: <index>)". The name is the server's index
// identity: a second create under the same name is a no-op.
func memgraphRowName(row map[string]any) string {
	typeText, _ := row[memgraphCatalogTypeColumn].(string)
	_, name, ok := strings.Cut(typeText, "(name: ")
	if !ok {
		return ""
	}
	return strings.TrimSuffix(name, ")")
}

// memgraphCatalogRow renders the catalog row the pinned server reports for one
// accepted text index.
func memgraphCatalogRow(statement ddlStatement) map[string]any {
	properties := make([]any, 0, len(statement.Attrs))
	for _, attr := range statement.Attrs {
		properties = append(properties, attr)
	}
	return map[string]any{
		memgraphCatalogTypeColumn:     fmt.Sprintf("%s (name: %s)", memgraphTextIndexType, statement.Name),
		memgraphCatalogLabelColumn:    statement.Label,
		memgraphCatalogPropertyColumn: properties,
		"count":                       int64(0),
	}
}

// memgraphProcedureRows is the inventory the pinned server reports for the text
// search family.
func memgraphProcedureRows() []map[string]any {
	return []map[string]any{
		{
			"name":      "text_search.search",
			"signature": "text_search.search(index_name :: STRING, search_query :: STRING, config = {} :: MAP) :: (node :: NODE, score :: FLOAT)",
			"is_write":  false,
			"path":      "/usr/lib/memgraph/query_modules/text_search.so",
		},
		{
			"name":      "text_search.search_all",
			"signature": "text_search.search_all(index_name :: STRING, search_query :: STRING, config = {} :: MAP) :: (node :: NODE, score :: FLOAT)",
			"is_write":  false,
			"path":      "/usr/lib/memgraph/query_modules/text_search.so",
		},
	}
}

// neo4jCatalogServer answers the Neo4j catalog and procedure statements from
// the DDL the fake has accepted, reporting every catalog column the pinned
// server reports.
func neo4jCatalogServer() statementScript {
	var mu sync.Mutex
	indexes := make(map[string]map[string]any)
	return func(_ context.Context, cypher string) ([]map[string]any, error) {
		mu.Lock()
		defer mu.Unlock()
		switch cypher {
		case neo4jIndexCatalogCypher:
			rows := make([]map[string]any, 0, len(indexes))
			for _, name := range slices.Sorted(maps.Keys(indexes)) {
				rows = append(rows, indexes[name])
			}
			return rows, nil
		case neo4jProcedureCatalogCypher:
			return neo4jProcedureRows(), nil
		}
		for _, statement := range neo4jPlan() {
			if statement.Cypher != cypher {
				continue
			}
			if _, exists := indexes[statement.Name]; !exists {
				indexes[statement.Name] = neo4jCatalogRow(statement)
			}
			return nil, nil
		}
		return nil, fmt.Errorf("the fake Neo4j server received an unexpected statement: %s", cypher)
	}
}

// neo4jCatalogRow renders the catalog row the pinned server reports for one
// accepted fulltext index.
func neo4jCatalogRow(statement ddlStatement) map[string]any {
	attributes := make([]any, 0, len(statement.Attrs))
	for _, attr := range statement.Attrs {
		attributes = append(attributes, attr)
	}
	return map[string]any{
		"name":          statement.Name,
		"state":         neo4jIndexOnline,
		"type":          neo4jIndexFulltextType,
		"entityType":    statement.EntityType,
		"labelsOrTypes": []any{statement.Label},
		"properties":    attributes,
	}
}

// neo4jProcedureRows is the inventory the pinned server reports for the
// fulltext family.
func neo4jProcedureRows() []map[string]any {
	rows := make([]map[string]any, 0, len(neo4jRequiredProcedures))
	for _, procedure := range neo4jRequiredProcedures {
		rows = append(rows, map[string]any{
			"name":      procedure,
			"signature": fmt.Sprintf("%s(indexName :: STRING, queryString :: STRING, options = {} :: MAP)", procedure),
		})
	}
	return rows
}

// dialectFixture names one provider dialect with the fake server that answers
// its statements, the statement a capability failure is scripted on and the
// capability the failure has to name.
type dialectFixture struct {
	name               string
	dialect            schemaDialect
	catalog            func() statementScript
	capabilityFailure  string
	capability         string
	postInstallBarrier string
}

func dialectFixtures() []dialectFixture {
	return []dialectFixture{
		{
			name:               "memgraph",
			dialect:            memgraphDialect{},
			catalog:            memgraphCatalogServer,
			capabilityFailure:  memgraphProcedureCatalogCypher,
			capability:         memgraphCapabilityTextSearch,
			postInstallBarrier: memgraphIndexAwaitCypher,
		},
		{
			name:              "neo4j",
			dialect:           neo4jDialect{},
			catalog:           neo4jCatalogServer,
			capabilityFailure: neo4jProcedureCatalogCypher,
			capability:        neo4jCapabilityFulltext,
		},
	}
}

// providerHarness drives one real provider dialect through the shared
// readiness engine over the fake transport, so the provider's plan, catalog
// decoding, classification and barrier run without a server.
type providerHarness struct {
	root   *Root
	driver *fakeDriver
}

func newProviderHarness(t *testing.T, dialect schemaDialect) *providerHarness {
	t.Helper()
	root := mustRoot(t, testConfig(), dialect)
	driver := &fakeDriver{log: newEventLog()}
	root.connect = func(context.Context, targetSpec) (driverHandle, error) {
		return driver, nil
	}
	t.Cleanup(func() { _ = root.Close() })
	return &providerHarness{root: root, driver: driver}
}

// introspectWith decodes one scripted catalog through a provider dialect.
func introspectWith(t *testing.T, dialect schemaDialect, catalog []map[string]any) []indexRecord {
	t.Helper()
	driver := &fakeDriver{log: newEventLog()}
	driver.script = func(context.Context, string) ([]map[string]any, error) {
		return catalog, nil
	}
	session, err := driver.newSession(t.Context())
	if err != nil {
		t.Fatalf("newSession: %v", err)
	}
	records, err := dialect.introspect(t.Context(), session)
	if err != nil {
		t.Fatalf("introspect: %v", err)
	}
	return records
}

// recordFor returns the decoded catalog row for one label.
func recordFor(records []indexRecord, label string) (indexRecord, bool) {
	for _, record := range records {
		if record.label == label {
			return record, true
		}
	}
	return indexRecord{}, false
}

// planCyphers returns the statement texts of one provider plan.
func planCyphers(dialect schemaDialect) []string {
	plan := dialect.plan(VectorSettings{Dimension: 1024, Metric: metricCosine})
	cyphers := make([]string, 0, len(plan))
	for _, statement := range plan {
		cyphers = append(cyphers, statement.Cypher)
	}
	return cyphers
}

// TestBoltDialectPlans pins the transcribed index plans: every statement text
// exactly as the pinned capture records it, in order, with no destructive
// statement and no similarity index (the proven exact-vector path on both Bolt
// providers is a client-side scan, so no vector DDL exists to carry a cosine
// option).
func TestBoltDialectPlans(t *testing.T) {
	t.Parallel()

	providers := []struct {
		name    string
		dialect schemaDialect
		want    []string
	}{
		{
			name:    "memgraph",
			dialect: memgraphDialect{},
			want: []string{
				"CREATE TEXT INDEX ent_ft ON :Entity (name, summary, group_id)",
				"CREATE TEXT INDEX epi_ft ON :Episodic (content, source, source_description, group_id)",
				"CREATE TEXT INDEX com_ft ON :Community (name, group_id)",
				"CREATE TEXT INDEX fact_ft ON :GraphMemoryFact (name, fact, group_id)",
			},
		},
		{
			name:    "neo4j",
			dialect: neo4jDialect{},
			want: []string{
				"CREATE FULLTEXT INDEX ent_ft FOR (n:Entity) ON EACH [n.name, n.summary, n.group_id]",
				"CREATE FULLTEXT INDEX epi_ft FOR (n:Episodic) ON EACH [n.content, n.source, n.source_description, n.group_id]",
				"CREATE FULLTEXT INDEX com_ft FOR (n:Community) ON EACH [n.name, n.group_id]",
				"CREATE FULLTEXT INDEX rel_ft FOR ()-[r:RELATES_TO]-() ON EACH [r.name, r.fact, r.group_id]",
			},
		},
	}

	for _, provider := range providers {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			plan := provider.dialect.plan(VectorSettings{Dimension: 1024, Metric: metricCosine})
			if len(plan) != len(provider.want) {
				t.Fatalf("plan statements = %d, want %d", len(plan), len(provider.want))
			}
			names := make(map[string]bool, len(plan))
			for i, statement := range plan {
				if statement.Cypher != provider.want[i] {
					t.Fatalf("statement %d = %q, want %q", i, statement.Cypher, provider.want[i])
				}
				if statement.Name == "" || statement.Label == "" ||
					statement.EntityType == "" || len(statement.Attrs) == 0 {
					t.Fatalf("statement %q carries no introspection identity", statement.Cypher)
				}
				if names[statement.Name] {
					t.Fatalf("duplicate index name %q in the plan", statement.Name)
				}
				names[statement.Name] = true
				upper := strings.ToUpper(statement.Cypher)
				if strings.Contains(upper, "DROP") {
					t.Fatalf("plan carries a destructive statement: %s", statement.Cypher)
				}
				if strings.Contains(upper, "VECTOR") || strings.Contains(upper, "COSINE") {
					t.Fatalf("statement %q creates a similarity index: the pinned evidence proves a client-side exact scan on this provider", statement.Cypher)
				}
			}
		})
	}
}

// TestBoltDialectCatalogDecoding pins how each provider's catalog rows become
// the neutral records the engine validates against, including the rows that
// must not become coverage.
func TestBoltDialectCatalogDecoding(t *testing.T) {
	t.Parallel()

	t.Run("memgraph text indexes decode and other kinds are ignored", func(t *testing.T) {
		t.Parallel()
		catalog := []map[string]any{
			memgraphCatalogRow(memgraphPlan()[0]),
			memgraphCatalogRow(memgraphPlan()[2]),
			{
				// The type token the pinned server reports for a property
				// index; it can never satisfy a plan entry.
				"index type": "label+property (name: add_prop)",
				"label":      "Unrelated",
				"property":   []any{"payload"},
				"count":      int64(7),
			},
		}
		records := introspectWith(t, memgraphDialect{}, catalog)
		if len(records) != 2 {
			t.Fatalf("decoded records = %d, want 2: %v", len(records), records)
		}
		entity, ok := recordFor(records, "Entity")
		if !ok {
			t.Fatalf("no record for the Entity text index: %v", records)
		}
		for _, attr := range []string{"name", "summary", "group_id"} {
			if !slices.Contains(entity.types[attr], kindFulltext.String()) {
				t.Fatalf("Entity record does not report a fulltext kind on %q: %v", attr, entity.types)
			}
		}
		if entity.entityType != entityTypeNode {
			t.Fatalf("Entity record entity type = %q, want %q", entity.entityType, entityTypeNode)
		}
		if _, ok := recordFor(records, "Unrelated"); ok {
			t.Fatal("a property index row became a coverage record")
		}
	})

	t.Run("neo4j only a matching online definition is coverage", func(t *testing.T) {
		t.Parallel()
		entity := neo4jPlan()[0]
		relationship := neo4jPlan()[3]
		catalog := []map[string]any{
			neo4jCatalogRow(entity),
			neo4jCatalogRow(relationship),
			{
				// Same name, same kind, but not online yet.
				"name": "com_ft", "state": "POPULATING", "type": neo4jIndexFulltextType,
				"entityType": entityTypeNode, "labelsOrTypes": []any{"Community"},
				"properties": []any{"name", "group_id"},
			},
			{
				// Same name, different property list.
				"name": "epi_ft", "state": neo4jIndexOnline, "type": neo4jIndexFulltextType,
				"entityType": entityTypeNode, "labelsOrTypes": []any{"Episodic"},
				"properties": []any{"content"},
			},
		}
		records := introspectWith(t, neo4jDialect{}, catalog)
		if len(records) != 2 {
			t.Fatalf("decoded records = %d, want 2: %v", len(records), records)
		}
		if _, ok := recordFor(records, "Entity"); !ok {
			t.Fatalf("no record for the matching Entity index: %v", records)
		}
		if _, ok := recordFor(records, "RELATES_TO"); !ok {
			t.Fatalf("no record for the matching relationship index: %v", records)
		}
		if _, ok := recordFor(records, "Community"); ok {
			t.Fatal("an index that is not online became a coverage record")
		}
		if _, ok := recordFor(records, "Episodic"); ok {
			t.Fatal("an index with a different property list became a coverage record")
		}
	})
}

// TestBoltDialectReadinessInstall runs each provider's own plan, catalog
// decoding, post-install barrier and verification through the shared engine:
// the plan is issued once in order against an empty catalog, the provider's
// barrier runs before verification (and only for a provider that has one),
// nothing destructive is dispatched, and a ready database dispatches nothing
// more.
func TestBoltDialectReadinessInstall(t *testing.T) {
	t.Parallel()

	for _, provider := range dialectFixtures() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			h := newProviderHarness(t, provider.dialect)
			h.driver.script = provider.catalog()

			if err := h.root.EnsureReady(t.Context()); err != nil {
				t.Fatalf("EnsureReady: %v", err)
			}
			if got := recordedState(t, h.root); got != stateReady {
				t.Fatalf("readiness state = %v, want ready", got)
			}

			planned := make(map[string]bool)
			for _, cypher := range planCyphers(provider.dialect) {
				planned[cypher] = true
			}
			var issued []string
			for _, cypher := range h.driver.dispatchedStatements() {
				if strings.Contains(strings.ToUpper(cypher), "DROP") {
					t.Fatalf("installation dispatched a destructive statement: %s", cypher)
				}
				if planned[cypher] {
					issued = append(issued, cypher)
				}
			}
			want := planCyphers(provider.dialect)
			if len(issued) != len(want) {
				t.Fatalf("index statements dispatched = %d, want %d: %v", len(issued), len(want), issued)
			}
			for i, cypher := range want {
				if issued[i] != cypher {
					t.Fatalf("index statement %d = %q, want %q", i, issued[i], cypher)
				}
			}

			barrierRuns := 0
			for _, cypher := range h.driver.dispatchedStatements() {
				if cypher == memgraphIndexAwaitCypher {
					barrierRuns++
				}
			}
			switch provider.postInstallBarrier {
			case "":
				if barrierRuns != 0 {
					t.Fatalf("an index barrier ran %d times for a provider that needs none", barrierRuns)
				}
			default:
				if barrierRuns != 1 {
					t.Fatalf("index barrier runs = %d, want exactly 1", barrierRuns)
				}
			}

			if got := h.driver.violations.Load(); got != 0 {
				t.Fatalf("transport violations = %d, want 0", got)
			}

			dispatches := h.driver.dispatches.Load()
			if err := h.root.EnsureReady(t.Context()); err != nil {
				t.Fatalf("second EnsureReady: %v", err)
			}
			if got := h.driver.dispatches.Load() - dispatches; got != 0 {
				t.Fatalf("second EnsureReady dispatched %d statements on a ready database, want 0", got)
			}
		})
	}
}

// TestBoltDialectDuplicateCreateClassification pins the classification policy
// against the conditions the pinned server actually reports: the equivalent
// index condition is success-equivalent, the two conflict conditions are not,
// and a server that silently no-ops a duplicate create cannot be mistaken for
// an installed index.
func TestBoltDialectDuplicateCreateClassification(t *testing.T) {
	t.Parallel()

	t.Run("neo4j equivalent index is accepted as ready", func(t *testing.T) {
		t.Parallel()
		first := neo4jPlan()[0]
		server := neo4jCatalogServer()
		var attempts atomic.Int32
		h := newProviderHarness(t, neo4jDialect{})
		h.driver.script = func(ctx context.Context, cypher string) ([]map[string]any, error) {
			if cypher == first.Cypher && attempts.CompareAndSwap(0, 1) {
				// The server holds the planned index already: register it and
				// answer with the pinned equivalent-index condition.
				if _, err := server(ctx, cypher); err != nil {
					return nil, err
				}
				return nil, fmt.Errorf("Neo4jError: Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists (An equivalent index already exists, 'Index( id=4, name='%s', type='FULLTEXT' )'.)", first.Name)
			}
			return server(ctx, cypher)
		}

		if err := h.root.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		if got := attempts.Load(); got != 1 {
			t.Fatalf("index statement attempts = %d, want exactly 1", got)
		}
		if state := recordedIndexes(t, h.root)[first.Name]; state != indexReady {
			t.Fatalf("index state = %v, want ready", state)
		}
	})

	t.Run("neo4j conflicting name fails readiness", func(t *testing.T) {
		t.Parallel()
		first := neo4jPlan()[0]
		server := neo4jCatalogServer()
		h := newProviderHarness(t, neo4jDialect{})
		h.driver.script = func(ctx context.Context, cypher string) ([]map[string]any, error) {
			if cypher == first.Cypher {
				return nil, fmt.Errorf("Neo4jError: Neo.ClientError.Schema.IndexWithNameAlreadyExists (There already exists an index called '%s'.)", first.Name)
			}
			return server(ctx, cypher)
		}

		err := h.root.EnsureReady(t.Context())
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindReadiness {
			t.Fatalf("readiness = %v, want a readiness-kind failure", err)
		}
		for _, want := range []string{first.Name, "IndexWithNameAlreadyExists"} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("failure %q does not name %q", err, want)
			}
		}
	})

	t.Run("memgraph silent duplicate create cannot hide a mismatch", func(t *testing.T) {
		t.Parallel()
		first := memgraphPlan()[0]
		// The database already holds an index under the planned name, but over
		// a different property list: the create is a silent no-op, so only the
		// verification stage can notice that the plan is still unsatisfied.
		existing := memgraphCatalogRow(first)
		existing[memgraphCatalogPropertyColumn] = []any{"name"}
		h := newProviderHarness(t, memgraphDialect{})
		h.driver.script = memgraphCatalogServerWith([]map[string]any{existing})

		err := h.root.EnsureReady(t.Context())
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindReadiness {
			t.Fatalf("readiness = %v, want a readiness-kind failure", err)
		}
		if !strings.Contains(err.Error(), first.Name) {
			t.Fatalf("failure %q does not name the index %q", err, first.Name)
		}
	})

	t.Run("memgraph classifier swallows nothing", func(t *testing.T) {
		t.Parallel()
		if (memgraphDialect{}).alreadyExists(errors.New("an equivalent index already exists")) {
			t.Fatal("the classifier swallowed an error the pinned server never reports")
		}
		if (neo4jDialect{}).alreadyExists(errors.New("Neo4jError: Neo.ClientError.Schema.IndexAlreadyExists (There already exists an index (:Entity {name}).)")) {
			t.Fatal("the classifier swallowed a schema conflict instead of the equivalent-index condition")
		}
	})
}

// TestBoltDialectCapabilityFailureNamesCapability pins that a failed capability
// probe stops the attempt before any DDL and reports the capability by name.
func TestBoltDialectCapabilityFailureNamesCapability(t *testing.T) {
	t.Parallel()

	for _, provider := range dialectFixtures() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			h := newProviderHarness(t, provider.dialect)
			h.driver.script = func(_ context.Context, cypher string) ([]map[string]any, error) {
				if cypher == provider.capabilityFailure {
					return nil, errors.New("the server rejected the inventory request")
				}
				return nil, fmt.Errorf("unexpected statement before the capability check: %s", cypher)
			}

			err := h.root.EnsureReady(t.Context())
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != grapherr.KindReadiness {
				t.Fatalf("readiness = %v, want a readiness-kind failure", err)
			}
			for _, want := range []string{provider.dialect.name(), provider.capability} {
				if !strings.Contains(err.Error(), want) {
					t.Fatalf("failure %q does not name %q", err, want)
				}
			}
			if got := h.driver.dispatches.Load(); got != 1 {
				t.Fatalf("statements dispatched = %d, want 1: a failed capability probe stops the attempt before any DDL", got)
			}
		})
	}
}

// TestBoltDialectPostInstallBarrier pins the barrier stage: a provider barrier
// that fails fails readiness with its index states, while the provider without
// one never issues a barrier statement.
func TestBoltDialectPostInstallBarrier(t *testing.T) {
	t.Parallel()

	h := newProviderHarness(t, memgraphDialect{})
	server := memgraphCatalogServer()
	h.driver.script = func(ctx context.Context, cypher string) ([]map[string]any, error) {
		if cypher == memgraphIndexAwaitCypher {
			return nil, errors.New("the index population barrier timed out")
		}
		return server(ctx, cypher)
	}

	err := h.root.EnsureReady(t.Context())
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindReadiness {
		t.Fatalf("readiness = %v, want a readiness-kind failure", err)
	}
	if !strings.Contains(err.Error(), "become ready") {
		t.Fatalf("failure %q does not report the barrier stage", err)
	}
	if state := recordedState(t, h.root); state != stateFailed {
		t.Fatalf("readiness state = %v, want the sticky failed state", state)
	}
}

// TestBoltDialectIndexIdentity pins that the engine matches the index the plan
// names, not merely a look-alike over the same label and attributes: a foreign
// name does not make the planned index present, and a label holding several
// indexes resolves each one by its own name rather than by the order the
// catalog emits its rows.
func TestBoltDialectIndexIdentity(t *testing.T) {
	t.Parallel()

	planned := memgraphPlan()[0]

	t.Run("foreign-named index does not satisfy the plan entry", func(t *testing.T) {
		t.Parallel()
		foreign := memgraphCatalogRow(planned)
		foreign[memgraphCatalogTypeColumn] = fmt.Sprintf("%s (name: foreign_ft)", memgraphTextIndexType)

		records := introspectWith(t, memgraphDialect{}, []map[string]any{foreign})
		if len(records) != 1 || records[0].name != "foreign_ft" {
			t.Fatalf("decoded records = %v, want one record named foreign_ft", records)
		}
		if coveredBy(records, planned) {
			t.Fatal("a foreign-named index satisfied the plan entry, so dependents would address an absent index")
		}

		h := newProviderHarness(t, memgraphDialect{})
		h.driver.script = memgraphCatalogServerWith([]map[string]any{foreign})
		if err := h.root.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		attempts := 0
		for _, cypher := range h.driver.dispatchedStatements() {
			if cypher == planned.Cypher {
				attempts++
			}
		}
		if attempts != 1 {
			t.Fatalf("planned index statement attempts = %d, want exactly 1: a look-alike is not the planned index", attempts)
		}
	})

	t.Run("several indexes on one label resolve by name", func(t *testing.T) {
		t.Parallel()
		plannedRow := memgraphCatalogRow(planned)
		other := memgraphCatalogRow(memgraphPlan()[1])
		other[memgraphCatalogLabelColumn] = planned.Label
		other[memgraphCatalogTypeColumn] = fmt.Sprintf("%s (name: other_ft)", memgraphTextIndexType)

		catalogs := [][]map[string]any{
			{other, plannedRow},
			{plannedRow, other},
		}
		for _, catalog := range catalogs {
			records := introspectWith(t, memgraphDialect{}, catalog)
			if !coveredBy(records, planned) {
				t.Fatalf("catalog order %v: the planned index is present but was not matched by name", catalog)
			}
			if coveredBy(records, memgraphPlan()[1]) {
				t.Fatalf("catalog order %v: an index under another name satisfied the episodic plan entry", catalog)
			}
		}
	})
}
