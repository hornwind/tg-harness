package bolt

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// The scripted inventory uses one label for every fixture; the fixtures vary
// the index kind and the attribute, which is what the engine classifies.
const (
	scriptedLabel      = "Entity"
	scriptedEntityType = "NODE"
)

// scriptedStatement builds one index statement whose name follows the label
// and attribute, so the fixtures read like a real inventory.
func scriptedStatement(kind indexKind, attribute string) ddlStatement {
	name := fmt.Sprintf("%s_%s", strings.ToLower(scriptedLabel), attribute)
	verb := "INDEX"
	if kind == kindVector {
		verb = "VECTOR INDEX"
	}
	return ddlStatement{
		Name:       name,
		Cypher:     fmt.Sprintf("CREATE %s %s FOR (n:%s) ON (n.%s)", verb, name, scriptedLabel, attribute),
		Kind:       kind,
		Label:      scriptedLabel,
		EntityType: scriptedEntityType,
		Attrs:      []string{attribute},
	}
}

// TestBoltSchemaIncompatibleDimensionFailsUsefully pins the introspection-first
// rejection: a mismatched existing vector index fails readiness before any DDL,
// and the message names the index, both settings and the no-rebuild rule.
func TestBoltSchemaIncompatibleDimensionFailsUsefully(t *testing.T) {
	t.Parallel()
	dialect := &fakeDialect{
		database:   "fakedb",
		statements: []ddlStatement{scriptedStatement(kindVector, "name_embedding")},
		before: []indexRecord{{
			name:       "entity_name_embedding",
			label:      "Entity",
			entityType: "NODE",
			types:      map[string][]string{"name_embedding": {kindVector.String()}},
			vectorOpts: map[string]VectorSettings{"name_embedding": {Dimension: 768, Metric: metricCosine}},
		}},
	}
	h := newTestHarness(t, dialect)

	err := h.root.EnsureReady(t.Context())
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindReadiness {
		t.Fatalf("readiness = %v, want a readiness-kind failure", err)
	}
	message := err.Error()
	for _, want := range []string{"entity_name_embedding", "768", "1024", "never drops or rebuilds"} {
		if !strings.Contains(message, want) {
			t.Fatalf("failure message %q does not name %q", message, want)
		}
	}
	if got := h.driver.dispatches.Load(); got != 0 {
		t.Fatalf("statements dispatched = %d, want 0: a mismatch is rejected from introspection alone", got)
	}
	states := recordedIndexes(t, h.root)
	if states["entity_name_embedding"] != indexIncompatible {
		t.Fatalf("index state = %v, want incompatible", states["entity_name_embedding"])
	}
}

// TestBoltSchemaSkipsSatisfiedStatements pins that introspection alone decides
// what to install: a satisfied inventory issues no DDL at all.
func TestBoltSchemaSkipsSatisfiedStatements(t *testing.T) {
	t.Parallel()
	rangeDDL := scriptedStatement(kindRange, "uuid")
	vectorDDL := scriptedStatement(kindVector, "name_embedding")
	// One introspection row is one index: each planned statement is satisfied
	// by its own named record.
	satisfied := []indexRecord{
		{
			name:       rangeDDL.Name,
			label:      rangeDDL.Label,
			entityType: rangeDDL.EntityType,
			types:      map[string][]string{"uuid": {kindRange.String()}},
		},
		{
			name:       vectorDDL.Name,
			label:      vectorDDL.Label,
			entityType: vectorDDL.EntityType,
			types:      map[string][]string{"name_embedding": {kindVector.String()}},
			vectorOpts: map[string]VectorSettings{"name_embedding": {Dimension: 1024, Metric: metricCosine}},
		},
	}
	dialect := &fakeDialect{
		database:   "fakedb",
		statements: []ddlStatement{rangeDDL, vectorDDL},
		before:     satisfied,
		after:      satisfied,
	}
	h := newTestHarness(t, dialect)

	if err := h.root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	if got := h.driver.dispatches.Load(); got != 0 {
		t.Fatalf("statements dispatched = %d, want 0 for a satisfied inventory: %v", got, h.driver.dispatchedStatements())
	}
	states := recordedIndexes(t, h.root)
	for _, stmt := range dialect.statements {
		if states[stmt.Name] != indexReady {
			t.Fatalf("index %q state = %v, want ready", stmt.Name, states[stmt.Name])
		}
	}
}

// TestBoltSchemaAlreadyExistsOnlyDocumented pins the idempotency policy: only
// the dialect's documented already-exists error is success-equivalent.
func TestBoltSchemaAlreadyExistsOnlyDocumented(t *testing.T) {
	t.Parallel()

	t.Run("documented condition is swallowed", func(t *testing.T) {
		t.Parallel()
		stmt := scriptedStatement(kindRange, "uuid")
		dialect := &fakeDialect{
			database:   "fakedb",
			statements: []ddlStatement{stmt},
			after:      []indexRecord{coveredRecord(stmt.Name, map[string]indexKind{"uuid": kindRange}, "uuid")},
			existsText: []string{"equivalent index already exists"},
		}
		h := newTestHarness(t, dialect)
		h.driver.script = func(context.Context, string) ([]map[string]any, error) {
			return nil, errors.New("server said: equivalent index already exists")
		}

		if err := h.root.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		if got := h.driver.dispatches.Load(); got != 1 {
			t.Fatalf("statements dispatched = %d, want 1", got)
		}
		if state := recordedIndexes(t, h.root)[stmt.Name]; state != indexReady {
			t.Fatalf("index state = %v, want ready", state)
		}
	})

	t.Run("undocumented condition fails readiness", func(t *testing.T) {
		t.Parallel()
		stmt := scriptedStatement(kindRange, "uuid")
		dialect := &fakeDialect{
			database:   "fakedb",
			statements: []ddlStatement{stmt},
			after:      []indexRecord{coveredRecord(stmt.Name, map[string]indexKind{"uuid": kindRange}, "uuid")},
			existsText: []string{"equivalent index already exists"},
		}
		h := newTestHarness(t, dialect)
		h.driver.script = func(context.Context, string) ([]map[string]any, error) {
			return nil, errors.New("server said: already exists")
		}

		err := h.root.EnsureReady(t.Context())
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindReadiness {
			t.Fatalf("readiness = %v, want a readiness-kind failure", err)
		}
		if !strings.Contains(err.Error(), stmt.Name) {
			t.Fatalf("failure %q does not name the index %q", err, stmt.Name)
		}
		if got := h.driver.dispatches.Load(); got != 1 {
			t.Fatalf("statements dispatched = %d, want 1: an undocumented error is never retried", got)
		}
	})
}

// TestBoltSchemaNeverDrops pins that the readiness path issues no destructive
// statement, under a fixture whose transport fails any DROP outright.
func TestBoltSchemaNeverDrops(t *testing.T) {
	t.Parallel()

	t.Run("the trap rejects a DROP", func(t *testing.T) {
		t.Parallel()
		driver := &fakeDriver{log: newEventLog()}
		sess, err := driver.newSession(t.Context())
		if err != nil {
			t.Fatalf("newSession: %v", err)
		}
		if _, err := sess.runStatement(t.Context(), "DROP INDEX entity_uuid", nil); err == nil {
			t.Fatal("the transport accepted a DROP statement: the fixture proves nothing")
		}
	})

	t.Run("installation never drops", func(t *testing.T) {
		t.Parallel()
		rangeDDL := scriptedStatement(kindRange, "uuid")
		vectorDDL := scriptedStatement(kindVector, "name_embedding")
		dialect := &fakeDialect{
			database:   "fakedb",
			statements: []ddlStatement{rangeDDL, vectorDDL},
			after: []indexRecord{
				{
					name:       rangeDDL.Name,
					label:      rangeDDL.Label,
					entityType: rangeDDL.EntityType,
					types:      map[string][]string{"uuid": {kindRange.String()}},
				},
				{
					name:       vectorDDL.Name,
					label:      vectorDDL.Label,
					entityType: vectorDDL.EntityType,
					types:      map[string][]string{"name_embedding": {kindVector.String()}},
					vectorOpts: map[string]VectorSettings{"name_embedding": {Dimension: 1024, Metric: metricCosine}},
				},
			},
		}
		h := newTestHarness(t, dialect)

		if err := h.root.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		dispatched := h.driver.dispatchedStatements()
		if len(dispatched) != len(dialect.statements) {
			t.Fatalf("statements dispatched = %d, want %d", len(dispatched), len(dialect.statements))
		}
		for _, cypher := range dispatched {
			if strings.Contains(strings.ToUpper(cypher), "DROP") {
				t.Fatalf("the readiness path dispatched a destructive statement: %s", cypher)
			}
		}
		if got := h.driver.violations.Load(); got != 0 {
			t.Fatalf("transport violations = %d, want 0", got)
		}
	})
}
