package bolt

import (
	"maps"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// Statement-shape fixtures for the vector adapters. Expected fragments are
// hand-authored from the recorded exact-scan form and from the shared filter
// renderer's contract: eligibility before the projection, one partition
// predicate, no limit clause, per-comparison parameter keying.

// vectorDialects lists both providers' dialects for the shape fixtures.
func vectorDialects() []struct {
	name    string
	dialect vectorDialect
} {
	return []struct {
		name    string
		dialect vectorDialect
	}{
		{name: "memgraph", dialect: memgraphVectorDialect{}},
		{name: "neo4j", dialect: neo4jVectorDialect{}},
	}
}

// assertBefore fails the test unless first appears before second.
func assertBefore(t *testing.T, statement, first, second string) {
	t.Helper()
	firstAt := strings.Index(statement, first)
	secondAt := strings.Index(statement, second)
	if firstAt < 0 {
		t.Fatalf("the statement does not carry %q:\n%s", first, statement)
	}
	if secondAt < 0 {
		t.Fatalf("the statement does not carry %q:\n%s", second, statement)
	}
	if firstAt >= secondAt {
		t.Fatalf("%q is not placed before %q:\n%s", first, second, statement)
	}
}

// assertNoLimit fails the test when the statement asks the server to truncate.
func assertNoLimit(t *testing.T, statement string) {
	t.Helper()
	if strings.Contains(strings.ToUpper(statement), "LIMIT") {
		t.Fatalf("the exact statement carries a limit clause:\n%s", statement)
	}
}

// assertSinglePartition fails the test unless the statement carries exactly one
// partition predicate and no fused multi-group form.
func assertSinglePartition(t *testing.T, statement string) {
	t.Helper()
	if count := strings.Count(statement, ".group_id = $group_id"); count != 1 {
		t.Fatalf("the statement carries %d partition predicates, want exactly 1:\n%s", count, statement)
	}
	if strings.Contains(statement, "group_ids") {
		t.Fatalf("the statement carries a fused multi-partition predicate:\n%s", statement)
	}
}

// TestVectorEntityStatementShape pins the entity exact scan: typed entity
// match, partition predicate, the label filter and the projection, in that
// order, with no limit clause.
func TestVectorEntityStatementShape(t *testing.T) {
	t.Parallel()
	for _, entry := range vectorDialects() {
		t.Run(entry.name, func(t *testing.T) {
			t.Parallel()
			statement, params, err := entry.dialect.nodeExactStatement(vectorFixturePartition(), vectorNodeFilterSet())
			if err != nil {
				t.Fatalf("nodeExactStatement: %v", err)
			}
			want := `MATCH (n:Entity)
WHERE n.group_id = $group_id AND (n:Entity OR n:PilotTag)
RETURN n.uuid AS uuid, n.name_embedding AS embedding`
			if statement != want {
				t.Fatalf("the entity statement is\n%s\nwant\n%s", statement, want)
			}
			assertSinglePartition(t, statement)
			assertNoLimit(t, statement)
			if len(params) != 1 || params["group_id"] != "g1" {
				t.Fatalf("the entity statement binds %v, want only the partition g1", params)
			}

			// A filter-free scan renders the partition predicate alone.
			unfiltered, unfilteredParams, err := entry.dialect.nodeExactStatement(vectorFixturePartition(), nil)
			if err != nil {
				t.Fatalf("nodeExactStatement without a filter: %v", err)
			}
			unfilteredWant := `MATCH (n:Entity)
WHERE n.group_id = $group_id
RETURN n.uuid AS uuid, n.name_embedding AS embedding`
			if unfiltered != unfilteredWant {
				t.Fatalf("the unfiltered entity statement is\n%s\nwant\n%s", unfiltered, unfilteredWant)
			}
			if len(unfilteredParams) != 1 {
				t.Fatalf("the unfiltered entity statement binds %v", unfilteredParams)
			}
		})
	}
}

// TestVectorFactStatementShape pins the fact exact scan with every exposed
// filter family: typed endpoints, the partition predicate, each membership
// clause, endpoint label alternation and all four date fields, all before the
// projection, with no limit clause and keyed date parameters.
func TestVectorFactStatementShape(t *testing.T) {
	t.Parallel()
	for _, entry := range vectorDialects() {
		t.Run(entry.name, func(t *testing.T) {
			t.Parallel()
			statement, params, err := entry.dialect.edgeExactStatement(vectorFixturePartition(), vectorEdgeFilterFull())
			if err != nil {
				t.Fatalf("edgeExactStatement: %v", err)
			}
			assertBefore(t, statement, "MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)", "WHERE")
			assertBefore(t, statement, "e.group_id = $group_id", "RETURN e.uuid AS uuid, e.fact_embedding AS embedding")
			assertSinglePartition(t, statement)
			assertNoLimit(t, statement)

			fragments := []string{
				"e.name in $edge_types",
				"e.uuid in $edge_uuids",
				"n.uuid IN $edge_source_node_uuids",
				"m.uuid IN $edge_target_node_uuids",
				"(n:Entity OR n:PilotTag) AND (m:Entity OR m:PilotTag)",
				// Valid dates: one OR group holding a comparison and a null
				// check, then a second group holding one comparison.
				"((e.valid_at >= $valid_at_0_0) AND (e.valid_at IS NULL) OR (e.valid_at <= $valid_at_1_0))",
				"((e.invalid_at = $invalid_at_0_0))",
				"((e.created_at IS NOT NULL))",
				"((e.expired_at <> $expired_at_0_0))",
			}
			for _, fragment := range fragments {
				assertBefore(t, statement, fragment, "\nRETURN ")
			}

			// Every parameter key comes from the filter's own field naming: a
			// comparison binds field_ORindex_ANDindex, a null check binds
			// nothing, and the partition binds once.
			wantKeys := []string{
				"edge_source_node_uuids",
				"edge_target_node_uuids",
				"edge_types",
				"edge_uuids",
				"expired_at_0_0",
				"group_id",
				"invalid_at_0_0",
				"valid_at_0_0",
				"valid_at_1_0",
			}
			if got := slices.Sorted(maps.Keys(params)); !slices.Equal(got, wantKeys) {
				t.Fatalf("the fact statement binds %v, want %v", got, wantKeys)
			}
			wantDate := utils.FormatPythonISO(vectorFixtureDate())
			for _, key := range []string{"valid_at_0_0", "valid_at_1_0", "invalid_at_0_0", "expired_at_0_0"} {
				if params[key] != wantDate {
					t.Fatalf("the date parameter %q binds %v, want %q", key, params[key], wantDate)
				}
			}
			if params["group_id"] != "g1" {
				t.Fatalf("the partition parameter binds %v, want g1", params["group_id"])
			}
		})
	}
}

// TestVectorFactStatementAbsentDateBindsNil pins the absent-date binding: a
// value comparison without an instant binds a Go nil, never a client-specific
// null sentinel that this provider would not understand.
func TestVectorFactStatementAbsentDateBindsNil(t *testing.T) {
	t.Parallel()
	for _, entry := range vectorDialects() {
		t.Run(entry.name, func(t *testing.T) {
			t.Parallel()
			filter := &search.EdgeSearchFilter{
				ValidAt: [][]search.DateFilter{{{Op: search.DateLt}}},
			}
			statement, params, err := entry.dialect.edgeExactStatement(vectorFixturePartition(), filter)
			if err != nil {
				t.Fatalf("edgeExactStatement: %v", err)
			}
			value, present := params["valid_at_0_0"]
			if !present {
				t.Fatalf("the absent-date comparison bound no parameter:\n%s", statement)
			}
			if value != nil {
				t.Fatalf("the absent-date comparison bound %#v, want an untyped nil", value)
			}
			if !strings.Contains(statement, "(e.valid_at < $valid_at_0_0)") {
				t.Fatalf("the absent-date comparison is not rendered as a bound comparison:\n%s", statement)
			}
		})
	}
}

// TestVectorCommunityStatementShape pins the community exact scan: the typed
// community match and the partition predicate alone. The scope has no filter
// surface, so no filter clause may appear.
func TestVectorCommunityStatementShape(t *testing.T) {
	t.Parallel()
	for _, entry := range vectorDialects() {
		t.Run(entry.name, func(t *testing.T) {
			t.Parallel()
			statement, params := entry.dialect.communityExactStatement(vectorFixturePartition())
			want := `MATCH (c:Community)
WHERE c.group_id = $group_id
RETURN c.uuid AS uuid, c.name_embedding AS embedding`
			if statement != want {
				t.Fatalf("the community statement is\n%s\nwant\n%s", statement, want)
			}
			if strings.Contains(statement, " AND ") {
				t.Fatalf("the community statement carries a filter clause:\n%s", statement)
			}
			assertSinglePartition(t, statement)
			assertNoLimit(t, statement)
			if len(params) != 1 || params["group_id"] != "g1" {
				t.Fatalf("the community statement binds %v, want only the partition g1", params)
			}
		})
	}
}

// vectorParamReference matches one bound-parameter reference in a statement.
var vectorParamReference = regexp.MustCompile(`\$([A-Za-z_][A-Za-z0-9_]*)`)

// TestVectorStatementParamKeyingParity pins the binding contract: every
// parameter the statement text references exists in its parameter map, and the
// map carries nothing the text does not reference.
func TestVectorStatementParamKeyingParity(t *testing.T) {
	t.Parallel()
	for _, entry := range vectorDialects() {
		t.Run(entry.name, func(t *testing.T) {
			t.Parallel()
			type built struct {
				name      string
				statement string
				params    map[string]any
			}
			entity, entityParams, err := entry.dialect.nodeExactStatement(vectorFixturePartition(), vectorNodeFilterSet())
			if err != nil {
				t.Fatalf("nodeExactStatement: %v", err)
			}
			fact, factParams, err := entry.dialect.edgeExactStatement(vectorFixturePartition(), vectorEdgeFilterFull())
			if err != nil {
				t.Fatalf("edgeExactStatement: %v", err)
			}
			community, communityParams := entry.dialect.communityExactStatement(vectorFixturePartition())
			statements := []built{
				{name: "entity", statement: entity, params: entityParams},
				{name: "fact", statement: fact, params: factParams},
				{name: "community", statement: community, params: communityParams},
			}
			for _, statement := range statements {
				referenced := make([]string, 0, len(statement.params))
				for _, match := range vectorParamReference.FindAllStringSubmatch(statement.statement, -1) {
					referenced = append(referenced, match[1])
				}
				slices.Sort(referenced)
				referenced = slices.Compact(referenced)
				bound := slices.Sorted(maps.Keys(statement.params))
				if !slices.Equal(referenced, bound) {
					t.Fatalf("the %s statement references %v but binds %v", statement.name, referenced, bound)
				}
			}
		})
	}
}
