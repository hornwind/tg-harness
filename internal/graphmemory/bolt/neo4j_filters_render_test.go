package bolt

import (
	"fmt"
	"strings"
	"testing"
	"time"

	incumbent "github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// TestNeo4jEntityFilterRendersLabelAlternation pins the node filter inside the
// entity statement, before the limit.
func TestNeo4jEntityFilterRendersLabelAlternation(t *testing.T) {
	t.Parallel()
	filter := &search.NodeSearchFilter{NodeLabels: []string{"Entity", "PilotTag"}}
	statement, params, err := Neo4jEntityFulltextStatement("(alpha)", 10, filter, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jEntityFulltextStatement: %v", err)
	}
	want := "WHERE n.group_id = $group_id AND (n:Entity OR n:PilotTag)"
	if !strings.Contains(statement, want) {
		t.Fatalf("the statement lacks %q:\n%s", want, statement)
	}
	if strings.Index(statement, want) > strings.Index(statement, "LIMIT $limit") {
		t.Fatal("the label filter is placed after the limit")
	}
	if params["group_id"] != "g1" {
		t.Fatalf("the partition bound %v", params["group_id"])
	}
}

// TestNeo4jFactFilterRendersTheCompleteSurface pins the edge filter surface
// inside the fact statement.
func TestNeo4jFactFilterRendersTheCompleteSurface(t *testing.T) {
	t.Parallel()
	early := time.Date(2026, 1, 15, 0, 0, 0, 0, time.UTC)
	late := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)
	filter := &search.EdgeSearchFilter{
		EdgeTypes:           []string{"WORKS_ON"},
		EdgeUUIDs:           []string{"fact-a-1"},
		EdgeSourceNodeUUIDs: []string{"ent-a-1"},
		EdgeTargetNodeUUIDs: []string{"ent-a-2"},
		NodeLabels:          []string{"Entity"},
		ValidAt:             [][]search.DateFilter{{{Date: &early, Op: search.DateGte}, {Date: &late, Op: search.DateLt}}},
		CreatedAt:           [][]search.DateFilter{{{Op: search.DateIsNotNull}}},
	}
	statement, params, err := Neo4jFactFulltextStatement("(alpha)", 10, filter, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jFactFulltextStatement: %v", err)
	}
	wantClauses := []string{
		"e.group_id = $group_id",
		"e.name in $edge_types",
		"e.uuid in $edge_uuids",
		"n.uuid IN $edge_source_node_uuids",
		"m.uuid IN $edge_target_node_uuids",
		"(n:Entity) AND (m:Entity)",
		"((e.valid_at >= $valid_at_0_0) AND (e.valid_at < $valid_at_0_1))",
		"((e.created_at IS NOT NULL))",
	}
	limitAt := strings.Index(statement, "LIMIT $limit")
	for _, clause := range wantClauses {
		at := strings.Index(statement, clause)
		if at < 0 {
			t.Fatalf("the statement lacks the clause %q:\n%s", clause, statement)
		}
		if at > limitAt {
			t.Fatalf("the clause %q is placed after the limit", clause)
		}
	}
	if params["valid_at_0_0"] != "2026-01-15T00:00:00+00:00" || params["valid_at_0_1"] != "2026-02-01T00:00:00+00:00" {
		t.Fatalf("the date parameters are %v", params)
	}
	if _, present := params["created_at_0_0"]; present {
		t.Fatal("the null operator bound a parameter")
	}
}

// TestNeo4jParamsCarryNoClientNullSentinel proves the renderer binds a Go nil
// for an absent date and never the other backend's sentinel type.
func TestNeo4jParamsCarryNoClientNullSentinel(t *testing.T) {
	t.Parallel()
	filter := &search.EdgeSearchFilter{
		ValidAt: [][]search.DateFilter{{{Op: search.DateGt}}},
	}
	statement, params, err := Neo4jFactFulltextStatement("(alpha)", 10, filter, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jFactFulltextStatement: %v", err)
	}
	if !strings.Contains(statement, "$valid_at_0_0") {
		t.Fatalf("the value operator bound no parameter:\n%s", statement)
	}
	if params["valid_at_0_0"] != nil {
		t.Fatalf("the absent date bound %#v instead of a nil", params["valid_at_0_0"])
	}
	for key, value := range params {
		if _, sentinel := value.(incumbent.NullValue); sentinel {
			t.Fatalf("parameter %q carries the FalkorDB client's null sentinel", key)
		}
	}
}

// TestNeo4jUnsafeLabelNeverReachesAStatement proves label validation happens
// before any query text exists.
func TestNeo4jUnsafeLabelNeverReachesAStatement(t *testing.T) {
	t.Parallel()
	filter := &search.NodeSearchFilter{NodeLabels: []string{"Entity` MATCH (x"}}
	statement, params, err := Neo4jEntityFulltextStatement("(alpha)", 10, filter, neo4jFixturePartition)
	if err == nil {
		t.Fatal("an unsafe label rendered a statement")
	}
	if statement != "" || params != nil {
		t.Fatalf("the rejected filter still produced %q and %v", statement, params)
	}
}

// TestNeo4jDateGroupsKeepParallelParameterKeys pins the keying across parallel
// OR groups.
func TestNeo4jDateGroupsKeepParallelParameterKeys(t *testing.T) {
	t.Parallel()
	first := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	second := time.Date(2026, 7, 1, 0, 0, 0, 0, time.UTC)
	filter := &search.EdgeSearchFilter{ValidAt: [][]search.DateFilter{
		{{Date: &first, Op: search.DateGt}},
		{{Date: &second, Op: search.DateLt}},
	}}
	_, params, err := Neo4jFactFulltextStatement("(alpha)", 10, filter, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jFactFulltextStatement: %v", err)
	}
	if params["valid_at_0_0"] != "2026-01-01T00:00:00+00:00" {
		t.Fatalf("valid_at_0_0 = %v", params["valid_at_0_0"])
	}
	if params["valid_at_1_0"] != "2026-07-01T00:00:00+00:00" {
		t.Fatalf("valid_at_1_0 = %v", params["valid_at_1_0"])
	}
}

// TestNeo4jDateSurfaceCoversEveryFieldOperator pins the complete date surface
// through this provider's fact statement: all four edge date fields against
// all eight operators, so the two low-end comparison operators cannot render
// another operator's text while the suite stays green.
func TestNeo4jDateSurfaceCoversEveryFieldOperator(t *testing.T) {
	t.Parallel()
	at := time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC)
	operators := []struct {
		op        search.DateOp
		fragment  string
		bindsDate bool
	}{
		{op: search.DateEq, fragment: "=", bindsDate: true},
		{op: search.DateNeq, fragment: "<>", bindsDate: true},
		{op: search.DateGt, fragment: ">", bindsDate: true},
		{op: search.DateLt, fragment: "<", bindsDate: true},
		{op: search.DateGte, fragment: ">=", bindsDate: true},
		{op: search.DateLte, fragment: "<=", bindsDate: true},
		{op: search.DateIsNull, fragment: "IS NULL"},
		{op: search.DateIsNotNull, fragment: "IS NOT NULL"},
	}
	fields := []string{"valid_at", "invalid_at", "created_at", "expired_at"}
	for _, field := range fields {
		for _, operator := range operators {
			comparing := search.DateFilter{Op: operator.op}
			if operator.bindsDate {
				comparing.Date = &at
			}
			filter := &search.EdgeSearchFilter{}
			switch field {
			case "valid_at":
				filter.ValidAt = [][]search.DateFilter{{comparing}}
			case "invalid_at":
				filter.InvalidAt = [][]search.DateFilter{{comparing}}
			case "created_at":
				filter.CreatedAt = [][]search.DateFilter{{comparing}}
			case "expired_at":
				filter.ExpiredAt = [][]search.DateFilter{{comparing}}
			}
			statement, params, err := Neo4jFactFulltextStatement("(alpha)", 10, filter, neo4jFixturePartition)
			if err != nil {
				t.Fatalf("%s %v: %v", field, operator.op, err)
			}
			key := fmt.Sprintf("%s_0_0", field)
			wantClause := fmt.Sprintf("((e.%s %s))", field, operator.fragment)
			if operator.bindsDate {
				wantClause = fmt.Sprintf("((e.%s %s $%s))", field, operator.fragment, key)
			}
			if !strings.Contains(statement, wantClause) {
				t.Fatalf("%s %v did not render %q:\n%s", field, operator.op, wantClause, statement)
			}
			limitAt := strings.Index(statement, "LIMIT $limit")
			if at := strings.Index(statement, wantClause); at < 0 || at > limitAt {
				t.Fatalf("%s %v is not placed before the limit", field, operator.op)
			}
			value, bound := params[key]
			if !operator.bindsDate {
				if bound {
					t.Fatalf("%s %v bound the parameter %q", field, operator.op, key)
				}
				continue
			}
			if !bound || value != "2026-03-04T05:06:07+00:00" {
				t.Fatalf("%s %v bound %v", field, operator.op, value)
			}
		}
	}
}

// TestTemporalSerializationNeo4jFractionOmitted pins the rendered text of a
// whole-second bound in this provider's fact statement: no fractional digits
// appear, and the abstain alternative of the same field binds no parameter.
func TestTemporalSerializationNeo4jFractionOmitted(t *testing.T) {
	t.Parallel()
	lower := time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)
	upper := time.Date(2026, 1, 16, 10, 0, 0, 0, time.UTC)
	filter := &search.EdgeSearchFilter{
		ValidAt:   [][]search.DateFilter{{{Date: new(lower), Op: search.DateGte}}},
		InvalidAt: [][]search.DateFilter{{{Date: new(upper), Op: search.DateLte}}, {{Op: search.DateIsNull}}},
	}
	statement, params, err := Neo4jFactFulltextStatement("(alpha)", 10, filter, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jFactFulltextStatement: %v", err)
	}
	limitAt := strings.Index(statement, "LIMIT $limit")
	if limitAt < 0 {
		t.Fatalf("the fact statement carries no limit:\n%s", statement)
	}
	wantClauses := []string{
		"((e.valid_at >= $valid_at_0_0))",
		"((e.invalid_at <= $invalid_at_0_0) OR (e.invalid_at IS NULL))",
	}
	for _, clause := range wantClauses {
		at := strings.Index(statement, clause)
		if at < 0 {
			t.Fatalf("the statement lacks the clause %q:\n%s", clause, statement)
		}
		if at > limitAt {
			t.Fatalf("the clause %q is placed after the limit", clause)
		}
	}
	wantParams := map[string]string{
		"valid_at_0_0":   "2026-01-15T10:00:00+00:00",
		"invalid_at_0_0": "2026-01-16T10:00:00+00:00",
	}
	for key, want := range wantParams {
		if params[key] != want {
			t.Fatalf("param %q = %v, want %q", key, params[key], want)
		}
	}
	if got := utils.FormatPythonISO(lower); got != wantParams["valid_at_0_0"] {
		t.Fatalf("the formatter renders the lower bound as %q", got)
	}
	if got := utils.FormatPythonISO(upper); got != wantParams["invalid_at_0_0"] {
		t.Fatalf("the formatter renders the upper bound as %q", got)
	}
	if _, present := params["invalid_at_1_0"]; present {
		t.Fatal("the null alternative bound a parameter")
	}
}

// TestTemporalSerializationNeo4jTruncatedFraction pins the rendered text of a
// microsecond-carrying bound in this provider's fact statement: exactly six
// fractional digits, matching the precision stored timestamps are written in.
func TestTemporalSerializationNeo4jTruncatedFraction(t *testing.T) {
	t.Parallel()
	lower := time.Date(2026, 1, 15, 10, 0, 0, 123456000, time.UTC)
	upper := time.Date(2026, 1, 15, 11, 30, 45, 654321000, time.UTC)
	filter := &search.EdgeSearchFilter{
		ValidAt:   [][]search.DateFilter{{{Date: new(lower), Op: search.DateGte}}},
		CreatedAt: [][]search.DateFilter{{{Date: new(upper), Op: search.DateLt}}, {{Op: search.DateIsNotNull}}},
	}
	statement, params, err := Neo4jFactFulltextStatement("(alpha)", 10, filter, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jFactFulltextStatement: %v", err)
	}
	limitAt := strings.Index(statement, "LIMIT $limit")
	if limitAt < 0 {
		t.Fatalf("the fact statement carries no limit:\n%s", statement)
	}
	wantClauses := []string{
		"((e.valid_at >= $valid_at_0_0))",
		"((e.created_at < $created_at_0_0) OR (e.created_at IS NOT NULL))",
	}
	for _, clause := range wantClauses {
		at := strings.Index(statement, clause)
		if at < 0 {
			t.Fatalf("the statement lacks the clause %q:\n%s", clause, statement)
		}
		if at > limitAt {
			t.Fatalf("the clause %q is placed after the limit", clause)
		}
	}
	wantParams := map[string]string{
		"valid_at_0_0":   "2026-01-15T10:00:00.123456+00:00",
		"created_at_0_0": "2026-01-15T11:30:45.654321+00:00",
	}
	for key, want := range wantParams {
		if params[key] != want {
			t.Fatalf("param %q = %v, want %q", key, params[key], want)
		}
	}
	if got := utils.FormatPythonISO(lower); got != wantParams["valid_at_0_0"] {
		t.Fatalf("the formatter renders the lower bound as %q", got)
	}
	if got := utils.FormatPythonISO(upper); got != wantParams["created_at_0_0"] {
		t.Fatalf("the formatter renders the upper bound as %q", got)
	}
	if _, present := params["created_at_1_0"]; present {
		t.Fatal("the null alternative bound a parameter")
	}
}
