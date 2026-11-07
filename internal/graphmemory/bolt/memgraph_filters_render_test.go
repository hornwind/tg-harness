package bolt

import (
	"fmt"
	"strings"
	"testing"
	"time"

	incumbent "github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// memgraphFactSliceMarker is the final top-K slice of the fact statement.
// Every isolation predicate and every filter clause must precede it, because
// the slice is what makes the statement's answer a top-K observation.
const memgraphFactSliceMarker = "[0..$limit]"

// TestMemgraphEntityFilterRendersLabelAlternation pins the node filter inside
// the entity statement: the alternation rides the yield's predicate, before
// the limit.
func TestMemgraphEntityFilterRendersLabelAlternation(t *testing.T) {
	t.Parallel()
	filter := &search.NodeSearchFilter{NodeLabels: []string{"Entity", "PilotTag"}}
	statement, params, err := MemgraphEntityFulltextStatement("all:(alpha)", 10, filter, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphEntityFulltextStatement: %v", err)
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

// TestMemgraphFactFilterRendersTheCompleteSurface pins the edge filter
// surface inside the fact statement: every family renders before the limit
// with its own parameter keys.
func TestMemgraphFactFilterRendersTheCompleteSurface(t *testing.T) {
	t.Parallel()
	early := time.Date(2026, 1, 15, 0, 0, 0, 0, time.UTC)
	filter := &search.EdgeSearchFilter{
		EdgeTypes:           []string{"WORKS_ON"},
		EdgeUUIDs:           []string{"fact-a-1"},
		EdgeSourceNodeUUIDs: []string{"ent-a-1"},
		EdgeTargetNodeUUIDs: []string{"ent-a-2"},
		NodeLabels:          []string{"Entity"},
		ValidAt:             [][]search.DateFilter{{{Date: &early, Op: search.DateGte}}},
		InvalidAt:           [][]search.DateFilter{{{Op: search.DateIsNull}}},
	}
	statement, params, err := MemgraphFactFulltextStatement("all:(alpha)", 10, filter, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphFactFulltextStatement: %v", err)
	}
	wantClauses := []string{
		"e.name in $edge_types",
		"e.uuid in $edge_uuids",
		"n.uuid IN $edge_source_node_uuids",
		"m.uuid IN $edge_target_node_uuids",
		"(n:Entity) AND (m:Entity)",
		"((e.valid_at >= $valid_at_0_0))",
		"((e.invalid_at IS NULL))",
	}
	limitAt := strings.Index(statement, memgraphFactSliceMarker)
	if limitAt < 0 {
		t.Fatalf("the fact statement carries no final slice:\n%s", statement)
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
	if params["edge_types"] == nil || params["valid_at_0_0"] != "2026-01-15T00:00:00+00:00" {
		t.Fatalf("the filter parameters are %v", params)
	}
	if _, present := params["invalid_at_0_0"]; present {
		t.Fatal("the null operator bound a parameter")
	}
}

// TestMemgraphParamsCarryNoClientNullSentinel proves no parameter value is
// the FalkorDB client's null sentinel: that type belongs to the other
// backend's parameter boundary, and a Bolt parameter map carrying one would
// send a value instead of a null.
func TestMemgraphParamsCarryNoClientNullSentinel(t *testing.T) {
	t.Parallel()
	// The search entry rejects a value operator without a date, so this
	// exercises the renderer's own binding contract: an absent date binds a
	// Go nil, never a backend-specific sentinel value.
	filter := &search.EdgeSearchFilter{
		ValidAt:   [][]search.DateFilter{{{Op: search.DateGt}}},
		ExpiredAt: [][]search.DateFilter{{{Op: search.DateIsNotNull}}},
	}
	statement, params, err := MemgraphFactFulltextStatement("all:(alpha)", 10, filter, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphFactFulltextStatement: %v", err)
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

// TestMemgraphUnsafeLabelNeverReachesAStatement proves label validation
// happens before any query text exists.
func TestMemgraphUnsafeLabelNeverReachesAStatement(t *testing.T) {
	t.Parallel()
	filter := &search.NodeSearchFilter{NodeLabels: []string{"Entity) MATCH (x"}}
	statement, params, err := MemgraphEntityFulltextStatement("all:(alpha)", 10, filter, memgraphFixturePartition)
	if err == nil {
		t.Fatal("an unsafe label rendered a statement")
	}
	if statement != "" || params != nil {
		t.Fatalf("the rejected filter still produced %q and %v", statement, params)
	}
}

// TestMemgraphDateGroupsKeepParallelParameterKeys pins the keying: two OR
// groups of the same field bind distinct keys, so neither overwrites the
// other.
func TestMemgraphDateGroupsKeepParallelParameterKeys(t *testing.T) {
	t.Parallel()
	first := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	second := time.Date(2026, 7, 1, 0, 0, 0, 0, time.UTC)
	filter := &search.EdgeSearchFilter{ValidAt: [][]search.DateFilter{
		{{Date: &first, Op: search.DateGt}},
		{{Date: &second, Op: search.DateGt}},
	}}
	_, params, err := MemgraphFactFulltextStatement("all:(alpha)", 10, filter, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphFactFulltextStatement: %v", err)
	}
	if params["valid_at_0_0"] != "2026-01-01T00:00:00+00:00" {
		t.Fatalf("valid_at_0_0 = %v", params["valid_at_0_0"])
	}
	if params["valid_at_1_0"] != "2026-07-01T00:00:00+00:00" {
		t.Fatalf("valid_at_1_0 = %v", params["valid_at_1_0"])
	}
}

// TestMemgraphDateSurfaceCoversEveryFieldOperator pins the complete date surface
// through this provider's fact statement: all four edge date fields against
// all eight operators, so the two low-end comparison operators cannot render
// another operator's text while the suite stays green.
func TestMemgraphDateSurfaceCoversEveryFieldOperator(t *testing.T) {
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
			statement, params, err := MemgraphFactFulltextStatement("all:(alpha)", 10, filter, memgraphFixturePartition)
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
			limitAt := strings.Index(statement, memgraphFactSliceMarker)
			if limitAt < 0 {
				t.Fatalf("the fact statement carries no final slice:\n%s", statement)
			}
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
