package bolt

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	incumbent "github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// searchStatement is one dispatched statement with the parameters it
// carried.
type searchStatement struct {
	cypher string
	params map[string]any
}

// searchRecorder is a scripted transport: it records every statement a
// search adapter dispatches, with its parameters, and answers through a
// script function. Scripting at the connection seam keeps the whole adapter
// path under test, including the shared transport's readiness and bound.
type searchRecorder struct {
	mu         sync.Mutex
	statements []searchStatement
	script     func(cypher string) ([]map[string]any, error)
}

func (r *searchRecorder) connect(ctx context.Context, _ targetSpec) (driverHandle, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &recordingDriver{recorder: r}, nil
}

// record appends one statement and answers it.
func (r *searchRecorder) record(cypher string, params map[string]any) ([]map[string]any, error) {
	r.mu.Lock()
	r.statements = append(r.statements, searchStatement{cypher: cypher, params: maps.Clone(params)})
	script := r.script
	r.mu.Unlock()
	if script == nil {
		return nil, nil
	}
	return script(cypher)
}

// reset drops everything recorded so far, so a test observes only the
// statements its own action dispatched.
func (r *searchRecorder) reset() {
	r.mu.Lock()
	r.statements = nil
	r.mu.Unlock()
}

// dispatched copies the recorded statements.
func (r *searchRecorder) dispatched() []searchStatement {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]searchStatement(nil), r.statements...)
}

// count reports how many statements were dispatched.
func (r *searchRecorder) count() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.statements)
}

// last returns the most recent statement, failing the test when nothing was
// dispatched.
func (r *searchRecorder) last(t *testing.T) searchStatement {
	t.Helper()
	statements := r.dispatched()
	if len(statements) == 0 {
		t.Fatal("no statement was dispatched")
	}
	return statements[len(statements)-1]
}

// recordingDriver is the driver handle over a recorder.
type recordingDriver struct {
	recorder *searchRecorder
}

func (d *recordingDriver) newSession(ctx context.Context) (sessionHandle, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &recordingSession{recorder: d.recorder}, nil
}

func (d *recordingDriver) beginTx(context.Context) (txHandle, error) {
	return nil, fmt.Errorf("the search adapters never open an explicit transaction")
}

func (d *recordingDriver) close(context.Context) error { return nil }

// recordingSession answers statements through the recorder.
type recordingSession struct {
	recorder *searchRecorder
}

func (s *recordingSession) runStatement(ctx context.Context, cypher string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return s.recorder.record(cypher, params)
}

func (s *recordingSession) close(context.Context) error { return nil }

// newSearchRoot builds a ready root over a recorder and clears the
// statements the readiness path dispatched, so every later observation
// belongs to the code under test.
func newSearchRoot(t *testing.T) (*Root, *searchRecorder) {
	t.Helper()
	recorder := &searchRecorder{}
	root := mustRoot(t, testConfig(), readyDialect())
	root.connect = recorder.connect
	if err := root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("warm readiness: %v", err)
	}
	recorder.reset()
	return root, recorder
}

// scriptRows answers every statement with the given rows.
func (r *searchRecorder) scriptRows(rows ...map[string]any) {
	r.mu.Lock()
	r.script = func(string) ([]map[string]any, error) { return rows, nil }
	r.mu.Unlock()
}

// fixtureCandidate is one row of a scripted lexical result: its identity,
// its score and whether it passes the eligibility filter the statement
// carries.
type fixtureCandidate struct {
	uuid   string
	score  float64
	passes bool
}

// scriptLexical simulates the server's truncation order for one lexical
// statement. It walks the fixture in rank order and applies either the
// eligibility filter and then the limit, or the limit and then the filter,
// depending on whether the statement places filterMarker before its limit
// clause. The simulation is what makes the pin observable: a statement that
// limits first truncates the match set and loses the filtered row, exactly
// as the real server does.
func (r *searchRecorder) scriptLexical(fixture []fixtureCandidate, filterMarker string, limit int) {
	r.mu.Lock()
	r.script = func(cypher string) ([]map[string]any, error) {
		filterAt := strings.Index(cypher, filterMarker)
		limitAt := strings.Index(cypher, "LIMIT $limit")
		var answer []fixtureCandidate
		if filterAt >= 0 && filterAt < limitAt {
			for _, row := range fixture {
				if row.passes {
					answer = append(answer, row)
				}
			}
			answer = answer[:min(limit, len(answer))]
		} else {
			for _, row := range fixture[:min(limit, len(fixture))] {
				if row.passes {
					answer = append(answer, row)
				}
			}
		}
		rows := make([]map[string]any, len(answer))
		for i, row := range answer {
			rows[i] = map[string]any{"uuid": row.uuid, "score": row.score}
		}
		return rows, nil
	}
	r.mu.Unlock()
}

// TestQueryIsEmptyMirrored pins the emptiness bridge: the budget counts the
// OR separators between surviving words and the supplied group identifiers,
// and a query reaching the budget dispatches nothing. Expectations are
// authored from the budget rule, not read from the incumbent's fixtures.
func TestQueryIsEmptyMirrored(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name     string
		words    int
		groups   int
		q        string
		wantBool bool
	}{
		{name: "empty query", q: "", wantBool: true},
		{name: "separators only", q: "   ,,, ", wantBool: true},
		{name: "stopwords only", q: "the and of with", wantBool: true},
		{name: "single word", q: "alpha", words: 1},
		{name: "62 words three groups keeps 126", words: 62, groups: 3},
		{name: "63 words three groups reaches 128", words: 63, groups: 3, wantBool: true},
		{name: "63 words no group keeps 125", words: 63},
		{name: "64 words no group keeps 127", words: 64},
		{name: "65 words no group reaches 129", words: 65, wantBool: true},
		{name: "62 words 4 groups keeps 127", words: 62, groups: 4},
		{name: "62 words 5 groups reaches 128", words: 62, groups: 5, wantBool: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			query := test.q
			if test.words > 0 {
				query = numberedWords(test.words)
			}
			groups := make([]string, test.groups)
			for i := range test.groups {
				groups[i] = fmt.Sprintf("g%d", i)
			}
			if got := QueryIsEmptyMirrored(query, groups); got != test.wantBool {
				t.Fatalf("QueryIsEmptyMirrored(%d words, %d groups) = %t, want %t", test.words, test.groups, got, test.wantBool)
			}
		})
	}
}

// numberedWords builds a query of n non-stopword words.
func numberedWords(n int) string {
	words := make([]string, n)
	for i := range n {
		words[i] = fmt.Sprintf("w%d", i)
	}
	return strings.Join(words, " ")
}

// TestSurvivingTokens pins the token bridge: separator stripping, the
// operator words that never survive, and the casing of survivors.
func TestSurvivingTokens(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		query string
		want  []string
	}{
		{name: "plain words keep casing", query: "quick brown Fox", want: []string{"quick", "brown", "Fox"}},
		{name: "stored special characters split into tokens", query: "C++ O'Brien foo(bar)", want: []string{"C", "O", "Brien", "foo", "bar"}},
		{name: "underscore survives", query: "foo_bar baz", want: []string{"foo_bar", "baz"}},
		{name: "operator words are stopwords", query: "AND OR NOT", want: nil},
		{name: "quotes and colons are separators", query: `group_id:"alpha beta"`, want: []string{"group_id", "alpha", "beta"}},
		{name: "empty query", query: "", want: nil},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			got := SurvivingTokens(test.query)
			if len(got) != len(test.want) {
				t.Fatalf("SurvivingTokens(%q) = %v, want %v", test.query, got, test.want)
			}
			for i := range got {
				if got[i] != test.want[i] {
					t.Fatalf("SurvivingTokens(%q) = %v, want %v", test.query, got, test.want)
				}
			}
		})
	}
}

// TestResolveSearchPartitions pins the routing mirror: the no-filter shapes
// execute once on the reserved default partition, explicit groups keep their
// identifiers in caller order, and the explicit-empty partition is never a
// binding.
func TestResolveSearchPartitions(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name     string
		groups   []string
		want     []string
		wantFail bool
	}{
		{name: "nil list is the no-filter scope", groups: nil, want: []string{reservedPartition}},
		{name: "empty list is the no-filter scope", groups: []string{}, want: []string{reservedPartition}},
		{name: "singleton empty string normalizes away", groups: []string{""}, want: []string{reservedPartition}},
		{name: "reserved name keeps the reserved partition", groups: []string{"_"}, want: []string{reservedPartition}},
		{name: "default_db is an ordinary group", groups: []string{"default_db"}, want: []string{"default_db"}},
		{name: "one explicit group", groups: []string{"g1"}, want: []string{"g1"}},
		{name: "two groups keep caller order", groups: []string{"g2", "g1"}, want: []string{"g2", "g1"}},
		{name: "explicit empty entry contributes no binding", groups: []string{"", "g1"}, want: []string{"g1"}},
		{name: "invalid group is rejected", groups: []string{"bad group"}, wantFail: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			got, err := ResolveSearchPartitions(test.groups)
			if test.wantFail {
				if err == nil {
					t.Fatalf("ResolveSearchPartitions(%v) accepted an invalid group", test.groups)
				}
				return
			}
			if err != nil {
				t.Fatalf("ResolveSearchPartitions(%v): %v", test.groups, err)
			}
			if len(got) != len(test.want) {
				t.Fatalf("ResolveSearchPartitions(%v) = %v, want %v", test.groups, got, test.want)
			}
			for i := range got {
				if got[i].GroupID != test.want[i] {
					t.Fatalf("ResolveSearchPartitions(%v) = %v, want %v", test.groups, got, test.want)
				}
			}
		})
	}
}

// TestPartitionPredicateNeverNamesTheEmptyPartition enumerates every
// reachable input and proves the empty string is never a partition value:
// data stored under it is unreachable from search.
func TestPartitionPredicateNeverNamesTheEmptyPartition(t *testing.T) {
	t.Parallel()
	inputs := [][]string{nil, {}, {""}, {"_"}, {"default_db"}, {"g1"}, {"g1", "g2"}, {"", "g1"}}
	for _, groups := range inputs {
		partitions, err := ResolveSearchPartitions(groups)
		if err != nil {
			t.Fatalf("ResolveSearchPartitions(%v): %v", groups, err)
		}
		for _, partition := range partitions {
			params := map[string]any{}
			clause := PartitionPredicate(params, partition, "n")
			if params["group_id"] == "" {
				t.Fatalf("input %v produced an empty partition predicate", groups)
			}
			if clause != "n.group_id = $group_id" {
				t.Fatalf("PartitionPredicate rendered %q", clause)
			}
		}
	}
	params := map[string]any{}
	PartitionPredicate(params, SearchPartition{}, "n")
	if params["group_id"] != reservedPartition {
		t.Fatalf("a zero-value partition bound %v, want the reserved partition %q", params["group_id"], reservedPartition)
	}
}

// TestNodeFilterClauses pins the node filter surface: the label alternation
// renders as the OR expression, and unsafe or empty label lists are rejected
// before any text exists.
func TestNodeFilterClauses(t *testing.T) {
	t.Parallel()
	t.Run("nil filter renders nothing", func(t *testing.T) {
		t.Parallel()
		clauses, params, err := NodeFilterClauses(nil)
		if err != nil || len(clauses) != 0 || len(params) != 0 {
			t.Fatalf("NodeFilterClauses(nil) = %v, %v, %v", clauses, params, err)
		}
	})
	t.Run("label alternation", func(t *testing.T) {
		t.Parallel()
		clauses, params, err := NodeFilterClauses(&search.NodeSearchFilter{NodeLabels: []string{"Entity", "PilotTag"}})
		if err != nil {
			t.Fatalf("NodeFilterClauses: %v", err)
		}
		want := "(n:Entity OR n:PilotTag)"
		if len(clauses) != 1 || clauses[0] != want {
			t.Fatalf("clauses = %v, want [%q]", clauses, want)
		}
		if len(params) != 0 {
			t.Fatalf("params = %v, want none", params)
		}
	})
	t.Run("unsafe label rejected", func(t *testing.T) {
		t.Parallel()
		if _, _, err := NodeFilterClauses(&search.NodeSearchFilter{NodeLabels: []string{"Entity) MATCH (x"}}); err == nil {
			t.Fatal("NodeFilterClauses accepted an unsafe label")
		}
	})
	t.Run("empty label list rejected", func(t *testing.T) {
		t.Parallel()
		if _, _, err := NodeFilterClauses(&search.NodeSearchFilter{NodeLabels: []string{}}); err == nil {
			t.Fatal("NodeFilterClauses accepted an empty label list")
		}
	})
}

// TestEdgeFilterClauses pins the complete edge filter surface: field order,
// param keying, OR-of-AND date groups, absent dates binding nil, and the
// endpoint label alternation on both endpoints.
func TestEdgeFilterClauses(t *testing.T) {
	t.Parallel()
	early := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	late := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)
	filter := &search.EdgeSearchFilter{
		EdgeTypes:           []string{"WORKS_ON"},
		EdgeUUIDs:           []string{"fact-1"},
		EdgeSourceNodeUUIDs: []string{"ent-1"},
		EdgeTargetNodeUUIDs: []string{"ent-2"},
		NodeLabels:          []string{"Entity", "PilotTag"},
		ValidAt: [][]search.DateFilter{
			{{Date: &early, Op: search.DateGte}, {Date: &late, Op: search.DateLt}},
			{{Date: &late, Op: search.DateGt}},
		},
		InvalidAt: [][]search.DateFilter{{{Op: search.DateIsNull}}},
		CreatedAt: [][]search.DateFilter{{{Date: &early, Op: search.DateLte}}},
		ExpiredAt: [][]search.DateFilter{{{Date: &late, Op: search.DateIsNotNull}}},
	}
	clauses, params, err := EdgeFilterClauses(filter)
	if err != nil {
		t.Fatalf("EdgeFilterClauses: %v", err)
	}
	wantClauses := []string{
		"e.name in $edge_types",
		"e.uuid in $edge_uuids",
		"n.uuid IN $edge_source_node_uuids",
		"m.uuid IN $edge_target_node_uuids",
		"(n:Entity OR n:PilotTag) AND (m:Entity OR m:PilotTag)",
		"((e.valid_at >= $valid_at_0_0) AND (e.valid_at < $valid_at_0_1) OR (e.valid_at > $valid_at_1_0))",
		"((e.invalid_at IS NULL))",
		"((e.created_at <= $created_at_0_0))",
		"((e.expired_at IS NOT NULL))",
	}
	if len(clauses) != len(wantClauses) {
		t.Fatalf("clauses = %v, want %v", clauses, wantClauses)
	}
	for i := range clauses {
		if clauses[i] != wantClauses[i] {
			t.Fatalf("clause %d = %q, want %q", i, clauses[i], wantClauses[i])
		}
	}
	wantParams := map[string]string{
		"valid_at_0_0":   "2026-01-01T00:00:00+00:00",
		"valid_at_0_1":   "2026-02-01T00:00:00+00:00",
		"valid_at_1_0":   "2026-02-01T00:00:00+00:00",
		"created_at_0_0": "2026-01-01T00:00:00+00:00",
	}
	for key, want := range wantParams {
		if params[key] != want {
			t.Fatalf("param %q = %v, want %q", key, params[key], want)
		}
	}
	// Parallel OR groups keep their own keys instead of overwriting each
	// other, and the null operators bind nothing.
	if _, present := params["valid_at_0_1"]; !present {
		t.Fatal("the second comparison of the first OR group bound no parameter")
	}
	for _, key := range []string{"invalid_at_0_0", "expired_at_0_0"} {
		if _, present := params[key]; present {
			t.Fatalf("the null operator bound parameter %q", key)
		}
	}
}

// TestEdgeFilterClausesBindsNilForAbsentDates proves a value operator with
// an absent date binds a Go nil rather than any client-specific null
// sentinel: the Bolt parameter boundary has no sentinel type.
func TestEdgeFilterClausesBindsNilForAbsentDates(t *testing.T) {
	t.Parallel()
	filter := &search.EdgeSearchFilter{
		ValidAt: [][]search.DateFilter{{{Op: search.DateGt}}},
	}
	params, fragments := dateClauses("valid_at", filter.ValidAt)
	value, present := params["valid_at_0_0"]
	if !present {
		t.Fatal("the value operator bound no parameter")
	}
	if value != nil {
		t.Fatalf("the absent date bound %#v, want a nil", value)
	}
	if _, sentinel := value.(incumbent.NullValue); sentinel {
		t.Fatal("the absent date bound the FalkorDB client's null sentinel")
	}
	want := "((e.valid_at > $valid_at_0_0))"
	if len(fragments) != 1 || fragments[0] != want {
		t.Fatalf("fragments = %v, want [%q]", fragments, want)
	}
}

// TestCandidatesFromRowsPreservesOrder pins the row mapping: the statement's
// order is the ranking, so the adapter never re-sorts, and malformed rows are
// reported instead of decoded as zero values.
func TestCandidatesFromRowsPreservesOrder(t *testing.T) {
	t.Parallel()
	rows := []map[string]any{
		{"uuid": "b", "score": 0.9},
		{"uuid": "a", "score": 0.9},
		{"uuid": "c", "score": int64(1)},
	}
	candidates, err := candidatesFromRows(rows, "test")
	if err != nil {
		t.Fatalf("candidatesFromRows: %v", err)
	}
	wantOrder := []string{"b", "a", "c"}
	for i, candidate := range candidates {
		if candidate.UUID != wantOrder[i] {
			t.Fatalf("candidate %d = %q, want %q", i, candidate.UUID, wantOrder[i])
		}
	}
	if candidates[2].Score != 1 {
		t.Fatalf("integer score decoded as %v", candidates[2].Score)
	}
	if _, err := candidatesFromRows([]map[string]any{{"score": 1.0}}, "test"); err == nil {
		t.Fatal("a row without a uuid decoded without an error")
	}
	if _, err := candidatesFromRows([]map[string]any{{"uuid": "a", "score": "high"}}, "test"); err == nil {
		t.Fatal("a non-numeric score decoded without an error")
	}
}

// TestEmbeddingsFromRowsSkipsRowsWithoutVector pins the loader contract: a
// candidate without a stored vector drops out of the reranker's input.
func TestEmbeddingsFromRowsSkipsRowsWithoutVector(t *testing.T) {
	t.Parallel()
	rows := []map[string]any{
		{"uuid": "a", "name_embedding": []float32{0.5, 1}},
		{"uuid": "b", "name_embedding": nil},
		{"uuid": "c"},
		{"uuid": "d", "name_embedding": []any{0.25, int64(1)}},
	}
	vectors, err := embeddingsFromRows(rows, "name_embedding", "test")
	if err != nil {
		t.Fatalf("embeddingsFromRows: %v", err)
	}
	if len(vectors) != 2 {
		t.Fatalf("vectors = %v, want two entries", vectors)
	}
	if got := vectors["a"]; len(got) != 2 || got[0] != 0.5 || got[1] != 1 {
		t.Fatalf("vector a = %v", got)
	}
	if got := vectors["d"]; len(got) != 2 || got[0] != 0.25 || got[1] != 1 {
		t.Fatalf("vector d = %v", got)
	}
}

// checkRegisterAgainstRecord is the cross-file acceptance check of a
// deviation register: the register must hold exactly the accepted rows of
// the decision record for its provider, plus exactly one row carrying the
// owner adjudication's derivation. Both directions are proven here, and the
// derivation row must be sourced and carry a live check like any live row.
func checkRegisterAgainstRecord(provider string, rows []Deviation, acceptedIDs []string) error {
	register := make(map[string]Deviation, len(rows))
	for _, row := range rows {
		register[row.ID] = row
	}
	for _, id := range acceptedIDs {
		row, present := register[id]
		if !present {
			return fmt.Errorf("the %s register lacks the accepted row %q", provider, id)
		}
		if row.Source != sourceDecisionRecord {
			return fmt.Errorf("the %s row %q names the source %q, want %q", provider, id, row.Source, sourceDecisionRecord)
		}
		delete(register, id)
	}
	derivations := 0
	for id, row := range register {
		if row.Source != sourceAdjudication5 {
			return fmt.Errorf("the %s register carries %q, which neither the accepted set nor the adjudication covers", provider, id)
		}
		derivations++
		if row.LiveCheckID == "" {
			return fmt.Errorf("the %s derivation row %q names no live check", provider, id)
		}
	}
	if derivations != 1 {
		return fmt.Errorf("the %s register carries %d adjudication derivations, want exactly one", provider, derivations)
	}
	return nil
}

// TestEdgeFilterSurfaceCoversEveryDateFieldOperator pins the complete date
// surface: all four edge date fields against all eight operators, each
// asserting the operator's own comparison text and its own parameter key.
// The six value operators render their own parameter, the two null checks
// render without one, and no operator falls back to another's text.
func TestEdgeFilterSurfaceCoversEveryDateFieldOperator(t *testing.T) {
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
			clauses, params, err := EdgeFilterClauses(filter)
			if err != nil {
				t.Fatalf("%s %v: %v", field, operator.op, err)
			}
			key := fmt.Sprintf("%s_0_0", field)
			wantClause := fmt.Sprintf("((e.%s %s))", field, operator.fragment)
			if operator.bindsDate {
				wantClause = fmt.Sprintf("((e.%s %s $%s))", field, operator.fragment, key)
			}
			if len(clauses) != 1 || clauses[0] != wantClause {
				t.Fatalf("%s %v rendered %v, want [%q]", field, operator.op, clauses, wantClause)
			}
			value, bound := params[key]
			if !operator.bindsDate {
				if bound {
					t.Fatalf("%s %v bound the parameter %q", field, operator.op, key)
				}
				continue
			}
			if !bound {
				t.Fatalf("%s %v bound no parameter", field, operator.op)
			}
			if value != "2026-03-04T05:06:07+00:00" {
				t.Fatalf("%s %v bound %v", field, operator.op, value)
			}
		}
	}
}

// TestTemporalSerializationFractionOmitted pins the rendered text of a bound
// whose microseconds are zero: no fractional digits appear, so a caller's
// whole-second bound keeps its exact spelling on the wire. The same field's
// abstain alternative is pinned alongside it to show null checks bind nothing.
func TestTemporalSerializationFractionOmitted(t *testing.T) {
	t.Parallel()
	lower := time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)
	upper := time.Date(2026, 1, 16, 10, 0, 0, 0, time.UTC)
	filter := &search.EdgeSearchFilter{
		ValidAt:   [][]search.DateFilter{{{Date: new(lower), Op: search.DateGte}}},
		InvalidAt: [][]search.DateFilter{{{Date: new(upper), Op: search.DateLte}}, {{Op: search.DateIsNull}}},
	}
	clauses, params, err := EdgeFilterClauses(filter)
	if err != nil {
		t.Fatalf("EdgeFilterClauses: %v", err)
	}
	wantClauses := []string{
		"((e.valid_at >= $valid_at_0_0))",
		"((e.invalid_at <= $invalid_at_0_0) OR (e.invalid_at IS NULL))",
	}
	if !slices.Equal(clauses, wantClauses) {
		t.Fatalf("clauses = %v, want %v", clauses, wantClauses)
	}
	wantParams := map[string]string{
		"valid_at_0_0":   "2026-01-15T10:00:00+00:00",
		"invalid_at_0_0": "2026-01-16T10:00:00+00:00",
	}
	if len(params) != len(wantParams) {
		t.Fatalf("params = %v, want exactly %v", params, wantParams)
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

// TestTemporalSerializationTruncatedFraction pins the rendered text of a
// bound carrying microseconds: exactly six fractional digits appear, the
// precision stored timestamps are written in and the precision every parsed
// bound is truncated to before it reaches a renderer.
func TestTemporalSerializationTruncatedFraction(t *testing.T) {
	t.Parallel()
	lower := time.Date(2026, 1, 15, 10, 0, 0, 123456000, time.UTC)
	upper := time.Date(2026, 1, 15, 11, 30, 45, 654321000, time.UTC)
	filter := &search.EdgeSearchFilter{
		ValidAt:   [][]search.DateFilter{{{Date: new(lower), Op: search.DateGte}}},
		CreatedAt: [][]search.DateFilter{{{Date: new(upper), Op: search.DateLt}}, {{Op: search.DateIsNotNull}}},
	}
	clauses, params, err := EdgeFilterClauses(filter)
	if err != nil {
		t.Fatalf("EdgeFilterClauses: %v", err)
	}
	wantClauses := []string{
		"((e.valid_at >= $valid_at_0_0))",
		"((e.created_at < $created_at_0_0) OR (e.created_at IS NOT NULL))",
	}
	if !slices.Equal(clauses, wantClauses) {
		t.Fatalf("clauses = %v, want %v", clauses, wantClauses)
	}
	wantParams := map[string]string{
		"valid_at_0_0":   "2026-01-15T10:00:00.123456+00:00",
		"created_at_0_0": "2026-01-15T11:30:45.654321+00:00",
	}
	if len(params) != len(wantParams) {
		t.Fatalf("params = %v, want exactly %v", params, wantParams)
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
