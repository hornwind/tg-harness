package driver

import (
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// fixtureDateFilter is the JSON shape of one date filter in the parity
// fixtures (internal/graphmemory/testdata/parity/filters).
type fixtureDateFilter struct {
	Date     *string `json:"date"`
	Operator string  `json:"operator"`
}

type fixtureCase struct {
	ID                    string          `json:"id"`
	Input                 json.RawMessage `json:"input"`
	ExpectedFilterQueries []string        `json:"expected_filter_queries"`
	ExpectedFilterParams  map[string]any  `json:"expected_filter_params"`
}

func loadFixture(t *testing.T, name string) []fixtureCase {
	t.Helper()
	raw, err := os.ReadFile(fmt.Sprintf("../testdata/parity/filters/%s", name))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	var doc struct {
		Cases []fixtureCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("parse fixture %s: %v", name, err)
	}
	if len(doc.Cases) == 0 {
		t.Fatalf("fixture %s carries no cases", name)
	}
	return doc.Cases
}

// fixtureDateOp maps a fixture operator string to its DateOp.
func fixtureDateOp(t *testing.T, op string) search.DateOp {
	t.Helper()
	for _, candidate := range []search.DateOp{search.DateEq, search.DateNeq, search.DateGt, search.DateLt, search.DateGte, search.DateLte, search.DateIsNull, search.DateIsNotNull} {
		if candidate.String() == op {
			return candidate
		}
	}
	t.Fatalf("fixture operator %q has no DateOp", op)
	return 0
}

// fixtureDateGroups converts one field's fixture groups.
func fixtureDateGroups(t *testing.T, raw []any) [][]search.DateFilter {
	t.Helper()
	groups := make([][]search.DateFilter, len(raw))
	for i, groupRaw := range raw {
		entries, ok := groupRaw.([]any)
		if !ok {
			t.Fatalf("date group %d is not a list", i)
		}
		groups[i] = make([]search.DateFilter, len(entries))
		for j, entryRaw := range entries {
			var entry fixtureDateFilter
			blob, err := json.Marshal(entryRaw)
			if err != nil {
				t.Fatalf("date filter at group %d position %d: %v", i, j, err)
			}
			if err := json.Unmarshal(blob, &entry); err != nil {
				t.Fatalf("date filter at group %d position %d: %v", i, j, err)
			}
			df := search.DateFilter{Op: fixtureDateOp(t, entry.Operator)}
			if entry.Date != nil {
				instant, err := utils.ParseFlexible(*entry.Date)
				if err != nil {
					t.Fatalf("fixture date %q: %v", *entry.Date, err)
				}
				df.Date = &instant
			}
			groups[i][j] = df
		}
	}
	return groups
}

// fixtureEdgeFilter builds an EdgeSearchFilter from a fixture input map.
func fixtureEdgeFilter(t *testing.T, input map[string]any) *search.EdgeSearchFilter {
	t.Helper()
	filter := &search.EdgeSearchFilter{}
	stringField := func(key string) []string {
		raw, present := input[key]
		if !present {
			return nil
		}
		entries := raw.([]any)
		out := make([]string, len(entries))
		for i, entry := range entries {
			out[i] = entry.(string)
		}
		return out
	}
	filter.EdgeTypes = stringField("edge_types")
	filter.EdgeUUIDs = stringField("edge_uuids")
	filter.EdgeSourceNodeUUIDs = stringField("edge_source_node_uuids")
	filter.EdgeTargetNodeUUIDs = stringField("edge_target_node_uuids")
	filter.NodeLabels = stringField("node_labels")
	for field, target := range map[string]*[][]search.DateFilter{
		"valid_at":   &filter.ValidAt,
		"invalid_at": &filter.InvalidAt,
		"created_at": &filter.CreatedAt,
		"expired_at": &filter.ExpiredAt,
	} {
		if raw, present := input[field]; present {
			groups := fixtureDateGroups(t, raw.([]any))
			*target = groups
		}
	}
	return filter
}

// assertParamsEqual compares produced parameters against the JSON-decoded
// expectations: strings byte-wise, absent dates as the null sentinel,
// string lists element-wise.
func assertParamsEqual(t *testing.T, got map[string]any, want map[string]any) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("parameter keys %v, want %v", mapKeys(got), mapKeys(want))
	}
	for key, wantValue := range want {
		gotValue, present := got[key]
		if !present {
			t.Fatalf("parameter %q missing; got %v", key, mapKeys(got))
		}
		switch typed := wantValue.(type) {
		case nil:
			if _, isNull := gotValue.(NullValue); !isNull {
				t.Fatalf("parameter %q = %#v, want the null sentinel", key, gotValue)
			}
		case string:
			if gotValue != typed {
				t.Fatalf("parameter %q = %#v, want %q", key, gotValue, typed)
			}
		case []any:
			elements, ok := gotValue.([]string)
			if !ok || len(elements) != len(typed) {
				t.Fatalf("parameter %q = %#v, want the string list %v", key, gotValue, typed)
			}
			for i, element := range typed {
				if elements[i] != element.(string) {
					t.Fatalf("parameter %q[%d] = %q, want %q", key, i, elements[i], element.(string))
				}
			}
		default:
			t.Fatalf("parameter %q: unsupported expectation type %T", key, wantValue)
		}
	}
}

func mapKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for key := range m {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys
}

// The node filter surface applies its whole (single) field: label
// alternation inlined on n, empty-but-present included, consuming the
// filter_fields parity fixtures byte-for-byte.
func TestNodeFilterSurfaceAppliesAllFields(t *testing.T) {
	t.Parallel()
	for _, tc := range loadFixture(t, "filter_fields.json") {
		if !strings.HasPrefix(tc.ID, "node_") {
			continue
		}
		var input map[string]any
		if err := json.Unmarshal(tc.Input, &input); err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		filter := &search.NodeSearchFilter{}
		if raw, present := input["node_labels"]; present {
			entries := raw.([]any)
			filter.NodeLabels = make([]string, len(entries))
			for i, entry := range entries {
				filter.NodeLabels[i] = entry.(string)
			}
		}
		if filter.NodeLabels == nil {
			filter = nil
		}
		if tc.ID == "node_node_labels_empty" {
			if _, _, err := nodeFilterClauses(filter); err == nil {
				t.Fatalf("%s: an explicitly empty label list must be rejected", tc.ID)
			} else if graphErr, ok := err.(*grapherr.Error); !ok || graphErr.Kind != grapherr.KindValidation {
				t.Fatalf("%s: rejection must be Validation-kind, got %v", tc.ID, err)
			}
			continue
		}
		clauses, params, err := nodeFilterClauses(filter)
		if err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		if !slices.Equal(clauses, tc.ExpectedFilterQueries) {
			t.Errorf("%s: clauses %q, want %q", tc.ID, clauses, tc.ExpectedFilterQueries)
		}
		assertParamsEqual(t, params, tc.ExpectedFilterParams)
		if filter != nil && !filter.AnySet() {
			t.Errorf("%s: AnySet must be true when a field is set", tc.ID)
		}
	}
	var unset search.NodeSearchFilter
	if unset.AnySet() {
		t.Error("AnySet must be false with no fields set")
	}
}

// The edge filter surface applies every field it exposes, in the pinned
// field order, consuming the filter_fields parity fixtures byte-for-byte.
func TestEdgeFilterSurfaceAppliesAllFields(t *testing.T) {
	t.Parallel()
	for _, tc := range loadFixture(t, "filter_fields.json") {
		if !strings.HasPrefix(tc.ID, "edge_") {
			continue
		}
		var input map[string]any
		if err := json.Unmarshal(tc.Input, &input); err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		var filter *search.EdgeSearchFilter
		if len(input) > 0 {
			filter = fixtureEdgeFilter(t, input)
		}
		clauses, params, err := edgeFilterClauses(filter)
		if err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		if !slices.Equal(clauses, tc.ExpectedFilterQueries) {
			t.Errorf("%s: clauses %q, want %q", tc.ID, clauses, tc.ExpectedFilterQueries)
		}
		assertParamsEqual(t, params, tc.ExpectedFilterParams)
	}
	// Every field alone sets AnySet and renders a clause naming it.
	fields := map[string]func(f *search.EdgeSearchFilter){
		"edge_types":             func(f *search.EdgeSearchFilter) { f.EdgeTypes = []string{"RELATES_TO"} },
		"edge_uuids":             func(f *search.EdgeSearchFilter) { f.EdgeUUIDs = []string{"u"} },
		"edge_source_node_uuids": func(f *search.EdgeSearchFilter) { f.EdgeSourceNodeUUIDs = []string{"s"} },
		"edge_target_node_uuids": func(f *search.EdgeSearchFilter) { f.EdgeTargetNodeUUIDs = []string{"t"} },
		"node_labels":            func(f *search.EdgeSearchFilter) { f.NodeLabels = []string{"Entity"} },
		"valid_at":               func(f *search.EdgeSearchFilter) { f.ValidAt = dateGroups(after(t, "2026-01-01T00:00:00Z")) },
		"invalid_at":             func(f *search.EdgeSearchFilter) { f.InvalidAt = dateGroups(after(t, "2026-01-01T00:00:00Z")) },
		"created_at":             func(f *search.EdgeSearchFilter) { f.CreatedAt = dateGroups(after(t, "2026-01-01T00:00:00Z")) },
		"expired_at":             func(f *search.EdgeSearchFilter) { f.ExpiredAt = dateGroups(after(t, "2026-01-01T00:00:00Z")) },
	}
	for name, set := range fields {
		filter := &search.EdgeSearchFilter{}
		set(filter)
		if !filter.AnySet() {
			t.Errorf("field %s alone must set AnySet", name)
		}
		clauses, _, err := edgeFilterClauses(filter)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(clauses) != 1 {
			t.Errorf("field %s rendered %d clauses, want 1", name, len(clauses))
		}
		if err := filter.Validate(); err != nil {
			t.Errorf("field %s: unexpected validation error: %v", name, err)
		}
	}
	var unset search.EdgeSearchFilter
	if unset.AnySet() {
		t.Error("AnySet must be false with no fields set")
	}
	if !search.Eligible(&unset) {
		t.Error("an unset filter must be eligible")
	}
}

// Date parameters carry the composite i_j keying (OR index _ AND index)
// so parallel OR groups never overwrite each other - the upstream
// inner-index-only bug stays fixed. Consumes the date_filters parity
// fixtures byte-for-byte, including the degenerate "()" and "( OR )"
// renderings.
func TestDateParamsIJKeying(t *testing.T) {
	t.Parallel()
	for _, tc := range loadFixture(t, "date_filters.json") {
		var input map[string]any
		if err := json.Unmarshal(tc.Input, &input); err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		var filter *search.EdgeSearchFilter
		if len(input) > 0 {
			filter = fixtureEdgeFilter(t, input)
		}
		clauses, params, err := edgeFilterClauses(filter)
		if err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		if !slices.Equal(clauses, tc.ExpectedFilterQueries) {
			t.Errorf("%s: clauses %q, want %q", tc.ID, clauses, tc.ExpectedFilterQueries)
		}
		assertParamsEqual(t, params, tc.ExpectedFilterParams)
		// Every bound parameter key is composite: field_i_j with numeric
		// indexes (field names may themselves contain underscores).
		for key := range params {
			if !compositeKeyPattern.MatchString(key) {
				t.Errorf("%s: non-composite parameter key %q reintroduces the collision", tc.ID, key)
			}
		}
	}
}

// compositeKeyPattern matches field_i_j with numeric i and j.
var compositeKeyPattern = regexp.MustCompile(`^[a-z_]+_\d+_\d+$`)

// Two populated OR groups emit distinct parameter sets - group 0 keyed
// _0_j and group 1 keyed _1_j - and both OR indexes appear.
func TestDateParamsORGroupsDoNotCollide(t *testing.T) {
	t.Parallel()
	groups := [][]search.DateFilter{
		{after(t, "2026-01-01T00:00:00Z"), before(t, "2026-06-01T00:00:00Z")},
		{after(t, "2027-01-01T00:00:00Z")},
	}
	params, fragments, err := DateParams("valid_at", groups)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"valid_at_0_0": utils.FormatPythonISO(*groups[0][0].Date),
		"valid_at_0_1": utils.FormatPythonISO(*groups[0][1].Date),
		"valid_at_1_0": utils.FormatPythonISO(*groups[1][0].Date),
	}
	if len(params) != len(want) {
		t.Fatalf("params %v, want exactly %v", params, mapKeys(want))
	}
	for key, value := range want {
		if params[key] != value {
			t.Errorf("param %q = %#v, want %#v", key, params[key], value)
		}
	}
	orIndexes := map[string]bool{}
	for key := range params {
		parts := strings.Split(key, "_")
		orIndexes[parts[len(parts)-2]] = true
	}
	if !orIndexes["0"] || !orIndexes["1"] {
		t.Fatalf("both OR groups must be represented, got %v", orIndexes)
	}
	wantFragment := "((e.valid_at > $valid_at_0_0) AND (e.valid_at < $valid_at_0_1) OR (e.valid_at > $valid_at_1_0))"
	if len(fragments) != 1 || fragments[0] != wantFragment {
		t.Errorf("fragment %q, want %q", fragments, wantFragment)
	}
}

func after(t *testing.T, iso string) search.DateFilter {
	t.Helper()
	return dateAt(t, iso, search.DateGt)
}

func before(t *testing.T, iso string) search.DateFilter {
	t.Helper()
	return dateAt(t, iso, search.DateLt)
}

func dateAt(t *testing.T, iso string, op search.DateOp) search.DateFilter {
	t.Helper()
	instant, err := utils.ParseFlexible(iso)
	if err != nil {
		t.Fatalf("parse %s: %v", iso, err)
	}
	return search.DateFilter{Date: &instant, Op: op}
}

func dateGroups(filters ...search.DateFilter) [][]search.DateFilter {
	return [][]search.DateFilter{filters}
}

// TestTemporalSerializationFractionOmitted pins the rendered text of a
// whole-second bound: no fractional digits appear, so a caller's bound keeps
// its exact spelling on the wire. The abstain alternative of the next field is
// pinned with it to show a null check binds no parameter at all.
func TestTemporalSerializationFractionOmitted(t *testing.T) {
	t.Parallel()
	lower := dateAt(t, "2026-01-15T10:00:00Z", search.DateGte)
	upper := dateAt(t, "2026-01-16T10:00:00Z", search.DateLte)
	params, fragments, err := DateParams("valid_at", dateGroups(lower, upper))
	if err != nil {
		t.Fatalf("DateParams: %v", err)
	}
	wantFragment := "((e.valid_at >= $valid_at_0_0) AND (e.valid_at <= $valid_at_0_1))"
	if len(fragments) != 1 || fragments[0] != wantFragment {
		t.Fatalf("fragment %q, want %q", fragments, wantFragment)
	}
	want := map[string]any{
		"valid_at_0_0": "2026-01-15T10:00:00+00:00",
		"valid_at_0_1": "2026-01-16T10:00:00+00:00",
	}
	if len(params) != len(want) {
		t.Fatalf("params %v, want exactly %v", params, mapKeys(want))
	}
	for key, value := range want {
		if params[key] != value {
			t.Fatalf("param %q = %v, want %q", key, params[key], value)
		}
	}
	if got := utils.FormatPythonISO(*lower.Date); got != want["valid_at_0_0"] {
		t.Fatalf("the formatter renders the lower bound as %q", got)
	}
	if got := utils.FormatPythonISO(*upper.Date); got != want["valid_at_0_1"] {
		t.Fatalf("the formatter renders the upper bound as %q", got)
	}
	nullParams, nullFragments, err := DateParams("invalid_at", dateGroups(search.DateFilter{Op: search.DateIsNull}))
	if err != nil {
		t.Fatalf("DateParams: %v", err)
	}
	if len(nullParams) != 0 {
		t.Fatalf("the null check bound %v", nullParams)
	}
	wantNullFragment := "((e.invalid_at IS NULL))"
	if len(nullFragments) != 1 || nullFragments[0] != wantNullFragment {
		t.Fatalf("fragment %q, want %q", nullFragments, wantNullFragment)
	}
}

// TestTemporalSerializationTruncatedFraction pins the rendered text of a
// bound carrying microseconds: exactly six fractional digits, the precision
// stored timestamps are written in and the precision every parsed bound is
// truncated to before it reaches a renderer.
func TestTemporalSerializationTruncatedFraction(t *testing.T) {
	t.Parallel()
	lower := dateAt(t, "2026-01-15T10:00:00.123456Z", search.DateGte)
	upper := dateAt(t, "2026-01-15T11:30:45.654321Z", search.DateLt)
	params, fragments, err := DateParams("valid_at", dateGroups(lower, upper))
	if err != nil {
		t.Fatalf("DateParams: %v", err)
	}
	wantFragment := "((e.valid_at >= $valid_at_0_0) AND (e.valid_at < $valid_at_0_1))"
	if len(fragments) != 1 || fragments[0] != wantFragment {
		t.Fatalf("fragment %q, want %q", fragments, wantFragment)
	}
	want := map[string]any{
		"valid_at_0_0": "2026-01-15T10:00:00.123456+00:00",
		"valid_at_0_1": "2026-01-15T11:30:45.654321+00:00",
	}
	if len(params) != len(want) {
		t.Fatalf("params %v, want exactly %v", params, mapKeys(want))
	}
	for key, value := range want {
		if params[key] != value {
			t.Fatalf("param %q = %v, want %q", key, params[key], value)
		}
	}
	if got := utils.FormatPythonISO(*lower.Date); got != want["valid_at_0_0"] {
		t.Fatalf("the formatter renders the lower bound as %q", got)
	}
	if got := utils.FormatPythonISO(*upper.Date); got != want["valid_at_0_1"] {
		t.Fatalf("the formatter renders the upper bound as %q", got)
	}
}
