package temporallane

import (
	"reflect"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestFilterGroupShapes pins the engine representation each shape submits,
// including which fields are left nil and where the null-abstaining
// alternative appears. It runs without any provider, so a mistake here is
// caught before a live run is started.
func TestFilterGroupShapes(t *testing.T) {
	lower := mustTime("2024-03-01T00:00:00Z")
	upper := mustTime("2024-09-01T00:00:00Z")
	instant := mustTime("2024-06-15T12:00:00Z")
	abstain := []search.DateFilter{{Op: search.DateIsNull}}

	cases := []struct {
		name    string
		bounds  bounds
		valid   [][]search.DateFilter
		invalid [][]search.DateFilter
		created [][]search.DateFilter
	}{
		{
			name:   "unfiltered",
			bounds: bounds{},
		},
		{
			name:   "valid_at_after carries the abstain alternative",
			bounds: bounds{validAfter: new(lower)},
			valid:  [][]search.DateFilter{abstain, {{Date: new(lower), Op: search.DateGte}}},
		},
		{
			name:   "valid_at_before carries the abstain alternative",
			bounds: bounds{validBefore: new(upper)},
			valid:  [][]search.DateFilter{abstain, {{Date: new(upper), Op: search.DateLte}}},
		},
		{
			name:   "valid_at_range is one conjunction beside the abstain alternative",
			bounds: bounds{validAfter: new(lower), validBefore: new(upper)},
			valid: [][]search.DateFilter{abstain, {
				{Date: new(lower), Op: search.DateGte},
				{Date: new(upper), Op: search.DateLte},
			}},
		},
		{
			name:    "invalid_at_after carries the abstain alternative",
			bounds:  bounds{invalidAfter: new(instant)},
			invalid: [][]search.DateFilter{abstain, {{Date: new(instant), Op: search.DateGte}}},
		},
		{
			name:    "invalid_at_before carries no abstain alternative",
			bounds:  bounds{invalidBefore: new(instant)},
			invalid: [][]search.DateFilter{{{Date: new(instant), Op: search.DateLte}}},
		},
		{
			name:   "invalid_at_range is one conjunction with no abstain alternative",
			bounds: bounds{invalidAfter: new(lower), invalidBefore: new(instant)},
			invalid: [][]search.DateFilter{{
				{Date: new(lower), Op: search.DateGte},
				{Date: new(instant), Op: search.DateLte},
			}},
		},
		{
			name:   "point in time uses the half-open window with abstain arms",
			bounds: bounds{asOf: new(instant)},
			valid:  [][]search.DateFilter{abstain, {{Date: new(instant), Op: search.DateLte}}},
			invalid: [][]search.DateFilter{
				abstain,
				{{Date: new(instant), Op: search.DateGt}},
			},
		},
		{
			name:    "created_at bounds are inclusive and never abstain",
			bounds:  bounds{createdAfter: new(lower), createdBefore: new(upper)},
			created: [][]search.DateFilter{{{Date: new(lower), Op: search.DateGte}, {Date: new(upper), Op: search.DateLte}}},
		},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			filter := testCase.bounds.edgeFilter()
			if !reflect.DeepEqual(filter.ValidAt, testCase.valid) {
				t.Errorf("valid_at groups are %v, want %v", filter.ValidAt, testCase.valid)
			}
			if !reflect.DeepEqual(filter.InvalidAt, testCase.invalid) {
				t.Errorf("invalid_at groups are %v, want %v", filter.InvalidAt, testCase.invalid)
			}
			if !reflect.DeepEqual(filter.CreatedAt, testCase.created) {
				t.Errorf("created_at groups are %v, want %v", filter.CreatedAt, testCase.created)
			}
			if filter.ExpiredAt != nil {
				t.Errorf("the expiry field carries groups %v where the shapes never set it", filter.ExpiredAt)
			}
		})
	}
}

// TestReferencePredicate pins the in-memory judgement of one stored interval,
// including the split null rule and the half-open point-in-time boundaries.
func TestReferencePredicate(t *testing.T) {
	lower := mustTime("2024-03-01T00:00:00Z")
	upper := mustTime("2024-09-01T00:00:00Z")
	instant := mustTime("2024-06-15T12:00:00Z")
	created := mustTime("2024-12-01T00:00:00Z")
	micro := time.Microsecond

	interval := func(valid, invalid *time.Time) storedInterval {
		return storedInterval{uuid: "fact", validAt: valid, invalidAt: invalid, createdAt: created}
	}

	cases := []struct {
		name     string
		bounds   bounds
		interval storedInterval
		want     bool
	}{
		{"unknown start abstains from a lower bound", bounds{validAfter: new(lower)}, interval(nil, nil), true},
		{"unknown start abstains from a range", bounds{validAfter: new(lower), validBefore: new(instant)}, interval(nil, nil), true},
		{"unknown end passes a lower bound", bounds{invalidAfter: new(lower)}, interval(new(lower), nil), true},
		{"unknown end fails an upper bound", bounds{invalidBefore: new(instant)}, interval(new(lower), nil), false},
		{"unknown end fails a range", bounds{invalidAfter: new(lower), invalidBefore: new(instant)}, interval(new(lower), nil), false},
		{"start exactly at the lower bound is inside", bounds{validAfter: new(lower)}, interval(new(lower), nil), true},
		{"start one microsecond below the lower bound is outside", bounds{validAfter: new(lower)}, interval(new(lower.Add(-micro)), nil), false},
		{"start one microsecond above the upper bound is outside", bounds{validBefore: new(upper)}, interval(new(upper.Add(micro)), nil), false},
		{"start exactly at the upper bound is inside", bounds{validBefore: new(upper)}, interval(new(upper), nil), true},
		{"start exactly at the instant is inside the window", bounds{asOf: new(instant)}, interval(new(instant), nil), true},
		{"end exactly at the instant is outside the window", bounds{asOf: new(instant)}, interval(new(lower), new(instant)), false},
		{"end one microsecond after the instant is inside the window", bounds{asOf: new(instant)}, interval(new(lower), new(instant.Add(micro))), true},
		{"end one microsecond before the instant is outside the window", bounds{asOf: new(instant)}, interval(new(lower), new(instant.Add(-micro))), false},
		{"unknown end is inside the window", bounds{asOf: new(instant)}, interval(new(lower), nil), true},
		{"unknown start and end is inside the window", bounds{asOf: new(instant)}, interval(nil, nil), true},
		{"both window arms must hold", bounds{asOf: new(instant)}, interval(new(instant.Add(micro)), nil), false},
		{"creation bound is inclusive", bounds{createdAfter: new(created)}, interval(nil, nil), true},
		{"creation bound excludes an earlier stamp", bounds{createdAfter: new(created.Add(micro))}, interval(nil, nil), false},
	}

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			if got := testCase.bounds.admits(testCase.interval); got != testCase.want {
				t.Errorf("admit is %t, want %t", got, testCase.want)
			}
		})
	}
}

// TestBoundsRejectPointInTimeWithValidityBounds pins that a shape combining
// the alternatives is refused before it reaches the engine.
func TestBoundsRejectPointInTimeWithValidityBounds(t *testing.T) {
	instant := mustTime("2024-06-15T12:00:00Z")
	combined := bounds{asOf: new(instant), validAfter: new(instant)}
	if err := combined.validate(); err == nil {
		t.Fatalf("a shape combining a point-in-time instant with explicit validity bounds was accepted; the two are alternatives")
	}
	if err := (bounds{asOf: new(instant)}).validate(); err != nil {
		t.Errorf("a plain point-in-time shape was rejected: %v", err)
	}
	if err := (bounds{validAfter: new(instant)}).validate(); err != nil {
		t.Errorf("a plain validity bound was rejected: %v", err)
	}
}
