package driver_test

import (
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

func mustParam(t *testing.T, in any, role string) any {
	t.Helper()
	got, err := driver.ToParam(in, role)
	if err != nil {
		t.Fatalf("ToParam(%T) rejected: %v", in, err)
	}
	return got
}

func wantValidation(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		t.Fatal("value accepted")
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindValidation {
		t.Fatalf("rejection must be Validation-kind, got %v", err)
	}
}

func wantRoleNamed(t *testing.T, err error, role string) {
	t.Helper()
	if !strings.Contains(err.Error(), role) {
		t.Errorf("rejection must name the parameter role %q: %v", role, err)
	}
}

func TestToParamAcceptsScalarsArraysVector(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		in   any
		want any
	}{
		{"string", "plain", "plain"},
		{"tricky string", "quote \" back \\ newline \n tab \t", "quote \" back \\ newline \n tab \t"},
		{"bool", true, true},
		{"int", int(7), int(7)},
		{"int64", int64(-42), int64(-42)},
		{"float64", 0.5, 0.5},
		{"string slice", []string{"a", "b"}, []string{"a", "b"}},
		{"empty string slice", []string{}, []string{}},
		{"int64 slice", []int64{1, 2, 3}, []any{int64(1), int64(2), int64(3)}},
		{"empty int64 slice", []int64{}, []any{}},
		{"bool slice", []bool{true, false}, []any{true, false}},
		{"float64 slice", []float64{0.25, -0.5}, []any{0.25, -0.5}},
		{"float32 vector", []float32{0.5, -0.25}, []any{float64(0.5), float64(-0.25)}},
		{"empty float32 vector", []float32{}, []any{}},
	}
	for _, tc := range cases {
		if got := mustParam(t, tc.in, "episode"); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: ToParam = %#v, want %#v", tc.name, got, tc.want)
		}
	}
}

// Every produced shape must be one the pinned client's type switch
// accepts (string, int, int64, float64, bool, []string, []interface{}),
// otherwise the client would panic before any I/O.
func TestToParamOutputStaysWithinClientSwitch(t *testing.T) {
	t.Parallel()
	for _, in := range []any{
		"x", true, int(1), int64(1), 1.5,
		[]string{"x"},
		[]int64{1}, []bool{true}, []float64{1}, []float32{1},
	} {
		got := mustParam(t, in, "shape")
		switch value := got.(type) {
		case string, bool, int, int64, float64, []string, []any:
		default:
			t.Errorf("ToParam(%T) produced client-unsupported %T", in, value)
		}
	}
}

func TestToParamNullSentinel(t *testing.T) {
	t.Parallel()
	got, err := driver.ToParam(driver.NullValue{}, "removed")
	if err != nil {
		t.Fatalf("NullValue rejected: %v", err)
	}
	if got != nil {
		t.Errorf("NullValue must map to nil, got %#v", got)
	}

	out, err := driver.ToParams(map[string]any{"removed": driver.NullValue{}, "kept": "v"})
	if err != nil {
		t.Fatalf("ToParams: %v", err)
	}
	value, present := out["removed"]
	if !present || value != nil {
		t.Errorf("NullValue parameter must be present and nil, got present=%v value=%#v", present, value)
	}
}

func TestToParamRejectsNilShapes(t *testing.T) {
	t.Parallel()
	const role = "danger.zone"
	cases := []struct {
		name string
		in   any
	}{
		{"untyped nil", nil},
		{"nil map", map[string]any(nil)},
		{"nil string slice", []string(nil)},
		{"nil int64 slice", []int64(nil)},
		{"nil bool slice", []bool(nil)},
		{"nil float64 slice", []float64(nil)},
		{"nil float32 vector", []float32(nil)},
	}
	for _, tc := range cases {
		_, err := driver.ToParam(tc.in, role)
		if err == nil {
			t.Errorf("%s: accepted", tc.name)
			continue
		}
		wantValidation(t, err)
		wantRoleNamed(t, err, role)
	}
}

func TestToParamRejectsNestedMap(t *testing.T) {
	t.Parallel()
	const role = "episode.attributes"
	cases := []struct {
		name string
		in   any
	}{
		{"interface map", map[string]any{"k": "v"}},
		{"nested interface map", map[string]any{"k": map[string]any{"x": "y"}}},
		{"typed nested map", map[string]map[string]string{"k": {"x": "y"}}},
	}
	for _, tc := range cases {
		_, err := driver.ToParam(tc.in, role)
		if err == nil {
			t.Errorf("%s: accepted", tc.name)
			continue
		}
		wantValidation(t, err)
		wantRoleNamed(t, err, role)
		if !strings.Contains(err.Error(), "map") {
			t.Errorf("%s: rejection must say the value is a map: %v", tc.name, err)
		}
	}
}

type payload struct{ A int }

func TestToParamRejectsStructAndFunc(t *testing.T) {
	t.Parallel()
	const role = "llm.output"
	cases := []struct {
		name string
		in   any
	}{
		{"empty struct", struct{}{}},
		{"named struct", payload{A: 1}},
		{"struct pointer", &payload{}},
		{"func", func() {}},
		{"typed func", func(int) error { return nil }},
		{"channel", make(chan int)},
		{"complex", complex(1, 2)},
		{"float32 scalar", float32(0.5)},
		{"int32 scalar", int32(1)},
		{"byte slice", []byte("x")},
		{"interface slice", []any{1, "a"}},
	}
	for _, tc := range cases {
		_, err := driver.ToParam(tc.in, role)
		if err == nil {
			t.Errorf("%s: accepted", tc.name)
			continue
		}
		wantValidation(t, err)
		wantRoleNamed(t, err, role)
	}
}

// Datetimes cross the boundary only as pre-encoded strings; the encoding
// policy stays with the repositories.
func TestToParamRejectsRawTime(t *testing.T) {
	t.Parallel()
	_, err := driver.ToParam(time.Now(), "edge.created_at")
	wantValidation(t, err)
	wantRoleNamed(t, err, "edge.created_at")
	if !strings.Contains(err.Error(), "FormatPythonISO") {
		t.Errorf("rejection must name the encoding helper: %v", err)
	}
}

func TestToParamRejectsNonFiniteFloats(t *testing.T) {
	t.Parallel()
	const role = "node.name_embedding"

	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		_, err := driver.ToParam(bad, role)
		if err == nil {
			t.Errorf("scalar %v accepted", bad)
			continue
		}
		wantValidation(t, err)
		wantRoleNamed(t, err, role)
	}

	if _, err := driver.ToParam([]float64{0.5, math.Inf(1)}, role); err == nil {
		t.Error("non-finite float64 slice element accepted")
	} else {
		wantValidation(t, err)
		if !strings.Contains(err.Error(), "element 1") {
			t.Errorf("rejection must name element index: %v", err)
		}
	}

	if _, err := driver.ToParam([]float32{0.5, float32(math.NaN()), 1}, role); err == nil {
		t.Error("NaN float32 vector element accepted")
	} else {
		wantValidation(t, err)
		wantRoleNamed(t, err, role)
		if !strings.Contains(err.Error(), "element 1") {
			t.Errorf("rejection must name element index: %v", err)
		}
	}
}

func TestToParamsConvertsAndFailsWhole(t *testing.T) {
	t.Parallel()
	in := map[string]any{
		"name":   "n",
		"emb":    []float32{0.5, 0.25},
		"tags":   []string{"t"},
		"remove": driver.NullValue{},
	}
	out, err := driver.ToParams(in)
	if err != nil {
		t.Fatalf("ToParams: %v", err)
	}
	want := map[string]any{
		"name":   "n",
		"emb":    []any{float64(0.5), float64(0.25)},
		"tags":   []string{"t"},
		"remove": nil,
	}
	if !reflect.DeepEqual(out, want) {
		t.Errorf("ToParams = %#v, want %#v", out, want)
	}

	// The bad key is reported; the sorted visit order makes the failure
	// deterministic regardless of map iteration order.
	_, err = driver.ToParams(map[string]any{"z": "ok", "a": map[string]any{"x": "y"}})
	if err == nil {
		t.Fatal("map value accepted by ToParams")
	}
	wantValidation(t, err)
	wantRoleNamed(t, err, `"a"`)
}

func TestToParamsEmptyInputMeansNoParams(t *testing.T) {
	t.Parallel()
	for _, in := range []map[string]any{nil, {}} {
		out, err := driver.ToParams(in)
		if err != nil {
			t.Fatalf("ToParams(%#v): %v", in, err)
		}
		if out != nil {
			t.Errorf("ToParams(%#v) = %#v, want nil (the client's no-parameters signal)", in, out)
		}
	}
}

func TestAssertLabelBlocksInjection(t *testing.T) {
	t.Parallel()
	for _, label := range []string{"Entity", "_private", "A9_z"} {
		if err := driver.AssertLabel(label); err != nil {
			t.Errorf("label %q must pass: %v", label, err)
		}
	}
	// Every payload here would break out of a label position if it ever
	// reached query text unvalidated.
	for _, label := range []string{
		"",
		"MATCH (n) RETURN n",
		"Entity} RETURN 1 //",
		"back`tick",
		"quote\"double",
		"semi;colon",
		"dash-label",
		"dot.label",
		"space label",
		"кириллица",
		"1starts-digit",
		"trailing\n",
	} {
		err := driver.AssertLabel(label)
		if err == nil {
			t.Errorf("label %q must be rejected", label)
			continue
		}
		wantValidation(t, err)
	}
}
