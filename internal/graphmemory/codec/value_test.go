package codec

import (
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

type namedInt32 int32
type namedString string
type namedFloat32 float32

func assertValidationProblem(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil {
		t.Fatalf("the value must be rejected, want an error containing %q", want)
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("%v is not a *grapherr.Error", err)
	}
	if ge.Kind != grapherr.KindValidation {
		t.Errorf("%v has kind %v, want KindValidation", err, ge.Kind)
	}
	if !strings.Contains(err.Error(), want) {
		t.Errorf("the error does not contain %q: %v", want, err)
	}
}

func assertNormalizedValue(t *testing.T, input, want any) {
	t.Helper()
	got, err := NormalizeValue(input, "probe")
	if err != nil {
		t.Fatalf("NormalizeValue(%#v) failed: %v", input, err)
	}
	if wantType, gotType := reflect.TypeOf(want), reflect.TypeOf(got); gotType != wantType {
		t.Fatalf("NormalizeValue(%#v) has Go type %v, want %v", input, gotType, wantType)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("NormalizeValue(%#v) = %#v, want %#v", input, got, want)
	}
}

func TestNormalizeValueWidths(t *testing.T) {
	t.Parallel()
	accepted := []struct {
		name  string
		input any
		want  any
	}{
		{"int8", int8(-5), int64(-5)},
		{"int16", int16(-300), int64(-300)},
		{"int32 max", int32(math.MaxInt32), int64(math.MaxInt32)},
		{"int", int(42), int64(42)},
		{"int64 min", int64(math.MinInt64), int64(math.MinInt64)},
		{"int64 max", int64(math.MaxInt64), int64(math.MaxInt64)},
		{"uint8", uint8(200), int64(200)},
		{"uint16", uint16(60000), int64(60000)},
		{"uint32", uint32(7), int64(7)},
		{"uint64 max-int64", uint64(math.MaxInt64), int64(math.MaxInt64)},
		{"string", "text", "text"},
		{"bool", true, true},
		{"float64 passthrough", 1.25, 1.25},
		{"nil whole value", nil, nil},
	}
	for _, c := range accepted {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			assertNormalizedValue(t, c.input, c.want)
		})
	}

	rejected := []struct {
		name  string
		input any
		want  string
	}{
		{"uint64 overflow", uint64(math.MaxInt64) + 1, "exceeds the signed 64-bit range"},
		{"full uint64 range", ^uint64(0), "exceeds the signed 64-bit range"},
		{"float32 nan", float32(math.NaN()), "NaN or infinite"},
		{"float64 inf", math.Inf(1), "NaN or infinite"},
		{"typed nil slice", []int64(nil), "explicit empty slice"},
		{"typed nil any slice", []any(nil), "explicit empty slice"},
		{"heterogeneous any", []any{int64(1), "a"}, "mixes Go element types"},
		{"mixed numeric widths", []any{int64(1), float64(1.5)}, "mixes Go element types"},
		{"null element", []any{int64(1), nil}, "null array element"},
		{"nested map", map[string]any{"a": 1}, "no canonical representation"},
		{"nested array", [][]int64{{1}}, "no canonical representation"},
		{"time.Time attribute", time.Time{}, "timestamp reached the attribute layer"},
		{"raw json.Number", json.Number("1"), "raw JSON number"},
	}
	for _, c := range rejected {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := NormalizeValue(c.input, "probe")
			assertValidationProblem(t, err, c.want)
		})
	}
}

func TestNormalizeValueFloats(t *testing.T) {
	t.Parallel()
	got, err := NormalizeValue(float32(0.1), "probe")
	if err != nil {
		t.Fatalf("a finite float32 must normalize: %v", err)
	}
	pinned, ok := got.(float64)
	if !ok {
		t.Fatalf("float32 must normalize to float64, got %T", got)
	}
	if bits := math.Float64bits(pinned); bits != 0x3FB99999A0000000 {
		t.Errorf("float32(0.1) bits = %#016x, want 0x3FB99999A0000000 (the exact represented value)", bits)
	}

	got, err = NormalizeValue(math.Pi, "probe")
	if err != nil {
		t.Fatalf("a finite float64 must normalize: %v", err)
	}
	if bits := math.Float64bits(got.(float64)); bits != 0x400921FB54442D18 {
		t.Errorf("float64 passthrough bits = %#016x, want 0x400921FB54442D18", bits)
	}

	negativeZero := math.Copysign(0, -1)
	got, err = NormalizeValue(negativeZero, "probe")
	if err != nil {
		t.Fatalf("negative zero is finite and must normalize: %v", err)
	}
	if bits := math.Float64bits(got.(float64)); bits != 0x8000000000000000 {
		t.Errorf("negative zero bits = %#016x, want 0x8000000000000000: the sign bit survives", bits)
	}

	nonFinite := []struct {
		name  string
		input any
	}{
		{"float32 NaN", float32(math.NaN())},
		{"float32 +Inf", float32(math.Inf(1))},
		{"float32 -Inf", float32(math.Inf(-1))},
		{"float64 NaN", math.NaN()},
		{"float64 +Inf", math.Inf(1)},
		{"float64 -Inf", math.Inf(-1)},
	}
	for _, c := range nonFinite {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := NormalizeValue(c.input, "probe")
			assertValidationProblem(t, err, "NaN or infinite")
		})
	}
}

// TestBoundaryDirectWidths covers the direct Go integer column of the width
// matrix: no value here ever passes through float64, so every acceptance is
// an exact int64 equality and the only rejections are unsigned overflow.
func TestBoundaryDirectWidths(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name  string
		input any
		want  any
	}{
		{"2^53-1", int64(9007199254740991), int64(9007199254740991)},
		{"2^53", int64(9007199254740992), int64(9007199254740992)},
		{"2^53+1", int64(9007199254740993), int64(9007199254740993)},
		{"MinInt64", int64(math.MinInt64), int64(math.MinInt64)},
		{"MaxInt64", int64(math.MaxInt64), int64(math.MaxInt64)},
		{"uint64 MaxInt64", uint64(math.MaxInt64), int64(math.MaxInt64)},
		{"int8 sweep", int8(math.MaxInt8), int64(math.MaxInt8)},
		{"int16 sweep", int16(math.MinInt16), int64(math.MinInt16)},
		{"int32 sweep", int32(math.MinInt32), int64(math.MinInt32)},
		{"int sweep", int(math.MinInt32), int64(math.MinInt32)},
		{"uint8 sweep", uint8(math.MaxUint8), int64(math.MaxUint8)},
		{"uint16 sweep", uint16(math.MaxUint16), int64(math.MaxUint16)},
		{"uint32 sweep", uint32(math.MaxUint32), int64(math.MaxUint32)},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			assertNormalizedValue(t, c.input, c.want)
		})
	}

	overflow := []struct {
		name  string
		input any
	}{
		{"MaxInt64+1", uint64(math.MaxInt64) + 1},
		{"full uint64", ^uint64(0)},
	}
	for _, c := range overflow {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := NormalizeValue(c.input, "probe")
			assertValidationProblem(t, err, "exceeds the signed 64-bit range")
		})
	}
}

func TestNormalizeValueUnicode(t *testing.T) {
	t.Parallel()
	raw := "  héllo 世界 🎉\t "
	got, err := NormalizeValue(raw, "probe")
	if err != nil {
		t.Fatalf("a Unicode string must normalize: %v", err)
	}
	if got != raw {
		t.Errorf("the string changed: %q, want %q byte-identical", got, raw)
	}
}

func TestNormalizeValueArrays(t *testing.T) {
	t.Parallel()
	accepted := []struct {
		name  string
		input any
		want  any
	}{
		{"empty typed integer array", []int64{}, []int64{}},
		{"empty float32 array", []float32{}, []float64{}},
		{"empty decoded array", []any{}, []any{}},
		{"float32 array widens", []float32{0.25}, []float64{0.25}},
		{"int32 array widens", []int32{1, -2}, []int64{1, -2}},
		{"uint32 array widens", []uint32{1, 2}, []int64{1, 2}},
		{"Go array normalizes", [2]int{3, 4}, []int64{3, 4}},
		{"decoded float32 element array", []any{float32(0.5)}, []float64{0.5}},
		{"decoded duplicate elements", []any{int64(1), int64(1)}, []int64{1, 1}},
		{"decoded bool array", []any{true, false}, []bool{true, false}},
		{"decoded string array", []any{"a", "b"}, []string{"a", "b"}},
	}
	for _, c := range accepted {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			assertNormalizedValue(t, c.input, c.want)
		})
	}

	rejected := []struct {
		name  string
		input any
		want  string
	}{
		{"typed nil integer array", []int64(nil), "explicit empty slice"},
		{"heterogeneous decoded array", []any{int64(1), "a"}, "mixes Go element types"},
		{"mixed numeric decoded array", []any{int64(1), float64(1.5)}, "mixes Go element types"},
		{"null element names the index", []any{int64(1), nil}, "probe[1]"},
		{"nested decoded array", []any{[]int64{1}}, "no canonical representation"},
		{"unsigned element overflow", []uint64{uint64(math.MaxInt64) + 1}, "exceeds the signed 64-bit range"},
		{"raw number element", []any{json.Number("1")}, "raw JSON number"},
		{"typed raw number array", []json.Number{"1"}, "raw JSON number"},
		{"non-finite element", []float64{math.Inf(1)}, "NaN or infinite"},
	}
	for _, c := range rejected {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := NormalizeValue(c.input, "probe")
			assertValidationProblem(t, err, c.want)
		})
	}
}

func TestDecodeVector(t *testing.T) {
	t.Parallel()
	accepted := []struct {
		name  string
		input any
		want  []float32
	}{
		{"float32 as-is", []float32{0.5, -1}, []float32{0.5, -1}},
		{"empty float32", []float32{}, []float32{}},
		{"float64 narrows", []float64{1.5}, []float32{1.5}},
		{"decoded float64 narrows", []any{float64(0.25)}, []float32{0.25}},
		{"nil vector", nil, nil},
	}
	for _, c := range accepted {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			got, err := DecodeVector(c.input, "embedding")
			if err != nil {
				t.Fatalf("DecodeVector(%#v) failed: %v", c.input, err)
			}
			if !reflect.DeepEqual(got, c.want) {
				t.Fatalf("DecodeVector(%#v) = %#v, want %#v", c.input, got, c.want)
			}
		})
	}

	t.Run("float32 result does not alias the record", func(t *testing.T) {
		t.Parallel()
		stored := []float32{0.5, 1.5}
		got, err := DecodeVector(stored, "embedding")
		if err != nil {
			t.Fatalf("DecodeVector failed: %v", err)
		}
		got[0] = 9
		if stored[0] != 0.5 {
			t.Errorf("the returned slice aliases the caller's: stored[0] = %v after mutating the result", stored[0])
		}
	})

	rejected := []struct {
		name  string
		input any
		want  string
	}{
		{"float32 NaN", []float32{float32(math.NaN())}, "NaN or infinite"},
		{"float64 NaN", []float64{math.NaN()}, "NaN or infinite"},
		{"float64 above float32 max", []float64{3.5e38}, "outside the float32 range"},
		{"float64 below float32 min", []float64{-3.5e38}, "outside the float32 range"},
		{"decoded non-number", []any{"x"}, "a stored embedding decodes from"},
		{"integer array", []int64{1}, "a stored embedding decodes from"},
		{"scalar", 1.5, "a stored embedding decodes from"},
	}
	for _, c := range rejected {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := DecodeVector(c.input, "embedding")
			assertValidationProblem(t, err, c.want)
		})
	}
}

// TestNamedKindsNormalizeByUnderlyingKind checks the width-mismatch
// resolution end to end at the logic level: a shape-valid named integer
// normalizes to the pinned int64, and the descriptor accepts it only after
// normalization.
func TestNamedKindsNormalizeByUnderlyingKind(t *testing.T) {
	t.Parallel()
	fs, err := models.NewFieldSet("TypedModel", []models.FieldDescriptor{
		{Name: "count", Type: models.FieldInt},
		{Name: "ratio", Type: models.FieldFloat},
		{Name: "label", Type: models.FieldString},
	})
	if err != nil {
		t.Fatalf("cannot build the descriptor set: %v", err)
	}
	raw := models.Attributes{
		"count": namedInt32(3),
		"ratio": namedFloat32(0.5),
		"label": namedString("core"),
	}
	if err := fs.Validate(raw); err == nil {
		t.Fatal("the un-normalized named widths must fail the descriptor's pinned types, proving the mismatch this layer resolves")
	}
	normalized, err := NormalizeAttributes(raw)
	if err != nil {
		t.Fatalf("NormalizeAttributes failed: %v", err)
	}
	want := models.Attributes{"count": int64(3), "ratio": float64(0.5), "label": "core"}
	if !reflect.DeepEqual(normalized, want) {
		t.Fatalf("NormalizeAttributes = %#v, want %#v", normalized, want)
	}
	if err := fs.Validate(normalized); err != nil {
		t.Errorf("the normalized attributes must satisfy the descriptor: %v", err)
	}
}

func TestNormalizeAttributesRejectsShapes(t *testing.T) {
	t.Parallel()
	if _, err := NormalizeAttributes(models.Attributes{"nested": map[string]any{"a": 1}}); err == nil {
		t.Fatal("a nested map must be rejected")
	}
	if _, err := NormalizeAttributes(models.Attributes{"bad key": "x"}); err == nil {
		t.Fatal("an invalid key must be rejected before normalization")
	}
	got, err := NormalizeAttributes(models.Attributes{"x": nil})
	if err != nil {
		t.Fatalf("a whole-value null must normalize: %v", err)
	}
	if value, present := got["x"]; !present || value != nil {
		t.Errorf("a whole-value null must stay a present nil entry, got %#v (present %v)", value, present)
	}
}
