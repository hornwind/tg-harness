package codec

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/bits"
	"reflect"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const (
	opNormalizeValue      = "normalize-value"
	opNormalizeAttributes = "normalize-attributes"
	opDecodeVector        = "decode-vector"
)

// NormalizeValue converts one attribute value into the canonical logical
// domain: string/bool unchanged (Unicode preserved, no trimming), every
// signed integer width to int64, unsigned widths to int64 with overflow
// rejection above math.MaxInt64, finite float32/float64 to float64 (float32
// via its exact represented value), typed and []any homogeneous scalar
// arrays to ordered typed slices, whole-value nil to nil (the removal
// marker), and an empty []any to itself (the kind-neutral empty array).
// Nil slices, nested maps, structs, time.Time, heterogeneous arrays and
// null array elements are rejected with a Validation-kind error naming the
// role. role is the key path used in error messages.
func NormalizeValue(value any, role string) (any, error) {
	if value == nil {
		return nil, nil //nolint:nilnil // nil is the documented removal marker, not an absent value
	}
	switch value.(type) {
	case json.Number:
		return nil, rawJSONNumberError(role)
	case time.Time:
		return nil, valueErrorf(role, "a timestamp reached the attribute layer; custom attributes carry scalars and homogeneous scalar arrays only, so encode the instant as an ISO string at the caller")
	}
	return normalizeReflected(reflect.ValueOf(value), role)
}

// normalizeReflected handles every scalar width and both array shapes behind
// one kind dispatch, so named types normalize by their underlying kind
// instead of falling through an unreachable default.
func normalizeReflected(rv reflect.Value, role string) (any, error) {
	switch rv.Kind() {
	case reflect.String:
		return rv.String(), nil
	case reflect.Bool:
		return rv.Bool(), nil
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return rv.Int(), nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return normalizeUint(rv.Uint(), role)
	case reflect.Float32, reflect.Float64:
		return normalizeFloat(rv.Float(), role)
	case reflect.Slice, reflect.Array:
		return normalizeSlice(rv, role)
	default:
		return nil, valueErrorf(role, "a value of Go type %s has no canonical representation: attributes support strings, booleans, integers, finite numbers, whole-value null and homogeneous arrays of those; convert or remove the value", rv.Type())
	}
}

// normalizeUint rejects the unsigned values int64 cannot hold instead of
// letting Go wrap them silently.
func normalizeUint(value uint64, role string) (int64, error) {
	if value > math.MaxInt64 {
		return 0, valueErrorf(role, "the unsigned integer %d exceeds the signed 64-bit range (maximum %d); supply a smaller magnitude", value, int64(math.MaxInt64))
	}
	return int64(value), nil
}

// normalizeFloat converts a float to the canonical float64, rejecting the
// non-finite values no backend can store or index. A float32 widens to the
// float64 that represents its stored value exactly; nothing is reformatted.
func normalizeFloat(value float64, role string) (float64, error) {
	if !isFinite(value) {
		return 0, valueErrorf(role, "the number is NaN or infinite; supply a finite number")
	}
	return value, nil
}

// normalizeSlice reduces a typed or interface-element array to the canonical
// typed slice of its element kind. Typed nil slices are rejected because they
// erase the element kind that the stored representation has to carry.
func normalizeSlice(rv reflect.Value, role string) (any, error) {
	if rv.Kind() == reflect.Slice && rv.IsNil() {
		return nil, valueErrorf(role, "a nil slice erases its element kind; pass an explicit empty slice for an empty value")
	}
	if rv.Type().Elem() == reflect.TypeFor[json.Number]() {
		return nil, rawJSONNumberError(role)
	}
	if rv.Type().Elem().Kind() == reflect.Interface {
		elements := make([]any, rv.Len())
		for i := range rv.Len() {
			elements[i] = rv.Index(i).Interface()
		}
		return normalizeAnyList(elements, role)
	}
	kind := rv.Type().Elem().Kind()
	if !isScalarKind(kind) {
		return nil, valueErrorf(role, "an array of Go element type %s has no canonical representation: only homogeneous arrays of strings, booleans, integers or finite numbers are supported", rv.Type().Elem())
	}
	n := rv.Len()
	switch {
	case kind == reflect.String:
		out := make([]string, n)
		for i := range n {
			out[i] = rv.Index(i).String()
		}
		return out, nil
	case kind == reflect.Bool:
		out := make([]bool, n)
		for i := range n {
			out[i] = rv.Index(i).Bool()
		}
		return out, nil
	case kind >= reflect.Int && kind <= reflect.Int64:
		out := make([]int64, n)
		for i := range n {
			out[i] = rv.Index(i).Int()
		}
		return out, nil
	case kind >= reflect.Uint && kind <= reflect.Uint64:
		out := make([]int64, n)
		for i := range n {
			value, err := normalizeUint(rv.Index(i).Uint(), fmt.Sprintf("%s[%d]", role, i))
			if err != nil {
				return nil, err
			}
			out[i] = value
		}
		return out, nil
	default: // float32, float64
		out := make([]float64, n)
		for i := range n {
			value, err := normalizeFloat(rv.Index(i).Float(), fmt.Sprintf("%s[%d]", role, i))
			if err != nil {
				return nil, err
			}
			out[i] = value
		}
		return out, nil
	}
}

// normalizeAnyList handles the interface-element array shape a decoded record
// produces: elements must share one exact Go type (checked before any
// conversion, so mixed widths stay rejected) and carry no nulls, then each
// element normalizes and the result takes the matching typed slice. An empty
// interface-element array stays []any, the kind-neutral empty shape.
func normalizeAnyList(elements []any, role string) (any, error) {
	if len(elements) == 0 {
		return []any{}, nil
	}
	if elements[0] == nil {
		return nil, elementError(role, 0)
	}
	first := reflect.TypeOf(elements[0])
	for i, element := range elements {
		if element == nil {
			return nil, elementError(role, i)
		}
		if got := reflect.TypeOf(element); got != first {
			return nil, valueErrorf(role, "the array mixes Go element types %s and %s: arrays must be homogeneous in one scalar Go type; convert every element to the same type and retry", first, got)
		}
	}
	normalized := make([]any, len(elements))
	for i, element := range elements {
		value, err := NormalizeValue(element, fmt.Sprintf("%s[%d]", role, i))
		if err != nil {
			return nil, err
		}
		normalized[i] = value
	}
	return canonicalList(normalized, first.Kind(), role)
}

// canonicalList builds the typed slice matching a homogeneous element kind.
// The values already passed per-element normalization, so their canonical Go
// types are the ones the kind selects.
func canonicalList(values []any, kind reflect.Kind, role string) (any, error) {
	switch {
	case kind == reflect.String:
		out := make([]string, len(values))
		for i, value := range values {
			out[i] = reflect.ValueOf(value).String()
		}
		return out, nil
	case kind == reflect.Bool:
		out := make([]bool, len(values))
		for i, value := range values {
			out[i] = reflect.ValueOf(value).Bool()
		}
		return out, nil
	case kind >= reflect.Int && kind <= reflect.Int64:
		out := make([]int64, len(values))
		for i, value := range values {
			out[i] = reflect.ValueOf(value).Int()
		}
		return out, nil
	case kind >= reflect.Uint && kind <= reflect.Uint64:
		out := make([]int64, len(values))
		for i, value := range values {
			out[i] = reflect.ValueOf(value).Int()
		}
		return out, nil
	case kind >= reflect.Float32 && kind <= reflect.Float64:
		out := make([]float64, len(values))
		for i, value := range values {
			out[i] = reflect.ValueOf(value).Float()
		}
		return out, nil
	default:
		return nil, valueErrorf(role, "an array of Go element type %s has no canonical representation: nested arrays, objects and other non-scalar elements are rejected", reflect.TypeOf(values[0]))
	}
}

// NormalizeAttributes validates then normalizes a complete attribute map:
// models.ValidateAttributes runs first (shape, homogeneity and key grammar
// rejections happen before normalization), then every value passes through
// NormalizeValue with its key as role, visiting keys in sorted order so the
// first reported failure is deterministic. The input map is not mutated.
func NormalizeAttributes(attrs models.Attributes) (models.Attributes, error) {
	if err := models.ValidateAttributes(attrs); err != nil {
		return nil, err
	}
	out := make(models.Attributes, len(attrs))
	for _, key := range slices.Sorted(maps.Keys(attrs)) {
		value, err := NormalizeValue(attrs[key], key)
		if err != nil {
			return nil, err
		}
		out[key] = value
	}
	return out, nil
}

// Float64FromInt64 returns float64(n) and whether that conversion is exact.
// Exactness is decided from the integer's bit pattern (bit length minus the
// count of trailing zero bits fits the 53-bit mantissa) and never by
// converting the float64 back to int64: float64(math.MaxInt64) rounds up to
// 2^63 and that back-conversion overflows.
func Float64FromInt64(n int64) (float64, bool) {
	if n == 0 {
		return 0, true
	}
	magnitude := uint64(n)
	if n < 0 {
		magnitude = -magnitude
	}
	width := bits.Len64(magnitude) - bits.TrailingZeros64(magnitude)
	return float64(n), width <= 53
}

// DecodeVector converts a stored embedding value into the model's []float32.
// Accepted raw shapes: []float32 (finite-checked as-is), []float64 and []any
// of float64 (narrowed to float32 with an explicit rejection when a value is
// NaN, infinite or outside the float32 range, so no value silently becomes
// ±Inf), and nil (returns nil). Dimension checking is not done here: writes
// enforce it through the embedder's stored-vector check and reads trust
// stored data. role names the vector in error messages.
func DecodeVector(raw any, role string) ([]float32, error) {
	switch value := raw.(type) {
	case nil:
		return nil, nil
	case []float32:
		for i, element := range value {
			if !isFinite(float64(element)) {
				return nil, vectorErrorf(role, i, "the element is NaN or infinite and cannot be read back as a stored embedding")
			}
		}
		return slices.Clone(value), nil
	case []float64:
		out := make([]float32, len(value))
		for i, element := range value {
			narrowed, err := narrowFloat32(element, role, i)
			if err != nil {
				return nil, err
			}
			out[i] = narrowed
		}
		return out, nil
	case []any:
		out := make([]float32, len(value))
		for i, element := range value {
			stored, ok := element.(float64)
			if !ok {
				return nil, grapherr.NewValidationError(opDecodeVector, fmt.Sprintf(
					"vector %q element %d has Go type %T: a stored embedding decodes from a float list, a []float64 or a []float32. Fix the stored value or re-embed it before retrying",
					role, i, element))
			}
			narrowed, err := narrowFloat32(stored, role, i)
			if err != nil {
				return nil, err
			}
			out[i] = narrowed
		}
		return out, nil
	default:
		return nil, grapherr.NewValidationError(opDecodeVector, fmt.Sprintf(
			"vector %q has Go type %T: a stored embedding decodes from a float list, a []float64 or a []float32. Fix the stored value or re-embed it before retrying",
			role, raw))
	}
}

// narrowFloat32 converts one stored float64 to float32, rejecting the values
// whose conversion would overflow to an infinity or fail to represent a
// finite number.
func narrowFloat32(value float64, role string, index int) (float32, error) {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return 0, vectorErrorf(role, index, "the element is NaN or infinite and cannot be read back as a stored embedding")
	}
	if value > math.MaxFloat32 || value < -math.MaxFloat32 {
		return 0, vectorErrorf(role, index, "the element lies outside the float32 range and would silently become an infinity; re-embed the vector or fix the stored value")
	}
	return float32(value), nil
}

// isFinite reports whether f is neither NaN nor an infinity.
func isFinite(f float64) bool {
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

// isScalarKind reports whether k is a primitive scalar kind.
func isScalarKind(k reflect.Kind) bool {
	switch k {
	case reflect.String, reflect.Bool,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64,
		reflect.Float32, reflect.Float64:
		return true
	default:
		return false
	}
}

// valueErrorf formats a Validation-kind rejection of one value under role.
func valueErrorf(role, format string, args ...any) error {
	return grapherr.NewValidationError(opNormalizeValue, fmt.Sprintf(
		"value %q rejected: %s; fix the value and retry",
		role, fmt.Sprintf(format, args...),
	))
}

// rawJSONNumberError rejects the parser's intermediate number shape wherever
// it appears: a scalar, or a typed array whose element kind would otherwise
// pass for an ordinary string.
func rawJSONNumberError(role string) error {
	return valueErrorf(role, "a raw JSON number reached the canonical value layer; the JSON parser resolves number lexemes into floats or rejects them first, so a raw number is an unsupported shape here")
}

// elementError reports a null array element, which has no canonical
// representation: null removes a whole property, never one element.
func elementError(role string, index int) error {
	return valueErrorf(fmt.Sprintf("%s[%d]", role, index), "a null array element is rejected: null removes a whole property and is never an array element; remove the element or use an explicit value")
}

// vectorErrorf formats a Validation-kind rejection of one vector element.
func vectorErrorf(role string, index int, problem string) error {
	return grapherr.NewValidationError(opDecodeVector, fmt.Sprintf(
		"vector %q rejected at element %d: %s. Re-embed the vector or fix the stored value before retrying",
		role, index, problem,
	))
}
