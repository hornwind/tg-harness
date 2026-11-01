package driver

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opToParam = "to-param"

// NullValue is the only null channel across the parameter boundary. The
// sentinel converts to Go nil, which the pinned client renders as a null
// parameter and the server turns into property removal (verified by the
// capability gate). Untyped nil and nil containers are rejected instead
// of silently meaning null: an empty value must be an explicit empty
// container.
type NullValue struct{}

// ToParam converts one Go value to a type the pinned client serializes
// safely. Unsupported shapes (nested maps, structs) are rejected here
// with a Validation-kind error naming the value's role, BEFORE the
// client can panic on them or silently splice them into the query text.
//
// The pinned client materializes parameters textually into a CYPHER
// prefix; its type switch accepts exactly string, int, int64, float64,
// bool, []string and []interface{}. Everything else either panics before
// any I/O or, for maps, flattens silently into the query header.
func ToParam(v any, role string) (any, error) {
	switch value := v.(type) {
	case NullValue:
		return nil, nil //nolint:nilnil // nil is the valid converted null parameter
	case nil:
		return nil, paramErrorf(role, "untyped nil has no type to convert: pass NullValue{} to remove a property, or an explicit empty container for an empty value")
	case string:
		return value, nil
	case bool:
		return value, nil
	case int:
		return value, nil
	case int64:
		return value, nil
	case float64:
		if !isFinite(value) {
			return nil, paramErrorf(role, "non-finite float64 value: only finite numbers serialize to a valid parameter")
		}
		return value, nil
	case []string:
		if value == nil {
			return nil, paramErrorf(role, "nil slice: pass an explicit empty slice for an empty value")
		}
		return value, nil
	case []int64:
		return int64SliceParam(value, role)
	case []bool:
		return boolSliceParam(value, role)
	case []float64:
		return float64SliceParam(value, role)
	case []float32:
		return vectorParam(value, role)
	case time.Time:
		return nil, paramErrorf(role, "time.Time values are not parameters: encode the timestamp with utils.FormatPythonISO and pass the resulting string, so encoding policy stays with the repositories")
	case map[string]any:
		return nil, paramErrorf(role, "map values are not graph properties: the pinned client would silently splice the map into the query text and the server rejects non-primitive property values; flatten or stringify the value at the caller and pass scalars or scalar arrays only")
	default:
		return nil, paramErrorf(role, "value of type %T is not a supported parameter: the pinned client would panic before sending anything; supported shapes are string, bool, int, int64, finite float64, NullValue, []string, []int64, []bool, []float64 and []float32 vectors", v)
	}
}

// ToParams converts a map of parameters, failing whole on first bad value.
// Keys are visited in sorted order so the reported failure is
// deterministic; the parameter key doubles as the value's role, so the
// rejection names the key path. An empty input maps to a nil result: nil
// is the pinned client's no-parameters signal, and an empty map would
// otherwise emit a bare CYPHER prefix.
func ToParams(in map[string]any) (map[string]any, error) {
	if len(in) == 0 {
		return nil, nil //nolint:nilnil // nil is the pinned client's no-parameters signal
	}
	out := make(map[string]any, len(in))
	for _, key := range slices.Sorted(maps.Keys(in)) {
		converted, err := ToParam(in[key], key)
		if err != nil {
			return nil, err
		}
		out[key] = converted
	}
	return out, nil
}

// AssertLabel guards every identifier interpolated into query text. It
// delegates to models.ValidateLabel, the single label-regex owner, and
// returns that Validation error unchanged.
func AssertLabel(label string) error {
	return models.ValidateLabel(label)
}

// int64SliceParam and its siblings widen typed slices to []any, the only
// generic array shape the pinned client's type switch accepts.
func int64SliceParam(value []int64, role string) (any, error) {
	if value == nil {
		return nil, paramErrorf(role, "nil slice: pass an explicit empty slice for an empty value")
	}
	out := make([]any, len(value))
	for i, element := range value {
		out[i] = element
	}
	return out, nil
}

func boolSliceParam(value []bool, role string) (any, error) {
	if value == nil {
		return nil, paramErrorf(role, "nil slice: pass an explicit empty slice for an empty value")
	}
	out := make([]any, len(value))
	for i, element := range value {
		out[i] = element
	}
	return out, nil
}

func float64SliceParam(value []float64, role string) (any, error) {
	if value == nil {
		return nil, paramErrorf(role, "nil slice: pass an explicit empty slice for an empty value")
	}
	out := make([]any, len(value))
	for i, element := range value {
		if !isFinite(element) {
			return nil, paramErrorf(role, "element %d is non-finite (%v): only finite numbers serialize to a valid parameter", i, element)
		}
		out[i] = element
	}
	return out, nil
}

// vectorParam converts an embedding to a flat float64 list. The parameter
// itself is the plain list; the query text must wrap its reference in
// vecf32(...), the parameter-bound form the capability gate proved
// index-readable (a plain list property is stored but silently skipped by
// the vector index).
// Evidence: features/graph-pkg/evidence/capability-gate.md
// (checks ddl-vector-node and unwind-vecf32-readback).
func vectorParam(value []float32, role string) (any, error) {
	if value == nil {
		return nil, paramErrorf(role, "nil vector: pass an explicit empty slice for an empty value")
	}
	out := make([]any, len(value))
	for i, element := range value {
		if !isFinite(float64(element)) {
			return nil, paramErrorf(role, "vector element %d is non-finite: only finite floats can be stored; fix or drop the vector before dispatch", i)
		}
		out[i] = float64(element)
	}
	return out, nil
}

func isFinite(f float64) bool {
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

func paramErrorf(role, format string, args ...any) error {
	return grapherr.NewValidationError(opToParam, fmt.Sprintf("parameter %q rejected: %s", role, fmt.Sprintf(format, args...)))
}
