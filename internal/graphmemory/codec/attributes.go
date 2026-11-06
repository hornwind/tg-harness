package codec

import (
	"fmt"
	"maps"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const (
	opDecodeAttributes = "decode-attributes"
	opMergeAttributes  = "merge-attributes"
	opRejectReserved   = "reject-reserved-keys"
)

// NodeBaseKeys and EdgeBaseKeys are the model-defined base property keys of
// entity nodes and entity edges. A custom attribute reusing one of these
// names is never persisted as an attribute (the write path skips it); record
// decoding subtracts them before returning custom attributes. Only entity
// nodes and entity edges carry custom attributes, so the two sets are
// complete.
var NodeBaseKeys = []string{
	"uuid", "name", "group_id", "name_embedding", "summary", "created_at", "labels",
}

var EdgeBaseKeys = []string{
	"uuid", "source_node_uuid", "target_node_uuid", "fact", "fact_embedding",
	"name", "group_id", "episodes", "created_at", "expired_at", "valid_at",
	"invalid_at", "reference_time",
}

// AttributesFromRecord converts a decoded record's flattened property map
// into custom attributes: baseKeys are subtracted, the remainder passes the
// shape contract, and every remaining value is canonicalized through
// NormalizeValue (SDK numeric variants are accepted only through checked
// conversions). kind names the record type in errors. Existing persisted
// logical values pass through unchanged in meaning; nothing is rewritten.
func AttributesFromRecord(raw map[string]any, baseKeys []string, kind string) (models.Attributes, error) {
	remainder := make(map[string]any, len(raw))
	maps.Copy(remainder, raw)
	for _, key := range baseKeys {
		delete(remainder, key)
	}
	if err := models.ValidateAttributes(remainder); err != nil {
		return nil, grapherr.NewValidationError(opDecodeAttributes, fmt.Sprintf(
			"the decoded %s record carries a property outside the flat scalar / homogeneous array contract: %v; the record was rejected instead of silently coerced, so fix or remove the stored property and retry",
			kind, err,
		))
	}
	attrs := make(models.Attributes, len(remainder))
	for _, key := range slices.Sorted(maps.Keys(remainder)) {
		value, err := NormalizeValue(remainder[key], key)
		if err != nil {
			return nil, grapherr.NewValidationError(opDecodeAttributes, fmt.Sprintf(
				"the decoded %s record carries an attribute the canonical value domain rejects: %v; fix the stored value and retry",
				kind, err,
			))
		}
		attrs[key] = value
	}
	return attrs, nil
}

// MergeAdditive merges incoming attributes into the existing stored set per
// the additive overlay rule: keys the incoming set omits keep their stored
// values, keys colliding with baseKeys are dropped (an attribute never
// shadows a base field), an explicit nil removes the stored property,
// previously absent keys are added, a repeated scalar takes the incoming
// value, and scalar arrays union by element kind (stored order first, then
// unseen incoming elements; a nonempty cross-kind union fails validation
// before mutation). kind names the model kind in errors. Neither input map
// is mutated.
func MergeAdditive(existing, incoming models.Attributes, baseKeys []string, kind string) (models.Attributes, error) {
	merged := make(models.Attributes, len(existing)+len(incoming))
	for key, value := range existing {
		if value != nil {
			merged[key] = value
		}
	}
	for _, key := range slices.Sorted(maps.Keys(incoming)) {
		if slices.Contains(baseKeys, key) {
			continue
		}
		value := incoming[key]
		if value == nil {
			delete(merged, key)
			continue
		}
		previous, present := merged[key]
		if !present {
			merged[key] = value
			continue
		}
		combined, bothArrays, err := unionArrays(previous, value)
		if err != nil {
			return nil, grapherr.NewValidationError(opMergeAttributes, fmt.Sprintf(
				"cannot merge attribute %q of the %s: the stored value (%T) and the new value (%T) do not agree on one scalar array element kind, and integral and floating arrays stay distinct instead of being coerced; convert both sides to the same element type and retry, nothing was written",
				key, kind, previous, value,
			))
		}
		if bothArrays {
			merged[key] = combined
			continue
		}
		// Overlay: a repeated non-array value takes the incoming value, so
		// one save can update it; dropping the key from the incoming set (or
		// an explicit nil) is what preserves or removes the stored value.
		merged[key] = value
	}
	return merged, nil
}

// RejectReservedKeys fails with a Validation error when any attribute key
// collides with a reserved adapter metadata key. Adapters call this before
// dispatch with their own reserved list, which is empty today: the hook
// exists so a collision surfaces as a validation failure instead of metadata
// silently overwriting an attribute.
func RejectReservedKeys(attrs models.Attributes, reserved []string, op string) error {
	if len(reserved) == 0 {
		return nil
	}
	for _, key := range slices.Sorted(maps.Keys(attrs)) {
		if slices.Contains(reserved, key) {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"attribute key %q collides with adapter-reserved metadata: the adapter writes that property itself, so an attribute must never reuse the name; rename the attribute and retry",
				key,
			))
		}
	}
	return nil
}

// arrayElementKind names the scalar kind of an attribute array's elements.
type arrayElementKind uint8

const (
	kindEmptyArray arrayElementKind = iota
	kindStringArray
	kindIntArray
	kindFloatArray
	kindBoolArray
)

// arrayShape decomposes one attribute array into its elements and element
// kind. Typed slices carry their kind directly; the []any shape a decoded
// record produces derives its kind from the first element and reports
// kindEmptyArray when there is none.
func arrayShape(value any) (elements []any, kind arrayElementKind, isArray bool) {
	switch typed := value.(type) {
	case []string:
		return widen(typed), kindStringArray, true
	case []int64:
		return widen(typed), kindIntArray, true
	case []float64:
		return widen(typed), kindFloatArray, true
	case []bool:
		return widen(typed), kindBoolArray, true
	case []any:
		return typed, elementKindOf(typed), true
	default:
		return nil, 0, false
	}
}

func widen[T any](values []T) []any {
	out := make([]any, len(values))
	for i, value := range values {
		out[i] = value
	}
	return out
}

func elementKindOf(elements []any) arrayElementKind {
	for _, element := range elements {
		switch element.(type) {
		case string:
			return kindStringArray
		case int64:
			return kindIntArray
		case float64:
			return kindFloatArray
		case bool:
			return kindBoolArray
		}
	}
	return kindEmptyArray
}

// unionArrays merges two array-valued attributes. Element kinds must agree
// (an empty array agrees with anything); the union keeps stored order first
// and appends unseen incoming elements. The result takes the typed slice
// shape when either side is typed, so descriptor-pinned types survive the
// merge, and stays []any when both sides decoded that way.
func unionArrays(stored, incoming any) (combined any, bothArrays bool, err error) {
	storedElements, storedKind, storedIsArray := arrayShape(stored)
	incomingElements, incomingKind, incomingIsArray := arrayShape(incoming)
	if !storedIsArray || !incomingIsArray {
		return nil, false, nil
	}
	kind := storedKind
	if kind == kindEmptyArray {
		kind = incomingKind
	}
	if incomingKind != kindEmptyArray && storedKind != kindEmptyArray && incomingKind != storedKind {
		return nil, true, fmt.Errorf("element kinds disagree")
	}
	unioned := unionElements(storedElements, incomingElements)
	if _, decoded := stored.([]any); !decoded {
		return convertElements(kind, unioned)
	}
	if _, decoded := incoming.([]any); !decoded {
		return convertElements(kind, unioned)
	}
	return unioned, true, nil
}

// convertElements rebuilds the union as the typed slice of kind. The caller
// already checked the two sides agree on the kind, so a conversion failure
// means one side's decoded elements contradict every accepted scalar shape;
// it is reported instead of panicking.
func convertElements(kind arrayElementKind, values []any) (any, bool, error) {
	switch kind {
	case kindStringArray:
		converted, err := toStrings(values)
		return converted, true, err
	case kindIntArray:
		converted, err := toInt64s(values)
		return converted, true, err
	case kindFloatArray:
		converted, err := toFloat64s(values)
		return converted, true, err
	case kindBoolArray:
		converted, err := toBools(values)
		return converted, true, err
	default:
		return values, true, nil
	}
}

// unionElements appends the incoming elements a stored element list does not
// already carry, comparing by Go equality.
func unionElements(stored, incoming []any) []any {
	out := slices.Clone(stored)
outer:
	for _, element := range incoming {
		for _, existing := range out {
			if existing == element {
				continue outer
			}
		}
		out = append(out, element)
	}
	return out
}

func toStrings(values []any) ([]string, error) {
	out := make([]string, len(values))
	for i, value := range values {
		text, ok := value.(string)
		if !ok {
			return nil, fmt.Errorf("element %d has Go type %T, which contradicts the agreed string element kind", i, value)
		}
		out[i] = text
	}
	return out, nil
}

func toInt64s(values []any) ([]int64, error) {
	out := make([]int64, len(values))
	for i, value := range values {
		number, ok := value.(int64)
		if !ok {
			return nil, fmt.Errorf("element %d has Go type %T, which contradicts the agreed integer element kind", i, value)
		}
		out[i] = number
	}
	return out, nil
}

func toFloat64s(values []any) ([]float64, error) {
	out := make([]float64, len(values))
	for i, value := range values {
		number, ok := value.(float64)
		if !ok {
			return nil, fmt.Errorf("element %d has Go type %T, which contradicts the agreed floating element kind", i, value)
		}
		out[i] = number
	}
	return out, nil
}

func toBools(values []any) ([]bool, error) {
	out := make([]bool, len(values))
	for i, value := range values {
		flag, ok := value.(bool)
		if !ok {
			return nil, fmt.Errorf("element %d has Go type %T, which contradicts the agreed boolean element kind", i, value)
		}
		out[i] = flag
	}
	return out, nil
}
