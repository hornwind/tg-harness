package models

import (
	"fmt"
	"reflect"
	"regexp"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

var (
	labelPattern = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
	groupPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)
)

// ValidateLabel accepts identifiers safe to interpolate into Cypher label
// expressions. Empty input is rejected: callers must supply a concrete
// label.
func ValidateLabel(label string) error {
	if labelPattern.MatchString(label) {
		return nil
	}
	return validationError(
		"validate-label",
		"label %q is not safe to interpolate into a query: labels must match ^[A-Za-z_][A-Za-z0-9_]*$ (ASCII letters, digits and underscores, first character not a digit). Strip whitespace, dashes, dots and every other character from the label and retry",
		label,
	)
}

// ValidateGroupID accepts normal group IDs and, deliberately, the empty
// string: upstream's falsy validator bypass accepts it and ingestion
// routes it to an empty graph key (search-side consequences are handled by
// the search layer, not here).
func ValidateGroupID(groupID string) error {
	if groupID == "" {
		return nil
	}
	if groupPattern.MatchString(groupID) {
		return nil
	}
	return validationError(
		"validate-group-id",
		"group ID %q contains characters outside the allowed set: non-empty group IDs may contain only ASCII letters, digits, hyphens and underscores (the empty string is accepted and routes to the default graph). Remove the invalid characters and retry",
		groupID,
	)
}

// ValidateAttributeKey accepts keys safe to carry as parameter map keys.
// The pinned client renders parameter keys unquoted into its CYPHER prefix,
// so a key is interpolated query text exactly like a label and must satisfy
// the same identifier grammar.
func ValidateAttributeKey(key string) error {
	if labelPattern.MatchString(key) {
		return nil
	}
	return validationError(
		"validate-attribute-key",
		"attribute key %q is not safe to send as a parameter: the client renders parameter keys unquoted in the query text, so keys must match ^[A-Za-z_][A-Za-z0-9_]*$ (ASCII letters, digits and underscores, first character not a digit). Rename the attribute using underscores instead of spaces, dashes or other characters",
		key,
	)
}

// ValidateAttributes rejects keys outside the identifier grammar and values
// outside the flat scalar / homogeneous scalar-array contract (nested maps,
// objects, non-primitive or mixed-type arrays), naming the offending key.
// Explicit null passes: absent, null and default are distinct states owned
// by the descriptor layer, not this shape check.
func ValidateAttributes(attrs Attributes) error {
	for key, value := range attrs {
		if err := ValidateAttributeKey(key); err != nil {
			return err
		}
		if err := validateAttributeValue(key, value); err != nil {
			return err
		}
	}
	return nil
}

func validateAttributeValue(key string, value any) error {
	if value == nil {
		return nil
	}
	if isScalarKind(reflect.TypeOf(value).Kind()) {
		return nil
	}
	rv := reflect.ValueOf(value)
	if rv.Kind() == reflect.Slice || rv.Kind() == reflect.Array {
		return validateArrayValue(key, rv)
	}
	return shapeError(key, value)
}

// validateArrayValue accepts arrays whose elements are all scalars of one
// type. Typed slices (e.g. []string) are homogeneous by construction, so
// only the element kind must be scalar; interface-element slices (the
// []any shape JSON decoding produces) need per-element checks.
func validateArrayValue(key string, rv reflect.Value) error {
	if rv.Type().Elem().Kind() != reflect.Interface {
		if !isScalarKind(rv.Type().Elem().Kind()) {
			return shapeError(key, rv.Interface())
		}
		return nil
	}
	var elemType reflect.Type
	for i := range rv.Len() {
		elem := rv.Index(i).Interface()
		if elem == nil || !isScalarKind(reflect.TypeOf(elem).Kind()) {
			return validationError(
				"validate-attributes",
				"attribute %q has an array element %d of unsupported shape %T: array elements must be scalar values (string, bool, number), and null is only allowed as a whole-value. Convert or remove the element and retry",
				key, i, elem,
			)
		}
		if elemType == nil {
			elemType = reflect.TypeOf(elem)
			continue
		}
		if reflect.TypeOf(elem) != elemType {
			return validationError(
				"validate-attributes",
				"attribute %q mixes array element types %s and %s: arrays must be homogeneous, every element of one scalar type. Convert all elements to a single type and retry",
				key, elemType, reflect.TypeOf(elem),
			)
		}
	}
	return nil
}

func shapeError(key string, value any) error {
	return validationError(
		"validate-attributes",
		"attribute %q has unsupported value shape %T: attributes support only scalar values (string, bool, number, null) or a homogeneous array of one scalar type. Nested maps and objects are rejected, never flattened or stringified; convert or remove the value and retry",
		key, value,
	)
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

// validationError formats and returns a Validation-kind error.
func validationError(op, format string, args ...any) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(format, args...))
}
