package models

import (
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// FieldType enumerates supported custom attribute kinds: flat scalars and
// flat primitive arrays only; nested structures are not representable.
type FieldType uint8

const (
	FieldString FieldType = iota
	FieldInt
	FieldFloat
	FieldBool
	FieldStringArray
	FieldIntArray
	FieldFloatArray
	FieldBoolArray
)

// String returns the type name carried into attribute prompts and schema
// JSON.
func (t FieldType) String() string {
	switch t {
	case FieldString:
		return "string"
	case FieldInt:
		return "integer"
	case FieldFloat:
		return "number"
	case FieldBool:
		return "boolean"
	case FieldStringArray:
		return "string[]"
	case FieldIntArray:
		return "integer[]"
	case FieldFloatArray:
		return "number[]"
	case FieldBoolArray:
		return "boolean[]"
	default:
		return fmt.Sprintf("FieldType(%d)", uint8(t))
	}
}

// wantTypes pins the concrete Go type each field kind validates against, so
// descriptor validation and JSON decoding agree on one representation.
var wantTypes = map[FieldType]reflect.Type{
	FieldString:      reflect.TypeFor[string](),
	FieldInt:         reflect.TypeFor[int64](),
	FieldFloat:       reflect.TypeFor[float64](),
	FieldBool:        reflect.TypeFor[bool](),
	FieldStringArray: reflect.TypeFor[[]string](),
	FieldIntArray:    reflect.TypeFor[[]int64](),
	FieldFloatArray:  reflect.TypeFor[[]float64](),
	FieldBoolArray:   reflect.TypeFor[[]bool](),
}

// FieldDescriptor describes one custom attribute. Default is meaningful
// only when HasDefault is true; the absence of a default is distinct from
// a default of zero or empty. A nullable field may declare an explicit
// null default (HasDefault with Default nil), which ApplyDefaults fills in
// as a present null key.
type FieldDescriptor struct {
	Name        string
	Type        FieldType
	Description string
	Required    bool
	Nullable    bool
	HasDefault  bool
	Default     any
}

// FieldSet is the ordered schema for one entity or edge type. Ordering is
// declaration order and is preserved in prompts, schema JSON and
// validation messages.
type FieldSet struct {
	Type   string // entity or edge type name, validated as a label
	Fields []FieldDescriptor
}

// NewFieldSet validates the descriptors (unique non-empty names, supported
// types, default/type agreement, never required with a default) and
// returns a set frozen against later mutation of the input slice.
func NewFieldSet(typeName string, fields []FieldDescriptor) (FieldSet, error) {
	if err := ValidateLabel(typeName); err != nil {
		return FieldSet{}, err
	}
	seen := make(map[string]struct{}, len(fields))
	own := make([]FieldDescriptor, len(fields))
	for i, f := range fields {
		if f.Name == "" {
			return FieldSet{}, validationError(
				"new-field-set",
				"field at index %d has an empty name; attribute keys must be non-empty strings. Name the field and construct the set again",
				i,
			)
		}
		// Field names become attribute keys, so they carry the identifier
		// grammar every parameter key must satisfy.
		if err := ValidateAttributeKey(f.Name); err != nil {
			return FieldSet{}, err
		}
		if _, dup := seen[f.Name]; dup {
			return FieldSet{}, validationError(
				"new-field-set",
				"field %q is declared more than once; field names must be unique within the set. Remove the duplicate declaration",
				f.Name,
			)
		}
		seen[f.Name] = struct{}{}
		if err := validateDescriptor(f); err != nil {
			return FieldSet{}, err
		}
		own[i] = f
		own[i].Default = cloneValue(f.Default)
	}
	return FieldSet{Type: typeName, Fields: own}, nil
}

// validateDescriptor enforces the per-field construction rules: a
// supported type, and a default that is present exactly when HasDefault is
// set, matches the pinned concrete type and is finite for float kinds. A
// null default is the one valueless form: legal exactly on nullable fields.
func validateDescriptor(f FieldDescriptor) error {
	want, ok := wantTypes[f.Type]
	if !ok {
		return validationError(
			"new-field-set",
			"field %q has unsupported type %s; supported types are string, integer, number, boolean and flat arrays of those. Use one of the eight field kinds",
			f.Name, f.Type,
		)
	}
	if f.Required && f.HasDefault {
		return validationError(
			"new-field-set",
			"field %q is required and declares a default; required fields never carry defaults. Keep at most one of the two",
			f.Name,
		)
	}
	if !f.HasDefault {
		if f.Default != nil {
			return validationError(
				"new-field-set",
				"field %q has HasDefault unset but carries a default value; set HasDefault or remove the value",
				f.Name,
			)
		}
		return nil
	}
	if f.Default == nil {
		// An explicit null default is representable only on a nullable
		// field; it is the declared form of the middle state between an
		// absent key and a typed default.
		if f.Nullable {
			return nil
		}
		return validationError(
			"new-field-set",
			"field %q declares a null default but is not nullable; mark the descriptor Nullable to keep a null default, or supply a typed default value",
			f.Name,
		)
	}
	if got := reflect.TypeOf(f.Default); got != want {
		return validationError(
			"new-field-set",
			"field %q declares a default of Go type %s but its type %s pins %s; align the default value with the field type",
			f.Name, got, f.Type, want,
		)
	}
	if problem := finiteDefaultProblem(f); problem != "" {
		return validationError("new-field-set", "%s", problem)
	}
	return nil
}

// finiteDefaultProblem reports non-finite float defaults, which would make
// every ApplyDefaults result fail Validate.
func finiteDefaultProblem(f FieldDescriptor) string {
	switch d := f.Default.(type) {
	case float64:
		if !isFinite(d) {
			return fmt.Sprintf("field %q declares a non-finite number default; NaN and infinities are rejected. Supply a finite default", f.Name)
		}
	case []float64:
		for i, x := range d {
			if !isFinite(x) {
				return fmt.Sprintf("field %q declares a number[] default with a non-finite element at index %d; NaN and infinities are rejected. Supply finite defaults", f.Name, i)
			}
		}
	}
	return ""
}

// Validate checks attrs against the set: value shapes on every key (flat
// scalars or homogeneous scalar arrays; unknown keys pass through
// untouched, matching the upstream extra-ignore behavior), then
// descriptor rules on known keys in declaration order. Returns a
// Validation-kind error naming every offending key.
func (fs FieldSet) Validate(attrs Attributes) error {
	if err := ValidateAttributes(attrs); err != nil {
		return err
	}
	var problems []string
	for _, f := range fs.Fields {
		v, present := attrs[f.Name]
		if !present {
			if f.Required {
				problems = append(problems, fmt.Sprintf(
					"required attribute %q is absent; supply it in the attributes or declare a default on the descriptor",
					f.Name,
				))
			}
			continue
		}
		if v == nil {
			if !f.Nullable {
				problems = append(problems, fmt.Sprintf(
					"attribute %q is null but the field is not nullable; supply a non-null value or mark the descriptor nullable",
					f.Name,
				))
			}
			continue
		}
		if p := typeProblem(f, v); p != "" {
			problems = append(problems, p)
		}
	}
	if len(problems) > 0 {
		return validationError(
			"validate-field-set",
			"field set %q rejected the attributes: %s",
			fs.Type, strings.Join(problems, "; "),
		)
	}
	return nil
}

// typeProblem returns the descriptor-level type violation for one present,
// non-null value, or "" when the value matches the pinned concrete type.
func typeProblem(f FieldDescriptor, v any) string {
	want := wantTypes[f.Type]
	if got := reflect.TypeOf(v); got != want {
		return fmt.Sprintf(
			"attribute %q type mismatch: expected %s (Go %s), got Go %s; convert the value to the pinned concrete type and retry",
			f.Name, f.Type, want, got,
		)
	}
	switch vals := v.(type) {
	case float64:
		if !isFinite(vals) {
			return fmt.Sprintf(
				"attribute %q is not a finite number; NaN and infinities are rejected. Supply a finite value",
				f.Name,
			)
		}
	case []float64:
		for i, x := range vals {
			if !isFinite(x) {
				return fmt.Sprintf(
					"attribute %q has a non-finite element at index %d; NaN and infinities are rejected. Supply finite elements",
					f.Name, i,
				)
			}
		}
	}
	return ""
}

// ApplyDefaults fills absent keys that have defaults, cloning every value
// into a new map. It never overwrites present keys, including explicit
// nulls: present-with-null stays null, with no implicit default
// substitution.
func (fs FieldSet) ApplyDefaults(attrs Attributes) Attributes {
	out := make(Attributes, len(attrs)+len(fs.Fields))
	for k, v := range attrs {
		out[k] = cloneValue(v)
	}
	for _, f := range fs.Fields {
		if !f.HasDefault {
			continue
		}
		if _, present := out[f.Name]; !present {
			out[f.Name] = cloneValue(f.Default)
		}
	}
	return out
}

// Callback receives a deep copy of attrs and is validation-only:
// mutations and key insertions never reach stored attributes.
type Callback func(attrs Attributes) error

// ValidateWithCallbacks runs Validate, then each callback on a fresh copy
// of the validated attributes. A callback rejection is a Validation-kind
// error wrapping the callback's own error as its cause.
func (fs FieldSet) ValidateWithCallbacks(attrs Attributes, cbs []Callback) error {
	if err := fs.Validate(attrs); err != nil {
		return err
	}
	for _, cb := range cbs {
		if cb == nil {
			continue
		}
		if err := cb(cloneAttrs(attrs)); err != nil {
			return &grapherr.Error{
				Kind: grapherr.KindValidation,
				Op:   "validate-field-set",
				Detail: fmt.Sprintf(
					"custom validation callback rejected the attributes of field set %q: %v",
					fs.Type, err,
				),
				Cause: err,
			}
		}
	}
	return nil
}

// SchemaEntry is the prompt-facing view of one descriptor. Default is
// meaningful only when HasDefault is true and carries the descriptor's
// copied default value, mirroring FieldDescriptor's semantics.
type SchemaEntry struct {
	Name        string
	Type        string
	Description string
	Required    bool
	Nullable    bool
	HasDefault  bool
	Default     any
}

// SchemaEntries exposes the ordered view (name, type name, description,
// requiredness, nullability, default presence and value) consumed by the
// prompt renderer and the dynamic-schema builder. Default values are
// copied, so caller edits never reach the frozen set.
func (fs FieldSet) SchemaEntries() []SchemaEntry {
	entries := make([]SchemaEntry, len(fs.Fields))
	for i, f := range fs.Fields {
		entries[i] = SchemaEntry{
			Name:        f.Name,
			Type:        f.Type.String(),
			Description: f.Description,
			Required:    f.Required,
			Nullable:    f.Nullable,
			HasDefault:  f.HasDefault,
			Default:     cloneValue(f.Default),
		}
	}
	return entries
}

// cloneAttrs deep-copies attrs so callback edits can never reach stored
// data.
func cloneAttrs(attrs Attributes) Attributes {
	out := make(Attributes, len(attrs))
	for k, v := range attrs {
		out[k] = cloneValue(v)
	}
	return out
}

// cloneValue copies slice values; scalars and nil are immutable in this
// contract and pass through unchanged.
func cloneValue(v any) any {
	switch val := v.(type) {
	case []string:
		return slices.Clone(val)
	case []int64:
		return slices.Clone(val)
	case []float64:
		return slices.Clone(val)
	case []bool:
		return slices.Clone(val)
	case []any:
		out := make([]any, len(val))
		for i, e := range val {
			out[i] = cloneValue(e)
		}
		return out
	default:
		return v
	}
}

// isFinite rejects NaN and infinities: attribute floats must be finite to
// round-trip storage.
func isFinite(f float64) bool {
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}
