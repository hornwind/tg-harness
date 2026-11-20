package llm

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

const opValidate = "llm-validate"

// NewDynamicSchema builds the response schema of one custom entity or
// edge type from its descriptor entries, preserving declaration order,
// descriptions, requiredness, nullability and default presence. Array
// kinds become array properties with scalar items; titles follow the
// upstream field-name derivation so the serialized form matches the
// pinned rendering of an equivalent pydantic model.
func NewDynamicSchema(name string, entries []models.SchemaEntry) *Schema {
	props := make([]Property, len(entries))
	for i, e := range entries {
		p := Property{
			Name:        e.Name,
			Description: e.Description,
			Required:    e.Required,
			Nullable:    e.Nullable,
			HasDefault:  e.HasDefault,
			Default:     e.Default,
			Title:       deriveTitle(e.Name),
		}
		if it, ok := arrayItems(e.Type); ok {
			p.Type = "array"
			p.Items = &it
		} else {
			p.Type = e.Type
		}
		props[i] = p
	}
	return &Schema{Name: name, Properties: props}
}

// arrayItems maps a descriptor array kind ("string[]" and friends) to
// its scalar item type; scalar kinds report false.
func arrayItems(fieldType string) (Items, bool) {
	switch fieldType {
	case "string[]":
		return Items{Type: "string"}, true
	case "integer[]":
		return Items{Type: "integer"}, true
	case "number[]":
		return Items{Type: "number"}, true
	case "boolean[]":
		return Items{Type: "boolean"}, true
	}
	return Items{}, false
}

// deriveTitle renders the property title the upstream schema generator
// derives from a snake_case field name: underscores become spaces and
// every word is capitalized.
func deriveTitle(name string) string {
	words := strings.Split(name, "_")
	for i, w := range words {
		if w == "" {
			continue
		}
		r, size := utf8.DecodeRuneInString(w)
		words[i] = fmt.Sprintf("%s%s", strings.ToUpper(string(r)), w[size:])
	}
	return strings.Join(words, " ")
}

// Serialize renders the schema as the JSON appended to the final prompt
// message: an object-schema with the pinned key layout (alphabetical
// keys, insertion-ordered properties and required list), serialized by
// the Python-compatible serializer with non-ASCII always escaped.
func (s *Schema) Serialize() (string, error) {
	obj, err := s.schemaObject()
	if err != nil {
		return "", err
	}
	data, err := utils.MarshalPython(obj, utils.ASCIIEscape)
	if err != nil {
		return "", err
	}
	return string(data), nil
}

// schemaObject builds the ordered object form: $defs, description,
// properties, required, title, type.
func (s *Schema) schemaObject() (utils.Object, error) {
	entries := []utils.KV{}
	if len(s.Defs) > 0 {
		defs := utils.Object{}
		seen := make(map[string]struct{}, len(s.Defs))
		for _, d := range s.Defs {
			if _, dup := seen[d.Name]; dup {
				return nil, fmt.Errorf("schema definition %q is declared twice; definition names must be unique", d.Name)
			}
			seen[d.Name] = struct{}{}
			defObj, err := defObject(d)
			if err != nil {
				return nil, err
			}
			defs = append(defs, utils.KV{Key: d.Name, Value: defObj})
		}
		entries = append(entries, utils.KV{Key: "$defs", Value: defs})
		if err := checkItemRefs(s.Properties, seen); err != nil {
			return nil, err
		}
		for _, d := range s.Defs {
			if err := checkItemRefs(d.Properties, seen); err != nil {
				return nil, err
			}
		}
	}
	if s.Description != "" {
		entries = append(entries, utils.KV{Key: "description", Value: s.Description})
	}
	props, err := propertiesObject(s.Properties)
	if err != nil {
		return nil, err
	}
	entries = append(entries, utils.KV{Key: "properties", Value: props})
	if req := requiredNames(s.Properties); len(req) > 0 {
		entries = append(entries, utils.KV{Key: "required", Value: req})
	}
	if s.Name != "" {
		entries = append(entries, utils.KV{Key: "title", Value: s.Name})
	}
	entries = append(entries, utils.KV{Key: "type", Value: "object"})
	return entries, nil
}

// defObject builds one $defs entry: description, properties, required,
// title, type.
func defObject(d Def) (utils.Object, error) {
	if len(d.Properties) == 0 {
		return nil, fmt.Errorf("schema definition %q has no properties; a referenced definition describes an object shape and needs at least one", d.Name)
	}
	entries := []utils.KV{}
	if d.Description != "" {
		entries = append(entries, utils.KV{Key: "description", Value: d.Description})
	}
	props, err := propertiesObject(d.Properties)
	if err != nil {
		return nil, err
	}
	entries = append(entries, utils.KV{Key: "properties", Value: props})
	if req := requiredNames(d.Properties); len(req) > 0 {
		entries = append(entries, utils.KV{Key: "required", Value: req})
	}
	if d.Name != "" {
		entries = append(entries, utils.KV{Key: "title", Value: d.Name})
	}
	entries = append(entries, utils.KV{Key: "type", Value: "object"})
	return entries, nil
}

// propertiesObject renders properties in insertion order; duplicate
// names would emit invalid JSON, so they are rejected.
func propertiesObject(props []Property) (utils.Object, error) {
	out := utils.Object{}
	seen := make(map[string]struct{}, len(props))
	for _, p := range props {
		if _, dup := seen[p.Name]; dup {
			return nil, fmt.Errorf("property %q appears twice in the same object; property names must be unique", p.Name)
		}
		seen[p.Name] = struct{}{}
		pObj, err := propertyObject(p)
		if err != nil {
			return nil, err
		}
		out = append(out, utils.KV{Key: p.Name, Value: pObj})
	}
	return out, nil
}

// propertyObject renders one property with the pinned alphabetical key
// layout: anyOf, default, description, items, title, type. A nullable
// property carries its items/type shape only inside anyOf next to the
// null type and emits no top-level type or items; a default renders as
// its carried value, and a nil Default (the pinned Field(None, ...)
// form) renders as null.
func propertyObject(p Property) (utils.Object, error) {
	if p.Type == "" {
		return nil, fmt.Errorf("property %q has an empty type; give every property a prompted type such as string or array", p.Name)
	}
	entries := []utils.KV{}
	if p.Nullable {
		shape := []utils.KV{}
		if p.Items != nil {
			shape = append(shape, utils.KV{Key: "items", Value: itemsValue(*p.Items)})
		}
		shape = append(shape, utils.KV{Key: "type", Value: p.Type})
		entries = append(entries, utils.KV{Key: "anyOf", Value: []any{
			utils.Object(shape),
			utils.Object{{Key: "type", Value: "null"}},
		}})
	}
	if p.HasDefault {
		entries = append(entries, utils.KV{Key: "default", Value: defaultJSONValue(p.Default)})
	}
	if p.Description != "" {
		entries = append(entries, utils.KV{Key: "description", Value: p.Description})
	}
	if !p.Nullable {
		if p.Items != nil {
			entries = append(entries, utils.KV{Key: "items", Value: itemsValue(*p.Items)})
		}
	}
	if p.Title != "" {
		entries = append(entries, utils.KV{Key: "title", Value: p.Title})
	}
	if !p.Nullable {
		entries = append(entries, utils.KV{Key: "type", Value: p.Type})
	}
	return entries, nil
}

// itemsValue renders an array item as a scalar type or a reference into
// $defs.
func itemsValue(it Items) any {
	if it.Ref != "" {
		return utils.Object{{Key: "$ref", Value: fmt.Sprintf("#/$defs/%s", it.Ref)}}
	}
	return utils.Object{{Key: "type", Value: it.Type}}
}

// requiredNames lists required property names in insertion order.
func requiredNames(props []Property) []any {
	var out []any
	for _, p := range props {
		if p.Required {
			out = append(out, p.Name)
		}
	}
	return out
}

// defaultJSONValue widens typed default slices into the []any shape the
// ordered serializer accepts; scalar defaults and nil pass through
// unchanged, nil rendering as the pinned explicit-null default.
func defaultJSONValue(v any) any {
	switch d := v.(type) {
	case []string:
		out := make([]any, len(d))
		for i, s := range d {
			out[i] = s
		}
		return out
	case []int64:
		out := make([]any, len(d))
		for i, n := range d {
			out[i] = n
		}
		return out
	case []float64:
		out := make([]any, len(d))
		for i, f := range d {
			out[i] = f
		}
		return out
	case []bool:
		out := make([]any, len(d))
		for i, b := range d {
			out[i] = b
		}
		return out
	default:
		return v
	}
}

// checkItemRefs rejects item references naming no declared definition;
// a dangling reference would silently produce a broken prompt.
func checkItemRefs(props []Property, defs map[string]struct{}) error {
	for _, p := range props {
		if p.Items == nil || p.Items.Ref == "" {
			continue
		}
		if _, ok := defs[p.Items.Ref]; !ok {
			return fmt.Errorf("array property %q references schema definition %q, which is not declared; add the Def or fix the reference", p.Name, p.Items.Ref)
		}
	}
	return nil
}

// Validate parses raw (already fence-stripped) JSON text against the
// schema's top level: the text must decode to a JSON object, every
// required property must be present, and every present property's value
// must match its prompted kind, null allowed only for nullable
// properties. Array item CONTENTS are not validated here; per-item
// malformation is the caller's parser domain. The error names the first
// violation.
func (s *Schema) Validate(raw string) error {
	var top any
	if err := json.Unmarshal([]byte(raw), &top); err != nil {
		return grapherr.NewValidationError(opValidate, fmt.Sprintf("the response text does not decode as JSON (%v); it must be a JSON object matching the requested format", err))
	}
	obj, ok := top.(map[string]any)
	if !ok {
		return grapherr.NewValidationError(opValidate, fmt.Sprintf("the response is a JSON %s, not an object; request an object carrying the properties %s", valueKind(top), strings.Join(propertyNames(s.Properties), ", ")))
	}
	for _, p := range s.Properties {
		v, present := obj[p.Name]
		if !present {
			if p.Required {
				return grapherr.NewValidationError(opValidate, fmt.Sprintf("the required property %q is missing from the response; request the extraction again so the model returns the full object", p.Name))
			}
			continue
		}
		if v == nil {
			if !p.Nullable {
				return grapherr.NewValidationError(opValidate, fmt.Sprintf("property %q is null but the schema does not allow null; the model must return a %s", p.Name, p.Type))
			}
			continue
		}
		if !matchesPromptedType(p.Type, v) {
			return grapherr.NewValidationError(opValidate, fmt.Sprintf("property %q is a JSON %s but the schema prompts for %s; request the extraction again for a well-formed value", p.Name, valueKind(v), p.Type))
		}
	}
	return nil
}

// matchesPromptedType checks a decoded JSON value against the prompted
// kind. JSON decodes every number as float64, so an integer is a
// float64 with no fractional part. Unknown prompted kinds match
// anything.
func matchesPromptedType(prompted string, v any) bool {
	switch prompted {
	case "string":
		_, ok := v.(string)
		return ok
	case "integer":
		n, ok := v.(float64)
		return ok && n == math.Trunc(n)
	case "number":
		_, ok := v.(float64)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "object":
		_, ok := v.(map[string]any)
		return ok
	default:
		return true
	}
}

// valueKind names a decoded JSON value's kind for error messages.
func valueKind(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case float64:
		return "number"
	case string:
		return "string"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	default:
		return fmt.Sprintf("%T", v)
	}
}

// propertyNames lists property names in insertion order.
func propertyNames(props []Property) []string {
	names := make([]string, len(props))
	for i, p := range props {
		names[i] = p.Name
	}
	return names
}
