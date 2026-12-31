package structuredoutput

import (
	"encoding/json"
	"encoding/json/jsontext"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/santhosh-tekuri/jsonschema/v6"
	"github.com/santhosh-tekuri/jsonschema/v6/kind"
)

// ValidationError describes a correctable response or domain violation.
type ValidationError struct{ detail string }

const diagnosticLimit = 512

// NewValidationError marks a domain violation as correctable. The caller must
// supply a model-safe message without secrets or raw response text.
func NewValidationError(message string) *ValidationError {
	const marker = "…"
	message = strings.ToValidUTF8(message, "�")
	if len(message) > diagnosticLimit {
		end := diagnosticLimit - len(marker)
		for !utf8.RuneStart(message[end]) {
			end--
		}
		message = fmt.Sprintf("%s%s", message[:end], marker)
	}
	return &ValidationError{detail: message}
}

func (e *ValidationError) Error() string { return e.detail }

// CorrectionMessage requests a complete replacement for the rejected response.
func (e *ValidationError) CorrectionMessage() string {
	return fmt.Sprintf("Validation failed: %s\nReturn one complete corrected JSON object matching the schema, without commentary or Markdown fences.", e.detail)
}

func (s *Schema) diagnostic(failure *jsonschema.ValidationError, obj map[string]any) string {
	var detail strings.Builder
	s.appendDiagnostic(&detail, failure, obj)
	return detail.String()
}

func (s *Schema) appendDiagnostic(detail *strings.Builder, failure *jsonschema.ValidationError, obj map[string]any) {
	// Report independent failures together, keeping alternatives under anyOf
	// and oneOf together so a single branch never looks mandatory.
	switch failure.ErrorKind.(type) {
	case *kind.Schema, *kind.Group, *kind.Reference, *kind.AllOf:
		for _, cause := range failure.Causes {
			if detail.Len() >= diagnosticLimit {
				break
			}
			s.appendDiagnostic(detail, cause, obj)
		}
		return
	}
	if detail.Len() > 0 {
		detail.WriteByte('\n')
	}
	path := safePath(s.validator, obj, failure.InstanceLocation)
	detail.WriteString(describe(path, failure.ErrorKind))
}

func describe(path string, violation jsonschema.ErrorKind) string {
	switch k := violation.(type) {
	case *kind.Type:
		return fmt.Sprintf("%s: expected type %s", path, strings.Join(k.Want, " or "))
	case *kind.Required:
		return fmt.Sprintf("%s: missing required properties %q", path, k.Missing)
	case *kind.AdditionalProperties:
		return fmt.Sprintf("%s: unexpected property (additionalProperties)", path)
	case *kind.Enum:
		if allowed, err := json.Marshal(k.Want); err == nil {
			return fmt.Sprintf("%s: expected one of the enum values %s", path, allowed)
		}
	case *kind.Const:
		if allowed, err := json.Marshal(k.Want); err == nil {
			return fmt.Sprintf("%s: expected const %s", path, allowed)
		}
	case *kind.Format:
		return fmt.Sprintf("%s: expected format %s", path, k.Want)
	case *kind.Not:
		return fmt.Sprintf("%s: matches a forbidden schema (not)", path)
	}
	if keywords := violation.KeywordPath(); len(keywords) > 0 {
		return fmt.Sprintf("%s: violates %s", path, keywords[0])
	}
	return fmt.Sprintf("%s: value forbidden by schema", path)
}

// Only follow declared properties and actual array indices. A numeric object
// key can be just as sensitive as any other undeclared name.
func safePath(schema *jsonschema.Schema, value any, tokens []string) string {
	var path jsontext.Pointer
	schemas := []*jsonschema.Schema{schema}
	for _, token := range tokens {
		switch v := value.(type) {
		case map[string]any:
			schemas = childSchemas(schemas, token, -1)
			if len(schemas) == 0 {
				return fmt.Sprintf("$%s", path)
			}
			value = v[token]
		case []any:
			i, err := strconv.Atoi(token)
			if err != nil || i < 0 || i >= len(v) {
				return fmt.Sprintf("$%s", path)
			}
			value = v[i]
			schemas = childSchemas(schemas, token, i)
		default:
			return fmt.Sprintf("$%s", path)
		}
		path = path.AppendToken(token)
	}
	return fmt.Sprintf("$%s", path)
}

// References and composition may declare the same child in several branches.
// Track visited schemas per instance level so recursive references terminate.
func childSchemas(pending []*jsonschema.Schema, key string, index int) []*jsonschema.Schema {
	seen := make(map[*jsonschema.Schema]bool)
	var children []*jsonschema.Schema
	for len(pending) > 0 {
		s := pending[0]
		pending = pending[1:]
		if s == nil || seen[s] {
			continue
		}
		seen[s] = true
		pending = append(pending, s.Ref)
		pending = append(pending, s.AllOf...)
		pending = append(pending, s.AnyOf...)
		pending = append(pending, s.OneOf...)
		var child *jsonschema.Schema
		switch {
		case index < 0:
			child = s.Properties[key]
		case index < len(s.PrefixItems):
			child = s.PrefixItems[index]
		case s.Items2020 != nil:
			child = s.Items2020
		default:
			switch items := s.Items.(type) {
			case *jsonschema.Schema:
				child = items
			case []*jsonschema.Schema:
				if index < len(items) {
					child = items[index]
				}
			}
		}
		if child != nil {
			children = append(children, child)
		}
	}
	return children
}
