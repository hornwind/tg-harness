// Package structuredoutput prepares JSON response formats and validates model
// responses against the same schema. Callers select the backend mode, include
// any instructions in the prompt, and decide whether to retry a ValidationError.
package structuredoutput

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Mode selects the response format supported by the backend.
type Mode uint8

const (
	// JSONObject supplies the schema in prompt instructions.
	JSONObject Mode = iota
	// JSONSchema embeds the schema in the response format with strict disabled.
	JSONSchema
)

// Schema is immutable and safe for concurrent use after Compile.
type Schema struct {
	validator    *jsonschema.Schema
	native       string
	instructions string
}

// Format pairs a reusable call option with optional system prompt instructions.
type Format struct {
	Option       llms.CallOption
	Instructions string
}

var errUninitialized = errors.New("structuredoutput: schema must be compiled before use")

// Compile builds a self-contained object schema, defaulting to Draft 2020-12.
// The caller may reuse the input buffer after Compile returns.
func Compile(name string, schema json.RawMessage) (*Schema, error) {
	if strings.TrimSpace(name) == "" {
		return nil, errors.New("structuredoutput: schema name is blank")
	}
	doc, err := parseObject(schema)
	if err != nil {
		return nil, fmt.Errorf("schema %q: %v", name, err)
	}
	if doc["type"] != "object" {
		return nil, fmt.Errorf("schema %q must declare type object", name)
	}
	// The compiler also recognizes scheme-less names and can drop a fragment
	// while loading a metaschema. Require a complete dialect URI here.
	if dialect, present := doc["$schema"]; present {
		uri, _ := dialect.(string)
		base, fragment, _ := strings.Cut(uri, "#")
		if fragment != "" || !strings.HasPrefix(base, "https://") && !strings.HasPrefix(base, "http://") {
			return nil, fmt.Errorf("schema %q has an invalid $schema URI", name)
		}
	}

	const resource = "https://structuredoutput.invalid/schema"
	compiler := jsonschema.NewCompiler()
	compiler.DefaultDraft(jsonschema.Draft2020)
	compiler.UseLoader(nil) // Disable the default file loader, including for dialect resolution.
	if err := compiler.AddResource(resource, doc); err != nil {
		return nil, fmt.Errorf("register schema %q: %v", name, err)
	}
	compiled, err := compiler.Compile(resource)
	if err != nil {
		return nil, fmt.Errorf("compile schema %q: %v", name, err)
	}
	payload, err := json.Marshal(map[string]any{
		"type":        "json_schema",
		"json_schema": map[string]any{"name": name, "strict": false, "schema": schema},
	})
	if err != nil {
		return nil, fmt.Errorf("encode schema %q: %w", name, err)
	}
	return &Schema{
		validator:    compiled,
		native:       string(payload),
		instructions: fmt.Sprintf("Return exactly one complete JSON object matching the following schema. Include all required properties. Do not include Markdown fences, commentary or any surrounding text.\n%s", schema),
	}, nil
}

// Format prepares one request mode. Each option application owns its payload.
func (s *Schema) Format(mode Mode) (Format, error) {
	if s == nil || s.validator == nil {
		return Format{}, errUninitialized
	}
	var payload, instructions string
	switch mode {
	case JSONObject:
		payload = `{"type":"json_object"}`
		instructions = s.instructions
	case JSONSchema:
		payload = s.native
	default:
		return Format{}, fmt.Errorf("structuredoutput: unsupported mode %d", mode)
	}
	return Format{
		Instructions: instructions,
		Option: func(o *llms.CallOptions) {
			llms.WithRawResponseFormat(json.RawMessage(payload))(o)
		},
	}, nil
}
