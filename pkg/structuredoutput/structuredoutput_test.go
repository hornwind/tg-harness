package structuredoutput_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

const objectSchema = `{"type":"object"}`

func compile(t *testing.T, schema string) *structuredoutput.Schema {
	t.Helper()
	compiled, err := structuredoutput.Compile("example", json.RawMessage(schema))
	require.NoError(t, err)
	require.NotNil(t, compiled)
	return compiled
}

func requireSetupError(t *testing.T, err error) {
	t.Helper()
	require.Error(t, err)
	_, correctable := errors.AsType[*structuredoutput.ValidationError](err)
	require.False(t, correctable, "unexpected model correction: %v", err)
}

func requireValidationError(t *testing.T, err error) *structuredoutput.ValidationError {
	t.Helper()
	validation, ok := errors.AsType[*structuredoutput.ValidationError](err)
	require.True(t, ok, "expected a validation error, got %v", err)
	require.NotEmpty(t, validation.Error())
	require.NotEmpty(t, validation.CorrectionMessage())
	return validation
}

func TestCompile(t *testing.T) {
	externalFile := filepath.Join(t.TempDir(), "schema.json")
	require.NoError(t, os.WriteFile(externalFile, []byte(objectSchema), 0o600))
	externalURL := (&url.URL{Scheme: "file", Path: externalFile}).String()

	for _, tc := range []struct {
		name   string
		schema string
	}{
		{"empty", ""},
		{"malformed", `{"type":`},
		{"multiple documents", `{"type":"object"} {}`},
		{"invalid schema keyword", `{"type":"object","required":true}`},
		{"boolean schema", `true`},
		{"root type absent", `{"properties":{}}`},
		{"root type union", `{"type":["object","null"]}`},
		{"root type string", `{"type":"string"}`},
		{"root type inferred from ref", `{"$defs":{"Object":{"type":"object"}},"$ref":"#/$defs/Object"}`},
		{"root type inferred from composition", `{"allOf":[{"type":"object"}]}`},
		{"invalid dialect declaration", `{"type":"object","$schema":7}`},
		{"dialect fragment", `{"type":"object","$schema":"https://json-schema.org/draft/2020-12/schema#unknown"}`},
		{"relative dialect", `{"type":"object","$schema":"draft/2020-12/schema"}`},
		{"unsupported dialect", `{"type":"object","$schema":"https://schema.invalid/draft"}`},
		{"duplicate root key", `{"type":"object","type":"object"}`},
		{"duplicate nested key", `{"type":"object","properties":{"a":{"minLength":1,"minLength":2}}}`},
		{"duplicate escaped key in array", `{"type":"object","allOf":[{"type":"object","\u0074ype":"object"}]}`},
		{"unresolved local ref", `{"type":"object","$ref":"#/$defs/Missing"}`},
		{"external file ref", fmt.Sprintf(`{"type":"object","$ref":%q}`, externalURL)},
		{"external file dialect", fmt.Sprintf(`{"type":"object","$schema":%q}`, externalURL)},
		{"external network ref", `{"type":"object","$ref":"https://schema.invalid/object.json"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			schema, err := structuredoutput.Compile("example", json.RawMessage(tc.schema))
			requireSetupError(t, err)
			require.Nil(t, schema)
		})
	}
	for _, name := range []string{"", " \t\n"} {
		schema, err := structuredoutput.Compile(name, json.RawMessage(objectSchema))
		requireSetupError(t, err)
		require.Nil(t, schema)
	}

	schema := compile(t, `{"type":"object","properties":{"list":{
		"type":"array","prefixItems":[{"type":"integer"}],"items":false
	}}}`)
	require.NoError(t, schema.Validate(`{"list":[1]}`))
	_ = requireValidationError(t, schema.Validate(`{"list":["1"]}`))
	_ = requireValidationError(t, schema.Validate(`{"list":[1,2]}`))
}

func TestDeclaredDialectFormats(t *testing.T) {
	for _, tc := range []struct {
		name       string
		dialect    string
		rejectDate bool
	}{
		{"default", "", false},
		{"draft 7", `"$schema":"http://json-schema.org/draft-07/schema#",`, true},
		{"2019-09", `"$schema":"https://json-schema.org/draft/2019-09/schema",`, false},
		{"2020-12", `"$schema":"https://json-schema.org/draft/2020-12/schema",`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			schema := compile(t, fmt.Sprintf(`{%s"type":"object","properties":{"date":{"type":"string","format":"date"}}}`, tc.dialect))
			require.NoError(t, schema.Validate(`{"date":"2024-02-29"}`))
			err := schema.Validate(`{"date":"not-a-date"}`)
			if tc.rejectDate {
				_ = requireValidationError(t, err)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestUninitializedSchema(t *testing.T) {
	for _, schema := range []*structuredoutput.Schema{nil, {}} {
		_, err := schema.Format(structuredoutput.JSONObject)
		requireSetupError(t, err)
		_, err = schema.Format(structuredoutput.Mode(255))
		requireSetupError(t, err)
		requireSetupError(t, schema.Validate("invalid JSON"))
		decoded, err := structuredoutput.Decode[map[string]any](schema, "invalid JSON")
		requireSetupError(t, err)
		require.Nil(t, decoded)
	}
}

func jsonValue(t *testing.T, raw string) any {
	t.Helper()
	require.True(t, json.Valid([]byte(raw)), "invalid JSON: %s", raw)
	decoder := json.NewDecoder(strings.NewReader(raw))
	decoder.UseNumber()
	var value any
	require.NoError(t, decoder.Decode(&value))
	return value
}

func TestFormatAndOwnership(t *testing.T) {
	const name = "Verifier α / answer!"
	const definition = `{
	  "type":"object",
	  "properties":{"result":{"$ref":"#/$defs/Result"}},
	  "required":["result"],
	  "$defs":{"Result":{"type":"object","properties":{"id":{"minimum":9007199254740993}}}}
	}`
	raw := json.RawMessage(definition)
	schema, err := structuredoutput.Compile(name, raw)
	require.NoError(t, err)
	clear(raw)
	require.NoError(t, schema.Validate(`{"result":{"id":9007199254740993}}`))

	var zeroMode structuredoutput.Mode
	object, err := schema.Format(zeroMode)
	require.NoError(t, err)
	native, err := schema.Format(structuredoutput.JSONSchema)
	require.NoError(t, err)
	require.Empty(t, native.Instructions)
	_, err = schema.Format(structuredoutput.Mode(255))
	requireSetupError(t, err)

	start := strings.IndexByte(object.Instructions, '{')
	end := strings.LastIndexByte(object.Instructions, '}')
	require.GreaterOrEqual(t, start, 0)
	require.Greater(t, end, start)
	require.Equal(t, jsonValue(t, definition), jsonValue(t, object.Instructions[start:end+1]))

	instructions := strings.ToLower(fmt.Sprintf("%s %s", object.Instructions[:start], object.Instructions[end+1:]))
	for _, cue := range []string{"one", "complete", "json object", "required", "markdown", "commentary"} {
		require.Contains(t, instructions, cue)
	}

	for _, tc := range []struct {
		format structuredoutput.Format
		mode   structuredoutput.Mode
		wire   string
	}{
		{object, zeroMode, `{"type":"json_object"}`},
		{native, structuredoutput.JSONSchema, fmt.Sprintf(
			`{"type":"json_schema","json_schema":{"name":%q,"strict":false,"schema":%s}}`, name, definition,
		)},
	} {
		require.NotNil(t, tc.format.Option)
		original := llms.CallOptions{
			Model: "configured", Temperature: 0.3, JSONMode: true, StopWords: []string{"stop"},
		}
		first, second := original, original
		tc.format.Option(&first)
		tc.format.Option(&second)
		expected := jsonValue(t, tc.wire)
		require.Equal(t, expected, jsonValue(t, string(first.RawResponseFormat)))
		clear(first.RawResponseFormat)
		require.Equal(t, expected, jsonValue(t, string(second.RawResponseFormat)))

		tc.format.Option(&first)
		require.Equal(t, expected, jsonValue(t, string(first.RawResponseFormat)))
		fresh, err := schema.Format(tc.mode)
		require.NoError(t, err)
		fresh.Option(&second)
		require.Equal(t, expected, jsonValue(t, string(second.RawResponseFormat)))
		require.Equal(t, tc.format.Instructions, fresh.Instructions)
		first.RawResponseFormat, second.RawResponseFormat = nil, nil
		require.Equal(t, original, first)
		require.Equal(t, original, second)
	}
}

func TestResponseParsing(t *testing.T) {
	schema := compile(t, objectSchema)
	for _, raw := range []string{" \t\r\n{}\n", `{"a":{"x":1},"b":[{"x":2},{"x":3}]}`} {
		require.NoError(t, schema.Validate(raw))
		decoded, err := structuredoutput.Decode[map[string]any](schema, raw)
		require.NoError(t, err)
		require.NotNil(t, decoded)
	}
	for _, raw := range []string{
		"", " \t\n", `{"a":}`, `{"a":1,}`, "{\"a\":\"\xff\"}",
		"\x60\x60\x60json\n{}\n\x60\x60\x60", "Here is the object: {}", "{} done", "{} {}",
		"[]", "true", "1", `"object"`, "null",
		`{"a":1,"a":2}`, `{"a":[{"x":1,"x":2}]}`, `{"a":{"x":1,"\u0078":2}}`,
	} {
		t.Run(fmt.Sprintf("%q", raw), func(t *testing.T) {
			validation := requireValidationError(t, schema.Validate(raw))
			decoded, err := structuredoutput.Decode[map[string]any](schema, raw)
			require.Nil(t, decoded)
			require.Equal(t, validation.Error(), requireValidationError(t, err).Error())
		})
	}
}

func TestSchemaConstraints(t *testing.T) {
	// GraphMemory schemas use nested item definitions and nullable properties.
	schema := compile(t, `{
	  "type":"object",
	  "required":["decision","entities"],
	  "properties":{
	    "decision":{"enum":["accept","reject"]},
	    "priority":{"type":"integer","default":9007199254740993,"minimum":9007199254740993,"maximum":9007199254740994},
	    "entities":{"type":"array","items":{"$ref":"#/$defs/Entity"}}
	  },
	  "allOf":[{"if":{"properties":{"decision":{"const":"reject"}}},"then":{"required":["priority"]}}],
	  "$defs":{
	    "Entity":{
	      "type":"object",
	      "additionalProperties":false,
	      "required":["name","description","kind"],
	      "properties":{
	        "name":{"type":"string","minLength":2},
	        "description":{"anyOf":[{"type":"string"},{"type":"null"}]},
	        "kind":{"const":"person"}
	      }
	    }
	  }
	}`)
	const good = `{"name":"Sam","description":null,"kind":"person"}`
	response := fmt.Sprintf(`{"decision":"accept","entities":[%s],"extra":true}`, good)
	decoded, err := structuredoutput.Decode[map[string]any](schema, response)
	require.NoError(t, err)
	require.NotContains(t, decoded, "priority")
	require.Equal(t, true, decoded["extra"])
	require.NoError(t, schema.Validate(`{"decision":"reject","entities":[],"priority":9007199254740993}`))
	require.NoError(t, schema.Validate(`{"decision":"reject","entities":[],"priority":9007199254740994}`))

	for _, raw := range []string{
		`{"decision":"accept"}`,
		`{"decision":"unknown","entities":[]}`,
		`{"decision":"reject","entities":[]}`,
		`{"decision":"accept","entities":[],"priority":9007199254740992}`,
		`{"decision":"accept","entities":[],"priority":9007199254740995}`,
		fmt.Sprintf(`{"decision":"accept","entities":[%s,{"name":"valid","description":5,"kind":"person"}]}`, good),
		`{"decision":"accept","entities":[{"name":"x","description":"","kind":"person"}]}`,
		`{"decision":"accept","entities":[{"name":"Sam","description":null,"kind":"vehicle"}]}`,
		`{"decision":"accept","entities":[{"name":"Sam","description":null,"kind":"person","extra":true}]}`,
	} {
		t.Run(raw, func(t *testing.T) {
			_ = requireValidationError(t, schema.Validate(raw))
			decoded, err := structuredoutput.Decode[map[string]any](schema, raw)
			_ = requireValidationError(t, err)
			require.Nil(t, decoded)
		})
	}
}

func TestExtremeExponent(t *testing.T) {
	const definition = `{"type":"object","properties":{"value":{"type":"number","minimum":0}}}`
	const response = `{"value":1e999999999}`
	const extremeSchema = `{"type":"object","properties":{"value":{"type":"number","minimum":1e999999999}}}`
	schema := compile(t, definition)
	_ = requireValidationError(t, schema.Validate(response))
	decoded, err := structuredoutput.Decode[map[string]any](schema, response)
	_ = requireValidationError(t, err)
	require.Nil(t, decoded)

	schema, err = structuredoutput.Compile("example", json.RawMessage(extremeSchema))
	requireSetupError(t, err)
	require.Nil(t, schema)
}

type rejectingDestination struct{}

func (*rejectingDestination) UnmarshalJSON([]byte) error {
	return fmt.Errorf("destination rejected input: %w", structuredoutput.NewValidationError("destination-only failure"))
}

func TestTypedDecode(t *testing.T) {
	schema := compile(t, `{
	  "type":"object","required":["label","amount"],
	  "properties":{"label":{"type":"string"},"amount":{"type":"integer"}}
	}`)
	type target struct {
		Name  string `json:"label"`
		Count int8   `json:"amount"`
	}
	const good = `{"label":"one","amount":127}`
	got, err := structuredoutput.Decode[target](schema, good)
	require.NoError(t, err)
	require.Equal(t, target{Name: "one", Count: 127}, got)

	const overflow = `{"label":"decoded before overflow","amount":128}`
	require.NoError(t, schema.Validate(overflow))
	got, err = structuredoutput.Decode[target](schema, overflow)
	requireSetupError(t, err)
	require.Zero(t, got)

	incompatible, err := structuredoutput.Decode[[]int](schema, good)
	requireSetupError(t, err)
	require.Nil(t, incompatible)

	custom, err := structuredoutput.Decode[*rejectingDestination](schema, good)
	requireSetupError(t, err)
	require.Nil(t, custom)
}

func TestValidationDiagnostics(t *testing.T) {
	schema := compile(t, `{
	  "type":"object",
	  "properties":{"items":{"type":"array","items":{
	    "type":"object","additionalProperties":false,"properties":{"answer":{"enum":["accept","reject"]}}
	  }}}
	}`)
	const raw = `{"items":[{"answer":"rejected-secret-value","unknown-secret-key":"another-secret-value"}]}`
	err := fmt.Errorf("while decoding: %w", schema.Validate(raw))
	validation := requireValidationError(t, err)
	for _, message := range []string{validation.Error(), validation.CorrectionMessage()} {
		require.Contains(t, message, "/items/0/answer")
		for _, cue := range []string{"enum", "accept", "reject"} {
			require.Contains(t, message, cue)
		}
		require.NotContains(t, message, "secret")
	}
	requireCorrection(t, validation.CorrectionMessage())
	for _, raw := range []string{`{"rejected-secret-value":}`, `{"unknown-secret-key":1,"unknown-secret-key":2}`} {
		err := requireValidationError(t, schema.Validate(raw))
		require.NotContains(t, err.Error(), "secret")
		require.NotContains(t, err.CorrectionMessage(), "secret")
	}

	arbitraryKeys := compile(t, `{"type":"object","properties":{
	  "known":{"type":"object","additionalProperties":{"type":"boolean"}}
	}}`)
	validation = requireValidationError(t, arbitraryKeys.Validate(`{"known":{"684752531":"another-secret-value"}}`))
	for _, message := range []string{validation.Error(), validation.CorrectionMessage()} {
		require.Contains(t, message, "/known")
		require.Contains(t, message, "boolean")
		require.NotContains(t, message, "684752531")
		require.NotContains(t, message, "another-secret-value")
	}
}

func TestDeclaredPathsInComposedSchemas(t *testing.T) {
	for _, tc := range []struct {
		name   string
		schema string
		raw    string
		path   string
	}{
		{
			"allOf",
			`{"type":"object","allOf":[{"properties":{"answer":{"type":"boolean"}}}]}`,
			`{"answer":"rejected-secret-value"}`,
			"/answer",
		},
		{
			"ref sibling",
			`{"type":"object","$defs":{"Result":{"type":"object"}},"$ref":"#/$defs/Result",
			  "properties":{"answer":{"type":"boolean"}}}`,
			`{"answer":"rejected-secret-value"}`,
			"/answer",
		},
		{
			"draft 7 tuple",
			`{"$schema":"http://json-schema.org/draft-07/schema#","type":"object","properties":{
			  "items":{"type":"array","items":[{"type":"object","properties":{"answer":{"type":"boolean"}}}]}
			}}`,
			`{"items":[{"answer":"rejected-secret-value"}]}`,
			"/items/0/answer",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			validation := requireValidationError(t, compile(t, tc.schema).Validate(tc.raw))
			require.Contains(t, validation.Error(), tc.path)
			require.Contains(t, validation.CorrectionMessage(), tc.path)
		})
	}
}

func requireCorrection(t *testing.T, message string) {
	t.Helper()
	require.True(t, utf8.ValidString(message))
	message = strings.ToLower(message)
	require.Contains(t, message, "complete")
	require.Contains(t, message, "json object")
}

func TestCorrectionBound(t *testing.T) {
	const limit = 512
	base := structuredoutput.NewValidationError("x").CorrectionMessage()
	limitWithFraming := len(base) - 1 + limit
	for _, detail := range []string{strings.Repeat("x", 2048), strings.Repeat("日", 2048)} {
		message := structuredoutput.NewValidationError(detail).CorrectionMessage()
		requireCorrection(t, message)
		require.LessOrEqual(t, len(message), limitWithFraming)
		require.NotContains(t, message, detail)
	}

	property := strings.Repeat("界", 1024)
	schema := compile(t, fmt.Sprintf(`{"type":"object","properties":{%q:{"type":"string"}},"required":[%q]}`, property, property))
	validation := requireValidationError(t, schema.Validate("{}"))
	message := validation.CorrectionMessage()
	requireCorrection(t, message)
	require.LessOrEqual(t, len(message), limitWithFraming)
}

func TestConcurrentSchemaReuse(t *testing.T) {
	schema := compile(t, `{"type":"object","properties":{"value":{"type":"integer"}},"required":["value"]}`)
	modes := []structuredoutput.Mode{structuredoutput.JSONObject, structuredoutput.JSONSchema}
	var shared [2]structuredoutput.Format
	for _, mode := range modes {
		format, err := schema.Format(mode)
		require.NoError(t, err)
		shared[mode] = format
	}
	for worker := range 12 {
		t.Run(fmt.Sprint(worker), func(t *testing.T) {
			t.Parallel()
			for i := range 20 {
				raw := fmt.Sprintf(`{"value":%d}`, worker*20+i)
				require.NoError(t, schema.Validate(raw))
				result, err := structuredoutput.Decode[map[string]int](schema, raw)
				require.NoError(t, err)
				require.Equal(t, worker*20+i, result["value"])
				for _, mode := range modes {
					format, err := schema.Format(mode)
					require.NoError(t, err)
					var first, second llms.CallOptions
					shared[mode].Option(&first)
					shared[mode].Option(&second)
					require.NotEmpty(t, first.RawResponseFormat)
					require.Equal(t, first.RawResponseFormat, second.RawResponseFormat)
					clear(first.RawResponseFormat)
					require.True(t, json.Valid(second.RawResponseFormat))
					format.Option(&first)
					require.Equal(t, second.RawResponseFormat, first.RawResponseFormat)
				}
			}
		})
	}
}
