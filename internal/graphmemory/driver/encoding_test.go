package driver

import (
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// EncodeProperties must carry Python-ISO datetime strings through unchanged
// and strip NUL from strings and string arrays; whitespace survives.
func TestEncodePropertiesISOAndNUL(t *testing.T) {
	t.Parallel()
	timestamp := time.Date(2026, 10, 31, 12, 34, 56, 123456000, time.UTC)
	iso := utils.FormatPythonISO(timestamp)
	attrs := map[string]any{
		"valid_at":    iso,
		"with_nul":    "nul\x00byte",
		"array":       []string{"a\x00b", "plain"},
		"spaced":      "  keep me  ",
		"plain":       "quotes'back\\slash\nnewline",
		"int":         int64(7),
		"float":       1.5,
		"bool":        true,
		"int_array":   []int64{1, 2},
		"float_array": []float64{0.5, 1.5},
		"bool_array":  []bool{false},
	}
	encoded, err := EncodeProperties(attrs)
	if err != nil {
		t.Fatalf("EncodeProperties: %v", err)
	}
	if got := encoded["valid_at"]; got != iso {
		t.Fatalf("ISO datetime string changed: got %v want %v", got, iso)
	}
	if got := encoded["with_nul"]; got != "nulbyte" {
		t.Fatalf("NUL not stripped from string: got %q", got)
	}
	if got := encoded["array"]; !slices.Equal(got.([]string), []string{"ab", "plain"}) {
		t.Fatalf("NUL not stripped from array elements: got %v", got)
	}
	if got := encoded["spaced"]; got != "  keep me  " {
		t.Fatalf("whitespace must not be trimmed: got %q", got)
	}
	if got := encoded["plain"]; got != "quotes'back\\slash\nnewline" {
		t.Fatalf("escaping-class characters changed: got %q", got)
	}
	for _, key := range []string{"int", "float", "bool", "int_array", "float_array", "bool_array"} {
		if encoded[key] == nil {
			t.Fatalf("key %q lost during encoding", key)
		}
	}
}

// Nested maps are rejected with the offending key path in the message,
// whether they sit at the top level or inside an array.
func TestEncodePropertiesRejectsNested(t *testing.T) {
	t.Parallel()
	err := newEncoded(t, map[string]any{"settings": map[string]any{"inner": "v"}})
	if err == nil {
		t.Fatal("nested map must be rejected")
	}
	if !strings.Contains(err.Error(), `"settings"`) {
		t.Fatalf("error must name the offending key, got: %v", err)
	}
	assertValidationKind(t, err)

	err = newEncoded(t, map[string]any{"items": []any{map[string]any{"a": 1}}})
	if err == nil {
		t.Fatal("map inside an array must be rejected")
	}
	if !strings.Contains(err.Error(), `"items[0]"`) {
		t.Fatalf("error must name the array element path, got: %v", err)
	}

	err = newEncoded(t, map[string]any{"when": time.Now()})
	if err == nil {
		t.Fatal("time.Time must be rejected with the ISO instruction")
	}
	if !strings.Contains(err.Error(), "FormatPythonISO") {
		t.Fatalf("error must point at the ISO encoder, got: %v", err)
	}
}

func newEncoded(t *testing.T, attrs map[string]any) error {
	t.Helper()
	_, err := EncodeProperties(attrs)
	return err
}

// TestEncodePropertiesRejectsNilSlices proves the encoder never fabricates
// an empty array from a nil slice: rebuilding it would discard the element
// kind and store a value the caller never supplied. Explicit empty slices
// stay accepted and untyped nil keeps meaning property removal.
func TestEncodePropertiesRejectsNilSlices(t *testing.T) {
	t.Parallel()

	rejected := []struct {
		name  string
		value any
	}{
		{name: "string slice", value: []string(nil)},
		{name: "interface slice", value: []any(nil)},
		{name: "int64 slice", value: []int64(nil)},
		{name: "bool slice", value: []bool(nil)},
		{name: "float64 slice", value: []float64(nil)},
		{name: "float32 slice", value: []float32(nil)},
	}
	for _, tc := range rejected {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			out, err := EncodeProperties(map[string]any{"bad_value": tc.value})
			if err == nil {
				t.Fatalf("a nil %T attribute must be rejected, got no error and value %#v", tc.value, out["bad_value"])
			}
			if !strings.Contains(err.Error(), `"bad_value"`) {
				t.Fatalf("error must name the offending attribute key, got: %v", err)
			}
			if !strings.Contains(err.Error(), "explicit empty slice") {
				t.Fatalf("error must name the remedy, got: %v", err)
			}
			assertValidationKind(t, err)
		})
	}

	t.Run("explicit empty slice is accepted", func(t *testing.T) {
		t.Parallel()
		encoded, err := EncodeProperties(map[string]any{"ok_value": []string{}})
		if err != nil {
			t.Fatalf("an explicit empty slice must encode, got: %v", err)
		}
		empty, ok := encoded["ok_value"].([]string)
		if !ok {
			t.Fatalf("an explicit empty slice must encode as an array, got %T", encoded["ok_value"])
		}
		if len(empty) != 0 {
			t.Fatalf("an explicit empty slice must stay empty, got %v", empty)
		}
		decoded, err := DecodeProperties(map[string]any{"ok_value": []any{}})
		if err != nil {
			t.Fatalf("the canonical empty array must decode, got: %v", err)
		}
		if !reflect.DeepEqual(decoded["ok_value"], []any{}) {
			t.Fatalf("the canonical empty array must decode as an empty array, got %#v", decoded["ok_value"])
		}
	})

	t.Run("untyped nil still removes the property", func(t *testing.T) {
		t.Parallel()
		encoded, err := EncodeProperties(map[string]any{"gone": nil})
		if err != nil {
			t.Fatalf("untyped nil is the removal channel and must encode, got: %v", err)
		}
		if _, ok := encoded["gone"].(NullValue); !ok {
			t.Fatalf("untyped nil must encode as the null sentinel, got %T", encoded["gone"])
		}
	})
}

// Encode followed by decode returns the original custom attributes: base
// keys are subtracted per kind, null-valued keys are removed properties, and
// every scalar shape survives verbatim. A name legal on edges but reserved
// on nodes ("summary") proves the two subtraction sets differ.
func TestDecodePropertiesRoundTrip(t *testing.T) {
	t.Parallel()
	attrs := map[string]any{
		"score":  int64(3),
		"ratio":  1.25,
		"active": true,
		"note":   "plain",
		"tags":   []string{"x", "y"},
		"nums":   []int64{9},
		"gone":   nil,
	}
	encoded, err := EncodeProperties(attrs)
	if err != nil {
		t.Fatalf("EncodeProperties: %v", err)
	}
	if _, isNull := encoded["gone"].(NullValue); !isNull {
		t.Fatalf("model-level nil must encode to the NullValue sentinel, got %T", encoded["gone"])
	}

	// Storage drops null-valued properties and flattens everything into
	// top-level properties next to the base fields.
	stored := map[string]any{}
	for key, value := range encoded {
		stored[key] = value
	}
	delete(stored, "gone")
	stored["uuid"] = "u1"
	stored["name"] = "n"
	stored["summary"] = "s"
	stored["labels"] = []any{"Entity"}

	decoded, err := DecodeProperties(stored)
	if err != nil {
		t.Fatalf("DecodeProperties: %v", err)
	}
	want := map[string]any{
		"score":  int64(3),
		"ratio":  1.25,
		"active": true,
		"note":   "plain",
		// String arrays stay []string (client-native); the other typed
		// arrays cross the parameter boundary widened to []any, the one
		// generic array shape the pinned client serializes.
		"tags": []string{"x", "y"},
		"nums": []any{int64(9)},
	}
	if !reflect.DeepEqual(decoded, want) {
		t.Fatalf("round trip mismatch:\ngot  %#v\nwant %#v", decoded, want)
	}

	edgeDecoded, err := decodeEdgeProperties(map[string]any{
		"uuid": "e1", "fact": "f", "episodes": []any{"ep"},
		"summary": "edge-legal", "score": int64(3),
	})
	if err != nil {
		t.Fatalf("decodeEdgeProperties: %v", err)
	}
	if edgeDecoded["summary"] != "edge-legal" {
		t.Fatalf("summary is a legal edge attribute and must survive edge decoding, got %v", edgeDecoded)
	}
	if edgeDecoded["fact"] != nil || edgeDecoded["uuid"] != nil {
		t.Fatalf("edge base keys must be subtracted, got %v", edgeDecoded)
	}
}

// A nil attribute encodes to the NullValue sentinel and the parameter
// boundary converts the sentinel to Go nil, the null that removes the
// property server-side. The integration suite proves the removal end to
// end; this pins the parameter payload.
func TestNilValueRemovesProperty(t *testing.T) {
	t.Parallel()
	encoded, err := EncodeProperties(map[string]any{"drop": nil, "keep": "v"})
	if err != nil {
		t.Fatalf("EncodeProperties: %v", err)
	}
	params, err := clientParams(map[string]any{"row": encoded})
	if err != nil {
		t.Fatalf("clientParams: %v", err)
	}
	row := params["row"].(map[string]any)
	if value, present := row["drop"]; !present || value != nil {
		t.Fatalf("null removal must surface as an explicit nil parameter, got present=%v value=%v", present, value)
	}
	if row["keep"] != "v" {
		t.Fatalf("non-nil values must survive, got %v", row)
	}
}

func assertValidationKind(t *testing.T, err error) {
	t.Helper()
	graphErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("error must be a grapherr.Error, got %T: %v", err, err)
	}
	if graphErr.Kind != grapherr.KindValidation {
		t.Fatalf("error must be Validation kind, got %v: %v", graphErr.Kind, err)
	}
}
