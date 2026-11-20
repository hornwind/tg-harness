package utils

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
)

type jsonCase struct {
	ID    string
	Value any
	True  string
	False string
}

// loadJSONCases reads one json-parity fixture. Both files share the envelope:
// an id or model name, a raw JSON value (byte_cases) or schema (schemas), and
// the expected bytes for both ASCII modes. Values are decoded with a
// token-ordered parser so object key order and integer width survive.
func loadJSONCases(t *testing.T, filename string) []jsonCase {
	t.Helper()
	raw, err := os.ReadFile(fmt.Sprintf("../testdata/parity/json/%s", filename))
	if err != nil {
		t.Fatalf("read fixture %s: %s", filename, err)
	}
	var env struct {
		Cases []struct {
			ID     string          `json:"id"`
			Model  string          `json:"model"`
			Value  json.RawMessage `json:"value"`
			Schema json.RawMessage `json:"schema"`
			True   string          `json:"ascii_true"`
			False  string          `json:"ascii_false"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		t.Fatalf("decode fixture %s: %s", filename, err)
	}
	cases := make([]jsonCase, 0, len(env.Cases))
	for _, c := range env.Cases {
		rawValue := c.Value
		if rawValue == nil {
			rawValue = c.Schema
		}
		v, err := decodeOrdered(rawValue)
		if err != nil {
			t.Fatalf("fixture %s case %s: %s", filename, cmp.Or(c.ID, c.Model), err)
		}
		cases = append(cases, jsonCase{ID: cmp.Or(c.ID, c.Model), Value: v, True: c.True, False: c.False})
	}
	return cases
}

// decodeOrdered decodes JSON preserving object key order (as Object) and
// integer width (int64 when the literal is integral, float64 otherwise).
func decodeOrdered(raw []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	return decodeValue(dec)
}

func decodeValue(dec *json.Decoder) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			obj := Object{}
			for dec.More() {
				keyTok, err := dec.Token()
				if err != nil {
					return nil, err
				}
				key, ok := keyTok.(string)
				if !ok {
					return nil, fmt.Errorf("object key is not a string: %v", keyTok)
				}
				val, err := decodeValue(dec)
				if err != nil {
					return nil, err
				}
				obj = append(obj, KV{Key: key, Value: val})
			}
			if _, err := dec.Token(); err != nil {
				return nil, err
			}
			return obj, nil
		case '[':
			arr := []any{}
			for dec.More() {
				val, err := decodeValue(dec)
				if err != nil {
					return nil, err
				}
				arr = append(arr, val)
			}
			if _, err := dec.Token(); err != nil {
				return nil, err
			}
			return arr, nil
		default:
			return nil, fmt.Errorf("unexpected delimiter %v", t)
		}
	case json.Number:
		if i, err := t.Int64(); err == nil {
			return i, nil
		}
		f, err := t.Float64()
		if err != nil {
			return nil, err
		}
		return f, nil
	default:
		return tok, nil
	}
}

func TestMarshalPythonBytes(t *testing.T) {
	t.Parallel()
	for _, c := range loadJSONCases(t, "byte_cases.json") {
		if c.ID == "nonfinite" {
			// JSON cannot carry the literals, so the fixture stores them as
			// strings; the rejection itself is TestMarshalPythonRejectsNonFinite
			continue
		}
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			got, err := MarshalPython(c.Value, ASCIIEscape)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != c.True {
				t.Errorf("escape mode byte mismatch:\n got: %s\nwant: %s", got, c.True)
			}
			got, err = MarshalPython(c.Value, ASCIIUnescaped)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != c.False {
				t.Errorf("unescaped mode byte mismatch:\n got: %s\nwant: %s", got, c.False)
			}
		})
	}
}

func TestMarshalPythonASCII(t *testing.T) {
	t.Parallel()
	sawDivergent := false
	for _, c := range loadJSONCases(t, "schemas.json") {
		if c.True != c.False {
			sawDivergent = true
		}
		t.Run(c.ID, func(t *testing.T) {
			t.Parallel()
			got, err := MarshalPython(c.Value, ASCIIEscape)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != c.True {
				t.Errorf("escape mode byte mismatch:\n got: %s\nwant: %s", got, c.True)
			}
			got, err = MarshalPython(c.Value, ASCIIUnescaped)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != c.False {
				t.Errorf("unescaped mode byte mismatch:\n got: %s\nwant: %s", got, c.False)
			}
		})
	}
	if !sawDivergent {
		t.Error("expected at least one schema whose ASCII modes diverge on non-ASCII descriptions")
	}
}

func TestMarshalPythonRejectsPlainMap(t *testing.T) {
	t.Parallel()
	_, err := MarshalPython(map[string]any{"a": 1}, ASCIIEscape)
	if err == nil {
		t.Fatal("expected a plain map to be rejected")
	}
	if !strings.Contains(err.Error(), "utils.Object") {
		t.Errorf("error is not actionable: %s", err)
	}
	nested := []any{Object{{Key: "m", Value: map[string]int{"x": 1}}}}
	if _, err := MarshalPython(nested, ASCIIUnescaped); err == nil {
		t.Error("expected a nested map to be rejected")
	}
}

func TestMarshalPythonRejectsNonFinite(t *testing.T) {
	t.Parallel()
	// keys mirror the byte_cases nonfinite case, which cannot store the
	// literals as numbers
	val := Object{
		{Key: "inf", Value: math.Inf(1)},
		{Key: "neg_inf", Value: math.Inf(-1)},
		{Key: "nan", Value: math.NaN()},
	}
	for _, mode := range []ASCIIMode{ASCIIEscape, ASCIIUnescaped} {
		_, err := MarshalPython(val, mode)
		if err == nil {
			t.Errorf("mode %d: expected non-finite floats to be rejected", mode)
			continue
		}
		if !strings.Contains(err.Error(), "non-finite") {
			t.Errorf("mode %d: error is not actionable: %s", mode, err)
		}
	}
	if _, err := MarshalPython(math.NaN(), ASCIIEscape); err == nil {
		t.Error("expected a bare NaN to be rejected")
	}
}

func TestPythonFloatRepr(t *testing.T) {
	t.Parallel()
	cases := []struct {
		in   float64
		want string
	}{
		{0, "0.0"},
		{math.Copysign(0, -1), "-0.0"},
		{1, "1.0"},
		{2.5, "2.5"},
		{0.1, "0.1"},
		{-1.5, "-1.5"},
		{123.456, "123.456"},
		// fixed notation up to 1e16 exclusive: the threshold cases where
		// Go's own 'g' formatting would switch to an exponent early
		{1e6, "1000000.0"},
		{123456789, "123456789.0"},
		{1e15, "1000000000000000.0"},
		{1e16, "1e+16"},
		{1e17, "1e+17"},
		{1e100, "1e+100"},
		// fixed notation down to 1e-4 inclusive
		{1e-4, "0.0001"},
		{1e-5, "1e-05"},
		{1e-7, "1e-07"},
		{5e-324, "5e-324"},
		{math.MaxFloat64, "1.7976931348623157e+308"},
		{0.3333333333333333, "0.3333333333333333"},
	}
	for _, c := range cases {
		if got := formatPythonFloat(c.in); got != c.want {
			t.Errorf("formatPythonFloat(%v) = %s, want %s", c.in, got, c.want)
		}
	}
}
