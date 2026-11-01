package utils

import (
	"fmt"
	"math"
	"reflect"
	"strconv"
	"strings"
	"time"
)

// KV is one ordered object entry. Object key order is load-bearing:
// prompt parity depends on Python dict insertion order.
type KV struct {
	Key   string
	Value any
}

// Object wraps ordered entries for the serializer.
type Object []KV

// ASCIIMode selects the Python ensure_ascii behavior.
type ASCIIMode uint8

const (
	// ASCIIEscape escapes every rune outside 0x20..0x7e as \uXXXX
	// (Python ensure_ascii=True); the schema-append payload uses it.
	ASCIIEscape ASCIIMode = iota
	// ASCIIUnescaped emits non-ASCII runes as raw UTF-8
	// (Python ensure_ascii=False); prompt payloads use it.
	ASCIIUnescaped
)

// MarshalPython serializes v with Python json.dumps semantics for the
// supported value set: Object, []any, string, bool, nil, integers, floats.
// Separators are Python's indent=None defaults (", " and ": ") and floats use
// Python's shortest-round-trip repr, including the mandatory ".0" on integral
// floats. Plain maps are rejected: their iteration order is not insertion
// order, and key order is a correctness requirement here. Integer support is
// bounded by the Go int64/uint64 range (Python ints are unbounded); wider
// values must be pre-formatted as strings by the caller. Non-finite floats
// are rejected with an error; Python json would emit Infinity/NaN tokens that
// no JSON parser accepts, so callers must filter such values before
// serializing. Errors are plain and self-contained; the first root-level
// caller classifies them into the package error taxonomy.
func MarshalPython(v any, mode ASCIIMode) ([]byte, error) {
	return appendValue(nil, v, mode, "root")
}

func appendValue(dst []byte, v any, mode ASCIIMode, path string) ([]byte, error) {
	switch x := v.(type) {
	case nil:
		return append(dst, "null"...), nil
	case bool:
		return strconv.AppendBool(dst, x), nil
	case string:
		return appendPythonString(dst, x, mode), nil
	case Object:
		dst = append(dst, '{')
		for i, kv := range x {
			if i > 0 {
				dst = append(dst, ',', ' ')
			}
			dst = appendPythonString(dst, kv.Key, mode)
			dst = append(dst, ':', ' ')
			var err error
			dst, err = appendValue(dst, kv.Value, mode, fmt.Sprintf("%s.%s", path, kv.Key))
			if err != nil {
				return nil, err
			}
		}
		return append(dst, '}'), nil
	case []any:
		dst = append(dst, '[')
		for i, item := range x {
			if i > 0 {
				dst = append(dst, ',', ' ')
			}
			var err error
			dst, err = appendValue(dst, item, mode, fmt.Sprintf("%s[%d]", path, i))
			if err != nil {
				return nil, err
			}
		}
		return append(dst, ']'), nil
	case int:
		return strconv.AppendInt(dst, int64(x), 10), nil
	case int8:
		return strconv.AppendInt(dst, int64(x), 10), nil
	case int16:
		return strconv.AppendInt(dst, int64(x), 10), nil
	case int32:
		return strconv.AppendInt(dst, int64(x), 10), nil
	case int64:
		return strconv.AppendInt(dst, x, 10), nil
	case uint:
		return strconv.AppendUint(dst, uint64(x), 10), nil
	case uint8:
		return strconv.AppendUint(dst, uint64(x), 10), nil
	case uint16:
		return strconv.AppendUint(dst, uint64(x), 10), nil
	case uint32:
		return strconv.AppendUint(dst, uint64(x), 10), nil
	case uint64:
		return strconv.AppendUint(dst, x, 10), nil
	case float32:
		return appendFloat(dst, float64(x), path)
	case float64:
		return appendFloat(dst, x, path)
	case time.Time:
		return nil, fmt.Errorf("cannot serialize time.Time at %s: render it with FormatPythonISO and pass the resulting string, so timestamps keep the stored ISO shape", path)
	default:
		if reflect.ValueOf(v).Kind() == reflect.Map {
			return nil, fmt.Errorf("cannot serialize Go map at %s: map iteration order is not insertion order and key order is load-bearing for byte parity; build the value with utils.Object entries instead", path)
		}
		return nil, fmt.Errorf("cannot serialize value of type %T at %s: supported values are utils.Object, []any, string, bool, nil, integers and floats", v, path)
	}
}

func appendFloat(dst []byte, f float64, path string) ([]byte, error) {
	if math.IsInf(f, 0) || math.IsNaN(f) {
		return nil, fmt.Errorf("cannot serialize non-finite float %s at %s: JSON has no representation for it; fix or drop the value before serializing", strconv.FormatFloat(f, 'g', -1, 64), path)
	}
	return append(dst, formatPythonFloat(f)...), nil
}

// formatPythonFloat renders f the way Python repr does: shortest round-trip
// digits, fixed notation only for 1e-4 <= abs < 1e16, a mandatory ".0" on
// integral values, and a sign-preserved zero. Go's shortest 'e' format
// already matches Python's exponential form digit for digit, so only the
// fixed-notation range needs custom rendering.
func formatPythonFloat(f float64) string {
	if f == 0 {
		if math.Signbit(f) {
			return "-0.0"
		}
		return "0.0"
	}
	sci := strconv.FormatFloat(math.Abs(f), 'e', -1, 64)
	e := strings.IndexByte(sci, 'e')
	digits := strings.Replace(sci[:e], ".", "", 1)
	exp, err := strconv.Atoi(sci[e+1:])
	if err != nil {
		return sci
	}
	var b strings.Builder
	if f < 0 {
		b.WriteByte('-')
	}
	fracLen := len(digits) - 1 - exp
	switch {
	case exp >= 16 || exp < -4:
		b.WriteString(sci)
	case fracLen <= 0:
		b.WriteString(digits)
		for range exp + 1 - len(digits) {
			b.WriteByte('0')
		}
		b.WriteString(".0")
	case exp >= 0:
		b.WriteString(digits[:exp+1])
		b.WriteByte('.')
		b.WriteString(digits[exp+1:])
	default:
		b.WriteString("0.")
		for range -exp - 1 {
			b.WriteByte('0')
		}
		b.WriteString(digits)
	}
	return b.String()
}

// appendPythonString appends s as a JSON string with Python's escaping:
// the two mandatory escapes, short forms for the five named control runes,
// \uXXXX for every other control rune, and in ASCIIEscape mode \uXXXX for
// every rune outside 0x20..0x7e (0x7f included), with surrogate pairs above
// 0xffff. ASCIIUnescaped mode keeps every rune >= 0x20 raw, 0x7f and the
// Unicode line/bom separators included.
func appendPythonString(dst []byte, s string, mode ASCIIMode) []byte {
	dst = append(dst, '"')
	for _, r := range s {
		switch {
		case r == '"':
			dst = append(dst, '\\', '"')
		case r == '\\':
			dst = append(dst, '\\', '\\')
		case r == '\b':
			dst = append(dst, '\\', 'b')
		case r == '\f':
			dst = append(dst, '\\', 'f')
		case r == '\n':
			dst = append(dst, '\\', 'n')
		case r == '\r':
			dst = append(dst, '\\', 'r')
		case r == '\t':
			dst = append(dst, '\\', 't')
		case r < 0x20:
			dst = fmt.Appendf(dst, "\\u%04x", r)
		case mode == ASCIIUnescaped || r < 0x7f:
			dst = append(dst, string(r)...)
		case r > 0xffff:
			v := r - 0x10000
			dst = fmt.Appendf(dst, "\\u%04x\\u%04x", 0xd800+(v>>10), 0xdc00+(v&0x3ff))
		default:
			dst = fmt.Appendf(dst, "\\u%04x", r)
		}
	}
	return append(dst, '"')
}
