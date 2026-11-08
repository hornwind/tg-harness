package driver

import (
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/codec"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opEncode = "encode-properties"

// nodeBaseKeys are the property names the entity-node record parser removes
// from the flattened property map before returning custom attributes. A
// custom attribute reusing one of these names is never persisted: the write
// path skips it so it can never shadow a base field, mirroring the upstream
// save guard that only copies attribute keys absent from the base data.
var nodeBaseKeys = []string{
	"uuid", "name", "group_id", "name_embedding", "summary", "created_at", "labels",
}

// edgeBaseKeys are the property names the entity-edge record parser removes
// from the flattened relationship property map. Entity edges have no
// "summary" or "labels" base field, so those names stay valid edge
// attributes; the two sets deliberately differ.
var edgeBaseKeys = []string{
	"uuid", "source_node_uuid", "target_node_uuid", "fact", "fact_embedding",
	"name", "group_id", "episodes", "created_at", "expired_at", "valid_at",
	"invalid_at", "reference_time",
}

// EncodeProperties converts model attributes to parameter-safe values:
// every value first passes the canonical value domain (shape validation,
// then the width normalization that folds every integer width into int64
// and float32 into float64), then the encoding rules below apply. Datetimes
// must already be strings produced by utils.FormatPythonISO (a time.Time
// value is rejected with that instruction), NUL bytes are stripped from
// strings and string arrays (the pinned client renders U+0000 as the four
// characters \x00, which the server stores literally instead of rejecting),
// model-level nil becomes the NullValue sentinel so the value round-trips
// as property removal, and every other shape goes through ToParam, which
// rejects nested maps, non-finite floats and nil containers with the
// offending key path in the message. Whitespace is never trimmed.
func EncodeProperties(attrs map[string]any) (map[string]any, error) {
	out := make(map[string]any, len(attrs))
	for _, key := range slices.Sorted(maps.Keys(attrs)) {
		encoded, err := encodePropertyValue(attrs[key], key)
		if err != nil {
			return nil, err
		}
		out[key] = encoded
	}
	return out, nil
}

func encodePropertyValue(value any, key string) (any, error) {
	// An any holding a typed nil slice is not == nil, and the slice branches
	// below would rebuild it into a fresh empty array. The element kind it
	// erased cannot be recovered at read time, so the nil slice is rejected
	// here before any branch can fabricate a value the caller never supplied.
	rv := reflect.ValueOf(value)
	if rv.IsValid() && rv.Kind() == reflect.Slice && rv.IsNil() {
		return nil, grapherr.NewValidationError(opEncode, fmt.Sprintf(
			"attribute %q rejected: a nil slice erases its element kind; pass an explicit empty slice for an empty value",
			key,
		))
	}
	switch typed := value.(type) {
	case nil:
		return NullValue{}, nil
	case string:
		return stripNUL(typed), nil
	case []string:
		stripped := make([]string, len(typed))
		for i, element := range typed {
			stripped[i] = stripNUL(element)
		}
		return stripped, nil
	case time.Time:
		// The canonical value layer rejects timestamps too; this branch
		// keeps the parameter layer's recovery instruction, which names
		// the ISO formatter callers must use.
		return ToParam(value, key)
	case []any:
		// Decoded records hand arrays back in the client's []any shape:
		// every element passes the canonical value layer and is stripped
		// exactly like a typed slice's, with the element index in the
		// error path.
		encoded := make([]any, len(typed))
		for i, element := range typed {
			path := fmt.Sprintf("%s[%d]", key, i)
			normalized, err := codec.NormalizeValue(element, path)
			if err != nil {
				return nil, err
			}
			if text, ok := normalized.(string); ok {
				encoded[i] = stripNUL(text)
				continue
			}
			converted, err := ToParam(normalized, path)
			if err != nil {
				return nil, err
			}
			encoded[i] = converted
		}
		return encoded, nil
	default:
		normalized, err := codec.NormalizeValue(value, key)
		if err != nil {
			return nil, err
		}
		return ToParam(normalized, key)
	}
}

// stripNUL removes U+0000, the one byte the pinned parameter boundary cannot
// carry: the client quotes it into \x00, the server's Cypher unescaper does
// not know that escape and silently stores the four literal characters. Only
// NUL is stripped; every other character, including whitespace, round-trips.
func stripNUL(s string) string {
	return strings.ReplaceAll(s, "\x00", "")
}

// DecodeProperties converts a server node record's flattened property map
// back to model attributes: the entity-node base keys are subtracted (they
// are parsed into typed fields separately) and the remainder must satisfy the
// flat scalar / homogeneous scalar-array attributes contract. Values pass
// through exactly as stored: ISO datetime strings stay strings and vecf32
// values stay float slices; no reinterpretation happens here.
func DecodeProperties(raw map[string]any) (map[string]any, error) {
	return decodeProperties(raw, nodeBaseKeys, "entity node")
}

// decodeEdgeProperties is the relationship variant: the entity-edge base
// keys are subtracted instead. Exported code reaches it through the edge
// record converter only.
func decodeEdgeProperties(raw map[string]any) (map[string]any, error) {
	return decodeProperties(raw, edgeBaseKeys, "entity edge")
}

func decodeProperties(raw map[string]any, baseKeys []string, kind string) (map[string]any, error) {
	remainder := make(map[string]any, len(raw))
	maps.Copy(remainder, raw)
	for _, key := range baseKeys {
		delete(remainder, key)
	}
	if err := models.ValidateAttributes(remainder); err != nil {
		return nil, grapherr.NewValidationError(opEncode, fmt.Sprintf(
			"decoded properties of an %s carry an unsupported value shape: %v; the stored property cannot be represented as a custom attribute, so the record was rejected instead of silently coerced",
			kind, err,
		))
	}
	return remainder, nil
}
