package bolt

import (
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/codec"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// opDecodeRecord names record decoding in errors.
const opDecodeRecord = "decode-record"

// rowString returns the column as a string, empty when the column is absent
// or null.
func rowString(row map[string]any, key string) string {
	value, ok := row[key].(string)
	if !ok {
		return ""
	}
	return value
}

// rowMap returns the column as a property map. A missing column yields an
// empty map, so attribute extraction sees no custom attributes.
func rowMap(row map[string]any, key string) map[string]any {
	if value, ok := row[key].(map[string]any); ok {
		return value
	}
	return map[string]any{}
}

// rowStringSlice decodes a stored string list. An absent or null column is
// nil; any other shape is rejected rather than coerced.
func rowStringSlice(row map[string]any, key, kind string) ([]string, error) {
	raw, present := row[key]
	if !present || raw == nil {
		return nil, nil
	}
	items, ok := raw.([]any)
	if !ok {
		return nil, rowShapeError(kind, key, raw, "a stored string list decodes from a list value, and this column is not a list")
	}
	out := make([]string, len(items))
	for i, item := range items {
		text, ok := item.(string)
		if !ok {
			return nil, rowShapeError(kind, key, item, fmt.Sprintf("list element %d is not a string", i))
		}
		out[i] = text
	}
	return out, nil
}

// rowNodeAttributes extracts the custom attributes of one node record: the
// property map in column, reduced by the node base keys and canonicalized
// by the codec. The base key set is fixed here rather than left to the
// caller, so a node decode cannot subtract the wrong set. This is the only
// attribute decode path, so every hydrated attribute goes through the same
// value domain the write path produces.
func rowNodeAttributes(row map[string]any, column, kind string) (models.Attributes, error) {
	return codec.AttributesFromRecord(rowMap(row, column), codec.NodeBaseKeys, kind)
}

// rowEdgeAttributes is the relationship counterpart of rowNodeAttributes.
func rowEdgeAttributes(row map[string]any, column, kind string) (models.Attributes, error) {
	return codec.AttributesFromRecord(rowMap(row, column), codec.EdgeBaseKeys, kind)
}

// rowVector decodes a stored embedding column into the model vector. An
// absent or null column is nil; every other shape goes through the codec,
// which rejects values that cannot be read back as a finite float32.
func rowVector(row map[string]any, key, kind string) ([]float32, error) {
	return codec.DecodeVector(row[key], fmt.Sprintf("%s record column %q", kind, key))
}

// rowTime parses a timestamp column stored as a Python-ISO string. An
// absent or null column yields the zero time. Timestamps travel as strings
// rather than native temporals, which keeps hydration and ordering
// byte-compatible with the FalkorDB path.
func rowTime(row map[string]any, key, kind string) (time.Time, error) {
	raw := row[key]
	if raw == nil {
		return time.Time{}, nil
	}
	text, ok := raw.(string)
	if !ok {
		return time.Time{}, rowShapeError(kind, key, raw, "a stored timestamp is an ISO datetime string, and this column is not a string")
	}
	parsed, err := utils.ParseFlexible(text)
	if err != nil {
		return time.Time{}, rowShapeError(kind, key, raw, fmt.Sprintf("the stored value %q is not a parseable ISO datetime", text))
	}
	return parsed, nil
}

// rowTimePtr parses an optional timestamp column: an absent or null column
// is nil.
func rowTimePtr(row map[string]any, key, kind string) (*time.Time, error) {
	if row[key] == nil {
		return nil, nil //nolint:nilnil // an absent or null column is the valid unset timestamp
	}
	parsed, err := rowTime(row, key, kind)
	if err != nil {
		return nil, err
	}
	return &parsed, nil
}

// rowShapeError reports a column whose stored shape cannot be decoded into
// the record the caller asked for.
func rowShapeError(kind, key string, value any, problem string) error {
	return grapherr.NewValidationError(opDecodeRecord, fmt.Sprintf(
		"cannot decode the %s record column %q (value %T): %s. The stored record does not match the expected shape; inspect the graph directly if this persists",
		kind, key, value, problem))
}

// emptyUUIDError rejects an empty identifier before dispatch: an empty UUID
// matches nothing, so it is a caller mistake that would otherwise read as
// an absent record.
func emptyUUIDError(op, role string) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"the %s UUID is empty: an empty UUID matches nothing and would turn a caller mistake into an empty read. Supply the real UUID for the typed identity and retry",
		role))
}

// notFoundNode reports an absent node located by its complete typed
// identity. It is a Query-kind failure with a not-found cause: the caller
// asked a well-formed question and the record is absent, which is not
// invalid input.
func notFoundNode(op string, key nodeKey) error {
	return &grapherr.Error{
		Kind: grapherr.KindQuery,
		Op:   op,
		Detail: fmt.Sprintf(
			"%s not found; it may have been deleted, or it may exist under another node kind or group partition, since the same UUID in another kind or partition is another node. Verify the identity and retry, or scan the partition to see what remains",
			key.describe()),
		Cause: grapherr.ErrNotFound,
	}
}

// notFoundRel reports an absent relationship located by its complete typed
// identity.
func notFoundRel(op string, key relKey) error {
	return &grapherr.Error{
		Kind: grapherr.KindQuery,
		Op:   op,
		Detail: fmt.Sprintf(
			"%s not found; it may have been deleted, or it may exist under another relationship type or group partition, since the same UUID in another type or partition is another relationship. Verify the identity and retry, or scan the partition to see what remains",
			key.describe()),
		Cause: grapherr.ErrNotFound,
	}
}

// groupsEmptyRel reports the empty result of a relationship group scan,
// which unlike a node group scan is a failure: the caller asked for every
// relationship of the named partitions and got none. It carries no
// not-found cause, so it stays distinct from an absent exact identity.
func groupsEmptyRel(op string, kind relKind, groupIDs []string) error {
	return &grapherr.Error{
		Kind: grapherr.KindQuery,
		Op:   op,
		Detail: fmt.Sprintf(
			"no %s relationships found for group partitions %v; the partitions may be empty, new or deleted, and this lookup treats an empty result as not-found. Read the nodes of the partition if you need a tolerant scan",
			kind, groupIDs),
	}
}
