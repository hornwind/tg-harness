package driver

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sort"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opGraphQuery = "graph-query"

// statementExecutor dispatches one Cypher statement to one graph key and
// returns the resulting records as rows of column-name to value. It is the
// single dispatch seam of the typed repositories: the production executor
// holds shutdown admission and dispatches through the lazily built client,
// while unit tests substitute recording fakes to observe statements without
// a server. Readiness gating happens in execStatement BEFORE the executor
// runs, so every dispatching call provably crosses the gate first.
type statementExecutor interface {
	Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error)
}

// clientExecutor is the production statementExecutor. Each Execute call
// registers with the shutdown drain, resolves the low-level client through
// the control path and runs one query; failures are classified structurally
// (network errors become Transport kind, everything else Query kind).
type clientExecutor struct {
	root *Root
}

func (e clientExecutor) Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	return e.root.Execute(ctx, key, query, params)
}

// Execute dispatches one raw Cypher statement to one graph key through the
// root's shared client, registered with the shutdown drain. It performs no
// readiness gating: callers gate through their GraphView (EnsureReady)
// exactly as the typed repositories and the search layer do, and parameters
// must already be in the pinned client's safe shapes (ToParams). This is
// the raw dispatch seam for composition layers above the typed
// repositories, such as the search executor adapter. The caller's context
// is checked before the connect and query boundaries: a canceled or
// deadlined caller is rejected before the command is dispatched, while
// already-dispatched work runs to completion under the drain.
func (r *Root) Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	release, err := r.beginAdmission(opGraphQuery)
	if err != nil {
		return nil, err
	}
	defer release()
	if err := checkDispatchContext(ctx, opGraphQuery); err != nil {
		return nil, err
	}
	client, err := r.control(ctx)
	if err != nil {
		return nil, err
	}
	// control may block on the first dial, so the boundary is checked again
	// before the query leaves the package.
	if err := checkDispatchContext(ctx, opGraphQuery); err != nil {
		return nil, err
	}
	result, err := client.SelectGraph(key).Query(query, params, r.queryOptions())
	if err != nil {
		return nil, dispatchError(opGraphQuery, fmt.Sprintf("querying graph key %q", key), err)
	}
	return queryRows(result)
}

// queryOptions carries the configured per-query timeout to the pinned
// client, which emits the server-side timeout argument only for nonnil
// options. This is the single duration-to-milliseconds conversion site:
// construction rejects sub-millisecond values, so the division below
// truncates only the sub-millisecond remainder of a bound of at least one
// millisecond and can never round the bound away to a disabling zero.
func (r *Root) queryOptions() *falkordb.QueryOptions {
	return falkordb.NewQueryOptions().SetTimeout(int(r.cfg.QueryTimeout / time.Millisecond))
}

// queryRows drains the pinned result set into plain rows. The client has no
// per-call context, so this loop cannot be interrupted mid-result; callers
// observe cancellation between statements.
func queryRows(result *falkordb.QueryResult) ([]map[string]any, error) {
	var rows []map[string]any
	for result.Next() {
		record := result.Record()
		keys := record.Keys()
		values := record.Values()
		row := make(map[string]any, len(keys))
		for i, key := range keys {
			row[key] = values[i]
		}
		rows = append(rows, row)
	}
	return rows, nil
}

// execStatement runs one statement for a view: the caller's context is
// checked, the view's original group ID is validated at this shared seam of
// every typed repository (views only route, so a directly constructed view
// with an invalid group must reach neither the initializer nor a query),
// the view's graph key passes the readiness gate, and only then is the
// statement handed to the executor. op names the operation in errors.
func execStatement(ctx context.Context, v *GraphView, exec statementExecutor, op, query string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(op, err)
	}
	if err := models.ValidateGroupID(v.GroupID()); err != nil {
		return nil, grapherr.NewValidationErrorWithCause(op, fmt.Sprintf(
			"group ID rejected before dispatch through graph key %q", v.GraphKey()), err)
	}
	if err := v.EnsureReady(ctx); err != nil {
		return nil, err
	}
	rows, err := exec.Execute(ctx, v.GraphKey(), query, params)
	if err != nil {
		return nil, err
	}
	return rows, nil
}

// clientParams converts a statement's parameter map into the exact shapes
// the pinned client serializes. Rows nested inside UNWIND parameters are
// walked recursively: the NullValue sentinel becomes Go nil (the null
// parameter the server turns into property removal), every map key is
// checked against the identifier grammar (the client renders keys unquoted
// in its CYPHER prefix, so a key is interpolated query text) and every leaf
// value is enforced through ToParam so unsupported shapes are rejected
// before any bytes are built, with the key path naming the offender.
func clientParams(in map[string]any) (map[string]any, error) {
	out := make(map[string]any, len(in))
	for _, key := range slices.Sorted(maps.Keys(in)) {
		if err := models.ValidateAttributeKey(key); err != nil {
			return nil, err
		}
		converted, err := clientValue(in[key], key)
		if err != nil {
			return nil, err
		}
		out[key] = converted
	}
	return out, nil
}

func clientValue(value any, path string) (any, error) {
	switch typed := value.(type) {
	case NullValue:
		return nil, nil //nolint:nilnil // nil is the valid null removal parameter
	case map[string]any:
		out := make(map[string]any, len(typed))
		for _, key := range slices.Sorted(maps.Keys(typed)) {
			if err := models.ValidateAttributeKey(key); err != nil {
				return nil, err
			}
			converted, err := clientValue(typed[key], fmt.Sprintf("%s.%s", path, key))
			if err != nil {
				return nil, err
			}
			out[key] = converted
		}
		return out, nil
	case []any:
		out := make([]any, len(typed))
		for i, element := range typed {
			converted, err := clientValue(element, fmt.Sprintf("%s[%d]", path, i))
			if err != nil {
				return nil, err
			}
			out[i] = converted
		}
		return out, nil
	default:
		return ToParam(value, path)
	}
}

// stringListParam renders an optional string-list property: a nil slice
// writes null, removing the property (the pinned None behavior), while a
// present slice rides as the client-native []string, empty included.
func stringListParam(values []string) any {
	if values == nil {
		return NullValue{}
	}
	return values
}

// mergeAdditive merges incoming attributes into the existing stored set per
// the additive overlay rule: keys the incoming set does not carry keep
// their stored values, keys colliding with base field names are dropped (an
// attribute can never shadow a base field), an explicit nil removes the
// stored property (the one removal channel), previously absent keys are
// added, a repeated scalar key takes the incoming value (overlay, so a
// single save can update it), and scalar arrays are unioned by element kind
// (stored order first, then unseen incoming elements). Arrays whose element
// kinds disagree across old and new are rejected rather than silently
// coerced.
func mergeAdditive(existing, incoming models.Attributes, baseKeys []string, kind string) (models.Attributes, error) {
	merged := make(models.Attributes, len(existing)+len(incoming))
	for key, value := range existing {
		if value != nil {
			merged[key] = value
		}
	}
	for _, key := range slices.Sorted(maps.Keys(incoming)) {
		if slices.Contains(baseKeys, key) {
			continue
		}
		value := incoming[key]
		if value == nil {
			delete(merged, key)
			continue
		}
		previous, present := merged[key]
		if !present {
			merged[key] = value
			continue
		}
		combined, bothArrays, err := unionArrays(previous, value)
		if err != nil {
			return nil, grapherr.NewValidationError("merge-attributes", fmt.Sprintf(
				"cannot merge attribute %q of the %s: the stored value (%T) and the new value (%T) do not agree on one scalar array element type; convert both sides to the same type and retry, nothing was written",
				key, kind, previous, value,
			))
		}
		if bothArrays {
			merged[key] = combined
			continue
		}
		// Overlay: a repeated non-array value takes the incoming value, so
		// one save can update it; dropping the key from the incoming set (or
		// an explicit nil) is what preserves or removes the stored value.
		merged[key] = value
	}
	return merged, nil
}

// arrayElementKind names the scalar kind of an attribute array's elements.
type arrayElementKind uint8

const (
	kindEmptyArray arrayElementKind = iota
	kindStringArray
	kindIntArray
	kindFloatArray
	kindBoolArray
)

// arrayShape decomposes one attribute array into its elements and element
// kind. Typed slices carry their kind directly; the []any shape a decoded
// record produces derives its kind from the first element and reports
// kindEmptyArray when there is none.
func arrayShape(value any) (elements []any, kind arrayElementKind, isArray bool) {
	switch typed := value.(type) {
	case []string:
		return widen(typed), kindStringArray, true
	case []int64:
		return widen(typed), kindIntArray, true
	case []float64:
		return widen(typed), kindFloatArray, true
	case []bool:
		return widen(typed), kindBoolArray, true
	case []any:
		return typed, elementKindOf(typed), true
	default:
		return nil, 0, false
	}
}

func widen[T any](values []T) []any {
	out := make([]any, len(values))
	for i, value := range values {
		out[i] = value
	}
	return out
}

func elementKindOf(elements []any) arrayElementKind {
	for _, element := range elements {
		switch element.(type) {
		case string:
			return kindStringArray
		case int64:
			return kindIntArray
		case float64:
			return kindFloatArray
		case bool:
			return kindBoolArray
		}
	}
	return kindEmptyArray
}

// unionArrays merges two array-valued attributes. Element kinds must agree
// (an empty array agrees with anything); the union keeps stored order first
// and appends unseen incoming elements. The result takes the typed slice
// shape when either side is typed, so descriptor-pinned types survive the
// merge, and stays []any when both sides decoded that way.
func unionArrays(stored, incoming any) (combined any, bothArrays bool, err error) {
	storedElements, storedKind, storedIsArray := arrayShape(stored)
	incomingElements, incomingKind, incomingIsArray := arrayShape(incoming)
	if !storedIsArray || !incomingIsArray {
		return nil, false, nil
	}
	kind := storedKind
	if kind == kindEmptyArray {
		kind = incomingKind
	}
	if incomingKind != kindEmptyArray && storedKind != kindEmptyArray && incomingKind != storedKind {
		return nil, true, fmt.Errorf("element kinds disagree")
	}
	unioned := unionElements(storedElements, incomingElements)
	switch kind {
	case kindStringArray:
		if _, typed := incoming.([]string); typed {
			return toStrings(unioned), true, nil
		}
		if _, typed := stored.([]string); typed {
			return toStrings(unioned), true, nil
		}
	case kindIntArray:
		if _, typed := incoming.([]int64); typed {
			return toInt64s(unioned), true, nil
		}
		if _, typed := stored.([]int64); typed {
			return toInt64s(unioned), true, nil
		}
	case kindFloatArray:
		if _, typed := incoming.([]float64); typed {
			return toFloat64s(unioned), true, nil
		}
		if _, typed := stored.([]float64); typed {
			return toFloat64s(unioned), true, nil
		}
	case kindBoolArray:
		if _, typed := incoming.([]bool); typed {
			return toBools(unioned), true, nil
		}
		if _, typed := stored.([]bool); typed {
			return toBools(unioned), true, nil
		}
	}
	return unioned, true, nil
}

// unionElements appends the incoming elements a stored element list does
// not already carry, comparing by Go equality.
func unionElements(stored, incoming []any) []any {
	out := slices.Clone(stored)
outer:
	for _, element := range incoming {
		for _, existing := range out {
			if existing == element {
				continue outer
			}
		}
		out = append(out, element)
	}
	return out
}

func toStrings(values []any) []string {
	out := make([]string, len(values))
	for i, value := range values {
		out[i] = value.(string)
	}
	return out
}

func toInt64s(values []any) []int64 {
	out := make([]int64, len(values))
	for i, value := range values {
		out[i] = value.(int64)
	}
	return out
}

func toFloat64s(values []any) []float64 {
	out := make([]float64, len(values))
	for i, value := range values {
		out[i] = value.(float64)
	}
	return out
}

func toBools(values []any) []bool {
	out := make([]bool, len(values))
	for i, value := range values {
		out[i] = value.(bool)
	}
	return out
}

// sortUUIDsDesc sorts items by UUID descending with plain byte-wise string
// comparison, the upstream sort semantics: no numeric interpretation, so
// UUID "9" sorts before "10". The sort is stable so equal UUIDs keep their
// group-merge order.
func sortUUIDsDesc[T any](items []T, uuid func(T) string) {
	sort.SliceStable(items, func(i, j int) bool {
		return uuid(items[i]) > uuid(items[j])
	})
}

// applyLimit truncates items to limit when limit is zero or positive. A
// negative limit means no limit, the Go spelling of the upstream optional
// limit; limit zero is a real zero-row request.
func applyLimit[T any](items []T, limit int) []T {
	if limit < 0 || len(items) <= limit {
		return items
	}
	return items[:limit]
}

// groupView resolves one group ID to its graph view. The mapping matches
// View: the unset and underscore groups share the default graph key, every
// other group ID (including the empty string) is its own key.
func groupView(root *Root, groupID string) *GraphView {
	return newView(root, &groupID)
}

// validateGroupIDs validates every supplied group ID before any graph-key
// resolution, the boundary rule every dispatching public operation follows.
func validateGroupIDs(groupIDs []string) error {
	for _, groupID := range groupIDs {
		if err := models.ValidateGroupID(groupID); err != nil {
			return err
		}
	}
	return nil
}

// requireUUIDs validates a UUID list: the list may be empty (callers decide
// what an empty list means) but every present UUID must be non-empty, since
// an empty UUID matches nothing and hides the caller's mistake.
func requireUUIDs(uuids []string, what string) error {
	for i, uuid := range uuids {
		if uuid == "" {
			return grapherr.NewValidationError("validate-uuids", fmt.Sprintf(
				"UUID list for %s contains an empty string at index %d; supply the real UUIDs or pass an empty list, an empty element matches nothing",
				what, i,
			))
		}
	}
	return nil
}

// ErrNotFound marks a lookup that matched no record. It is wrapped as the
// cause of the returned error so callers can distinguish an absent record
// from a failed lookup with errors.Is, without parsing the detail text.
var ErrNotFound = errors.New("record not found")

// notFoundError is the missing-record error of every get-by-UUID variant and
// the raising get-by-group-IDs edge variants: Query kind (the caller asked a
// well-formed question and the record is absent), actionable, never
// validation.
func notFoundError(op, what, id string) error {
	return &grapherr.Error{
		Kind: grapherr.KindQuery,
		Op:   op,
		Detail: fmt.Sprintf(
			"%s %s not found; it may have been deleted. Verify the identifier and retry, or list by group ID to see what remains",
			what, id,
		),
		Cause: ErrNotFound,
	}
}

// IsNotFound reports whether err marks a lookup that found no record,
// including through grapherr wrapping.
func IsNotFound(err error) bool { return errors.Is(err, ErrNotFound) }

// groupsEmptyError mirrors the upstream not-found raise on the edge
// get-by-group-IDs variants, which unlike the node variants treat an empty
// result as an error.
func groupsEmptyError(op string, groupIDs []string) error {
	return &grapherr.Error{
		Kind: grapherr.KindQuery,
		Op:   op,
		Detail: fmt.Sprintf(
			"no edges found for group IDs %v; the groups may be empty, new or deleted. This edge lookup treats an empty result as not-found; query the nodes of the group if you need a tolerant read",
			groupIDs,
		),
	}
}
