package bolt

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// opValidateScope names group-scope validation in errors.
const opValidateScope = "validate-group-scope"

// reservedPartition is the partition value of the unset and "_" group
// scopes. It is byte-identical to the group_id property the FalkorDB path
// stores for an unset group, so a per-partition fixture means the same
// thing on every backend.
const reservedPartition = "_"

// ResolvePartition maps one caller group scope to the partition value this
// package persists and filters on: nil and "_" share the reserved default
// partition, every other value keeps its own partition verbatim, the empty
// string included.
//
// The mapping performs no validation and must run before any entry-point
// validation, mirroring the view resolution order of the FalkorDB path: a
// malformed group ID maps verbatim here and is rejected by
// ValidateGroupScope, never by this function.
func ResolvePartition(groupID *string) string {
	if groupID == nil || *groupID == reservedPartition {
		return reservedPartition
	}
	return *groupID
}

// ValidateGroupScope applies the group-ID grammar to an explicit group
// scope. The empty string is accepted: it is a real partition, reachable
// only by a caller that names it explicitly, because a search entry
// normalizes both an empty group list and the singleton [""] to the
// no-filter scope.
func ValidateGroupScope(groupID string) error {
	if err := models.ValidateGroupID(groupID); err != nil {
		return grapherr.NewValidationErrorWithCause(opValidateScope, fmt.Sprintf(
			"group scope %q is not a usable partition: a partition is the reserved default %q, the empty string, or an identifier of ASCII letters, digits, hyphens and underscores. Correct the group ID and retry; no statement was dispatched",
			groupID, reservedPartition), err)
	}
	return nil
}

// SearchPartition is the resolved partition scope of one searcher binding:
// the group_id value every statement of that binding carries. A zero value
// is never produced by ResolveSearchPartitions; PartitionPredicate maps it
// onto the reserved default partition, so the empty partition can never
// become a predicate value.
type SearchPartition struct {
	GroupID string
}

// ResolveSearchPartitions maps a normalized group-ID list onto partition
// bindings, mirroring the incumbent graph routing.
//
// An empty list - and, defensively, the singleton list holding the empty
// string, which the caller-side normalization already removes - resolves
// to the single reserved default partition: the no-filter scope executes
// once, and its statements carry that partition's predicate because the
// isolation is logical here, not physical. Explicit groups keep their own
// identifiers in caller order, one binding each.
//
// The empty string is never returned as a partition value. Data stored
// under it is unreachable from search, so a list that names it contributes
// no execution at all; a list left with nothing after dropping it falls
// back to the reserved default partition, exactly as the no-filter scope
// does. Groups are validated before any binding exists.
func ResolveSearchPartitions(groupIDs []string) ([]SearchPartition, error) {
	named := make([]string, 0, len(groupIDs))
	for _, groupID := range groupIDs {
		if groupID == "" {
			continue
		}
		if err := ValidateGroupScope(groupID); err != nil {
			return nil, err
		}
		named = append(named, groupID)
	}
	if len(named) == 0 {
		return []SearchPartition{{GroupID: reservedPartition}}, nil
	}
	partitions := make([]SearchPartition, len(named))
	for i, groupID := range named {
		partitions[i] = SearchPartition{GroupID: ResolvePartition(&groupID)}
	}
	return partitions, nil
}

// PartitionPredicate renders the partition condition of one binding and
// binds its value. One partition per statement: routing fans groups out
// upstream, so a ranked statement never carries a multi-partition
// predicate.
func PartitionPredicate(params map[string]any, partition SearchPartition, bound string) string {
	bindPartition(params, partition)
	return fmt.Sprintf("%s.group_id = $group_id", bound)
}

// bindPartition binds the binding's partition value, for the statements
// that carry it inside a pattern instead of in a predicate. The reserved
// partition stands in for a zero value: the empty-string partition is
// therefore unrepresentable as a parameter value, and its data stays
// unreachable from search.
func bindPartition(params map[string]any, partition SearchPartition) {
	resolved := partition.GroupID
	if resolved == "" {
		resolved = reservedPartition
	}
	params["group_id"] = resolved
}
