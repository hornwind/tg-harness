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
