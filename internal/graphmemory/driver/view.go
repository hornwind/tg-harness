package driver

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// defaultGraphKey is the concrete FalkorDB graph key for the unset and "_"
// groups, named default_db by the pinned upstream driver constructor.
const defaultGraphKey = "default_db"

// unsetGroupID is the in-graph group_id property value used when the
// caller supplied no group.
const unsetGroupID = "_"

// GraphView is a borrowed handle identifying one graph key. It owns no
// connection, exposes no close, and performs no I/O: everything is shared
// with the root that created it.
type GraphView struct {
	root     *Root
	groupID  string // group_id property value: "_" when unset, else verbatim
	graphKey string // concrete FalkorDB graph key
}

func newView(root *Root, groupID *string) *GraphView {
	if groupID == nil || *groupID == unsetGroupID {
		return &GraphView{root: root, groupID: unsetGroupID, graphKey: defaultGraphKey}
	}
	return &GraphView{root: root, groupID: *groupID, graphKey: *groupID}
}

// GraphKey returns the concrete FalkorDB graph key for this view. The
// empty string is a real, usable key on the pinned server (verified by
// the capability gate); only an unset or "_" group maps to default_db.
func (v *GraphView) GraphKey() string { return v.graphKey }

// GroupID returns the in-graph group ID property value (may differ from
// the key: unset becomes "_" on the property while the key is default_db;
// an explicit empty string stays empty on both).
func (v *GraphView) GroupID() string { return v.groupID }

// sharedKey reports whether this view routes to the physical graph key that
// holds both the reserved "_" partition and the literal "default_db" group.
// Operations on that key must carry the view's logical group predicate; every
// other key holds exactly one logical group.
func (v *GraphView) sharedKey() bool { return v.graphKey == defaultGraphKey }

// validateRowGroupID rejects a write row whose stored group_id would land in a
// different logical partition of the shared default_db key. Dedicated keys
// hold exactly one logical group, so their rows keep the previous behavior.
func (v *GraphView) validateRowGroupID(op, kind, rowGroupID string) error {
	if !v.sharedKey() {
		return nil
	}
	stored := stripNUL(rowGroupID)
	if stored == v.groupID {
		return nil
	}
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"%s row group_id %q does not match the view group %q on shared graph key %q; pass rows carrying the view's group_id or write through that group's own view",
		kind, stored, v.groupID, v.graphKey,
	))
}

// sharedViewPartition returns the logical partition of a shared-key view when
// the view identifies its group. Search test doubles that only satisfy the
// minimal View interface keep their previous graph-key-only behavior.
func sharedViewPartition(view View) (string, bool) {
	if view == nil || view.GraphKey() != defaultGraphKey {
		return "", false
	}
	identified, ok := view.(interface{ GroupID() string })
	if !ok {
		return "", false
	}
	return identified.GroupID(), true
}
