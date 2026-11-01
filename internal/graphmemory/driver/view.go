package driver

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
