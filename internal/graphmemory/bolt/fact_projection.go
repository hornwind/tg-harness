package bolt

import "slices"

// factProjectionLabel is the single label of a derived fact-projection node.
// It stays private to this package and never joins ReservedNodeLabels or
// nodeKinds: those govern every provider, and a provider without this
// projection keeps its baseline namespace untouched.
const factProjectionLabel = "GraphMemoryFact"

// factProjection is the fact-projection policy a dialect selects at
// construction. A provider that persists a searchable derived record of each
// canonical relationship reports active; every other provider reports the
// zero value and this package then behaves exactly as it did before the
// projection existed.
type factProjection struct {
	enabled bool
}

// active reports whether this policy persists projection records.
func (p factProjection) active() bool { return p.enabled }

// reservedLabels returns the complete reserved label set of this profile: the
// baseline domain kinds plus the projection label when the projection is
// active. The baseline exported enumeration is never extended, so callers that
// inspect it see the domain kinds of every provider.
func (p factProjection) reservedLabels() []string {
	labels := slices.Clone(ReservedNodeLabels)
	if !p.enabled {
		return labels
	}
	return append(labels, factProjectionLabel)
}

// projectionIdentity is the complete identity of one projection record: the
// canonical relationship identity it mirrors. A projection carries no identity
// of its own, so the group partition and the UUID are the whole key and the
// record kind is fixed.
func projectionIdentity(groupID, uuid string) relKey {
	return relKey{kind: relRelatesTo, groupID: groupID, uuid: uuid}
}

// factProjectionGuardKey is the guard key under which one projection is
// reached. It is deliberately the canonical edge key: the edge and its
// projection are one guarded unit, and a separate lock hierarchy over the same
// record would let a projection write race its edge write.
func factProjectionGuardKey(key relKey) string {
	return guardKey(string(relRelatesTo), key.groupID, key.uuid)
}
