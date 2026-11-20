package bolt

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// opStageEndpoints names in-batch endpoint-pair staging in errors.
const opStageEndpoints = "validate-batch-endpoints"

// nodeKind is the reserved node label of one node kind. It is the first
// component of node identity: the same UUID under another kind is another
// node.
type nodeKind string

const (
	kindEntityNode    nodeKind = "Entity"
	kindEpisodicNode  nodeKind = "Episodic"
	kindCommunityNode nodeKind = "Community"
	kindSagaNode      nodeKind = "Saga"
)

// relKind is the reserved relationship type of one relationship kind and
// the first component of relationship identity.
type relKind string

const (
	relRelatesTo   relKind = "RELATES_TO"
	relMentions    relKind = "MENTIONS"
	relHasMember   relKind = "HAS_MEMBER"
	relHasEpisode  relKind = "HAS_EPISODE"
	relNextEpisode relKind = "NEXT_EPISODE"
)

// relEndpoints is the fixed endpoint shape of one relationship kind.
type relEndpoints struct {
	source nodeKind
	target nodeKind
}

// endpointKindsByRel is the complete endpoint table. Endpoint requests
// carry no node kind of their own: it is implied here, which is what makes
// an endpoint request unambiguous. A kind outside the table has no
// endpoints and is never dispatched, so the table doubles as the validity
// check.
var endpointKindsByRel = map[relKind]relEndpoints{
	relRelatesTo:   {source: kindEntityNode, target: kindEntityNode},
	relMentions:    {source: kindEpisodicNode, target: kindEntityNode},
	relHasMember:   {source: kindCommunityNode, target: kindEntityNode},
	relHasEpisode:  {source: kindSagaNode, target: kindEpisodicNode},
	relNextEpisode: {source: kindEpisodicNode, target: kindEpisodicNode},
}

// endpointKinds returns the source and target node kinds a relationship
// kind connects. An unknown kind yields empty kinds, which no node identity
// matches, so a caller forwarding it rejects instead of writing.
func endpointKinds(rel relKind) (source, target nodeKind) {
	pair, ok := endpointKindsByRel[rel]
	if !ok {
		return "", ""
	}
	return pair.source, pair.target
}

// nodeKey is the complete identity of one node: kind, group partition and
// UUID. A UUID alone is never a lookup, merge or delete key, so no helper
// in this package accepts one for a typed lookup: every key carries all
// three components, and guard keys are composed from the same parts in the
// same order.
type nodeKey struct {
	kind    nodeKind
	groupID string
	uuid    string
}

// relKey is the complete identity of one relationship: type, group
// partition and UUID.
type relKey struct {
	kind    relKind
	groupID string
	uuid    string
}

// endpointPair is the immutable endpoint pair of one relationship
// identity. The pair is compared against stored state and against the other
// rows of one batch before the first semantic write, because a relationship
// identity may never move endpoints.
type endpointPair struct {
	sourceUUID string
	targetUUID string
}

// describe renders a node identity for error messages. The partition stays
// visible: the same UUID in another group is another node, and a message
// that hid the group would hide exactly that.
func (k nodeKey) describe() string {
	return fmt.Sprintf("%s node %s in group partition %q", k.kind, k.uuid, k.groupID)
}

// describe renders a relationship identity for error messages.
func (k relKey) describe() string {
	return fmt.Sprintf("%s relationship %s in group partition %q", k.kind, k.uuid, k.groupID)
}

// stageRelEndpoints folds one batch row's endpoint pair into the staged
// map. The first row of an identity stages its pair; a later row carrying
// the same pair is accepted, because that row merges through attribute
// staging; a later row carrying a different pair rejects the batch before
// any dispatch, naming both pairs.
func stageRelEndpoints(staged map[relKey]endpointPair, key relKey, pair endpointPair) error {
	previous, present := staged[key]
	if !present {
		staged[key] = pair
		return nil
	}
	if previous == pair {
		return nil
	}
	return grapherr.NewValidationError(opStageEndpoints, fmt.Sprintf(
		"batch rejected before any write: %s appears twice with different endpoint pairs, source %s to target %s and source %s to target %s. A relationship identity cannot move endpoints: split the rows or correct the endpoint UUIDs, then retry",
		key.describe(), previous.sourceUUID, previous.targetUUID, pair.sourceUUID, pair.targetUUID))
}
