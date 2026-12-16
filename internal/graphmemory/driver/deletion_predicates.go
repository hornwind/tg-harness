package driver

import "context"

// deletionOps carries the moved record-kind-restricted destructive
// helpers: a hard delete may remove only the one record kind it names, so
// a UUID collision with another kind (a MENTIONS or community-membership
// edge sharing a fact edge's UUID, or an Entity or Community node sharing
// an episode's UUID) can never authorize deleting the wrong record.
type deletionOps struct{ pipelineOps }

// qDeleteRelatesToEdges hard-deletes fact edges by UUID with the match
// restricted to the RELATES_TO kind between Entity endpoints, mirroring
// the kind the typed edge repository reads. A MENTIONS or HAS_MEMBER edge
// carrying a colliding UUID is not matched and survives.
const qDeleteRelatesToEdges = `
MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE e.uuid IN $uuids
DELETE e`

const qDeleteRelatesToEdgesShared = `
MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE e.uuid IN $uuids AND e.group_id = $group_id
DELETE e`

// qDeleteEpisodicNode is the episode detach delete restricted to the
// Episodic label: the node and every incident edge go together, which
// kills the incident MENTIONS, NEXT_EPISODE and HAS_EPISODE edges without
// relinking, while an Entity or Community node carrying a colliding UUID
// is not matched and survives. The incident edge UUIDs return so callers
// can report acknowledged cleanup counts.
const qDeleteEpisodicNode = `
MATCH (n:Episodic {uuid: $uuid})
OPTIONAL MATCH (n)-[r]-()
WITH collect(r.uuid) AS edge_uuids, n
DETACH DELETE n
RETURN edge_uuids`

const qDeleteEpisodicNodeShared = `
MATCH (n:Episodic {uuid: $uuid, group_id: $group_id})
OPTIONAL MATCH (n)-[r]-()
WHERE r.group_id = $group_id
WITH collect(r.uuid) AS edge_uuids, n
DETACH DELETE n
RETURN edge_uuids`

// DeleteRelatesToEdges dispatches the kind-restricted fact-edge delete.
// An empty UUID list is a no-op without dispatch, matching an empty
// IN-list match.
func (d deletionOps) DeleteRelatesToEdges(ctx context.Context, uuids []string) error {
	if len(uuids) == 0 {
		return nil
	}
	query := qDeleteRelatesToEdges
	params := map[string]any{"uuids": uuids}
	if d.view.sharedKey() {
		query = qDeleteRelatesToEdgesShared
		params["group_id"] = d.view.GroupID()
	}
	_, err := d.execViewQuery(ctx, "delete-relates-to-edges", query, params)
	return err
}

// DeleteEpisodicNode dispatches the kind-restricted episode detach
// delete. The UUID comes from an Episodic-scoped read upstream; a blank
// UUID would simply match nothing.
func (d deletionOps) DeleteEpisodicNode(ctx context.Context, uuid string) error {
	query := qDeleteEpisodicNode
	params := map[string]any{"uuid": uuid}
	if d.view.sharedKey() {
		query = qDeleteEpisodicNodeShared
		params["group_id"] = d.view.GroupID()
	}
	_, err := d.execViewQuery(ctx, "delete-episodic-node", query, params)
	return err
}
