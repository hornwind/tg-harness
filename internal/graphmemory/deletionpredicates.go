package graphmemory

import (
	"context"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
)

// deletionPredicates names the record-kind-restricted destructive
// helpers: a hard delete may remove only the one record kind it names, so
// a UUID collision with another kind (a MENTIONS or community-membership
// edge sharing a fact edge's UUID, or an Entity or Community node sharing
// an episode's UUID) can never authorize deleting the wrong record. The
// production implementation dispatches fixed parameterized statements
// through the root driver; tests substitute one fake implementing this
// and the queries seam together.
type deletionPredicates interface {
	deleteRelatesToEdges(ctx context.Context, view *driver.GraphView, uuids []string) error
	deleteEpisodicNode(ctx context.Context, view *driver.GraphView, uuid string) error
}

// deletionPredicates resolves the record-kind deletion seam: a queries
// seam that also carries the predicate operations wins (the scripted
// tests install one combined fake), otherwise the root-backed production
// implementation serves the call.
func (g *GraphMemory) deletionPredicates() deletionPredicates {
	if predicates, ok := g.queries.(deletionPredicates); ok {
		return predicates
	}
	return rootEpisodeHelpers{rootQueries{root: g.root}}
}

// qDeleteRelatesToEdges hard-deletes fact edges by UUID with the match
// restricted to the RELATES_TO kind between Entity endpoints, mirroring
// the kind the typed edge repository reads. A MENTIONS or HAS_MEMBER edge
// carrying a colliding UUID is not matched and survives.
const qDeleteRelatesToEdges = `
MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE e.uuid IN $uuids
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

// deleteRelatesToEdges dispatches the kind-restricted fact-edge delete.
// An empty UUID list is a no-op without dispatch, matching an empty
// IN-list match.
func (h rootEpisodeHelpers) deleteRelatesToEdges(ctx context.Context, view *driver.GraphView, uuids []string) error {
	if len(uuids) == 0 {
		return nil
	}
	_, err := h.execViewQuery(ctx, view, "delete-relates-to-edges", qDeleteRelatesToEdges, map[string]any{
		"uuids": uuids,
	})
	return err
}

// deleteEpisodicNode dispatches the kind-restricted episode detach
// delete. The UUID comes from an Episodic-scoped read upstream; a blank
// UUID would simply match nothing.
func (h rootEpisodeHelpers) deleteEpisodicNode(ctx context.Context, view *driver.GraphView, uuid string) error {
	_, err := h.execViewQuery(ctx, view, "delete-episodic-node", qDeleteEpisodicNode, map[string]any{
		"uuid": uuid,
	})
	return err
}
