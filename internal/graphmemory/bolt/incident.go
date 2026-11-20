package bolt

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// opGetIncidentEdges names the either-orientation endpoint lookup in errors.
const opGetIncidentEdges = "get-incident-entity-edges"

// qEntityEdgeIncidentByNodes matches fact edges by endpoint: a RELATES_TO edge
// between Entity nodes qualifies when either endpoint carries one of the given
// UUIDs, so one statement returns incident fact support in both orientations.
// The partition predicate sits on the relationship, which is the element whose
// identity selects the population.
const qEntityEdgeIncidentByNodes = `
MATCH (n:Entity)-[e:RELATES_TO {group_id: $group_id}]->(m:Entity)
WHERE n.uuid IN $uuids OR m.uuid IN $uuids`

// GetIncidentEntityEdges returns the RELATES_TO edges of one group partition
// touching any of the given entity node UUIDs in either orientation. Absent
// UUIDs match nothing, and an empty list dispatches nothing and returns no
// edges. The projection and row decoding are shared with the direct reads, so
// incident rows decode identically to them.
func (s *Store) GetIncidentEntityEdges(ctx context.Context, groupID string, nodeUUIDs []string) ([]models.EntityEdge, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetIncidentEdges, err)
	}
	if err := validateUUIDs(opGetIncidentEdges, recordEntityEdge, nodeUUIDs); err != nil {
		return nil, err
	}
	if len(nodeUUIDs) == 0 {
		return nil, nil
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opGetIncidentEdges, fmt.Sprintf("%s\nRETURN%s", qEntityEdgeIncidentByNodes, qEntityEdgeReturn),
		map[string]any{"group_id": groupID, "uuids": nodeUUIDs})
	if err != nil {
		return nil, err
	}
	return entityEdgesFromRows(rows)
}
