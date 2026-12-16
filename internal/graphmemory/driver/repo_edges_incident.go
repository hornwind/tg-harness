package driver

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opEntityEdgeIncidentGet = "entity-edge-incident-get"

// qEntityEdgeIncidentByNodes matches fact edges by endpoint: a RELATES_TO
// edge between Entity nodes qualifies when either endpoint carries one of
// the given UUIDs, so one statement returns incident fact support in both
// orientations.
const qEntityEdgeIncidentByNodes = `MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE n.uuid IN $uuids OR m.uuid IN $uuids`

const qEntityEdgeIncidentByNodesShared = `MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE (n.uuid IN $uuids OR m.uuid IN $uuids)
AND n.group_id = $group_id AND m.group_id = $group_id AND e.group_id = $group_id`

// GetIncidentByNodeUUIDs returns the RELATES_TO edges touching any of the
// given entity node UUIDs in either orientation, view-scoped like every
// other EdgeRepo read. Absent UUIDs simply match nothing and an empty list
// dispatches nothing. The projection and row decoding are shared with
// GetEntityEdgeByUUIDs, so incident rows decode identically to direct
// reads.
func (r *EdgeRepo) GetIncidentByNodeUUIDs(ctx context.Context, nodeUUIDs []string) ([]models.EntityEdge, error) {
	if err := requireUUIDs(nodeUUIDs, kindEntityEdge); err != nil {
		return nil, err
	}
	if len(nodeUUIDs) == 0 {
		return nil, nil
	}
	params := map[string]any{"uuids": nodeUUIDs}
	query := nodeReadStatement(r.view, params, qEntityEdgeIncidentByNodes, qEntityEdgeIncidentByNodesShared, fmt.Sprintf("\nRETURN%s", qEntityEdgeReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opEntityEdgeIncidentGet, query, params)
	if err != nil {
		return nil, err
	}
	return entityEdgesFromRows(rows)
}
