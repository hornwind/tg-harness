// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package driver

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Operation names of the moved community machinery lookups; the strings
// match the operation names the moved code has always reported.
const (
	opCommunityGroupEntities = "community-group-entities"
	opCommunityNeighbors     = "community-neighbors"
	opCommunityRemove        = "community-remove"
	opMembershipLookup       = "community-membership-lookup"
	opNeighborLookup         = "community-neighbor-lookup"
	opCommunityEdgeMatch     = "community-edge-match"
)

// neighborCount is one entry of the label-propagation projection the
// adapter returns: a neighbor entity and the number of RELATES_TO edges
// connecting it (community_operations.py Neighbor). The composition layer
// converts it to the consumer's projection type.
type neighborCount struct {
	NodeUUID  string
	EdgeCount int
}

// communityQueryOps carries the moved community machinery lookups: the
// group's entity list, the per-node neighbor projection, the
// remove-before-rebuild delete, the existing-membership lookup, the
// neighbor-communities lookup and the two community-edge endpoint
// matches. Every statement is fixed text with bound parameters dispatched
// through the shared view-gated path.
type communityQueryOps struct{ pipelineOps }

// qCommunityGroupEntities lists the group's entities for the projection
// (community_operations.py:57).
const qCommunityGroupEntities = `
MATCH (n:Entity)
WHERE n.group_id IN $group_ids
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`

// qCommunityNeighbors is the pinned per-node projection query, one call
// per node with the neighbor edge counts (community_operations.py:59-80).
const qCommunityNeighbors = `
MATCH (n:Entity {group_id: $group_id, uuid: $uuid})-[e:RELATES_TO]-(m: Entity {group_id: $group_id})
WITH count(e) AS count, m.uuid AS uuid
RETURN
uuid,
count`

const qCommunityNeighborsShared = `
MATCH (n:Entity {group_id: $group_id, uuid: $uuid})-[e:RELATES_TO]-(m: Entity {group_id: $group_id})
WHERE e.group_id = $group_id
WITH count(e) AS count, m.uuid AS uuid
RETURN
uuid,
count`

// qCommunityRemove is the pinned scoped delete run before every rebuild
// (community_operations.py:313-321, called from graphiti.py:1878).
const qCommunityRemove = `
MATCH (c:Community)
WHERE c.group_id IN $group_ids
DETACH DELETE c`

// qMembershipCommunity finds the community already containing the entity
// (community_operations.py:343-350).
const qMembershipCommunity = `
MATCH (c:Community)-[:HAS_MEMBER]->(n:Entity {uuid: $entity_uuid})
RETURN
c.uuid AS uuid,
c.name AS name,
c.group_id AS group_id,
c.created_at AS created_at,
c.name_embedding AS name_embedding,
c.summary AS summary`

const qMembershipCommunityShared = `
MATCH (c:Community)-[r:HAS_MEMBER]->(n:Entity {uuid: $entity_uuid})
WHERE c.group_id = $group_id AND n.group_id = $group_id AND r.group_id = $group_id
RETURN
c.uuid AS uuid,
c.name AS name,
c.group_id AS group_id,
c.created_at AS created_at,
c.name_embedding AS name_embedding,
c.summary AS summary`

// qNeighborCommunities finds the communities of the entities connected to
// the entity (community_operations.py:356-370). The returned columns are
// the pinned community-node return.
const qNeighborCommunities = `
MATCH (c:Community)-[:HAS_MEMBER]->(m:Entity)-[:RELATES_TO]-(n:Entity {uuid: $entity_uuid})
RETURN
c.uuid AS uuid,
c.name AS name,
c.group_id AS group_id,
c.created_at AS created_at,
c.name_embedding AS name_embedding,
c.summary AS summary`

const qNeighborCommunitiesShared = `
MATCH (c:Community)-[hm:HAS_MEMBER]->(m:Entity)-[r:RELATES_TO]-(n:Entity {uuid: $entity_uuid})
WHERE c.group_id = $group_id AND m.group_id = $group_id AND n.group_id = $group_id
AND hm.group_id = $group_id AND r.group_id = $group_id
RETURN
c.uuid AS uuid,
c.name AS name,
c.group_id AS group_id,
c.created_at AS created_at,
c.name_embedding AS name_embedding,
c.summary AS summary`

// qCommunityEndpointsLabeled resolves both endpoints with explicit
// labels: the community on the source side and the entity on the target
// side.
const qCommunityEndpointsLabeled = `
MATCH (community:Community {uuid: $community_uuid})
MATCH (node:Entity {uuid: $entity_uuid})
RETURN community.uuid AS community_uuid, node.uuid AS entity_uuid`

const qCommunityEndpointsLabeledShared = `
MATCH (community:Community {uuid: $community_uuid, group_id: $group_id})
MATCH (node:Entity {uuid: $entity_uuid, group_id: $group_id})
RETURN community.uuid AS community_uuid, node.uuid AS entity_uuid`

// qCommunityEndpointsUnlabeled is the pinned FalkorDB save-query match
// shape, whose target side carries no label constraint because the server
// lacks label-union syntax (edge_db_queries.py:252-259). It is the
// approved fallback, not a port target: the primary query above is the
// registered Go construction.
const qCommunityEndpointsUnlabeled = `
MATCH (community:Community {uuid: $community_uuid})
MATCH (node {uuid: $entity_uuid})
RETURN community.uuid AS community_uuid, node.uuid AS entity_uuid`

const qCommunityEndpointsUnlabeledShared = `
MATCH (community:Community {uuid: $community_uuid, group_id: $group_id})
MATCH (node {uuid: $entity_uuid, group_id: $group_id})
RETURN community.uuid AS community_uuid, node.uuid AS entity_uuid`

// GroupEntities lists the bound scope's entities for the projection.
func (c communityQueryOps) GroupEntities(ctx context.Context) ([]models.EntityNode, error) {
	rows, err := c.execViewQuery(ctx, opCommunityGroupEntities, qCommunityGroupEntities, map[string]any{
		"group_ids": []string{c.view.GroupID()},
	})
	if err != nil {
		return nil, err
	}
	nodes, err := pipelineEntityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(opCommunityGroupEntities, err)
	}
	return nodes, nil
}

// NeighborsWithCounts returns one projection entry per neighbor entity of
// one node, with the count of RELATES_TO edges connecting them.
func (c communityQueryOps) NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]neighborCount, error) {
	query := qCommunityNeighbors
	if c.view.sharedKey() {
		query = qCommunityNeighborsShared
	}
	rows, err := c.execViewQuery(ctx, opCommunityNeighbors, query, map[string]any{
		"group_id": c.view.GroupID(),
		"uuid":     nodeUUID,
	})
	if err != nil {
		return nil, err
	}
	neighbors := make([]neighborCount, 0, len(rows))
	for i, row := range rows {
		count, err := pipelineRowInt(row, "count")
		if err != nil {
			return nil, grapherr.QueryError(opCommunityNeighbors, fmt.Errorf("row %d: %s", i, err.Error()))
		}
		neighbors = append(neighbors, neighborCount{
			NodeUUID:  rowStringDefault(row, "uuid"),
			EdgeCount: count,
		})
	}
	return neighbors, nil
}

// RemoveGroups deletes the bound scope's communities with their incident
// edges, the remove-before-rebuild delete.
func (c communityQueryOps) RemoveGroups(ctx context.Context) error {
	_, err := c.execViewQuery(ctx, opCommunityRemove, qCommunityRemove, map[string]any{
		"group_ids": []string{c.view.GroupID()},
	})
	return err
}

// MembershipCommunity returns the community already containing one
// entity, found=false when no membership exists.
func (c communityQueryOps) MembershipCommunity(ctx context.Context, entityUUID string) (models.CommunityNode, bool, error) {
	query := qMembershipCommunity
	params := map[string]any{"entity_uuid": entityUUID}
	if c.view.sharedKey() {
		query = qMembershipCommunityShared
		params["group_id"] = c.view.GroupID()
	}
	rows, err := c.execViewQuery(ctx, opMembershipLookup, query, params)
	if err != nil {
		return models.CommunityNode{}, false, err
	}
	return pipelineFirstCommunityRow(opMembershipLookup, rows)
}

// NeighborCommunities returns the communities of the entities connected
// to one entity.
func (c communityQueryOps) NeighborCommunities(ctx context.Context, entityUUID string) ([]models.CommunityNode, error) {
	query := qNeighborCommunities
	params := map[string]any{"entity_uuid": entityUUID}
	if c.view.sharedKey() {
		query = qNeighborCommunitiesShared
		params["group_id"] = c.view.GroupID()
	}
	rows, err := c.execViewQuery(ctx, opNeighborLookup, query, params)
	if err != nil {
		return nil, err
	}
	communities, err := pipelineCommunityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(opNeighborLookup, err)
	}
	return communities, nil
}

// CommunityEndpointsLabeled reports whether the community-entity pair
// resolves with both endpoint labels explicit.
func (c communityQueryOps) CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	query := qCommunityEndpointsLabeled
	params := map[string]any{
		"community_uuid": communityUUID,
		"entity_uuid":    entityUUID,
	}
	if c.view.sharedKey() {
		query = qCommunityEndpointsLabeledShared
		params["group_id"] = c.view.GroupID()
	}
	rows, err := c.execViewQuery(ctx, opCommunityEdgeMatch, query, params)
	if err != nil {
		return false, err
	}
	return len(rows) > 0, nil
}

// CommunityEndpointsUnlabeled reports whether the pair resolves through
// the pinned fallback query whose target side carries no label.
func (c communityQueryOps) CommunityEndpointsUnlabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	query := qCommunityEndpointsUnlabeled
	params := map[string]any{
		"community_uuid": communityUUID,
		"entity_uuid":    entityUUID,
	}
	if c.view.sharedKey() {
		query = qCommunityEndpointsUnlabeledShared
		params["group_id"] = c.view.GroupID()
	}
	rows, err := c.execViewQuery(ctx, opCommunityEdgeMatch, query, params)
	if err != nil {
		return false, err
	}
	return len(rows) > 0, nil
}

func pipelineFirstCommunityRow(op string, rows []map[string]any) (models.CommunityNode, bool, error) {
	communities, err := pipelineCommunityNodesFromRows(rows)
	if err != nil {
		return models.CommunityNode{}, false, grapherr.QueryError(op, err)
	}
	if len(communities) == 0 {
		return models.CommunityNode{}, false, nil
	}
	return communities[0], true, nil
}

// Row decoding for the moved community queries. The float-vector decoder
// keeps its three-shape tolerance including the int64 element variant,
// which the typed repositories' record decoder does not accept; this is
// pinned read behavior of the community lookups.

func pipelineCommunityNodesFromRows(rows []map[string]any) ([]models.CommunityNode, error) {
	nodes := make([]models.CommunityNode, 0, len(rows))
	for i, row := range rows {
		createdAt, err := pipelineRowTime(row, "created_at")
		if err != nil {
			return nil, fmt.Errorf("community node row %d: %s", i, err.Error())
		}
		embedding, err := pipelineRowFloat32Vector(row, "name_embedding")
		if err != nil {
			return nil, fmt.Errorf("community node row %d: %s", i, err.Error())
		}
		nodes = append(nodes, models.CommunityNode{
			UUID:          rowStringDefault(row, "uuid"),
			GroupID:       rowStringDefault(row, "group_id"),
			Name:          rowStringDefault(row, "name"),
			Summary:       rowStringDefault(row, "summary"),
			NameEmbedding: embedding,
			CreatedAt:     createdAt,
		})
	}
	return nodes, nil
}

func pipelineRowFloat32Vector(row map[string]any, column string) ([]float32, error) {
	switch value := row[column].(type) {
	case nil:
		return nil, nil
	case []float32:
		return value, nil
	case []float64:
		out := make([]float32, len(value))
		for i, item := range value {
			out[i] = float32(item)
		}
		return out, nil
	case []any:
		out := make([]float32, 0, len(value))
		for i, item := range value {
			switch typed := item.(type) {
			case float64:
				out = append(out, float32(typed))
			case float32:
				out = append(out, typed)
			case int64:
				out = append(out, float32(typed))
			default:
				return nil, fmt.Errorf("column %q element %d is %T, not a number", column, i, item)
			}
		}
		return out, nil
	default:
		return nil, fmt.Errorf("column %q is %T, not a float vector", column, value)
	}
}

func pipelineRowInt(row map[string]any, column string) (int, error) {
	switch value := row[column].(type) {
	case int64:
		return int(value), nil
	case int:
		return value, nil
	case float64:
		return int(value), nil
	case nil:
		return 0, fmt.Errorf("column %q is missing", column)
	default:
		return 0, fmt.Errorf("column %q is %T, not a count", column, value)
	}
}
