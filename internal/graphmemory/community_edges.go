// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opCommunityEdgeMatch = "community-edge-match"

// candidateEdge is one HAS_MEMBER edge awaiting endpoint resolution: the
// constructed edge's identity and payload plus the two endpoint UUIDs
// whose node labels the store must confirm.
type candidateEdge struct {
	UUID          string
	CommunityUUID string
	EntityUUID    string
	GroupID       string
	CreatedAt     time.Time
}

// buildMembershipEdges constructs one HAS_MEMBER edge per member entity,
// all sharing the community's creation timestamp and carrying fresh UUIDs
// (edge_operations.py:116-131; the upstream Edge base fields are the
// uuid, group_id, both endpoint UUIDs and created_at).
func (g *GraphMemory) buildMembershipEdges(nodes []models.EntityNode, community models.CommunityNode, createdAt time.Time, op string) ([]candidateEdge, error) {
	edges := make([]candidateEdge, 0, len(nodes))
	for _, node := range nodes {
		uuid, err := g.newUUID(op)
		if err != nil {
			return nil, err
		}
		edges = append(edges, candidateEdge{
			UUID:          uuid,
			CommunityUUID: community.UUID,
			EntityUUID:    node.UUID,
			GroupID:       community.GroupID,
			CreatedAt:     createdAt,
		})
	}
	return edges, nil
}

// membershipCandidates widens built edges into candidates.
func membershipCandidates(edges []models.CommunityMembershipEdge) []candidateEdge {
	candidates := make([]candidateEdge, 0, len(edges))
	for _, edge := range edges {
		candidates = append(candidates, candidateEdge{
			UUID:          edge.UUID,
			CommunityUUID: edge.SourceNodeUUID,
			EntityUUID:    edge.TargetNodeUUID,
			GroupID:       edge.GroupID,
			CreatedAt:     edge.CreatedAt,
		})
	}
	return candidates
}

// candidateToEdge narrows a resolved candidate back to the model value.
func candidateToEdge(candidate candidateEdge) models.CommunityMembershipEdge {
	return models.CommunityMembershipEdge{
		UUID:           candidate.UUID,
		GroupID:        candidate.GroupID,
		SourceNodeUUID: candidate.CommunityUUID,
		TargetNodeUUID: candidate.EntityUUID,
		CreatedAt:      candidate.CreatedAt,
	}
}

// qCommunityEndpointsLabeled resolves both endpoints with explicit
// labels: the community on the source side and the entity on the target
// side.
const qCommunityEndpointsLabeled = `
MATCH (community:Community {uuid: $community_uuid})
MATCH (node:Entity {uuid: $entity_uuid})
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

// matchCommunityTargets resolves community-edge endpoints by the labels
// explicitly. The first query applies the Community and Entity label
// match; when that cannot apply (the pinned FalkorDB plan cannot express
// label alternatives on the target side), the approved fallback issues
// the second, label-free query of the pinned save shape. A fallback
// failure surfaces as a Query-kind error naming both causes; endpoints
// found by neither query are a Query-kind error naming the edge.
func (g *GraphMemory) matchCommunityTargets(ctx context.Context, view *driver.GraphView, edges []candidateEdge) ([]models.CommunityMembershipEdge, error) {
	out := make([]models.CommunityMembershipEdge, 0, len(edges))
	for _, edge := range edges {
		found, primaryErr := g.communities.communityEndpointsLabeled(ctx, view, edge.CommunityUUID, edge.EntityUUID)
		if primaryErr != nil || !found {
			fallbackFound, fallbackErr := g.communities.communityEndpointsUnlabeled(ctx, view, edge.CommunityUUID, edge.EntityUUID)
			if fallbackErr != nil {
				return nil, grapherr.QueryError(opCommunityEdgeMatch, fmt.Errorf(
					"community edge %s (community %s to entity %s) could not resolve its endpoints: the label-matched query failed (%s) and the fallback query failed (%s); check that both nodes exist in the graph and retry",
					edge.UUID, edge.CommunityUUID, edge.EntityUUID, primaryErr, fallbackErr))
			}
			if !fallbackFound {
				return nil, grapherr.QueryError(opCommunityEdgeMatch, fmt.Errorf(
					"community edge %s (community %s to entity %s) resolved no endpoints: neither the label-matched query nor the fallback query found the node pair; verify both UUIDs before retrying",
					edge.UUID, edge.CommunityUUID, edge.EntityUUID))
			}
		}
		out = append(out, candidateToEdge(edge))
	}
	return out, nil
}

// saveMembershipEdges resolves the candidates' endpoints and persists the
// batch. The match is part of the edge-save stage: the pinned FalkorDB
// save statement cannot constrain the target label itself, so the Go
// layer performs the labeled match first.
func (g *GraphMemory) saveMembershipEdges(ctx context.Context, repos repoBundle, view *driver.GraphView, edges []candidateEdge) ([]models.CommunityMembershipEdge, error) {
	if len(edges) == 0 {
		return nil, nil
	}
	resolved, err := g.matchCommunityTargets(ctx, view, edges)
	if err != nil {
		return nil, err
	}
	if err := repos.memberships.SaveMembershipBatch(ctx, resolved); err != nil {
		return nil, err
	}
	return resolved, nil
}
