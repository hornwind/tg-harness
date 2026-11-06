package bolt

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// Memgraph support reads: the stored-vector loaders the reranker consumes,
// the node-distance ranker, the mention counter, and the community
// neighbor and cluster lookups the label propagation and the
// episode-driven community update need.
//
// Every statement is scope-derived and typed. The binding carries the
// partition, so no statement takes a group parameter, and every matched
// element is constrained by its kind label, its partition and, where it is
// the subject, its UUID. A UUID alone is never a lookup key. Every read
// here also carries the partition inside its pattern rather than in a
// trailing predicate, which keeps the constraint next to the element it
// constrains.

const (
	// qMemgraphNodeEmbeddings loads Entity name vectors for a UUID set.
	qMemgraphNodeEmbeddings = `
MATCH (n:Entity {group_id: $group_id})
WHERE n.uuid IN $uuids
RETURN DISTINCT
n.uuid AS uuid,
n.name_embedding AS name_embedding`

	// qMemgraphCommunityEmbeddings loads Community name vectors.
	qMemgraphCommunityEmbeddings = `
MATCH (c:Community {group_id: $group_id})
WHERE c.uuid IN $uuids
RETURN DISTINCT
c.uuid AS uuid,
c.name_embedding AS name_embedding`

	// qMemgraphEdgeEmbeddings loads RELATES_TO fact vectors. Both endpoints
	// are typed entities and the relationship carries the partition, so an
	// edge of another group never binds.
	qMemgraphEdgeEmbeddings = `
MATCH (n:Entity)-[e:RELATES_TO {group_id: $group_id}]-(m:Entity)
WHERE e.uuid IN $uuids
RETURN DISTINCT
e.uuid AS uuid,
e.fact_embedding AS fact_embedding`

	// qMemgraphNeighborDistance reports the candidates one hop from the
	// center: a direct relationship in either direction, both endpoints in
	// the binding's partition. Unreached candidates stay out of the result,
	// and the caller scores them at infinite distance.
	qMemgraphNeighborDistance = `
UNWIND $node_uuids AS node_uuid
MATCH (center:Entity {uuid: $center_uuid})-[:RELATES_TO {group_id: $group_id}]-(n:Entity {uuid: node_uuid})
WHERE center.group_id = $group_id AND n.group_id = $group_id
RETURN 1 AS score, n.uuid AS uuid`

	// qMemgraphMentionCounts counts the episodes mentioning each candidate:
	// the mention edge and both endpoints carry the partition.
	qMemgraphMentionCounts = `
UNWIND $node_uuids AS node_uuid
MATCH (episode:Episodic)-[r:MENTIONS {group_id: $group_id}]->(n:Entity {uuid: node_uuid})
WHERE episode.group_id = $group_id AND n.group_id = $group_id
RETURN count(*) AS score, n.uuid AS uuid`

	// qMemgraphNeighborCounts is the label-propagation neighbor projection
	// of one entity: each distinct neighbor with the number of relationships
	// connecting it.
	qMemgraphNeighborCounts = `
MATCH (n:Entity {uuid: $uuid})-[e:RELATES_TO {group_id: $group_id}]-(m:Entity)
WHERE n.group_id = $group_id AND m.group_id = $group_id
WITH count(e) AS count, m.uuid AS uuid
RETURN uuid, count`

	// qMemgraphMembershipCommunity resolves the community an entity already
	// belongs to, through the typed membership edge.
	qMemgraphMembershipCommunity = `
MATCH (c:Community)-[r:HAS_MEMBER {group_id: $group_id}]->(n:Entity {uuid: $entity_uuid})
WHERE c.group_id = $group_id AND n.group_id = $group_id
RETURN%s`

	// qMemgraphNeighborCommunities lists the communities of the entities
	// adjacent to one entity.
	qMemgraphNeighborCommunities = `
MATCH (c:Community)-[:HAS_MEMBER {group_id: $group_id}]->(m:Entity)-[:RELATES_TO {group_id: $group_id}]-(n:Entity {uuid: $entity_uuid})
WHERE c.group_id = $group_id AND m.group_id = $group_id AND n.group_id = $group_id
RETURN%s`

	// qMemgraphCommunityEndpoints resolves a community and an entity under
	// both typed identities. Only the labeled form is ported: the unlabeled
	// fallback exists for a server without label-union syntax and would, on
	// these providers, let an entity of another kind satisfy an entity
	// endpoint.
	qMemgraphCommunityEndpoints = `
MATCH (community:Community {uuid: $community_uuid, group_id: $group_id})
MATCH (node:Entity {uuid: $entity_uuid, group_id: $group_id})
RETURN community.uuid AS community_uuid, node.uuid AS entity_uuid`
)

// centerPinDistance is the distance recorded for the supplied center node,
// which places its score at 1/0.1. The pin reproduces the ranker's existing
// contract: the center always outranks its direct neighbors.
const centerPinDistance = 0.1

// NodeEmbeddingsByUUIDs loads Entity name vectors.
func (s *MemgraphSearcher) NodeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if len(uuids) == 0 {
		return nil, nil //nolint:nilnil // no candidates is the valid empty vector map
	}
	rows, err := s.query(ctx, opMemgraphSupport, qMemgraphNodeEmbeddings, s.partitionParams(map[string]any{"uuids": uuids}))
	if err != nil {
		return nil, err
	}
	return embeddingsFromRows(rows, "name_embedding", opMemgraphSupport)
}

// CommunityEmbeddingsByUUIDs loads Community name vectors.
func (s *MemgraphSearcher) CommunityEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if len(uuids) == 0 {
		return nil, nil //nolint:nilnil // no candidates is the valid empty vector map
	}
	rows, err := s.query(ctx, opMemgraphSupport, qMemgraphCommunityEmbeddings, s.partitionParams(map[string]any{"uuids": uuids}))
	if err != nil {
		return nil, err
	}
	return embeddingsFromRows(rows, "name_embedding", opMemgraphSupport)
}

// EdgeEmbeddingsByUUIDs loads RELATES_TO fact vectors.
func (s *MemgraphSearcher) EdgeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if len(uuids) == 0 {
		return nil, nil //nolint:nilnil // no candidates is the valid empty vector map
	}
	rows, err := s.query(ctx, opMemgraphSupport, qMemgraphEdgeEmbeddings, s.partitionParams(map[string]any{"uuids": uuids}))
	if err != nil {
		return nil, err
	}
	return embeddingsFromRows(rows, "fact_embedding", opMemgraphSupport)
}

// RankByDistance orders the candidates by graph distance from the center
// node: the center itself first at the pinned pin distance, direct
// relationship neighbors next at distance one, and everything the neighbor
// read did not return at infinite distance. Each survivor carries
// 1/distance, and entries below the minimum drop out. The order is stable
// over the caller's candidate order.
func (s *MemgraphSearcher) RankByDistance(ctx context.Context, nodeUUIDs []string, centerNodeUUID string, minScore float64) ([]utils.ScoredID, error) {
	filtered := make([]string, 0, len(nodeUUIDs))
	suppliedCenter := false
	for _, uuid := range nodeUUIDs {
		if uuid == centerNodeUUID {
			suppliedCenter = true
			continue
		}
		filtered = append(filtered, uuid)
	}
	if len(filtered) == 0 && !suppliedCenter {
		return nil, nil
	}
	distances := make(map[string]float64, len(filtered)+1)
	distances[centerNodeUUID] = 0
	if len(filtered) > 0 {
		rows, err := s.query(ctx, opMemgraphSupport, qMemgraphNeighborDistance, s.partitionParams(map[string]any{
			"node_uuids":  filtered,
			"center_uuid": centerNodeUUID,
		}))
		if err != nil {
			return nil, err
		}
		for i, row := range rows {
			uuid, err := rowUUID(row, i, opMemgraphSupport)
			if err != nil {
				return nil, err
			}
			distance, err := rowScore(row, i, opMemgraphSupport)
			if err != nil {
				return nil, err
			}
			distances[uuid] = distance
		}
	}
	for _, uuid := range filtered {
		if _, reached := distances[uuid]; !reached {
			distances[uuid] = math.Inf(1)
		}
	}
	slices.SortStableFunc(filtered, func(a, b string) int {
		return cmp.Compare(distances[a], distances[b])
	})
	if suppliedCenter {
		distances[centerNodeUUID] = centerPinDistance
		filtered = slices.Concat([]string{centerNodeUUID}, filtered)
	}
	out := make([]utils.ScoredID, 0, len(filtered))
	for _, uuid := range filtered {
		score := 1 / distances[uuid]
		if score >= minScore {
			out = append(out, utils.ScoredID{ID: uuid, Score: score})
		}
	}
	return out, nil
}

// MentionCounts counts the episodes mentioning each entity.
func (s *MemgraphSearcher) MentionCounts(ctx context.Context, nodeUUIDs []string) (map[string]int, error) {
	if len(nodeUUIDs) == 0 {
		return nil, nil //nolint:nilnil // no nodes is the valid empty count map
	}
	rows, err := s.query(ctx, opMemgraphSupport, qMemgraphMentionCounts, s.partitionParams(map[string]any{"node_uuids": nodeUUIDs}))
	if err != nil {
		return nil, err
	}
	return countsFromRows(rows, opMemgraphSupport)
}

// NeighborsWithCounts returns one entity's distinct neighbors with their
// connecting-relationship counts, the label-propagation input.
func (s *MemgraphSearcher) NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]NeighborCount, error) {
	if nodeUUID == "" {
		return nil, emptyUUIDError(opMemgraphSupport, "entity")
	}
	rows, err := s.query(ctx, opMemgraphSupport, qMemgraphNeighborCounts, s.partitionParams(map[string]any{"uuid": nodeUUID}))
	if err != nil {
		return nil, err
	}
	return neighborCountsFromRows(rows, opMemgraphSupport)
}

// MembershipCommunity returns the community an entity belongs to, found
// false when it belongs to none.
func (s *MemgraphSearcher) MembershipCommunity(ctx context.Context, entityUUID string) (models.CommunityNode, bool, error) {
	if entityUUID == "" {
		return models.CommunityNode{}, false, emptyUUIDError(opMemgraphSupport, "entity")
	}
	rows, err := s.query(ctx, opMemgraphSupport, fmt.Sprintf(qMemgraphMembershipCommunity, qCommunityReturn), s.partitionParams(map[string]any{"entity_uuid": entityUUID}))
	if err != nil {
		return models.CommunityNode{}, false, err
	}
	communities, err := communitiesFromRows(rows)
	if err != nil {
		return models.CommunityNode{}, false, err
	}
	if len(communities) == 0 {
		return models.CommunityNode{}, false, nil
	}
	return communities[0], true, nil
}

// NeighborCommunities returns the communities of the entities adjacent to
// one entity.
func (s *MemgraphSearcher) NeighborCommunities(ctx context.Context, entityUUID string) ([]models.CommunityNode, error) {
	if entityUUID == "" {
		return nil, emptyUUIDError(opMemgraphSupport, "entity")
	}
	rows, err := s.query(ctx, opMemgraphSupport, fmt.Sprintf(qMemgraphNeighborCommunities, qCommunityReturn), s.partitionParams(map[string]any{"entity_uuid": entityUUID}))
	if err != nil {
		return nil, err
	}
	return communitiesFromRows(rows)
}

// CommunityEndpointsLabeled reports whether a community and an entity both
// exist under their typed identities in this binding's partition: the
// label-matched endpoint resolution the membership-edge save performs
// before it writes.
func (s *MemgraphSearcher) CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	return s.communityEndpointsMatch(ctx, communityUUID, entityUUID)
}

// communityEndpointsMatch reports whether a community and an entity both
// exist under their typed identities, the endpoint-resolution input of the
// membership-edge save.
func (s *MemgraphSearcher) communityEndpointsMatch(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	if communityUUID == "" {
		return false, emptyUUIDError(opMemgraphSupport, "community")
	}
	if entityUUID == "" {
		return false, emptyUUIDError(opMemgraphSupport, "entity")
	}
	rows, err := s.query(ctx, opMemgraphSupport, qMemgraphCommunityEndpoints, s.partitionParams(map[string]any{
		"community_uuid": communityUUID,
		"entity_uuid":    entityUUID,
	}))
	if err != nil {
		return false, err
	}
	return len(rows) > 0, nil
}
