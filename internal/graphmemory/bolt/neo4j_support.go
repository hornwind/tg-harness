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

// Neo4j support reads: the stored-vector loaders the reranker consumes, the
// node-distance ranker, the mention counter, and the community neighbor and
// cluster lookups. Every statement is scope-derived and typed: the binding
// carries the partition, every matched element is constrained by its kind
// label and its partition, and the subjects are constrained by UUID as well.
// A UUID alone is never a lookup key.

const (
	// qNeo4jNodeEmbeddings loads Entity name vectors for a UUID set.
	qNeo4jNodeEmbeddings = `
MATCH (n:Entity {group_id: $group_id})
WHERE n.uuid IN $uuids
RETURN DISTINCT
n.uuid AS uuid,
n.name_embedding AS name_embedding`

	// qNeo4jCommunityEmbeddings loads Community name vectors.
	qNeo4jCommunityEmbeddings = `
MATCH (c:Community {group_id: $group_id})
WHERE c.uuid IN $uuids
RETURN DISTINCT
c.uuid AS uuid,
c.name_embedding AS name_embedding`

	// qNeo4jEdgeEmbeddings loads RELATES_TO fact vectors.
	qNeo4jEdgeEmbeddings = `
MATCH (n:Entity)-[e:RELATES_TO {group_id: $group_id}]-(m:Entity)
WHERE e.uuid IN $uuids
RETURN DISTINCT
e.uuid AS uuid,
e.fact_embedding AS fact_embedding`

	// qNeo4jNeighborDistance reports the candidates one hop from the center:
	// a direct relationship in either direction, every element in the
	// binding's partition. Unreached candidates stay out of the result and
	// the caller scores them at infinite distance.
	qNeo4jNeighborDistance = `
UNWIND $node_uuids AS node_uuid
MATCH (center:Entity {uuid: $center_uuid, group_id: $group_id})-[:RELATES_TO {group_id: $group_id}]-(n:Entity {uuid: node_uuid, group_id: $group_id})
RETURN 1 AS score, n.uuid AS uuid`

	// qNeo4jMentionCounts counts the episodes mentioning each candidate.
	qNeo4jMentionCounts = `
UNWIND $node_uuids AS node_uuid
MATCH (episode:Episodic {group_id: $group_id})-[r:MENTIONS {group_id: $group_id}]->(n:Entity {uuid: node_uuid, group_id: $group_id})
RETURN count(*) AS score, n.uuid AS uuid`

	// qNeo4jNeighborCounts is the label-propagation neighbor projection of
	// one entity: each distinct neighbor with the number of relationships
	// connecting it.
	qNeo4jNeighborCounts = `
MATCH (n:Entity {uuid: $uuid, group_id: $group_id})-[e:RELATES_TO {group_id: $group_id}]-(m:Entity {group_id: $group_id})
WITH count(e) AS count, m.uuid AS uuid
RETURN uuid, count`

	// qNeo4jMembershipCommunity resolves the community an entity already
	// belongs to through the typed membership edge.
	qNeo4jMembershipCommunity = `
MATCH (c:Community {group_id: $group_id})-[r:HAS_MEMBER {group_id: $group_id}]->(n:Entity {uuid: $entity_uuid, group_id: $group_id})
RETURN%s`

	// qNeo4jNeighborCommunities lists the communities of the entities
	// adjacent to one entity.
	qNeo4jNeighborCommunities = `
MATCH (c:Community {group_id: $group_id})-[:HAS_MEMBER {group_id: $group_id}]->(m:Entity {group_id: $group_id})-[:RELATES_TO {group_id: $group_id}]-(n:Entity {uuid: $entity_uuid, group_id: $group_id})
RETURN%s`

	// qNeo4jCommunityEndpoints resolves a community and an entity under both
	// typed identities. Only the labeled form is ported: the unlabeled
	// fallback exists for a server without label-union syntax and would, on
	// these providers, let an entity of another kind satisfy an entity
	// endpoint.
	qNeo4jCommunityEndpoints = `
MATCH (community:Community {uuid: $community_uuid, group_id: $group_id})
MATCH (node:Entity {uuid: $entity_uuid, group_id: $group_id})
RETURN community.uuid AS community_uuid, node.uuid AS entity_uuid`
)

// NodeEmbeddingsByUUIDs loads Entity name vectors.
func (s *Neo4jSearcher) NodeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if len(uuids) == 0 {
		return nil, nil //nolint:nilnil // no candidates is the valid empty vector map
	}
	rows, err := s.query(ctx, opNeo4jSupport, qNeo4jNodeEmbeddings, s.partitionParams(map[string]any{"uuids": uuids}))
	if err != nil {
		return nil, err
	}
	return embeddingsFromRows(rows, "name_embedding", opNeo4jSupport)
}

// CommunityEmbeddingsByUUIDs loads Community name vectors.
func (s *Neo4jSearcher) CommunityEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if len(uuids) == 0 {
		return nil, nil //nolint:nilnil // no candidates is the valid empty vector map
	}
	rows, err := s.query(ctx, opNeo4jSupport, qNeo4jCommunityEmbeddings, s.partitionParams(map[string]any{"uuids": uuids}))
	if err != nil {
		return nil, err
	}
	return embeddingsFromRows(rows, "name_embedding", opNeo4jSupport)
}

// EdgeEmbeddingsByUUIDs loads RELATES_TO fact vectors.
func (s *Neo4jSearcher) EdgeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if len(uuids) == 0 {
		return nil, nil //nolint:nilnil // no candidates is the valid empty vector map
	}
	rows, err := s.query(ctx, opNeo4jSupport, qNeo4jEdgeEmbeddings, s.partitionParams(map[string]any{"uuids": uuids}))
	if err != nil {
		return nil, err
	}
	return embeddingsFromRows(rows, "fact_embedding", opNeo4jSupport)
}

// RankByDistance orders the candidates by graph distance from the center
// node: the center itself first at the pinned pin distance, direct
// relationship neighbors next at distance one, and everything the neighbor
// read did not return at infinite distance. Each survivor carries
// 1/distance, and entries below the minimum drop out. The order is stable
// over the caller's candidate order.
func (s *Neo4jSearcher) RankByDistance(ctx context.Context, nodeUUIDs []string, centerNodeUUID string, minScore float64) ([]utils.ScoredID, error) {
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
		rows, err := s.query(ctx, opNeo4jSupport, qNeo4jNeighborDistance, s.partitionParams(map[string]any{
			"node_uuids":  filtered,
			"center_uuid": centerNodeUUID,
		}))
		if err != nil {
			return nil, err
		}
		for i, row := range rows {
			uuid, err := rowUUID(row, i, opNeo4jSupport)
			if err != nil {
				return nil, err
			}
			distance, err := rowScore(row, i, opNeo4jSupport)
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
func (s *Neo4jSearcher) MentionCounts(ctx context.Context, nodeUUIDs []string) (map[string]int, error) {
	if len(nodeUUIDs) == 0 {
		return nil, nil //nolint:nilnil // no nodes is the valid empty count map
	}
	rows, err := s.query(ctx, opNeo4jSupport, qNeo4jMentionCounts, s.partitionParams(map[string]any{"node_uuids": nodeUUIDs}))
	if err != nil {
		return nil, err
	}
	return countsFromRows(rows, opNeo4jSupport)
}

// NeighborsWithCounts returns one entity's distinct neighbors with their
// connecting-relationship counts.
func (s *Neo4jSearcher) NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]NeighborCount, error) {
	if nodeUUID == "" {
		return nil, emptyUUIDError(opNeo4jSupport, "entity")
	}
	rows, err := s.query(ctx, opNeo4jSupport, qNeo4jNeighborCounts, s.partitionParams(map[string]any{"uuid": nodeUUID}))
	if err != nil {
		return nil, err
	}
	return neighborCountsFromRows(rows, opNeo4jSupport)
}

// MembershipCommunity returns the community an entity belongs to, found
// false when it belongs to none.
func (s *Neo4jSearcher) MembershipCommunity(ctx context.Context, entityUUID string) (models.CommunityNode, bool, error) {
	if entityUUID == "" {
		return models.CommunityNode{}, false, emptyUUIDError(opNeo4jSupport, "entity")
	}
	rows, err := s.query(ctx, opNeo4jSupport, fmt.Sprintf(qNeo4jMembershipCommunity, qCommunityReturn), s.partitionParams(map[string]any{"entity_uuid": entityUUID}))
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
func (s *Neo4jSearcher) NeighborCommunities(ctx context.Context, entityUUID string) ([]models.CommunityNode, error) {
	if entityUUID == "" {
		return nil, emptyUUIDError(opNeo4jSupport, "entity")
	}
	rows, err := s.query(ctx, opNeo4jSupport, fmt.Sprintf(qNeo4jNeighborCommunities, qCommunityReturn), s.partitionParams(map[string]any{"entity_uuid": entityUUID}))
	if err != nil {
		return nil, err
	}
	return communitiesFromRows(rows)
}

// CommunityEndpointsLabeled reports whether a community and an entity both
// exist under their typed identities in this binding's partition: the
// label-matched endpoint resolution the membership-edge save performs
// before it writes.
func (s *Neo4jSearcher) CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	return s.communityEndpointsMatch(ctx, communityUUID, entityUUID)
}

// communityEndpointsMatch reports whether a community and an entity both
// exist under their typed identities, the endpoint-resolution input of the
// membership-edge save.
func (s *Neo4jSearcher) communityEndpointsMatch(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	if communityUUID == "" {
		return false, emptyUUIDError(opNeo4jSupport, "community")
	}
	if entityUUID == "" {
		return false, emptyUUIDError(opNeo4jSupport, "entity")
	}
	rows, err := s.query(ctx, opNeo4jSupport, qNeo4jCommunityEndpoints, s.partitionParams(map[string]any{
		"community_uuid": communityUUID,
		"entity_uuid":    entityUUID,
	}))
	if err != nil {
		return false, err
	}
	return len(rows) > 0, nil
}
