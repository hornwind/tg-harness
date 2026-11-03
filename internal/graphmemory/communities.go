// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
)

const (
	opCommunityBuild     = "community-build"
	opCommunityEmbed     = "community-name-embedding"
	opCommunityUpdate    = "community-update"
	opCommunityDetermine = "community-determine"
	opGroupEntities      = "community-group-entities"
	opCommunityNeighbors = "community-neighbors"
	opCommunityRemove    = "community-remove"
	opMembershipLookup   = "community-membership-lookup"
	opNeighborLookup     = "community-neighbor-lookup"
)

// communityNeighbor is one entry of the label-propagation projection: a
// neighbor entity and the number of RELATES_TO edges connecting it
// (community_operations.py Neighbor).
type communityNeighbor struct {
	NodeUUID  string
	EdgeCount int
}

// communityQueries names the store lookups the community machinery needs
// beyond the typed repositories: the group's entity list, the per-node
// neighbor projection, the remove-before-rebuild delete, the
// existing-membership lookup and the neighbor-communities lookup behind
// the mode selection, plus the two endpoint matches of the community-edge
// target resolution. The production implementation dispatches fixed
// parameterized statements through the root driver; tests substitute
// scripted fakes.
type communityQueries interface {
	groupEntities(ctx context.Context, view *driver.GraphView, groupID string) ([]models.EntityNode, error)
	neighborsWithCounts(ctx context.Context, view *driver.GraphView, groupID, nodeUUID string) ([]communityNeighbor, error)
	removeGroups(ctx context.Context, view *driver.GraphView, groupIDs []string) error
	membershipCommunity(ctx context.Context, view *driver.GraphView, entityUUID string) (models.CommunityNode, bool, error)
	neighborCommunities(ctx context.Context, view *driver.GraphView, entityUUID string) ([]models.CommunityNode, error)
	communityEndpointsLabeled(ctx context.Context, view *driver.GraphView, communityUUID, entityUUID string) (bool, error)
	communityEndpointsUnlabeled(ctx context.Context, view *driver.GraphView, communityUUID, entityUUID string) (bool, error)
}

// buildCommunities runs label propagation over the group's entity graph
// and creates community nodes and HAS_MEMBER edges, returning the
// built-but-UNSAVED values (save order belongs to the wrapper).
//
// Propagation is serial by contract, deliberately outside the fan-out
// bounds every sibling pipeline stage uses. Summary generation mirrors
// the pinned parallelism: per-cluster builds and per-round summary-pair
// merges run through the bounded fan-out.
func (g *GraphMemory) buildCommunities(ctx context.Context, view *driver.GraphView) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	groupID := view.GroupID()
	nodes, err := g.communities.groupEntities(ctx, view, groupID)
	if err != nil {
		return nil, nil, err
	}
	if len(nodes) == 0 {
		return nil, nil, nil
	}

	// The neighbor projection is one query per node on purpose; batching
	// it into an aggregate would abandon the pinned shape.
	projection := make(map[string][]communityNeighbor, len(nodes))
	order := make([]string, 0, len(nodes))
	for _, node := range nodes {
		neighbors, err := g.communities.neighborsWithCounts(ctx, view, groupID, node.UUID)
		if err != nil {
			return nil, nil, err
		}
		projection[node.UUID] = neighbors
		order = append(order, node.UUID)
	}
	clusters, err := labelPropagation(ctx, order, projection)
	if err != nil {
		return nil, nil, err
	}

	repos := g.repos(ctx, view)
	hydrated, err := fanout.RunBounded(ctx, g.maxCoroutines, len(clusters), func(ctx context.Context, i int) ([]models.EntityNode, error) {
		return repos.entities.GetByUUIDs(ctx, clusters[i])
	})
	if err != nil {
		return nil, nil, err
	}
	built, err := fanout.RunBounded(ctx, g.maxCoroutines, len(hydrated), func(ctx context.Context, i int) (communityUpdate, error) {
		communities, edges, err := g.buildCommunity(ctx, hydrated[i])
		return communityUpdate{communities: communities, edges: edges}, err
	})
	if err != nil {
		return nil, nil, err
	}
	var communities []models.CommunityNode
	var edges []models.CommunityMembershipEdge
	for _, one := range built {
		communities = append(communities, one.communities...)
		edges = append(edges, one.edges...)
	}
	return communities, edges, nil
}

// buildAndSaveCommunities wraps buildCommunities with the pinned save
// order over the given groups: existing communities drop first, then each
// group rebuilds end to end through its own view (build, name embeddings,
// node saves, edge saves) and the per-group results concatenate in
// requested group order. The exported BuildCommunities (episode-helpers
// task) delegates here per group.
//
// An empty group list is a no-op: this surface is group-scoped, and the
// upstream whole-graph form (group_ids=None) is not reachable through it.
func (g *GraphMemory) buildAndSaveCommunities(ctx context.Context, groupIDs []string) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	if len(groupIDs) == 0 {
		return nil, nil, nil
	}
	for _, groupID := range groupIDs {
		view := g.root.View(&groupID)
		if err := g.communities.removeGroups(ctx, view, []string{groupID}); err != nil {
			return nil, nil, err
		}
	}

	var communities []models.CommunityNode
	var edges []models.CommunityMembershipEdge
	for _, groupID := range groupIDs {
		view := g.root.View(&groupID)
		groupNodes, groupEdges, err := g.buildCommunities(ctx, view)
		if err != nil {
			return nil, nil, err
		}
		// The save phase keeps each group's batch paired with its own
		// view: repositories persist through the view they were built
		// from and never reroute by the model's GroupID, so a borrowed
		// view would land another group's communities in the wrong
		// graph.
		if err := g.embedCommunityNames(ctx, groupNodes); err != nil {
			return nil, nil, err
		}
		repos := g.repos(ctx, view)
		if len(groupNodes) > 0 {
			if err := repos.communityNodes.SaveBatch(ctx, groupNodes); err != nil {
				return nil, nil, err
			}
		}
		saved, err := g.saveMembershipEdges(ctx, repos, view, membershipCandidates(groupEdges))
		if err != nil {
			return nil, nil, err
		}
		communities = append(communities, groupNodes...)
		edges = append(edges, saved...)
	}
	return communities, edges, nil
}

// communityUpdate is one node's episode-driven community outcome.
type communityUpdate struct {
	communities []models.CommunityNode
	edges       []models.CommunityMembershipEdge
}

// updateCommunitiesForEpisode rebuilds the communities touched by one
// newly-ingested episode: the episode-driven update path. It matches the
// communityUpdater seam signature exactly and is assigned to that field
// in New().
//
// The per-node updates fan out under the configured bound, mirroring the
// pinned semaphore_gather over update_community (graphiti.py:1535-1548).
// Label propagation never runs here: the pinned episode update is
// per-node only. The upstream gather-result unpacking at
// graphiti.py:1538-1548 only type-checks for exactly two nodes and is
// treated as a defect; the flattening below is the pinned intent.
func (g *GraphMemory) updateCommunitiesForEpisode(ctx context.Context, view *driver.GraphView, episode *models.EpisodicNode, nodes []models.EntityNode) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	if len(nodes) == 0 {
		return nil, nil, nil
	}
	repos := g.repos(ctx, view)
	results, err := fanout.RunBounded(ctx, g.maxCoroutines, len(nodes), func(ctx context.Context, i int) (communityUpdate, error) {
		return g.updateCommunityForNode(ctx, view, repos, nodes[i])
	})
	if err != nil {
		return nil, nil, err
	}
	var communities []models.CommunityNode
	var edges []models.CommunityMembershipEdge
	for _, result := range results {
		communities = append(communities, result.communities...)
		edges = append(edges, result.edges...)
	}
	return communities, edges, nil
}

// updateCommunityForNode is the pinned update_community for one entity:
// find or mode-select the entity's community, fold the entity summary in,
// rename, save a fresh membership edge when the membership is new, then
// re-embed the community name and save the node. A community-less entity
// changes nothing (community_operations.py:397-434).
func (g *GraphMemory) updateCommunityForNode(ctx context.Context, view *driver.GraphView, repos repoBundle, entity models.EntityNode) (communityUpdate, error) {
	community, isNew, err := g.determineEntityCommunity(ctx, view, entity.UUID)
	if err != nil {
		return communityUpdate{}, err
	}
	if community.UUID == "" {
		return communityUpdate{}, nil
	}

	summary, err := g.summarizePair(ctx, entity.Summary, community.Summary)
	if err != nil {
		return communityUpdate{}, err
	}
	name, err := g.communitySummaryName(ctx, summary)
	if err != nil {
		return communityUpdate{}, err
	}
	community.Summary = summary
	community.Name = name

	var edges []models.CommunityMembershipEdge
	if isNew {
		candidates, err := g.buildMembershipEdges([]models.EntityNode{entity}, community, g.clock.Now().UTC(), opCommunityUpdate)
		if err != nil {
			return communityUpdate{}, err
		}
		saved, err := g.saveMembershipEdges(ctx, repos, view, candidates)
		if err != nil {
			return communityUpdate{}, err
		}
		edges = saved
	}

	if err := embedCommunityName(ctx, g.emb, &community); err != nil {
		return communityUpdate{}, err
	}
	if err := repos.communityNodes.SaveBatch(ctx, []models.CommunityNode{community}); err != nil {
		return communityUpdate{}, err
	}
	return communityUpdate{communities: []models.CommunityNode{community}, edges: edges}, nil
}

// determineEntityCommunity resolves the entity's community and whether
// the membership is new: existing membership wins unchanged; otherwise
// the mode of the surrounding entities' communities applies, ties keeping
// the first-seen community (the pinned strict count comparison iterates
// records in retrieval order). No candidate anywhere means no community
// and no error (community_operations.py:331-394).
func (g *GraphMemory) determineEntityCommunity(ctx context.Context, view *driver.GraphView, entityUUID string) (models.CommunityNode, bool, error) {
	community, found, err := g.communities.membershipCommunity(ctx, view, entityUUID)
	if err != nil {
		return models.CommunityNode{}, false, err
	}
	if found {
		return community, false, nil
	}

	neighbors, err := g.communities.neighborCommunities(ctx, view, entityUUID)
	if err != nil {
		return models.CommunityNode{}, false, err
	}
	counts := make(map[string]int, len(neighbors))
	var order []string
	for _, candidate := range neighbors {
		if _, seen := counts[candidate.UUID]; !seen {
			order = append(order, candidate.UUID)
		}
		counts[candidate.UUID]++
	}
	bestUUID, bestCount := "", 0
	for _, uuid := range order {
		if counts[uuid] > bestCount {
			bestUUID, bestCount = uuid, counts[uuid]
		}
	}
	if bestCount == 0 {
		return models.CommunityNode{}, false, nil
	}
	for _, candidate := range neighbors {
		if candidate.UUID == bestUUID {
			return candidate, true, nil
		}
	}
	return models.CommunityNode{}, false, nil
}

// labelPropagation assigns community IDs by an iterative majority-label
// rule over the RELATES_TO edge counts: every node starts in its own
// community, and each pass walks the nodes in a fixed order, moving a
// node to the neighbor-weighted plurality community only when that weight
// strictly exceeds the current label's weight - ties prefer the current
// label, and equal-weight candidates resolve to the lowest community ID.
// The N+1 projection feed is the same input the pinned algorithm consumes
// (community_operations.py:96-141).
//
// This is a deliberate parity deviation from the pinned synchronous
// scheme, which computes every round's labels from the previous round's
// map: two entities joined by two RELATES_TO facts each hold the other's
// label with equal weight and swap labels forever, and that pure-compute
// loop never observes cancellation, so Close's drain would block
// indefinitely. The sequential in-place scheme terminates: every move
// strictly increases the sum of intra-community edge weights, an integer
// bounded by the total edge weight, and each round checks the context so
// an in-progress build ends with the Canceled error instead of blocking
// shutdown.
func labelPropagation(ctx context.Context, order []string, projection map[string][]communityNeighbor) ([][]string, error) {
	communityMap := make(map[string]int, len(order))
	for i, uuid := range order {
		communityMap[uuid] = i
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, grapherr.NewCancelledError(opCommunityBuild, err)
		}
		moved := false
		for _, uuid := range order {
			curr := communityMap[uuid]
			weights := make(map[int]int, len(projection[uuid]))
			for _, neighbor := range projection[uuid] {
				weights[communityMap[neighbor.NodeUUID]] += neighbor.EdgeCount
			}
			best, bestWeight := curr, weights[curr]
			for _, label := range slices.Sorted(maps.Keys(weights)) {
				if weights[label] > bestWeight {
					best, bestWeight = label, weights[label]
				}
			}
			if best != curr {
				communityMap[uuid] = best
				moved = true
			}
		}
		if !moved {
			break
		}
	}

	firstSeen := make(map[int]int, len(order))
	var clusters [][]string
	for _, uuid := range order {
		community := communityMap[uuid]
		index, ok := firstSeen[community]
		if !ok {
			index = len(clusters)
			firstSeen[community] = index
			clusters = append(clusters, nil)
		}
		clusters[index] = append(clusters[index], uuid)
	}
	return clusters, nil
}

// buildCommunity builds one community from its member entities: the
// pinned pairwise summary reduction (one fan-out per reduction round),
// an LLM-generated name, and one HAS_MEMBER edge per member stamped with
// the community's creation time (community_operations.py:201-253).
func (g *GraphMemory) buildCommunity(ctx context.Context, cluster []models.EntityNode) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	if len(cluster) == 0 {
		return nil, nil, nil
	}
	summary, err := g.summarizeClusterPairwise(ctx, cluster)
	if err != nil {
		return nil, nil, err
	}
	name, err := g.communitySummaryName(ctx, summary)
	if err != nil {
		return nil, nil, err
	}
	now := g.clock.Now().UTC()
	uuid, err := g.newUUID(opCommunityBuild)
	if err != nil {
		return nil, nil, err
	}
	community := models.CommunityNode{
		UUID:      uuid,
		GroupID:   cluster[0].GroupID,
		Name:      name,
		Summary:   summary,
		CreatedAt: now,
	}
	candidates, err := g.buildMembershipEdges(cluster, community, now, opCommunityBuild)
	if err != nil {
		return nil, nil, err
	}
	edges := make([]models.CommunityMembershipEdge, 0, len(candidates))
	for _, candidate := range candidates {
		edges = append(edges, candidateToEdge(candidate))
	}
	return []models.CommunityNode{community}, edges, nil
}

// summarizeClusterPairwise folds the member summaries down to one: each
// round merges the first half with the second half pairwise under the
// fan-out bound, an odd trailing summary carries over, and the last
// remaining text truncates at a sentence boundary
// (community_operations.py:212-239).
func (g *GraphMemory) summarizeClusterPairwise(ctx context.Context, cluster []models.EntityNode) (string, error) {
	summaries := make([]string, len(cluster))
	for i, node := range cluster {
		summaries[i] = node.Summary
	}
	for len(summaries) > 1 {
		var carried string
		hasCarried := len(summaries)%2 == 1
		if hasCarried {
			carried = summaries[len(summaries)-1]
			summaries = summaries[:len(summaries)-1]
		}
		half := len(summaries) / 2
		merged, err := fanout.RunBounded(ctx, g.maxCoroutines, half, func(ctx context.Context, i int) (string, error) {
			return g.summarizePair(ctx, summaries[i], summaries[half+i])
		})
		if err != nil {
			return "", err
		}
		if hasCarried {
			merged = append(merged, carried)
		}
		summaries = merged
	}
	return truncateAtSentence(summaries[0], maxSummaryChars), nil
}

// summarizePair runs the summary-merge prompt at the default tier: the
// pinned call sites pass no model size, so community summaries stay off
// the small tier (community_operations.py:159-166).
func (g *GraphMemory) summarizePair(ctx context.Context, left, right string) (string, error) {
	system, user, err := prompts.RenderSummarizePair(prompts.SummarizePairInput{
		NodeSummaries: []prompts.NodeSummaryPair{
			{Summary: left},
			{Summary: right},
		},
	})
	if err != nil {
		return "", grapherr.QueryError(opCommunityBuild, err)
	}
	raw, err := g.generate(ctx, opCommunityBuild, llm.TierDefault, system, user, prompts.SummarySchema())
	if err != nil {
		return "", err
	}
	summary, err := prompts.ParseSummary(raw, g.logger)
	if err != nil {
		return "", err
	}
	return truncateAtSentence(summary, maxSummaryChars), nil
}

// communitySummaryName runs the summary-description prompt at the default
// tier (community_operations.py:187-194).
func (g *GraphMemory) communitySummaryName(ctx context.Context, summary string) (string, error) {
	system, user, err := prompts.RenderSummaryDescription(prompts.SummaryDescriptionInput{Summary: summary})
	if err != nil {
		return "", grapherr.QueryError(opCommunityBuild, err)
	}
	raw, err := g.generate(ctx, opCommunityBuild, llm.TierDefault, system, user, prompts.SummaryDescriptionSchema())
	if err != nil {
		return "", err
	}
	return prompts.ParseSummaryDescription(raw, g.logger)
}

// embedCommunityNames embeds every community name under the fan-out
// bound, the build path's pinned name-embedding stage
// (graphiti.py:1895-1899). Single-create text preparation applies: the
// newline-flattened name is the embedded text.
func (g *GraphMemory) embedCommunityNames(ctx context.Context, communities []models.CommunityNode) error {
	_, err := fanout.RunBounded(ctx, g.maxCoroutines, len(communities), func(ctx context.Context, i int) (struct{}, error) {
		return struct{}{}, embedCommunityName(ctx, g.emb, &communities[i])
	})
	return err
}

// embedCommunityName embeds one community name into name_embedding in
// place (nodes.py CommunityNode.generate_name_embedding).
func embedCommunityName(ctx context.Context, emb embedder.Embedder, community *models.CommunityNode) error {
	vectors, err := emb.EmbedBatch(ctx, []string{embedder.PrepareSingle(community.Name)})
	if err != nil {
		return classifyEmbedError(opCommunityEmbed, err)
	}
	if len(vectors) != 1 {
		return grapherr.NewValidationError(opCommunityEmbed, fmt.Sprintf(
			"the embedder returned %d vectors for the community name %q; exactly one is required",
			len(vectors), community.Name))
	}
	community.NameEmbedding = vectors[0]
	return nil
}

// Production communityQueries over the injected root driver. Every
// statement is fixed text with bound parameters dispatched through the
// shared view-gated path.

type rootCommunityQueries struct{ rootQueries }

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

func (q rootCommunityQueries) groupEntities(ctx context.Context, view *driver.GraphView, groupID string) ([]models.EntityNode, error) {
	rows, err := q.execViewQuery(ctx, view, opGroupEntities, qCommunityGroupEntities, map[string]any{
		"group_ids": []string{groupID},
	})
	if err != nil {
		return nil, err
	}
	nodes, err := entityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(opGroupEntities, err)
	}
	return nodes, nil
}

func (q rootCommunityQueries) neighborsWithCounts(ctx context.Context, view *driver.GraphView, groupID, nodeUUID string) ([]communityNeighbor, error) {
	rows, err := q.execViewQuery(ctx, view, opCommunityNeighbors, qCommunityNeighbors, map[string]any{
		"group_id": groupID,
		"uuid":     nodeUUID,
	})
	if err != nil {
		return nil, err
	}
	neighbors := make([]communityNeighbor, 0, len(rows))
	for i, row := range rows {
		count, err := rowInt(row, "count")
		if err != nil {
			return nil, grapherr.QueryError(opCommunityNeighbors, fmt.Errorf("row %d: %s", i, err.Error()))
		}
		neighbors = append(neighbors, communityNeighbor{
			NodeUUID:  rowStringDefault(row, "uuid"),
			EdgeCount: count,
		})
	}
	return neighbors, nil
}

func (q rootCommunityQueries) removeGroups(ctx context.Context, view *driver.GraphView, groupIDs []string) error {
	_, err := q.execViewQuery(ctx, view, opCommunityRemove, qCommunityRemove, map[string]any{
		"group_ids": groupIDs,
	})
	return err
}

func (q rootCommunityQueries) membershipCommunity(ctx context.Context, view *driver.GraphView, entityUUID string) (models.CommunityNode, bool, error) {
	rows, err := q.execViewQuery(ctx, view, opMembershipLookup, qMembershipCommunity, map[string]any{
		"entity_uuid": entityUUID,
	})
	if err != nil {
		return models.CommunityNode{}, false, err
	}
	return firstCommunityRow(opMembershipLookup, rows)
}

func (q rootCommunityQueries) neighborCommunities(ctx context.Context, view *driver.GraphView, entityUUID string) ([]models.CommunityNode, error) {
	rows, err := q.execViewQuery(ctx, view, opNeighborLookup, qNeighborCommunities, map[string]any{
		"entity_uuid": entityUUID,
	})
	if err != nil {
		return nil, err
	}
	communities, err := communityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(opNeighborLookup, err)
	}
	return communities, nil
}

func (q rootCommunityQueries) communityEndpointsLabeled(ctx context.Context, view *driver.GraphView, communityUUID, entityUUID string) (bool, error) {
	rows, err := q.execViewQuery(ctx, view, opCommunityEdgeMatch, qCommunityEndpointsLabeled, map[string]any{
		"community_uuid": communityUUID,
		"entity_uuid":    entityUUID,
	})
	if err != nil {
		return false, err
	}
	return len(rows) > 0, nil
}

func (q rootCommunityQueries) communityEndpointsUnlabeled(ctx context.Context, view *driver.GraphView, communityUUID, entityUUID string) (bool, error) {
	rows, err := q.execViewQuery(ctx, view, opCommunityEdgeMatch, qCommunityEndpointsUnlabeled, map[string]any{
		"community_uuid": communityUUID,
		"entity_uuid":    entityUUID,
	})
	if err != nil {
		return false, err
	}
	return len(rows) > 0, nil
}

func firstCommunityRow(op string, rows []map[string]any) (models.CommunityNode, bool, error) {
	communities, err := communityNodesFromRows(rows)
	if err != nil {
		return models.CommunityNode{}, false, grapherr.QueryError(op, err)
	}
	if len(communities) == 0 {
		return models.CommunityNode{}, false, nil
	}
	return communities[0], true, nil
}

// Row decoding for the fixed community queries.

func communityNodesFromRows(rows []map[string]any) ([]models.CommunityNode, error) {
	nodes := make([]models.CommunityNode, 0, len(rows))
	for i, row := range rows {
		createdAt, err := rowTime(row, "created_at")
		if err != nil {
			return nil, fmt.Errorf("community node row %d: %s", i, err.Error())
		}
		embedding, err := rowFloat32Vector(row, "name_embedding")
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

func rowFloat32Vector(row map[string]any, column string) ([]float32, error) {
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

func rowInt(row map[string]any, column string) (int, error) {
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
