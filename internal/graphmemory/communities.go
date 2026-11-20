// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"
	"fmt"
	"maps"
	"slices"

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
)

// buildCommunities runs label propagation over the group's entity graph
// and creates community nodes and HAS_MEMBER edges, returning the
// built-but-UNSAVED values (save order belongs to the wrapper).
//
// Propagation is serial by contract, deliberately outside the fan-out
// bounds every sibling pipeline stage uses. Summary generation mirrors
// the pinned parallelism: per-cluster builds and per-round summary-pair
// merges run through the bounded fan-out.
func (g *GraphMemory) buildCommunities(ctx context.Context, bound boundStorage) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	nodes, err := bound.ops.community.GroupEntities(ctx)
	if err != nil {
		return nil, nil, err
	}
	if len(nodes) == 0 {
		return nil, nil, nil
	}

	// The neighbor projection is one query per node on purpose; batching
	// it into an aggregate would abandon the pinned shape.
	projection := make(map[string][]NeighborCount, len(nodes))
	order := make([]string, 0, len(nodes))
	for _, node := range nodes {
		neighbors, err := bound.ops.community.NeighborsWithCounts(ctx, node.UUID)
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

	hydrated, err := fanout.RunBounded(ctx, g.maxCoroutines, len(clusters), func(ctx context.Context, i int) ([]models.EntityNode, error) {
		return bound.ops.entities.GetByUUIDs(ctx, clusters[i])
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
// group rebuilds end to end through its own bound storage (build, name
// embeddings, node saves, edge saves) and the per-group results
// concatenate in requested group order. The exported BuildCommunities
// (episode-helpers task) delegates here per group.
//
// An empty group list is a no-op: this surface is group-scoped, and the
// upstream whole-graph form (group_ids=None) is not reachable through it.
func (g *GraphMemory) buildAndSaveCommunities(ctx context.Context, groupIDs []string) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	if len(groupIDs) == 0 {
		return nil, nil, nil
	}
	for _, groupID := range groupIDs {
		bound, err := g.bound(ctx, &groupID)
		if err != nil {
			return nil, nil, err
		}
		if err := bound.ops.community.RemoveGroups(ctx); err != nil {
			return nil, nil, err
		}
	}

	var communities []models.CommunityNode
	var edges []models.CommunityMembershipEdge
	for _, groupID := range groupIDs {
		bound, err := g.bound(ctx, &groupID)
		if err != nil {
			return nil, nil, err
		}
		groupNodes, groupEdges, err := g.buildCommunities(ctx, bound)
		if err != nil {
			return nil, nil, err
		}
		// The save phase keeps each group's batch paired with its own
		// binding: repositories persist through the operation set they
		// were built from and never reroute by the model's GroupID, so a
		// borrowed binding would land another group's communities in the
		// wrong graph.
		if err := g.embedCommunityNames(ctx, groupNodes); err != nil {
			return nil, nil, err
		}
		if len(groupNodes) > 0 {
			if err := bound.ops.communities.SaveBatch(ctx, groupNodes); err != nil {
				return nil, nil, err
			}
		}
		saved, err := g.saveMembershipEdges(ctx, bound, membershipCandidates(groupEdges))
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
func (g *GraphMemory) updateCommunitiesForEpisode(ctx context.Context, bound boundStorage, episode *models.EpisodicNode, nodes []models.EntityNode) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	if len(nodes) == 0 {
		return nil, nil, nil
	}
	results, err := fanout.RunBounded(ctx, g.maxCoroutines, len(nodes), func(ctx context.Context, i int) (communityUpdate, error) {
		return g.updateCommunityForNode(ctx, bound, nodes[i])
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
func (g *GraphMemory) updateCommunityForNode(ctx context.Context, bound boundStorage, entity models.EntityNode) (communityUpdate, error) {
	community, isNew, err := g.determineEntityCommunity(ctx, bound, entity.UUID)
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
		saved, err := g.saveMembershipEdges(ctx, bound, candidates)
		if err != nil {
			return communityUpdate{}, err
		}
		edges = saved
	}

	if err := embedCommunityName(ctx, g.emb, &community); err != nil {
		return communityUpdate{}, err
	}
	if err := bound.ops.communities.SaveBatch(ctx, []models.CommunityNode{community}); err != nil {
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
func (g *GraphMemory) determineEntityCommunity(ctx context.Context, bound boundStorage, entityUUID string) (models.CommunityNode, bool, error) {
	community, found, err := bound.ops.community.MembershipCommunity(ctx, entityUUID)
	if err != nil {
		return models.CommunityNode{}, false, err
	}
	if found {
		return community, false, nil
	}

	neighbors, err := bound.ops.community.NeighborCommunities(ctx, entityUUID)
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
func labelPropagation(ctx context.Context, order []string, projection map[string][]NeighborCount) ([][]string, error) {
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
