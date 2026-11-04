package graphmemory

import (
	"context"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// opEpisodeContentsByUUIDs names the scoped batch read. It lives here and
// not in the shared const block so parallel work on that file stays
// conflict-free.
const opEpisodeContentsByUUIDs = "episode-contents-by-uuids"

// GetNodesAndEdgesByEpisodeUUIDs returns the union of entities and fact
// edges associated with the given episodes, resolved strictly inside
// groupID's graph. Entities come from the episodes' MENTIONS links, fact
// edges from the episodes' persisted EntityEdges references. Records of
// each kind are unioned and deduplicated by UUID, in first-seen order;
// callers that need sorted output sort after this return.
//
// Semantics:
//   - episodes absent from the group (missing, already deleted, or stored
//     under another chat's graph key) are omitted without error; the batch
//     episode read tolerates absent UUIDs
//   - edge UUIDs referenced by an episode but absent from the store
//     (stale references) are omitted without error
//   - MENTIONS links whose entity node no longer exists are omitted (the
//     store-side traversal only matches existing Entity nodes)
//   - a genuine storage or query failure on any leg fails the whole call;
//     it is never reported as an empty result
//
// groupID must be the caller's trusted chat group; an invalid group ID is
// a validation error before any dispatch. UUID syntax validation belongs
// to the calling layer, mirroring the edge-delete helper, which likewise
// leaves UUID validation to its caller. An empty episodeUUIDs list returns
// an empty result with zero dispatches. No mutation runs on this path.
func (g *GraphMemory) GetNodesAndEdgesByEpisodeUUIDs(ctx context.Context, groupID string, episodeUUIDs []string) (EpisodeContents, error) {
	ctx, release, err := g.beginOp(ctx, opEpisodeContentsByUUIDs)
	if err != nil {
		return EpisodeContents{}, err
	}
	defer release()

	if len(episodeUUIDs) == 0 {
		return EpisodeContents{}, nil
	}
	view, err := g.resolveGroupScope(&groupID)
	if err != nil {
		return EpisodeContents{}, err
	}
	repos := g.repos(ctx, view)

	// Resolve the episodes that exist in this group only: the batch read
	// treats absent UUIDs as data, not errors. The store returns one row
	// per requested UUID, so a duplicated input UUID yields duplicated
	// rows here; collapse them so every later leg sees each episode once.
	found, err := repos.episodes.GetByUUIDs(ctx, episodeUUIDs)
	if err != nil {
		return EpisodeContents{}, err
	}
	found = distinctByUUID(found, episodeUUID)

	// Union the fact-edge references before dispatching: the edge read
	// passes its UUID list verbatim, so an edge shared by two episodes
	// would come back twice without a client-side set. Collecting in
	// first-seen order keeps the dispatched list deterministic.
	seenEdges := make(map[string]struct{})
	var edgeUUIDs []string
	for _, episode := range found {
		for _, uuid := range episode.EntityEdges {
			if _, duplicate := seenEdges[uuid]; duplicate {
				continue
			}
			seenEdges[uuid] = struct{}{}
			edgeUUIDs = append(edgeUUIDs, uuid)
		}
	}
	var edges []models.EntityEdge
	if len(edgeUUIDs) > 0 {
		edges, err = repos.edges.GetEntityEdgeByUUIDs(ctx, edgeUUIDs)
		if err != nil {
			return EpisodeContents{}, err
		}
		edges = distinctByUUID(edges, func(edge models.EntityEdge) string { return edge.UUID })
	}

	// One MENTIONS traversal for the whole batch, over exactly the found
	// episodes: missing episodes are filtered out here, never dispatched.
	// The traversal returns raw duplicate rows; collapse by node UUID.
	var nodes []models.EntityNode
	if len(found) > 0 {
		foundUUIDs := make([]string, len(found))
		for i, episode := range found {
			foundUUIDs[i] = episode.UUID
		}
		nodes, err = g.episodeHelpers().mentionedNodes(ctx, view, foundUUIDs)
		if err != nil {
			return EpisodeContents{}, err
		}
		nodes = distinctByUUID(nodes, nodeUUID)
	}
	return EpisodeContents{Nodes: nodes, Edges: edges}, nil
}
