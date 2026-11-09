package memory

import (
	"context"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// EnginePort is the narrow engine surface the memory service consumes:
// episode creation with the caller's UUID and mutation-boundary hook,
// search, episode retrieval, group-scoped single-edge deletion,
// group-scoped single-node removal, group-scoped node hydration,
// group-scoped batch episode association lookup, group-scoped episode
// removal with typed cleanup outcomes, and scoped episode-less triplet
// addition. Bridged to
// *graphmemory.GraphMemory by NewEngineAdapter (port method names differ
// from the engine helper names, so only the adapter satisfies this
// interface); scripted fakes in tests implement exactly this. Search
// stays recipe-blind here: the port exposes no recipe or reranking
// choice, so only RRF recipes are reachable through it.
type EnginePort interface {
	AddEpisode(ctx context.Context, req graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error)
	Search(ctx context.Context, in search.SearchInput) (search.Results, error)
	RetrieveEpisodes(ctx context.Context, f graphmemory.EpisodeFilter) ([]models.EpisodicNode, error)
	DeleteEntityEdge(ctx context.Context, groupID *string, edgeUUID string) (graphmemory.DeleteEntityEdgeResult, error)
	// Scoped single-node removal: a support-free node is deleted together with
	// every remaining incident edge, including a membership edge; a node any
	// episode still mentions, or that any RELATES_TO fact edge still touches, is
	// refused with no mutation; a missing or foreign-group UUID returns zero
	// without an error. A confirmed no-mutation storage refusal arrives as a
	// plain classified error; an unknown post-dispatch outcome arrives as
	// *graphmemory.PartialOrUnknownError. The group is always the derived chat
	// group, never caller input.
	DeleteEntityNode(ctx context.Context, groupID string, nodeUUID string) (graphmemory.DeleteEntityNodeResult, error)
	GetNodesByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error)
	// Scoped episode association read: episodes absent from the group
	// are omitted; storage failures are errors.
	GetEpisodeEntities(ctx context.Context, groupID string, episodeUUIDs []string) (graphmemory.EpisodeContents, error)
	// Scoped episode removal: a resolved miss returns the zero counts
	// with SummaryRefreshComplete; partial or unknown cleanup returns
	// the engine's typed error. An acknowledged removal carries the
	// aggregate summary-refresh state: complete means every survivor was
	// executed and either rebuilt from its remaining episodes or had an
	// empty prior summary; a survivor the fan-out never reached counts as
	// incomplete even when its prior summary was empty; stale-kept and
	// stale-and-incomplete mean a survivor kept its prior summary, which
	// may still reference the deleted episode; incomplete-or-unknown means
	// a survivor failed or never ran and none kept prior content.
	DeleteEpisode(ctx context.Context, groupID *string, episodeUUID string) (graphmemory.ScopedEpisodeRemovalResult, error)
	// Scoped episode-less triplet write carrying its typed outcome.
	AddTriplet(ctx context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error)
}

// engineAdapter binds the concrete engine to the port. Construction
// passes no reranking configuration, so only RRF recipes are ever
// reachable through the adapter.
type engineAdapter struct {
	g *graphmemory.GraphMemory
}

// NewEngineAdapter wraps one engine instance as the service's EnginePort.
func NewEngineAdapter(g *graphmemory.GraphMemory) EnginePort {
	return engineAdapter{g: g}
}

func (a engineAdapter) AddEpisode(ctx context.Context, req graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	return a.g.AddEpisode(ctx, req)
}

func (a engineAdapter) Search(ctx context.Context, in search.SearchInput) (search.Results, error) {
	return a.g.Search(ctx, in)
}

func (a engineAdapter) RetrieveEpisodes(ctx context.Context, f graphmemory.EpisodeFilter) ([]models.EpisodicNode, error) {
	return a.g.RetrieveEpisodes(ctx, f)
}

func (a engineAdapter) DeleteEntityEdge(ctx context.Context, groupID *string, edgeUUID string) (graphmemory.DeleteEntityEdgeResult, error) {
	return a.g.DeleteEntityEdge(ctx, groupID, edgeUUID)
}

func (a engineAdapter) DeleteEntityNode(ctx context.Context, groupID string, nodeUUID string) (graphmemory.DeleteEntityNodeResult, error) {
	return a.g.DeleteEntityNode(ctx, &groupID, nodeUUID)
}

func (a engineAdapter) GetNodesByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error) {
	return a.g.GetNodesByUUIDs(ctx, groupID, uuids)
}

func (a engineAdapter) GetEpisodeEntities(ctx context.Context, groupID string, episodeUUIDs []string) (graphmemory.EpisodeContents, error) {
	return a.g.GetNodesAndEdgesByEpisodeUUIDs(ctx, groupID, episodeUUIDs)
}

func (a engineAdapter) DeleteEpisode(ctx context.Context, groupID *string, episodeUUID string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	return a.g.RemoveEpisodeScoped(ctx, groupID, episodeUUID)
}

func (a engineAdapter) AddTriplet(ctx context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	return a.g.AddTripletScoped(ctx, in)
}
