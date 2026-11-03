package memory

import (
	"context"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// EnginePort is the narrow engine surface the memory service consumes:
// episode creation with the caller's UUID and mutation-boundary hook,
// search, episode retrieval, group-scoped single-edge deletion, and
// group-scoped node hydration. Satisfied structurally by
// *graphmemory.GraphMemory; scripted fakes in tests implement exactly
// this. Search stays recipe-blind here: the port exposes no recipe or
// reranking choice, so only RRF recipes are reachable through it.
type EnginePort interface {
	AddEpisode(ctx context.Context, req graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error)
	Search(ctx context.Context, in search.SearchInput) (search.Results, error)
	RetrieveEpisodes(ctx context.Context, f graphmemory.EpisodeFilter) ([]models.EpisodicNode, error)
	DeleteEntityEdge(ctx context.Context, groupID *string, edgeUUID string) (graphmemory.DeleteEntityEdgeResult, error)
	GetNodesByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error)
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

func (a engineAdapter) GetNodesByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error) {
	return a.g.GetNodesByUUIDs(ctx, groupID, uuids)
}
