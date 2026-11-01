// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Search runs one recipes-based search (the port of the upstream search_
// driver call) with the input's group-ID list as graph-scope routing: an
// empty list and the singleton [""] both mean "no group supplied", so the
// search runs unfiltered on the configured group's graph; any other list
// routes EACH requested group to its own graph key ("_" names the default
// graph's group), runs the recipes per group and merges by list
// concatenation in group order. Group IDs stay in-graph properties too,
// so each per-group run also applies its own group's membership
// conditions. Data ingested under the explicit empty graph key stays
// unreachable from search: the singleton [""] means "no filter", never
// the empty key.
const opSearch = "public-search"

func (g *GraphMemory) Search(ctx context.Context, in search.SearchInput) (search.Results, error) {
	ctx, release, err := g.beginOp(ctx, opSearch)
	if err != nil {
		return search.Results{}, err
	}
	defer release()
	return search.EntryMultigraph(ctx, in, g.searchGroupDeps)
}

// searchGroupDeps resolves the dependency set of one search scope over
// the graph that scope routes to, with every retrieval and support seam
// bound to that one graph's view.
func (g *GraphMemory) searchGroupDeps(groupID *string) (search.Deps, error) {
	view, err := g.searchView(groupID)
	if err != nil {
		return search.Deps{}, err
	}
	return g.searchDeps(view)
}

// searchView resolves the graph view one search scope runs on: nil is the
// no-filter scope on the CONFIGURED group's graph, while "_" and every
// other supplied group route to their own graph key ("_" names the
// default graph's group, distinct from the configured group).
func (g *GraphMemory) searchView(groupID *string) (*driver.GraphView, error) {
	return g.resolveGroupScope(groupID)
}

// searchDeps assembles the production dependency set of one public search
// over the borrowed view: the shared searcher factory plus the reranker
// support queries, all dispatching through the root driver with readiness
// gated by the view.
func (g *GraphMemory) searchDeps(view *driver.GraphView) (search.Deps, error) {
	exec := searchExecutor{root: g.root}
	searchers, err := search.NewProductionScopeSearchers(exec, view, g.root.RelationshipVectorSupported)
	if err != nil {
		return search.Deps{}, err
	}
	embeddings, err := search.NewProductionEmbeddings(exec, view)
	if err != nil {
		return search.Deps{}, err
	}
	distances, err := search.NewProductionDistances(exec, view)
	if err != nil {
		return search.Deps{}, err
	}
	mentions, err := search.NewProductionMentions(exec, view)
	if err != nil {
		return search.Deps{}, err
	}
	return search.Deps{
		Searchers:  searchers,
		Reader:     viewReader{view: view},
		Embeddings: embeddings,
		Distances:  distances,
		Mentions:   mentions,
		Embedder:   g.emb,
		// The root's explicit vector dimension is the width every stored
		// and query vector must carry; threading it here lets the search
		// entry validate the generated query vector locally before any
		// dispatch. The composition-time Dimension() agreement cannot see
		// an embedder that answers wrong-width vectors.
		EmbeddingDimension: g.root.VectorDimension(),
		Reranker:           g.ce,
		MaxCoroutines:      g.maxCoroutines,
	}, nil
}

// viewReader hydrates candidate UUIDs through the driver's typed
// repositories over the search's view. The repositories' read projections
// omit the stored vectors; the MMR paths load those through the embedding
// reader instead.
type viewReader struct {
	view *driver.GraphView
}

func (r viewReader) EdgesByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error) {
	return r.view.Edges().GetEntityEdgeByUUIDs(ctx, uuids)
}

func (r viewReader) NodesByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error) {
	return r.view.EntityNodes().GetByUUIDs(ctx, uuids)
}

func (r viewReader) CommunitiesByUUIDs(ctx context.Context, uuids []string) ([]models.CommunityNode, error) {
	return r.view.Communities().GetByUUIDs(ctx, uuids)
}

func (r viewReader) EpisodesByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error) {
	return r.view.Episodes().GetByUUIDs(ctx, uuids)
}
