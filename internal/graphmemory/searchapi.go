// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/metrics"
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

func (g *GraphMemory) Search(ctx context.Context, in search.SearchInput) (result search.Results, err error) {
	started := time.Now()
	defer func() {
		outcome := "results"
		if err != nil {
			outcome = "error"
		} else if len(result.Nodes) == 0 && len(result.Edges) == 0 && len(result.Episodes) == 0 && len(result.Communities) == 0 {
			outcome = "no_results"
		}
		metrics.GraphMemoryOperationDuration.WithLabelValues("search", outcome).Observe(time.Since(started).Seconds())
	}()
	ctx, release, err := g.beginOp(ctx, opSearch)
	if err != nil {
		return search.Results{}, err
	}
	defer release()
	return search.EntryMultigraph(ctx, in, g.searchGroupDeps)
}

// searchGroupDeps resolves the dependency set of one search scope over
// the storage scope that group routes to, with every retrieval and
// support seam bound to that one scope.
func (g *GraphMemory) searchGroupDeps(groupID *string) (search.Deps, error) {
	group, err := g.resolveGroup(groupID)
	if err != nil {
		return search.Deps{}, err
	}
	return g.searchDeps(group), nil
}

// searchDeps assembles the production dependency set of one public search
// from the selected backend's per-scope bundle: the searcher factory, the
// hydration reader, and the reranker support queries of that scope.
func (g *GraphMemory) searchDeps(group *string) search.Deps {
	scope := g.storage.Scope(group)
	return search.Deps{
		Searchers:  scope.searchers,
		Reader:     scope.reader,
		Embeddings: scope.embeddings,
		Distances:  scope.distances,
		Mentions:   scope.mentions,
		Embedder:   g.emb,
		// The backend's resolved vector dimension is the width every
		// stored and query vector must carry; threading it here lets the
		// search entry validate the generated query vector locally before
		// any dispatch. The composition-time Dimension() agreement cannot
		// see an embedder that answers wrong-width vectors.
		EmbeddingDimension: g.storage.VectorDimension(),
		Reranker:           g.ce,
		MaxCoroutines:      g.maxCoroutines,
	}
}
