package search

import (
	"context"

	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// GroupScopeDeps resolves the dependency set of one public search for one
// graph of the call's group scope: a nil group ID is the no-filter scope
// (the configured group's graph), any other value that group's own graph
// key. Every retrieval and support seam of the returned Deps must be
// bound to that one graph's view, because the routing that selects the
// graph happens here, not inside the statements.
type GroupScopeDeps func(groupID *string) (Deps, error)

// EntryMultigraph runs one public search over the input's group scope,
// the port of the upstream decorator-scoped multigraph read. The
// no-filter scope - an empty group-ID list and the singleton [""] both
// normalize to it - runs once on the configured graph with the input
// unchanged. Any other list routes EACH requested group to its own graph,
// runs the full recipes there carrying that group's own ID (a group ID
// stays an in-graph property too), and merges the outcomes by list
// concatenation in group order. The recipes' UUID dedup runs per group,
// so a UUID living under two graphs appears once per group in the merged
// lists, exactly where upstream's concatenating decorator leaves it.
func EntryMultigraph(ctx context.Context, in SearchInput, depsFor GroupScopeDeps) (Results, error) {
	if depsFor == nil {
		return Results{}, grapherr.NewValidationError(opPublicSearch, "no group-scope dependency resolver was supplied: pass the factory that binds each requested group's graph view")
	}
	groupIDs := normalizeSearchGroups(in.GroupIDs)
	if groupIDs == nil {
		deps, err := depsFor(nil)
		if err != nil {
			return Results{}, err
		}
		return Entry(ctx, deps, in)
	}
	// Validate the whole list before any graph is touched, mirroring the
	// single-graph entry's front-loaded validation: a malformed ID fails
	// the call before per-group work dispatches anything.
	for _, groupID := range groupIDs {
		if err := models.ValidateGroupID(groupID); err != nil {
			return Results{}, err
		}
	}
	// Every group's dependency set resolves before dispatch: resolution
	// binds seams to a graph view without touching the graph itself, and
	// the resolved set both keeps the resolver single-threaded (the
	// GroupScopeDeps contract carries no concurrency guarantee) and
	// supplies the fan-out bound - every group shares the same configured
	// coroutine ceiling.
	deps := make([]Deps, len(groupIDs))
	for i, groupID := range groupIDs {
		resolved, err := depsFor(&groupID)
		if err != nil {
			return Results{}, err
		}
		deps[i] = resolved
	}
	// The group searches run under the bounded fan-out, mirroring the
	// upstream multigraph decorator's semaphore gather: each result lands
	// at its group's submission index, the first chronological error
	// fails the call once started groups finish - siblings are never
	// canceled - and the merge concatenates in group order.
	outcomes, err := fanout.RunBounded(ctx, deps[0].coroutines(), len(groupIDs), func(ctx context.Context, i int) (Results, error) {
		groupInput := in
		groupInput.GroupIDs = []string{groupIDs[i]}
		return Entry(ctx, deps[i], groupInput)
	})
	if err != nil {
		return Results{}, err
	}
	var merged Results
	for _, outcome := range outcomes {
		merged.extend(outcome)
	}
	return merged, nil
}

// extend concatenates another outcome's per-scope lists onto r: the
// decorator-scoped multigraph merge is raw concatenation, in group order.
func (r *Results) extend(other Results) {
	r.Edges = append(r.Edges, other.Edges...)
	r.EdgeScores = append(r.EdgeScores, other.EdgeScores...)
	r.Nodes = append(r.Nodes, other.Nodes...)
	r.NodeScores = append(r.NodeScores, other.NodeScores...)
	r.Episodes = append(r.Episodes, other.Episodes...)
	r.EpisodeScores = append(r.EpisodeScores, other.EpisodeScores...)
	r.Communities = append(r.Communities, other.Communities...)
	r.CommunityScores = append(r.CommunityScores, other.CommunityScores...)
	r.RerankTruncated = r.RerankTruncated || other.RerankTruncated
}
