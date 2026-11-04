package graphmemory

import (
	"context"
	"errors"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// opRemoveEpisodeScoped names the scoped removal. It lives here and not in
// the shared const block so parallel work on that file stays
// conflict-free.
const opRemoveEpisodeScoped = "remove-episode-scoped"

// SummaryRefreshState reports the derived-summary leg of one scoped
// removal. A removal with no surviving candidate entities is complete
// without running any rebuild.
type SummaryRefreshState string

const (
	SummaryRefreshComplete            SummaryRefreshState = "complete"
	SummaryRefreshIncompleteOrUnknown SummaryRefreshState = "incomplete-or-unknown"
)

// ScopedEpisodeRemovalResult carries only acknowledged cleanup counts.
// A partial or unknown cleanup never produces this result; it produces
// the typed unknown-outcome error instead, so callers can trust every
// count they see.
type ScopedEpisodeRemovalResult struct {
	EpisodeDeleted  int // 0 (resolved miss) or 1 (episode delete acknowledged)
	FactsDeleted    int // support emptied -> hard delete acknowledged
	FactsUpdated    int // support reduced but non-empty -> save acknowledged
	EntitiesDeleted int // orphaned under the retention rule -> delete acknowledged
	SummaryRefresh  SummaryRefreshState
}

// episodeRemovalHelpers widens the episode-helpers seam with the one
// operation only the scoped removal needs: the incident RELATES_TO read
// behind the retention rule. The kind-restricted deletes do NOT live here
// - they come from the shared deletion-predicates seam. Production rides
// the root driver; scripted tests install one combined fake (the same
// interface-upgrade pattern episodeHelpers uses).
type episodeRemovalHelpers interface {
	episodeHelpers
	incidentEntityEdges(ctx context.Context, view *driver.GraphView, nodeUUIDs []string) ([]models.EntityEdge, error)
}

// episodeRemovalHelpers resolves the removal seam: a queries seam that
// also carries the removal operations wins (the scripted tests install one
// combined fake), otherwise the root-backed production implementation
// serves the call.
func (g *GraphMemory) episodeRemovalHelpers() episodeRemovalHelpers {
	if helpers, ok := g.queries.(episodeRemovalHelpers); ok {
		return helpers
	}
	return removalRootHelpers{rootEpisodeHelpers{rootQueries{root: g.root}}}
}

// removalRootHelpers is the production removal seam over the injected
// root driver.
type removalRootHelpers struct{ rootEpisodeHelpers }

func (h removalRootHelpers) incidentEntityEdges(ctx context.Context, view *driver.GraphView, nodeUUIDs []string) ([]models.EntityEdge, error) {
	if len(nodeUUIDs) == 0 {
		return nil, nil
	}
	return view.Edges().GetIncidentByNodeUUIDs(ctx, nodeUUIDs)
}

// RemoveEpisodeScoped deletes one episode strictly inside one group's
// graph and repairs what the retention rules repair. groupID nil means
// the configured default group (the memory service always passes the
// canonical chat group explicitly); episodeUUID must be non-blank.
//
// Contract:
//   - missing / already-deleted / cross-chat target: the identical
//     completed zero-deletion result, no graph mutation, no model calls
//   - a genuine storage/query failure is an error, never a fake miss
//   - every failure from the first support update or destructive
//     statement onward returns the typed unknown-outcome error with no
//     counts; failures before that boundary are plain classified errors
//   - summary generation/embedding/save failures after acknowledged
//     cleanup surface as SummaryRefreshIncompleteOrUnknown on a
//     successful result, never as an error and never silently
//   - no relinking, watermark, community, or journal repair of any kind
func (g *GraphMemory) RemoveEpisodeScoped(ctx context.Context, groupID *string, episodeUUID string) (ScopedEpisodeRemovalResult, error) {
	const op = opRemoveEpisodeScoped
	ctx, release, err := g.beginOp(ctx, op)
	if err != nil {
		return ScopedEpisodeRemovalResult{}, err
	}
	defer release()

	if strings.TrimSpace(episodeUUID) == "" {
		return ScopedEpisodeRemovalResult{}, grapherr.NewValidationError(op,
			"the episode UUID is blank: pass the UUID of the episode to delete from the group")
	}
	view, err := g.resolveGroupScope(groupID)
	if err != nil {
		return ScopedEpisodeRemovalResult{}, err
	}
	repos := g.repos(ctx, view)
	helpers := g.episodeRemovalHelpers()
	predicates := g.deletionPredicates()
	var boundary dispatchBoundary
	zero := ScopedEpisodeRemovalResult{SummaryRefresh: SummaryRefreshComplete}

	// Every error return below routes through boundary.wrapFailure: below
	// the boundary it passes the original classified error through
	// unchanged, above it the unknown-outcome marker carries no counts. One
	// path, correct on both sides of the boundary.

	// Resolve: Episodic-only through the typed episode repository; the
	// group view makes cross-chat UUIDs simply not resolve, and only a
	// not-found miss maps to the zero result - a genuine failure never
	// masquerades as a miss.
	episode, err := repos.episodes.GetByUUID(ctx, episodeUUID)
	if driver.IsNotFound(err) {
		return zero, nil
	}
	if err != nil {
		return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episodeUUID, err)
	}

	// Plan (reads only; nothing dispatched yet). Support cleanup: edges
	// come from the episode's persisted attribution list; an edge the
	// episode does not attribute is skipped (stale list entry or
	// already-removed support), dropping the UUID leaves other supporters
	// -> update, no supporters left -> hard delete.
	stored, err := repos.edges.GetEntityEdgeByUUIDs(ctx, episode.EntityEdges)
	if err != nil {
		return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
	}
	var updateEdges, deleteEdges []models.EntityEdge
	for _, edge := range stored {
		if !slices.Contains(edge.Episodes, episode.UUID) {
			continue
		}
		edge.Episodes = slices.DeleteFunc(slices.Clone(edge.Episodes), func(uuid string) bool {
			return uuid == episode.UUID
		})
		if len(edge.Episodes) > 0 {
			updateEdges = append(updateEdges, edge)
		} else {
			deleteEdges = append(deleteEdges, edge)
		}
	}
	doomedEdgeUUIDs := make(map[string]struct{}, len(deleteEdges))
	for _, edge := range deleteEdges {
		doomedEdgeUUIDs[edge.UUID] = struct{}{}
	}

	// Candidates: the distinct entities the episode mentions. The retention
	// rule is evaluated against post-cleanup state: a node survives on a
	// mention from any distinct remaining episode, or - once no mentioner
	// remains - on any incident RELATES_TO edge this removal keeps.
	nodes, err := helpers.mentionedNodes(ctx, view, []string{episode.UUID})
	if err != nil {
		return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
	}
	nodes = distinctByUUID(nodes, nodeUUID)
	var deleteNodes, surviving []models.EntityNode
	for _, node := range nodes {
		mentioners, err := helpers.episodesByNode(ctx, view, node.UUID)
		if err != nil {
			return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
		}
		// Duplicate MENTIONS rows collapse BEFORE the mentioner test, so
		// repeated links from the removed episode alone never count as
		// independent support. The uuid keyer is written out because the
		// episode UUID parameter shadows the same-named helper here.
		distinct := distinctByUUID(mentioners, func(item models.EpisodicNode) string { return item.UUID })
		if hasRemainingMentioner(distinct, episode.UUID) {
			surviving = append(surviving, node)
			continue
		}
		incident, err := helpers.incidentEntityEdges(ctx, view, []string{node.UUID})
		if err != nil {
			return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
		}
		if hasRetainedIncidentEdge(incident, doomedEdgeUUIDs) {
			surviving = append(surviving, node)
			continue
		}
		deleteNodes = append(deleteNodes, node)
	}

	// Execute, pinned order: shared-edge saves, fact deletes, orphan node
	// deletes, the episode's detach delete, then survivor rebuilds. The
	// boundary crosses immediately before each dispatch (set-then-dispatch:
	// a failed dispatch still counts as possibly-begun).
	if len(updateEdges) > 0 {
		// The updates regain their fact embeddings first: store reads carry
		// no vectors and the save rejects a missing one. An embedding
		// failure dispatched nothing, so it stays a plain error through the
		// boundary pass-through.
		if err := g.embedEdgeFacts(ctx, op, updateEdges); err != nil {
			return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
		}
		boundary.Cross()
		if err := repos.edges.SaveEntityEdgeBatch(ctx, updateEdges); err != nil {
			return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
		}
	}
	if len(deleteEdges) > 0 {
		boundary.Cross()
		if err := predicates.deleteRelatesToEdges(ctx, view, edgeUUIDs(deleteEdges)); err != nil {
			return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
		}
	}
	if len(deleteNodes) > 0 {
		boundary.Cross()
		if err := helpers.deleteEntityNodes(ctx, view, nodeUUIDs(deleteNodes)); err != nil {
			return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
		}
	}
	boundary.Cross()
	if err := predicates.deleteEpisodicNode(ctx, view, episode.UUID); err != nil {
		return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
	}

	// Summaries: every survivor rebuilds directly through rebuildSummary
	// (never the swallowing wrapper), so a failure surfaces on the result
	// instead of vanishing. Each fan-out worker owns its slice slot, so the
	// plain []bool is race-free. A survivor with zero remaining episodes
	// still runs the rebuild: its loop body never runs, so the
	// reset-to-empty summary is persisted with no generation call.
	incomplete := make([]bool, len(surviving))
	_, fanErr := fanout.RunBounded(ctx, g.maxCoroutines, len(surviving), func(ctx context.Context, i int) (struct{}, error) {
		if err := g.rebuildSummary(ctx, view, repos, &surviving[i], episode.UUID); err != nil {
			incomplete[i] = true
			g.logger.WithString("op", op).
				WithString("node_uuid", surviving[i].UUID).
				WithString("episode_uuid", episode.UUID).
				WithError(err).
				Warn("entity summary rebuild after scoped episode removal failed; the acknowledged cleanup stands and the summary refresh is incomplete-or-unknown")
		}
		return struct{}{}, nil
	})
	result := ScopedEpisodeRemovalResult{
		EpisodeDeleted:  1,
		FactsDeleted:    len(deleteEdges),
		FactsUpdated:    len(updateEdges),
		EntitiesDeleted: len(deleteNodes),
		SummaryRefresh:  SummaryRefreshComplete,
	}
	if fanErr != nil || slices.Contains(incomplete, true) {
		result.SummaryRefresh = SummaryRefreshIncompleteOrUnknown
	}
	return result, nil
}

// hasRemainingMentioner reports whether any distinct episode other than the
// removed one still mentions the node. The caller collapses duplicate
// MENTIONS rows first, so repeated links from the removed episode alone
// never count as independent support.
func hasRemainingMentioner(mentioners []models.EpisodicNode, removedUUID string) bool {
	return slices.ContainsFunc(mentioners, func(mentioner models.EpisodicNode) bool {
		return mentioner.UUID != removedUUID
	})
}

// hasRetainedIncidentEdge reports whether any incident fact edge survives
// the planned cleanup: an edge this removal keeps - a support-reduced
// update or an edge it never touches - retains the node even with zero
// remaining mentioners.
func hasRetainedIncidentEdge(incident []models.EntityEdge, doomedUUIDs map[string]struct{}) bool {
	return slices.ContainsFunc(incident, func(edge models.EntityEdge) bool {
		_, doomed := doomedUUIDs[edge.UUID]
		return !doomed
	})
}

// ClassifyScopedRemoval maps a removal's (result, error) onto the shared
// outcome vocabulary for the port/adapter layers: nil error + complete
// summaries = completed; nil error + incomplete summaries =
// completed-with-warning; the unknown-outcome marker = partial-or-unknown;
// any other error = predispatch-failed.
func ClassifyScopedRemoval(res ScopedEpisodeRemovalResult, err error) MutationOutcome {
	if err != nil {
		if _, partial := errors.AsType[*PartialOrUnknownError](err); partial {
			return OutcomePartialOrUnknown
		}
		return OutcomePredispatchFailed
	}
	if res.SummaryRefresh == SummaryRefreshIncompleteOrUnknown {
		return OutcomeCompletedWithWarning
	}
	return OutcomeCompleted
}
