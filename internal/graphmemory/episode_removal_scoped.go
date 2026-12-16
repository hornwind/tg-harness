package graphmemory

import (
	"context"
	"errors"
	"slices"
	"strings"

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
	SummaryRefreshStaleKept           SummaryRefreshState = "stale-kept"
	SummaryRefreshStaleAndIncomplete  SummaryRefreshState = "stale-and-incomplete"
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
//   - an error carrying a true KnownNoMutation proof on the first
//     operation before any write is acknowledged is returned as that same
//     classified error, never as an unknown outcome
//   - summary generation/embedding/save failures after acknowledged
//     cleanup surface as a non-complete summary refresh on a successful
//     result, never as an error and never silently; a survivor that
//     kept its prior summary is reported the same way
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
	bound, err := g.bound(ctx, groupID)
	if err != nil {
		return ScopedEpisodeRemovalResult{}, err
	}
	var boundary dispatchBoundary
	mutationAcknowledged := false
	zero := ScopedEpisodeRemovalResult{SummaryRefresh: SummaryRefreshComplete}

	// Planning and pre-dispatch failures route through boundary.wrapFailure:
	// before the boundary it passes the original classified error through
	// unchanged. Each dispatch leg reports its result through
	// dispatchCompletion, which honors a proven no-write first-call refusal
	// but treats any other failure, and any later refusal after an
	// acknowledged write, as an unknown outcome.

	// Resolve: Episodic-only through the typed episode repository; the
	// group view makes cross-chat UUIDs simply not resolve, and only a
	// not-found miss maps to the zero result - a genuine failure never
	// masquerades as a miss.
	episode, err := bound.ops.episodes.GetByUUID(ctx, episodeUUID)
	if isNotFound(err) {
		return zero, nil
	}
	if err != nil {
		return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episodeUUID, err)
	}
	dispatchCompletion := func(err error) error {
		if err != nil {
			var marked knownNoMutation
			if !mutationAcknowledged && errors.As(err, &marked) && marked.KnownNoMutation() {
				return err
			}
			boundary.Cross()
			return boundary.wrapFailure(op, episode.UUID, err)
		}
		mutationAcknowledged = true
		boundary.Cross()
		return nil
	}

	// Plan (reads only; nothing dispatched yet). Support cleanup: edges
	// come from the episode's persisted attribution list; an edge the
	// episode does not attribute is skipped (stale list entry or
	// already-removed support), dropping the UUID leaves other supporters
	// -> update, no supporters left -> hard delete.
	stored, err := bound.ops.edges.GetEntityEdgeByUUIDs(ctx, episode.EntityEdges)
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
	nodes, err := bound.ops.helpers.MentionedNodes(ctx, []string{episode.UUID})
	if err != nil {
		return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
	}
	nodes = distinctByUUID(nodes, nodeUUID)
	var deleteNodes, surviving []models.EntityNode
	for _, node := range nodes {
		mentioners, err := bound.ops.helpers.EpisodesByNode(ctx, node.UUID)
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
		incident, err := bound.ops.removal.IncidentEntityEdges(ctx, []string{node.UUID})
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
	// deletes, the episode's detach delete, then survivor rebuilds. Each
	// leg reports its result through dispatchCompletion so a failure is
	// classified after the outcome is known.
	if len(updateEdges) > 0 {
		// The updates regain their fact embeddings first: store reads carry
		// no vectors and the save rejects a missing one. An embedding
		// failure dispatched nothing, so it stays a plain error through the
		// boundary pass-through.
		if err := g.embedEdgeFacts(ctx, op, updateEdges); err != nil {
			return ScopedEpisodeRemovalResult{}, boundary.wrapFailure(op, episode.UUID, err)
		}
		if err := dispatchCompletion(bound.ops.edges.SaveEntityEdgeBatch(ctx, updateEdges)); err != nil {
			return ScopedEpisodeRemovalResult{}, err
		}
	}
	if len(deleteEdges) > 0 {
		if err := dispatchCompletion(bound.ops.deletion.DeleteRelatesToEdges(ctx, edgeUUIDs(deleteEdges))); err != nil {
			return ScopedEpisodeRemovalResult{}, err
		}
	}
	if len(deleteNodes) > 0 {
		if err := dispatchCompletion(bound.ops.helpers.DeleteEntityNodes(ctx, nodeUUIDs(deleteNodes))); err != nil {
			return ScopedEpisodeRemovalResult{}, err
		}
	}
	if err := dispatchCompletion(bound.ops.deletion.DeleteEpisodicNode(ctx, episode.UUID)); err != nil {
		return ScopedEpisodeRemovalResult{}, err
	}

	// Summaries: every survivor is rebuilt through rebuildSummary directly
	// (never the swallowing wrapper), so a failure surfaces on the result
	// instead of vanishing. Each fan-out worker records its own outcome in
	// its own slot, so the slice is race-free. A survivor with zero
	// remaining episodes keeps the summary it already carries, which may
	// still reference the deleted episode: nothing is reset, generated,
	// re-embedded or saved, and the retained summary is reported as
	// stale-kept, or as stale-and-incomplete when another survivor failed
	// or never ran. A survivor whose every batch was a prompt-licensed skip
	// contributes the same stale-kept outcome when it had a non-empty prior
	// summary and nothing at all when the prior summary was empty; a failed
	// batch contributes the incomplete outcome.
	outcomes := make([]summaryOutcome, len(surviving))
	_, fanErr := fanout.RunBounded(ctx, g.maxCoroutines, len(surviving), func(ctx context.Context, i int) (struct{}, error) {
		outcome, err := g.rebuildSummary(ctx, bound, &surviving[i], episode.UUID)
		outcomes[i] = outcome
		if err != nil {
			g.logger.WithString("op", op).
				WithString("node_uuid", surviving[i].UUID).
				WithString("episode_uuid", episode.UUID).
				WithError(err).
				Warn("entity summary rebuild after scoped episode removal failed; the acknowledged cleanup stands and the summary refresh is incomplete")
		}
		return struct{}{}, nil
	})
	result := ScopedEpisodeRemovalResult{
		EpisodeDeleted:  1,
		FactsDeleted:    len(deleteEdges),
		FactsUpdated:    len(updateEdges),
		EntitiesDeleted: len(deleteNodes),
		SummaryRefresh:  aggregateSummaryRefresh(outcomes, fanErr),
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

// aggregateSummaryRefresh folds one removal's per-survivor outcomes into
// the durable summary-refresh state. A removal with no survivors is
// complete: there is no summary leg. fanErr means the fan-out stopped
// submitting, so survivors it never reached keep the incomplete zero value
// and the aggregate can never claim completeness for them.
func aggregateSummaryRefresh(outcomes []summaryOutcome, fanErr error) SummaryRefreshState {
	if len(outcomes) == 0 {
		return SummaryRefreshComplete
	}
	incomplete := fanErr != nil
	stale := false
	for _, outcome := range outcomes {
		if outcome == summaryOutcomeIncomplete {
			incomplete = true
		}
		if outcome == summaryOutcomeKeptPrior {
			stale = true
		}
	}
	switch {
	case stale && incomplete:
		return SummaryRefreshStaleAndIncomplete
	case incomplete:
		return SummaryRefreshIncompleteOrUnknown
	case stale:
		return SummaryRefreshStaleKept
	default:
		return SummaryRefreshComplete
	}
}

// ClassifyScopedRemoval maps a removal's (result, error) onto the shared
// outcome vocabulary for the port/adapter layers. An error carrying the
// unknown-outcome marker is partial-or-unknown; any other error is
// predispatch-failed. Without an error, only a complete summary refresh
// is completed. Incomplete-or-unknown, stale-kept, and
// stale-and-incomplete map to completed-with-warning, because none of
// them certifies that every surviving summary is fresh.
func ClassifyScopedRemoval(res ScopedEpisodeRemovalResult, err error) MutationOutcome {
	if err != nil {
		if _, partial := errors.AsType[*PartialOrUnknownError](err); partial {
			return OutcomePartialOrUnknown
		}
		return OutcomePredispatchFailed
	}
	// Every non-complete state is a warning, including one this build does
	// not recognize: the state field is durable, the classification is not.
	if res.SummaryRefresh != SummaryRefreshComplete {
		return OutcomeCompletedWithWarning
	}
	return OutcomeCompleted
}
