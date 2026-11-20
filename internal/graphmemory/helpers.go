// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

const (
	opRemoveEpisode    = "remove-episode"
	opAddTriplet       = "add-triplet"
	opRetrieveEpisodes = "retrieve-episodes"
	opEpisodeContents  = "nodes-and-edges-by-episode"
	opBuildCommunities = "build-communities"
	opRebuildSummary   = "rebuild-node-summary"
	opDeleteEntityEdge = "delete-entity-edge"
	opNodesByUUIDs     = "nodes-by-uuids"
)

// summaryRebuildBatchSize mirrors SUMMARY_REBUILD_BATCH_SIZE
// (graphiti.py:139): after an episode removal, each surviving node rebuilds
// its summary over its remaining episodes in episode batches of ten.
const summaryRebuildBatchSize = 10

// episodeWindowDefault mirrors EPISODE_WINDOW_LEN = 3
// (graph_data_operations.py:29): the retrieve window used when the caller
// supplies none.
const episodeWindowDefault = 3

// RemoveEpisode deletes one episode and its attribution edges, then
// repairs what the pinned baseline repairs. The repair is deliberately
// partial: incident NEXT_EPISODE and HAS_EPISODE edges die with the
// episode's detach delete and the chain is never relinked, saga
// first/last-episode watermarks keep referencing the removed episode, and
// communities are left untouched. Callers needing continuity own the
// compensation.
func (g *GraphMemory) RemoveEpisode(ctx context.Context, episodeUUID string) error {
	const op = opRemoveEpisode
	ctx, release, err := g.beginOp(ctx, op)
	if err != nil {
		return err
	}
	defer release()

	bound, err := g.bound(ctx, nil)
	if err != nil {
		return err
	}

	episode, err := bound.ops.episodes.GetByUUID(ctx, episodeUUID)
	if err != nil {
		return err
	}

	// The candidate edges come from the episode's persisted entity-edge
	// UUID list, not a graph traversal, and only edges this episode
	// attributes are touched: dropping the UUID leaves other supporters ->
	// update; no supporters left -> hard delete.
	stored, err := bound.ops.edges.GetEntityEdgeByUUIDs(ctx, episode.EntityEdges)
	if err != nil {
		return err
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

	// A node mentioned only by this episode dies with it; the count query
	// runs before the episode delete, so this episode's MENTIONS edge is
	// still part of the count. The DISTINCT collapse keeps one entry per
	// node no matter how many MENTIONS edges name it.
	nodes, err := bound.ops.helpers.MentionedNodes(ctx, []string{episode.UUID})
	if err != nil {
		return err
	}
	nodes = distinctByUUID(nodes, nodeUUID)
	deleted := make(map[string]struct{}, len(nodes))
	var deleteNodes []models.EntityNode
	for _, node := range nodes {
		count, err := bound.ops.helpers.NodeEpisodeCount(ctx, node.UUID)
		if err != nil {
			return err
		}
		if count == 1 {
			deleted[node.UUID] = struct{}{}
			deleteNodes = append(deleteNodes, node)
		}
	}
	surviving := make([]models.EntityNode, 0, len(nodes))
	for _, node := range nodes {
		if _, gone := deleted[node.UUID]; !gone {
			surviving = append(surviving, node)
		}
	}

	// Shared edges first: the attribution list has already dropped this
	// episode, the fact embedding is regenerated (store reads carry none,
	// and the save rejects a missing vector), then the edge is saved. The
	// orphaned edges are HARD-deleted next - no invalid_at exists anywhere
	// in the remove path - followed by the only-this-episode nodes and the
	// episode's own detach delete, which also kills the incident MENTIONS,
	// NEXT_EPISODE and HAS_EPISODE edges.
	if len(updateEdges) > 0 {
		if err := g.embedEdgeFacts(ctx, op, updateEdges); err != nil {
			return err
		}
		if err := bound.ops.edges.SaveEntityEdgeBatch(ctx, updateEdges); err != nil {
			return err
		}
	}
	if err := bound.ops.helpers.DeleteEntityEdges(ctx, edgeUUIDs(deleteEdges)); err != nil {
		return err
	}
	if err := bound.ops.helpers.DeleteEntityNodes(ctx, nodeUUIDs(deleteNodes)); err != nil {
		return err
	}
	if err := bound.ops.helpers.DeleteEpisode(ctx, episode.UUID); err != nil {
		return err
	}

	// Surviving nodes rebuild their summaries from the episodes that still
	// mention them, one node per fan-out slot. The rebuild failure
	// contract is pinned: the failure is swallowed per node and never
	// fails the removal, so the fan-out's own error (possible only from
	// cancellation, since the worker cannot fail) is discarded with it.
	_, _ = fanout.RunBounded(ctx, g.maxCoroutines, len(surviving), func(ctx context.Context, i int) (struct{}, error) {
		g.rebuildNodeSummaryAfterRemoval(ctx, bound, &surviving[i], episode.UUID)
		return struct{}{}, nil
	})
	return nil
}

func edgeUUIDs(edges []models.EntityEdge) []string {
	uuids := make([]string, len(edges))
	for i, edge := range edges {
		uuids[i] = edge.UUID
	}
	return uuids
}

func nodeUUIDs(nodes []models.EntityNode) []string {
	uuids := make([]string, len(nodes))
	for i, node := range nodes {
		uuids[i] = node.UUID
	}
	return uuids
}

// rebuildNodeSummaryAfterRemoval rewrites one surviving node's summary
// from the episodes that still mention it. A node with no episode left
// keeps the summary it already carries, and that kept-prior outcome is
// deliberately ignored here: the unscoped removal reports no summary
// state, returns no error for it, and performs no write. Any failure
// restores the node's prior summary in memory, logs, and leaves the
// removal succeeding. A failure before the save dispatch leaves storage
// untouched; a save that was dispatched but never acknowledged may have
// committed, and the restoration here is in memory only - it neither
// undoes nor disproves a remote write.
func (g *GraphMemory) rebuildNodeSummaryAfterRemoval(ctx context.Context, bound boundStorage, node *models.EntityNode, removedEpisodeUUID string) {
	const op = opRebuildSummary
	prior := node.Summary
	if _, err := g.rebuildSummary(ctx, bound, node, removedEpisodeUUID); err != nil {
		node.Summary = prior
		g.logger.WithString("op", op).
			WithString("node_uuid", node.UUID).
			WithString("episode_uuid", removedEpisodeUUID).
			WithError(err).
			Warn("entity summary rebuild after episode removal failed; the node keeps its prior summary and the removal still succeeds")
	}
}

// summaryOutcome is what one survivor's summary refresh did. The zero
// value is deliberately incomplete: a fan-out slot whose worker never ran
// must not be readable as done.
type summaryOutcome uint8

const (
	summaryOutcomeIncomplete summaryOutcome = iota
	summaryOutcomeComplete
	summaryOutcomeKeptPrior
)

// rebuildSummary rebuilds one survivor's derived summary from its
// remaining episodes. It reports what happened to the summary so the
// caller can aggregate the removal's outcome. The node is mutated only
// after a save has been acknowledged, so every failure leaves it exactly
// as it arrived.
func (g *GraphMemory) rebuildSummary(ctx context.Context, bound boundStorage, node *models.EntityNode, removedEpisodeUUID string) (summaryOutcome, error) {
	const op = opRebuildSummary
	episodes, err := bound.ops.helpers.EpisodesByNode(ctx, node.UUID)
	if err != nil {
		return summaryOutcomeIncomplete, err
	}
	// One entry per remaining episode: duplicate MENTIONS rows would
	// double episode content inside a batch and shift the batch
	// boundaries.
	episodes = distinctByUUID(episodes, episodeUUID)
	remaining := make([]models.EpisodicNode, 0, len(episodes))
	for _, candidate := range episodes {
		if candidate.UUID != removedEpisodeUUID {
			remaining = append(remaining, candidate)
		}
	}
	slices.SortStableFunc(remaining, func(a, b models.EpisodicNode) int {
		return episodeEffectiveTime(a).Compare(episodeEffectiveTime(b))
	})

	// No episode remains: the node keeps the summary it already carries.
	// Resetting it would delete the only description the entity still has,
	// and the stored row stays valid because its embedding document is unchanged.
	if len(remaining) == 0 {
		if node.Summary != "" {
			return summaryOutcomeKeptPrior, nil
		}
		return summaryOutcomeComplete, nil
	}

	// A rebuild is only trustworthy when every remaining episode still
	// carries its stored body: the prompt has nothing to summarize from a
	// blank one, and accepting one would replace a real summary with an
	// empty string. The check runs before any model call, embedding or save,
	// so a failure here leaves the stored row byte-identical.
	for _, episode := range remaining {
		if strings.TrimSpace(episode.Content) == "" {
			return summaryOutcomeIncomplete, rebuildMissingContentError(op, episode.UUID)
		}
	}

	// The summary restarts from empty and regrows one episode batch at a
	// time. Each batch's existing summary is the text accumulated so far,
	// never the prior summary: the rebuild replaces the old text instead of
	// appending to it. Nothing is written to the node until every batch has
	// passed and the save has been acknowledged.
	prior := node.Summary
	var candidate string
	for start := 0; start < len(remaining); start += summaryRebuildBatchSize {
		end := min(start+summaryRebuildBatchSize, len(remaining))
		text, skipped, err := g.summarizeNodeFromEpisodes(ctx, node.Name, node.UUID, candidate, remaining[start:end])
		if err != nil {
			return summaryOutcomeIncomplete, err
		}
		if skipped {
			continue
		}
		candidate = text
	}

	// Nothing was accumulated, so every batch was a prompt-licensed skip.
	// The node keeps whatever text it arrived with, and no embedding or save
	// runs: a skip is not a rebuild.
	if candidate == "" {
		if prior != "" {
			return summaryOutcomeKeptPrior, nil
		}
		return summaryOutcomeComplete, nil
	}

	// The rebuilt text lives off to the side until the save is acknowledged.
	// A failure before the dispatch therefore leaves both the in-memory node
	// and the stored row untouched. A save that was dispatched and then
	// failed may already have committed; it is reported as an incomplete
	// refresh, never as unchanged storage.
	stored := *node
	stored.Summary = candidate
	batch := []models.EntityNode{stored}
	if err := g.ensureNodeEmbeddings(ctx, op, batch); err != nil {
		return summaryOutcomeIncomplete, err
	}
	if err := bound.ops.entities.SaveBatch(ctx, batch); err != nil {
		return summaryOutcomeIncomplete, err
	}
	*node = batch[0]
	return summaryOutcomeComplete, nil
}

// rebuildMissingContentError reports a rebuild that cannot start because one
// remaining episode has no stored body. The query kind marks a data
// availability failure that is not a lookup miss; the message names the
// episode so the row can be found, and carries no episode text.
func rebuildMissingContentError(op, episodeUUID string) error {
	return grapherr.QueryError(op, fmt.Errorf(
		"episode %s has no stored body text, so the summary cannot be rebuilt from it; nothing was written. Re-create the episode with its content to make the survivor rebuildable",
		episodeUUID))
}

// rebuildUnmatchedError reports a batch whose result carries no entry the
// rebuild can use: the node was not named, or the only entries were dropped
// by the parser. The validation kind marks a model-output contract
// violation; nothing was written.
func rebuildUnmatchedError(op, nodeUUID string) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"the summary response for node %s carried no entry naming it, so the rebuild has no text to store; nothing was written. Re-run the rebuild or re-create the episode set",
		nodeUUID))
}

// rebuildBlankSummaryError reports a batch that named the node but returned
// an empty or whitespace-only summary. The rebuild never stores a blank
// summary over a real one; nothing was written.
func rebuildBlankSummaryError(op, nodeUUID string) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"the summary response for node %s carried an empty summary; the rebuild never stores a blank summary and nothing was written",
		nodeUUID))
}

// episodeEffectiveTime picks the episode's ordering key: valid_at when
// set, created_at otherwise, mirroring the pinned sort key
// `valid_at or created_at`.
func episodeEffectiveTime(episode models.EpisodicNode) time.Time {
	if !episode.ValidAt.IsZero() {
		return episode.ValidAt
	}
	return episode.CreatedAt
}

// summarizeNodeFromEpisodes runs the episode-based summary prompt for one
// node over one episode batch and validates what that batch contributes.
//
// It returns the truncated summary text when the batch carries a
// case-insensitive name match with non-blank text; when several entries
// match, the last one wins. skipped reports the prompt-licensed omission: a
// syntactically empty summaries array without parser-skipped items, while
// candidate is still empty. Every other outcome is a classified error and
// contributes nothing.
func (g *GraphMemory) summarizeNodeFromEpisodes(ctx context.Context, nodeName, nodeUUID, candidate string, batch []models.EpisodicNode) (string, bool, error) {
	const op = opRebuildSummary
	system, user, err := prompts.RenderEpisodeSummaries(prompts.EpisodeSummariesInput{
		EpisodeContent: concatEpisodes(batch),
		Entities:       []prompts.EpisodeSummaryEntity{{Name: nodeName, ExistingSummary: candidate}},
	})
	if err != nil {
		return "", false, grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierSmall, system, user, prompts.SummarizedEntitiesSchema())
	if err != nil {
		// The model failure keeps its own kind; the annotation only adds the
		// node the rebuild was working on.
		return "", false, fmt.Errorf("while rebuilding the summary of node %s: %w", nodeUUID, err)
	}
	parsed, err := prompts.ParseSummarizeNodes(raw, g.logger)
	if err != nil {
		return "", false, fmt.Errorf("while rebuilding the summary of node %s: %w", nodeUUID, err)
	}
	// The shared prompt allows omitting an entity that has neither relevant
	// episode text nor an existing summary. Only a syntactically empty array
	// with no parser-skipped entries qualifies, and only while nothing has
	// been accumulated: once the candidate carries text, an omission means
	// the model dropped a node it was asked to summarize.
	if len(parsed.Summaries) == 0 {
		if parsed.Skipped == 0 && candidate == "" {
			return "", true, nil
		}
		return "", false, rebuildUnmatchedError(op, nodeUUID)
	}
	var matched string
	found := false
	for _, summarized := range parsed.Summaries {
		if strings.EqualFold(summarized.Name, nodeName) {
			matched = truncateAtSentence(summarized.Summary, maxSummaryChars)
			found = true
		}
	}
	if !found {
		return "", false, rebuildUnmatchedError(op, nodeUUID)
	}
	// The stored value keeps the truncation exactly as the success path
	// always produced it; only the blank test trims.
	if strings.TrimSpace(matched) == "" {
		return "", false, rebuildBlankSummaryError(op, nodeUUID)
	}
	return matched, false, nil
}

// concatEpisodes renders one batch's prompt content: a single episode's
// content verbatim, multiple episodes enumerated with headers so the
// model can tell them apart (text_utils.py:75-88).
func concatEpisodes(episodes []models.EpisodicNode) string {
	if len(episodes) == 1 {
		return episodes[0].Content
	}
	parts := make([]string, 0, len(episodes))
	for i, episode := range episodes {
		timestamp := "unknown"
		if !episode.ValidAt.IsZero() {
			timestamp = utils.FormatPythonISO(episode.ValidAt)
		}
		parts = append(parts, fmt.Sprintf("[Episode %d] (timestamp: %s)\n%s", i, timestamp, episode.Content))
	}
	return strings.Join(parts, "\n\n")
}

// DeleteEntityEdgeResult reports a definite single-edge deletion outcome.
// Deleted is 1 when an edge with the UUID existed in the group and the
// delete statement completed, 0 when no such edge exists in the group
// (absent, already deleted, or owned by another group; the three are
// deliberately indistinguishable).
type DeleteEntityEdgeResult struct {
	Deleted int
}

// DeleteEntityEdgeError reports a failed deletion whose remote outcome is
// unknown: the delete statement was entered, so the server may have
// committed it before the failure surfaced. Its presence IS the
// unknown-outcome marker; any other error returned from DeleteEntityEdge
// proves this call dispatched no delete. The wrapped error is always a
// *grapherr.Error, so the five-kind taxonomy stays classifiable through
// Unwrap.
type DeleteEntityEdgeError struct {
	Err error
}

func (e *DeleteEntityEdgeError) Error() string {
	return fmt.Sprintf("edge deletion was dispatched but failed; the remote outcome is unknown and the edge may or may not be deleted: %s", e.Err.Error())
}

func (e *DeleteEntityEdgeError) Unwrap() error { return e.Err }

// DeleteEntityEdge resolves one entity-edge UUID strictly inside one
// group and, only when the edge exists there, hard-deletes it. The group
// is enforced by the view mechanism (one graph key per group): both the
// resolve and the delete statements are dispatched through the view
// resolved from groupID, so a UUID owned by another group simply does not
// resolve and returns Deleted=0 without any delete dispatch. Deletion is
// edge-only: nodes, episodes, summaries, and communities are untouched,
// and no invalidation or rebuild runs.
//
// groupID nil means the configured default group (the same precedence
// AddEpisode uses); the memory service always passes the canonical chat
// group explicitly. edgeUUID must be non-blank; deeper UUID-syntax
// validation belongs to the calling layer.
//
// Error contract:
//   - pre-dispatch failures return plain classified errors and prove no
//     delete was dispatched by this call
//   - every failure from the delete leg returns *DeleteEntityEdgeError
//     (unknown outcome) and never a deleted count, because the engine
//     cannot observe whether the remote statement committed
func (g *GraphMemory) DeleteEntityEdge(ctx context.Context, groupID *string, edgeUUID string) (DeleteEntityEdgeResult, error) {
	const op = opDeleteEntityEdge
	ctx, release, err := g.beginOp(ctx, op)
	if err != nil {
		return DeleteEntityEdgeResult{}, err
	}
	defer release()

	if strings.TrimSpace(edgeUUID) == "" {
		return DeleteEntityEdgeResult{}, grapherr.NewValidationError(op,
			"the edge UUID is blank: pass the UUID of the entity edge to delete from the group")
	}
	bound, err := g.bound(ctx, groupID)
	if err != nil {
		return DeleteEntityEdgeResult{}, err
	}
	stored, err := bound.ops.edges.GetEntityEdgeByUUIDs(ctx, []string{edgeUUID})
	if err != nil {
		return DeleteEntityEdgeResult{}, err
	}
	if len(stored) == 0 {
		// Absent, already deleted or owned by another group: the three
		// stay indistinguishable and no delete statement is dispatched.
		return DeleteEntityEdgeResult{Deleted: 0}, nil
	}
	if err := bound.ops.deletion.DeleteRelatesToEdges(ctx, []string{edgeUUID}); err != nil {
		return DeleteEntityEdgeResult{}, &DeleteEntityEdgeError{Err: err}
	}
	return DeleteEntityEdgeResult{Deleted: 1}, nil
}

// AddTripletResult mirrors the pinned result object: the saved nodes and
// edges (graphiti.py:204-206).
type AddTripletResult struct {
	Nodes []models.EntityNode
	Edges []models.EntityEdge
}

// AddTriplet writes one caller-constructed fact into the graph. Empty
// UUIDs, summaries and embeddings are generated or resolved inside: a
// stored node with the endpoint's UUID wins, a missing UUID falls back to
// name-based resolution against store candidates, the caller's
// attributes, summary and labels merge over the resolved endpoints, an
// edge-UUID collision with different endpoints forks a fresh edge, and
// the pair-scoped plus graph-wide duplicate searches run before the
// dedupe resolution with duplicate-edge invalidation. A nil episode
// builds the synthetic dedupe episode the pinned flow constructs (empty
// name, source text, valid_at from the edge or now, the edge's group);
// the synthetic episode itself is never persisted, and its UUID never
// lands in the saved fact's support list. Source equal to target
// follows the pinned flow, which accepts it.
func (g *GraphMemory) AddTriplet(ctx context.Context, source, target models.EntityNode, edge models.EntityEdge, episode *models.EpisodicNode) (AddTripletResult, error) {
	const op = opAddTriplet
	ctx, release, err := g.beginOp(ctx, op)
	if err != nil {
		return AddTripletResult{}, err
	}
	defer release()

	if strings.TrimSpace(source.Name) == "" {
		return AddTripletResult{}, grapherr.NewValidationError(op,
			"the source node name is empty: pass the entity's name so the endpoint can be resolved against the store or created")
	}
	if strings.TrimSpace(target.Name) == "" {
		return AddTripletResult{}, grapherr.NewValidationError(op,
			"the target node name is empty: pass the entity's name so the endpoint can be resolved against the store or created")
	}
	bound, err := g.bound(ctx, &edge.GroupID)
	if err != nil {
		return AddTripletResult{}, err
	}

	// Fact duplicate searches use the submitted fact vector. Entity resolution
	// prepares its own query vectors before endpoint payloads are merged.
	edgeBox := []models.EntityEdge{edge}
	if err := g.ensureEdgeEmbeddings(ctx, op, edgeBox); err != nil {
		return AddTripletResult{}, err
	}
	edge = edgeBox[0]

	resolvedSource, err := g.resolveTripletEndpoint(ctx, bound, source)
	if err != nil {
		return AddTripletResult{}, err
	}
	resolvedTarget, err := g.resolveTripletEndpoint(ctx, bound, target)
	if err != nil {
		return AddTripletResult{}, err
	}
	nodes := []models.EntityNode{resolvedSource, resolvedTarget}
	mergeTripletPayload(&nodes[0], source)
	mergeTripletPayload(&nodes[1], target)
	for i := range nodes {
		if nodes[i].UUID == "" {
			uuid, err := g.newUUID(op)
			if err != nil {
				return AddTripletResult{}, err
			}
			nodes[i].UUID = uuid
		}
		if nodes[i].CreatedAt.IsZero() {
			now := g.clock.Now().UTC()
			nodes[i].CreatedAt = now
		}
	}
	edge.SourceNodeUUID = nodes[0].UUID
	edge.TargetNodeUUID = nodes[1].UUID
	if edge.UUID == "" {
		uuid, err := g.newUUID(op)
		if err != nil {
			return AddTripletResult{}, err
		}
		edge.UUID = uuid
	}
	if edge.CreatedAt.IsZero() {
		now := g.clock.Now().UTC()
		edge.CreatedAt = now
	}

	// A stored edge carrying this UUID must not be silently overwritten
	// when its endpoints differ; a fresh UUID forks a new edge instead.
	existingEdges, err := bound.ops.edges.GetEntityEdgeByUUIDs(ctx, []string{edge.UUID})
	if err != nil {
		return AddTripletResult{}, err
	}
	if len(existingEdges) == 1 &&
		(existingEdges[0].SourceNodeUUID != edge.SourceNodeUUID || existingEdges[0].TargetNodeUUID != edge.TargetNodeUUID) {
		uuid, err := g.newUUID(op)
		if err != nil {
			return AddTripletResult{}, err
		}
		edge.UUID = uuid
	}

	// Pair-scoped duplicate candidates first, then the graph-wide
	// invalidation candidates minus the pair's entries, so the dedupe
	// prompt never shows one fact under two indices.
	searchers, err := bound.ops.searchers.Searchers([]string{bound.group})
	if err != nil {
		return AddTripletResult{}, err
	}
	searcher := searchers.Edge
	query := search.Query{Text: edge.Fact, Embedding: edge.FactEmbedding}
	pairFilter := pairSearchFilter(edge)
	pairCandidates, err := search.Run(ctx, searcher, search.EdgeHybridRRF, query, &pairFilter)
	if err != nil {
		return AddTripletResult{}, err
	}
	graphCandidates, err := search.Run(ctx, searcher, search.EdgeHybridRRF, query, nil)
	if err != nil {
		return AddTripletResult{}, err
	}
	related, err := g.hydrateEdgeCandidates(ctx, bound.ops, pairCandidates)
	if err != nil {
		return AddTripletResult{}, err
	}
	// The endpoint-pair search legitimately admits self-loops (a stored
	// a->a matches a requested a->b); only same-pair edges in either
	// orientation may win the dedupe, exactly like the extraction path.
	// Requested endpoints that are equal keep self-loop candidates.
	related = samePairEdges(edge, related)
	graphWide, err := g.hydrateEdgeCandidates(ctx, bound.ops, graphCandidates)
	if err != nil {
		return AddTripletResult{}, err
	}
	relatedUUIDs := make(map[string]struct{}, len(related))
	for _, candidate := range related {
		relatedUUIDs[candidate.UUID] = struct{}{}
	}
	existing := make([]models.EntityEdge, 0, len(graphWide))
	for _, candidate := range graphWide {
		if _, duplicate := relatedUUIDs[candidate.UUID]; duplicate {
			continue
		}
		existing = append(existing, candidate)
	}
	related, existing, err = g.supplementEdgeCandidates(ctx, bound, edge, related, existing)
	if err != nil {
		return AddTripletResult{}, err
	}

	dedupeEpisode, err := g.tripletDedupeEpisode(episode, edge)
	if err != nil {
		return AddTripletResult{}, err
	}
	outcome, err := g.dedupeExtractedEdge(ctx, dedupeEpisode, edge, related, existing)
	if err != nil {
		return AddTripletResult{}, err
	}
	if episode == nil {
		// The synthetic dedupe episode exists only to carry the reference
		// time through resolution; its UUID is transient bookkeeping, so it
		// never lands in the persisted support list. Caller-supplied
		// attribution on the edge and the retained edge's own stored support
		// stay untouched.
		outcome.resolved.Episodes = slices.DeleteFunc(outcome.resolved.Episodes, func(uuid string) bool {
			return uuid == dedupeEpisode.UUID
		})
	}
	edges := []models.EntityEdge{outcome.resolved}
	if !outcome.earlyReturn {
		resolved, invalidated := applyTemporalInvalidation(outcome.resolved, outcome.candidates, g.clock.Now().UTC())
		edges[0] = resolved
		edges = append(edges, invalidated...)
	}

	// Store loads carry no vectors, so the resolved and invalidated edges
	// regain theirs before the batch write validates them; nodes then
	// edges, matching the pinned bulk-save order.
	if err := g.ensureEdgeEmbeddings(ctx, op, edges); err != nil {
		return AddTripletResult{}, err
	}
	// Resolution and payload merging can replace a summary while retaining a
	// vector; that vector is already the name-only document's embedding, so it
	// stays. Endpoint vectors missing because a store load carried none are
	// generated from their final names; a name change during adoption is
	// caught inside the identity guard.
	if err := g.ensureNodeEmbeddings(ctx, op, nodes); err != nil {
		return AddTripletResult{}, err
	}
	// The last identity check and the entity batch are one critical
	// section: two writers of one name must not both observe absence and
	// both create. The guard covers the candidate re-read and this save
	// and any embedding refresh required by adoption. The searches and dedupe
	// inference above stay outside it.
	identityRemap, releaseIdentities, err := g.adoptStoredIdentities(ctx, bound, nodes)
	if err != nil {
		return AddTripletResult{}, err
	}
	// The first semantic mutation of this invocation is the entity batch:
	// crossing before the dispatch means a failed save still counts as
	// dispatched-and-unknown, never as a predispatch failure.
	var boundary dispatchBoundary
	boundary.Cross()
	saveErr := func() error {
		// Deferred so a panic in the save cannot leak the identity and
		// block every later writer of these names.
		defer releaseIdentities()
		return bound.ops.entities.SaveBatch(ctx, nodes)
	}()
	remapEdgeEndpoints(edges, identityRemap)
	if saveErr != nil {
		return AddTripletResult{}, boundary.wrapFailure(op, edge.UUID, saveErr)
	}
	if err := bound.ops.edges.SaveEntityEdgeBatch(ctx, edges); err != nil {
		return AddTripletResult{}, boundary.wrapFailure(op, edge.UUID, err)
	}
	return AddTripletResult{Nodes: nodes, Edges: edges}, nil
}

// resolveTripletEndpoint resolves one caller endpoint: a stored node with
// the given UUID wins unchanged; a missing UUID falls back to name-based
// resolution against store candidates, which may map the name onto an
// existing node or leave it new.
func (g *GraphMemory) resolveTripletEndpoint(ctx context.Context, bound boundStorage, node models.EntityNode) (models.EntityNode, error) {
	stored, err := bound.ops.entities.GetByUUIDs(ctx, []string{node.UUID})
	if err != nil {
		return models.EntityNode{}, err
	}
	if len(stored) == 1 {
		return stored[0], nil
	}
	resolved, _, err := g.resolveNodes(ctx, bound, []models.EntityNode{node}, models.EpisodicNode{}, nil)
	if err != nil {
		return models.EntityNode{}, err
	}
	return resolved[0], nil
}

// mergeTripletPayload merges the caller's payload over the resolved
// endpoint: attributes overlay (never replace), a non-empty summary wins
// wholesale, labels union onto the resolved set.
func mergeTripletPayload(resolved *models.EntityNode, provided models.EntityNode) {
	if len(provided.Attributes) > 0 {
		if resolved.Attributes == nil {
			resolved.Attributes = models.Attributes{}
		}
		for key, value := range provided.Attributes {
			resolved.Attributes[key] = value
		}
	}
	if provided.Summary != "" {
		resolved.Summary = provided.Summary
	}
	if len(provided.Labels) > 0 {
		merged := slices.Clone(resolved.Labels)
		for _, label := range provided.Labels {
			if !slices.Contains(merged, label) {
				merged = append(merged, label)
			}
		}
		resolved.Labels = merged
	}
}

// tripletDedupeEpisode returns the caller's episode or builds the
// synthetic dedupe episode: empty name and content, source text, the
// edge's valid_at or now, the edge's group, and a fresh UUID that is
// never persisted.
func (g *GraphMemory) tripletDedupeEpisode(episode *models.EpisodicNode, edge models.EntityEdge) (models.EpisodicNode, error) {
	if episode != nil {
		return *episode, nil
	}
	const op = opAddTriplet
	uuid, err := g.newUUID(op)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	validAt := g.clock.Now().UTC()
	if edge.ValidAt != nil {
		validAt = *edge.ValidAt
	}
	return models.EpisodicNode{
		UUID:    uuid,
		GroupID: edge.GroupID,
		Source:  models.SourceText,
		ValidAt: validAt,
	}, nil
}

// EpisodeFilter carries the episode retrieval window. EndTime is the
// reference-time UPPER bound (episodes at or before it are eligible; no
// lower bound exists upstream) and is required. LastN nil means the
// default window of three. SagaID carries the saga NAME: the pinned
// filter matches the Saga node's name within the group.
type EpisodeFilter struct {
	LastN    *int
	EndTime  *time.Time
	GroupIDs []string
	Source   *models.SourceKind
	SagaID   *string
}

// RetrieveEpisodes returns the most recent episodes under the filters.
// Each group runs its own windowed query and the per-group chronological
// lists concatenate in group order; LastN and EndTime apply together
// (the newest last-n episodes at or before the bound), which is the
// pinned precedence. An empty group list reads the whole graph, which on
// the pinned FalkorDB driver is the default graph (the unset group).
func (g *GraphMemory) RetrieveEpisodes(ctx context.Context, f EpisodeFilter) ([]models.EpisodicNode, error) {
	const op = opRetrieveEpisodes
	ctx, release, err := g.beginOp(ctx, op)
	if err != nil {
		return nil, err
	}
	defer release()

	if f.EndTime == nil {
		return nil, grapherr.NewValidationError(op,
			"EndTime is required: pass the reference time the window closes on (a nil pointer reads as absent, and upstream has no fallback)")
	}
	lastN := episodeWindowDefault
	if f.LastN != nil {
		lastN = *f.LastN
	}
	groupIDs := f.GroupIDs
	if len(groupIDs) == 0 {
		groupIDs = []string{resolveGroupScopeValue(nil).GroupID}
	}
	for _, groupID := range groupIDs {
		if err := models.ValidateGroupID(groupID); err != nil {
			return nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the filter group ID %q is invalid: %s", groupID, err.Error()))
		}
	}
	var merged []models.EpisodicNode
	for _, groupID := range groupIDs {
		bound, err := g.bound(ctx, &groupID)
		if err != nil {
			return nil, err
		}
		episodes, err := bound.ops.helpers.RetrieveEpisodes(ctx, *f.EndTime, lastN, f.Source, f.SagaID)
		if err != nil {
			return nil, err
		}
		merged = append(merged, episodes...)
	}
	return merged, nil
}

// EpisodeContents is one episode's subgraph: the entities it mentions and
// the entity edges it attributes.
type EpisodeContents struct {
	Nodes []models.EntityNode
	Edges []models.EntityEdge
}

// GetNodesAndEdgesByEpisode loads one episode's edges from its persisted
// entity-edge UUID list and its nodes over the MENTIONS edges, edges
// first.
func (g *GraphMemory) GetNodesAndEdgesByEpisode(ctx context.Context, episodeUUID string) (EpisodeContents, error) {
	ctx, release, err := g.beginOp(ctx, opEpisodeContents)
	if err != nil {
		return EpisodeContents{}, err
	}
	defer release()

	bound, err := g.bound(ctx, nil)
	if err != nil {
		return EpisodeContents{}, err
	}
	episode, err := bound.ops.episodes.GetByUUID(ctx, episodeUUID)
	if err != nil {
		return EpisodeContents{}, err
	}
	edges, err := bound.ops.edges.GetEntityEdgeByUUIDs(ctx, episode.EntityEdges)
	if err != nil {
		return EpisodeContents{}, err
	}
	nodes, err := bound.ops.helpers.MentionedNodes(ctx, []string{episode.UUID})
	if err != nil {
		return EpisodeContents{}, err
	}
	return EpisodeContents{Nodes: distinctByUUID(nodes, nodeUUID), Edges: edges}, nil
}

// GetNodesByUUIDs hydrates entity nodes by UUID inside one group's graph.
// The group ID selects the concrete graph key and the read runs only on
// that key, so a UUID stored in another group's graph simply does not
// match and is absent from the result. Absent UUIDs are the caller's
// missing-node signal: this read returns exactly what it found, never
// retries, and never falls back to another graph. An empty UUID list
// returns an empty result without dispatching.
func (g *GraphMemory) GetNodesByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error) {
	ctx, release, err := g.beginOp(ctx, opNodesByUUIDs)
	if err != nil {
		return nil, err
	}
	defer release()

	bound, err := g.bound(ctx, &groupID)
	if err != nil {
		return nil, err
	}
	return bound.ops.entities.GetByUUIDs(ctx, uuids)
}

// BuildCommunities runs community construction over the given groups:
// per-group fan-out with list-concatenation merge in group order, each
// group's existing communities dropped before its rebuild. A nil or
// empty list means the whole graph, which on the pinned FalkorDB driver
// is the default graph (the unset group). Administrative and
// caller-sequential; returns the built community nodes and membership
// edges.
func (g *GraphMemory) BuildCommunities(ctx context.Context, groupIDs []string) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	const op = opBuildCommunities
	ctx, release, err := g.beginOp(ctx, op)
	if err != nil {
		return nil, nil, err
	}
	defer release()

	scoped := groupIDs
	if len(scoped) == 0 {
		scoped = []string{resolveGroupScopeValue(nil).GroupID}
	}
	for _, groupID := range scoped {
		if err := models.ValidateGroupID(groupID); err != nil {
			return nil, nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the group ID %q is invalid: %s", groupID, err.Error()))
		}
	}
	return g.buildAndSaveCommunities(ctx, scoped)
}

func distinctByUUID[T any](items []T, uuid func(T) string) []T {
	if len(items) < 2 {
		return items
	}
	seen := make(map[string]struct{}, len(items))
	out := make([]T, 0, len(items))
	for _, item := range items {
		key := uuid(item)
		if _, duplicate := seen[key]; duplicate {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, item)
	}
	return out
}

func nodeUUID(node models.EntityNode) string      { return node.UUID }
func episodeUUID(item models.EpisodicNode) string { return item.UUID }
