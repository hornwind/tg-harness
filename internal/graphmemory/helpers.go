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

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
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

// episodeHelpers names the store operations the episode helper surface
// needs beyond the typed repositories' CRUD: the MENTIONS-based node and
// episode lookups, the per-node mention count behind the only-this-episode
// test, the hard deletes of the remove flow and the windowed episode
// retrieval. The production implementation dispatches fixed parameterized
// statements through the root driver; the seam rides the queries seam, so
// tests substitute one fake implementing both interfaces.
type episodeHelpers interface {
	mentionedNodes(ctx context.Context, view *driver.GraphView, episodeUUIDs []string) ([]models.EntityNode, error)
	nodeEpisodeCount(ctx context.Context, view *driver.GraphView, nodeUUID string) (int, error)
	episodesByNode(ctx context.Context, view *driver.GraphView, nodeUUID string) ([]models.EpisodicNode, error)
	deleteEntityEdges(ctx context.Context, view *driver.GraphView, uuids []string) error
	deleteEntityNodes(ctx context.Context, view *driver.GraphView, uuids []string) error
	deleteEpisode(ctx context.Context, view *driver.GraphView, uuid string) error
	retrieveEpisodes(ctx context.Context, view *driver.GraphView, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error)
}

// episodeHelpers resolves the episode-helpers seam: a queries seam that
// also carries the helper operations wins (the scripted tests install one
// combined fake), otherwise the root-backed production implementation
// serves the call.
func (g *GraphMemory) episodeHelpers() episodeHelpers {
	if helpers, ok := g.queries.(episodeHelpers); ok {
		return helpers
	}
	return rootEpisodeHelpers{rootQueries{root: g.root}}
}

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

	view, err := g.resolveGroupScope(nil)
	if err != nil {
		return err
	}
	repos := g.repos(ctx, view)
	helpers := g.episodeHelpers()

	episode, err := repos.episodes.GetByUUID(ctx, episodeUUID)
	if err != nil {
		return err
	}

	// The candidate edges come from the episode's persisted entity-edge
	// UUID list, not a graph traversal, and only edges this episode
	// attributes are touched: dropping the UUID leaves other supporters ->
	// update; no supporters left -> hard delete.
	stored, err := repos.edges.GetEntityEdgeByUUIDs(ctx, episode.EntityEdges)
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
	nodes, err := helpers.mentionedNodes(ctx, view, []string{episode.UUID})
	if err != nil {
		return err
	}
	nodes = distinctByUUID(nodes, nodeUUID)
	deleted := make(map[string]struct{}, len(nodes))
	var deleteNodes []models.EntityNode
	for _, node := range nodes {
		count, err := helpers.nodeEpisodeCount(ctx, view, node.UUID)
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
		if err := repos.edges.SaveEntityEdgeBatch(ctx, updateEdges); err != nil {
			return err
		}
	}
	if err := helpers.deleteEntityEdges(ctx, view, edgeUUIDs(deleteEdges)); err != nil {
		return err
	}
	if err := helpers.deleteEntityNodes(ctx, view, nodeUUIDs(deleteNodes)); err != nil {
		return err
	}
	if err := helpers.deleteEpisode(ctx, view, episode.UUID); err != nil {
		return err
	}

	// Surviving nodes rebuild their summaries from the episodes that still
	// mention them, one node per fan-out slot. The rebuild failure
	// contract is pinned: the failure is swallowed per node and never
	// fails the removal, so the fan-out's own error (possible only from
	// cancellation, since the worker cannot fail) is discarded with it.
	_, _ = fanout.RunBounded(ctx, g.maxCoroutines, len(surviving), func(ctx context.Context, i int) (struct{}, error) {
		g.rebuildNodeSummaryAfterRemoval(ctx, view, repos, &surviving[i], episode.UUID)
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
// from the episodes that still mention it. Any failure restores the
// node's prior summary in memory, logs, and leaves the removal
// succeeding; the node is only saved after its full rebuild succeeds, so
// a failed rebuild never writes a partial summary.
func (g *GraphMemory) rebuildNodeSummaryAfterRemoval(ctx context.Context, view *driver.GraphView, repos repoBundle, node *models.EntityNode, removedEpisodeUUID string) {
	const op = opRebuildSummary
	prior := node.Summary
	if err := g.rebuildSummary(ctx, view, repos, node, removedEpisodeUUID); err != nil {
		node.Summary = prior
		g.logger.WithString("op", op).
			WithString("node_uuid", node.UUID).
			WithString("episode_uuid", removedEpisodeUUID).
			WithError(err).
			Warn("entity summary rebuild after episode removal failed; the node keeps its prior summary and the removal still succeeds")
	}
}

func (g *GraphMemory) rebuildSummary(ctx context.Context, view *driver.GraphView, repos repoBundle, node *models.EntityNode, removedEpisodeUUID string) error {
	const op = opRebuildSummary
	episodes, err := g.episodeHelpers().episodesByNode(ctx, view, node.UUID)
	if err != nil {
		return err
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

	// The summary restarts from empty and regrows one episode batch at a
	// time. Every batch goes through the LLM: the raw fact-appending
	// shortcut belongs to the ingestion path only and is unreachable from
	// removal.
	node.Summary = ""
	for start := 0; start < len(remaining); start += summaryRebuildBatchSize {
		end := min(start+summaryRebuildBatchSize, len(remaining))
		if err := g.summarizeNodeFromEpisodes(ctx, node, remaining[start:end]); err != nil {
			return err
		}
	}

	// The name embedding is regenerated alongside (store reads carry no
	// vector) and the node is saved once its rebuild fully succeeded.
	one := []models.EntityNode{*node}
	if err := g.ensureNodeEmbeddings(ctx, op, one); err != nil {
		return err
	}
	*node = one[0]
	return repos.entities.SaveBatch(ctx, one)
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
// node over one episode batch, folding the produced summary into the
// node in place. Batches run sequentially per node, so each batch's
// existing summary is the previous batch's output.
func (g *GraphMemory) summarizeNodeFromEpisodes(ctx context.Context, node *models.EntityNode, batch []models.EpisodicNode) error {
	const op = opRebuildSummary
	system, user, err := prompts.RenderEpisodeSummaries(prompts.EpisodeSummariesInput{
		EpisodeContent: concatEpisodes(batch),
		Entities:       []prompts.EpisodeSummaryEntity{{Name: node.Name, ExistingSummary: node.Summary}},
	})
	if err != nil {
		return grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierSmall, system, user, prompts.SummarizedEntitiesSchema())
	if err != nil {
		return err
	}
	parsed, err := prompts.ParseSummarizeNodes(raw, g.logger)
	if err != nil {
		return err
	}
	for _, summarized := range parsed.Summaries {
		if strings.EqualFold(summarized.Name, node.Name) {
			node.Summary = truncateAtSentence(summarized.Summary, maxSummaryChars)
		}
	}
	return nil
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
	view, err := g.resolveGroupScope(groupID)
	if err != nil {
		return DeleteEntityEdgeResult{}, err
	}
	repos := g.repos(ctx, view)
	stored, err := repos.edges.GetEntityEdgeByUUIDs(ctx, []string{edgeUUID})
	if err != nil {
		return DeleteEntityEdgeResult{}, err
	}
	if len(stored) == 0 {
		// Absent, already deleted or owned by another group: the three
		// stay indistinguishable and no delete statement is dispatched.
		return DeleteEntityEdgeResult{Deleted: 0}, nil
	}
	if err := g.deletionPredicates().deleteRelatesToEdges(ctx, view, []string{edgeUUID}); err != nil {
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
	view, err := g.resolveGroupScope(&edge.GroupID)
	if err != nil {
		return AddTripletResult{}, err
	}
	repos := g.repos(ctx, view)

	// Caller-supplied vectors win; missing ones are generated up front
	// because the duplicate searches ride them as query vectors.
	endpoints := []models.EntityNode{source, target}
	if err := g.ensureNodeEmbeddings(ctx, op, endpoints); err != nil {
		return AddTripletResult{}, err
	}
	edgeBox := []models.EntityEdge{edge}
	if err := g.ensureEdgeEmbeddings(ctx, op, edgeBox); err != nil {
		return AddTripletResult{}, err
	}
	source, target, edge = endpoints[0], endpoints[1], edgeBox[0]

	resolvedSource, err := g.resolveTripletEndpoint(ctx, view, repos, source)
	if err != nil {
		return AddTripletResult{}, err
	}
	resolvedTarget, err := g.resolveTripletEndpoint(ctx, view, repos, target)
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
	existingEdges, err := repos.edges.GetEntityEdgeByUUIDs(ctx, []string{edge.UUID})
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
	searcher, err := g.newSearcher(view, view.GroupID())
	if err != nil {
		return AddTripletResult{}, err
	}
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
	related, err := g.hydrateEdgeCandidates(ctx, repos, pairCandidates)
	if err != nil {
		return AddTripletResult{}, err
	}
	// The endpoint-pair search legitimately admits self-loops (a stored
	// a->a matches a requested a->b); only same-pair edges in either
	// orientation may win the dedupe, exactly like the extraction path.
	// Requested endpoints that are equal keep self-loop candidates.
	related = samePairEdges(edge, related)
	graphWide, err := g.hydrateEdgeCandidates(ctx, repos, graphCandidates)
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
	if err := g.ensureNodeEmbeddings(ctx, op, nodes); err != nil {
		return AddTripletResult{}, err
	}
	// The first semantic mutation of this invocation is the entity batch:
	// crossing before the dispatch means a failed save still counts as
	// dispatched-and-unknown, never as a predispatch failure.
	var boundary dispatchBoundary
	boundary.Cross()
	if err := repos.entities.SaveBatch(ctx, nodes); err != nil {
		return AddTripletResult{}, boundary.wrapFailure(op, edge.UUID, err)
	}
	if err := repos.edges.SaveEntityEdgeBatch(ctx, edges); err != nil {
		return AddTripletResult{}, boundary.wrapFailure(op, edge.UUID, err)
	}
	return AddTripletResult{Nodes: nodes, Edges: edges}, nil
}

// resolveTripletEndpoint resolves one caller endpoint: a stored node with
// the given UUID wins unchanged; a missing UUID falls back to name-based
// resolution against store candidates, which may map the name onto an
// existing node or leave it new.
func (g *GraphMemory) resolveTripletEndpoint(ctx context.Context, view *driver.GraphView, repos repoBundle, node models.EntityNode) (models.EntityNode, error) {
	stored, err := repos.entities.GetByUUIDs(ctx, []string{node.UUID})
	if err != nil {
		return models.EntityNode{}, err
	}
	if len(stored) == 1 {
		return stored[0], nil
	}
	resolved, _, err := g.resolveNodes(ctx, view, []models.EntityNode{node}, models.EpisodicNode{}, nil)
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
		groupIDs = []string{g.root.View(nil).GroupID()}
	}
	for _, groupID := range groupIDs {
		if err := models.ValidateGroupID(groupID); err != nil {
			return nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the filter group ID %q is invalid: %s", groupID, err.Error()))
		}
	}
	helpers := g.episodeHelpers()
	var merged []models.EpisodicNode
	for _, groupID := range groupIDs {
		view := g.root.View(&groupID)
		episodes, err := helpers.retrieveEpisodes(ctx, view, *f.EndTime, lastN, f.Source, f.SagaID)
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

	view, err := g.resolveGroupScope(nil)
	if err != nil {
		return EpisodeContents{}, err
	}
	repos := g.repos(ctx, view)
	episode, err := repos.episodes.GetByUUID(ctx, episodeUUID)
	if err != nil {
		return EpisodeContents{}, err
	}
	edges, err := repos.edges.GetEntityEdgeByUUIDs(ctx, episode.EntityEdges)
	if err != nil {
		return EpisodeContents{}, err
	}
	nodes, err := g.episodeHelpers().mentionedNodes(ctx, view, []string{episode.UUID})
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

	view, err := g.resolveGroupScope(&groupID)
	if err != nil {
		return nil, err
	}
	return g.repos(ctx, view).entities.GetByUUIDs(ctx, uuids)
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
		scoped = []string{g.root.View(nil).GroupID()}
	}
	for _, groupID := range scoped {
		if err := models.ValidateGroupID(groupID); err != nil {
			return nil, nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the group ID %q is invalid: %s", groupID, err.Error()))
		}
	}
	return g.buildAndSaveCommunities(ctx, scoped)
}

// Production episodeHelpers over the injected root driver. Every
// statement is fixed text with bound parameters dispatched through the
// shared view-gated path; the deletes skip dispatch on empty inputs,
// which matches an empty IN-list match.

type rootEpisodeHelpers struct{ rootQueries }

// qMentionedNodes loads the distinct entities the episodes mention
// (falkordb graph_ops.py:214-221, same shape as search_utils.py:131-158).
const qMentionedNodes = `
MATCH (episode:Episodic)-[:MENTIONS]->(n:Entity)
WHERE episode.uuid IN $uuids
RETURN DISTINCT
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`

// qNodeEpisodeCount counts the MENTIONS edges pointing at one entity:
// the count decides whether the node dies with the removed episode
// (graphiti.py:2206-2212).
const qNodeEpisodeCount = `
MATCH (e:Episodic)-[:MENTIONS]->(n:Entity {uuid: $uuid})
RETURN count(*) AS episode_count`

// qEpisodesByNode lists the distinct episodes mentioning one entity, the
// input of that node's summary rebuild (episode_node_ops.py:225-238).
const qEpisodesByNode = `
MATCH (e:Episodic)-[r:MENTIONS]->(n:Entity {uuid: $entity_node_uuid})
RETURN DISTINCT
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges`

// qDeleteEntityEdges hard-deletes edges by UUID across the MENTIONS,
// RELATES_TO and HAS_MEMBER kinds (entity_edge_ops.py:115-129).
const qDeleteEntityEdges = `
MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER]->(m)
WHERE e.uuid IN $uuids
DELETE e`

// qDeleteEntityNodes hard-deletes entity nodes with their incident edges
// (entity_node_ops.py:131-145).
const qDeleteEntityNodes = `
MATCH (n:Entity)
WHERE n.uuid IN $uuids
DETACH DELETE n`

// qDeleteEpisode is the episode's detach delete: the node and every
// incident edge go together, which is what kills the saga-chain edges
// without relinking (episode_node_ops.py:82-102).
const qDeleteEpisode = `
MATCH (n {uuid: $uuid})
WHERE n:Entity OR n:Episodic OR n:Community
OPTIONAL MATCH (n)-[r]-()
WITH collect(r.uuid) AS edge_uuids, n
DETACH DELETE n
RETURN edge_uuids`

// qRetrieveEpisodesWindow is the group-scoped window query: the
// reference-time upper bound, the optional source filter, newest first,
// limited, then reversed into chronological order by the caller. The %s
// hole takes the optional source clause.
const qRetrieveEpisodesWindow = `
MATCH (e:Episodic)
WHERE e.valid_at <= $reference_time
AND e.group_id IN $group_ids%s
RETURN
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`

// qRetrieveEpisodesSaga is the saga-scoped variant: episodes of the named
// saga within the group (episode_node_ops.py:240-299, the pinned
// FalkorDB implementation of graphiti.py:1251-1260).
const qRetrieveEpisodesSaga = `
MATCH (s:Saga {name: $saga_name, group_id: $group_id})-[:HAS_EPISODE]->(e:Episodic)
WHERE e.valid_at <= $reference_time%s
RETURN
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`

func (h rootEpisodeHelpers) mentionedNodes(ctx context.Context, view *driver.GraphView, episodeUUIDs []string) ([]models.EntityNode, error) {
	if len(episodeUUIDs) == 0 {
		return nil, nil
	}
	rows, err := h.execViewQuery(ctx, view, "mentioned-nodes", qMentionedNodes, map[string]any{
		"uuids": episodeUUIDs,
	})
	if err != nil {
		return nil, err
	}
	nodes, err := entityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError("mentioned-nodes", err)
	}
	return nodes, nil
}

func (h rootEpisodeHelpers) nodeEpisodeCount(ctx context.Context, view *driver.GraphView, nodeUUID string) (int, error) {
	const op = "node-episode-count"
	rows, err := h.execViewQuery(ctx, view, op, qNodeEpisodeCount, map[string]any{
		"uuid": nodeUUID,
	})
	if err != nil {
		return 0, err
	}
	if len(rows) == 0 {
		return 0, grapherr.QueryError(op, fmt.Errorf(
			"the MENTIONS count query for entity %s returned no rows; the graph may be inconsistent. Re-run the removal or inspect the entity's mentions",
			nodeUUID))
	}
	count, err := rowInt(rows[0], "episode_count")
	if err != nil {
		return 0, grapherr.QueryError(op, err)
	}
	return count, nil
}

func (h rootEpisodeHelpers) episodesByNode(ctx context.Context, view *driver.GraphView, nodeUUID string) ([]models.EpisodicNode, error) {
	const op = "episodes-by-node"
	rows, err := h.execViewQuery(ctx, view, op, qEpisodesByNode, map[string]any{
		"entity_node_uuid": nodeUUID,
	})
	if err != nil {
		return nil, err
	}
	episodes, err := episodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	return episodes, nil
}

// distinctByUUID mirrors the RETURN DISTINCT the MENTIONS lookups carry
// in their pinned form: one entry per node or episode. The server
// collapses duplicate rows through the query's DISTINCT; the consume
// sites collapse again, so duplicated MENTIONS edges (for example a
// replayed episode add) can never surface as duplicate survivors, double
// rebuilds or shifted batch boundaries even if a regression drops the
// keyword between query construction and the store.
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

func (h rootEpisodeHelpers) deleteEntityEdges(ctx context.Context, view *driver.GraphView, uuids []string) error {
	if len(uuids) == 0 {
		return nil
	}
	_, err := h.execViewQuery(ctx, view, "delete-entity-edges", qDeleteEntityEdges, map[string]any{
		"uuids": uuids,
	})
	return err
}

func (h rootEpisodeHelpers) deleteEntityNodes(ctx context.Context, view *driver.GraphView, uuids []string) error {
	if len(uuids) == 0 {
		return nil
	}
	_, err := h.execViewQuery(ctx, view, "delete-entity-nodes", qDeleteEntityNodes, map[string]any{
		"uuids": uuids,
	})
	return err
}

func (h rootEpisodeHelpers) deleteEpisode(ctx context.Context, view *driver.GraphView, uuid string) error {
	_, err := h.execViewQuery(ctx, view, "delete-episode", qDeleteEpisode, map[string]any{
		"uuid": uuid,
	})
	return err
}

func (h rootEpisodeHelpers) retrieveEpisodes(ctx context.Context, view *driver.GraphView, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error) {
	const op = "retrieve-episodes"
	sourceClause := ""
	params := map[string]any{
		"reference_time": utils.FormatPythonISO(reference),
		"num_episodes":   lastN,
	}
	if source != nil {
		sourceClause = "\nAND e.source = $source"
		params["source"] = string(*source)
	}
	var query string
	if saga != nil {
		query = fmt.Sprintf(qRetrieveEpisodesSaga, sourceClause)
		params["saga_name"] = *saga
		params["group_id"] = view.GroupID()
	} else {
		query = fmt.Sprintf(qRetrieveEpisodesWindow, sourceClause)
		params["group_ids"] = []string{view.GroupID()}
	}
	rows, err := h.execViewQuery(ctx, view, op, query, params)
	if err != nil {
		return nil, err
	}
	episodes, err := episodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	// The query returns newest first; the documented contract is
	// chronological order, so reverse in place.
	slices.Reverse(episodes)
	return episodes, nil
}
