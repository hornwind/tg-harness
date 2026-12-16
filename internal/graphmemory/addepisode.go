// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
	"github.com/hornwind/tg-harness/internal/metrics"
)

const opAddEpisode = "add-episode"

// AddEpisodeRequest is one ingestion call. ReferenceTime is required: nil
// is rejected before any work. EpisodeUUID present selects the
// get-or-create path: an existing UUID re-adds (stored content wins), an
// absent one is created carrying the caller's UUID verbatim.
// PreviousEpisodeUUIDs nil means "use the prior-episode window"; a non-nil
// empty list means "no prior context".
type AddEpisodeRequest struct {
	Name                 string
	Content              string
	Source               models.SourceKind
	SourceDescription    string
	ReferenceTime        *time.Time
	PreviousEpisodeUUIDs []string
	EpisodeUUID          *string // present = get-or-create path
	UpdateCommunities    *bool   // nil = false
	GroupID              *string // per-call override

	// BeforePersist, when set, fires exactly once, immediately before the
	// first episode-semantic mutation dispatch of this call: episode,
	// entity node, MENTIONS, RELATES_TO, saga or community writes, on
	// whichever path reaches one. An error it returns prevents all of those
	// writes. Readiness and index setup is infrastructure, never an episode
	// mutation, and does not fire it. A nil hook leaves the call behaving
	// exactly as if the field did not exist. The callback receives the
	// call's live context; do not reenter the engine from it.
	BeforePersist func(ctx context.Context) error
}

// AddEpisodeResult is the whole add's outcome: the effective episode, the
// MENTIONS edges created this call, the hydrated nodes, every resolved and
// invalidated entity edge, and (once community updates are wired and
// enabled) the community results.
type AddEpisodeResult struct {
	Episode        models.EpisodicNode
	EpisodicEdges  []models.MentionsEdge
	Nodes          []models.EntityNode
	Edges          []models.EntityEdge
	Communities    []models.CommunityNode
	CommunityEdges []models.CommunityMembershipEdge
}

// AddEpisode runs the thirteen-step ingestion pipeline. Step order is
// contractual: (1) validate the type configuration and stamp now, (2)
// resolve the group scope and borrow its view, (3) tracing is excluded,
// (4) gather prior-episode context, (5) get or create the current episode,
// (6) the default edge-type map is precomputed at construction, (7-8)
// extract and resolve nodes, (9) extract and resolve edges with the
// self-loop and invalidation rules, (10) extract node attributes and
// summaries, (11) build MENTIONS, blank raw content when disabled and
// persist episodes, entity nodes, MENTIONS then RELATES_TO, (12) saga
// chaining, (13) community updates when enabled.
//
// The combined_english extraction mode replaces the separate entity and
// edge extraction calls of steps 7-9 with one combined call when the
// episode's source kind is exactly text; every other source kind, and the
// default separate mode, keep the route above, and resolution plus all
// later steps run unchanged on either branch.
//
// Re-adding an existing episode UUID is get-or-update, not idempotent: the
// stored name and content win, entity_edges are REPLACED with the new
// extraction's UUIDs and fresh MENTIONS edges are created. Crash-replay of
// the same add therefore duplicates MENTIONS by design; replay
// deduplication belongs to the caller's journal.
//
// A non-nil BeforePersist request field fires once, immediately before the
// first semantic write among steps 11-13, on whichever path reaches one;
// its error aborts before any semantic persistence.
//
// Failure between the persistence points leaves partial state (no
// transactions); the error surfaces rather than hiding it.
func (g *GraphMemory) AddEpisode(ctx context.Context, req AddEpisodeRequest) (result *AddEpisodeResult, err error) {
	started := time.Now()
	defer func() {
		outcome := "success"
		if err != nil {
			outcome = "error"
		} else if result != nil && len(result.Nodes) == 0 && len(result.Edges) == 0 {
			outcome = "empty"
		}
		metrics.GraphMemoryOperationDuration.WithLabelValues("add_episode", outcome).Observe(time.Since(started).Seconds())
	}()
	ctx, release, err := g.beginOp(ctx, opAddEpisode)
	if err != nil {
		return nil, err
	}
	defer release()

	// The optional mutation-boundary hook rides the call context: every
	// repository bundle resolved below sees the same gate, so the first
	// semantic write anywhere in the pipeline - including the community
	// updates that resolve their own bundle - fires it exactly once.
	if req.BeforePersist != nil {
		ctx = withPersistGate(ctx, &persistGate{hook: req.BeforePersist})
	}

	if req.ReferenceTime == nil {
		return nil, grapherr.NewValidationError(opAddEpisode,
			"ReferenceTime is required: pass the reference time the episode's content is interpreted against (a nil pointer reads as absent, and upstream has no fallback)")
	}

	// Step 1: configuration was validated at construction; stamp now.
	now := g.clock.Now().UTC()

	// Step 2: resolve the request scope and bind the group's storage.
	bound, err := g.bound(ctx, req.GroupID)
	if err != nil {
		return nil, err
	}

	// Step 4: prior-episode context for extraction.
	prev, err := g.priorContext(ctx, bound, req)
	if err != nil {
		return nil, err
	}

	// Step 5: get or create the current episode. The fetched episode wins
	// on re-add: caller name, content, source and reference time are
	// discarded. A supplied UUID no store holds creates the episode with
	// that UUID verbatim.
	episode, err := g.getOrCreateEpisode(ctx, bound, req, now)
	if err != nil {
		return nil, err
	}

	// Steps 7-9: extraction and resolution. The combined mode replaces the
	// separate entity and edge extraction calls with one combined call for
	// episodes whose source kind is exactly text; every other source kind,
	// and the separate mode, keep the separate route. The stats accumulator
	// is observability only: it counts parsed and skipped extraction items
	// for the empty-extraction warn below.
	var stats extractionStats
	var extracted []models.EntityNode
	var nodeEpisodeIdx map[string][]int
	var resolvedEdges, invalidatedEdges, newEdges []models.EntityEdge
	var nodes []models.EntityNode
	var uuidMap map[string]string
	if g.extractionMode == ExtractionModeCombinedEnglish && episode.Source == models.SourceText {
		// The combined node set is complete (helper-materialized endpoints
		// included), so it resolves exactly once and the tail folds an empty
		// materialized list, a no-op pass through the merge step, so no
		// endpoint resolves a second time. nodeEpisodeIdx stays nil, so the
		// processEpisodeData fallback gives every final node a
		// current-episode MENTIONS edge.
		out, err := g.combinedExtraction(ctx, episode, prev, combinedEnglishInstructions, &stats)
		if err != nil {
			return nil, err
		}
		nodes, uuidMap, err = g.resolveNodes(ctx, bound, out.nodes, episode, prev)
		if err != nil {
			return nil, err
		}
		resolvedEdges, invalidatedEdges, newEdges, nodes, err = g.resolveEdgeTail(ctx, bound, episode, prev, out.edges, nil, nodes, uuidMap)
		if err != nil {
			return nil, err
		}
	} else {
		// Steps 7-8: extract nodes, then resolve them against store
		// candidates. Assign the outer nodeEpisodeIdx with '='; a ':=' here
		// shadows it, and the missing-key MENTIONS fallback in
		// processEpisodeData masks the loss.
		extracted, nodeEpisodeIdx, err = g.extractNodes(ctx, episode, prev, &stats)
		if err != nil {
			return nil, err
		}
		nodes, uuidMap, err = g.resolveNodes(ctx, bound, extracted, episode, prev)
		if err != nil {
			return nil, err
		}

		// Step 9: extract edges over the extracted nodes, fold materialized
		// endpoints into the resolved set, drop the new self-loops, then
		// resolve against the existing graph.
		resolvedEdges, invalidatedEdges, newEdges, nodes, err = g.extractAndResolveEdges(ctx, bound, episode, prev, &extracted, nodes, uuidMap, &stats)
		if err != nil {
			return nil, err
		}
	}
	entityEdges, edgeWrites := reconcileEpisodeEdges(resolvedEdges, invalidatedEdges)

	// Step 10: node attributes (custom types only), summaries and name
	// embeddings.
	hydrated, err := g.extractNodeAttributes(ctx, nodes, episode, prev, newEdges)
	if err != nil {
		return nil, err
	}

	// An empty extraction is a valid success, but it must be visible:
	// the episode persists without graph content and the caller's journal
	// would otherwise report a plain completion. The content length is
	// read here, before step 11 can blank the stored content.
	if len(hydrated) == 0 && len(entityEdges) == 0 {
		g.logger.WithString("op", opAddEpisode).
			WithString("episode_uuid", episode.UUID).
			WithInt("content_length", len(episode.Content)).
			WithInt("nodes_parsed", stats.nodesParsed).
			WithInt("nodes_skipped", stats.nodesSkipped).
			WithInt("edges_parsed", stats.edgesParsed).
			WithInt("edges_skipped", stats.edgesSkipped).
			Warn(emptyExtractionWarn)
	}

	// Step 11: MENTIONS, raw-content blanking and the four persistence
	// points in upstream order.
	episodicEdges, episode, err := g.processEpisodeData(ctx, bound, episode, hydrated, entityEdges, edgeWrites, now, nodeEpisodeIdx)
	if err != nil {
		return nil, err
	}

	// Step 12: saga chain and watermarks.
	if err := g.processSaga(ctx, bound, episode, now); err != nil {
		return nil, err
	}

	// Step 13: communities only when enabled; the result fields stay empty
	// otherwise (and until the community seam is wired).
	communities, communityEdges, err := g.updateCommunitiesIfEnabled(ctx, bound, req, episode, hydrated)
	if err != nil {
		return nil, err
	}

	return &AddEpisodeResult{
		Episode:        episode,
		EpisodicEdges:  episodicEdges,
		Nodes:          hydrated,
		Edges:          entityEdges,
		Communities:    communities,
		CommunityEdges: communityEdges,
	}, nil
}

// resolveGroup resolves the effective group ID (per-call override, then
// config default; empty means the unset group "_") and validates it before
// graph-key selection. An explicit per-call empty string is preserved
// verbatim; a nil result means the unset group.
func (g *GraphMemory) resolveGroup(groupID *string) (*string, error) {
	if groupID != nil {
		if err := models.ValidateGroupID(*groupID); err != nil {
			return nil, grapherr.NewValidationError(opAddEpisode,
				fmt.Sprintf("the request group ID is invalid: %s", err.Error()))
		}
		return groupID, nil
	}
	if g.groupID == "" {
		return nil, nil //nolint:nilnil // a nil group ID is the documented unset-group result, not a failure
	}
	if err := models.ValidateGroupID(g.groupID); err != nil {
		return nil, grapherr.NewValidationError(opAddEpisode,
			fmt.Sprintf("the configured group ID is invalid: %s", err.Error()))
	}
	return &g.groupID, nil
}

// priorContext returns the extraction context episodes: the caller's
// explicit previous UUIDs when supplied (an empty non-nil list means no
// context), else the prior-episode window of the request's source with
// limit 10 in chronological order.
func (g *GraphMemory) priorContext(ctx context.Context, bound boundStorage, req AddEpisodeRequest) ([]models.EpisodicNode, error) {
	if req.PreviousEpisodeUUIDs != nil {
		return bound.ops.episodes.GetByUUIDs(ctx, req.PreviousEpisodeUUIDs)
	}
	return bound.ops.queries.PriorEpisodes(ctx, *req.ReferenceTime, req.Source, relevantSchemaLimit)
}

// getOrCreateEpisode returns a fresh episode node for a new add, the
// stored episode for a re-add, or - when the caller supplied a UUID no
// store holds - a newly constructed episode carrying that UUID verbatim,
// so the caller owns the episode's identity from creation. Only a
// not-found lookup falls back to construction; every other failure
// (including the empty-UUID validation reject) surfaces unchanged.
func (g *GraphMemory) getOrCreateEpisode(ctx context.Context, bound boundStorage, req AddEpisodeRequest, now time.Time) (models.EpisodicNode, error) {
	episodeUUID := ""
	if req.EpisodeUUID == nil {
		var err error
		episodeUUID, err = g.newUUID(opAddEpisode)
		if err != nil {
			return models.EpisodicNode{}, err
		}
	} else {
		episode, err := bound.ops.episodes.GetByUUID(ctx, *req.EpisodeUUID)
		if err == nil {
			return episode, nil
		}
		if !isNotFound(err) {
			return models.EpisodicNode{}, err
		}
		episodeUUID = *req.EpisodeUUID
	}
	// The reference time is carried verbatim, caller offset included;
	// only creation stamps are UTC.
	return models.EpisodicNode{
		UUID:              episodeUUID,
		GroupID:           bound.group,
		Name:              req.Name,
		Content:           req.Content,
		Source:            req.Source,
		SourceDescription: req.SourceDescription,
		ValidAt:           *req.ReferenceTime,
		CreatedAt:         now,
	}, nil
}

// extractAndResolveEdges is pipeline step 9: edge extraction over the
// extracted nodes, then the shared post-extraction edge tail.
func (g *GraphMemory) extractAndResolveEdges(ctx context.Context, bound boundStorage, episode models.EpisodicNode, prev []models.EpisodicNode, extracted *[]models.EntityNode, nodes []models.EntityNode, uuidMap map[string]string, stats *extractionStats) (resolved, invalidated, newEdges []models.EntityEdge, folded []models.EntityNode, err error) {
	edges, materialized, err := g.extractEdges(ctx, episode, extracted, prev, stats)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	return g.resolveEdgeTail(ctx, bound, episode, prev, edges, materialized, nodes, uuidMap)
}

// resolveEdgeTail is the shared post-extraction edge tail: fold
// materialized endpoints into the resolved set, remap edge endpoints
// through the resolution map, then resolve against the store's existing
// edges.
func (g *GraphMemory) resolveEdgeTail(ctx context.Context, bound boundStorage, episode models.EpisodicNode, prev []models.EpisodicNode, edges []models.EntityEdge, materialized []models.EntityNode, nodes []models.EntityNode, uuidMap map[string]string) (resolved, invalidated, newEdges []models.EntityEdge, folded []models.EntityNode, err error) {
	nodes, uuidMap, err = g.mergeMaterializedEndpointNodes(ctx, bound, materialized, episode, prev, nodes, uuidMap)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	edges = resolveEdgePointers(edges, uuidMap)
	resolved, invalidated, newEdges, err = g.resolveExtractedEdges(ctx, bound, episode, edges, nodes)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	return resolved, invalidated, newEdges, nodes, nil
}

// extractNodeAttributes is pipeline step 10: per-node attribute extraction
// for custom-typed entities (the call site where a required custom field
// arriving absent fails the whole add), batch summaries in flights, then
// one batch embed of every entity description.
func (g *GraphMemory) extractNodeAttributes(ctx context.Context, nodes []models.EntityNode, episode models.EpisodicNode, prev []models.EpisodicNode, newEdges []models.EntityEdge) ([]models.EntityNode, error) {
	const op = "extract-node-attributes"
	if len(nodes) == 0 {
		return nodes, nil
	}

	// Only nodes whose type declares fields participate; a node without an
	// applicable type keeps its prior attributes untouched.
	var attrIndices []int
	var attrSets []models.FieldSet
	for i, node := range nodes {
		if fs, ok := g.entityTypeForNode(node); ok && len(fs.Fields) > 0 {
			attrIndices = append(attrIndices, i)
			attrSets = append(attrSets, fs)
		}
	}
	if len(attrIndices) > 0 {
		results, err := fanout.RunBounded(ctx, g.maxCoroutines, len(attrIndices), func(ctx context.Context, j int) (models.Attributes, error) {
			return g.extractNodeAttributesOne(ctx, nodes[attrIndices[j]], attrSets[j], episode, prev)
		})
		if err != nil {
			return nil, err
		}
		for j, i := range attrIndices {
			nodes[i].Attributes = results[j]
		}
	}

	if err := g.summarizeNodes(ctx, nodes, episode, prev, newEdges); err != nil {
		return nil, err
	}

	// Embed the final names after summary generation.
	documents := make([]string, 0, len(nodes))
	indices := make([]int, 0, len(nodes))
	for i, node := range nodes {
		if node.Name == "" {
			continue
		}
		indices = append(indices, i)
		documents = append(documents, nodeEmbeddingText(node))
	}
	if len(documents) > 0 {
		vectors, err := g.emb.EmbedBatch(ctx, documents)
		if err != nil {
			return nil, classifyEmbedError(op, err)
		}
		if len(vectors) != len(documents) {
			return nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the embedder returned %d vectors for %d entity descriptions; every batch input must produce exactly one vector",
				len(vectors), len(documents)))
		}
		for j, i := range indices {
			nodes[i].NameEmbedding = vectors[j]
		}
	}
	return nodes, nil
}

// entityTypeForNode returns the custom field set for the node's first
// label that names a configured custom type.
func (g *GraphMemory) entityTypeForNode(node models.EntityNode) (models.FieldSet, bool) {
	for _, label := range node.Labels {
		if fs, ok := g.entityTypes[label]; ok {
			return fs, true
		}
	}
	return models.FieldSet{}, false
}

// extractNodeAttributesOne runs the attribute prompt for one node, merges
// the response over the node's prior attributes (overlay mode: omitted and
// cap-dropped fields keep prior values) and validates the merged set
// against the descriptor: a required field arriving absent fails here.
func (g *GraphMemory) extractNodeAttributesOne(ctx context.Context, node models.EntityNode, fs models.FieldSet, episode models.EpisodicNode, prev []models.EpisodicNode) (models.Attributes, error) {
	const op = "extract-node-attributes"
	system, user, err := prompts.RenderNodeAttributes(prompts.NodeAttributesInput{
		PreviousEpisodes: episodeRefs(prev),
		EpisodeContent:   episode.Content,
		Node: utils.Object{
			{Key: "name", Value: node.Name},
			{Key: "entity_types", Value: stringsOrObject(node.Labels)},
			{Key: "attributes", Value: attributesObject(node.Attributes)},
		},
	})
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	system = prompts.AppendAttributePreamble(system, true)
	raw, err := g.generate(ctx, op, llm.TierSmall, system, user, prompts.FieldSetSchema(fs, ""))
	if err != nil {
		return nil, err
	}
	merged, err := prompts.ParseExtractAttributes(raw, fs, false, node.Attributes, g.logger)
	if err != nil {
		return nil, err
	}
	if err := fs.Validate(merged); err != nil {
		return nil, grapherr.NewValidationError(op, fmt.Sprintf(
			"entity %s (uuid %s) failed attribute validation: %s",
			node.Name, node.UUID, err.Error()))
	}
	return merged, nil
}

// attributesObject renders an attribute map as an ordered prompt object
// with sorted keys; attribute slices widen to the repr list shape.
func attributesObject(attrs models.Attributes) utils.Object {
	out := make(utils.Object, 0, len(attrs))
	for _, key := range slices.Sorted(maps.Keys(attrs)) {
		out = append(out, utils.KV{Key: key, Value: reprValue(attrs[key])})
	}
	return out
}

func stringsOrObject(values []string) any {
	out := make([]any, len(values))
	for i, value := range values {
		out[i] = value
	}
	return out
}

// reprValue widens typed attribute slices to []any and passes scalars
// through, the shapes the repr renderer supports.
func reprValue(value any) any {
	switch typed := value.(type) {
	case []string:
		return stringsOrObject(typed)
	case []int64:
		out := make([]any, len(typed))
		for i, v := range typed {
			out[i] = v
		}
		return out
	case []float64:
		out := make([]any, len(typed))
		for i, v := range typed {
			out[i] = v
		}
		return out
	case []bool:
		out := make([]any, len(typed))
		for i, v := range typed {
			out[i] = v
		}
		return out
	default:
		return value
	}
}

// summaryShortcuts and flight sizing mirror the pinned summary rules.
const (
	maxSummaryChars     = 1000
	summaryAppendBudget = 2 * maxSummaryChars
	summaryFlightSize   = 30
)

var sentenceEndRe = regexp.MustCompile(`[.!?](?:\s|$)`)

// summarizeNodes builds entity summaries: nodes whose summary plus their
// new-edge facts fit the append budget keep the concatenation without an
// LLM call; the rest go to the batch summary prompt in flights.
func (g *GraphMemory) summarizeNodes(ctx context.Context, nodes []models.EntityNode, episode models.EpisodicNode, prev []models.EpisodicNode, newEdges []models.EntityEdge) error {
	factsByNode := make(map[string][]string, len(newEdges))
	for _, edge := range newEdges {
		if edge.Fact == "" {
			continue
		}
		factsByNode[edge.SourceNodeUUID] = append(factsByNode[edge.SourceNodeUUID], edge.Fact)
		factsByNode[edge.TargetNodeUUID] = append(factsByNode[edge.TargetNodeUUID], edge.Fact)
	}

	var needingLLM []int
	for i, node := range nodes {
		summary := node.Summary
		if facts := factsByNode[node.UUID]; len(facts) > 0 {
			summary = strings.TrimSpace(fmt.Sprintf("%s\n%s", node.Summary, strings.Join(facts, "\n")))
		}
		if summary != "" && len([]rune(summary)) <= summaryAppendBudget {
			nodes[i].Summary = summary
			continue
		}
		// Upstream skips the LLM only when no episode exists at all; this
		// path always carries the episode, so an empty-summary node goes
		// through even when the episode content is empty.
		needingLLM = append(needingLLM, i)
	}
	if len(needingLLM) == 0 {
		return nil
	}

	flights := make([][]int, 0, len(needingLLM))
	for start := 0; start < len(needingLLM); start += summaryFlightSize {
		end := min(start+summaryFlightSize, len(needingLLM))
		chunk := needingLLM[start:end]
		if !summaryFlightHasCollision(chunk, nodes) {
			flights = append(flights, chunk)
			continue
		}
		flights = append(flights, splitSummaryFlights(chunk, nodes)...)
	}
	_, err := fanout.RunBounded(ctx, g.maxCoroutines, len(flights), func(ctx context.Context, f int) ([]models.EntityNode, error) {
		flight := flights[f]
		entities := make([]prompts.SummaryEntity, len(flight))
		for j, i := range flight {
			entities[j] = prompts.SummaryEntity{Name: nodes[i].Name, Summary: nodes[i].Summary}
		}
		system, user, err := prompts.RenderSummariesBatch(prompts.SummariesBatchInput{
			PreviousEpisodes: episodeRefs(prev),
			EpisodeContent:   episode.Content,
			Entities:         entities,
		})
		if err != nil {
			return nil, grapherr.QueryError("summarize-nodes", err)
		}
		raw, err := g.generate(ctx, "summarize-nodes", llm.TierSmall, system, user, prompts.SummarizedEntitiesSchema())
		if err != nil {
			return nil, err
		}
		parsed, err := prompts.ParseSummarizeNodes(raw, g.logger)
		if err != nil {
			return nil, err
		}
		byName := make(map[string]int, len(flight))
		for j, i := range flight {
			byName[strings.ToLower(nodes[i].Name)] = j
		}
		for _, summarized := range parsed.Summaries {
			j, ok := byName[strings.ToLower(summarized.Name)]
			if !ok {
				g.logger.WithString("op", "summarize-nodes").
					WithString("name", truncateRunes(summarized.Name, 30)).
					Warn("summary response named an entity outside the flight; the summary is skipped")
				continue
			}
			nodes[flight[j]].Summary = truncateAtSentence(summarized.Summary, maxSummaryChars)
		}
		return nil, nil
	})
	return err
}

// summaryFlightHasCollision reports whether one chunk of at most
// summaryFlightSize entries repeats a case-insensitive name, avoiding extra
// per-flight maps for the ordinary collision-free case.
func summaryFlightHasCollision(flight []int, nodes []models.EntityNode) bool {
	var lowered [summaryFlightSize]string
	for i, index := range flight {
		lowered[i] = strings.ToLower(nodes[index].Name)
		for j := range i {
			if lowered[j] == lowered[i] {
				return true
			}
		}
	}
	return false
}

// splitSummaryFlights removes case-insensitive name collisions from one
// summary flight while keeping input order, using first-fit placement.
func splitSummaryFlights(flight []int, nodes []models.EntityNode) [][]int {
	var out [][]int
	var names []map[string]struct{}
	for _, index := range flight {
		key := strings.ToLower(nodes[index].Name)
		placed := false
		for f := range out {
			if _, collision := names[f][key]; collision {
				continue
			}
			out[f] = append(out[f], index)
			names[f][key] = struct{}{}
			placed = true
			break
		}
		if placed {
			continue
		}
		out = append(out, []int{index})
		names = append(names, map[string]struct{}{key: {}})
	}
	return out
}

// reconcileEpisodeEdges returns one canonical edge per relationship identity
// in first-seen order and the write rows persistence receives. Resolved rows
// stay authoritative for custom attributes and remain in their original order
// as deltas for the repository's additive merge; invalidated copies of those
// identities are dropped. Invalidated-only rows also stay in original order
// for persistence, while the canonical edge carries the last row's payload.
// Temporal/provenance metadata reconciled across all copies (episodes union,
// earliest invalid_at, preserved expired_at) is applied to every kept write
// row and to the canonical edge.
func reconcileEpisodeEdges(resolved, invalidated []models.EntityEdge) (canonical, writes []models.EntityEdge) {
	type identity struct {
		groupID string
		uuid    string
	}
	type accumulated struct {
		edge      models.EntityEdge
		resolved  bool
		episodes  []string
		invalidAt *time.Time
		expiredAt *time.Time
	}
	entries := make([]accumulated, 0, len(resolved)+len(invalidated))
	positions := make(map[identity]int, len(resolved)+len(invalidated))

	add := func(edge models.EntityEdge, isResolved bool) {
		key := identity{groupID: edge.GroupID, uuid: edge.UUID}
		pos, ok := positions[key]
		if !ok {
			pos = len(entries)
			positions[key] = pos
			entries = append(entries, accumulated{
				edge:     edge,
				resolved: isResolved,
				episodes: slices.Clone(edge.Episodes),
			})
		} else {
			cur := &entries[pos]
			for _, uuid := range edge.Episodes {
				if !slices.Contains(cur.episodes, uuid) {
					cur.episodes = append(cur.episodes, uuid)
				}
			}
			if isResolved || !cur.resolved {
				// Later rows replace base fields just as later rows replace
				// them in storage; a resolved row is never replaced by a stale
				// invalidation copy.
				cur.edge = edge
			}
			cur.resolved = cur.resolved || isResolved
		}
		cur := &entries[pos]
		if edge.InvalidAt != nil && (cur.invalidAt == nil || edge.InvalidAt.Before(*cur.invalidAt)) {
			invalidAt := *edge.InvalidAt
			cur.invalidAt = &invalidAt
		}
		if edge.ExpiredAt != nil && (cur.expiredAt == nil || edge.ExpiredAt.Before(*cur.expiredAt)) {
			expiredAt := *edge.ExpiredAt
			cur.expiredAt = &expiredAt
		}
	}

	for _, edge := range resolved {
		add(edge, true)
	}
	for _, edge := range invalidated {
		add(edge, false)
	}

	canonical = make([]models.EntityEdge, len(entries))
	for i := range entries {
		edge := entries[i].edge
		edge.Episodes = entries[i].episodes
		edge.InvalidAt = entries[i].invalidAt
		edge.ExpiredAt = entries[i].expiredAt
		entries[i].edge = edge
		canonical[i] = edge
	}
	withMetadata := func(edge models.EntityEdge) models.EntityEdge {
		key := identity{groupID: edge.GroupID, uuid: edge.UUID}
		meta := entries[positions[key]].edge
		edge.Episodes = meta.Episodes
		edge.InvalidAt = meta.InvalidAt
		edge.ExpiredAt = meta.ExpiredAt
		return edge
	}

	writes = make([]models.EntityEdge, 0, len(resolved)+len(invalidated))
	for _, edge := range resolved {
		writes = append(writes, withMetadata(edge))
	}
	for _, edge := range invalidated {
		key := identity{groupID: edge.GroupID, uuid: edge.UUID}
		if entries[positions[key]].resolved {
			continue
		}
		writes = append(writes, withMetadata(edge))
	}
	return canonical, writes
}

// truncateAtSentence truncates at the last sentence boundary before the
// limit, falling back to the hard limit when the text has none.
func truncateAtSentence(text string, maxChars int) string {
	runes := []rune(text)
	if len(runes) <= maxChars {
		return text
	}
	truncated := string(runes[:maxChars])
	loc := sentenceEndRe.FindAllStringIndex(truncated, -1)
	if len(loc) == 0 {
		return strings.TrimSpace(truncated)
	}
	last := loc[len(loc)-1]
	// loc carries byte offsets into truncated, not rune indices into the
	// original slice; the regexp matches whole runes, so the offset is
	// always a valid UTF-8 boundary and slicing the byte string there is
	// safe and stays within the cap.
	return strings.TrimSpace(truncated[:last[1]])
}

// processEpisodeData is pipeline step 11: build the MENTIONS edges, blank
// the stored content when raw storage is disabled, replace the episode's
// entity-edge list and persist episodes, entity nodes, MENTIONS and
// RELATES_TO in that order.
func (g *GraphMemory) processEpisodeData(ctx context.Context, bound boundStorage, episode models.EpisodicNode, nodes []models.EntityNode, entityEdges, edgeWrites []models.EntityEdge, now time.Time, nodeEpisodeIndex map[string][]int) ([]models.MentionsEdge, models.EpisodicNode, error) {
	const op = "process-episode-data"
	episodicEdges := buildMentionsEdges(nodes, []string{episode.UUID}, now, nodeEpisodeIndex)
	for i := range episodicEdges {
		uuid, err := g.newUUID(op)
		if err != nil {
			return nil, models.EpisodicNode{}, err
		}
		episodicEdges[i].UUID = uuid
	}

	episode.EntityEdges = make([]string, len(entityEdges))
	for i, edge := range entityEdges {
		episode.EntityEdges[i] = edge.UUID
	}
	if !g.storeRaw {
		// The same mutated object is persisted and returned, so the blank
		// lands in both.
		episode.Content = ""
	}

	// Episodes first: get-or-update stores a new episode as given and, on
	// re-add, keeps the stored name/content while adopting the replaced
	// entity-edge list.
	episode, err := bound.ops.edges.SaveEpisodeGetOrUpdate(ctx, episode)
	if err != nil {
		return nil, models.EpisodicNode{}, err
	}

	// Entity nodes next; each node is its own statement because labels mix.
	if len(nodes) > 0 {
		if err := g.ensureNodeEmbeddings(ctx, op, nodes); err != nil {
			return nil, models.EpisodicNode{}, err
		}
		// The last identity check and the entity batch are one critical
		// section, exactly as in the triplet path: a concurrent writer of
		// one name must be adopted, not duplicated. Extraction and resolution
		// stay outside the guard. Adoption refreshes a changed embedding
		// document inside the guard before this save.
		identityRemap, releaseIdentities, err := g.adoptStoredIdentities(ctx, bound, nodes)
		if err != nil {
			return nil, models.EpisodicNode{}, err
		}
		saveErr := func() error {
			// Deferred so a panic in the save cannot leak the identity and
			// block every later writer of these names.
			defer releaseIdentities()
			return bound.ops.entities.SaveBatch(ctx, nodes)
		}()
		remapMentionTargets(episodicEdges, identityRemap)
		remapEdgeEndpoints(entityEdges, identityRemap)
		remapEdgeEndpoints(edgeWrites, identityRemap)
		if saveErr != nil {
			return nil, models.EpisodicNode{}, saveErr
		}
	}

	// MENTIONS, then RELATES_TO.
	if len(episodicEdges) > 0 {
		if err := bound.ops.edges.SaveMentionsBatch(ctx, episodicEdges); err != nil {
			return nil, models.EpisodicNode{}, err
		}
	}
	if len(edgeWrites) > 0 {
		if err := g.ensureEdgeEmbeddings(ctx, op, edgeWrites); err != nil {
			return nil, models.EpisodicNode{}, err
		}
		if err := bound.ops.edges.SaveEntityEdgeBatch(ctx, edgeWrites); err != nil {
			return nil, models.EpisodicNode{}, err
		}
	}
	return episodicEdges, episode, nil
}

// buildMentionsEdges connects every node to its attributed episodes: zero
// nodes produce zero MENTIONS.
func buildMentionsEdges(nodes []models.EntityNode, episodeUUIDs []string, createdAt time.Time, nodeEpisodeIndex map[string][]int) []models.MentionsEdge {
	var edges []models.MentionsEdge
	for _, node := range nodes {
		indices, ok := nodeEpisodeIndex[node.UUID]
		if !ok {
			indices = make([]int, len(episodeUUIDs))
			for i := range episodeUUIDs {
				indices[i] = i
			}
		}
		for _, idx := range indices {
			if idx < 0 || idx >= len(episodeUUIDs) {
				continue
			}
			edges = append(edges, models.MentionsEdge{
				SourceNodeUUID: episodeUUIDs[idx],
				TargetNodeUUID: node.UUID,
				CreatedAt:      createdAt,
				GroupID:        node.GroupID,
			})
		}
	}
	return edges
}

// nodeEmbeddingText is the shared node document for stored entity vectors
// and resolution queries: the entity's name alone. Summaries live only in
// the BM25 index, so a summary-only change never alters this document.
func nodeEmbeddingText(node models.EntityNode) string {
	return embedder.PrepareSingle(node.Name)
}

// ensureNodeEmbeddings generates missing vectors from the current name. A
// caller replacing the node's name must invalidate the prior vector;
// replacing only the summary leaves the document unchanged.
func (g *GraphMemory) ensureNodeEmbeddings(ctx context.Context, op string, nodes []models.EntityNode) error {
	var missing []string
	indices := make([]int, 0, len(nodes))
	for i, node := range nodes {
		if node.Name != "" && node.NameEmbedding == nil {
			indices = append(indices, i)
			missing = append(missing, nodeEmbeddingText(node))
		}
	}
	if len(missing) == 0 {
		return nil
	}
	vectors, err := g.emb.EmbedBatch(ctx, missing)
	if err != nil {
		return classifyEmbedError(op, err)
	}
	if len(vectors) != len(missing) {
		return grapherr.NewValidationError(op, fmt.Sprintf(
			"the embedder returned %d vectors for %d node names; every batch input must produce exactly one vector",
			len(vectors), len(missing)))
	}
	for j, i := range indices {
		nodes[i].NameEmbedding = vectors[j]
	}
	return nil
}

// ensureEdgeEmbeddings re-embeds edges whose fact embedding is missing,
// with the single-create newline-flattening.
func (g *GraphMemory) ensureEdgeEmbeddings(ctx context.Context, op string, edges []models.EntityEdge) error {
	var missing []string
	indices := make([]int, 0, len(edges))
	for i, edge := range edges {
		if edge.Fact != "" && edge.FactEmbedding == nil {
			indices = append(indices, i)
			missing = append(missing, embedder.PrepareSingle(edge.Fact))
		}
	}
	if len(missing) == 0 {
		return nil
	}
	vectors, err := g.emb.EmbedBatch(ctx, missing)
	if err != nil {
		return classifyEmbedError(op, err)
	}
	if len(vectors) != len(missing) {
		return grapherr.NewValidationError(op, fmt.Sprintf(
			"the embedder returned %d vectors for %d edge facts; every batch input must produce exactly one vector",
			len(vectors), len(missing)))
	}
	for j, i := range indices {
		edges[i].FactEmbedding = vectors[j]
	}
	return nil
}

// processSaga is pipeline step 12: get-or-create the saga by name, chain
// the episode through NEXT_EPISODE and HAS_EPISODE and update the
// first/last-episode watermarks. The originating episode's valid_at stamps
// a newly created saga, not wall-clock time.
func (g *GraphMemory) processSaga(ctx context.Context, bound boundStorage, episode models.EpisodicNode, now time.Time) error {
	const op = "process-saga"
	if g.saga == nil {
		return nil
	}
	sagaCreatedAt := episode.ValidAt
	if sagaCreatedAt.IsZero() {
		sagaCreatedAt = now
	}
	saga, found, err := bound.ops.queries.SagaByName(ctx, g.saga.Name)
	if err != nil {
		return err
	}
	if !found {
		uuid, err := g.newUUID(op)
		if err != nil {
			return err
		}
		saga = models.SagaNode{
			UUID:      uuid,
			GroupID:   bound.group,
			Name:      g.saga.Name,
			CreatedAt: sagaCreatedAt,
		}
		if err := bound.ops.sagas.Save(ctx, saga); err != nil {
			return err
		}
	}

	previousUUID := g.saga.PreviousEpisodeUUID
	if previousUUID == "" {
		previousUUID, found, err = bound.ops.queries.SagaPreviousEpisode(ctx, saga.UUID, episode.UUID)
		if err != nil {
			return err
		}
	} else {
		found = true
	}
	if found {
		uuid, err := g.newUUID(op)
		if err != nil {
			return err
		}
		if err := bound.ops.edges.SaveNextEpisodeBatch(ctx, []models.NextEpisodeEdge{{
			UUID:           uuid,
			GroupID:        bound.group,
			SourceNodeUUID: previousUUID,
			TargetNodeUUID: episode.UUID,
			CreatedAt:      now,
		}}); err != nil {
			return err
		}
	}

	uuid, err := g.newUUID(op)
	if err != nil {
		return err
	}
	if err := bound.ops.edges.SaveHasEpisodeBatch(ctx, []models.HasEpisodeEdge{{
		UUID:           uuid,
		GroupID:        bound.group,
		SourceNodeUUID: saga.UUID,
		TargetNodeUUID: episode.UUID,
		CreatedAt:      now,
	}}); err != nil {
		return err
	}

	if saga.FirstEpisodeUUID == "" {
		saga.FirstEpisodeUUID = episode.UUID
	}
	saga.LastEpisodeUUID = episode.UUID
	return bound.ops.sagas.Save(ctx, saga)
}

// updateCommunitiesIfEnabled is pipeline step 13: empty results unless
// the per-call flag is set. The seam receives the effective episode and
// the hydrated nodes.
func (g *GraphMemory) updateCommunitiesIfEnabled(ctx context.Context, bound boundStorage, req AddEpisodeRequest, episode models.EpisodicNode, nodes []models.EntityNode) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
	if req.UpdateCommunities == nil || !*req.UpdateCommunities {
		return nil, nil, nil
	}
	return g.updateCommunities(ctx, bound, &episode, nodes)
}

// newUUID draws one UUID from the injected source.
func (g *GraphMemory) newUUID(op string) (string, error) {
	uuid, err := g.uuids.NewUUID()
	if err != nil {
		return "", grapherr.QueryError(op, err)
	}
	return uuid, nil
}
