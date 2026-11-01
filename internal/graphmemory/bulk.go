// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"
	"encoding/binary"
	"fmt"
	"maps"
	"math"
	"regexp"
	"slices"
	"strings"
	"time"

	"golang.org/x/crypto/blake2b"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/graphlog"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
)

// Bulk ingestion, ported from the pinned add_episode_bulk flow: one
// combined node/edge extraction per episode, two-pass in-batch node
// dedupe over a directed UUID map, three-stage in-batch edge dedupe,
// per-episode store resolution in disjoint bounded phases, and the two
// named persistence points. Accumulation follows the input episode order
// everywhere, so a scripted run is byte for byte reproducible.

const opBulkAddEpisodes = "bulk-add-episodes"

const (
	// bulkContextWindow is the prior-episode window the bulk path
	// retrieves per episode (EPISODE_WINDOW_LEN, pinned at
	// graph_data_operations.py:29) - smaller than the single-add window.
	bulkContextWindow = 3

	// edgeDedupCosineMinScore is the in-batch edge candidate threshold.
	// It binds the cosine comparison only: a single shared lowercased
	// word qualifies a pair at any similarity (bulk_utils.py:542-555).
	edgeDedupCosineMinScore = 0.6

	// bulkTimestampBatchSize and bulkTimestampAttempts mirror the pinned
	// combined-extraction timestamp batching
	// (combined_extraction.py:44-45).
	bulkTimestampBatchSize = 20
	bulkTimestampAttempts  = 2
)

// BulkEpisodeInput is one episode of a bulk add. EpisodeUUID present
// selects the get-or-update re-add path: its persistence-point-1 save
// adopts the stored episode instead of minting a new one. ReferenceTime
// is required on every input; a nil pointer fails the batch prevalidation
// before any write.
type BulkEpisodeInput struct {
	EpisodeUUID       *string
	Name              string
	Content           string
	Source            models.SourceKind
	SourceDescription string
	ReferenceTime     *time.Time
}

// BulkResult is the whole bulk add's outcome. The community fields are
// structurally present and always empty: the upstream bulk entry point
// has no community parameter.
type BulkResult struct {
	Episodes       []models.EpisodicNode
	EpisodicEdges  []models.MentionsEdge
	Nodes          []models.EntityNode
	Edges          []models.EntityEdge
	Communities    []models.CommunityNode
	CommunityEdges []models.CommunityMembershipEdge
}

// BulkAddEpisodes extracts and persists many episodes with in-batch
// deduplication. The pipeline runs in disjoint bounded phases: per-episode
// prior context, combined extraction, node dedupe, in-batch edge dedupe,
// then store resolution (node resolution, attributes, edge resolution).
// Persistence point 1 stores every episode before any extraction begins,
// so a mid-bulk failure leaves the episodes durably behind and a re-run
// pinning their UUIDs get-or-updates them instead of duplicating; the
// entity and edge state such a run leaves behind is partial by design and
// is surfaced, not compensated. Persistence point 2 is the final combined
// write in upstream order (episodes, entity nodes, MENTIONS, RELATES_TO),
// prevalidated in full before its first write. Community results are
// always empty.
func (g *GraphMemory) BulkAddEpisodes(ctx context.Context, groupID *string, inputs []BulkEpisodeInput) (*BulkResult, error) {
	ctx, release, err := g.beginOp(ctx, opBulkAddEpisodes)
	if err != nil {
		return nil, err
	}
	defer release()

	// Batch prevalidation: every reference time is checked before the
	// first write, so a malformed input anywhere fails with zero writes.
	for i := range inputs {
		if inputs[i].ReferenceTime == nil {
			return nil, grapherr.NewValidationError(opBulkAddEpisodes, fmt.Sprintf(
				"input %d is missing ReferenceTime: pass the reference time the episode's content is interpreted against (a nil pointer reads as absent, and upstream has no fallback)", i))
		}
	}
	if len(inputs) == 0 {
		return &BulkResult{}, nil
	}

	now := g.clock.Now().UTC()
	view, err := g.resolveGroupScope(groupID)
	if err != nil {
		return nil, err
	}
	repos := g.repos(view)

	// Pinned inputs fetch the stored episode (caller name and content are
	// discarded); the rest mint fresh episode nodes.
	episodes := make([]models.EpisodicNode, len(inputs))
	for i := range inputs {
		if inputs[i].EpisodeUUID != nil {
			episode, err := repos.episodes.GetByUUID(ctx, *inputs[i].EpisodeUUID)
			if err != nil {
				return nil, err
			}
			episodes[i] = episode
			continue
		}
		uuid, err := g.newUUID(opBulkAddEpisodes)
		if err != nil {
			return nil, err
		}
		// The reference time is carried verbatim, caller offset included;
		// only creation stamps are UTC.
		episodes[i] = models.EpisodicNode{
			UUID:              uuid,
			GroupID:           view.GroupID(),
			Name:              inputs[i].Name,
			Content:           inputs[i].Content,
			Source:            inputs[i].Source,
			SourceDescription: inputs[i].SourceDescription,
			ValidAt:           *inputs[i].ReferenceTime,
			CreatedAt:         now,
		}
	}

	// Persistence point 1: every episode is stored before any extraction
	// begins.
	if err := repos.episodes.SaveBatch(ctx, episodes); err != nil {
		return nil, err
	}

	// Per-episode prior context, window three, fanned out per episode.
	prevs, err := fanout.RunBounded(ctx, g.maxCoroutines, len(episodes), func(ctx context.Context, i int) ([]models.EpisodicNode, error) {
		return g.queries.priorEpisodes(ctx, view, episodes[i].ValidAt, episodes[i].Source, bulkContextWindow)
	})
	if err != nil {
		return nil, err
	}

	// Combined extraction: one LLM call per episode for both nodes and
	// edges, fanned out per episode.
	extractions, err := fanout.RunBounded(ctx, g.maxCoroutines, len(episodes), func(ctx context.Context, i int) (bulkExtraction, error) {
		return g.extractCombined(ctx, episodes[i], prevs[i])
	})
	if err != nil {
		return nil, err
	}
	extractedNodesBulk := make([][]models.EntityNode, len(extractions))
	extractedEdgesBulk := make([][]models.EntityEdge, len(extractions))
	for i, extraction := range extractions {
		extractedNodesBulk[i] = extraction.nodes
		extractedEdgesBulk[i] = extraction.edges
	}

	// Node dedupe pass 1: resolve each episode's extraction against the
	// store, then collapse in-batch duplicates into the directed map.
	type nodePass struct {
		resolved []models.EntityNode
		uuidMap  map[string]string
	}
	firstPass, err := fanout.RunBounded(ctx, g.maxCoroutines, len(episodes), func(ctx context.Context, i int) (nodePass, error) {
		resolved, uuidMap, err := g.resolveNodes(ctx, view, extractedNodesBulk[i], episodes[i], prevs[i])
		return nodePass{resolved: resolved, uuidMap: uuidMap}, err
	})
	if err != nil {
		return nil, err
	}
	episodeResolutions := make([][]models.EntityNode, len(episodes))
	perEpisodeUUIDMaps := make([]map[string]string, len(episodes))
	for i, pass := range firstPass {
		episodeResolutions[i] = pass.resolved
		perEpisodeUUIDMaps[i] = pass.uuidMap
	}
	nodesByEpisode, directedMap := dedupeNodesBulk(episodeResolutions, perEpisodeUUIDMaps)
	uuidMap := directedMap.mapping()

	// MENTIONS: one edge per deduped node per episode, in episode order.
	var episodicEdges []models.MentionsEdge
	for i, nodes := range nodesByEpisode {
		mentions := buildMentionsEdges(nodes, []string{episodes[i].UUID}, now, nil)
		for j := range mentions {
			uuid, err := g.newUUID(opBulkAddEpisodes)
			if err != nil {
				return nil, err
			}
			mentions[j].UUID = uuid
		}
		episodicEdges = append(episodicEdges, mentions...)
	}

	// Edge pointer remap at the batch site: endpoints follow the node
	// dedupe map, and edges whose distinct endpoints collapse drop here.
	updatedEdgesBulk := make([][]models.EntityEdge, len(extractedEdgesBulk))
	for i, edges := range extractedEdgesBulk {
		updatedEdgesBulk[i] = resolveEdgePointers(edges, uuidMap)
	}

	// In-batch edge dedupe: candidate predicate, per-edge LLM resolution,
	// lexicographic compression.
	edgesByEpisode, err := g.dedupeEdgesBulk(ctx, episodes, updatedEdgesBulk)
	if err != nil {
		return nil, err
	}

	// Store resolution in three disjoint phases.
	hydrated, resolved, invalidated, finalUUIDMap, err := g.resolveNodesAndEdgesBulk(ctx, repos, view, episodes, prevs, nodesByEpisode, edgesByEpisode)
	if err != nil {
		return nil, err
	}
	edgesToSave := append(slices.Clone(resolved), invalidated...)

	// Edge pointer remap at the episodic site: MENTIONS endpoints follow
	// the store-resolution map.
	resolvedEpisodicEdges := mentionsResolveEdgePointers(episodicEdges, finalUUIDMap)

	// Each episode's entity-edge list: the resolved and invalidated UUIDs
	// the episode is attributed to, deduplicated in order.
	for i := range episodes {
		episodes[i].EntityEdges = episodeEdgeUUIDs(edgesToSave, episodes[i].UUID)
	}

	// Persistence point 2: embed whatever the batch still misses, then
	// validate the complete batch before its first write, then write in
	// the upstream combined order.
	if err := g.ensureNodeEmbeddings(ctx, opBulkAddEpisodes, hydrated); err != nil {
		return nil, err
	}
	if err := g.ensureEdgeEmbeddings(ctx, opBulkAddEpisodes, edgesToSave); err != nil {
		return nil, err
	}
	if err := prevalidateBulkBatch(episodes, hydrated, edgesToSave, g.root.VectorDimension()); err != nil {
		return nil, err
	}
	if err := repos.episodes.SaveBatch(ctx, episodes); err != nil {
		return nil, err
	}
	if len(hydrated) > 0 {
		if err := repos.entities.SaveBatch(ctx, hydrated); err != nil {
			return nil, err
		}
	}
	if len(resolvedEpisodicEdges) > 0 {
		if err := repos.edges.SaveMentionsBatch(ctx, resolvedEpisodicEdges); err != nil {
			return nil, err
		}
	}
	if len(edgesToSave) > 0 {
		if err := repos.edges.SaveEntityEdgeBatch(ctx, edgesToSave); err != nil {
			return nil, err
		}
	}

	// Bulk saga: one chain over the whole batch, anchored to the earliest
	// reference time and ordered by it.
	if err := g.processBulkSaga(ctx, repos, view, episodes, now); err != nil {
		return nil, err
	}

	return &BulkResult{
		Episodes:       episodes,
		EpisodicEdges:  resolvedEpisodicEdges,
		Nodes:          hydrated,
		Edges:          edgesToSave,
		Communities:    []models.CommunityNode{},
		CommunityEdges: []models.CommunityMembershipEdge{},
	}, nil
}

// mentionsResolveEdgePointers applies the same remap-and-collapse rule as
// resolveEdgePointers to MENTIONS edges: endpoints follow the map and an
// edge whose distinct endpoints collapse drops. The episode-side UUID is
// never an entity UUID, so in practice only the target remaps.
func mentionsResolveEdgePointers(edges []models.MentionsEdge, uuidMap map[string]string) []models.MentionsEdge {
	surviving := make([]models.MentionsEdge, 0, len(edges))
	for _, edge := range edges {
		source, target := edge.SourceNodeUUID, edge.TargetNodeUUID
		if mapped, ok := uuidMap[source]; ok {
			edge.SourceNodeUUID = mapped
		}
		if mapped, ok := uuidMap[target]; ok {
			edge.TargetNodeUUID = mapped
		}
		if source != target && edge.SourceNodeUUID == edge.TargetNodeUUID {
			continue
		}
		surviving = append(surviving, edge)
	}
	return surviving
}

// episodeEdgeUUIDs collects the UUIDs of the edges attributed to one
// episode, deduplicated in encounter order.
func episodeEdgeUUIDs(edges []models.EntityEdge, episodeUUID string) []string {
	var uuids []string
	seen := make(map[string]struct{})
	for _, edge := range edges {
		if !slices.Contains(edge.Episodes, episodeUUID) {
			continue
		}
		if _, dup := seen[edge.UUID]; dup {
			continue
		}
		seen[edge.UUID] = struct{}{}
		uuids = append(uuids, edge.UUID)
	}
	return uuids
}

// prevalidateBulkBatch validates the complete persistence batch before
// its first write: identities present, every named entity and every fact
// carrying an embedding, every embedding finite and exactly the
// configured vector width, and the same pure model validators the
// repositories apply per row (attribute shapes, safe labels, episode
// source and timestamps, edge endpoints and attribution). A malformed
// batch anywhere therefore fails with zero final writes instead of a
// partial store state. The MENTIONS batch is built inside the pipeline
// from minted UUIDs and the already-validated episode and entity
// identities, so it keeps no model-level input to front-load here, and
// the repositories' unconditional vector-presence check stays driver-side
// only because the pipeline cannot emit a nameless node or a fact-free
// edge into this batch.
func prevalidateBulkBatch(episodes []models.EpisodicNode, nodes []models.EntityNode, edges []models.EntityEdge, dimension int) error {
	const op = opBulkAddEpisodes
	checkEmbedding := func(vec []float32, what string) error {
		if len(vec) == 0 {
			return nil
		}
		if err := embedder.CheckStored(vec, dimension); err != nil {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"%s carries an embedding that fails the configured-width and finiteness check (the graph stores %d-float vectors): %s",
				what, dimension, err.Error()))
		}
		return nil
	}
	for _, episode := range episodes {
		if episode.UUID == "" {
			return grapherr.NewValidationError(op, "an episode in the persistence batch has no UUID; every stored node needs one")
		}
		switch episode.Source {
		case models.SourceMessage, models.SourceJSON, models.SourceText, models.SourceFactTriple:
		default:
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"episode %s carries source %q, which is not one of message, json, text, fact_triple; set a known source kind",
				episode.UUID, episode.Source))
		}
		if episode.CreatedAt.IsZero() {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"episode %s has a zero created_at; set the creation timestamp before saving", episode.UUID))
		}
		if episode.ValidAt.IsZero() {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"episode %s has a zero valid_at; set the reference timestamp before saving", episode.UUID))
		}
	}
	for _, node := range nodes {
		if node.UUID == "" {
			return grapherr.NewValidationError(op, fmt.Sprintf("entity %q in the persistence batch has no UUID; every stored node needs one", node.Name))
		}
		if err := models.ValidateAttributes(node.Attributes); err != nil {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"entity %s (uuid %s) carries invalid attributes: %s", node.Name, node.UUID, err.Error()))
		}
		for _, label := range node.Labels {
			if err := models.ValidateLabel(label); err != nil {
				return grapherr.NewValidationError(op, fmt.Sprintf(
					"entity %s (uuid %s) carries an unsafe label: %s", node.Name, node.UUID, err.Error()))
			}
		}
		if node.Name != "" && node.NameEmbedding == nil {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"entity %s (uuid %s) has no name embedding; the batch write requires one for every named entity",
				node.Name, node.UUID))
		}
		if err := checkEmbedding(node.NameEmbedding, fmt.Sprintf("entity %s (uuid %s)", node.Name, node.UUID)); err != nil {
			return err
		}
	}
	for _, edge := range edges {
		if edge.UUID == "" {
			return grapherr.NewValidationError(op, fmt.Sprintf("fact %q in the persistence batch has no UUID; every stored edge needs one", edge.Fact))
		}
		if edge.SourceNodeUUID == "" || edge.TargetNodeUUID == "" {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"fact %q (uuid %s) has an empty endpoint; both the source and the target node UUID are required",
				edge.Fact, edge.UUID))
		}
		if err := models.ValidateAttributes(edge.Attributes); err != nil {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"fact %q (uuid %s) carries invalid attributes: %s", edge.Fact, edge.UUID, err.Error()))
		}
		if slices.Contains(edge.Episodes, "") {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"fact %q (uuid %s) attributes an empty episode UUID; pass the attributing episode UUIDs", edge.Fact, edge.UUID))
		}
		if edge.Fact != "" && edge.FactEmbedding == nil {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"fact %q (uuid %s) has no fact embedding; the batch write requires one for every fact",
				edge.Fact, edge.UUID))
		}
		if err := checkEmbedding(edge.FactEmbedding, fmt.Sprintf("fact %q (uuid %s)", edge.Fact, edge.UUID)); err != nil {
			return err
		}
	}
	return nil
}

// processBulkSaga wires the whole batch into one saga chain: get-or-create
// the saga by name anchored to the earliest reference time in the batch,
// chain the episodes in reference-time order through NEXT_EPISODE, attach
// every episode through HAS_EPISODE, then update the watermarks. The
// originating batch stamps a newly created saga, not wall-clock time.
func (g *GraphMemory) processBulkSaga(ctx context.Context, repos repoBundle, view *driver.GraphView, episodes []models.EpisodicNode, now time.Time) error {
	const op = "bulk-saga"
	if g.saga == nil {
		return nil
	}
	sagaCreatedAt := now
	for _, episode := range episodes {
		if !episode.ValidAt.IsZero() && (sagaCreatedAt.Equal(now) || episode.ValidAt.Before(sagaCreatedAt)) {
			sagaCreatedAt = episode.ValidAt
		}
	}
	saga, found, err := g.queries.sagaByName(ctx, view, g.saga.Name, view.GroupID())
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
			GroupID:   view.GroupID(),
			Name:      g.saga.Name,
			CreatedAt: sagaCreatedAt,
		}
		if err := repos.sagas.Save(ctx, saga); err != nil {
			return err
		}
	}

	previousUUID := g.saga.PreviousEpisodeUUID
	if previousUUID == "" {
		previousUUID, found, err = g.queries.sagaPreviousEpisode(ctx, view, saga.UUID, "")
		if err != nil {
			return err
		}
	} else {
		found = true
	}

	sorted := slices.Clone(episodes)
	slices.SortStableFunc(sorted, func(a, b models.EpisodicNode) int {
		return a.ValidAt.Compare(b.ValidAt)
	})
	for _, episode := range sorted {
		if found && previousUUID != "" {
			uuid, err := g.newUUID(op)
			if err != nil {
				return err
			}
			if err := repos.edges.SaveNextEpisodeBatch(ctx, []models.NextEpisodeEdge{{
				UUID:           uuid,
				GroupID:        view.GroupID(),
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
		if err := repos.edges.SaveHasEpisodeBatch(ctx, []models.HasEpisodeEdge{{
			UUID:           uuid,
			GroupID:        view.GroupID(),
			SourceNodeUUID: saga.UUID,
			TargetNodeUUID: episode.UUID,
			CreatedAt:      now,
		}}); err != nil {
			return err
		}
		previousUUID = episode.UUID
		found = true
	}

	if len(sorted) > 0 {
		if saga.FirstEpisodeUUID == "" {
			saga.FirstEpisodeUUID = sorted[0].UUID
		}
		saga.LastEpisodeUUID = sorted[len(sorted)-1].UUID
		return repos.sagas.Save(ctx, saga)
	}
	return nil
}

// bulkExtraction is one episode's combined extraction outcome: the
// surviving nodes (materialized endpoints included) and the extracted
// edges referencing them.
type bulkExtraction struct {
	nodes []models.EntityNode
	edges []models.EntityEdge
}

// extractCombined runs the pinned combined node/edge extraction for one
// episode: a single default-tier LLM call, node conversion with exact-
// duplicate collapse, edge conversion with dangling-endpoint
// materialization, batch timestamp extraction for the facts, then the
// orphan drop - nodes no kept edge references are dropped, because they
// have no retrievable facts.
func (g *GraphMemory) extractCombined(ctx context.Context, episode models.EpisodicNode, prev []models.EpisodicNode) (bulkExtraction, error) {
	const op = "extract-combined"
	out := bulkExtraction{}
	typesContext := g.entityTypesContext()
	if len(typesContext) == 0 {
		return out, nil
	}
	edgeTypes := g.promptEdgeTypes()
	system, user, err := prompts.RenderCombinedExtract(prompts.CombinedExtractInput{
		EntityTypes:      typesContext,
		EdgeTypes:        edgeTypes,
		PreviousEpisodes: episodeRefs(prev),
		EpisodeContent:   episode.Content,
	})
	if err != nil {
		return out, grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierDefault, system, user, prompts.CombinedExtractionSchema())
	if err != nil {
		return out, err
	}
	parsed, err := prompts.ParseCombined(raw, g.logger)
	if err != nil {
		return out, err
	}

	// Nodes: blank names drop, out-of-range type ids fall back to the
	// built-in type, and excluded types drop with their normalized names
	// remembered so edges naming them drop too.
	var excludedNames []string
	for _, extracted := range parsed.Nodes {
		if strings.TrimSpace(extracted.Name) == "" {
			continue
		}
		typeName := "Entity"
		if extracted.EntityTypeID >= 0 && int(extracted.EntityTypeID) < len(typesContext) {
			typeName = typesContext[extracted.EntityTypeID].Name
		}
		if _, excluded := g.excluded[typeName]; excluded {
			excludedNames = append(excludedNames, normalizeNameExact(extracted.Name))
			continue
		}
		uuid, err := g.newUUID(op)
		if err != nil {
			return out, err
		}
		labels := []string{"Entity"}
		if typeName != "Entity" {
			labels = append(labels, typeName)
		}
		out.nodes = append(out.nodes, models.EntityNode{
			UUID:      uuid,
			GroupID:   episode.GroupID,
			Name:      extracted.Name,
			Labels:    labels,
			CreatedAt: g.clock.Now().UTC(),
		})
	}
	// Same-message duplicates collapse here; the attribution map is
	// discarded because combined-path attribution is derived from the
	// edges below.
	out.nodes = collapseExactDuplicateNodes(out.nodes, map[string][]int{})

	nameToNode := make(map[string]models.EntityNode, len(out.nodes))
	for _, node := range out.nodes {
		nameToNode[normalizeNameExact(node.Name)] = node
	}
	episodes := []models.EpisodicNode{episode}
	for _, edgeData := range parsed.Edges {
		if strings.TrimSpace(edgeData.Fact) == "" {
			continue
		}
		sourceName := strings.TrimSpace(edgeData.SourceEntityName)
		targetName := strings.TrimSpace(edgeData.TargetEntityName)
		if sourceName == "" || targetName == "" {
			continue
		}
		if slices.Contains(excludedNames, normalizeNameExact(sourceName)) ||
			slices.Contains(excludedNames, normalizeNameExact(targetName)) {
			continue
		}
		source, err := g.bulkEndpointNode(&out, nameToNode, sourceName, episode, op)
		if err != nil {
			return out, err
		}
		target, err := g.bulkEndpointNode(&out, nameToNode, targetName, episode, op)
		if err != nil {
			return out, err
		}
		reference := edgeReferenceTime(episodes, edgeData.EpisodeIndices)
		var referencePtr *time.Time
		if !reference.IsZero() {
			referencePtr = &reference
		}
		uuid, err := g.newUUID(op)
		if err != nil {
			return out, err
		}
		out.edges = append(out.edges, models.EntityEdge{
			UUID:           uuid,
			GroupID:        episode.GroupID,
			SourceNodeUUID: source.UUID,
			TargetNodeUUID: target.UUID,
			Name:           edgeData.RelationType,
			Fact:           edgeData.Fact,
			Episodes:       prompts.EpisodeUUIDs(edgeData.EpisodeIndices, []string{episode.UUID}),
			CreatedAt:      g.clock.Now().UTC(),
			ReferenceTime:  referencePtr,
		})
	}

	if err := g.extractCombinedTimestamps(ctx, op, &out); err != nil {
		return out, err
	}

	// Orphan drop: nodes no kept edge references are dropped.
	connected := make(map[string]struct{}, len(out.edges)*2)
	for _, edge := range out.edges {
		connected[edge.SourceNodeUUID] = struct{}{}
		connected[edge.TargetNodeUUID] = struct{}{}
	}
	kept := out.nodes[:0]
	for _, node := range out.nodes {
		if _, ok := connected[node.UUID]; ok {
			kept = append(kept, node)
		}
	}
	clear(out.nodes[len(kept):])
	out.nodes = kept
	return out, nil
}

// bulkEndpointNode returns the node for one endpoint name, materializing
// a dangling one into the extraction when the model never listed it. The
// map holds node values, so later slice growth cannot dangle the lookups.
func (g *GraphMemory) bulkEndpointNode(out *bulkExtraction, nameToNode map[string]models.EntityNode, name string, episode models.EpisodicNode, op string) (models.EntityNode, error) {
	key := normalizeNameExact(name)
	if node, ok := nameToNode[key]; ok {
		return node, nil
	}
	uuid, err := g.newUUID(op)
	if err != nil {
		return models.EntityNode{}, err
	}
	node := models.EntityNode{
		UUID:      uuid,
		GroupID:   episode.GroupID,
		Name:      name,
		Labels:    []string{"Entity"},
		CreatedAt: g.clock.Now().UTC(),
	}
	out.nodes = append(out.nodes, node)
	nameToNode[key] = node
	return node, nil
}

// extractCombinedTimestamps dates an episode's extracted facts through
// the batch timestamp prompt: facts are grouped in chunks, each group is
// one small-tier call retried once, and a group whose calls both fail
// keeps its facts undated. Timestamp rows pair with facts positionally;
// a short row list dates only the facts it covers.
func (g *GraphMemory) extractCombinedTimestamps(ctx context.Context, op string, out *bulkExtraction) error {
	if len(out.edges) == 0 {
		return nil
	}
	var groups [][]int
	for start := 0; start < len(out.edges); start += bulkTimestampBatchSize {
		end := min(start+bulkTimestampBatchSize, len(out.edges))
		indices := make([]int, 0, end-start)
		for i := start; i < end; i++ {
			indices = append(indices, i)
		}
		groups = append(groups, indices)
	}
	_, err := fanout.RunBounded(ctx, g.maxCoroutines, len(groups), func(ctx context.Context, gi int) ([]int, error) {
		group := groups[gi]
		facts := make([]string, len(group))
		for j, i := range group {
			facts[j] = out.edges[i].Fact
		}
		var rows []prompts.EdgeTimestamps
		for attempt := 1; attempt <= bulkTimestampAttempts; attempt++ {
			system, user, err := prompts.RenderEdgeTimestampsBatch(prompts.EdgeTimestampsBatchInput{Facts: facts})
			if err != nil {
				return nil, grapherr.QueryError(op, err)
			}
			raw, err := g.generate(ctx, op, llm.TierSmall, system, user, prompts.BatchEdgeTimestampsSchema())
			if err != nil {
				g.logger.Warn("batch timestamp call failed; the facts stay undated if the retry fails too",
					graphlog.Field{Key: "op", Value: op},
					graphlog.Field{Key: "group_size", Value: len(group)},
					graphlog.Field{Key: "attempt", Value: fmt.Sprintf("%d of %d", attempt, bulkTimestampAttempts)},
					graphlog.Field{Key: "error", Value: err.Error()})
				continue
			}
			rows, err = prompts.ParseEdgeTimestampsBatch(raw, g.logger)
			if err != nil {
				g.logger.Warn("batch timestamp response did not parse; the facts stay undated if the retry fails too",
					graphlog.Field{Key: "op", Value: op},
					graphlog.Field{Key: "group_size", Value: len(group)},
					graphlog.Field{Key: "attempt", Value: fmt.Sprintf("%d of %d", attempt, bulkTimestampAttempts)},
					graphlog.Field{Key: "error", Value: err.Error()})
				continue
			}
			break
		}
		if len(rows) == 0 {
			return nil, nil
		}
		if len(rows) != len(group) {
			g.logger.Warn("batch timestamp count mismatch; only the facts with a row are dated",
				graphlog.Field{Key: "op", Value: op},
				graphlog.Field{Key: "rows", Value: len(rows)},
				graphlog.Field{Key: "facts", Value: len(group)})
		}
		for j := 0; j < min(len(rows), len(group)); j++ {
			edge := &out.edges[group[j]]
			var reference time.Time
			if edge.ReferenceTime != nil {
				reference = *edge.ReferenceTime
			}
			applyExtractedTimestamps(edge, rows[j].ValidAt, rows[j].InvalidAt, reference, g.logger)
		}
		return nil, nil
	})
	return err
}

// dedupeNodesBulk collapses in-batch node duplicates in two passes.
// Pass one's per-episode store resolutions are already in; pass two walks
// every resolved node in batch order against the canonical pool built so
// far - exact normalized-name hit first, then the fuzzy MinHash/LSH
// heuristic - recording directed duplicate pairs. All pairs, together
// with pass one's UUID maps, feed the directed UUID map whose resolution
// remaps each episode's list to canonical first occurrences.
func dedupeNodesBulk(episodeResolutions [][]models.EntityNode, perEpisodeUUIDMaps []map[string]string) ([][]models.EntityNode, *directedUUIDMap) {
	poolOrder := make([]string, 0, 32)
	pool := make(map[string]models.EntityNode, 32)
	var duplicatePairs [][2]string

	poolAdd := func(node models.EntityNode) {
		if _, ok := pool[node.UUID]; !ok {
			poolOrder = append(poolOrder, node.UUID)
		}
		pool[node.UUID] = node
	}

	for _, resolvedNodes := range episodeResolutions {
		for _, node := range resolvedNodes {
			if len(pool) == 0 {
				poolAdd(node)
				continue
			}
			// Exact normalized-name hit: first pool occurrence in
			// insertion order wins, later nodes map onto it.
			normalized := normalizeNameExact(node.Name)
			var exactMatch *models.EntityNode
			for _, uuid := range poolOrder {
				if normalizeNameExact(pool[uuid].Name) == normalized {
					exact := pool[uuid]
					exactMatch = &exact
					break
				}
			}
			if exactMatch != nil {
				if exactMatch.UUID != node.UUID {
					duplicatePairs = append(duplicatePairs, [2]string{node.UUID, exactMatch.UUID})
				}
				continue
			}
			// Fuzzy heuristic against the pool so far; an unresolved node
			// becomes canonical itself.
			resolved := resolveNodeWithFuzzy(node, poolOrder, pool)
			if resolved == nil {
				poolAdd(node)
				continue
			}
			canonical := *resolved
			poolAdd(canonical)
			if canonical.UUID != node.UUID {
				duplicatePairs = append(duplicatePairs, [2]string{node.UUID, canonical.UUID})
			}
		}
	}

	var unionPairs [][2]string
	for _, uuidMap := range perEpisodeUUIDMaps {
		for _, uuid := range slices.Sorted(maps.Keys(uuidMap)) {
			unionPairs = append(unionPairs, [2]string{uuid, uuidMap[uuid]})
		}
	}
	unionPairs = append(unionPairs, duplicatePairs...)
	directed := buildDirectedUUIDMap(unionPairs)

	nodesByEpisode := make([][]models.EntityNode, len(episodeResolutions))
	for i, resolvedNodes := range episodeResolutions {
		deduped := make([]models.EntityNode, 0, len(resolvedNodes))
		seen := make(map[string]struct{}, len(resolvedNodes))
		for _, node := range resolvedNodes {
			canonicalUUID := directed.resolve(node.UUID)
			if _, dup := seen[canonicalUUID]; dup {
				continue
			}
			seen[canonicalUUID] = struct{}{}
			canonicalNode, ok := pool[canonicalUUID]
			if !ok {
				canonicalNode = node
			}
			deduped = append(deduped, canonicalNode)
		}
		nodesByEpisode[i] = deduped
	}
	return nodesByEpisode, directed
}

// directedUUIDMap is the node-dedupe map: duplicate UUIDs map to their
// canonical target in the upstream comparison direction. The map is
// directed, so lookups cannot cycle and no cycle canonicalization exists.
type directedUUIDMap struct{ forward map[string]string }

// buildDirectedUUIDMap compiles directed duplicate pairs into the map.
// Every source resolves to the ultimate canonical target of its chain,
// even through intermediate aliases.
func buildDirectedUUIDMap(pairs [][2]string) *directedUUIDMap {
	parent := make(map[string]string, len(pairs)*2)
	find := func(uuid string) string {
		root, ok := parent[uuid]
		if !ok {
			parent[uuid] = uuid
			return uuid
		}
		for parent[root] != root {
			root = parent[root]
		}
		for parent[uuid] != root {
			next := parent[uuid]
			parent[uuid] = root
			uuid = next
		}
		return root
	}
	for _, pair := range pairs {
		parent[find(pair[0])] = find(pair[1])
	}
	forward := make(map[string]string, len(parent))
	for uuid := range parent {
		forward[uuid] = find(uuid)
	}
	return &directedUUIDMap{forward: forward}
}

// resolve returns the canonical target of a UUID, or the UUID itself when
// the map does not mention it.
func (m *directedUUIDMap) resolve(uuid string) string {
	if canonical, ok := m.forward[uuid]; ok {
		return canonical
	}
	return uuid
}

// mapping exposes the raw UUID-to-canonical map for the edge pointer
// remap sites.
func (m *directedUUIDMap) mapping() map[string]string { return m.forward }

// lexicographicUnionFind unions duplicate sets so each set's canonical
// representative is its lexicographically smallest UUID.
type lexicographicUnionFind struct{ parent map[string]string }

func newLexicographicUnionFind() *lexicographicUnionFind {
	return &lexicographicUnionFind{parent: map[string]string{}}
}

// find returns the set representative with full path compression.
func (u *lexicographicUnionFind) find(x string) string {
	root, ok := u.parent[x]
	if !ok {
		u.parent[x] = x
		return x
	}
	for u.parent[root] != root {
		root = u.parent[root]
	}
	for u.parent[x] != root {
		next := u.parent[x]
		u.parent[x] = root
		x = next
	}
	return root
}

// union merges two sets, attaching the lexicographically larger root
// under the smaller so the representative stays the smallest UUID.
func (u *lexicographicUnionFind) union(a, b string) {
	ra, rb := u.find(a), u.find(b)
	if ra == rb {
		return
	}
	if ra < rb {
		u.parent[rb] = ra
		return
	}
	u.parent[ra] = rb
}

// compressUUIDMap compiles duplicate pairs into a map sending every
// member of a duplicate set to the set's lexicographically smallest UUID
// (the pinned compress_uuid_map).
func compressUUIDMap(pairs [][2]string) map[string]string {
	uf := newLexicographicUnionFind()
	for _, pair := range pairs {
		uf.union(pair[0], pair[1])
	}
	out := make(map[string]string, len(uf.parent))
	for uuid := range uf.parent {
		out[uuid] = uf.find(uuid)
	}
	return out
}

// dedupeEdgesBulk collapses in-batch edge duplicates in three stages:
// one embed request per episode's edge list fanned out across episodes,
// the candidate predicate, then per-edge small-tier LLM resolution whose
// duplicate pairs compress through the lexicographic union-find. Each
// surviving edge resolves to its canonical edge, with duplicate episode
// provenance merged in.
func (g *GraphMemory) dedupeEdgesBulk(ctx context.Context, episodes []models.EpisodicNode, edgesBulk [][]models.EntityEdge) ([][]models.EntityEdge, error) {
	const op = "bulk-dedupe-edges"
	if _, err := fanout.RunBounded(ctx, g.maxCoroutines, len(edgesBulk), func(ctx context.Context, i int) ([]models.EntityEdge, error) {
		return nil, g.embedEdgeFacts(ctx, op, edgesBulk[i])
	}); err != nil {
		return nil, err
	}

	var allEdges []models.EntityEdge
	for _, edges := range edgesBulk {
		allEdges = append(allEdges, edges...)
	}

	type edgeTuple struct {
		episode    models.EpisodicNode
		edge       models.EntityEdge
		candidates []models.EntityEdge
	}
	tuples := make([]edgeTuple, 0, len(allEdges))
	for i, edges := range edgesBulk {
		for _, edge := range edges {
			tuples = append(tuples, edgeTuple{
				episode:    episodes[i],
				edge:       edge,
				candidates: edgeDedupCandidates(edge, allEdges),
			})
		}
	}

	resolutions, err := fanout.RunBounded(ctx, g.maxCoroutines, len(tuples), func(ctx context.Context, i int) ([]models.EntityEdge, error) {
		return g.resolveBulkEdgeDuplicate(ctx, tuples[i].episode, tuples[i].edge, tuples[i].candidates)
	})
	if err != nil {
		return nil, err
	}

	var duplicatePairs [][2]string
	for i, duplicates := range resolutions {
		for _, duplicate := range duplicates {
			duplicatePairs = append(duplicatePairs, [2]string{tuples[i].edge.UUID, duplicate.UUID})
		}
	}
	compressed := compressUUIDMap(duplicatePairs)

	edgeByUUID := make(map[string]models.EntityEdge, len(allEdges))
	for _, edges := range edgesBulk {
		for _, edge := range edges {
			edgeByUUID[edge.UUID] = edge
		}
	}
	// Duplicate episode provenance merges into the canonical edge.
	for _, edges := range edgesBulk {
		for _, edge := range edges {
			canonicalUUID, mapped := compressed[edge.UUID]
			if !mapped || canonicalUUID == edge.UUID {
				continue
			}
			canonical := edgeByUUID[canonicalUUID]
			for _, episodeUUID := range edge.Episodes {
				if !slices.Contains(canonical.Episodes, episodeUUID) {
					canonical.Episodes = append(canonical.Episodes, episodeUUID)
				}
			}
			edgeByUUID[canonicalUUID] = canonical
		}
	}

	out := make([][]models.EntityEdge, len(edgesBulk))
	for i, edges := range edgesBulk {
		resolvedEdges := make([]models.EntityEdge, 0, len(edges))
		for _, edge := range edges {
			canonicalUUID, mapped := compressed[edge.UUID]
			if !mapped {
				canonicalUUID = edge.UUID
			}
			resolvedEdges = append(resolvedEdges, edgeByUUID[canonicalUUID])
		}
		out[i] = resolvedEdges
	}
	return out, nil
}

// edgeDedupCandidates returns the batch edges eligible for the LLM
// duplicate resolution of one extracted edge: both endpoints already
// equal after the node remap, and the facts sharing at least one
// lowercased word or reaching cosine 0.6. The threshold binds the cosine
// comparison only - a shared word qualifies at any similarity.
func edgeDedupCandidates(edge models.EntityEdge, existing []models.EntityEdge) []models.EntityEdge {
	var candidates []models.EntityEdge
	for i := range existing {
		other := existing[i]
		if other.UUID == edge.UUID {
			continue
		}
		if other.SourceNodeUUID != edge.SourceNodeUUID || other.TargetNodeUUID != edge.TargetNodeUUID {
			continue
		}
		if factsShareWord(edge.Fact, other.Fact) ||
			cosineSimilarity(edge.FactEmbedding, other.FactEmbedding) >= edgeDedupCosineMinScore {
			candidates = append(candidates, other)
		}
	}
	return candidates
}

// factsShareWord reports whether two facts share at least one lowercased
// whitespace-delimited word.
func factsShareWord(a, b string) bool {
	words := strings.Fields(strings.ToLower(a))
	if len(words) == 0 {
		return false
	}
	other := strings.Fields(strings.ToLower(b))
	for _, word := range other {
		if slices.Contains(words, word) {
			return true
		}
	}
	return false
}

// cosineSimilarity dots the L2-normalized copies of two fact embeddings.
// A missing or mismatched embedding compares as zero.
func cosineSimilarity(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		normA += float64(a[i]) * float64(a[i])
		normB += float64(b[i]) * float64(b[i])
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

// resolveBulkEdgeDuplicate runs the in-batch duplicate resolution for one
// extracted edge and returns the candidate edges the resolution declared
// its duplicates. Empty candidate lists short-circuit without an LLM call
// (the edge is dated instead), as does a verbatim fact match.
func (g *GraphMemory) resolveBulkEdgeDuplicate(ctx context.Context, episode models.EpisodicNode, edge models.EntityEdge, candidates []models.EntityEdge) ([]models.EntityEdge, error) {
	const op = "bulk-resolve-edge"
	if len(candidates) == 0 {
		// The pinned empty-candidate early return still dates the edge.
		if err := g.extractEdgeTimestamps(ctx, &edge, episode); err != nil {
			return nil, err
		}
		return nil, nil
	}
	normalizedFact := normalizeNameExact(edge.Fact)
	for _, candidate := range candidates {
		if candidate.SourceNodeUUID == edge.SourceNodeUUID &&
			candidate.TargetNodeUUID == edge.TargetNodeUUID &&
			normalizeNameExact(candidate.Fact) == normalizedFact {
			return nil, nil
		}
	}

	// The pinned in-batch call passes the same candidate list as both the
	// duplicate and the invalidation context, so the prompt shows it
	// twice; only the duplicate verdict is consumed here.
	refs := make([]prompts.FactRef, len(candidates))
	for i, candidate := range candidates {
		refs[i] = prompts.FactRef{UUID: candidate.UUID, Fact: candidate.Fact}
	}
	system, user, err := prompts.RenderResolveEdge(prompts.ResolveEdgeInput{
		ExistingEdges:              refs,
		EdgeInvalidationCandidates: refs,
		NewEdge:                    prompts.FactRef{UUID: edge.UUID, Fact: edge.Fact},
	})
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierSmall, system, user, prompts.EdgeDuplicateSchema())
	if err != nil {
		return nil, err
	}
	parsed, err := prompts.ParseDedupeEdges(raw, g.logger)
	if err != nil {
		return nil, err
	}
	var invalidIDs []int64
	for _, id := range parsed.DuplicateFacts {
		if id < 0 || int(id) >= len(candidates) {
			invalidIDs = append(invalidIDs, id)
		}
	}
	if len(invalidIDs) > 0 {
		g.logger.Warn("edge dedupe response carried duplicate_facts outside the candidate range; those ids are ignored",
			graphlog.Field{Key: "op", Value: op},
			graphlog.Field{Key: "invalid_ids", Value: fmt.Sprintf("%v", invalidIDs)},
			graphlog.Field{Key: "valid_range", Value: fmt.Sprintf("0-%d", len(candidates)-1)})
	}
	var duplicates []models.EntityEdge
	for _, id := range parsed.DuplicateFacts {
		if id >= 0 && int(id) < len(candidates) {
			duplicates = append(duplicates, candidates[id])
		}
	}
	return duplicates, nil
}

// resolveNodesAndEdgesBulk resolves the deduped batch against the store in
// three disjoint bounded phases: node resolution per episode (feeding the
// final UUID map), attribute and summary hydration per episode, then edge
// resolution per episode over the pointer-remapped, batch-unique edges.
func (g *GraphMemory) resolveNodesAndEdgesBulk(ctx context.Context, repos repoBundle, view *driver.GraphView, episodes []models.EpisodicNode, prevs [][]models.EpisodicNode, nodesByEpisode [][]models.EntityNode, edgesByEpisode [][]models.EntityEdge) (hydrated []models.EntityNode, resolved, invalidated []models.EntityEdge, uuidMap map[string]string, err error) {
	nodesByUUID := make(map[string]models.EntityNode)
	for _, nodes := range nodesByEpisode {
		for _, node := range nodes {
			nodesByUUID[node.UUID] = node
		}
	}
	// Global first-occurrence uniqueness: a canonical node belongs to the
	// first episode that carries it.
	uniquePerEpisode := make([][]models.EntityNode, len(episodes))
	nodeSeen := make(map[string]struct{})
	for i, nodes := range nodesByEpisode {
		unique := make([]models.EntityNode, 0, len(nodes))
		for _, node := range nodes {
			if _, dup := nodeSeen[node.UUID]; dup {
				continue
			}
			nodeSeen[node.UUID] = struct{}{}
			unique = append(unique, nodesByUUID[node.UUID])
		}
		uniquePerEpisode[i] = unique
	}

	type nodePass struct {
		resolved []models.EntityNode
		uuidMap  map[string]string
	}
	firstPass, err := fanout.RunBounded(ctx, g.maxCoroutines, len(episodes), func(ctx context.Context, i int) (nodePass, error) {
		resolved, uuidMap, err := g.resolveNodes(ctx, view, uniquePerEpisode[i], episodes[i], prevs[i])
		return nodePass{resolved: resolved, uuidMap: uuidMap}, err
	})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	uuidMap = make(map[string]string)
	var resolvedNodes []models.EntityNode
	for _, pass := range firstPass {
		resolvedNodes = append(resolvedNodes, pass.resolved...)
		maps.Copy(uuidMap, pass.uuidMap)
	}
	for _, node := range resolvedNodes {
		nodesByUUID[node.UUID] = node
	}
	for i, nodes := range uniquePerEpisode {
		updated := make([]models.EntityNode, len(nodes))
		for j, node := range nodes {
			updatedUUID := node.UUID
			if mapped, ok := uuidMap[node.UUID]; ok {
				updatedUUID = mapped
			}
			updated[j] = nodesByUUID[updatedUUID]
		}
		uniquePerEpisode[i] = updated
	}

	hydratedPerEpisode, err := fanout.RunBounded(ctx, g.maxCoroutines, len(episodes), func(ctx context.Context, i int) ([]models.EntityNode, error) {
		return g.extractNodeAttributes(ctx, uniquePerEpisode[i], episodes[i], prevs[i], nil)
	})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	for _, nodes := range hydratedPerEpisode {
		hydrated = append(hydrated, nodes...)
	}

	// Edge pointer remap at the store-resolution site: endpoints follow
	// the phase's UUID map, and edges whose distinct endpoints collapse
	// drop here.
	uniqueEdgesPerEpisode := make([][]models.EntityEdge, len(episodes))
	edgeSeen := make(map[string]struct{})
	for i, edges := range edgesByEpisode {
		remapped := resolveEdgePointers(edges, uuidMap)
		unique := make([]models.EntityEdge, 0, len(remapped))
		for _, edge := range remapped {
			if _, dup := edgeSeen[edge.UUID]; dup {
				continue
			}
			edgeSeen[edge.UUID] = struct{}{}
			unique = append(unique, edge)
		}
		uniqueEdgesPerEpisode[i] = unique
	}

	type edgePair struct {
		resolved    []models.EntityEdge
		invalidated []models.EntityEdge
	}
	edgeResults, err := fanout.RunBounded(ctx, g.maxCoroutines, len(episodes), func(ctx context.Context, i int) (edgePair, error) {
		resolvedEdges, invalidatedEdges, _, err := g.resolveExtractedEdges(ctx, repos, view, episodes[i], uniqueEdgesPerEpisode[i], hydrated)
		return edgePair{resolved: resolvedEdges, invalidated: invalidatedEdges}, err
	})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	for _, pair := range edgeResults {
		resolved = append(resolved, pair.resolved...)
		invalidated = append(invalidated, pair.invalidated...)
	}
	return hydrated, resolved, invalidated, uuidMap, nil
}

// Fuzzy name matching for the in-batch node pass, ported from the pinned
// dedup helpers: exact normalized names resolve before this path runs;
// an entropy gate protects the MinHash/LSH candidate pruning, whose hits
// an exact Jaccard threshold then decides.
const (
	fuzzyEntropyThreshold    = 1.5
	fuzzyMinNameLength       = 6
	fuzzyMinTokenCount       = 2
	fuzzyJaccardThreshold    = 0.9
	fuzzyMinhashPermutations = 32
	fuzzyMinhashBandSize     = 4
)

var fuzzyNonWordRe = regexp.MustCompile(`[^a-z0-9' ]`)

// normalizeNameForFuzzy produces the fuzzier name form that keeps
// alphanumerics and apostrophes for n-gram shingles.
func normalizeNameForFuzzy(name string) string {
	normalized := fuzzyNonWordRe.ReplaceAllString(normalizeNameExact(name), " ")
	normalized = strings.TrimSpace(normalized)
	return whitespaceRe.ReplaceAllString(normalized, " ")
}

// nameEntropy approximates name specificity with Shannon entropy over the
// characters; short or repetitive names score low.
func nameEntropy(normalized string) float64 {
	compact := strings.ReplaceAll(normalized, " ", "")
	if compact == "" {
		return 0
	}
	counts := make(map[rune]int)
	for _, r := range compact {
		counts[r]++
	}
	entropy := 0.0
	for _, count := range counts {
		probability := float64(count) / float64(len([]rune(compact)))
		entropy -= probability * math.Log2(probability)
	}
	return entropy
}

// hasHighEntropy filters names too short or too repetitive to trust with
// fuzzy matching; the exact-name path runs regardless.
func hasHighEntropy(normalized string) bool {
	if len([]rune(normalized)) < fuzzyMinNameLength && len(strings.Fields(normalized)) < fuzzyMinTokenCount {
		return false
	}
	return nameEntropy(normalized) >= fuzzyEntropyThreshold
}

// nameShingles builds the 3-gram shingle set over the space-free name,
// rune-wise so multi-byte names shingle the same characters.
func nameShingles(normalized string) map[string]struct{} {
	cleaned := []rune(strings.ReplaceAll(normalized, " ", ""))
	out := make(map[string]struct{})
	if len(cleaned) < 2 {
		if len(cleaned) > 0 {
			out[string(cleaned)] = struct{}{}
		}
		return out
	}
	for i := 0; i+3 <= len(cleaned); i++ {
		out[string(cleaned[i:i+3])] = struct{}{}
	}
	return out
}

// hashShingle hashes one shingle under a permutation seed with the
// pinned 8-byte BLAKE2b construction.
func hashShingle(shingle string, seed int) uint64 {
	// Digest size 8 is a valid BLAKE2b length, so construction cannot
	// fail; hash.Hash writes never error.
	digest, _ := blake2b.New(8, nil)
	_, _ = fmt.Fprintf(digest, "%d:%s", seed, shingle)
	return binary.BigEndian.Uint64(digest.Sum(nil))
}

// minhashSignature computes the MinHash signature over the shingle set,
// one minimum hash per permutation seed; an empty set has none.
func minhashSignature(shingles map[string]struct{}) []uint64 {
	if len(shingles) == 0 {
		return nil
	}
	signature := make([]uint64, fuzzyMinhashPermutations)
	for seed := range fuzzyMinhashPermutations {
		minHash := uint64(math.MaxUint64)
		for shingle := range shingles {
			if hashed := hashShingle(shingle, seed); hashed < minHash {
				minHash = hashed
			}
		}
		signature[seed] = minHash
	}
	return signature
}

// lshBand is one fixed-size slice of a MinHash signature.
type lshBand [fuzzyMinhashBandSize]uint64

// lshBandKey indexes a bucket by band position and content, so equal
// bands across signatures collide.
type lshBandKey struct {
	position int
	band     lshBand
}

// lshBands splits a signature into full fixed-size bands.
func lshBands(signature []uint64) []lshBand {
	bands := make([]lshBand, 0, len(signature)/fuzzyMinhashBandSize)
	for start := 0; start+fuzzyMinhashBandSize <= len(signature); start += fuzzyMinhashBandSize {
		var band lshBand
		copy(band[:], signature[start:start+fuzzyMinhashBandSize])
		bands = append(bands, band)
	}
	return bands
}

// jaccardSimilarity compares two shingle sets; two empty sets are
// identical, one empty set matches nothing.
func jaccardSimilarity(a, b map[string]struct{}) float64 {
	if len(a) == 0 && len(b) == 0 {
		return 1
	}
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	intersection := 0
	for shingle := range a {
		if _, ok := b[shingle]; ok {
			intersection++
		}
	}
	return float64(intersection) / float64(len(a)+len(b)-intersection)
}

// buildFuzzyBuckets precomputes the pool's shingle sets and LSH buckets.
func buildFuzzyBuckets(poolOrder []string, pool map[string]models.EntityNode) (map[lshBandKey][]string, map[string]map[string]struct{}) {
	buckets := make(map[lshBandKey][]string)
	shinglesByUUID := make(map[string]map[string]struct{}, len(poolOrder))
	for _, uuid := range poolOrder {
		shingles := nameShingles(normalizeNameForFuzzy(pool[uuid].Name))
		shinglesByUUID[uuid] = shingles
		bands := lshBands(minhashSignature(shingles))
		for position, band := range bands {
			key := lshBandKey{position: position, band: band}
			buckets[key] = append(buckets[key], uuid)
		}
	}
	return buckets, shinglesByUUID
}

// resolveNodeWithFuzzy attempts the deterministic fuzzy resolution of one
// node against the canonical pool: MinHash/LSH candidates, exact Jaccard
// verdict. A nil result means the node resolves to nothing and becomes
// canonical itself. Candidate ids are compared in sorted order so equal
// scores resolve reproducibly.
func resolveNodeWithFuzzy(node models.EntityNode, poolOrder []string, pool map[string]models.EntityNode) *models.EntityNode {
	normalized := normalizeNameForFuzzy(node.Name)
	if !hasHighEntropy(normalized) {
		return nil
	}
	shingles := nameShingles(normalized)
	buckets, shinglesByUUID := buildFuzzyBuckets(poolOrder, pool)

	candidateSet := make(map[string]struct{})
	for position, band := range lshBands(minhashSignature(shingles)) {
		for _, uuid := range buckets[lshBandKey{position: position, band: band}] {
			candidateSet[uuid] = struct{}{}
		}
	}
	var bestUUID string
	bestScore := 0.0
	for _, uuid := range slices.Sorted(maps.Keys(candidateSet)) {
		if score := jaccardSimilarity(shingles, shinglesByUUID[uuid]); score > bestScore {
			bestScore = score
			bestUUID = uuid
		}
	}
	if bestUUID == "" || bestScore < fuzzyJaccardThreshold {
		return nil
	}
	merged := promoteResolvedNode(node, pool[bestUUID])
	return &merged
}
