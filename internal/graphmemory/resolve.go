// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"context"
	"errors"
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
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// Node and edge extraction and resolution, ported step for step from the
// pinned maintenance modules. Deterministic ordering: every accumulation
// follows extraction order and every map iteration goes through a sorted
// key list, so a scripted run is reproducible byte for byte.

const (
	// nodeDedupCandidateLimit and nodeDedupCosineMinScore mirror the pinned
	// node-dedup search parameters.
	nodeDedupCandidateLimit = 15
	nodeDedupCosineMinScore = 0.6

	// relevantSchemaLimit is the prior-episode context window upstream
	// retrieves when the caller supplied no explicit previous UUIDs.
	relevantSchemaLimit = 10

	// defaultEdgeName is the fallback relation name for edges that violate
	// their custom edge-type signature (the non-strict path renames).
	defaultEdgeName = "RELATES_TO"
)

var whitespaceRe = regexp.MustCompile(`[\s]+`)

// normalizeNameExact lowercases and collapses whitespace so equal names map
// to the same key.
func normalizeNameExact(name string) string {
	return strings.TrimSpace(whitespaceRe.ReplaceAllString(strings.ToLower(name), " "))
}

// generate runs one structured LLM call. Client failures surface verbatim
// so their error kinds survive (the bundled adapter already classifies 4xx
// as Query and transport failures as Transport); only unclassified errors
// are wrapped.
func (g *GraphMemory) generate(ctx context.Context, op string, tier llm.Tier, system, user string, schema *llm.Schema) (string, error) {
	raw, err := g.gen.Generate(ctx, tier, []llm.Message{
		{Role: llm.RoleSystem, Text: system},
		{Role: llm.RoleUser, Text: user},
	}, schema)
	if err != nil {
		if _, classified := errors.AsType[*grapherr.Error](err); classified {
			return "", err
		}
		return "", grapherr.QueryError(op, err)
	}
	return raw, nil
}

// classifyEmbedError keeps embedder failures' kinds intact (4xx arrive as
// Query, transport failures as Transport) and wraps anything unclassified.
func classifyEmbedError(op string, err error) error {
	if err == nil {
		return nil
	}
	if _, classified := errors.AsType[*grapherr.Error](err); classified {
		return err
	}
	return grapherr.QueryError(op, err)
}

// defaultEntityDescription is the pinned built-in Entity type description.
const defaultEntityDescription = "A specific, identifiable entity that does not fit any of the other listed types. Must still be a concrete, meaningful thing — specific enough to be uniquely identifiable. GOOD: a named entity not covered by the other types. BAD: \"luck\", \"ideas\", \"tomorrow\", \"things\", \"them\", \"everybody\", \"a sense of wonder\", \"great times\". When in doubt, do not extract the entity."

// entityTypesContext builds the ordered extraction context: the built-in
// Entity type first, then custom types in name order. Every type is
// filtered individually by the exclusion set, so excluding Entity keeps
// nonexcluded custom types extractable and ids stay contiguous over the
// survivors; an empty context means extraction yields nothing. Each
// custom type renders the description its configuration carries; a name
// without a description entry renders an empty one.
func (g *GraphMemory) entityTypesContext() []prompts.EntityType {
	all := []prompts.EntityType{{
		Name:        "Entity",
		Description: defaultEntityDescription,
	}}
	for _, name := range slices.Sorted(maps.Keys(g.entityTypes)) {
		all = append(all, prompts.EntityType{
			Name:        name,
			Description: g.entityTypeDescriptions[name],
		})
	}
	out := make([]prompts.EntityType, 0, len(all))
	for _, t := range all {
		if _, excluded := g.excluded[t.Name]; excluded {
			continue
		}
		t.ID = int64(len(out))
		out = append(out, t)
	}
	return out
}

// episodeRefs builds the previous-episode context entries for prompts.
func episodeRefs(prev []models.EpisodicNode) []prompts.EpisodeRef {
	refs := make([]prompts.EpisodeRef, len(prev))
	for i, ep := range prev {
		refs[i] = prompts.EpisodeRef{Name: ep.Name, Content: ep.Content}
	}
	return refs
}

// Warn messages for the empty-extraction observability contract. They
// name no content: identities and counts ride the typed fields.
const (
	emptyExtractionWarn  = "empty extraction: the episode produced no nodes and no entity edges"
	blankNameSkipWarn    = "extracted entity has a blank name; the item is skipped"
	excludedTypeSkipWarn = "extracted entity carries an excluded type; the item is skipped"
	blankEdgeSkipWarn    = "extracted edge has a blank endpoint name or fact; the item is skipped"
	excludedEdgeSkipWarn = "extracted edge names an excluded endpoint; the item is skipped"
)

// combinedEnglishInstructions carries the exact English instruction text
// for the combined single-episode extraction mode. The wording is a fixed,
// approved contract: reproduce it byte-for-byte, including the trailing
// newline, and never paraphrase or reflow it. The live combined branch
// supplies it through CombinedExtractInput.CustomInstructions; bulk
// extraction always runs with empty custom instructions.
const combinedEnglishInstructions = `Additional requirements for this English-source episode
- Extract every fact that is clearly stated or unambiguously implied by the current episode. Preserve the speaker's attribution, negation, uncertainty, and conditions.
- Emit one fact per atomic statement. Do not merge distinct statements into a single fact, even when they share a subject or could be phrased compactly; a compound sentence carrying two assertions yields two facts.
- Do not drop a concrete detail merely because it describes one entity. Connect it to another extracted entity that genuinely anchors the detail. When no other extracted entity fits, use a self-referencing fact as permitted above. Do not invent an unrelated entity to provide an endpoint.
- Treat a more detailed restatement as new information. Preserve every additional concrete detail instead of discarding it as a duplicate of a broader statement.
- Preserve the specific nouns, numbers, quantities, units, descriptors, frequencies, conditions, and sequence information in each fact. Do not replace them with broader categories or general claims.
- Write entity names and facts in English. Copy proper names, product names, and identifiers exactly as written in the current episode, including their original script and diacritics. Translate the surrounding prose while preserving those names. Do not transliterate or anglicize them. Keep relation_type in English SCREAMING_SNAKE_CASE.
`

// extractionStats counts the items one add's extraction responses carried
// and the items the item filters dropped. Observability only: the counters
// never influence pipeline decisions. Parsed counts the shape-valid items
// the parser returned; malformed items are counted and warned by the
// parser itself.
type extractionStats struct {
	nodesParsed  int
	nodesSkipped int
	edgesParsed  int
	edgesSkipped int
}

// extractNodes runs the node-extraction prompt for the episode's source
// kind, converts the response to entity nodes with episode attribution and
// collapses same-message exact-duplicate names. Zero nodes is a valid
// outcome (including the empty-type-context early return).
func (g *GraphMemory) extractNodes(ctx context.Context, episode models.EpisodicNode, prev []models.EpisodicNode, stats *extractionStats) ([]models.EntityNode, map[string][]int, error) {
	const op = "extract-nodes"
	typesContext := g.entityTypesContext()
	if len(typesContext) == 0 {
		return nil, map[string][]int{}, nil
	}
	refs := episodeRefs(prev)
	var system, user string
	var err error
	switch episode.Source {
	case models.SourceMessage:
		system, user, err = prompts.RenderExtractNodesMessage(prompts.ExtractNodesMessageInput{
			PreviousEpisodes: refs,
			EntityTypes:      typesContext,
			EpisodeContent:   episode.Content,
		})
	case models.SourceJSON:
		system, user, err = prompts.RenderExtractNodesJSON(prompts.ExtractNodesJSONInput{
			EntityTypes:       typesContext,
			SourceDescription: episode.SourceDescription,
			EpisodeContent:    episode.Content,
		})
	default:
		// text and fact_triple both use the unstructured text prompt.
		system, user, err = prompts.RenderExtractNodesText(prompts.ExtractNodesTextInput{
			EntityTypes:    typesContext,
			EpisodeContent: episode.Content,
		})
	}
	if err != nil {
		return nil, nil, grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierDefault, system, user, prompts.ExtractedEntitiesSchema())
	if err != nil {
		return nil, nil, err
	}
	parsed, err := prompts.ParseExtractNodes(raw, g.logger)
	if err != nil {
		return nil, nil, err
	}

	// add_episode extracts from exactly one episode; the index clamping
	// keeps the general shape the multi-episode bulk path shares.
	episodes := []models.EpisodicNode{episode}
	stats.nodesParsed = len(parsed.Nodes)
	nodes := make([]models.EntityNode, 0, len(parsed.Nodes))
	indexMap := make(map[string][]int, len(parsed.Nodes))
	for i, extracted := range parsed.Nodes {
		if strings.TrimSpace(extracted.Name) == "" {
			stats.nodesSkipped++
			g.logger.WithString("op", op).
				WithString("episode_uuid", episode.UUID).
				WithInt("index", i).
				Warn(blankNameSkipWarn)
			continue
		}
		typeName := "Entity"
		if extracted.EntityTypeID >= 0 && int(extracted.EntityTypeID) < len(typesContext) {
			typeName = typesContext[extracted.EntityTypeID].Name
		}
		if _, excluded := g.excluded[typeName]; excluded {
			stats.nodesSkipped++
			g.logger.WithString("op", op).
				WithString("episode_uuid", episode.UUID).
				WithInt("index", i).
				WithString("entity_type", typeName).
				Warn(excludedTypeSkipWarn)
			continue
		}
		uuid, err := g.newUUID(op)
		if err != nil {
			return nil, nil, err
		}
		labels := []string{"Entity"}
		if typeName != "Entity" {
			labels = append(labels, typeName)
		}
		node := models.EntityNode{
			UUID:      uuid,
			GroupID:   episode.GroupID,
			Name:      extracted.Name,
			Labels:    labels,
			CreatedAt: g.clock.Now().UTC(),
		}
		indices := make([]int, 0, len(extracted.EpisodeIndices))
		for _, idx := range extracted.EpisodeIndices {
			if idx >= 0 && idx < len(episodes) {
				indices = append(indices, idx)
			}
		}
		if len(indices) == 0 {
			indices = []int{0}
		}
		nodes = append(nodes, node)
		indexMap[node.UUID] = indices
	}
	return collapseExactDuplicateNodes(nodes, indexMap), indexMap, nil
}

// collapseExactDuplicateNodes merges same-message duplicates with the same
// normalized name, keeping the more specific node (more non-Entity labels,
// then the longer stripped name) and merging episode indices.
func collapseExactDuplicateNodes(nodes []models.EntityNode, indexMap map[string][]int) []models.EntityNode {
	if len(nodes) < 2 {
		return nodes
	}
	canonicalByName := make(map[string]models.EntityNode, len(nodes))
	var order []string
	for _, node := range nodes {
		key := normalizeNameExact(node.Name)
		existing, found := canonicalByName[key]
		if !found {
			canonicalByName[key] = node
			order = append(order, key)
			continue
		}
		existingSpecific := specificLabels(existing.Labels)
		nodeSpecific := specificLabels(node.Labels)
		if len(nodeSpecific) > len(existingSpecific) ||
			(len(nodeSpecific) == len(existingSpecific) && len(strings.TrimSpace(node.Name)) > len(strings.TrimSpace(existing.Name))) {
			canonicalByName[key] = node
			mergeEpisodeIndices(indexMap, existing.UUID, node.UUID)
		} else {
			mergeEpisodeIndices(indexMap, node.UUID, existing.UUID)
		}
	}
	out := make([]models.EntityNode, 0, len(order))
	for _, key := range order {
		out = append(out, canonicalByName[key])
	}
	return out
}

func mergeEpisodeIndices(indexMap map[string][]int, fromUUID, toUUID string) {
	if fromUUID == toUUID {
		return
	}
	merged := append(slices.Clone(indexMap[fromUUID]), indexMap[toUUID]...)
	slices.Sort(merged)
	merged = slices.Compact(merged)
	delete(indexMap, fromUUID)
	indexMap[toUUID] = merged
}

func specificLabels(labels []string) []string {
	return slices.DeleteFunc(slices.Clone(labels), func(label string) bool {
		return label == "Entity"
	})
}

// resolveNodes resolves extracted nodes against store candidates and
// returns the resolved node list (positionally aligned with extracted) and
// the extracted-UUID to resolved-UUID map. Nodes without candidates stay
// as-is; nodes with exactly one exact-name match resolve deterministically;
// the rest escalate to one LLM dedupe call.
func (g *GraphMemory) resolveNodes(ctx context.Context, bound boundStorage, extracted []models.EntityNode, episode models.EpisodicNode, prev []models.EpisodicNode) ([]models.EntityNode, map[string]string, error) {
	const op = "resolve-nodes"
	if len(extracted) == 0 {
		return nil, map[string]string{}, nil
	}
	candidates, err := g.collectNodeCandidates(ctx, bound, extracted)
	if err != nil {
		return nil, nil, err
	}

	resolved := make([]models.EntityNode, len(extracted))
	uuidMap := make(map[string]string, len(extracted))
	var unresolved []int

	for i, node := range extracted {
		nodeCandidates := candidates[i]
		if len(nodeCandidates) == 0 {
			continue
		}
		var exactMatches []models.EntityNode
		for _, candidate := range nodeCandidates {
			if normalizeNameExact(candidate.Name) == normalizeNameExact(node.Name) {
				exactMatches = append(exactMatches, candidate)
			}
		}
		if len(exactMatches) == 1 {
			match := promoteResolvedNode(node, exactMatches[0])
			resolved[i] = match
			uuidMap[node.UUID] = match.UUID
			continue
		}
		// Zero or ambiguous exact matches escalate to the LLM.
		unresolved = append(unresolved, i)
	}

	if len(unresolved) > 0 {
		if err := g.resolveNodesWithLLM(ctx, op, extracted, candidates, resolved, uuidMap, unresolved, episode, prev); err != nil {
			return nil, nil, err
		}
	}

	for i, node := range extracted {
		if resolved[i].UUID == "" {
			resolved[i] = node
			uuidMap[node.UUID] = node.UUID
		}
	}
	return resolved, uuidMap, nil
}

// collectNodeCandidates returns, per extracted node, the merged
// exact-name and cosine-similarity candidate lists in that order with
// UUID-deduplicated entries.
func (g *GraphMemory) collectNodeCandidates(ctx context.Context, bound boundStorage, extracted []models.EntityNode) ([][]models.EntityNode, error) {
	const op = "collect-node-candidates"

	exactByName := make([][]models.EntityNode, len(extracted))
	names := make([]string, 0, len(extracted))
	for _, node := range extracted {
		if strings.TrimSpace(node.Name) != "" {
			names = append(names, node.Name)
		}
	}
	if len(names) > 0 {
		exactNodes, err := bound.ops.queries.NodesByNames(ctx, names)
		if err != nil {
			return nil, err
		}
		byKey := make(map[string][]models.EntityNode)
		for _, candidate := range exactNodes {
			key := normalizeNameExact(candidate.Name)
			if key == "" {
				continue
			}
			byKey[key] = append(byKey[key], candidate)
		}
		for i, node := range extracted {
			exactByName[i] = byKey[normalizeNameExact(node.Name)]
		}
	}

	// Resolution queries use the same name-only document as stored entity
	// vectors.
	semantic := make([][]models.EntityNode, len(extracted))
	queryIndices := make([]int, 0, len(extracted))
	queries := make([]string, 0, len(extracted))
	for i, node := range extracted {
		if strings.TrimSpace(node.Name) != "" {
			queryIndices = append(queryIndices, i)
			queries = append(queries, nodeEmbeddingText(node))
		}
	}
	if len(queries) > 0 {
		vectors, err := g.emb.EmbedBatch(ctx, queries)
		if err != nil {
			return nil, classifyEmbedError(op, err)
		}
		if len(vectors) != len(queries) {
			return nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the embedder returned %d vectors for %d node-name queries; every batch input must produce exactly one vector",
				len(vectors), len(queries)))
		}
		results, err := fanout.RunBounded(ctx, g.maxCoroutines, len(queries), func(ctx context.Context, i int) ([]models.EntityNode, error) {
			return bound.ops.queries.NodeSimilarity(ctx, vectors[i], nodeDedupCandidateLimit, nodeDedupCosineMinScore)
		})
		if err != nil {
			return nil, err
		}
		for j, idx := range queryIndices {
			semantic[idx] = results[j]
		}
	}

	merged := make([][]models.EntityNode, len(extracted))
	for i := range extracted {
		var seen []string
		combined := make([]models.EntityNode, 0, len(exactByName[i])+len(semantic[i]))
		for _, candidate := range slices.Concat(exactByName[i], semantic[i]) {
			if slices.Contains(seen, candidate.UUID) {
				continue
			}
			seen = append(seen, candidate.UUID)
			combined = append(combined, candidate)
		}
		merged[i] = combined
	}
	return merged, nil
}

// resolveNodesWithLLM escalates unresolved nodes to the batch dedupe
// prompt. Malformed, out-of-range and duplicate LLM ids are warned and
// skipped; the workflow stays deterministic when the model misbehaves.
func (g *GraphMemory) resolveNodesWithLLM(ctx context.Context, op string, extracted []models.EntityNode, candidates [][]models.EntityNode, resolved []models.EntityNode, uuidMap map[string]string, unresolved []int, episode models.EpisodicNode, prev []models.EpisodicNode) error {
	llmExtracted := make([]models.EntityNode, len(unresolved))
	for i, idx := range unresolved {
		llmExtracted[i] = extracted[idx]
	}
	var llmCandidates []models.EntityNode
	seen := make(map[string]struct{})
	for _, idx := range unresolved {
		for _, candidate := range candidates[idx] {
			if _, dup := seen[candidate.UUID]; dup {
				continue
			}
			seen[candidate.UUID] = struct{}{}
			llmCandidates = append(llmCandidates, candidate)
		}
	}

	extractedRefs := make([]prompts.NodeRef, len(llmExtracted))
	for i, node := range llmExtracted {
		extractedRefs[i] = prompts.NodeRef{UUID: node.UUID, Name: node.Name, Summary: node.Summary}
	}
	existingRefs := make([]prompts.NodeRef, len(llmCandidates))
	candidatesByDisplayID := make(map[int64]models.EntityNode, len(llmCandidates))
	for i, candidate := range llmCandidates {
		existingRefs[i] = prompts.NodeRef{UUID: candidate.UUID, Name: candidate.Name, Summary: truncateRunes(candidate.Summary, 120)}
		candidatesByDisplayID[int64(i)] = candidate
	}
	system, user, err := prompts.RenderDedupeNodes(prompts.DedupeNodesInput{
		PreviousEpisodes: episodeRefs(prev),
		EpisodeContent:   episode.Content,
		ExtractedNodes:   extractedRefs,
		ExistingNodes:    existingRefs,
	})
	if err != nil {
		return grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierDefault, system, user, prompts.NodeResolutionsSchema())
	if err != nil {
		return err
	}
	parsed, err := prompts.ParseDedupeNodes(raw, g.logger)
	if err != nil {
		return err
	}

	processed := make(map[int64]struct{}, len(parsed.Resolutions))
	for _, resolution := range parsed.Resolutions {
		if resolution.ID < 0 || int(resolution.ID) >= len(unresolved) {
			validRange := fmt.Sprintf("0-%d", len(unresolved)-1)
			g.logger.WithString("op", op).
				WithInt64("id", resolution.ID).
				WithString("valid_range", validRange).
				Warn("node dedupe response carried an id outside the extracted entity range; the resolution is skipped")
			continue
		}
		if _, dup := processed[resolution.ID]; dup {
			g.logger.WithString("op", op).
				WithInt64("id", resolution.ID).
				Warn("node dedupe response carried a duplicate id; only the first resolution applies")
			continue
		}
		processed[resolution.ID] = struct{}{}
		originalIndex := unresolved[resolution.ID]
		extractedNode := extracted[originalIndex]
		var resolvedNode models.EntityNode
		if resolution.DuplicateCandidateID < 0 {
			resolvedNode = extractedNode
		} else if candidate, ok := candidatesByDisplayID[resolution.DuplicateCandidateID]; ok {
			resolvedNode = promoteResolvedNode(extractedNode, candidate)
		} else {
			g.logger.WithString("op", op).
				WithInt64("duplicate_candidate_id", resolution.DuplicateCandidateID).
				WithString("node_uuid", extractedNode.UUID).
				Warn("node dedupe response carried an unknown duplicate_candidate_id; the entity is treated as new")
			resolvedNode = extractedNode
		}
		resolved[originalIndex] = resolvedNode
		uuidMap[extractedNode.UUID] = resolvedNode.UUID
	}
	return nil
}

// promoteResolvedNode merges useful extracted data into the canonical node
// and promotes its type when the extraction carries strictly more specific
// labels than the canonical set.
func promoteResolvedNode(extracted, resolved models.EntityNode) models.EntityNode {
	merged := models.Attributes{}
	maps.Copy(merged, resolved.Attributes)
	for key, value := range extracted.Attributes {
		if value == nil {
			continue
		}
		if text, isString := value.(string); isString && strings.TrimSpace(text) == "" {
			continue
		}
		merged[key] = value
	}
	resolved.Attributes = merged

	resolvedSpecific := specificLabels(resolved.Labels)
	extractedSpecific := specificLabels(extracted.Labels)
	// Promotion fires when the canonical specific set is a strict subset of
	// the extracted one: only then did the extraction see strictly more
	// specific labels than the stored node carries.
	subset := len(resolvedSpecific) < len(extractedSpecific)
	for _, label := range resolvedSpecific {
		if !slices.Contains(extractedSpecific, label) {
			subset = false
			break
		}
	}
	if !subset {
		return resolved
	}
	promoted := []string{"Entity"}
	for _, label := range slices.Concat(resolvedSpecific, extractedSpecific) {
		if !slices.Contains(promoted, label) {
			promoted = append(promoted, label)
		}
	}
	resolved.Labels = promoted
	return resolved
}

func truncateRunes(text string, limit int) string {
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return string(runes[:limit])
}

// extractEdges runs the fact-extraction prompt over the extracted nodes,
// validates endpoint names, materializes dangling endpoints and converts
// the response to entity edges with parsed and future-normalized temporal
// bounds. The extracted-nodes slice gains materialized endpoints (names
// already resolve through the endpoint map); the return carries the ones
// surviving the pruning pass.
func (g *GraphMemory) extractEdges(ctx context.Context, episode models.EpisodicNode, extracted *[]models.EntityNode, prev []models.EpisodicNode, stats *extractionStats) ([]models.EntityEdge, []models.EntityNode, error) {
	const op = "extract-edges"
	initialUUIDs := make([]string, len(*extracted))
	nameToNode := make(map[string]models.EntityNode, len(*extracted))
	for i, node := range *extracted {
		initialUUIDs[i] = node.UUID
		nameToNode[normalizeNameExact(node.Name)] = node
	}

	entities := make([]prompts.EdgeEntity, len(*extracted))
	for i, node := range *extracted {
		entities[i] = prompts.EdgeEntity{UUID: node.UUID, Name: node.Name, GroupID: node.GroupID, Labels: node.Labels}
	}
	edgeTypes := g.promptEdgeTypes()
	system, user, err := prompts.RenderEdge(prompts.EdgeInput{
		PreviousEpisodes: episodeRefs(prev),
		EpisodeContent:   episode.Content,
		Nodes:            entities,
		ReferenceTime:    utils.FormatPythonISO(episode.ValidAt),
		EdgeTypes:        edgeTypes,
	})
	if err != nil {
		return nil, nil, grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierDefault, system, user, prompts.ExtractedEdgesSchema())
	if err != nil {
		return nil, nil, err
	}
	parsed, err := prompts.ParseExtractEdges(raw, g.logger)
	if err != nil {
		return nil, nil, err
	}

	stats.edgesParsed = len(parsed.Edges)
	var kept []prompts.ExtractedEdge
	for i, edgeData := range parsed.Edges {
		sourceName := strings.TrimSpace(edgeData.SourceEntityName)
		targetName := strings.TrimSpace(edgeData.TargetEntityName)
		if sourceName == "" || targetName == "" || strings.TrimSpace(edgeData.Fact) == "" {
			stats.edgesSkipped++
			g.logger.WithString("op", op).
				WithString("episode_uuid", episode.UUID).
				WithInt("index", i).
				Warn(blankEdgeSkipWarn)
			continue
		}
		source, err := g.endpointNode(nameToNode, sourceName, episode.GroupID, extracted, op)
		if err != nil {
			return nil, nil, err
		}
		target, err := g.endpointNode(nameToNode, targetName, episode.GroupID, extracted, op)
		if err != nil {
			return nil, nil, err
		}
		edgeData.SourceEntityName = source.Name
		edgeData.TargetEntityName = target.Name
		kept = append(kept, edgeData)
	}

	if len(kept) == 0 {
		return nil, pruneUnreferencedMaterialized(*extracted, initialUUIDs, nil), nil
	}

	edges := make([]models.EntityEdge, 0, len(kept))
	for _, edgeData := range kept {
		source, sourceOK := nameToNode[normalizeNameExact(edgeData.SourceEntityName)]
		target, targetOK := nameToNode[normalizeNameExact(edgeData.TargetEntityName)]
		if !sourceOK || !targetOK {
			g.logger.WithString("op", op).
				WithString("fact", edgeData.Fact).
				Warn("extracted edge lost its endpoint node after name resolution; the fact is skipped")
			continue
		}
		validAt, invalidAt, warnValid, warnInvalid := parseEdgeBounds(edgeData.ValidAt, edgeData.InvalidAt)
		if warnValid != "" {
			g.logger.WithString("op", op).
				WithString("valid_at", warnValid).
				Warn("extracted edge valid_at did not parse; the edge starts with no start bound")
		}
		if warnInvalid != "" {
			g.logger.WithString("op", op).
				WithString("invalid_at", warnInvalid).
				Warn("extracted edge invalid_at did not parse; the edge starts with no end bound")
		}
		episodeUUIDs := prompts.EpisodeUUIDs(edgeData.EpisodeIndices, []string{episode.UUID})
		reference := edgeReferenceTime([]models.EpisodicNode{episode}, edgeData.EpisodeIndices)
		var referencePtr *time.Time
		if !reference.IsZero() {
			referencePtr = &reference
		}
		validAt, invalidAt = utils.NormalizeFutureBounds(edgeData.Fact, referencePtr, validAt, invalidAt)
		uuid, err := g.newUUID(op)
		if err != nil {
			return nil, nil, err
		}
		edges = append(edges, models.EntityEdge{
			UUID:           uuid,
			GroupID:        episode.GroupID,
			SourceNodeUUID: source.UUID,
			TargetNodeUUID: target.UUID,
			Name:           edgeData.RelationType,
			Fact:           edgeData.Fact,
			Episodes:       episodeUUIDs,
			CreatedAt:      g.clock.Now().UTC(),
			ValidAt:        validAt,
			InvalidAt:      invalidAt,
			ReferenceTime:  referencePtr,
		})
	}

	referenced := make(map[string]struct{}, len(edges)*2)
	for _, edge := range edges {
		referenced[edge.SourceNodeUUID] = struct{}{}
		referenced[edge.TargetNodeUUID] = struct{}{}
	}
	materialized := pruneUnreferencedMaterialized(*extracted, initialUUIDs, referenced)
	return edges, materialized, nil
}

// combinedExtraction runs the shared combined node/edge extraction for
// one episode: a single default-tier LLM call carrying the caller's
// custom instructions, then node conversion with exact-duplicate
// collapse and edge conversion with dangling-endpoint materialization.
// Conversion stats and per-skip warnings are emitted here; timestamp
// extraction and orphan pruning belong to the callers.
func (g *GraphMemory) combinedExtraction(ctx context.Context, episode models.EpisodicNode, prev []models.EpisodicNode, customInstructions string, stats *extractionStats) (bulkExtraction, error) {
	const op = "extract-combined"
	out := bulkExtraction{}
	typesContext := g.entityTypesContext()
	if len(typesContext) == 0 {
		return out, nil
	}
	edgeTypes := g.promptEdgeTypes()
	var referenceTime string
	if !episode.ValidAt.IsZero() {
		referenceTime = utils.FormatPythonISO(episode.ValidAt.UTC())
	}
	system, user, err := prompts.RenderCombinedExtract(prompts.CombinedExtractInput{
		EntityTypes:        typesContext,
		EdgeTypes:          edgeTypes,
		CustomInstructions: customInstructions,
		PreviousEpisodes:   episodeRefs(prev),
		EpisodeContent:     episode.Content,
		ReferenceTime:      referenceTime,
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
	stats.nodesParsed = len(parsed.Nodes)
	stats.edgesParsed = len(parsed.Edges)

	// Nodes: blank names drop, out-of-range type ids fall back to the
	// built-in type, and excluded types drop with their normalized names
	// remembered so edges naming them drop too.
	var excludedNames []string
	for i, extracted := range parsed.Nodes {
		if strings.TrimSpace(extracted.Name) == "" {
			stats.nodesSkipped++
			g.logger.WithString("op", op).
				WithString("episode_uuid", episode.UUID).
				WithInt("index", i).
				Warn(blankNameSkipWarn)
			continue
		}
		typeName := "Entity"
		if extracted.EntityTypeID >= 0 && int(extracted.EntityTypeID) < len(typesContext) {
			typeName = typesContext[extracted.EntityTypeID].Name
		}
		if _, excluded := g.excluded[typeName]; excluded {
			stats.nodesSkipped++
			g.logger.WithString("op", op).
				WithString("episode_uuid", episode.UUID).
				WithInt("index", i).
				WithString("entity_type", typeName).
				Warn(excludedTypeSkipWarn)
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
	for i, edgeData := range parsed.Edges {
		if strings.TrimSpace(edgeData.Fact) == "" {
			stats.edgesSkipped++
			g.logger.WithString("op", op).
				WithString("episode_uuid", episode.UUID).
				WithInt("index", i).
				Warn(blankEdgeSkipWarn)
			continue
		}
		sourceName := strings.TrimSpace(edgeData.SourceEntityName)
		targetName := strings.TrimSpace(edgeData.TargetEntityName)
		if sourceName == "" || targetName == "" {
			stats.edgesSkipped++
			g.logger.WithString("op", op).
				WithString("episode_uuid", episode.UUID).
				WithInt("index", i).
				Warn(blankEdgeSkipWarn)
			continue
		}
		if slices.Contains(excludedNames, normalizeNameExact(sourceName)) ||
			slices.Contains(excludedNames, normalizeNameExact(targetName)) {
			stats.edgesSkipped++
			g.logger.WithString("op", op).
				WithString("episode_uuid", episode.UUID).
				WithInt("index", i).
				Warn(excludedEdgeSkipWarn)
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
	return out, nil
}

// parseEdgeBounds parses the extraction's timestamp strings, reporting the
// unparsable values back as warn text instead of failing the episode.
func parseEdgeBounds(validAt, invalidAt string) (parsedValid, parsedInvalid *time.Time, warnValid, warnInvalid string) {
	if validAt != "" {
		if parsed, err := utils.ParseFlexible(validAt); err != nil {
			warnValid = validAt
		} else {
			parsedValid = &parsed
		}
	}
	if invalidAt != "" {
		if parsed, err := utils.ParseFlexible(invalidAt); err != nil {
			warnInvalid = invalidAt
		} else {
			parsedInvalid = &parsed
		}
	}
	return parsedValid, parsedInvalid, warnValid, warnInvalid
}

// endpointNode returns the node for one endpoint name, materializing a
// dangling one when the extraction never listed it. The map holds node
// values, so later slice growth cannot dangle the lookups.
func (g *GraphMemory) endpointNode(nameToNode map[string]models.EntityNode, name, groupID string, extracted *[]models.EntityNode, op string) (models.EntityNode, error) {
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
		GroupID:   groupID,
		Name:      strings.TrimSpace(name),
		Labels:    []string{"Entity"},
		CreatedAt: g.clock.Now().UTC(),
	}
	*extracted = append(*extracted, node)
	nameToNode[key] = node
	return node, nil
}

// pruneUnreferencedMaterialized drops materialized nodes no kept edge
// references (mutating the slice in place) and returns the survivors.
func pruneUnreferencedMaterialized(nodes []models.EntityNode, initialUUIDs []string, referenced map[string]struct{}) []models.EntityNode {
	initial := make(map[string]struct{}, len(initialUUIDs))
	for _, uuid := range initialUUIDs {
		initial[uuid] = struct{}{}
	}
	survivors := nodes[:0]
	var materialized []models.EntityNode
	for _, node := range nodes {
		_, wasInitial := initial[node.UUID]
		_, isReferenced := referenced[node.UUID]
		if !wasInitial && !isReferenced {
			continue
		}
		if !wasInitial {
			materialized = append(materialized, node)
		}
		survivors = append(survivors, node)
	}
	clear(nodes[len(survivors):])
	return materialized
}

// resolveEdgePointers repoints edge endpoints through the UUID resolution
// map. Edges whose two DISTINCT extracted endpoints collapse onto one node
// are dropped; edges extracted with source==target from the start are kept.
func resolveEdgePointers(edges []models.EntityEdge, uuidMap map[string]string) []models.EntityEdge {
	surviving := make([]models.EntityEdge, 0, len(edges))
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

// mergeMaterializedEndpointNodes folds endpoints materialized during edge
// extraction into the resolved node set. Nodes resolved for this episode
// are not persisted yet and are invisible to store search, so match by name
// first and send only the remainder through node resolution.
func (g *GraphMemory) mergeMaterializedEndpointNodes(ctx context.Context, bound boundStorage, materialized []models.EntityNode, episode models.EpisodicNode, prev []models.EpisodicNode, nodes []models.EntityNode, uuidMap map[string]string) ([]models.EntityNode, map[string]string, error) {
	nodesByName := make(map[string]models.EntityNode, len(nodes))
	knownUUIDs := make(map[string]struct{}, len(nodes))
	for _, node := range nodes {
		nodesByName[normalizeNameExact(node.Name)] = node
		knownUUIDs[node.UUID] = struct{}{}
	}
	var unresolved []models.EntityNode
	for _, node := range materialized {
		if _, known := knownUUIDs[node.UUID]; known {
			continue
		}
		if existing, found := nodesByName[normalizeNameExact(node.Name)]; found {
			uuidMap[node.UUID] = existing.UUID
			continue
		}
		unresolved = append(unresolved, node)
	}
	if len(unresolved) == 0 {
		return nodes, uuidMap, nil
	}
	resolvedNodes, materializedUUIDMap, err := g.resolveNodes(ctx, bound, unresolved, episode, prev)
	if err != nil {
		return nil, nil, err
	}
	maps.Copy(uuidMap, materializedUUIDMap)
	for _, node := range resolvedNodes {
		if _, known := knownUUIDs[node.UUID]; known {
			continue
		}
		nodes = append(nodes, node)
		knownUUIDs[node.UUID] = struct{}{}
	}
	return nodes, uuidMap, nil
}

// promptEdgeTypes builds the fact-type prompt entries: every configured
// edge type in sorted-name order, each carrying the endpoint signatures
// that declare it. Signature pairs append in the sorted pair-list order
// because Go map iteration is random; a type no signature declares keeps
// the upstream (Entity, Entity) default.
func (g *GraphMemory) promptEdgeTypes() []prompts.EdgeType {
	signatures := make(map[string][][2]string, len(g.edgeTypeMap))
	for _, pair := range g.edgeTypePairs {
		for _, name := range g.edgeTypeMap[pair] {
			// prompts.EdgeType.Signatures keeps the raw pair shape; the
			// named fields convert at this boundary.
			signatures[name] = append(signatures[name], [2]string{pair.From, pair.To})
		}
	}
	out := make([]prompts.EdgeType, 0, len(g.edgeTypes))
	for _, name := range g.defaultEdgeNames {
		sigs := signatures[name]
		if len(sigs) == 0 {
			sigs = [][2]string{{"Entity", "Entity"}}
		}
		out = append(out, prompts.EdgeType{Name: name, Description: g.edgeTypes[name], Signatures: sigs})
	}
	return out
}

// edgeTypesForEndpoints returns the custom edge-type names whose declared
// signature matches the edge's endpoint labels. Only names also defined in
// the edge-types configuration match.
func (g *GraphMemory) edgeTypesForEndpoints(edge models.EntityEdge, uuidEntityMap map[string]models.EntityNode) []string {
	sourceLabels := []string{"Entity"}
	if node, ok := uuidEntityMap[edge.SourceNodeUUID]; ok {
		sourceLabels = append(slices.Clone(node.Labels), "Entity")
	}
	targetLabels := []string{"Entity"}
	if node, ok := uuidEntityMap[edge.TargetNodeUUID]; ok {
		targetLabels = append(slices.Clone(node.Labels), "Entity")
	}
	var matching []string
	for _, pair := range g.edgeTypePairs {
		if !slices.Contains(sourceLabels, pair.From) || !slices.Contains(targetLabels, pair.To) {
			continue
		}
		for _, name := range g.edgeTypeMap[pair] {
			if _, defined := g.edgeTypes[name]; defined && !slices.Contains(matching, name) {
				matching = append(matching, name)
			}
		}
	}
	return matching
}

// signedEdgeTypeNames lists every edge-type name declared by some signature.
func (g *GraphMemory) signedEdgeTypeNames() []string {
	var signed []string
	for _, pair := range g.edgeTypePairs {
		for _, name := range g.edgeTypeMap[pair] {
			if !slices.Contains(signed, name) {
				signed = append(signed, name)
			}
		}
	}
	return signed
}

// enforceEdgeTypeSignatures renames edges that carry a signed custom type
// name not matching their endpoint signature to the default relation name
// (the non-strict path; the strict drop path belongs to the bulk pipeline).
func (g *GraphMemory) enforceEdgeTypeSignatures(edges []models.EntityEdge, matchingPerEdge [][]string) []models.EntityEdge {
	signed := g.signedEdgeTypeNames()
	out := edges[:0]
	for i, edge := range edges {
		if slices.Contains(signed, edge.Name) && !slices.Contains(matchingPerEdge[i], edge.Name) {
			edge.Name = defaultEdgeName
			edge.Attributes = models.Attributes{}
		}
		out = append(out, edge)
	}
	return out
}

// resolveExtractedEdges resolves extracted edges against the existing
// graph: embed the facts, run the endpoint-pair-filtered and the
// unfiltered edge searches per edge, dedupe through the LLM, apply
// temporal invalidation and re-embed the resolved and invalidated sets.
func (g *GraphMemory) resolveExtractedEdges(ctx context.Context, bound boundStorage, episode models.EpisodicNode, edges []models.EntityEdge, nodes []models.EntityNode) (resolved, invalidated, newEdges []models.EntityEdge, err error) {
	// Resolve dates before either exact or model-selected reuse can discard
	// the incoming edge. The bulk path already dates its extracted batch.
	dated, err := fanout.RunBounded(ctx, g.maxCoroutines, len(edges), func(ctx context.Context, i int) (models.EntityEdge, error) {
		edge := edges[i]
		if err := g.extractEdgeTimestamps(ctx, &edge, episode); err != nil {
			return models.EntityEdge{}, err
		}
		return edge, nil
	})
	if err != nil {
		return nil, nil, nil, err
	}
	return g.resolveDatedEdges(ctx, bound, episode, dated, nodes)
}

func (g *GraphMemory) resolveDatedEdges(ctx context.Context, bound boundStorage, episode models.EpisodicNode, edges []models.EntityEdge, nodes []models.EntityNode) (resolved, invalidated, newEdges []models.EntityEdge, err error) {
	const op = "resolve-edges"
	if len(edges) == 0 {
		return nil, nil, nil, nil
	}
	searchers, err := bound.ops.searchers.Searchers([]string{bound.group})
	if err != nil {
		return nil, nil, nil, err
	}
	searcher := searchers.Edge

	uuidEntityMap := make(map[string]models.EntityNode, len(nodes))
	for _, node := range nodes {
		uuidEntityMap[node.UUID] = node
	}
	var missingUUIDs []string
	seenMissing := make(map[string]struct{})
	for _, edge := range edges {
		for _, uuid := range []string{edge.SourceNodeUUID, edge.TargetNodeUUID} {
			if _, known := uuidEntityMap[uuid]; known {
				continue
			}
			if _, listed := seenMissing[uuid]; listed {
				continue
			}
			seenMissing[uuid] = struct{}{}
			missingUUIDs = append(missingUUIDs, uuid)
		}
	}
	if len(missingUUIDs) > 0 {
		missing, err := bound.ops.entities.GetByUUIDs(ctx, missingUUIDs)
		if err != nil {
			return nil, nil, nil, err
		}
		for _, node := range missing {
			uuidEntityMap[node.UUID] = node
		}
	}

	matchingPerEdge := make([][]string, len(edges))
	for i, edge := range edges {
		matchingPerEdge[i] = g.edgeTypesForEndpoints(edge, uuidEntityMap)
	}
	edges = g.enforceEdgeTypeSignatures(edges, matchingPerEdge)

	// Same-direction and same-type reverse-direction duplicates collapse
	// before any embedding or search work.
	seen := make(map[[3]string][]int, len(edges))
	deduplicated := make([]models.EntityEdge, 0, len(edges))
	for _, edge := range edges {
		key := [3]string{edge.SourceNodeUUID, edge.TargetNodeUUID, normalizeNameExact(edge.Fact)}
		reverse := [3]string{edge.TargetNodeUUID, edge.SourceNodeUUID, normalizeNameExact(edge.Fact)}
		duplicate := -1
		for _, prior := range slices.Concat(seen[key], seen[reverse]) {
			stored := deduplicated[prior]
			if (stored.SourceNodeUUID == edge.SourceNodeUUID || stored.Name == edge.Name) && temporalReuseCompatible(edge, stored) {
				duplicate = prior
				break
			}
		}
		if duplicate >= 0 {
			for _, uuid := range edge.Episodes {
				if !slices.Contains(deduplicated[duplicate].Episodes, uuid) {
					deduplicated[duplicate].Episodes = append(deduplicated[duplicate].Episodes, uuid)
				}
			}
			continue
		}
		seen[key] = append(seen[key], len(deduplicated))
		deduplicated = append(deduplicated, edge)
	}
	edges = deduplicated

	if err := g.embedEdgeFacts(ctx, op, edges); err != nil {
		return nil, nil, nil, err
	}

	// Per edge: the endpoint-pair-filtered search finds duplicates, the
	// unfiltered search finds invalidation candidates. The extracted fact
	// embedding doubles as the query vector.
	relatedResults, err := fanout.RunBounded(ctx, g.maxCoroutines, len(edges), func(ctx context.Context, i int) ([]models.EntityEdge, error) {
		filter := pairSearchFilter(edges[i])
		candidates, err := search.Run(ctx, searcher, search.EdgeHybridRRF, search.Query{
			Text:      edges[i].Fact,
			Embedding: edges[i].FactEmbedding,
		}, &filter)
		if err != nil {
			return nil, err
		}
		// Diagnostic window dump: hydration below keeps only the stored
		// edges, so the fused scores are observable only here.
		g.logger.WithString("op", op).
			WithString("edge_uuid", edges[i].UUID).
			WithString("search", "pair").
			WithInt("window_size", len(candidates)).
			WithAny("window", candidates).
			Debug("edge resolution candidate window after fusion and limit")
		return g.hydrateEdgeCandidates(ctx, bound.ops, candidates)
	})
	if err != nil {
		return nil, nil, nil, err
	}
	invalidationResults, err := fanout.RunBounded(ctx, g.maxCoroutines, len(edges), func(ctx context.Context, i int) ([]models.EntityEdge, error) {
		candidates, err := search.Run(ctx, searcher, search.EdgeHybridRRF, search.Query{
			Text:      edges[i].Fact,
			Embedding: edges[i].FactEmbedding,
		}, nil)
		if err != nil {
			return nil, err
		}
		g.logger.WithString("op", op).
			WithString("edge_uuid", edges[i].UUID).
			WithString("search", "invalidation").
			WithInt("window_size", len(candidates)).
			WithAny("window", candidates).
			Debug("edge resolution candidate window after fusion and limit")
		return g.hydrateEdgeCandidates(ctx, bound.ops, candidates)
	})
	if err != nil {
		return nil, nil, nil, err
	}

	relatedLists := make([][]models.EntityEdge, len(edges))
	for i, edge := range edges {
		relatedLists[i] = samePairEdges(edge, relatedResults[i])
	}
	invalidationLists := make([][]models.EntityEdge, len(edges))
	for i, related := range relatedLists {
		relatedUUIDs := make(map[string]struct{}, len(related))
		for _, candidate := range related {
			relatedUUIDs[candidate.UUID] = struct{}{}
		}
		for _, candidate := range invalidationResults[i] {
			if _, isRelated := relatedUUIDs[candidate.UUID]; isRelated {
				continue
			}
			invalidationLists[i] = append(invalidationLists[i], candidate)
		}
	}
	for i, edge := range edges {
		relatedLists[i], invalidationLists[i], err = g.supplementEdgeCandidates(ctx, bound, edge, relatedLists[i], invalidationLists[i])
		if err != nil {
			return nil, nil, nil, err
		}
	}

	dedupeResults, err := fanout.RunBounded(ctx, g.maxCoroutines, len(edges), func(ctx context.Context, i int) (edgeDedupeOutcome, error) {
		return g.dedupeDatedEdge(ctx, episode, edges[i], relatedLists[i], invalidationLists[i])
	})
	if err != nil {
		return nil, nil, nil, err
	}

	resolved = make([]models.EntityEdge, 0, len(edges))
	for i, edge := range edges {
		outcome := dedupeResults[i]
		resolvedEdge := outcome.resolved
		if !outcome.earlyReturn {
			priorInvalidAt := resolvedEdge.InvalidAt
			priorExpiredAt := resolvedEdge.ExpiredAt
			var outcomeInvalidated []models.EntityEdge
			resolvedEdge, outcomeInvalidated = applyTemporalInvalidation(resolvedEdge, outcome.candidates, g.clock.Now().UTC())
			invalidated = append(invalidated, outcomeInvalidated...)
			invalidatedUUIDs := make([]string, 0, len(outcomeInvalidated))
			for _, candidate := range outcomeInvalidated {
				invalidatedUUIDs = append(invalidatedUUIDs, candidate.UUID)
			}
			// Every invalidated candidate ends at the resolved edge's
			// validity start, so resolved_valid_at doubles as their boundary.
			g.logger.WithString("op", op).
				WithString("edge_uuid", edge.UUID).
				WithString("resolved_uuid", resolvedEdge.UUID).
				WithString("resolved_valid_at", formatOptionalTime(resolvedEdge.ValidAt)).
				WithInt("candidate_count", len(outcome.candidates)).
				WithBool("incoming_closed", priorInvalidAt == nil && resolvedEdge.InvalidAt != nil).
				WithString("invalid_at", formatOptionalTime(resolvedEdge.InvalidAt)).
				WithString("expired_at", formatOptionalTime(resolvedEdge.ExpiredAt)).
				WithBool("already_dated_expired", priorInvalidAt != nil && priorExpiredAt == nil && resolvedEdge.ExpiredAt != nil).
				WithAny("invalidated_uuids", invalidatedUUIDs).
				Info("temporal invalidation outcome")
		}
		resolved = append(resolved, resolvedEdge)
		if resolvedEdge.UUID == edge.UUID {
			newEdges = append(newEdges, resolvedEdge)
		}
	}

	// The resolved and invalidated sets are re-embedded as one bounded pair
	// of batch calls. Store loads carry no fact embeddings, so this is also
	// where loaded edges regain theirs before the batch write validates
	// them.
	if _, err := fanout.RunBounded(ctx, g.maxCoroutines, 2, func(ctx context.Context, i int) ([]models.EntityEdge, error) {
		set := resolved
		if i == 1 {
			set = invalidated
		}
		return set, g.embedEdgeFacts(ctx, op, set)
	}); err != nil {
		return nil, nil, nil, err
	}
	return resolved, invalidated, newEdges, nil
}

// pairSearchFilter restricts an edge search to the extracted edge's two
// endpoints, covering both orientations in one query.
func pairSearchFilter(edge models.EntityEdge) search.EdgeSearchFilter {
	return search.EdgeSearchFilter{
		EdgeSourceNodeUUIDs: []string{edge.SourceNodeUUID, edge.TargetNodeUUID},
		EdgeTargetNodeUUIDs: []string{edge.SourceNodeUUID, edge.TargetNodeUUID},
	}
}

// samePairEdges keeps only edges between the extracted edge's endpoints in
// either orientation, dropping the self-loops the endpoint filter admits.
func samePairEdges(extracted models.EntityEdge, candidates []models.EntityEdge) []models.EntityEdge {
	var out []models.EntityEdge
	for _, candidate := range candidates {
		forward := candidate.SourceNodeUUID == extracted.SourceNodeUUID && candidate.TargetNodeUUID == extracted.TargetNodeUUID
		reverse := candidate.SourceNodeUUID == extracted.TargetNodeUUID && candidate.TargetNodeUUID == extracted.SourceNodeUUID
		if forward || reverse {
			out = append(out, candidate)
		}
	}
	return out
}

// hydrateEdgeCandidates loads the full entity edges behind candidate UUIDs.
func (g *GraphMemory) hydrateEdgeCandidates(ctx context.Context, ops scopedStorage, candidates []search.Candidate) ([]models.EntityEdge, error) {
	if len(candidates) == 0 {
		return nil, nil
	}
	uuids := make([]string, len(candidates))
	for i, candidate := range candidates {
		uuids[i] = candidate.UUID
	}
	return ops.edges.GetEntityEdgeByUUIDs(ctx, uuids)
}

// embedEdgeFacts embeds the facts of every edge carrying one, in place, as
// a single batch. Each fact receives the same newline flattening as the
// single-create path, so both paths produce identical embedder inputs for
// identical fact text.
func (g *GraphMemory) embedEdgeFacts(ctx context.Context, op string, edges []models.EntityEdge) error {
	indices := make([]int, 0, len(edges))
	facts := make([]string, 0, len(edges))
	for i, edge := range edges {
		if edge.Fact == "" {
			continue
		}
		indices = append(indices, i)
		facts = append(facts, embedder.PrepareSingle(edge.Fact))
	}
	if len(facts) == 0 {
		return nil
	}
	vectors, err := g.emb.EmbedBatch(ctx, facts)
	if err != nil {
		return classifyEmbedError(op, err)
	}
	if len(vectors) != len(facts) {
		return grapherr.NewValidationError(op, fmt.Sprintf(
			"the embedder returned %d vectors for %d edge facts; every batch input must produce exactly one vector",
			len(vectors), len(facts)))
	}
	for j, i := range indices {
		edges[i].FactEmbedding = vectors[j]
	}
	return nil
}

// edgeDedupeOutcome carries one edge's dedupe result: the resolved edge,
// the invalidation candidates, and whether the edge took an early return
// before the LLM dedupe call (nothing to compare against, or a verbatim
// fact reuse), which skips contradiction entirely. A completed dedupe
// whose response selected no contradictions still runs temporal
// processing: its candidate list is empty, not an early return, mirroring
// upstream's None-versus-empty distinction.
type edgeDedupeOutcome struct {
	resolved    models.EntityEdge
	candidates  []models.EntityEdge
	earlyReturn bool
}

// edgeLogRef projects an edge onto the fields the resolution diagnostics
// carry: identity, fact text and the validity start. Embeddings and the
// rest of the stored payload stay out of the log.
type edgeLogRef struct {
	UUID    string `json:"uuid"`
	Fact    string `json:"fact"`
	ValidAt string `json:"valid_at"`
}

func edgeLogRefs(edges []models.EntityEdge) []edgeLogRef {
	refs := make([]edgeLogRef, 0, len(edges))
	for _, edge := range edges {
		refs = append(refs, edgeLogRef{
			UUID:    edge.UUID,
			Fact:    edge.Fact,
			ValidAt: formatOptionalTime(edge.ValidAt),
		})
	}
	return refs
}

// formatOptionalTime renders an optional temporal bound for log fields;
// an absent bound reads as the empty string.
func formatOptionalTime(t *time.Time) string {
	if t == nil {
		return ""
	}
	return utils.FormatPythonISO(*t)
}

// dedupeExtractedEdge resolves one extracted edge against its related and
// invalidation candidate sets: verbatim fact reuse, the LLM dedupe call,
// custom attribute extraction for relations carrying a field set, and
// timestamp extraction for edges new to the graph.
func (g *GraphMemory) dedupeExtractedEdge(ctx context.Context, episode models.EpisodicNode, extracted models.EntityEdge, related, existing []models.EntityEdge) (edgeDedupeOutcome, error) {
	if err := g.extractEdgeTimestamps(ctx, &extracted, episode); err != nil {
		return edgeDedupeOutcome{}, err
	}
	return g.dedupeDatedEdge(ctx, episode, extracted, related, existing)
}

func edgeFactRef(edge models.EntityEdge) prompts.FactRef {
	return prompts.FactRef{
		UUID:           edge.UUID,
		Fact:           edge.Fact,
		RelationType:   edge.Name,
		SourceNodeUUID: edge.SourceNodeUUID,
		TargetNodeUUID: edge.TargetNodeUUID,
		ValidAt:        edge.ValidAt,
		InvalidAt:      edge.InvalidAt,
	}
}

func (g *GraphMemory) dedupeDatedEdge(ctx context.Context, episode models.EpisodicNode, extracted models.EntityEdge, related, existing []models.EntityEdge) (edgeDedupeOutcome, error) {
	const op = "dedupe-edge"

	appendProvenance := func(resolved *models.EntityEdge) {
		for _, uuid := range slices.Concat(extracted.Episodes, []string{episode.UUID}) {
			if !slices.Contains(resolved.Episodes, uuid) {
				resolved.Episodes = append(resolved.Episodes, uuid)
			}
		}
	}

	// Nothing to compare against: no duplicate, nothing to contradict,
	// but custom attributes and timestamps still get extracted for the new
	// edge (no field set leaves the edge's attributes untouched here).
	if len(related) == 0 && len(existing) == 0 {
		if fs, ok := g.edgeFieldSet(extracted.Name); ok {
			if err := g.extractEdgeAttributes(ctx, &extracted, fs, episode); err != nil {
				return edgeDedupeOutcome{}, err
			}
		}
		g.logger.WithString("op", op).
			WithString("edge_uuid", extracted.UUID).
			WithString("early_return", "no-candidates").
			Info("edge dedupe skipped the LLM call")
		return edgeDedupeOutcome{resolved: extracted, earlyReturn: true}, nil
	}

	// Fast path: the fact text and endpoints already exist verbatim.
	normalizedFact := normalizeNameExact(extracted.Fact)
	for _, edge := range related {
		if edge.SourceNodeUUID == extracted.SourceNodeUUID &&
			edge.TargetNodeUUID == extracted.TargetNodeUUID &&
			normalizeNameExact(edge.Fact) == normalizedFact && temporalReuseCompatible(extracted, edge) {
			resolved := edge
			appendProvenance(&resolved)
			g.logger.WithString("op", op).
				WithString("edge_uuid", extracted.UUID).
				WithString("early_return", "verbatim-reuse").
				WithString("resolved_uuid", resolved.UUID).
				Info("edge dedupe skipped the LLM call")
			return edgeDedupeOutcome{resolved: resolved, earlyReturn: true}, nil
		}
	}

	relatedRefs := make([]prompts.FactRef, len(related))
	for i, edge := range related {
		relatedRefs[i] = edgeFactRef(edge)
	}
	invalidationRefs := make([]prompts.FactRef, len(existing))
	for i, edge := range existing {
		invalidationRefs[i] = edgeFactRef(edge)
	}
	g.logger.WithString("op", op).
		WithString("edge_uuid", extracted.UUID).
		WithString("fact", extracted.Fact).
		WithString("valid_at", formatOptionalTime(extracted.ValidAt)).
		WithAny("related", edgeLogRefs(related)).
		WithAny("invalidation_candidates", edgeLogRefs(existing)).
		Debug("edge dedupe LLM input candidates")
	system, user, err := prompts.RenderResolveEdge(prompts.ResolveEdgeInput{
		ExistingEdges:              relatedRefs,
		EdgeInvalidationCandidates: invalidationRefs,
		NewEdge:                    edgeFactRef(extracted),
	})
	if err != nil {
		return edgeDedupeOutcome{}, grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierSmall, system, user, prompts.EdgeDuplicateSchema())
	if err != nil {
		return edgeDedupeOutcome{}, err
	}
	parsed, err := prompts.ParseDedupeEdges(raw, g.logger)
	if err != nil {
		return edgeDedupeOutcome{}, err
	}

	var invalidDuplicates []int64
	for _, id := range parsed.DuplicateFacts {
		if id < 0 || int(id) >= len(related) {
			invalidDuplicates = append(invalidDuplicates, id)
		}
	}
	if len(invalidDuplicates) > 0 {
		validRange := fmt.Sprintf("0-%d", len(related)-1)
		g.logger.WithString("op", op).
			WithAny("invalid_ids", invalidDuplicates).
			WithString("valid_range", validRange).
			Warn("edge dedupe response carried duplicate_facts outside the existing-fact range; those ids are ignored")
	}

	resolved := extracted
	duplicateFound := false
	for _, id := range parsed.DuplicateFacts {
		if id >= 0 && int(id) < len(related) && temporalReuseCompatible(extracted, related[id]) {
			resolved = related[id]
			duplicateFound = true
			break
		}
	}
	if duplicateFound {
		appendProvenance(&resolved)
	}

	var invalidationCandidates []models.EntityEdge
	maxValidIdx := int64(len(related) + len(existing) - 1)
	var invalidContradictions []int64
	for _, id := range parsed.ContradictedFacts {
		if id < 0 || id > maxValidIdx {
			invalidContradictions = append(invalidContradictions, id)
		}
	}
	if len(invalidContradictions) > 0 {
		validRange := fmt.Sprintf("0-%d", maxValidIdx)
		g.logger.WithString("op", op).
			WithAny("invalid_ids", invalidContradictions).
			WithString("valid_range", validRange).
			Warn("edge dedupe response carried contradicted_facts outside the valid range; those ids are ignored")
	}
	for _, id := range parsed.ContradictedFacts {
		switch {
		case id >= 0 && int(id) < len(related):
			invalidationCandidates = append(invalidationCandidates, related[id])
		case id >= int64(len(related)) && id <= maxValidIdx:
			invalidationCandidates = append(invalidationCandidates, existing[id-int64(len(related))])
		}
	}
	// The response ids index related first, then existing; the logged
	// invalidation_candidates are the filtered subset the ids resolved to.
	g.logger.WithString("op", op).
		WithString("edge_uuid", extracted.UUID).
		WithInt("related_count", len(related)).
		WithAny("duplicate_fact_ids", parsed.DuplicateFacts).
		WithAny("contradicted_fact_ids", parsed.ContradictedFacts).
		WithBool("duplicate_found", duplicateFound).
		WithString("resolved_uuid", resolved.UUID).
		WithAny("invalidation_candidates", edgeLogRefs(invalidationCandidates)).
		Info("edge dedupe LLM verdict")

	// Structured attributes fire between dedupe and dating when the
	// resolved relation carries a field set; without one, the candidate
	// list is always supplied on this path, so attributes carried over
	// from a stored edge under a prior schema are cleared, mirroring
	// upstream's no-model branch.
	if fs, ok := g.edgeFieldSet(resolved.Name); ok {
		if err := g.extractEdgeAttributes(ctx, &resolved, fs, episode); err != nil {
			return edgeDedupeOutcome{}, err
		}
	} else {
		resolved.Attributes = models.Attributes{}
	}

	return edgeDedupeOutcome{resolved: resolved, candidates: invalidationCandidates}, nil
}

// edgeFieldSet returns the custom field set of an edge relation. A declared
// set without fields reads as absent, matching upstream's zero-field model
// check.
func (g *GraphMemory) edgeFieldSet(relation string) (models.FieldSet, bool) {
	fs, ok := g.customEdgeTypes[relation]
	if !ok || len(fs.Fields) == 0 {
		return models.FieldSet{}, false
	}
	return fs, true
}

// extractEdgeAttributes maintains one edge's custom attributes at the pinned
// upstream stage between dedupe and dating: the fact-attribute prompt over
// the edge's own fact and stored attributes runs on the small tier, and the
// response applies in replace mode (fields the response omitted are cleared;
// only cap-dropped values are restored from the prior set). A required field
// arriving absent fails here, like the node path.
func (g *GraphMemory) extractEdgeAttributes(ctx context.Context, edge *models.EntityEdge, fs models.FieldSet, episode models.EpisodicNode) error {
	const op = "extract-edge-attributes"
	system, user, err := prompts.RenderEdgeAttributes(prompts.EdgeAttributesInput{
		Fact:               edge.Fact,
		ReferenceTime:      utils.FormatPythonISO(episode.ValidAt),
		ExistingAttributes: attributesObject(edge.Attributes),
	})
	if err != nil {
		return grapherr.QueryError(op, err)
	}
	system = prompts.AppendAttributePreamble(system, true)
	raw, err := g.generate(ctx, op, llm.TierSmall, system, user, prompts.FieldSetSchema(fs, g.edgeTypes[fs.Type]))
	if err != nil {
		return err
	}
	merged, err := prompts.ParseExtractAttributes(raw, fs, true, edge.Attributes, g.logger)
	if err != nil {
		return err
	}
	if err := fs.Validate(merged); err != nil {
		return grapherr.NewValidationError(op, fmt.Sprintf(
			"edge %s (uuid %s) failed attribute validation: %s",
			edge.Name, edge.UUID, err.Error()))
	}
	edge.Attributes = merged
	return nil
}

// extractEdgeTimestamps fills an edge's missing temporal bounds through the
// lightweight timestamp prompt. Edges that already carry bounds (the
// separate-extraction path supplied them) or have no reference time skip
// the call. A failed call or an unparseable response only warns and skips:
// a missing date never fails the whole add, the edge simply stays
// undated.
func (g *GraphMemory) extractEdgeTimestamps(ctx context.Context, edge *models.EntityEdge, episode models.EpisodicNode) error {
	const op = "extract-edge-timestamps"
	if edge.ValidAt != nil || edge.InvalidAt != nil {
		return nil
	}
	var reference time.Time
	if edge.ReferenceTime != nil {
		reference = *edge.ReferenceTime
	} else if !episode.ValidAt.IsZero() {
		reference = episode.ValidAt
	}
	if reference.IsZero() {
		return nil
	}
	system, user, err := prompts.RenderEdgeTimestamps(prompts.EdgeTimestampsInput{
		Fact:          edge.Fact,
		ReferenceTime: utils.FormatPythonISO(reference),
	})
	if err != nil {
		return grapherr.QueryError(op, err)
	}
	raw, err := g.generate(ctx, op, llm.TierSmall, system, user, prompts.EdgeTimestampsSchema())
	if err != nil {
		g.logger.WithString("op", op).
			WithString("edge_uuid", edge.UUID).
			WithError(err).
			Warn("timestamp extraction call failed; the edge is kept without temporal bounds and the add continues")
		return nil //nolint:nilerr // failed call is logged and the edge stays undated
	}
	parsed, err := prompts.ParseEdgeTimestamps(raw, g.logger)
	if err != nil {
		g.logger.WithString("op", op).
			WithString("edge_uuid", edge.UUID).
			WithError(err).
			Warn("timestamp extraction response did not parse; the edge is kept without temporal bounds and the add continues")
		return nil //nolint:nilerr // unparseable response is logged and the edge stays undated
	}
	applyExtractedTimestamps(edge, parsed.ValidAt, parsed.InvalidAt, reference, g.logger)
	return nil
}

// applyTemporalInvalidation expires the resolved edge and every candidate
// it contradicts, returning the resolved edge with its own
// invalid_at/expired_at stamps applied alongside the invalidated
// candidates. All comparisons are on dates, so the caller must have dated
// the edge first.
func applyTemporalInvalidation(resolved models.EntityEdge, candidates []models.EntityEdge, now time.Time) (models.EntityEdge, []models.EntityEdge) {
	if resolved.InvalidAt != nil && resolved.ExpiredAt == nil {
		resolved.ExpiredAt = &now
	}
	if resolved.ExpiredAt == nil {
		ordered := slices.Clone(candidates)
		slices.SortStableFunc(ordered, func(a, b models.EntityEdge) int {
			return compareOptionalTimes(a.ValidAt, b.ValidAt)
		})
		for _, candidate := range ordered {
			if candidate.ValidAt != nil && resolved.ValidAt != nil && candidate.ValidAt.After(*resolved.ValidAt) {
				resolved.InvalidAt = candidate.ValidAt
				resolved.ExpiredAt = &now
				break
			}
		}
	}
	return resolved, resolveEdgeContradictions(resolved, candidates, now)
}

// compareOptionalTimes orders nil-last, mirroring the pinned
// (valid_at is None, valid_at) sort key.
func compareOptionalTimes(a, b *time.Time) int {
	if a == nil && b == nil {
		return 0
	}
	if a == nil {
		return 1
	}
	if b == nil {
		return -1
	}
	return a.Compare(*b)
}

// resolveEdgeContradictions expires every candidate the resolved edge
// supersedes: a candidate still valid when the new edge becomes valid and
// starting strictly earlier ends at the new edge's start.
func resolveEdgeContradictions(resolved models.EntityEdge, candidates []models.EntityEdge, now time.Time) []models.EntityEdge {
	if len(candidates) == 0 {
		return nil
	}
	var invalidated []models.EntityEdge
	for _, candidate := range candidates {
		if candidate.InvalidAt != nil && resolved.ValidAt != nil && !candidate.InvalidAt.After(*resolved.ValidAt) {
			continue
		}
		if candidate.ValidAt != nil && resolved.InvalidAt != nil && !resolved.InvalidAt.After(*candidate.ValidAt) {
			continue
		}
		if candidate.ValidAt != nil && resolved.ValidAt != nil && candidate.ValidAt.Before(*resolved.ValidAt) {
			candidate.InvalidAt = resolved.ValidAt
			if candidate.ExpiredAt == nil {
				candidate.ExpiredAt = &now
			}
			invalidated = append(invalidated, candidate)
		}
	}
	return invalidated
}
