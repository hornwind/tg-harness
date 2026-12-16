package driver

import (
	"context"
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

const (
	opEntityEdgeSave     = "entity-edge-save"
	opEntityEdgeGet      = "entity-edge-get"
	opMentionsSave       = "mentions-save"
	opMentionsGet        = "mentions-get"
	opMembershipSave     = "membership-save"
	opHasEpisodeSave     = "has-episode-save"
	opNextEpisodeSave    = "next-episode-save"
	opEpisodeGetOrUpdate = "episode-get-or-update"
	kindEntityEdge       = "entity edge"
	kindMentionsEdge     = "mentions edge"
	kindMembershipEdge   = "membership edge"
	kindHasEpisodeEdge   = "has-episode edge"
	kindNextEpisodeEdge  = "next-episode edge"
)

// Edges returns the edge repository bound to this view's graph key. It owns
// every relationship kind: entity facts (RELATES_TO), episode mentions
// (MENTIONS), community membership (HAS_MEMBER) and the saga chain edges
// (HAS_EPISODE, NEXT_EPISODE).
func (v *GraphView) Edges() *EdgeRepo {
	return &EdgeRepo{view: v, exec: clientExecutor{root: v.root}}
}

// qEntityEdgeSave persists a homogeneous entity edge batch through one
// UNWIND. SET r = edge writes the flattened row, then the embedding is
// re-wrapped in vecf32 for vector-index visibility.
const qEntityEdgeSave = `
UNWIND $entity_edges AS edge
MATCH (source:Entity {uuid: edge.source_node_uuid})
MATCH (target:Entity {uuid: edge.target_node_uuid})
MERGE (source)-[r:RELATES_TO {uuid: edge.uuid}]->(target)
SET r = edge
SET r.fact_embedding = vecf32(edge.fact_embedding)
WITH r, edge
RETURN edge.uuid AS uuid`

const qEntityEdgeSaveShared = `
UNWIND $entity_edges AS edge
MATCH (source:Entity {uuid: edge.source_node_uuid, group_id: edge.group_id})
MATCH (target:Entity {uuid: edge.target_node_uuid, group_id: edge.group_id})
MERGE (source)-[r:RELATES_TO {uuid: edge.uuid, group_id: edge.group_id}]->(target)
SET r = edge
SET r.fact_embedding = vecf32(edge.fact_embedding)
WITH r, edge
RETURN edge.uuid AS uuid`

// qEntityEdgeReturn is the entity edge read projection. Direction comes
// from the relationship itself (startNode/endNode), so the stored direction
// is returned regardless of how the MATCH was written.
const qEntityEdgeReturn = `
e.uuid AS uuid,
startNode(e).uuid AS source_node_uuid,
endNode(e).uuid AS target_node_uuid,
e.group_id AS group_id,
e.created_at AS created_at,
e.name AS name,
e.fact AS fact,
e.episodes AS episodes,
e.expired_at AS expired_at,
e.valid_at AS valid_at,
e.invalid_at AS invalid_at,
e.reference_time AS reference_time,
properties(e) AS attributes`

const (
	qEntityEdgeByUUID  = `MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid}]->(m:Entity)`
	qEntityEdgeByUUIDs = `MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE e.uuid IN $uuids`
	qEntityEdgeByGroup = `MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE e.group_id IN $group_ids`
)

const (
	qEntityEdgeByUUIDShared  = `MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid, group_id: $group_id}]->(m:Entity)`
	qEntityEdgeByUUIDsShared = `MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE e.uuid IN $uuids AND e.group_id = $group_id`
)

// qMentionsSave persists the episode-to-entity MENTIONS batch through one
// UNWIND with episode attribution (the source node is the episode).
const qMentionsSave = `
UNWIND $episodic_edges AS edge
MATCH (episode:Episodic {uuid: edge.source_node_uuid})
MATCH (node:Entity {uuid: edge.target_node_uuid})
MERGE (episode)-[e:MENTIONS {uuid: edge.uuid}]->(node)
SET
    e.group_id = edge.group_id,
    e.created_at = edge.created_at
RETURN e.uuid AS uuid`

const qMentionsSaveShared = `
UNWIND $episodic_edges AS edge
MATCH (episode:Episodic {uuid: edge.source_node_uuid, group_id: edge.group_id})
MATCH (node:Entity {uuid: edge.target_node_uuid, group_id: edge.group_id})
MERGE (episode)-[e:MENTIONS {uuid: edge.uuid, group_id: edge.group_id}]->(node)
SET
    e.group_id = edge.group_id,
    e.created_at = edge.created_at
RETURN e.uuid AS uuid`

const qMentionsReturn = `
e.uuid AS uuid,
e.group_id AS group_id,
n.uuid AS source_node_uuid,
m.uuid AS target_node_uuid,
e.created_at AS created_at`

const (
	qMentionsByUUID  = `MATCH (n:Episodic)-[e:MENTIONS {uuid: $uuid}]->(m:Entity)`
	qMentionsByUUIDs = `MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
WHERE e.uuid IN $uuids`
	qMentionsByGroup = `MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
WHERE e.group_id IN $group_ids`
)

const (
	qMentionsByUUIDShared  = `MATCH (n:Episodic)-[e:MENTIONS {uuid: $uuid, group_id: $group_id}]->(m:Entity)`
	qMentionsByUUIDsShared = `MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
WHERE e.uuid IN $uuids AND e.group_id = $group_id`
)

const qMembershipSave = `
MATCH (community:Community {uuid: $community_uuid})
MATCH (node {uuid: $entity_uuid})
MERGE (community)-[e:HAS_MEMBER {uuid: $uuid}]->(node)
SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}
RETURN e.uuid AS uuid`

const qMembershipSaveShared = `
MATCH (community:Community {uuid: $community_uuid, group_id: $group_id})
MATCH (node {uuid: $entity_uuid, group_id: $group_id})
MERGE (community)-[e:HAS_MEMBER {uuid: $uuid, group_id: $group_id}]->(node)
SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}
RETURN e.uuid AS uuid`

const qHasEpisodeSave = `
MATCH (saga:Saga {uuid: $saga_uuid})
MATCH (episode:Episodic {uuid: $episode_uuid})
MERGE (saga)-[e:HAS_EPISODE {uuid: $uuid}]->(episode)
SET
    e.group_id = $group_id,
    e.created_at = $created_at
RETURN e.uuid AS uuid`

const qHasEpisodeSaveShared = `
MATCH (saga:Saga {uuid: $saga_uuid, group_id: $group_id})
MATCH (episode:Episodic {uuid: $episode_uuid, group_id: $group_id})
MERGE (saga)-[e:HAS_EPISODE {uuid: $uuid, group_id: $group_id}]->(episode)
SET
    e.group_id = $group_id,
    e.created_at = $created_at
RETURN e.uuid AS uuid`

const qNextEpisodeSave = `
MATCH (source_episode:Episodic {uuid: $source_episode_uuid})
MATCH (target_episode:Episodic {uuid: $target_episode_uuid})
MERGE (source_episode)-[e:NEXT_EPISODE {uuid: $uuid}]->(target_episode)
SET
    e.group_id = $group_id,
    e.created_at = $created_at
RETURN e.uuid AS uuid`

const qNextEpisodeSaveShared = `
MATCH (source_episode:Episodic {uuid: $source_episode_uuid, group_id: $group_id})
MATCH (target_episode:Episodic {uuid: $target_episode_uuid, group_id: $group_id})
MERGE (source_episode)-[e:NEXT_EPISODE {uuid: $uuid, group_id: $group_id}]->(target_episode)
SET
    e.group_id = $group_id,
    e.created_at = $created_at
RETURN e.uuid AS uuid`

// EdgeRepo persists every relationship kind of one graph key.
//
// Two rules hold on every entity edge write path. reference_time is always
// persisted: the row carries the key with the ISO string when the edge has
// a reference timestamp and with null (property removal) when it does not,
// instead of omitting the property. Attribute persistence merges
// additively with the stored set exactly like entity nodes: base fields are
// written from the incoming edge, new attribute keys are added, repeated
// scalars take the incoming value, same-type scalar arrays are unioned,
// explicit nil removes a stored property, and an attribute named like a
// base field is never persisted.
//
// No concurrency guard exists for two savers racing on the same UUID: the
// store's last write wins, matching the pinned behavior.
type EdgeRepo struct {
	view *GraphView
	exec statementExecutor
}

// SaveEntityEdgeBatch prevalidates the whole batch (identifiers, attribute
// shapes, vector dimensions), merges each edge's attributes additively with
// the stored set, and writes the batch as one UNWIND statement. Edges
// repeating a UUID merge in submission order: each row prepares against the
// merged state the earlier same-UUID row staged, so the batch ends in the
// state sequential saves would produce (duplicate UUIDs stay valid; the
// later row's SET r = edge full replace inside the UNWIND loses nothing the
// earlier row added). Zero statements are dispatched when validation fails;
// a database failure after the single statement dispatch cannot be rolled
// back. An empty batch is a no-op.
func (r *EdgeRepo) SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error {
	preflight := grapherr.MarkKnownNoMutation
	if err := prevalidateEntityEdges(edges, r.view.root.cfg.VectorDimension); err != nil {
		return preflight(err)
	}
	for _, edge := range edges {
		if err := r.view.validateRowGroupID(opEntityEdgeSave, kindEntityEdge, edge.GroupID); err != nil {
			return preflight(err)
		}
	}
	if len(edges) == 0 {
		return nil
	}
	// staged holds each edge identity's merged attributes as the batch has
	// prepared it so far, so a repeated identity merges against the earlier
	// row's result instead of re-reading the same pre-batch state. The group
	// partition is part of the identity.
	type edgeIdentity struct {
		groupID string
		uuid    string
	}
	staged := make(map[edgeIdentity]models.Attributes, len(edges))
	rows := make([]any, 0, len(edges))
	for _, edge := range edges {
		key := edgeIdentity{groupID: edge.GroupID, uuid: edge.UUID}
		prior, seen := staged[key]
		if !seen {
			// A missing stored edge yields the zero value: the merge then
			// starts from an empty attribute set.
			existing, _, err := r.findEntityEdgeByUUID(ctx, edge.UUID)
			if err != nil {
				return preflight(err)
			}
			prior = existing.Attributes
		}
		row, merged, err := r.entityEdgeRow(edge, prior)
		if err != nil {
			return preflight(err)
		}
		staged[key] = merged
		rows = append(rows, row)
	}
	params, err := clientParams(map[string]any{"entity_edges": rows})
	if err != nil {
		return preflight(err)
	}
	query := qEntityEdgeSave
	if r.view.sharedKey() {
		query = qEntityEdgeSaveShared
	}
	_, err = execStatement(ctx, r.view, r.exec, opEntityEdgeSave, query, params)
	return err
}

// entityEdgeRow builds one edge's persisted row: base fields from the
// incoming edge, custom attributes additively merged with prior (the stored
// set, or the staged set of an earlier row with the same UUID inside one
// batch), and reference_time always present (ISO string or null). The
// merged set returns with the row for the batch loop to stage.
func (r *EdgeRepo) entityEdgeRow(edge models.EntityEdge, prior models.Attributes) (map[string]any, models.Attributes, error) {
	merged, err := mergeAdditive(prior, edge.Attributes, edgeBaseKeys, kindEntityEdge)
	if err != nil {
		return nil, nil, err
	}
	encoded, err := EncodeProperties(merged)
	if err != nil {
		return nil, nil, err
	}
	row := map[string]any{
		"uuid":             stripNUL(edge.UUID),
		"source_node_uuid": stripNUL(edge.SourceNodeUUID),
		"target_node_uuid": stripNUL(edge.TargetNodeUUID),
		"name":             stripNUL(edge.Name),
		"fact":             stripNUL(edge.Fact),
		"fact_embedding":   edge.FactEmbedding,
		"group_id":         stripNUL(edge.GroupID),
		"episodes":         stringListParam(edge.Episodes),
		"created_at":       utils.FormatPythonISO(edge.CreatedAt),
		"expired_at":       isoOrNull(edge.ExpiredAt),
		"valid_at":         isoOrNull(edge.ValidAt),
		"invalid_at":       isoOrNull(edge.InvalidAt),
		"reference_time":   isoOrNull(edge.ReferenceTime),
	}
	for key, value := range encoded {
		if !slices.Contains(edgeBaseKeys, key) {
			row[key] = value
		}
	}
	return row, merged, nil
}

// SaveMentionsBatch prevalidates the batch and persists MENTIONS edges with
// created_at and episode attribution (source node is the episode) as one
// UNWIND statement. Zero statements are dispatched when validation fails.
// An empty batch is a no-op.
func (r *EdgeRepo) SaveMentionsBatch(ctx context.Context, edges []models.MentionsEdge) error {
	if err := prevalidateBaseEdges(opMentionsSave, kindMentionsEdge, len(edges), func(i int) baseEdge {
		return baseEdge{
			uuid:   edges[i].UUID,
			source: edges[i].SourceNodeUUID,
			target: edges[i].TargetNodeUUID,
		}
	}); err != nil {
		return err
	}
	for _, edge := range edges {
		if err := r.view.validateRowGroupID(opMentionsSave, kindMentionsEdge, edge.GroupID); err != nil {
			return err
		}
	}
	if len(edges) == 0 {
		return nil
	}
	rows := make([]any, len(edges))
	for i, edge := range edges {
		rows[i] = map[string]any{
			"uuid":             stripNUL(edge.UUID),
			"group_id":         stripNUL(edge.GroupID),
			"source_node_uuid": stripNUL(edge.SourceNodeUUID),
			"target_node_uuid": stripNUL(edge.TargetNodeUUID),
			"created_at":       utils.FormatPythonISO(edge.CreatedAt),
		}
	}
	params, err := clientParams(map[string]any{"episodic_edges": rows})
	if err != nil {
		return err
	}
	query := qMentionsSave
	if r.view.sharedKey() {
		query = qMentionsSaveShared
	}
	_, err = execStatement(ctx, r.view, r.exec, opMentionsSave, query, params)
	return err
}

// SaveMembershipBatch prevalidates the batch and persists HAS_MEMBER edges
// from communities to member entities, one statement per edge. An empty
// batch is a no-op.
func (r *EdgeRepo) SaveMembershipBatch(ctx context.Context, edges []models.CommunityMembershipEdge) error {
	if err := prevalidateBaseEdges(opMembershipSave, kindMembershipEdge, len(edges), func(i int) baseEdge {
		return baseEdge{
			uuid:   edges[i].UUID,
			source: edges[i].SourceNodeUUID,
			target: edges[i].TargetNodeUUID,
		}
	}); err != nil {
		return err
	}
	for _, edge := range edges {
		if err := r.view.validateRowGroupID(opMembershipSave, kindMembershipEdge, edge.GroupID); err != nil {
			return err
		}
	}
	for _, edge := range edges {
		params, err := clientParams(map[string]any{
			"community_uuid": stripNUL(edge.SourceNodeUUID),
			"entity_uuid":    stripNUL(edge.TargetNodeUUID),
			"uuid":           stripNUL(edge.UUID),
			"group_id":       stripNUL(edge.GroupID),
			"created_at":     utils.FormatPythonISO(edge.CreatedAt),
		})
		if err != nil {
			return err
		}
		query := qMembershipSave
		if r.view.sharedKey() {
			query = qMembershipSaveShared
		}
		if _, err := execStatement(ctx, r.view, r.exec, opMembershipSave, query, params); err != nil {
			return err
		}
	}
	return nil
}

// SaveHasEpisodeBatch prevalidates the batch and persists HAS_EPISODE edges
// from saga nodes to episode nodes, one statement per edge. An empty batch
// is a no-op.
func (r *EdgeRepo) SaveHasEpisodeBatch(ctx context.Context, edges []models.HasEpisodeEdge) error {
	if err := prevalidateBaseEdges(opHasEpisodeSave, kindHasEpisodeEdge, len(edges), func(i int) baseEdge {
		return baseEdge{
			uuid:   edges[i].UUID,
			source: edges[i].SourceNodeUUID,
			target: edges[i].TargetNodeUUID,
		}
	}); err != nil {
		return err
	}
	for _, edge := range edges {
		if err := r.view.validateRowGroupID(opHasEpisodeSave, kindHasEpisodeEdge, edge.GroupID); err != nil {
			return err
		}
	}
	for _, edge := range edges {
		params, err := clientParams(map[string]any{
			"saga_uuid":    stripNUL(edge.SourceNodeUUID),
			"episode_uuid": stripNUL(edge.TargetNodeUUID),
			"uuid":         stripNUL(edge.UUID),
			"group_id":     stripNUL(edge.GroupID),
			"created_at":   utils.FormatPythonISO(edge.CreatedAt),
		})
		if err != nil {
			return err
		}
		query := qHasEpisodeSave
		if r.view.sharedKey() {
			query = qHasEpisodeSaveShared
		}
		if _, err := execStatement(ctx, r.view, r.exec, opHasEpisodeSave, query, params); err != nil {
			return err
		}
	}
	return nil
}

// SaveNextEpisodeBatch prevalidates the batch and persists NEXT_EPISODE
// edges chaining episodes to their successors, one statement per edge. An
// empty batch is a no-op.
func (r *EdgeRepo) SaveNextEpisodeBatch(ctx context.Context, edges []models.NextEpisodeEdge) error {
	if err := prevalidateBaseEdges(opNextEpisodeSave, kindNextEpisodeEdge, len(edges), func(i int) baseEdge {
		return baseEdge{
			uuid:   edges[i].UUID,
			source: edges[i].SourceNodeUUID,
			target: edges[i].TargetNodeUUID,
		}
	}); err != nil {
		return err
	}
	for _, edge := range edges {
		if err := r.view.validateRowGroupID(opNextEpisodeSave, kindNextEpisodeEdge, edge.GroupID); err != nil {
			return err
		}
	}
	for _, edge := range edges {
		params, err := clientParams(map[string]any{
			"source_episode_uuid": stripNUL(edge.SourceNodeUUID),
			"target_episode_uuid": stripNUL(edge.TargetNodeUUID),
			"uuid":                stripNUL(edge.UUID),
			"group_id":            stripNUL(edge.GroupID),
			"created_at":          utils.FormatPythonISO(edge.CreatedAt),
		})
		if err != nil {
			return err
		}
		query := qNextEpisodeSave
		if r.view.sharedKey() {
			query = qNextEpisodeSaveShared
		}
		if _, err := execStatement(ctx, r.view, r.exec, opNextEpisodeSave, query, params); err != nil {
			return err
		}
	}
	return nil
}

// SaveEpisodeGetOrUpdate implements the episode re-add primitive: when the
// UUID already exists the stored episode's content wins and the caller's
// name, body, source and timestamps are discarded; the returned episode's
// EntityEdges are REPLACED with the caller's list (the new extraction's
// edge UUIDs), never merged with the stored list. When the UUID is new the
// caller's episode is stored as given. Creating the fresh MENTIONS edges
// for a re-add is the caller's responsibility, so replaying the same add
// duplicates MENTIONS edges by design.
func (r *EdgeRepo) SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	if episode.UUID == "" {
		return models.EpisodicNode{}, grapherr.NewValidationError(opEpisodeGetOrUpdate, fmt.Sprintf(
			"cannot get-or-update an %s with an empty UUID; generate a UUID or pass the existing episode's UUID",
			kindEpisodeNode,
		))
	}
	for i, uuid := range episode.EntityEdges {
		if uuid == "" {
			return models.EpisodicNode{}, grapherr.NewValidationError(opEpisodeGetOrUpdate, fmt.Sprintf(
				"entity_edges contains an empty UUID at index %d; pass the new extraction's edge UUIDs or an empty list",
				i,
			))
		}
	}
	if err := r.view.validateRowGroupID(opEpisodeGetOrUpdate, kindEpisodeNode, episode.GroupID); err != nil {
		return models.EpisodicNode{}, err
	}
	episodes := &EpisodicNodeRepo{view: r.view, exec: r.exec}
	stored, found, err := episodes.findByUUID(ctx, episode.UUID)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	effective := episode
	if found {
		// The stored episode wins: only the entity-edge list moves forward.
		stored.EntityEdges = episode.EntityEdges
		effective = stored
	}
	if err := episodes.SaveBatch(ctx, []models.EpisodicNode{effective}); err != nil {
		return models.EpisodicNode{}, err
	}
	return effective, nil
}

// GetEntityEdgeByUUID returns exactly one entity edge; a missing UUID is an
// error carrying recovery guidance.
func (r *EdgeRepo) GetEntityEdgeByUUID(ctx context.Context, uuid string) (models.EntityEdge, error) {
	if uuid == "" {
		return models.EntityEdge{}, emptyUUIDError(opEntityEdgeGet, kindEntityEdge)
	}
	edge, found, err := r.findEntityEdgeByUUID(ctx, uuid)
	if err != nil {
		return models.EntityEdge{}, err
	}
	if !found {
		return models.EntityEdge{}, notFoundError(opEntityEdgeGet, kindEntityEdge, uuid)
	}
	return edge, nil
}

// GetEntityEdgeByUUIDs returns the entity edges for the given UUIDs. The
// UUID list passes through verbatim, duplicates included, and an empty
// result is tolerated.
func (r *EdgeRepo) GetEntityEdgeByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error) {
	if err := requireUUIDs(uuids, kindEntityEdge); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	params := map[string]any{"uuids": uuids}
	query := nodeReadStatement(r.view, params, qEntityEdgeByUUIDs, qEntityEdgeByUUIDsShared, fmt.Sprintf("\nRETURN%s", qEntityEdgeReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opEntityEdgeGet, query, params)
	if err != nil {
		return nil, err
	}
	return entityEdgesFromRows(rows)
}

// GetByGroupIDs reads entity edges across the group IDs' graph keys with
// the shared merge, descending UUID sort and package-side limit. Unlike the
// node variants, an empty merged result is an ERROR: this lookup mirrors
// the pinned edge behavior where reading a group's edges yields nothing
// only when the group is empty, new or deleted.
func (r *EdgeRepo) GetByGroupIDs(ctx context.Context, groupIDs []string, limit int) ([]models.EntityEdge, error) {
	var merged []models.EntityEdge
	collect := func(rows []map[string]any) error {
		edges, err := entityEdgesFromRows(rows)
		if err != nil {
			return err
		}
		merged = append(merged, edges...)
		return nil
	}
	if err := forEachGroupKey(ctx, r.view.root, r.exec, opEntityEdgeGet, groupIDs, limit,
		func(query string) string {
			return fmt.Sprintf("%s\nRETURN%s\nORDER BY e.uuid DESC%s", qEntityEdgeByGroup, qEntityEdgeReturn, query)
		},
		collect); err != nil {
		return nil, err
	}
	if len(merged) == 0 {
		return nil, groupsEmptyError(opEntityEdgeGet, groupIDs)
	}
	sortUUIDsDesc(merged, func(e models.EntityEdge) string { return e.UUID })
	return applyLimit(merged, limit), nil
}

// GetMentionsByUUIDs returns the MENTIONS edges for the given UUIDs. This
// variant RAISES on an empty result, unlike the entity edge variant: the
// pinned behavior treats an absent mentions edge as not-found. An empty
// UUID list raises the same error instead of querying.
func (r *EdgeRepo) GetMentionsByUUIDs(ctx context.Context, uuids []string) ([]models.MentionsEdge, error) {
	if err := requireUUIDs(uuids, kindMentionsEdge); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, groupsEmptyError(opMentionsGet, uuids)
	}
	params := map[string]any{"uuids": uuids}
	query := nodeReadStatement(r.view, params, qMentionsByUUIDs, qMentionsByUUIDsShared, fmt.Sprintf("\nRETURN%s", qMentionsReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opMentionsGet, query, params)
	if err != nil {
		return nil, err
	}
	edges, err := mentionsFromRows(rows)
	if err != nil {
		return nil, err
	}
	if len(edges) == 0 {
		return nil, notFoundError(opMentionsGet, kindMentionsEdge, uuids[0])
	}
	return edges, nil
}

// GetMentionsByGroupIDs reads MENTIONS edges across the group IDs' graph
// keys with the shared merge, descending UUID sort and package-side limit.
// An empty merged result is an ERROR, matching the entity edge group
// variant.
func (r *EdgeRepo) GetMentionsByGroupIDs(ctx context.Context, groupIDs []string, limit int) ([]models.MentionsEdge, error) {
	var merged []models.MentionsEdge
	collect := func(rows []map[string]any) error {
		edges, err := mentionsFromRows(rows)
		if err != nil {
			return err
		}
		merged = append(merged, edges...)
		return nil
	}
	if err := forEachGroupKey(ctx, r.view.root, r.exec, opMentionsGet, groupIDs, limit,
		func(query string) string {
			return fmt.Sprintf("%s\nRETURN%s\nORDER BY e.uuid DESC%s", qMentionsByGroup, qMentionsReturn, query)
		},
		collect); err != nil {
		return nil, err
	}
	if len(merged) == 0 {
		return nil, groupsEmptyError(opMentionsGet, groupIDs)
	}
	sortUUIDsDesc(merged, func(e models.MentionsEdge) string { return e.UUID })
	return applyLimit(merged, limit), nil
}

// findEntityEdgeByUUID is the tolerant lookup backing the additive merge.
func (r *EdgeRepo) findEntityEdgeByUUID(ctx context.Context, uuid string) (models.EntityEdge, bool, error) {
	params := map[string]any{"uuid": uuid}
	query := nodeReadStatement(r.view, params, qEntityEdgeByUUID, qEntityEdgeByUUIDShared, fmt.Sprintf("\nRETURN%s", qEntityEdgeReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opEntityEdgeGet, query, params)
	if err != nil {
		return models.EntityEdge{}, false, err
	}
	edges, err := entityEdgesFromRows(rows)
	if err != nil {
		return models.EntityEdge{}, false, err
	}
	if len(edges) == 0 {
		return models.EntityEdge{}, false, nil
	}
	return edges[0], true, nil
}

// baseEdge is the shared shape of the five-field edge kinds for batch
// prevalidation.
type baseEdge struct {
	uuid   string
	source string
	target string
}

func prevalidateBaseEdges(op, kind string, count int, at func(int) baseEdge) error {
	for i := range count {
		edge := at(i)
		if edge.uuid == "" {
			return batchValidationError(op, i, kind, "the UUID is empty; generate a UUID before saving")
		}
		if edge.source == "" {
			return batchValidationError(op, i, kind, "the source node UUID is empty; set the endpoint the edge starts from")
		}
		if edge.target == "" {
			return batchValidationError(op, i, kind, "the target node UUID is empty; set the endpoint the edge points to")
		}
	}
	return nil
}

// prevalidateEntityEdges validates a complete batch before the first
// statement: identifiers, flat attribute shapes, exact-dimension finite
// fact embeddings, and episode attribution UUIDs.
func prevalidateEntityEdges(edges []models.EntityEdge, dim int) error {
	if err := prevalidateBaseEdges(opEntityEdgeSave, kindEntityEdge, len(edges), func(i int) baseEdge {
		return baseEdge{uuid: edges[i].UUID, source: edges[i].SourceNodeUUID, target: edges[i].TargetNodeUUID}
	}); err != nil {
		return err
	}
	for i, edge := range edges {
		if err := models.ValidateAttributes(edge.Attributes); err != nil {
			return batchValidationError(opEntityEdgeSave, i, kindEntityEdge, err.Error())
		}
		if err := embedder.CheckStored(edge.FactEmbedding, dim); err != nil {
			return batchValidationError(opEntityEdgeSave, i, kindEntityEdge, fmt.Sprintf("fact_embedding rejected: %v", err))
		}
		for j, uuid := range edge.Episodes {
			if uuid == "" {
				return batchValidationError(opEntityEdgeSave, i, kindEntityEdge, fmt.Sprintf(
					"episodes contains an empty UUID at index %d; pass the attributing episode UUIDs", j))
			}
		}
	}
	return nil
}

func entityEdgesFromRows(rows []map[string]any) ([]models.EntityEdge, error) {
	edges := make([]models.EntityEdge, 0, len(rows))
	for _, row := range rows {
		edge, err := entityEdgeFromRow(row)
		if err != nil {
			return nil, err
		}
		edges = append(edges, edge)
	}
	return edges, nil
}

func entityEdgeFromRow(row map[string]any) (models.EntityEdge, error) {
	attributes, err := decodeEdgeProperties(rowMap(row, "attributes"))
	if err != nil {
		return models.EntityEdge{}, err
	}
	createdAt, err := rowTime(row, "created_at", kindEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	validAt, err := rowTimePtr(row, "valid_at", kindEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	invalidAt, err := rowTimePtr(row, "invalid_at", kindEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	expiredAt, err := rowTimePtr(row, "expired_at", kindEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	referenceTime, err := rowTimePtr(row, "reference_time", kindEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	episodes, err := rowStringSlice(row, "episodes")
	if err != nil {
		return models.EntityEdge{}, err
	}
	return models.EntityEdge{
		UUID:           rowStringDefault(row, "uuid"),
		GroupID:        rowStringDefault(row, "group_id"),
		SourceNodeUUID: rowStringDefault(row, "source_node_uuid"),
		TargetNodeUUID: rowStringDefault(row, "target_node_uuid"),
		Name:           rowStringDefault(row, "name"),
		Fact:           rowStringDefault(row, "fact"),
		Episodes:       episodes,
		ValidAt:        validAt,
		InvalidAt:      invalidAt,
		ExpiredAt:      expiredAt,
		ReferenceTime:  referenceTime,
		Attributes:     attributes,
		CreatedAt:      createdAt,
	}, nil
}

func mentionsFromRows(rows []map[string]any) ([]models.MentionsEdge, error) {
	edges := make([]models.MentionsEdge, 0, len(rows))
	for _, row := range rows {
		createdAt, err := rowTime(row, "created_at", kindMentionsEdge)
		if err != nil {
			return nil, err
		}
		edges = append(edges, models.MentionsEdge{
			UUID:           rowStringDefault(row, "uuid"),
			GroupID:        rowStringDefault(row, "group_id"),
			SourceNodeUUID: rowStringDefault(row, "source_node_uuid"),
			TargetNodeUUID: rowStringDefault(row, "target_node_uuid"),
			CreatedAt:      createdAt,
		})
	}
	return edges, nil
}
