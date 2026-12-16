package bolt

import (
	"context"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/codec"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// Operations named by the relationship persistence failures.
const (
	opSaveEntityEdges  = "save-entity-edges"
	opSaveMentions     = "save-mentions"
	opSaveMemberships  = "save-memberships"
	opSaveHasEpisodes  = "save-has-episodes"
	opSaveNextEpisodes = "save-next-episodes"
	opGetEntityEdge    = "get-entity-edge"
	opGetMentions      = "get-mentions"
)

// Record names used by relationship decode errors and batch rejections.
const (
	recordEntityEdge      = "entity edge"
	recordMentionsEdge    = "mentions edge"
	recordMembershipEdge  = "membership edge"
	recordHasEpisodeEdge  = "has-episode edge"
	recordNextEpisodeEdge = "next-episode edge"
)

// qEntityEdgeSave writes a homogeneous entity edge batch through one UNWIND.
// The relationship merge pattern carries the complete identity - type, group
// partition and UUID - so the same UUID in another partition is another
// relationship rather than an overwrite, and the endpoint matches carry the
// partition so an endpoint of another group never binds. The embedding
// travels as a plain float list: Bolt has no vector-index wrapping function
// and the index reads the property as stored.
const qEntityEdgeSave = `
UNWIND $entity_edges AS edge
MATCH (source:Entity {uuid: edge.source_node_uuid, group_id: edge.group_id})
MATCH (target:Entity {uuid: edge.target_node_uuid, group_id: edge.group_id})
MERGE (source)-[r:RELATES_TO {uuid: edge.uuid, group_id: edge.group_id}]->(target)
SET r = edge
RETURN r.uuid AS uuid`

// qEntityEdgeReturn is the entity edge read projection. Direction comes from
// the relationship itself, so the stored direction is returned however the
// match was written.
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

// Identity lookups carry the relationship type, the group partition and the
// UUID together, with the endpoint labels typed: a UUID alone is never a key.
const (
	qEntityEdgeByUUID = `MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid, group_id: $group_id}]->(m:Entity)`

	qEntityEdgeByUUIDs = `MATCH (n:Entity)-[e:RELATES_TO {group_id: $group_id}]->(m:Entity)
WHERE e.uuid IN $uuids`

	qEntityEdgeMatchPartition = `MATCH (n:Entity)-[e:RELATES_TO {group_id: $group_id}]->(m:Entity)`
)

// qMentionsSave writes the episode-to-entity MENTIONS batch through one
// UNWIND. The source node is the episode attribution; the row carries only
// the base edge fields, because this kind has no custom attributes.
const qMentionsSave = `
UNWIND $episodic_edges AS edge
MATCH (episode:Episodic {uuid: edge.source_node_uuid, group_id: edge.group_id})
MATCH (node:Entity {uuid: edge.target_node_uuid, group_id: edge.group_id})
MERGE (episode)-[e:MENTIONS {uuid: edge.uuid, group_id: edge.group_id}]->(node)
SET e = {uuid: edge.uuid, group_id: edge.group_id, created_at: edge.created_at}
RETURN e.uuid AS uuid`

const qMentionsReturn = `
e.uuid AS uuid,
e.group_id AS group_id,
n.uuid AS source_node_uuid,
m.uuid AS target_node_uuid,
e.created_at AS created_at`

const (
	qMentionsByUUIDs = `MATCH (n:Episodic)-[e:MENTIONS {group_id: $group_id}]->(m:Entity)
WHERE e.uuid IN $uuids`

	qMentionsMatchPartition = `MATCH (n:Episodic)-[e:MENTIONS {group_id: $group_id}]->(m:Entity)`
)

// The whole-edge relationship kinds write base fields only: no attribute
// merge runs for them, so the statement replaces the relationship's property
// set with the row's five base fields.
const (
	qMembershipSave = `
MATCH (community:Community {uuid: $community_uuid, group_id: $group_id})
MATCH (node:Entity {uuid: $entity_uuid, group_id: $group_id})
MERGE (community)-[e:HAS_MEMBER {uuid: $uuid, group_id: $group_id}]->(node)
SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}
RETURN e.uuid AS uuid`

	qHasEpisodeSave = `
MATCH (saga:Saga {uuid: $saga_uuid, group_id: $group_id})
MATCH (episode:Episodic {uuid: $episode_uuid, group_id: $group_id})
MERGE (saga)-[e:HAS_EPISODE {uuid: $uuid, group_id: $group_id}]->(episode)
SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}
RETURN e.uuid AS uuid`

	qNextEpisodeSave = `
MATCH (source_episode:Episodic {uuid: $source_episode_uuid, group_id: $group_id})
MATCH (target_episode:Episodic {uuid: $target_episode_uuid, group_id: $group_id})
MERGE (source_episode)-[e:NEXT_EPISODE {uuid: $uuid, group_id: $group_id}]->(target_episode)
SET e = {uuid: $uuid, group_id: $group_id, created_at: $created_at}
RETURN e.uuid AS uuid`
)

// qNodeExistsByKind is the endpoint existence read of one typed node
// identity. The kind selects the label namespace through this table instead
// of interpolating a label into query text, so no caller-supplied string ever
// reaches a statement as identifier text.
var qNodeExistsByKind = map[nodeKind]string{
	kindEntityNode: `
MATCH (n:Entity {uuid: $uuid, group_id: $group_id})
RETURN n.uuid AS uuid`,
	kindEpisodicNode: `
MATCH (n:Episodic {uuid: $uuid, group_id: $group_id})
RETURN n.uuid AS uuid`,
	kindCommunityNode: `
MATCH (n:Community {uuid: $uuid, group_id: $group_id})
RETURN n.uuid AS uuid`,
	kindSagaNode: `
MATCH (n:Saga {uuid: $uuid, group_id: $group_id})
RETURN n.uuid AS uuid`,
}

// qStoredPairByKind reads the endpoint pair a stored relationship identity
// carries. The type and the endpoint labels are typed, so a relationship of
// another kind or another partition is never mistaken for this identity.
var qStoredPairByKind = map[relKind]string{
	relRelatesTo: `
MATCH (a:Entity)-[e:RELATES_TO {uuid: $uuid, group_id: $group_id}]->(b:Entity)
RETURN startNode(e).uuid AS source_node_uuid, endNode(e).uuid AS target_node_uuid`,
	relMentions: `
MATCH (a:Episodic)-[e:MENTIONS {uuid: $uuid, group_id: $group_id}]->(b:Entity)
RETURN startNode(e).uuid AS source_node_uuid, endNode(e).uuid AS target_node_uuid`,
	relHasMember: `
MATCH (a:Community)-[e:HAS_MEMBER {uuid: $uuid, group_id: $group_id}]->(b:Entity)
RETURN startNode(e).uuid AS source_node_uuid, endNode(e).uuid AS target_node_uuid`,
	relHasEpisode: `
MATCH (a:Saga)-[e:HAS_EPISODE {uuid: $uuid, group_id: $group_id}]->(b:Episodic)
RETURN startNode(e).uuid AS source_node_uuid, endNode(e).uuid AS target_node_uuid`,
	relNextEpisode: `
MATCH (a:Episodic)-[e:NEXT_EPISODE {uuid: $uuid, group_id: $group_id}]->(b:Episodic)
RETURN startNode(e).uuid AS source_node_uuid, endNode(e).uuid AS target_node_uuid`,
}

// endpointRef is one endpoint of one relationship row: the role it plays and
// the node identity the relationship kind requires of it.
type endpointRef struct {
	role string
	node nodeKey
}

// relRow is one relationship reduced to the parts every kind shares: its
// identity, the group partition it lives in, both endpoint UUIDs and its
// creation timestamp. Batch prevalidation and endpoint validation work on
// this shape, so the per-kind save methods differ only in their statements.
type relRow struct {
	uuid      string
	groupID   string
	source    string
	target    string
	createdAt time.Time
}

// SaveEntityEdgeBatch prevalidates the complete batch, validates its endpoint
// pairs against typed node identities and stored relationship state, prepares
// every row under the batch's identity guards, then writes the batch as one
// UNWIND statement.
//
// The rejection layers run in this order, and none of them writes: shape
// prevalidation and the in-batch endpoint-pair staging are pure, so they cost
// no statement at all; the endpoint existence reads and the stored-pair reads
// that follow are reads, so a rejection there has dispatched reads only.
// Endpoint existence is a lookup by the endpoint's complete typed identity,
// which is how an endpoint living under another group partition (or another
// node kind) is rejected as dangling. Endpoint stability compares the stored
// pair of each relationship identity: an identity may not move endpoints, so a
// differing pair rejects the batch. Same-identity rows sharing one pair merge
// through the staged attribute map in submission order. A database failure
// after the single write dispatch is indeterminate, with no rollback claim. An
// empty batch is a no-op.
func (s *Store) SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error {
	preflight := grapherr.MarkKnownNoMutation
	if err := ctx.Err(); err != nil {
		return preflight(grapherr.NewCancelledError(opSaveEntityEdges, err))
	}
	if len(edges) == 0 {
		return nil
	}
	incoming, err := prevalidateEntityEdges(edges, s.root.VectorDimension())
	if err != nil {
		return preflight(err)
	}
	rows := make([]relRow, len(edges))
	for i, edge := range edges {
		rows[i] = relRow{
			uuid:      edge.UUID,
			groupID:   edge.GroupID,
			source:    edge.SourceNodeUUID,
			target:    edge.TargetNodeUUID,
			createdAt: edge.CreatedAt,
		}
	}
	if err := stagePairs(relRelatesTo, rows); err != nil {
		return preflight(err)
	}
	keys := edgeGuardKeys(relRelatesTo, rows)
	s.guard.Lock(keys...)
	defer s.guard.Unlock(keys...)

	if err := s.validateEdgeEndpoints(ctx, opSaveEntityEdges, relRelatesTo, recordEntityEdge, rows); err != nil {
		return preflight(err)
	}
	if s.facts.active() {
		// The projection half of the unit is inspected under the same guards as
		// the edge half: a stored projection that is duplicated, ambiguously
		// labeled or connected to anything refuses the batch before the write.
		if err := s.validateProjections(ctx, opSaveEntityEdges, factEdgeIdentities(rows)); err != nil {
			return preflight(err)
		}
	}

	staged := make(map[relKey]models.Attributes, len(edges))
	prepared := make([]any, 0, len(edges))
	for i, edge := range edges {
		key := relKey{kind: relRelatesTo, groupID: edge.GroupID, uuid: edge.UUID}
		prior, seen := staged[key]
		if !seen {
			existing, err := s.findEntityEdge(ctx, key)
			if err != nil {
				return preflight(err)
			}
			prior = existing.Attributes
		}
		row, merged, err := prepareEntityEdge(edge, incoming[i], prior)
		if err != nil {
			return preflight(err)
		}
		staged[key] = merged
		prepared = append(prepared, row)
	}
	statement := qEntityEdgeSave
	if s.facts.active() {
		// A repeated identity must reach the server once, carrying the final
		// merged row: the projection is derived from that row too, and letting
		// UNWIND order decide which duplicate wins would make the stored
		// projection depend on submission order.
		prepared = collapsePreparedEdges(edges, prepared)
		statement = qFactEntityEdgeSave
	}
	return s.exec(ctx, opSaveEntityEdges, statement, map[string]any{"entity_edges": prepared})
}

// SaveMentionsBatch persists MENTIONS edges (source Episodic, target Entity)
// after the same complete prevalidation, then writes one UNWIND statement
// carrying created_at and the episode attribution. The kind has no custom
// attributes, so the row is the base field set alone. An empty batch is a
// no-op.
func (s *Store) SaveMentionsBatch(ctx context.Context, edges []models.MentionsEdge) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveMentions, err)
	}
	if len(edges) == 0 {
		return nil
	}
	rows := make([]relRow, len(edges))
	for i, edge := range edges {
		rows[i] = relRow{
			uuid:      edge.UUID,
			groupID:   edge.GroupID,
			source:    edge.SourceNodeUUID,
			target:    edge.TargetNodeUUID,
			createdAt: edge.CreatedAt,
		}
	}
	return s.writeEdges(ctx, opSaveMentions, relMentions, recordMentionsEdge, rows, func(ctx context.Context, rows []relRow) error {
		payload := make([]any, len(rows))
		for i, row := range rows {
			payload[i] = map[string]any{
				"uuid":             row.uuid,
				"group_id":         row.groupID,
				"source_node_uuid": row.source,
				"target_node_uuid": row.target,
				"created_at":       utils.FormatPythonISO(row.createdAt),
			}
		}
		return s.exec(ctx, opSaveMentions, qMentionsSave, map[string]any{"episodic_edges": payload})
	})
}

// SaveMembershipBatch persists HAS_MEMBER edges (Community to Entity), one
// statement per edge, after endpoint prevalidation.
func (s *Store) SaveMembershipBatch(ctx context.Context, edges []models.CommunityMembershipEdge) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveMemberships, err)
	}
	if len(edges) == 0 {
		return nil
	}
	rows := make([]relRow, len(edges))
	for i, edge := range edges {
		rows[i] = relRow{
			uuid:      edge.UUID,
			groupID:   edge.GroupID,
			source:    edge.SourceNodeUUID,
			target:    edge.TargetNodeUUID,
			createdAt: edge.CreatedAt,
		}
	}
	return s.writeEdges(ctx, opSaveMemberships, relHasMember, recordMembershipEdge, rows, func(ctx context.Context, rows []relRow) error {
		for _, row := range rows {
			params := map[string]any{
				"community_uuid": row.source,
				"entity_uuid":    row.target,
				"uuid":           row.uuid,
				"group_id":       row.groupID,
				"created_at":     utils.FormatPythonISO(row.createdAt),
			}
			if err := s.exec(ctx, opSaveMemberships, qMembershipSave, params); err != nil {
				return err
			}
		}
		return nil
	})
}

// SaveHasEpisodeBatch persists HAS_EPISODE edges (Saga to Episodic), one
// statement per edge, after endpoint prevalidation.
func (s *Store) SaveHasEpisodeBatch(ctx context.Context, edges []models.HasEpisodeEdge) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveHasEpisodes, err)
	}
	if len(edges) == 0 {
		return nil
	}
	rows := make([]relRow, len(edges))
	for i, edge := range edges {
		rows[i] = relRow{
			uuid:      edge.UUID,
			groupID:   edge.GroupID,
			source:    edge.SourceNodeUUID,
			target:    edge.TargetNodeUUID,
			createdAt: edge.CreatedAt,
		}
	}
	return s.writeEdges(ctx, opSaveHasEpisodes, relHasEpisode, recordHasEpisodeEdge, rows, func(ctx context.Context, rows []relRow) error {
		for _, row := range rows {
			params := map[string]any{
				"saga_uuid":    row.source,
				"episode_uuid": row.target,
				"uuid":         row.uuid,
				"group_id":     row.groupID,
				"created_at":   utils.FormatPythonISO(row.createdAt),
			}
			if err := s.exec(ctx, opSaveHasEpisodes, qHasEpisodeSave, params); err != nil {
				return err
			}
		}
		return nil
	})
}

// SaveNextEpisodeBatch persists NEXT_EPISODE edges chaining an episode to its
// successor, one statement per edge, after endpoint prevalidation.
func (s *Store) SaveNextEpisodeBatch(ctx context.Context, edges []models.NextEpisodeEdge) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveNextEpisodes, err)
	}
	if len(edges) == 0 {
		return nil
	}
	rows := make([]relRow, len(edges))
	for i, edge := range edges {
		rows[i] = relRow{
			uuid:      edge.UUID,
			groupID:   edge.GroupID,
			source:    edge.SourceNodeUUID,
			target:    edge.TargetNodeUUID,
			createdAt: edge.CreatedAt,
		}
	}
	return s.writeEdges(ctx, opSaveNextEpisodes, relNextEpisode, recordNextEpisodeEdge, rows, func(ctx context.Context, rows []relRow) error {
		for _, row := range rows {
			params := map[string]any{
				"source_episode_uuid": row.source,
				"target_episode_uuid": row.target,
				"uuid":                row.uuid,
				"group_id":            row.groupID,
				"created_at":          utils.FormatPythonISO(row.createdAt),
			}
			if err := s.exec(ctx, opSaveNextEpisodes, qNextEpisodeSave, params); err != nil {
				return err
			}
		}
		return nil
	})
}

// GetEntityEdgeByUUID returns exactly one entity edge by its complete typed
// identity; a missing identity is a not-found error.
func (s *Store) GetEntityEdgeByUUID(ctx context.Context, groupID, uuid string) (models.EntityEdge, error) {
	if err := ctx.Err(); err != nil {
		return models.EntityEdge{}, grapherr.NewCancelledError(opGetEntityEdge, err)
	}
	if uuid == "" {
		return models.EntityEdge{}, emptyUUIDError(opGetEntityEdge, recordEntityEdge)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return models.EntityEdge{}, err
	}
	key := relKey{kind: relRelatesTo, groupID: groupID, uuid: uuid}
	rows, err := s.query(ctx, opGetEntityEdge, fmt.Sprintf("%s\nRETURN%s", qEntityEdgeByUUID, qEntityEdgeReturn),
		map[string]any{"uuid": uuid, "group_id": groupID})
	if err != nil {
		return models.EntityEdge{}, err
	}
	edges, err := entityEdgesFromRows(rows)
	if err != nil {
		return models.EntityEdge{}, err
	}
	if len(edges) == 0 {
		return models.EntityEdge{}, notFoundRel(opGetEntityEdge, key)
	}
	return edges[0], nil
}

// GetEntityEdgeByUUIDs returns the entity edges of one group partition for the
// given UUIDs. The UUID list passes through verbatim, duplicates and order
// included, and absent UUIDs yield fewer edges rather than an error.
func (s *Store) GetEntityEdgeByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityEdge, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetEntityEdge, err)
	}
	if err := validateUUIDs(opGetEntityEdge, recordEntityEdge, uuids); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opGetEntityEdge, fmt.Sprintf("%s\nRETURN%s", qEntityEdgeByUUIDs, qEntityEdgeReturn),
		map[string]any{"group_id": groupID, "uuids": uuids})
	if err != nil {
		return nil, err
	}
	return entityEdgesFromRows(rows)
}

// GetEntityEdgesByGroups reads entity edges across the supplied group
// partitions: one statement per partition in input order, a per-partition
// descending UUID order, then a package-side stable UUID-descending sort of the
// merged slice and a package-side limit. Unlike a node scan, an empty merged
// result is the not-found-style Query error: this lookup treats an empty answer
// as the partitions being empty, new or deleted.
func (s *Store) GetEntityEdgesByGroups(ctx context.Context, groupIDs []string, limit int) ([]models.EntityEdge, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetEntityEdge, err)
	}
	if err := validatePartitions(opGetEntityEdge, groupIDs); err != nil {
		return nil, err
	}
	var merged []models.EntityEdge
	for _, groupID := range groupIDs {
		statement := scanStatement(qEntityEdgeMatchPartition, "e", qEntityEdgeReturn, limit)
		rows, err := s.query(ctx, opGetEntityEdge, statement, map[string]any{"group_id": groupID})
		if err != nil {
			return nil, err
		}
		edges, err := entityEdgesFromRows(rows)
		if err != nil {
			return nil, err
		}
		merged = append(merged, edges...)
	}
	if len(merged) == 0 {
		return nil, groupsEmptyRel(opGetEntityEdge, relRelatesTo, groupIDs)
	}
	sortUUIDsDesc(merged, func(edge models.EntityEdge) string { return edge.UUID })
	return applyLimit(merged, limit), nil
}

// GetMentionsByUUIDs returns the MENTIONS edges of one group partition for the
// given UUIDs. This variant raises on an empty result and on an empty input
// list: unlike an entity edge batch read, an absent mentions edge is a
// not-found outcome here.
func (s *Store) GetMentionsByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.MentionsEdge, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetMentions, err)
	}
	if err := validateUUIDs(opGetMentions, recordMentionsEdge, uuids); err != nil {
		return nil, err
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, groupsEmptyRel(opGetMentions, relMentions, []string{groupID})
	}
	rows, err := s.query(ctx, opGetMentions, fmt.Sprintf("%s\nRETURN%s", qMentionsByUUIDs, qMentionsReturn),
		map[string]any{"group_id": groupID, "uuids": uuids})
	if err != nil {
		return nil, err
	}
	edges, err := mentionsFromRows(rows)
	if err != nil {
		return nil, err
	}
	if len(edges) == 0 {
		return nil, notFoundRel(opGetMentions, relKey{kind: relMentions, groupID: groupID, uuid: uuids[0]})
	}
	return edges, nil
}

// GetMentionsByGroups reads MENTIONS edges across the supplied group
// partitions with the shared per-partition dispatch, descending UUID merge and
// package-side limit. An empty merged result is the not-found-style Query
// error, matching the entity edge group variant.
func (s *Store) GetMentionsByGroups(ctx context.Context, groupIDs []string, limit int) ([]models.MentionsEdge, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetMentions, err)
	}
	if err := validatePartitions(opGetMentions, groupIDs); err != nil {
		return nil, err
	}
	var merged []models.MentionsEdge
	for _, groupID := range groupIDs {
		statement := scanStatement(qMentionsMatchPartition, "e", qMentionsReturn, limit)
		rows, err := s.query(ctx, opGetMentions, statement, map[string]any{"group_id": groupID})
		if err != nil {
			return nil, err
		}
		edges, err := mentionsFromRows(rows)
		if err != nil {
			return nil, err
		}
		merged = append(merged, edges...)
	}
	if len(merged) == 0 {
		return nil, groupsEmptyRel(opGetMentions, relMentions, groupIDs)
	}
	sortUUIDsDesc(merged, func(edge models.MentionsEdge) string { return edge.UUID })
	return applyLimit(merged, limit), nil
}

// writeEdges runs the shared pre-dispatch pipeline of a whole-edge batch: the
// shape prevalidation, the in-batch endpoint-pair staging, the batch guards,
// then the endpoint validation reads, and only then the dispatch. Every
// rejection therefore happens before the first write, and a rejection inside
// the endpoint validation has dispatched reads only.
func (s *Store) writeEdges(ctx context.Context, op string, kind relKind, record string, rows []relRow, dispatch func(context.Context, []relRow) error) error {
	if err := prevalidateBaseEdges(op, record, rows); err != nil {
		return err
	}
	if err := stagePairs(kind, rows); err != nil {
		return err
	}
	keys := edgeGuardKeys(kind, rows)
	s.guard.Lock(keys...)
	defer s.guard.Unlock(keys...)

	if err := s.validateEdgeEndpoints(ctx, op, kind, record, rows); err != nil {
		return err
	}
	return dispatch(ctx, rows)
}

// validateEdgeEndpoints runs the two dispatch-time endpoint checks of one
// batch, in order: every distinct endpoint must exist as a typed identity of
// the relationship's own group partition, then every relationship identity
// that already exists must keep its stored endpoint pair.
func (s *Store) validateEdgeEndpoints(ctx context.Context, op string, kind relKind, record string, rows []relRow) error {
	if err := s.validateEndpointNodes(ctx, op, kind, record, rows); err != nil {
		return err
	}
	return s.validateStoredPairs(ctx, op, kind, rows)
}

// validateEndpointNodes requires every endpoint of the batch to exist as the
// node kind the relationship kind implies, under the relationship's own group
// partition. An endpoint that exists only under another partition or another
// kind misses this typed lookup, which is how cross-group and cross-kind
// endpoints are rejected before dispatch.
func (s *Store) validateEndpointNodes(ctx context.Context, op string, kind relKind, record string, rows []relRow) error {
	sourceKind, targetKind := endpointKinds(kind)
	checked := make(map[nodeKey]struct{}, 2*len(rows))
	for _, row := range rows {
		key := relKey{kind: kind, groupID: row.groupID, uuid: row.uuid}
		endpoints := [2]endpointRef{
			{role: "source", node: nodeKey{kind: sourceKind, groupID: row.groupID, uuid: row.source}},
			{role: "target", node: nodeKey{kind: targetKind, groupID: row.groupID, uuid: row.target}},
		}
		for _, endpoint := range endpoints {
			if _, done := checked[endpoint.node]; done {
				continue
			}
			checked[endpoint.node] = struct{}{}
			found, err := s.nodeExists(ctx, op, endpoint.node)
			if err != nil {
				return err
			}
			if !found {
				return danglingEndpointError(op, record, key, endpoint.role, endpoint.node)
			}
		}
	}
	return nil
}

// validateStoredPairs requires the stored endpoint pair of every existing
// relationship identity to equal the pair the batch asks for. The pair is part
// of relationship immutability: a differing pair is a moved endpoint, rejected
// before the first write.
func (s *Store) validateStoredPairs(ctx context.Context, op string, kind relKind, rows []relRow) error {
	checked := make(map[relKey]struct{}, len(rows))
	for _, row := range rows {
		key := relKey{kind: kind, groupID: row.groupID, uuid: row.uuid}
		if _, done := checked[key]; done {
			continue
		}
		checked[key] = struct{}{}
		stored, found, err := s.findRelPair(ctx, op, key)
		if err != nil {
			return err
		}
		if !found {
			continue
		}
		requested := endpointPair{sourceUUID: row.source, targetUUID: row.target}
		if stored != requested {
			return movedEndpointError(op, key, stored, requested)
		}
	}
	return nil
}

// nodeExists reports whether one typed node identity exists.
func (s *Store) nodeExists(ctx context.Context, op string, key nodeKey) (bool, error) {
	statement, ok := qNodeExistsByKind[key.kind]
	if !ok {
		return false, unknownKindError(op, string(key.kind))
	}
	rows, err := s.query(ctx, op, statement, map[string]any{"uuid": key.uuid, "group_id": key.groupID})
	if err != nil {
		return false, err
	}
	return len(rows) > 0, nil
}

// findRelPair returns the stored endpoint pair of one relationship identity.
// An absent identity yields found false, which is not an error: the write then
// creates it.
func (s *Store) findRelPair(ctx context.Context, op string, key relKey) (endpointPair, bool, error) {
	statement, ok := qStoredPairByKind[key.kind]
	if !ok {
		return endpointPair{}, false, unknownKindError(op, string(key.kind))
	}
	rows, err := s.query(ctx, op, statement, map[string]any{"uuid": key.uuid, "group_id": key.groupID})
	if err != nil {
		return endpointPair{}, false, err
	}
	if len(rows) == 0 {
		return endpointPair{}, false, nil
	}
	return endpointPair{
		sourceUUID: rowString(rows[0], "source_node_uuid"),
		targetUUID: rowString(rows[0], "target_node_uuid"),
	}, true, nil
}

// findEntityEdge is the tolerant typed-identity read backing the additive
// attribute merge: an absent identity yields the zero edge, not an error.
func (s *Store) findEntityEdge(ctx context.Context, key relKey) (models.EntityEdge, error) {
	rows, err := s.query(ctx, opGetEntityEdge, fmt.Sprintf("%s\nRETURN%s", qEntityEdgeByUUID, qEntityEdgeReturn),
		map[string]any{"uuid": key.uuid, "group_id": key.groupID})
	if err != nil {
		return models.EntityEdge{}, err
	}
	edges, err := entityEdgesFromRows(rows)
	if err != nil {
		return models.EntityEdge{}, err
	}
	if len(edges) == 0 {
		return models.EntityEdge{}, nil
	}
	return edges[0], nil
}

// prepareEntityEdge merges one row's attributes into prior and converts the
// edge into its persisted row. The merged set returns so the batch can stage it
// for a repeated identity. reference_time is always present: the ISO string
// when the edge carries one and null otherwise, which removes the property
// rather than leaving a stale value behind.
func prepareEntityEdge(edge models.EntityEdge, incoming, prior models.Attributes) (map[string]any, models.Attributes, error) {
	merged, err := codec.MergeAdditive(prior, incoming, codec.EdgeBaseKeys, recordEntityEdge)
	if err != nil {
		return nil, nil, err
	}
	encoded, err := codec.NormalizeAttributes(merged)
	if err != nil {
		return nil, nil, err
	}
	row := map[string]any{
		"uuid":             edge.UUID,
		"source_node_uuid": edge.SourceNodeUUID,
		"target_node_uuid": edge.TargetNodeUUID,
		"name":             edge.Name,
		"fact":             edge.Fact,
		"fact_embedding":   wireVector(edge.FactEmbedding),
		"group_id":         edge.GroupID,
		"episodes":         listParam(edge.Episodes),
		"created_at":       utils.FormatPythonISO(edge.CreatedAt),
		"expired_at":       isoOrNull(edge.ExpiredAt),
		"valid_at":         isoOrNull(edge.ValidAt),
		"invalid_at":       isoOrNull(edge.InvalidAt),
		"reference_time":   isoOrNull(edge.ReferenceTime),
	}
	for key, value := range encoded {
		row[key] = value
	}
	return row, merged, nil
}

// prevalidateEntityEdges rejects every malformed entity edge before the first
// statement and returns each row's attributes normalized into the canonical
// value domain, so the prepare loop only merges. The row order of the checks is
// the identifier set, the partition, the attribute shapes, the embedding and
// finally the episode attribution UUIDs.
func prevalidateEntityEdges(edges []models.EntityEdge, dim int) ([]models.Attributes, error) {
	rows := make([]relRow, len(edges))
	for i, edge := range edges {
		rows[i] = relRow{
			uuid:      edge.UUID,
			groupID:   edge.GroupID,
			source:    edge.SourceNodeUUID,
			target:    edge.TargetNodeUUID,
			createdAt: edge.CreatedAt,
		}
	}
	if err := prevalidateBaseEdges(opSaveEntityEdges, recordEntityEdge, rows); err != nil {
		return nil, err
	}
	normalized := make([]models.Attributes, len(edges))
	for i, edge := range edges {
		attributes, err := codec.NormalizeAttributes(edge.Attributes)
		if err != nil {
			return nil, batchValidationErrorWithCause(opSaveEntityEdges, i, recordEntityEdge, "the attributes are outside the flat scalar and homogeneous array contract, or a value cannot be normalized", err)
		}
		normalized[i] = attributes
		if err := embedder.CheckStored(edge.FactEmbedding, dim); err != nil {
			return nil, batchValidationErrorWithCause(opSaveEntityEdges, i, recordEntityEdge, "fact_embedding rejected", err)
		}
		for j, uuid := range edge.Episodes {
			if uuid == "" {
				return nil, batchValidationError(opSaveEntityEdges, i, recordEntityEdge, fmt.Sprintf(
					"episodes contains an empty UUID at index %d; pass the attributing episode UUIDs", j))
			}
		}
	}
	return normalized, nil
}

// prevalidateBaseEdges rejects every malformed whole-edge row before the first
// statement: the relationship UUID, both endpoint UUIDs and the group
// partition.
func prevalidateBaseEdges(op, record string, rows []relRow) error {
	for i, row := range rows {
		if row.uuid == "" {
			return batchValidationError(op, i, record, "the UUID is empty; generate a UUID before saving")
		}
		if row.source == "" {
			return batchValidationError(op, i, record, "the source node UUID is empty; set the endpoint the relationship starts from")
		}
		if row.target == "" {
			return batchValidationError(op, i, record, "the target node UUID is empty; set the endpoint the relationship points to")
		}
		if err := validateBatchPartition(op, i, record, row.groupID); err != nil {
			return err
		}
	}
	return nil
}

// stagePairs folds every row's endpoint pair into a staged set, rejecting an
// identity whose rows disagree. It dispatches nothing, so an in-batch conflict
// costs no statement at all.
func stagePairs(kind relKind, rows []relRow) error {
	staged := make(map[relKey]endpointPair, len(rows))
	for _, row := range rows {
		key := relKey{kind: kind, groupID: row.groupID, uuid: row.uuid}
		pair := endpointPair{sourceUUID: row.source, targetUUID: row.target}
		if err := stageRelEndpoints(staged, key, pair); err != nil {
			return err
		}
	}
	return nil
}

// edgeGuardKeys composes the guard keys of one batch: every relationship
// identity and both endpoint node identities of every row, so the
// check-then-write window of this batch excludes any other caller touching the
// same identities. Duplicates are harmless, because the guard sorts and
// de-duplicates before locking.
func edgeGuardKeys(kind relKind, rows []relRow) []string {
	sourceKind, targetKind := endpointKinds(kind)
	keys := make([]string, 0, 3*len(rows))
	for _, row := range rows {
		keys = append(keys,
			guardKey(string(kind), row.groupID, row.uuid),
			guardKey(string(sourceKind), row.groupID, row.source),
			guardKey(string(targetKind), row.groupID, row.target),
		)
	}
	return keys
}

// danglingEndpointError names the relationship, the endpoint role, the endpoint
// kind, its UUID and its partition, so the caller can tell a typo from a
// cross-group endpoint.
func danglingEndpointError(op, record string, key relKey, role string, node nodeKey) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"batch rejected before any write: the %s %s has a dangling %s endpoint, because the %s does not exist. A node of that UUID under another kind or group partition is a different node, so this endpoint is either dangling or belongs to another group. Create the endpoint in the relationship's group partition or correct the UUID, then retry",
		record, key.describe(), role, node.describe()))
}

// movedEndpointError names the stored and the requested endpoint pairs: a
// relationship identity keeps the pair it was created with, so the caller
// either corrects the row or uses a new relationship identity.
func movedEndpointError(op string, key relKey, stored, requested endpointPair) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"batch rejected before any write: the %s would move its endpoints, but a relationship identity keeps the endpoint pair it was created with. Stored source %s to target %s, requested source %s to target %s. Use a new relationship identity for the other pair, or correct the endpoint UUIDs, then retry",
		key.describe(), stored.sourceUUID, stored.targetUUID, requested.sourceUUID, requested.targetUUID))
}

// unknownKindError reports a relationship or node kind the identity tables do
// not carry. It cannot come from a caller: the kinds are package constants, so
// reaching it means the tables and the kind list disagree.
func unknownKindError(op, kind string) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"kind %q has no identity table entry, so this adapter cannot build a typed statement for it. This is an internal inconsistency between the kind list and the identity tables; report it instead of retrying",
		kind))
}

// entityEdgesFromRows converts read rows into entity edges.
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

// entityEdgeFromRow hydrates one entity edge record.
func entityEdgeFromRow(row map[string]any) (models.EntityEdge, error) {
	attributes, err := rowEdgeAttributes(row, "attributes", recordEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	createdAt, err := rowTime(row, "created_at", recordEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	validAt, err := rowTimePtr(row, "valid_at", recordEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	invalidAt, err := rowTimePtr(row, "invalid_at", recordEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	expiredAt, err := rowTimePtr(row, "expired_at", recordEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	referenceTime, err := rowTimePtr(row, "reference_time", recordEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	episodes, err := rowStringSlice(row, "episodes", recordEntityEdge)
	if err != nil {
		return models.EntityEdge{}, err
	}
	return models.EntityEdge{
		UUID:           rowString(row, "uuid"),
		GroupID:        rowString(row, "group_id"),
		SourceNodeUUID: rowString(row, "source_node_uuid"),
		TargetNodeUUID: rowString(row, "target_node_uuid"),
		Name:           rowString(row, "name"),
		Fact:           rowString(row, "fact"),
		Episodes:       episodes,
		ValidAt:        validAt,
		InvalidAt:      invalidAt,
		ExpiredAt:      expiredAt,
		ReferenceTime:  referenceTime,
		Attributes:     attributes,
		CreatedAt:      createdAt,
	}, nil
}

// mentionsFromRows converts read rows into mentions edges.
func mentionsFromRows(rows []map[string]any) ([]models.MentionsEdge, error) {
	edges := make([]models.MentionsEdge, 0, len(rows))
	for _, row := range rows {
		createdAt, err := rowTime(row, "created_at", recordMentionsEdge)
		if err != nil {
			return nil, err
		}
		edges = append(edges, models.MentionsEdge{
			UUID:           rowString(row, "uuid"),
			GroupID:        rowString(row, "group_id"),
			SourceNodeUUID: rowString(row, "source_node_uuid"),
			TargetNodeUUID: rowString(row, "target_node_uuid"),
			CreatedAt:      createdAt,
		})
	}
	return edges, nil
}
