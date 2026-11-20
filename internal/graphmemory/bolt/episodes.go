package bolt

import (
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// Operations named by the episode read and re-add failures.
const (
	opEpisodeWindow      = "retrieve-episode-window"
	opEpisodeWindowSaga  = "retrieve-episode-window-saga"
	opMentionedNodes     = "mentioned-nodes"
	opEpisodesByNode     = "episodes-by-node"
	opNodeEpisodeCount   = "node-episode-count"
	opEpisodeGetOrUpdate = "episode-get-or-update"
	opPriorEpisodes      = "prior-episodes"
	opSagaPrevious       = "saga-previous-episode"
)

// The window statements return newest first and are capped by the caller's
// window size; the procedures reverse the result into chronological order,
// which is the order the pipeline consumes. The source clause hole is either
// empty or one additional equality predicate on the episode.
const (
	qEpisodeWindowFmt = `
MATCH (e:Episodic {group_id: $group_id})
WHERE e.valid_at <= $reference_time%s
RETURN%s
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`

	qEpisodeWindowSagaFmt = `
MATCH (s:Saga {name: $saga_name, group_id: $group_id})-[:HAS_EPISODE {group_id: $group_id}]->(e:Episodic {group_id: $group_id})
WHERE e.valid_at <= $reference_time%s
RETURN%s
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`

	qPriorEpisodesFmt = `
MATCH (e:Episodic {group_id: $group_id})
WHERE e.valid_at <= $reference_time AND e.source = $source
RETURN%s
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`
)

// qMentionedNodesFmt loads the entities the episodes mention. The DISTINCT
// matters: MENTIONS edges are appended on every re-add by design, so the same
// entity arrives once per replayed episode without it.
const qMentionedNodesFmt = `
MATCH (episode:Episodic {group_id: $group_id})-[:MENTIONS {group_id: $group_id}]->(n:Entity {group_id: $group_id})
WHERE episode.uuid IN $uuids
RETURN DISTINCT%s`

// qEpisodesByNodeFmt lists the distinct episodes mentioning one entity, the
// input of that node's summary rebuild.
const qEpisodesByNodeFmt = `
MATCH (e:Episodic {group_id: $group_id})-[:MENTIONS {group_id: $group_id}]->(n:Entity {uuid: $entity_node_uuid, group_id: $group_id})
RETURN DISTINCT%s`

// qNodeEpisodeCount counts the MENTIONS edges pointing at one entity inside one
// partition; the count decides whether the node outlives a removed episode.
const qNodeEpisodeCount = `
MATCH (e:Episodic {group_id: $group_id})-[:MENTIONS {group_id: $group_id}]->(n:Entity {uuid: $uuid, group_id: $group_id})
RETURN count(*) AS episode_count`

// qSagaPreviousEpisode reads the episode the saga chain places before the
// current one. The saga is matched by its complete identity, so the same UUID
// in another partition is another saga and cannot contribute episodes.
const qSagaPreviousEpisode = `
MATCH (s:Saga {uuid: $saga_uuid, group_id: $group_id})-[:HAS_EPISODE {group_id: $group_id}]->(e:Episodic {group_id: $group_id})
WHERE e.uuid <> $current_episode_uuid
RETURN e.uuid AS uuid
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT 1`

// RetrieveEpisodeWindow returns the lastN episodes of one group partition at or
// before the reference time, with the optional source filter. The statement
// returns newest first and the result is reversed in place, because the
// pipeline consumes episodes in chronological order.
func (s *Store) RetrieveEpisodeWindow(ctx context.Context, groupID string, reference time.Time, lastN int, source *models.SourceKind) ([]models.EpisodicNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opEpisodeWindow, err)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	params := map[string]any{
		"group_id":       groupID,
		"reference_time": utils.FormatPythonISO(reference),
		"num_episodes":   lastN,
	}
	if source != nil {
		params["source"] = string(*source)
	}
	statement := fmt.Sprintf(qEpisodeWindowFmt, sourceClause(source), qEpisodeReturn)
	rows, err := s.query(ctx, opEpisodeWindow, statement, params)
	if err != nil {
		return nil, err
	}
	episodes, err := episodesFromRows(rows)
	if err != nil {
		return nil, err
	}
	slices.Reverse(episodes)
	return episodes, nil
}

// RetrieveEpisodeWindowSaga is the saga-constrained variant: the window covers
// the episodes the named saga owns inside the partition. Every matched element
// carries the partition predicate, so a saga of another partition never widens
// the window.
func (s *Store) RetrieveEpisodeWindowSaga(ctx context.Context, groupID, sagaName string, reference time.Time, lastN int, source *models.SourceKind) ([]models.EpisodicNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opEpisodeWindowSaga, err)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	params := map[string]any{
		"group_id":       groupID,
		"saga_name":      sagaName,
		"reference_time": utils.FormatPythonISO(reference),
		"num_episodes":   lastN,
	}
	if source != nil {
		params["source"] = string(*source)
	}
	statement := fmt.Sprintf(qEpisodeWindowSagaFmt, sourceClause(source), qEpisodeReturn)
	rows, err := s.query(ctx, opEpisodeWindowSaga, statement, params)
	if err != nil {
		return nil, err
	}
	episodes, err := episodesFromRows(rows)
	if err != nil {
		return nil, err
	}
	slices.Reverse(episodes)
	return episodes, nil
}

// MentionedNodes returns the Entity nodes the given episodes of one partition
// mention. The statement is DISTINCT, so replaying an episode, which appends
// its MENTIONS edges again, never surfaces the same node twice. Missing
// episodes match nothing and an empty episode list dispatches nothing.
func (s *Store) MentionedNodes(ctx context.Context, groupID string, episodeUUIDs []string) ([]models.EntityNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opMentionedNodes, err)
	}
	if err := validateUUIDs(opMentionedNodes, recordEpisodeNode, episodeUUIDs); err != nil {
		return nil, err
	}
	if len(episodeUUIDs) == 0 {
		return nil, nil
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	statement := fmt.Sprintf(qMentionedNodesFmt, qEntityNodeReturn)
	rows, err := s.query(ctx, opMentionedNodes, statement, map[string]any{
		"group_id": groupID,
		"uuids":    episodeUUIDs,
	})
	if err != nil {
		return nil, err
	}
	return s.entityNodesFromRows(opMentionedNodes, rows)
}

// EpisodesByNode returns the episodes of one partition whose MENTIONS edges
// touch the given entity node UUID.
func (s *Store) EpisodesByNode(ctx context.Context, groupID, nodeUUID string) ([]models.EpisodicNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opEpisodesByNode, err)
	}
	if nodeUUID == "" {
		return nil, emptyUUIDError(opEpisodesByNode, recordEntityNode)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	statement := fmt.Sprintf(qEpisodesByNodeFmt, qEpisodeReturn)
	rows, err := s.query(ctx, opEpisodesByNode, statement, map[string]any{
		"group_id":         groupID,
		"entity_node_uuid": nodeUUID,
	})
	if err != nil {
		return nil, err
	}
	return episodesFromRows(rows)
}

// NodeEpisodeCount counts the MENTIONS edges of one entity node in one
// partition. The count statement always answers with one row, so no rows at all
// means the answer was lost and the caller must not read it as zero.
func (s *Store) NodeEpisodeCount(ctx context.Context, groupID, nodeUUID string) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, grapherr.NewCancelledError(opNodeEpisodeCount, err)
	}
	if nodeUUID == "" {
		return 0, emptyUUIDError(opNodeEpisodeCount, recordEntityNode)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return 0, err
	}
	rows, err := s.query(ctx, opNodeEpisodeCount, qNodeEpisodeCount, map[string]any{
		"group_id": groupID,
		"uuid":     nodeUUID,
	})
	if err != nil {
		return 0, err
	}
	if len(rows) == 0 {
		return 0, &grapherr.Error{
			Kind: grapherr.KindQuery,
			Op:   opNodeEpisodeCount,
			Detail: fmt.Sprintf(
				"the MENTIONS count for the %s returned no rows, and a count statement always returns one; the answer was lost or the statement was rewritten. Inspect the entity's mentions directly instead of treating this as zero",
				nodeKey{kind: kindEntityNode, groupID: groupID, uuid: nodeUUID}.describe()),
		}
	}
	return rowCount(rows[0], "episode_count", recordEpisodeNode)
}

// SaveEpisodeGetOrUpdate implements the episode re-add primitive under typed
// identity. When the identity already exists the stored episode's content wins
// and only its EntityEdges list is REPLACED with the caller's, never merged;
// when the identity is new the caller's episode is stored as given. Creating
// the fresh MENTIONS edges of a re-add is the caller's responsibility, so
// replaying one add duplicates MENTIONS edges by design. The read and the write
// run under the identity's guard, so two re-adds of one episode cannot lose an
// edge list.
func (s *Store) SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	if err := ctx.Err(); err != nil {
		return models.EpisodicNode{}, grapherr.NewCancelledError(opEpisodeGetOrUpdate, err)
	}
	if episode.UUID == "" {
		return models.EpisodicNode{}, emptyUUIDError(opEpisodeGetOrUpdate, recordEpisodeNode)
	}
	for i, uuid := range episode.EntityEdges {
		if uuid == "" {
			return models.EpisodicNode{}, grapherr.NewValidationError(opEpisodeGetOrUpdate, fmt.Sprintf(
				"entity_edges contains an empty UUID at index %d: the list replaces the stored attribution wholesale, so an empty element would store a reference that names nothing. Pass the new extraction's edge UUIDs or an empty list",
				i))
		}
	}
	if err := ValidateGroupScope(episode.GroupID); err != nil {
		return models.EpisodicNode{}, err
	}
	key := nodeKey{kind: kindEpisodicNode, groupID: episode.GroupID, uuid: episode.UUID}
	guardKeys := []string{guardKey(string(key.kind), key.groupID, key.uuid)}
	s.guard.Lock(guardKeys...)
	defer s.guard.Unlock(guardKeys...)

	stored, found, err := s.findEpisode(ctx, key)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	effective := episode
	if found {
		stored.EntityEdges = episode.EntityEdges
		effective = stored
	}
	if err := s.SaveEpisodeBatch(ctx, []models.EpisodicNode{effective}); err != nil {
		return models.EpisodicNode{}, err
	}
	return effective, nil
}

// PriorEpisodes returns the episodes of one partition at or before the
// reference time for one source kind, newest first in the statement and
// reversed in place to chronological order: the pipeline's prior-episode
// window read.
func (s *Store) PriorEpisodes(ctx context.Context, groupID string, reference time.Time, source models.SourceKind, limit int) ([]models.EpisodicNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opPriorEpisodes, err)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	statement := fmt.Sprintf(qPriorEpisodesFmt, qEpisodeReturn)
	rows, err := s.query(ctx, opPriorEpisodes, statement, map[string]any{
		"group_id":       groupID,
		"reference_time": utils.FormatPythonISO(reference),
		"source":         string(source),
		"num_episodes":   limit,
	})
	if err != nil {
		return nil, err
	}
	episodes, err := episodesFromRows(rows)
	if err != nil {
		return nil, err
	}
	slices.Reverse(episodes)
	return episodes, nil
}

// SagaPreviousEpisode returns the episode UUID the saga chain places
// immediately before the current episode: the newest other episode by validity
// and creation time. An empty current UUID asks for the newest episode of the
// chain, which is what an ingestion path asks before it has an episode. Absent
// is ("", false, nil), because a saga with one episode has no previous one.
func (s *Store) SagaPreviousEpisode(ctx context.Context, groupID, sagaUUID, currentEpisodeUUID string) (string, bool, error) {
	if err := ctx.Err(); err != nil {
		return "", false, grapherr.NewCancelledError(opSagaPrevious, err)
	}
	if sagaUUID == "" {
		return "", false, emptyUUIDError(opSagaPrevious, recordSagaNode)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return "", false, err
	}
	rows, err := s.query(ctx, opSagaPrevious, qSagaPreviousEpisode, map[string]any{
		"group_id":             groupID,
		"saga_uuid":            sagaUUID,
		"current_episode_uuid": currentEpisodeUUID,
	})
	if err != nil {
		return "", false, err
	}
	if len(rows) == 0 {
		return "", false, nil
	}
	uuid := rowString(rows[0], "uuid")
	if uuid == "" {
		return "", false, nil
	}
	return uuid, true, nil
}

// findEpisode is the tolerant typed-identity episode read backing the re-add
// primitive: an absent identity yields found false, not an error.
func (s *Store) findEpisode(ctx context.Context, key nodeKey) (models.EpisodicNode, bool, error) {
	rows, err := s.query(ctx, opGetEpisode, fmt.Sprintf("%s\nRETURN%s", qEpisodeByUUID, qEpisodeReturn),
		map[string]any{"uuid": key.uuid, "group_id": key.groupID})
	if err != nil {
		return models.EpisodicNode{}, false, err
	}
	episodes, err := episodesFromRows(rows)
	if err != nil {
		return models.EpisodicNode{}, false, err
	}
	if len(episodes) == 0 {
		return models.EpisodicNode{}, false, nil
	}
	return episodes[0], true, nil
}

// sourceClause renders the optional source filter as one more predicate of the
// window statement, or nothing when the caller asked for every source kind.
func sourceClause(source *models.SourceKind) string {
	if source == nil {
		return ""
	}
	return "\nAND e.source = $source"
}

// rowCount decodes a count column. Bolt servers return a signed 64-bit integer,
// so any other shape is a decode failure rather than a count.
func rowCount(row map[string]any, key, kind string) (int, error) {
	switch typed := row[key].(type) {
	case int64:
		return int(typed), nil
	case int:
		return typed, nil
	default:
		return 0, rowShapeError(kind, key, row[key], "a count column decodes from an integer value")
	}
}
