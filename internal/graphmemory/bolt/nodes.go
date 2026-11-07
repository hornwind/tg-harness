package bolt

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/codec"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// Operations named by the node persistence failures.
const (
	opSaveEntityNodes       = "save-entity-nodes"
	opSaveEpisodes          = "save-episodes"
	opSaveCommunities       = "save-communities"
	opSaveSagas             = "save-sagas"
	opGetEntityNode         = "get-entity-node"
	opGetEpisode            = "get-episode"
	opGetCommunity          = "get-community"
	opGetSaga               = "get-saga"
	opGetSagaByName         = "get-saga-by-name"
	opGetEntityNodesByNames = "get-entity-nodes-by-names"
	opScanEntityNodes       = "scan-entity-nodes"
	opScanEpisodes          = "scan-episodes"
	opScanCommunities       = "scan-communities"
	opScanSagas             = "scan-sagas"
)

// Record names used by decode errors and batch rejections.
const (
	recordEntityNode    = "entity node"
	recordEpisodeNode   = "episode node"
	recordCommunityNode = "community node"
	recordSagaNode      = "saga node"
)

// qEntityNodeSaveFmt writes one entity node. The statement runs per node
// because the label chain is interpolated identifier text and a batch may mix
// chains. The merge pattern carries the complete identity - kind label, group
// partition and UUID - so the same UUID under another partition is a
// different node rather than an overwrite.
const qEntityNodeSaveFmt = `
UNWIND $nodes AS node
MERGE (n:Entity {uuid: node.uuid, group_id: node.group_id})
SET n:%s
SET n = node
RETURN n.uuid AS uuid`

// qEpisodeSave writes a homogeneous episode batch through one statement. The
// merge pattern again carries the complete identity.
const qEpisodeSave = `
UNWIND $episodes AS episode
MERGE (n:Episodic {uuid: episode.uuid, group_id: episode.group_id})
SET n = {uuid: episode.uuid, name: episode.name, group_id: episode.group_id, source_description: episode.source_description, source: episode.source, content: episode.content, entity_edges: episode.entity_edges, created_at: episode.created_at, valid_at: episode.valid_at}
RETURN n.uuid AS uuid`

// qCommunitySave writes one community node. The embedding travels as a plain
// float list: Bolt has no vector-wrapping function, and the index reads the
// property as stored.
const qCommunitySave = `
MERGE (n:Community {uuid: $uuid, group_id: $group_id})
SET n = {uuid: $uuid, name: $name, group_id: $group_id, summary: $summary, created_at: $created_at, name_embedding: $name_embedding}
RETURN n.uuid AS uuid`

// qSagaSave writes one saga node. A null watermark value removes the
// property, which is how an unset summary watermark stays unset.
const qSagaSave = `
MERGE (n:Saga {uuid: $uuid, group_id: $group_id})
SET n = {uuid: $uuid, name: $name, group_id: $group_id, created_at: $created_at, summary: $summary, first_episode_uuid: $first_episode_uuid, last_episode_uuid: $last_episode_uuid, last_summarized_at: $last_summarized_at, last_summarized_episode_valid_at: $last_summarized_episode_valid_at}
RETURN n.uuid AS uuid`

// Read projections: custom attributes arrive as the flattened property map,
// which record decoding reduces by the node base keys.
const (
	qEntityNodeReturn = `
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`

	qEpisodeReturn = `
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges`

	qCommunityReturn = `
c.uuid AS uuid,
c.name AS name,
c.group_id AS group_id,
c.created_at AS created_at,
c.name_embedding AS name_embedding,
c.summary AS summary`

	qSagaReturn = `
s.uuid AS uuid,
s.name AS name,
s.group_id AS group_id,
s.created_at AS created_at,
s.summary AS summary,
s.first_episode_uuid AS first_episode_uuid,
s.last_episode_uuid AS last_episode_uuid,
s.last_summarized_at AS last_summarized_at,
s.last_summarized_episode_valid_at AS last_summarized_episode_valid_at`
)

// Identity lookups: every one matches the kind label and the group partition
// next to the UUID predicate. A UUID alone is never a key.
const (
	qEntityNodeByUUID = `MATCH (n:Entity {uuid: $uuid, group_id: $group_id})`

	qEntityNodeByUUIDs = `MATCH (n:Entity {group_id: $group_id})
WHERE n.uuid IN $uuids`

	qEntityNodeByNames = `MATCH (n:Entity {group_id: $group_id})
WHERE n.name IN $names`

	qEpisodeByUUID = `MATCH (e:Episodic {uuid: $uuid, group_id: $group_id})`

	qEpisodeByUUIDs = `MATCH (e:Episodic {group_id: $group_id})
WHERE e.uuid IN $uuids`

	qCommunityByUUID = `MATCH (c:Community {uuid: $uuid, group_id: $group_id})`

	qCommunityByUUIDs = `MATCH (c:Community {group_id: $group_id})
WHERE c.uuid IN $uuids`

	qSagaByUUID = `MATCH (s:Saga {uuid: $uuid, group_id: $group_id})`

	qSagaByUUIDs = `MATCH (s:Saga {group_id: $group_id})
WHERE s.uuid IN $uuids`

	qSagaByName = `MATCH (s:Saga {name: $name, group_id: $group_id})`
)

// Partition scans: the kind label and the partition select the population.
const (
	qEntityNodeMatchPartition = `MATCH (n:Entity {group_id: $group_id})`
	qEpisodeMatchPartition    = `MATCH (e:Episodic {group_id: $group_id})`
	qCommunityMatchPartition  = `MATCH (c:Community {group_id: $group_id})`
	qSagaMatchPartition       = `MATCH (s:Saga {group_id: $group_id})`
)

// preparedStatement is one node fully converted to its dispatchable statement:
// query text and final parameter map. Every rejection the load-merge-encode
// pipeline can raise has already happened when a prepared statement exists.
type preparedStatement struct {
	query  string
	params map[string]any
}

// SaveEntityNodeBatch prevalidates the complete batch, prepares every row
// under the batch's identity guards, then writes one statement per node.
//
// Prevalidation covers identifiers, the group partition, labels, attribute
// shapes and exact-dimension finite embeddings: one invalid row rejects the
// whole batch with zero statements dispatched. Preparing covers the
// typed-identity load of each first-seen identity, the additive attribute
// merge against the stored set and the parameter conversion, so a failure
// there also rejects with nothing written. Rows repeating an identity merge in
// submission order through the staged map, ending in the state sequential
// saves would produce. A database failure mid-write leaves earlier nodes
// written: only validation is front-loaded, and no batch is claimed atomic.
// Every rejection costs at most the identity reads that reveal it: a row's own
// defects are caught before the first statement, while a merge that can only
// fail against stored state (an array union whose element kinds disagree)
// follows the read and still writes nothing.
func (s *Store) SaveEntityNodeBatch(ctx context.Context, nodes []models.EntityNode) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveEntityNodes, err)
	}
	if len(nodes) == 0 {
		return nil
	}
	incoming, err := s.prevalidateEntityNodes(nodes, s.root.VectorDimension())
	if err != nil {
		return err
	}
	keys := make([]string, len(nodes))
	for i, node := range nodes {
		keys[i] = guardKey(string(kindEntityNode), node.GroupID, node.UUID)
	}
	s.guard.Lock(keys...)
	defer s.guard.Unlock(keys...)

	staged := make(map[nodeKey]models.Attributes, len(nodes))
	prepared := make([]preparedStatement, 0, len(nodes))
	for i, node := range nodes {
		key := nodeKey{kind: kindEntityNode, groupID: node.GroupID, uuid: node.UUID}
		prior, seen := staged[key]
		if !seen {
			existing, err := s.findEntityNode(ctx, opSaveEntityNodes, key)
			if err != nil {
				return err
			}
			prior = existing.Attributes
		}
		statement, merged, err := prepareEntityNode(node, incoming[i], prior)
		if err != nil {
			return err
		}
		staged[key] = merged
		prepared = append(prepared, statement)
	}
	for _, statement := range prepared {
		if err := s.exec(ctx, opSaveEntityNodes, statement.query, statement.params); err != nil {
			return err
		}
	}
	return nil
}

// SaveEntityNode persists one entity node; a single-element batch.
func (s *Store) SaveEntityNode(ctx context.Context, node models.EntityNode) error {
	return s.SaveEntityNodeBatch(ctx, []models.EntityNode{node})
}

// SaveEpisodeBatch prevalidates the complete batch, then writes it through
// one statement. Zero statements are dispatched when validation fails; an
// empty batch is a no-op.
func (s *Store) SaveEpisodeBatch(ctx context.Context, episodes []models.EpisodicNode) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveEpisodes, err)
	}
	if len(episodes) == 0 {
		return nil
	}
	if err := prevalidateEpisodes(episodes); err != nil {
		return err
	}
	rows := make([]any, len(episodes))
	for i, episode := range episodes {
		rows[i] = map[string]any{
			"uuid":               episode.UUID,
			"name":               episode.Name,
			"group_id":           episode.GroupID,
			"source_description": episode.SourceDescription,
			"source":             string(episode.Source),
			"content":            episode.Content,
			"entity_edges":       listParam(episode.EntityEdges),
			"created_at":         utils.FormatPythonISO(episode.CreatedAt),
			"valid_at":           utils.FormatPythonISO(episode.ValidAt),
		}
	}
	return s.exec(ctx, opSaveEpisodes, qEpisodeSave, map[string]any{"episodes": rows})
}

// SaveEpisode persists one episodic node; a single-element batch.
func (s *Store) SaveEpisode(ctx context.Context, episode models.EpisodicNode) error {
	return s.SaveEpisodeBatch(ctx, []models.EpisodicNode{episode})
}

// SaveCommunityBatch prevalidates the complete batch, then writes one
// statement per node. Zero statements are dispatched when validation fails.
func (s *Store) SaveCommunityBatch(ctx context.Context, nodes []models.CommunityNode) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveCommunities, err)
	}
	if len(nodes) == 0 {
		return nil
	}
	if err := prevalidateCommunities(nodes, s.root.VectorDimension()); err != nil {
		return err
	}
	for _, node := range nodes {
		params := map[string]any{
			"uuid":           node.UUID,
			"name":           node.Name,
			"group_id":       node.GroupID,
			"summary":        node.Summary,
			"name_embedding": wireVector(node.NameEmbedding),
			"created_at":     utils.FormatPythonISO(node.CreatedAt),
		}
		if err := s.exec(ctx, opSaveCommunities, qCommunitySave, params); err != nil {
			return err
		}
	}
	return nil
}

// SaveCommunity persists one community node; a single-element batch.
func (s *Store) SaveCommunity(ctx context.Context, node models.CommunityNode) error {
	return s.SaveCommunityBatch(ctx, []models.CommunityNode{node})
}

// SaveSagaBatch prevalidates the complete batch, then writes one statement
// per node. Zero statements are dispatched when validation fails.
func (s *Store) SaveSagaBatch(ctx context.Context, nodes []models.SagaNode) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveSagas, err)
	}
	if len(nodes) == 0 {
		return nil
	}
	if err := prevalidateSagas(nodes); err != nil {
		return err
	}
	for _, node := range nodes {
		params := map[string]any{
			"uuid":                             node.UUID,
			"name":                             node.Name,
			"group_id":                         node.GroupID,
			"summary":                          node.Summary,
			"first_episode_uuid":               node.FirstEpisodeUUID,
			"last_episode_uuid":                node.LastEpisodeUUID,
			"created_at":                       utils.FormatPythonISO(node.CreatedAt),
			"last_summarized_at":               isoOrNull(node.LastSummarizedAt),
			"last_summarized_episode_valid_at": isoOrNull(node.LastSummarizedEpisodeValidAt),
		}
		if err := s.exec(ctx, opSaveSagas, qSagaSave, params); err != nil {
			return err
		}
	}
	return nil
}

// SaveSaga persists one saga node; a single-element batch.
func (s *Store) SaveSaga(ctx context.Context, node models.SagaNode) error {
	return s.SaveSagaBatch(ctx, []models.SagaNode{node})
}

// GetEntityNodeByUUID returns exactly one entity node located by its complete
// typed identity. A missing identity is a not-found error, never a zero value.
func (s *Store) GetEntityNodeByUUID(ctx context.Context, groupID, uuid string) (models.EntityNode, error) {
	if err := ctx.Err(); err != nil {
		return models.EntityNode{}, grapherr.NewCancelledError(opGetEntityNode, err)
	}
	if uuid == "" {
		return models.EntityNode{}, emptyUUIDError(opGetEntityNode, recordEntityNode)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return models.EntityNode{}, err
	}
	key := nodeKey{kind: kindEntityNode, groupID: groupID, uuid: uuid}
	rows, err := s.query(ctx, opGetEntityNode, fmt.Sprintf("%s\nRETURN%s", qEntityNodeByUUID, qEntityNodeReturn),
		map[string]any{"uuid": uuid, "group_id": groupID})
	if err != nil {
		return models.EntityNode{}, err
	}
	nodes, err := s.entityNodesFromRows(opGetEntityNode, rows)
	if err != nil {
		return models.EntityNode{}, err
	}
	if len(nodes) == 0 {
		return models.EntityNode{}, notFoundNode(opGetEntityNode, key)
	}
	return nodes[0], nil
}

// GetEntityNodeByUUIDs returns the entity nodes of one group partition for the
// given UUIDs. The UUID list passes through verbatim, duplicates and order
// included, and absent UUIDs yield fewer nodes rather than an error.
func (s *Store) GetEntityNodeByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetEntityNode, err)
	}
	if err := validateUUIDs(opGetEntityNode, recordEntityNode, uuids); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opGetEntityNode, fmt.Sprintf("%s\nRETURN%s", qEntityNodeByUUIDs, qEntityNodeReturn),
		map[string]any{"group_id": groupID, "uuids": uuids})
	if err != nil {
		return nil, err
	}
	return s.entityNodesFromRows(opGetEntityNode, rows)
}

// GetEntityNodesByGroups reads entity nodes across the supplied group
// partitions: one statement per partition in input order, a per-partition
// descending UUID order, then a package-side stable UUID-descending sort of the
// merged slice and a package-side limit. A negative limit means no limit and
// zero is a real zero-row request; empty partitions are tolerated.
func (s *Store) GetEntityNodesByGroups(ctx context.Context, groupIDs []string, limit int) ([]models.EntityNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opScanEntityNodes, err)
	}
	if err := validatePartitions(opScanEntityNodes, groupIDs); err != nil {
		return nil, err
	}
	var merged []models.EntityNode
	for _, groupID := range groupIDs {
		statement := scanStatement(qEntityNodeMatchPartition, "n", qEntityNodeReturn, limit)
		rows, err := s.query(ctx, opScanEntityNodes, statement, map[string]any{"group_id": groupID})
		if err != nil {
			return nil, err
		}
		nodes, err := s.entityNodesFromRows(opScanEntityNodes, rows)
		if err != nil {
			return nil, err
		}
		merged = append(merged, nodes...)
	}
	sortUUIDsDesc(merged, func(node models.EntityNode) string { return node.UUID })
	return applyLimit(merged, limit), nil
}

// GetEntityNodesByNames returns the entity nodes of one group partition
// carrying any of the given names. Names are deduplicated and sorted before
// dispatch; a set that is empty after normalization dispatches nothing and
// returns no nodes.
func (s *Store) GetEntityNodesByNames(ctx context.Context, groupID string, names []string) ([]models.EntityNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetEntityNodesByNames, err)
	}
	unique := normalizeNames(names)
	if len(unique) == 0 {
		return nil, nil
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opGetEntityNodesByNames, fmt.Sprintf("%s\nRETURN%s", qEntityNodeByNames, qEntityNodeReturn),
		map[string]any{"group_id": groupID, "names": unique})
	if err != nil {
		return nil, err
	}
	return s.entityNodesFromRows(opGetEntityNodesByNames, rows)
}

// GetSagaByName returns the saga node of one partition located by name. An
// absent name is (zero value, false, nil): the ingestion path asks this on
// every episode and a new partition has no saga yet.
func (s *Store) GetSagaByName(ctx context.Context, groupID, name string) (models.SagaNode, bool, error) {
	if err := ctx.Err(); err != nil {
		return models.SagaNode{}, false, grapherr.NewCancelledError(opGetSagaByName, err)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return models.SagaNode{}, false, err
	}
	rows, err := s.query(ctx, opGetSagaByName, fmt.Sprintf("%s\nRETURN%s", qSagaByName, qSagaReturn),
		map[string]any{"group_id": groupID, "name": name})
	if err != nil {
		return models.SagaNode{}, false, err
	}
	if len(rows) == 0 {
		return models.SagaNode{}, false, nil
	}
	node, err := sagaNodeFromRow(rows[0])
	if err != nil {
		return models.SagaNode{}, false, err
	}
	return node, true, nil
}

// GetEpisodeByUUID returns exactly one episodic node by its complete typed
// identity; a missing identity is a not-found error.
func (s *Store) GetEpisodeByUUID(ctx context.Context, groupID, uuid string) (models.EpisodicNode, error) {
	if err := ctx.Err(); err != nil {
		return models.EpisodicNode{}, grapherr.NewCancelledError(opGetEpisode, err)
	}
	if uuid == "" {
		return models.EpisodicNode{}, emptyUUIDError(opGetEpisode, recordEpisodeNode)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return models.EpisodicNode{}, err
	}
	key := nodeKey{kind: kindEpisodicNode, groupID: groupID, uuid: uuid}
	rows, err := s.query(ctx, opGetEpisode, fmt.Sprintf("%s\nRETURN%s", qEpisodeByUUID, qEpisodeReturn),
		map[string]any{"uuid": uuid, "group_id": groupID})
	if err != nil {
		return models.EpisodicNode{}, err
	}
	episodes, err := episodesFromRows(rows)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	if len(episodes) == 0 {
		return models.EpisodicNode{}, notFoundNode(opGetEpisode, key)
	}
	return episodes[0], nil
}

// GetEpisodeByUUIDs returns the episodic nodes of one group partition for the
// given UUIDs, list verbatim and absent UUIDs tolerated.
func (s *Store) GetEpisodeByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EpisodicNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetEpisode, err)
	}
	if err := validateUUIDs(opGetEpisode, recordEpisodeNode, uuids); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opGetEpisode, fmt.Sprintf("%s\nRETURN%s", qEpisodeByUUIDs, qEpisodeReturn),
		map[string]any{"group_id": groupID, "uuids": uuids})
	if err != nil {
		return nil, err
	}
	return episodesFromRows(rows)
}

// GetEpisodesByGroups reads episodic nodes across the supplied partitions with
// the shared per-partition dispatch, descending UUID merge and package-side
// limit.
func (s *Store) GetEpisodesByGroups(ctx context.Context, groupIDs []string, limit int) ([]models.EpisodicNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opScanEpisodes, err)
	}
	if err := validatePartitions(opScanEpisodes, groupIDs); err != nil {
		return nil, err
	}
	var merged []models.EpisodicNode
	for _, groupID := range groupIDs {
		statement := scanStatement(qEpisodeMatchPartition, "e", qEpisodeReturn, limit)
		rows, err := s.query(ctx, opScanEpisodes, statement, map[string]any{"group_id": groupID})
		if err != nil {
			return nil, err
		}
		episodes, err := episodesFromRows(rows)
		if err != nil {
			return nil, err
		}
		merged = append(merged, episodes...)
	}
	sortUUIDsDesc(merged, func(episode models.EpisodicNode) string { return episode.UUID })
	return applyLimit(merged, limit), nil
}

// GetCommunityByUUID returns exactly one community node by its complete typed
// identity; a missing identity is a not-found error.
func (s *Store) GetCommunityByUUID(ctx context.Context, groupID, uuid string) (models.CommunityNode, error) {
	if err := ctx.Err(); err != nil {
		return models.CommunityNode{}, grapherr.NewCancelledError(opGetCommunity, err)
	}
	if uuid == "" {
		return models.CommunityNode{}, emptyUUIDError(opGetCommunity, recordCommunityNode)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return models.CommunityNode{}, err
	}
	key := nodeKey{kind: kindCommunityNode, groupID: groupID, uuid: uuid}
	rows, err := s.query(ctx, opGetCommunity, fmt.Sprintf("%s\nRETURN%s", qCommunityByUUID, qCommunityReturn),
		map[string]any{"uuid": uuid, "group_id": groupID})
	if err != nil {
		return models.CommunityNode{}, err
	}
	nodes, err := communitiesFromRows(rows)
	if err != nil {
		return models.CommunityNode{}, err
	}
	if len(nodes) == 0 {
		return models.CommunityNode{}, notFoundNode(opGetCommunity, key)
	}
	return nodes[0], nil
}

// GetCommunityByUUIDs returns the community nodes of one group partition for
// the given UUIDs, list verbatim and absent UUIDs tolerated.
func (s *Store) GetCommunityByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.CommunityNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetCommunity, err)
	}
	if err := validateUUIDs(opGetCommunity, recordCommunityNode, uuids); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opGetCommunity, fmt.Sprintf("%s\nRETURN%s", qCommunityByUUIDs, qCommunityReturn),
		map[string]any{"group_id": groupID, "uuids": uuids})
	if err != nil {
		return nil, err
	}
	return communitiesFromRows(rows)
}

// GetCommunitiesByGroups reads community nodes across the supplied partitions
// with the shared per-partition dispatch, descending UUID merge and
// package-side limit.
func (s *Store) GetCommunitiesByGroups(ctx context.Context, groupIDs []string, limit int) ([]models.CommunityNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opScanCommunities, err)
	}
	if err := validatePartitions(opScanCommunities, groupIDs); err != nil {
		return nil, err
	}
	var merged []models.CommunityNode
	for _, groupID := range groupIDs {
		statement := scanStatement(qCommunityMatchPartition, "c", qCommunityReturn, limit)
		rows, err := s.query(ctx, opScanCommunities, statement, map[string]any{"group_id": groupID})
		if err != nil {
			return nil, err
		}
		nodes, err := communitiesFromRows(rows)
		if err != nil {
			return nil, err
		}
		merged = append(merged, nodes...)
	}
	sortUUIDsDesc(merged, func(node models.CommunityNode) string { return node.UUID })
	return applyLimit(merged, limit), nil
}

// GetSagaByUUID returns exactly one saga node by its complete typed identity;
// a missing identity is a not-found error.
func (s *Store) GetSagaByUUID(ctx context.Context, groupID, uuid string) (models.SagaNode, error) {
	if err := ctx.Err(); err != nil {
		return models.SagaNode{}, grapherr.NewCancelledError(opGetSaga, err)
	}
	if uuid == "" {
		return models.SagaNode{}, emptyUUIDError(opGetSaga, recordSagaNode)
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return models.SagaNode{}, err
	}
	key := nodeKey{kind: kindSagaNode, groupID: groupID, uuid: uuid}
	rows, err := s.query(ctx, opGetSaga, fmt.Sprintf("%s\nRETURN%s", qSagaByUUID, qSagaReturn),
		map[string]any{"uuid": uuid, "group_id": groupID})
	if err != nil {
		return models.SagaNode{}, err
	}
	nodes, err := sagasFromRows(rows)
	if err != nil {
		return models.SagaNode{}, err
	}
	if len(nodes) == 0 {
		return models.SagaNode{}, notFoundNode(opGetSaga, key)
	}
	return nodes[0], nil
}

// GetSagaByUUIDs returns the saga nodes of one group partition for the given
// UUIDs, list verbatim and absent UUIDs tolerated.
func (s *Store) GetSagaByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.SagaNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opGetSaga, err)
	}
	if err := validateUUIDs(opGetSaga, recordSagaNode, uuids); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	if err := ValidateGroupScope(groupID); err != nil {
		return nil, err
	}
	rows, err := s.query(ctx, opGetSaga, fmt.Sprintf("%s\nRETURN%s", qSagaByUUIDs, qSagaReturn),
		map[string]any{"group_id": groupID, "uuids": uuids})
	if err != nil {
		return nil, err
	}
	return sagasFromRows(rows)
}

// GetSagasByGroups reads saga nodes across the supplied partitions with the
// shared per-partition dispatch, descending UUID merge and package-side limit.
func (s *Store) GetSagasByGroups(ctx context.Context, groupIDs []string, limit int) ([]models.SagaNode, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opScanSagas, err)
	}
	if err := validatePartitions(opScanSagas, groupIDs); err != nil {
		return nil, err
	}
	var merged []models.SagaNode
	for _, groupID := range groupIDs {
		statement := scanStatement(qSagaMatchPartition, "s", qSagaReturn, limit)
		rows, err := s.query(ctx, opScanSagas, statement, map[string]any{"group_id": groupID})
		if err != nil {
			return nil, err
		}
		nodes, err := sagasFromRows(rows)
		if err != nil {
			return nil, err
		}
		merged = append(merged, nodes...)
	}
	sortUUIDsDesc(merged, func(node models.SagaNode) string { return node.UUID })
	return applyLimit(merged, limit), nil
}

// findEntityNode is the tolerant typed-identity lookup backing the additive
// merge: an absent identity yields the zero node, not an error.
func (s *Store) findEntityNode(ctx context.Context, op string, key nodeKey) (models.EntityNode, error) {
	rows, err := s.query(ctx, opGetEntityNode, fmt.Sprintf("%s\nRETURN%s", qEntityNodeByUUID, qEntityNodeReturn),
		map[string]any{"uuid": key.uuid, "group_id": key.groupID})
	if err != nil {
		return models.EntityNode{}, err
	}
	nodes, err := s.entityNodesFromRows(op, rows)
	if err != nil {
		return models.EntityNode{}, err
	}
	if len(nodes) == 0 {
		return models.EntityNode{}, nil
	}
	return nodes[0], nil
}

// prepareEntityNode merges one row's attributes into prior and converts the
// node into its dispatchable statement. The merged set returns so the batch
// can stage it for a repeated identity.
func prepareEntityNode(node models.EntityNode, incoming, prior models.Attributes) (preparedStatement, models.Attributes, error) {
	merged, err := codec.MergeAdditive(prior, incoming, codec.NodeBaseKeys, recordEntityNode)
	if err != nil {
		return preparedStatement{}, nil, err
	}
	encoded, err := codec.NormalizeAttributes(merged)
	if err != nil {
		return preparedStatement{}, nil, err
	}
	row := map[string]any{
		"uuid":           node.UUID,
		"name":           node.Name,
		"group_id":       node.GroupID,
		"summary":        node.Summary,
		"name_embedding": wireVector(node.NameEmbedding),
		"created_at":     utils.FormatPythonISO(node.CreatedAt),
	}
	for key, value := range encoded {
		row[key] = value
	}
	statement := preparedStatement{
		query:  fmt.Sprintf(qEntityNodeSaveFmt, entityLabelExpr(node.Labels)),
		params: map[string]any{"nodes": []any{row}},
	}
	return statement, merged, nil
}

// prevalidateEntityNodes rejects every malformed row before the first
// statement and returns each row's attributes normalized into the canonical
// value domain, so the prepare loop only merges. A conversion failure is
// therefore front-loaded too: a row rejected here costs no dispatch at all,
// not even the tolerant identity read.
func (s *Store) prevalidateEntityNodes(nodes []models.EntityNode, dim int) ([]models.Attributes, error) {
	normalized := make([]models.Attributes, len(nodes))
	for i, node := range nodes {
		if node.UUID == "" {
			return nil, batchValidationError(opSaveEntityNodes, i, recordEntityNode, "the UUID is empty; generate a UUID before saving")
		}
		if err := validateBatchPartition(opSaveEntityNodes, i, recordEntityNode, node.GroupID); err != nil {
			return nil, err
		}
		if err := s.validateEntityLabels(i, node.Labels); err != nil {
			return nil, err
		}
		attributes, err := codec.NormalizeAttributes(node.Attributes)
		if err != nil {
			return nil, batchValidationErrorWithCause(opSaveEntityNodes, i, recordEntityNode, "the attributes are outside the flat scalar and homogeneous array contract, or a value cannot be normalized", err)
		}
		normalized[i] = attributes
		if err := embedder.CheckStored(node.NameEmbedding, dim); err != nil {
			return nil, batchValidationErrorWithCause(opSaveEntityNodes, i, recordEntityNode, "name_embedding rejected", err)
		}
	}
	return normalized, nil
}

// prevalidateEpisodes rejects every malformed episode before the first
// statement. The timestamps are required because the read side rejects records
// without them, so the write side refuses to produce one.
func prevalidateEpisodes(episodes []models.EpisodicNode) error {
	for i, episode := range episodes {
		if episode.UUID == "" {
			return batchValidationError(opSaveEpisodes, i, recordEpisodeNode, "the UUID is empty; generate a UUID before saving")
		}
		if err := validateBatchPartition(opSaveEpisodes, i, recordEpisodeNode, episode.GroupID); err != nil {
			return err
		}
		switch episode.Source {
		case models.SourceMessage, models.SourceJSON, models.SourceText, models.SourceFactTriple:
		default:
			return batchValidationError(opSaveEpisodes, i, recordEpisodeNode, fmt.Sprintf(
				"source %q is not one of message, json, text, fact_triple; set a known source kind", episode.Source))
		}
		if episode.CreatedAt.IsZero() {
			return batchValidationError(opSaveEpisodes, i, recordEpisodeNode, "created_at is zero; set the creation timestamp before saving")
		}
		if episode.ValidAt.IsZero() {
			return batchValidationError(opSaveEpisodes, i, recordEpisodeNode, "valid_at is zero; set the reference timestamp before saving")
		}
	}
	return nil
}

// prevalidateCommunities rejects every malformed community node before the
// first statement.
func prevalidateCommunities(nodes []models.CommunityNode, dim int) error {
	for i, node := range nodes {
		if node.UUID == "" {
			return batchValidationError(opSaveCommunities, i, recordCommunityNode, "the UUID is empty; generate a UUID before saving")
		}
		if err := validateBatchPartition(opSaveCommunities, i, recordCommunityNode, node.GroupID); err != nil {
			return err
		}
		if err := embedder.CheckStored(node.NameEmbedding, dim); err != nil {
			return batchValidationErrorWithCause(opSaveCommunities, i, recordCommunityNode, "name_embedding rejected", err)
		}
	}
	return nil
}

// prevalidateSagas rejects every malformed saga node before the first
// statement.
func prevalidateSagas(nodes []models.SagaNode) error {
	for i, node := range nodes {
		if node.UUID == "" {
			return batchValidationError(opSaveSagas, i, recordSagaNode, "the UUID is empty; generate a UUID before saving")
		}
		if err := validateBatchPartition(opSaveSagas, i, recordSagaNode, node.GroupID); err != nil {
			return err
		}
	}
	return nil
}

// validateEntityLabels rejects a label that cannot be interpolated and a
// custom label naming another reserved kind. A node carries exactly one kind
// label, so an entity node labeled as an episode would answer both kinds'
// lookups and corrupt every typed-identity read. The reserved namespace rule
// itself lives with the ownership enumeration, so the write side and the read
// side cannot disagree about it. A dialect that reserves a derived-record label
// additionally refuses it here: that label marks a projection, and granting it
// to a domain node would make the record answer two unrelated lookups.
func (s *Store) validateEntityLabels(index int, labels []string) error {
	for _, label := range labels {
		if err := models.ValidateLabel(label); err != nil {
			return batchValidationErrorWithCause(opSaveEntityNodes, index, recordEntityNode, fmt.Sprintf("label %q rejected", label), err)
		}
	}
	if err := ValidateCustomLabels(labels); err != nil {
		return batchValidationError(opSaveEntityNodes, index, recordEntityNode, rejectionDetail(err))
	}
	if s.facts.active() && slices.Contains(labels, factProjectionLabel) {
		return batchValidationError(opSaveEntityNodes, index, recordEntityNode, fmt.Sprintf(
			"custom label %q names the derived fact-projection namespace, which no domain node may carry; an entity node carrying it would answer both the entity and the projection lookups. Remove the label and retry; nothing was written", factProjectionLabel))
	}
	return nil
}

// validateStoredEntityLabels rejects a stored entity record that also carries
// the derived-record label. The typed read matched it as an entity, but its
// kind is undefined, so it is refused instead of being handed back as a domain
// node that another operation would then treat as data. The caller's operation
// travels in, so the refusal names the read the operator actually invoked.
func (s *Store) validateStoredEntityLabels(op, uuid string, labels []string) error {
	if !s.facts.active() || !slices.Contains(labels, factProjectionLabel) {
		return nil
	}
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"the stored entity node %q also carries the %s projection label, so its kind is ambiguous and the read refused it instead of guessing. Remove the label after reconciling the projection record, then retry; the graph was not changed",
		uuid, factProjectionLabel))
}

// validateBatchPartition rejects a partition the group-ID grammar refuses,
// naming the offending row. Writing it would create an identity no validated
// read can address, because every read validates the partition it filters on.
// Deliberately stricter than the group-scoped write path this mirrors, which
// stores whatever partition it is handed: a save that reports success while
// producing unreachable data is worse than a save that fails loudly.
func validateBatchPartition(op string, index int, kind, groupID string) error {
	if err := models.ValidateGroupID(groupID); err != nil {
		return batchValidationErrorWithCause(op, index, kind, fmt.Sprintf(
			"group partition %q is not a usable partition: a partition is the reserved %q, the empty string, or ASCII letters, digits, hyphens and underscores",
			groupID, reservedPartition), err)
	}
	return nil
}

// batchValidationError names the offending item so the caller can fix one row
// without re-validating the whole batch mentally.
func batchValidationError(op string, index int, kind, problem string) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"batch rejected before any write: %s at index %d: %s. Fix the item and resubmit the batch; nothing was written",
		kind, index, problem))
}

// batchValidationErrorWithCause is batchValidationError for a rejection with
// an underlying cause: the cause stays attached for errors.Is and errors.As
// instead of being flattened into the detail text.
func batchValidationErrorWithCause(op string, index int, kind, problem string, cause error) error {
	return grapherr.NewValidationErrorWithCause(op, fmt.Sprintf(
		"batch rejected before any write: %s at index %d: %s. Fix the item and resubmit the batch; nothing was written",
		kind, index, problem), cause)
}

// validatePartitions rejects every partition the group-ID grammar refuses
// before the first statement, so a scan either runs on real partitions or
// dispatches nothing.
func validatePartitions(op string, groupIDs []string) error {
	for i, groupID := range groupIDs {
		if err := models.ValidateGroupID(groupID); err != nil {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"group partition %q at index %d is not a usable partition: a partition is the reserved %q, the empty string, or ASCII letters, digits, hyphens and underscores. Correct the partition and retry; no statement was dispatched",
				groupID, i, reservedPartition))
		}
	}
	return nil
}

// validateUUIDs rejects an empty element of a UUID list. The list may be
// empty: whether an empty list is a no-op or a not-found result belongs to the
// operation.
func validateUUIDs(op, kind string, uuids []string) error {
	for i, uuid := range uuids {
		if uuid == "" {
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"UUID list for %s contains an empty string at index %d: an empty UUID matches nothing and would turn a caller mistake into a missing record. Supply the real UUIDs, or pass an empty list for no lookup",
				kind, i))
		}
	}
	return nil
}

// normalizeNames deduplicates and sorts a name lookup set, dropping the empty
// string: it names no entity, so keeping it would only widen the match.
func normalizeNames(names []string) []string {
	unique := make([]string, 0, len(names))
	for _, name := range names {
		if name != "" && !slices.Contains(unique, name) {
			unique = append(unique, name)
		}
	}
	slices.Sort(unique)
	return unique
}

// scanStatement composes one partition scan: the kind label and the partition
// predicate select the population, the per-partition descending UUID order
// matches the descending merge that follows, and a non-negative limit caps the
// statement at the same bound the package-side limit applies.
func scanStatement(match, variable, projection string, limit int) string {
	statement := fmt.Sprintf("%s\nRETURN%s\nORDER BY %s.uuid DESC", match, projection, variable)
	if limit < 0 {
		return statement
	}
	return fmt.Sprintf("%s\nLIMIT %d", statement, limit)
}

// wireVector widens a model embedding to the plain float list this adapter
// persists. Bolt has no vector-wrapping function to apply, and the widening is
// exact: every float32 has one float64 representation of the same value.
func wireVector(vec []float32) []float64 {
	if vec == nil {
		return nil
	}
	out := make([]float64, len(vec))
	for i, value := range vec {
		out[i] = float64(value)
	}
	return out
}

// listParam returns a stored string list parameter, mapping a nil list to the
// null that removes the property instead of storing an empty list the caller
// never asked for.
func listParam(values []string) any {
	if values == nil {
		return nil
	}
	return values
}

// isoOrNull renders an optional timestamp as the ISO string the read side
// parses, or null to remove the property.
func isoOrNull(value *time.Time) any {
	if value == nil {
		return nil
	}
	return utils.FormatPythonISO(*value)
}

// entityLabelExpr builds the colon-joined label chain of one entity node: the
// node's own labels plus the implicit kind label, deduplicated and sorted so
// the interpolated identifier text is deterministic. Labels were validated
// before this runs, so every identifier here passed the label grammar.
func entityLabelExpr(labels []string) string {
	chain := append(slices.Clone(labels), string(kindEntityNode))
	slices.Sort(chain)
	return strings.Join(slices.Compact(chain), ":")
}

// entityNodesFromRows converts read rows into entity nodes, refusing a stored
// record whose label set also carries the derived-record label. The operation
// of the calling read is threaded through so a refusal names it.
func (s *Store) entityNodesFromRows(op string, rows []map[string]any) ([]models.EntityNode, error) {
	nodes := make([]models.EntityNode, 0, len(rows))
	for _, row := range rows {
		labels, err := rowStringSlice(row, "labels", recordEntityNode)
		if err != nil {
			return nil, err
		}
		if err := s.validateStoredEntityLabels(op, rowString(row, "uuid"), labels); err != nil {
			return nil, err
		}
		node, err := entityNodeFromRow(row)
		if err != nil {
			return nil, err
		}
		nodes = append(nodes, node)
	}
	return nodes, nil
}

// entityNodeFromRow hydrates one entity node record.
func entityNodeFromRow(row map[string]any) (models.EntityNode, error) {
	attributes, err := rowNodeAttributes(row, "attributes", recordEntityNode)
	if err != nil {
		return models.EntityNode{}, err
	}
	createdAt, err := rowTime(row, "created_at", recordEntityNode)
	if err != nil {
		return models.EntityNode{}, err
	}
	labels, err := rowStringSlice(row, "labels", recordEntityNode)
	if err != nil {
		return models.EntityNode{}, err
	}
	groupID := rowString(row, "group_id")
	// The label list carries the implicit kind label and, on records written
	// by the legacy group-scoped path, a dynamic label built from the group.
	// Neither is one of the node's own labels.
	dynamic := fmt.Sprintf("Entity_%s", strings.ReplaceAll(groupID, "-", ""))
	own := make([]string, 0, len(labels))
	for _, label := range labels {
		if label == string(kindEntityNode) || label == dynamic {
			continue
		}
		own = append(own, label)
	}
	return models.EntityNode{
		UUID:       rowString(row, "uuid"),
		Name:       rowString(row, "name"),
		GroupID:    groupID,
		Summary:    rowString(row, "summary"),
		Labels:     own,
		Attributes: attributes,
		CreatedAt:  createdAt,
	}, nil
}

// episodesFromRows converts read rows into episodic nodes.
func episodesFromRows(rows []map[string]any) ([]models.EpisodicNode, error) {
	episodes := make([]models.EpisodicNode, 0, len(rows))
	for _, row := range rows {
		episode, err := episodeNodeFromRow(row)
		if err != nil {
			return nil, err
		}
		episodes = append(episodes, episode)
	}
	return episodes, nil
}

// episodeNodeFromRow hydrates one episodic record. A record without its
// timestamps cannot become an episode and fails the read loudly instead of
// yielding a zero time the caller would compare against.
func episodeNodeFromRow(row map[string]any) (models.EpisodicNode, error) {
	if row["created_at"] == nil {
		return models.EpisodicNode{}, rowShapeError(recordEpisodeNode, "created_at", nil, "the stored record has no creation timestamp and cannot be read as an episode")
	}
	createdAt, err := rowTime(row, "created_at", recordEpisodeNode)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	if row["valid_at"] == nil {
		return models.EpisodicNode{}, rowShapeError(recordEpisodeNode, "valid_at", nil, "the stored record has no reference timestamp and cannot be read as an episode")
	}
	validAt, err := rowTime(row, "valid_at", recordEpisodeNode)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	entityEdges, err := rowStringSlice(row, "entity_edges", recordEpisodeNode)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	source := models.SourceKind(rowString(row, "source"))
	switch source {
	case models.SourceMessage, models.SourceJSON, models.SourceText, models.SourceFactTriple:
	default:
		return models.EpisodicNode{}, rowShapeError(recordEpisodeNode, "source", row["source"], fmt.Sprintf(
			"source %q is not one of message, json, text, fact_triple; the stored record predates or bypasses the known kinds", source))
	}
	return models.EpisodicNode{
		UUID:              rowString(row, "uuid"),
		Name:              rowString(row, "name"),
		GroupID:           rowString(row, "group_id"),
		Content:           rowString(row, "content"),
		Source:            source,
		SourceDescription: rowString(row, "source_description"),
		ValidAt:           validAt,
		CreatedAt:         createdAt,
		EntityEdges:       entityEdges,
	}, nil
}

// communitiesFromRows converts read rows into community nodes.
func communitiesFromRows(rows []map[string]any) ([]models.CommunityNode, error) {
	nodes := make([]models.CommunityNode, 0, len(rows))
	for _, row := range rows {
		createdAt, err := rowTime(row, "created_at", recordCommunityNode)
		if err != nil {
			return nil, err
		}
		embedding, err := rowVector(row, "name_embedding", recordCommunityNode)
		if err != nil {
			return nil, err
		}
		nodes = append(nodes, models.CommunityNode{
			UUID:          rowString(row, "uuid"),
			Name:          rowString(row, "name"),
			GroupID:       rowString(row, "group_id"),
			Summary:       rowString(row, "summary"),
			NameEmbedding: embedding,
			CreatedAt:     createdAt,
		})
	}
	return nodes, nil
}

// sagasFromRows converts read rows into saga nodes.
func sagasFromRows(rows []map[string]any) ([]models.SagaNode, error) {
	nodes := make([]models.SagaNode, 0, len(rows))
	for _, row := range rows {
		node, err := sagaNodeFromRow(row)
		if err != nil {
			return nil, err
		}
		nodes = append(nodes, node)
	}
	return nodes, nil
}

// sagaNodeFromRow hydrates one saga record, including its optional summary
// watermarks.
func sagaNodeFromRow(row map[string]any) (models.SagaNode, error) {
	createdAt, err := rowTime(row, "created_at", recordSagaNode)
	if err != nil {
		return models.SagaNode{}, err
	}
	lastSummarizedAt, err := rowTimePtr(row, "last_summarized_at", recordSagaNode)
	if err != nil {
		return models.SagaNode{}, err
	}
	lastSummarizedValidAt, err := rowTimePtr(row, "last_summarized_episode_valid_at", recordSagaNode)
	if err != nil {
		return models.SagaNode{}, err
	}
	return models.SagaNode{
		UUID:                         rowString(row, "uuid"),
		Name:                         rowString(row, "name"),
		GroupID:                      rowString(row, "group_id"),
		Summary:                      rowString(row, "summary"),
		CreatedAt:                    createdAt,
		FirstEpisodeUUID:             rowString(row, "first_episode_uuid"),
		LastEpisodeUUID:              rowString(row, "last_episode_uuid"),
		LastSummarizedAt:             lastSummarizedAt,
		LastSummarizedEpisodeValidAt: lastSummarizedValidAt,
	}, nil
}

// sortUUIDsDesc sorts items by UUID descending with plain byte-wise string
// comparison, so "9" sorts after "10", and stays stable so equal UUIDs keep
// the partition-merge order they arrived in.
func sortUUIDsDesc[T any](items []T, uuid func(T) string) {
	slices.SortStableFunc(items, func(a, b T) int {
		return strings.Compare(uuid(b), uuid(a))
	})
}

// applyLimit truncates items to limit when limit is zero or positive. A
// negative limit means no limit; limit zero is a real zero-row request.
func applyLimit[T any](items []T, limit int) []T {
	if limit < 0 || len(items) <= limit {
		return items
	}
	return items[:limit]
}
