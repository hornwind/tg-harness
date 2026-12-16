// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package driver

import (
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// episodeHelperOps carries the moved episode-helper mechanics: the
// MENTIONS-based lookups, the per-node mention count, the hard deletes of
// the remove flow and the windowed episode retrieval. Every statement is
// fixed parameterized text dispatched through the shared view-gated path;
// the empty-input no-dispatch skips are part of the contract.
type episodeHelperOps struct{ pipelineOps }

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

const qMentionedNodesShared = `
MATCH (episode:Episodic)-[r:MENTIONS]->(n:Entity)
WHERE episode.uuid IN $uuids
AND episode.group_id = $group_id AND n.group_id = $group_id AND r.group_id = $group_id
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

const qNodeEpisodeCountShared = `
MATCH (e:Episodic)-[r:MENTIONS]->(n:Entity {uuid: $uuid})
WHERE e.group_id = $group_id AND n.group_id = $group_id AND r.group_id = $group_id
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

const qEpisodesByNodeShared = `
MATCH (e:Episodic)-[r:MENTIONS]->(n:Entity {uuid: $entity_node_uuid})
WHERE e.group_id = $group_id AND n.group_id = $group_id AND r.group_id = $group_id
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

const qDeleteEntityEdgesShared = `
MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER]->(m)
WHERE e.uuid IN $uuids AND e.group_id = $group_id
DELETE e`

// qDeleteEntityNodes hard-deletes entity nodes with their incident edges
// (entity_node_ops.py:131-145).
const qDeleteEntityNodes = `
MATCH (n:Entity)
WHERE n.uuid IN $uuids
DETACH DELETE n`

const qDeleteEntityNodesShared = `
MATCH (n:Entity)
WHERE n.uuid IN $uuids AND n.group_id = $group_id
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

const qDeleteEpisodeShared = `
MATCH (n {uuid: $uuid, group_id: $group_id})
WHERE n:Entity OR n:Episodic OR n:Community
OPTIONAL MATCH (n)-[r]-()
WHERE r.group_id = $group_id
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

const qRetrieveEpisodesSagaShared = `
MATCH (s:Saga {name: $saga_name, group_id: $group_id})-[r:HAS_EPISODE]->(e:Episodic)
WHERE e.valid_at <= $reference_time
AND e.group_id = $group_id AND r.group_id = $group_id%s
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

// MentionedNodes returns the entities the given episodes mention; an
// empty UUID list dispatches nothing and returns no nodes.
func (h episodeHelperOps) MentionedNodes(ctx context.Context, episodeUUIDs []string) ([]models.EntityNode, error) {
	if len(episodeUUIDs) == 0 {
		return nil, nil
	}
	query := qMentionedNodes
	params := map[string]any{"uuids": episodeUUIDs}
	if h.view.sharedKey() {
		query = qMentionedNodesShared
		params["group_id"] = h.view.GroupID()
	}
	rows, err := h.execViewQuery(ctx, "mentioned-nodes", query, params)
	if err != nil {
		return nil, err
	}
	nodes, err := pipelineEntityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError("mentioned-nodes", err)
	}
	return nodes, nil
}

// NodeEpisodeCount returns how many MENTIONS edges point at one entity.
// A missing count row is an inconsistent graph, reported as a query error
// with recovery guidance.
func (h episodeHelperOps) NodeEpisodeCount(ctx context.Context, nodeUUID string) (int, error) {
	const op = "node-episode-count"
	query := qNodeEpisodeCount
	params := map[string]any{"uuid": nodeUUID}
	if h.view.sharedKey() {
		query = qNodeEpisodeCountShared
		params["group_id"] = h.view.GroupID()
	}
	rows, err := h.execViewQuery(ctx, op, query, params)
	if err != nil {
		return 0, err
	}
	if len(rows) == 0 {
		return 0, grapherr.QueryError(op, fmt.Errorf(
			"the MENTIONS count query for entity %s returned no rows; the graph may be inconsistent. Re-run the removal or inspect the entity's mentions",
			nodeUUID))
	}
	count, err := pipelineRowInt(rows[0], "episode_count")
	if err != nil {
		return 0, grapherr.QueryError(op, err)
	}
	return count, nil
}

// EpisodesByNode returns the distinct episodes mentioning one entity, the
// input of that node's summary rebuild.
func (h episodeHelperOps) EpisodesByNode(ctx context.Context, nodeUUID string) ([]models.EpisodicNode, error) {
	const op = "episodes-by-node"
	query := qEpisodesByNode
	params := map[string]any{"entity_node_uuid": nodeUUID}
	if h.view.sharedKey() {
		query = qEpisodesByNodeShared
		params["group_id"] = h.view.GroupID()
	}
	rows, err := h.execViewQuery(ctx, op, query, params)
	if err != nil {
		return nil, err
	}
	episodes, err := pipelineEpisodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	return episodes, nil
}

// DeleteEntityEdges hard-deletes edges by UUID across the MENTIONS,
// RELATES_TO and HAS_MEMBER kinds; an empty UUID list is a no-op without
// dispatch, matching an empty IN-list match.
func (h episodeHelperOps) DeleteEntityEdges(ctx context.Context, uuids []string) error {
	if len(uuids) == 0 {
		return nil
	}
	query := qDeleteEntityEdges
	params := map[string]any{"uuids": uuids}
	if h.view.sharedKey() {
		query = qDeleteEntityEdgesShared
		params["group_id"] = h.view.GroupID()
	}
	_, err := h.execViewQuery(ctx, "delete-entity-edges", query, params)
	return err
}

// DeleteEntityNodes hard-deletes entity nodes with their incident edges;
// an empty UUID list is a no-op without dispatch.
func (h episodeHelperOps) DeleteEntityNodes(ctx context.Context, uuids []string) error {
	if len(uuids) == 0 {
		return nil
	}
	query := qDeleteEntityNodes
	params := map[string]any{"uuids": uuids}
	if h.view.sharedKey() {
		query = qDeleteEntityNodesShared
		params["group_id"] = h.view.GroupID()
	}
	_, err := h.execViewQuery(ctx, "delete-entity-nodes", query, params)
	return err
}

// DeleteEpisode dispatches the episode's detach delete.
func (h episodeHelperOps) DeleteEpisode(ctx context.Context, uuid string) error {
	query := qDeleteEpisode
	params := map[string]any{"uuid": uuid}
	if h.view.sharedKey() {
		query = qDeleteEpisodeShared
		params["group_id"] = h.view.GroupID()
	}
	_, err := h.execViewQuery(ctx, "delete-episode", query, params)
	return err
}

// RetrieveEpisodes returns the most recent episodes under the window
// filters, in chronological order: the query returns newest first and the
// result is reversed in place. A saga name scopes the window to that
// saga's episodes inside the bound group.
func (h episodeHelperOps) RetrieveEpisodes(ctx context.Context, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error) {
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
		if h.view.sharedKey() {
			query = fmt.Sprintf(qRetrieveEpisodesSagaShared, sourceClause)
		} else {
			query = fmt.Sprintf(qRetrieveEpisodesSaga, sourceClause)
		}
		params["saga_name"] = *saga
		params["group_id"] = h.view.GroupID()
	} else {
		query = fmt.Sprintf(qRetrieveEpisodesWindow, sourceClause)
		params["group_ids"] = []string{h.view.GroupID()}
	}
	rows, err := h.execViewQuery(ctx, op, query, params)
	if err != nil {
		return nil, err
	}
	episodes, err := pipelineEpisodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	// The query returns newest first; the documented contract is
	// chronological order, so reverse in place.
	slices.Reverse(episodes)
	return episodes, nil
}
