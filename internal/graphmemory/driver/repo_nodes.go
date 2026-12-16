package driver

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

const (
	opEntityNodeSave  = "entity-node-save"
	opEntityNodeGet   = "entity-node-get"
	opEpisodeSave     = "episode-save"
	opEpisodeGet      = "episode-get"
	opCommunitySave   = "community-save"
	opCommunityGet    = "community-get"
	opSagaSave        = "saga-save"
	opSagaGet         = "saga-get"
	kindEntityNode    = "entity node"
	kindEpisodeNode   = "episode node"
	kindCommunityNode = "community node"
	kindSagaNode      = "saga node"
)

// EntityNodes returns the entity node repository bound to this view's graph
// key.
func (v *GraphView) EntityNodes() *EntityNodeRepo {
	return &EntityNodeRepo{view: v, exec: clientExecutor{root: v.root}}
}

// Episodes returns the episodic node repository bound to this view.
func (v *GraphView) Episodes() *EpisodicNodeRepo {
	return &EpisodicNodeRepo{view: v, exec: clientExecutor{root: v.root}}
}

// Communities returns the community node repository bound to this view.
func (v *GraphView) Communities() *CommunityNodeRepo {
	return &CommunityNodeRepo{view: v, exec: clientExecutor{root: v.root}}
}

// Sagas returns the saga node repository bound to this view.
func (v *GraphView) Sagas() *SagaNodeRepo {
	return &SagaNodeRepo{view: v, exec: clientExecutor{root: v.root}}
}

// entityLabelExpr builds the colon-joined label chain of one entity node:
// the node's labels plus the implicit Entity label, deduplicated and sorted
// so the interpolated identifier is deterministic. Every label passes
// AssertLabel; values are never interpolated, identifiers only.
func entityLabelExpr(labels []string) (string, error) {
	chain := slices.Compact(slices.Sorted(slices.Values(append(slices.Clone(labels), "Entity"))))
	for _, label := range chain {
		if err := AssertLabel(label); err != nil {
			return "", err
		}
	}
	return strings.Join(chain, ":"), nil
}

// qEntityNodeSaveFmt writes one entity node through a single-element UNWIND
// so the node keeps its own label chain; a batch never shares one statement
// because it may mix labels. vecf32 wraps the embedding because a plain
// list property is stored but silently skipped by the vector index.
const qEntityNodeSaveFmt = `
UNWIND $nodes AS node
MERGE (n:Entity {uuid: node.uuid})
SET n:%s
SET n = node
WITH n, node
SET n.name_embedding = vecf32(node.name_embedding)
RETURN n.uuid AS uuid`

// qEntityNodeSaveFmtShared is the shared-key variant: the merge identity
// carries the row's group partition so the same UUID under the other logical
// group is a distinct node rather than an overwrite.
const qEntityNodeSaveFmtShared = `
UNWIND $nodes AS node
MERGE (n:Entity {uuid: node.uuid, group_id: node.group_id})
SET n:%s
SET n = node
WITH n, node
SET n.name_embedding = vecf32(node.name_embedding)
RETURN n.uuid AS uuid`

// qEntityNodeReturn is the entity node read projection. Custom attributes
// arrive as the flattened property map; labels(n) carries the implicit
// Entity label, which the converter strips.
const qEntityNodeReturn = `
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`

const (
	qEntityNodeByUUID  = `MATCH (n:Entity {uuid: $uuid})`
	qEntityNodeByUUIDs = `MATCH (n:Entity)
WHERE n.uuid IN $uuids`
	qEntityNodeByGroup = `MATCH (n:Entity)
WHERE n.group_id IN $group_ids`
)

const (
	qEntityNodeByUUIDShared  = `MATCH (n:Entity {uuid: $uuid, group_id: $group_id})`
	qEntityNodeByUUIDsShared = `MATCH (n:Entity)
WHERE n.uuid IN $uuids AND n.group_id = $group_id`
)

// qEpisodeSave persists a homogeneous episode batch through one UNWIND.
const qEpisodeSave = `
UNWIND $episodes AS episode
MERGE (n:Episodic {uuid: episode.uuid})
SET n = {uuid: episode.uuid, name: episode.name, group_id: episode.group_id, source_description: episode.source_description, source: episode.source, content: episode.content, entity_edges: episode.entity_edges, created_at: episode.created_at, valid_at: episode.valid_at}
RETURN n.uuid AS uuid`

const qEpisodeSaveShared = `
UNWIND $episodes AS episode
MERGE (n:Episodic {uuid: episode.uuid, group_id: episode.group_id})
SET n = {uuid: episode.uuid, name: episode.name, group_id: episode.group_id, source_description: episode.source_description, source: episode.source, content: episode.content, entity_edges: episode.entity_edges, created_at: episode.created_at, valid_at: episode.valid_at}
RETURN n.uuid AS uuid`

const qEpisodeReturn = `
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges`

const (
	qEpisodeByUUID  = `MATCH (e:Episodic {uuid: $uuid})`
	qEpisodeByUUIDs = `MATCH (e:Episodic)
WHERE e.uuid IN $uuids`
	qEpisodeByGroup = `MATCH (e:Episodic)
WHERE e.group_id IN $group_ids`
)

const (
	qEpisodeByUUIDShared  = `MATCH (e:Episodic {uuid: $uuid, group_id: $group_id})`
	qEpisodeByUUIDsShared = `MATCH (e:Episodic)
WHERE e.uuid IN $uuids AND e.group_id = $group_id`
)

// qCommunitySave writes one community node; its embedding is wrapped in
// vecf32 for vector-index visibility.
const qCommunitySave = `
MERGE (n:Community {uuid: $uuid})
SET n = {uuid: $uuid, name: $name, group_id: $group_id, summary: $summary, created_at: $created_at, name_embedding: vecf32($name_embedding)}
RETURN n.uuid AS uuid`

const qCommunitySaveShared = `
MERGE (n:Community {uuid: $uuid, group_id: $group_id})
SET n = {uuid: $uuid, name: $name, group_id: $group_id, summary: $summary, created_at: $created_at, name_embedding: vecf32($name_embedding)}
RETURN n.uuid AS uuid`

const qCommunityReturn = `
c.uuid AS uuid,
c.name AS name,
c.group_id AS group_id,
c.created_at AS created_at,
c.name_embedding AS name_embedding,
c.summary AS summary`

const (
	qCommunityByUUID  = `MATCH (c:Community {uuid: $uuid})`
	qCommunityByUUIDs = `MATCH (c:Community)
WHERE c.uuid IN $uuids`
	qCommunityByGroup = `MATCH (c:Community)
WHERE c.group_id IN $group_ids`
)

const (
	qCommunityByUUIDShared  = `MATCH (c:Community {uuid: $uuid, group_id: $group_id})`
	qCommunityByUUIDsShared = `MATCH (c:Community)
WHERE c.uuid IN $uuids AND c.group_id = $group_id`
)

// qSagaSave writes one saga node. The summarize watermarks stay null in v1;
// null map values remove the properties, matching the pinned write shape.
const qSagaSave = `
MERGE (n:Saga {uuid: $uuid})
SET n = {uuid: $uuid, name: $name, group_id: $group_id, created_at: $created_at, summary: $summary, first_episode_uuid: $first_episode_uuid, last_episode_uuid: $last_episode_uuid, last_summarized_at: $last_summarized_at, last_summarized_episode_valid_at: $last_summarized_episode_valid_at}
RETURN n.uuid AS uuid`

const qSagaSaveShared = `
MERGE (n:Saga {uuid: $uuid, group_id: $group_id})
SET n = {uuid: $uuid, name: $name, group_id: $group_id, created_at: $created_at, summary: $summary, first_episode_uuid: $first_episode_uuid, last_episode_uuid: $last_episode_uuid, last_summarized_at: $last_summarized_at, last_summarized_episode_valid_at: $last_summarized_episode_valid_at}
RETURN n.uuid AS uuid`

const qSagaReturn = `
s.uuid AS uuid,
s.name AS name,
s.group_id AS group_id,
s.created_at AS created_at,
s.summary AS summary,
s.first_episode_uuid AS first_episode_uuid,
s.last_episode_uuid AS last_episode_uuid,
s.last_summarized_at AS last_summarized_at,
s.last_summarized_episode_valid_at AS last_summarized_episode_valid_at`

const (
	qSagaByUUID  = `MATCH (s:Saga {uuid: $uuid})`
	qSagaByUUIDs = `MATCH (s:Saga)
WHERE s.uuid IN $uuids`
	qSagaByGroup = `MATCH (s:Saga)
WHERE s.group_id IN $group_ids`
)

const (
	qSagaByUUIDShared  = `MATCH (s:Saga {uuid: $uuid, group_id: $group_id})`
	qSagaByUUIDsShared = `MATCH (s:Saga)
WHERE s.uuid IN $uuids AND s.group_id = $group_id`
)

// nodeReadStatement selects the pinned read statement on dedicated keys and
// the partition-scoped variant on the shared key, binding $group_id there.
func nodeReadStatement(view *GraphView, params map[string]any, dedicated, shared, suffix string) string {
	if !view.sharedKey() {
		return dedicated + suffix
	}
	params["group_id"] = view.groupID
	return shared + suffix
}

// EntityNodeRepo persists Entity nodes. Each node is written by its own
// statement carrying that node's full colon-joined label chain; batches
// never collapse into one shared UNWIND because they may mix labels.
//
// No concurrency guard exists for two savers racing on the same UUID: the
// store's last write wins, matching the pinned behavior.
type EntityNodeRepo struct {
	view *GraphView
	exec statementExecutor
}

// SaveBatch prevalidates the whole batch (identifiers, labels, attribute
// shapes, vector dimensions), then fully prepares every row (load, additive
// merge, encode, parameter conversion) before writing one statement per
// node: a value that survives prevalidation's shape check but fails
// parameter conversion rejects the whole batch with zero writes dispatched,
// never after earlier rows already auto-committed. Attribute persistence is
// load-existing-then-additive-merge on the prepare path: base fields are
// written from the incoming node, custom attributes merge into the stored
// set (new keys added, repeated scalars taking the incoming value, explicit
// nil removing a stored property, same-type scalar arrays unioned, an
// attribute named like a base field never persisted). Rows repeating a UUID
// merge in submission order: each row prepares against the merged state the
// earlier same-UUID row staged, so the batch ends in the state sequential
// Save calls would produce (duplicate UUIDs stay valid; the later row's
// full replace loses nothing the earlier row added). A later database
// failure mid-batch can still leave earlier nodes written; only validation
// is front-loaded. An empty batch is a no-op.
func (r *EntityNodeRepo) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	if err := prevalidateEntityNodes(nodes, r.view.root.cfg.VectorDimension); err != nil {
		return err
	}
	for _, node := range nodes {
		if err := r.view.validateRowGroupID(opEntityNodeSave, kindEntityNode, node.GroupID); err != nil {
			return err
		}
	}
	// staged holds each node identity's merged attributes as the batch has
	// prepared it so far, so a repeated identity merges against the earlier
	// row's result instead of re-reading the same pre-batch state. The group
	// partition is part of the identity.
	type nodeIdentity struct {
		groupID string
		uuid    string
	}
	staged := make(map[nodeIdentity]models.Attributes, len(nodes))
	prepared := make([]preparedNode, 0, len(nodes))
	for _, node := range nodes {
		key := nodeIdentity{groupID: node.GroupID, uuid: node.UUID}
		prior, seen := staged[key]
		if !seen {
			existing, err := r.findByUUID(ctx, node.UUID)
			if err != nil {
				return err
			}
			prior = existing.Attributes
		}
		p, merged, err := r.prepareMerged(node, prior)
		if err != nil {
			return err
		}
		staged[key] = merged
		prepared = append(prepared, p)
	}
	for _, p := range prepared {
		if _, err := execStatement(ctx, r.view, r.exec, opEntityNodeSave, p.query, p.params); err != nil {
			return err
		}
	}
	return nil
}

// Save persists one entity node; it is a single-element SaveBatch.
func (r *EntityNodeRepo) Save(ctx context.Context, node models.EntityNode) error {
	return r.SaveBatch(ctx, []models.EntityNode{node})
}

// MergeAttributesAdditive validates the node through the same batch rules
// as SaveBatch (UUID, labels, attribute shapes, vector dimension), then
// loads the stored attributes of the node's UUID and re-saves the node with
// the merged set: base fields come from the passed node, stored attribute
// keys keep their values when the incoming set omits them, repeated scalars
// take the incoming value, arrays are unioned, new keys are added, and an
// explicit nil removes the stored property. SaveBatch runs this routine for
// every node; it stays callable on its own for update paths.
func (r *EntityNodeRepo) MergeAttributesAdditive(ctx context.Context, node models.EntityNode) error {
	if err := prevalidateEntityNodes([]models.EntityNode{node}, r.view.root.cfg.VectorDimension); err != nil {
		return err
	}
	if err := r.view.validateRowGroupID(opEntityNodeSave, kindEntityNode, node.GroupID); err != nil {
		return err
	}
	return r.saveMerged(ctx, node)
}

// preparedNode is one entity node fully converted to its dispatchable
// statement: query text and final parameter map. Every rejection the
// load-merge-encode pipeline can raise has already happened by the time a
// prepared node exists.
type preparedNode struct {
	query  string
	params map[string]any
}

// saveMerged performs the load-merge-write of one entity node. A missing
// stored node is not an error: the merge then starts from an empty set.
func (r *EntityNodeRepo) saveMerged(ctx context.Context, node models.EntityNode) error {
	existing, err := r.findByUUID(ctx, node.UUID)
	if err != nil {
		return err
	}
	prepared, _, err := r.prepareMerged(node, existing.Attributes)
	if err != nil {
		return err
	}
	_, err = execStatement(ctx, r.view, r.exec, opEntityNodeSave, prepared.query, prepared.params)
	return err
}

// prepareMerged runs the merge-encode pipeline of one entity node against
// prior, the node's stored attribute set (or, for a repeated UUID inside
// one batch, the merged set an earlier row already staged for that UUID),
// up to its final statement without writing, so a batch can reject on any
// row's conversion failure before its first write is dispatched. The merged
// set returns with the statement for the batch loop to stage.
func (r *EntityNodeRepo) prepareMerged(node models.EntityNode, prior models.Attributes) (preparedNode, models.Attributes, error) {
	merged, err := mergeAdditive(prior, node.Attributes, nodeBaseKeys, kindEntityNode)
	if err != nil {
		return preparedNode{}, nil, err
	}
	encoded, err := EncodeProperties(merged)
	if err != nil {
		return preparedNode{}, nil, err
	}
	row := map[string]any{
		"uuid":           stripNUL(node.UUID),
		"name":           stripNUL(node.Name),
		"name_embedding": node.NameEmbedding,
		"group_id":       stripNUL(node.GroupID),
		"summary":        stripNUL(node.Summary),
		"created_at":     utils.FormatPythonISO(node.CreatedAt),
	}
	for key, value := range encoded {
		if !slices.Contains(nodeBaseKeys, key) {
			row[key] = value
		}
	}
	labelExpr, err := entityLabelExpr(node.Labels)
	if err != nil {
		return preparedNode{}, nil, err
	}
	params, err := clientParams(map[string]any{"nodes": []any{row}})
	if err != nil {
		return preparedNode{}, nil, err
	}
	queryFormat := qEntityNodeSaveFmt
	if r.view.sharedKey() {
		queryFormat = qEntityNodeSaveFmtShared
	}
	return preparedNode{query: fmt.Sprintf(queryFormat, labelExpr), params: params}, merged, nil
}

// GetByUUID returns exactly one entity node; a missing UUID is an error
// carrying recovery guidance, never a zero value.
func (r *EntityNodeRepo) GetByUUID(ctx context.Context, uuid string) (models.EntityNode, error) {
	if uuid == "" {
		return models.EntityNode{}, emptyUUIDError(opEntityNodeGet, kindEntityNode)
	}
	params := map[string]any{"uuid": uuid}
	query := nodeReadStatement(r.view, params, qEntityNodeByUUID, qEntityNodeByUUIDShared, fmt.Sprintf("\nRETURN%s", qEntityNodeReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opEntityNodeGet, query, params)
	if err != nil {
		return models.EntityNode{}, err
	}
	nodes, err := entityNodesFromRows(rows)
	if err != nil {
		return models.EntityNode{}, err
	}
	if len(nodes) == 0 {
		return models.EntityNode{}, notFoundError(opEntityNodeGet, kindEntityNode, uuid)
	}
	return nodes[0], nil
}

// GetByUUIDs returns the entity nodes for the given UUIDs. The UUID list is
// passed through verbatim, duplicates included (the server matches each
// node once), and an empty result is tolerated: absent UUIDs yield fewer
// nodes, not an error.
func (r *EntityNodeRepo) GetByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error) {
	if err := requireUUIDs(uuids, kindEntityNode); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	params := map[string]any{"uuids": uuids}
	query := nodeReadStatement(r.view, params, qEntityNodeByUUIDs, qEntityNodeByUUIDsShared, fmt.Sprintf("\nRETURN%s", qEntityNodeReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opEntityNodeGet, query, params)
	if err != nil {
		return nil, err
	}
	return entityNodesFromRows(rows)
}

// GetByGroupIDs reads entity nodes across the supplied group IDs: each group
// ID resolves to its own graph key, per-key results merge in group order,
// the merged slice sorts by UUID descending with plain byte-wise string
// comparison, and the limit is applied in package code. A negative limit
// means no limit; empty results are tolerated.
func (r *EntityNodeRepo) GetByGroupIDs(ctx context.Context, groupIDs []string, limit int) ([]models.EntityNode, error) {
	var merged []models.EntityNode
	collect := func(rows []map[string]any) error {
		nodes, err := entityNodesFromRows(rows)
		if err != nil {
			return err
		}
		merged = append(merged, nodes...)
		return nil
	}
	if err := forEachGroupKey(ctx, r.view.root, r.exec, opEntityNodeGet, groupIDs, limit,
		func(query string) string {
			return fmt.Sprintf("%s\nRETURN%s\nORDER BY n.uuid DESC%s", qEntityNodeByGroup, qEntityNodeReturn, query)
		},
		collect); err != nil {
		return nil, err
	}
	sortUUIDsDesc(merged, func(n models.EntityNode) string { return n.UUID })
	return applyLimit(merged, limit), nil
}

// findByUUID is the tolerant internal lookup backing the additive merge.
func (r *EntityNodeRepo) findByUUID(ctx context.Context, uuid string) (models.EntityNode, error) {
	params := map[string]any{"uuid": uuid}
	query := nodeReadStatement(r.view, params, qEntityNodeByUUID, qEntityNodeByUUIDShared, fmt.Sprintf("\nRETURN%s", qEntityNodeReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opEntityNodeGet, query, params)
	if err != nil {
		return models.EntityNode{}, err
	}
	nodes, err := entityNodesFromRows(rows)
	if err != nil {
		return models.EntityNode{}, err
	}
	if len(nodes) == 0 {
		return models.EntityNode{}, nil
	}
	return nodes[0], nil
}

// EpisodicNodeRepo persists Episodic nodes. Episode batches are homogeneous
// and share one UNWIND statement. The re-add get-or-update primitive lives
// on the edge repository because it is an episode-plus-mentions operation.
type EpisodicNodeRepo struct {
	view *GraphView
	exec statementExecutor
}

// SaveBatch prevalidates the whole batch, then writes it as one UNWIND
// statement. Zero statements are dispatched when validation fails. An empty
// batch is a no-op.
func (r *EpisodicNodeRepo) SaveBatch(ctx context.Context, episodes []models.EpisodicNode) error {
	if err := prevalidateEpisodes(episodes); err != nil {
		return err
	}
	for _, episode := range episodes {
		if err := r.view.validateRowGroupID(opEpisodeSave, kindEpisodeNode, episode.GroupID); err != nil {
			return err
		}
	}
	if len(episodes) == 0 {
		return nil
	}
	rows := make([]any, len(episodes))
	for i, episode := range episodes {
		rows[i] = map[string]any{
			"uuid":               stripNUL(episode.UUID),
			"name":               stripNUL(episode.Name),
			"group_id":           stripNUL(episode.GroupID),
			"source_description": stripNUL(episode.SourceDescription),
			"source":             string(episode.Source),
			"content":            stripNUL(episode.Content),
			"entity_edges":       stringListParam(episode.EntityEdges),
			"created_at":         utils.FormatPythonISO(episode.CreatedAt),
			"valid_at":           utils.FormatPythonISO(episode.ValidAt),
		}
	}
	params, err := clientParams(map[string]any{"episodes": rows})
	if err != nil {
		return err
	}
	query := qEpisodeSave
	if r.view.sharedKey() {
		query = qEpisodeSaveShared
	}
	_, err = execStatement(ctx, r.view, r.exec, opEpisodeSave, query, params)
	return err
}

// Save persists one episodic node; it is a single-element SaveBatch.
func (r *EpisodicNodeRepo) Save(ctx context.Context, episode models.EpisodicNode) error {
	return r.SaveBatch(ctx, []models.EpisodicNode{episode})
}

// findByUUID is the tolerant lookup backing the get-or-update primitive.
// A missing episode returns the zero value and false, not an error.
func (r *EpisodicNodeRepo) findByUUID(ctx context.Context, uuid string) (models.EpisodicNode, bool, error) {
	params := map[string]any{"uuid": uuid}
	query := nodeReadStatement(r.view, params, qEpisodeByUUID, qEpisodeByUUIDShared, fmt.Sprintf("\nRETURN%s", qEpisodeReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opEpisodeGet, query, params)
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

// CommunityNodeRepo persists Community nodes, one statement per node.
type CommunityNodeRepo struct {
	view *GraphView
	exec statementExecutor
}

// SaveBatch prevalidates the whole batch (identifiers, vector dimensions),
// then writes one statement per node. Zero statements are dispatched when
// validation fails. An empty batch is a no-op.
func (r *CommunityNodeRepo) SaveBatch(ctx context.Context, nodes []models.CommunityNode) error {
	if err := prevalidateCommunities(nodes, r.view.root.cfg.VectorDimension); err != nil {
		return err
	}
	for _, node := range nodes {
		if err := r.view.validateRowGroupID(opCommunitySave, kindCommunityNode, node.GroupID); err != nil {
			return err
		}
	}
	for _, node := range nodes {
		if err := r.save(ctx, node); err != nil {
			return err
		}
	}
	return nil
}

// Save persists one community node; it is a single-element SaveBatch.
func (r *CommunityNodeRepo) Save(ctx context.Context, node models.CommunityNode) error {
	return r.SaveBatch(ctx, []models.CommunityNode{node})
}

func (r *CommunityNodeRepo) save(ctx context.Context, node models.CommunityNode) error {
	params, err := clientParams(map[string]any{
		"uuid":           stripNUL(node.UUID),
		"name":           stripNUL(node.Name),
		"group_id":       stripNUL(node.GroupID),
		"summary":        stripNUL(node.Summary),
		"name_embedding": node.NameEmbedding,
		"created_at":     utils.FormatPythonISO(node.CreatedAt),
	})
	if err != nil {
		return err
	}
	query := qCommunitySave
	if r.view.sharedKey() {
		query = qCommunitySaveShared
	}
	_, err = execStatement(ctx, r.view, r.exec, opCommunitySave, query, params)
	return err
}

// GetByUUID returns exactly one community node; a missing UUID is an error.
func (r *CommunityNodeRepo) GetByUUID(ctx context.Context, uuid string) (models.CommunityNode, error) {
	if uuid == "" {
		return models.CommunityNode{}, emptyUUIDError(opCommunityGet, kindCommunityNode)
	}
	params := map[string]any{"uuid": uuid}
	query := nodeReadStatement(r.view, params, qCommunityByUUID, qCommunityByUUIDShared, fmt.Sprintf("\nRETURN%s", qCommunityReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opCommunityGet, query, params)
	if err != nil {
		return models.CommunityNode{}, err
	}
	nodes, err := communitiesFromRows(rows)
	if err != nil {
		return models.CommunityNode{}, err
	}
	if len(nodes) == 0 {
		return models.CommunityNode{}, notFoundError(opCommunityGet, kindCommunityNode, uuid)
	}
	return nodes[0], nil
}

// GetByUUIDs returns the community nodes for the given UUIDs, tolerating
// absent UUIDs and an empty list.
func (r *CommunityNodeRepo) GetByUUIDs(ctx context.Context, uuids []string) ([]models.CommunityNode, error) {
	if err := requireUUIDs(uuids, kindCommunityNode); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	params := map[string]any{"uuids": uuids}
	query := nodeReadStatement(r.view, params, qCommunityByUUIDs, qCommunityByUUIDsShared, fmt.Sprintf("\nRETURN%s", qCommunityReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opCommunityGet, query, params)
	if err != nil {
		return nil, err
	}
	return communitiesFromRows(rows)
}

// GetByGroupIDs reads community nodes across the group IDs' graph keys with
// the shared merge, descending UUID sort and package-side limit. Empty
// results are tolerated.
func (r *CommunityNodeRepo) GetByGroupIDs(ctx context.Context, groupIDs []string, limit int) ([]models.CommunityNode, error) {
	var merged []models.CommunityNode
	collect := func(rows []map[string]any) error {
		nodes, err := communitiesFromRows(rows)
		if err != nil {
			return err
		}
		merged = append(merged, nodes...)
		return nil
	}
	if err := forEachGroupKey(ctx, r.view.root, r.exec, opCommunityGet, groupIDs, limit,
		func(query string) string {
			return fmt.Sprintf("%s\nRETURN%s\nORDER BY c.uuid DESC%s", qCommunityByGroup, qCommunityReturn, query)
		},
		collect); err != nil {
		return nil, err
	}
	sortUUIDsDesc(merged, func(n models.CommunityNode) string { return n.UUID })
	return applyLimit(merged, limit), nil
}

// SagaNodeRepo persists Saga nodes, one statement per node.
type SagaNodeRepo struct {
	view *GraphView
	exec statementExecutor
}

// SaveBatch prevalidates the whole batch, then writes one statement per
// node. Zero statements are dispatched when validation fails. An empty batch
// is a no-op.
func (r *SagaNodeRepo) SaveBatch(ctx context.Context, nodes []models.SagaNode) error {
	if err := prevalidateSagas(nodes); err != nil {
		return err
	}
	for _, node := range nodes {
		if err := r.view.validateRowGroupID(opSagaSave, kindSagaNode, node.GroupID); err != nil {
			return err
		}
	}
	for _, node := range nodes {
		if err := r.save(ctx, node); err != nil {
			return err
		}
	}
	return nil
}

// Save persists one saga node; it is a single-element SaveBatch.
func (r *SagaNodeRepo) Save(ctx context.Context, node models.SagaNode) error {
	return r.SaveBatch(ctx, []models.SagaNode{node})
}

func (r *SagaNodeRepo) save(ctx context.Context, node models.SagaNode) error {
	params, err := clientParams(map[string]any{
		"uuid":                             stripNUL(node.UUID),
		"name":                             stripNUL(node.Name),
		"group_id":                         stripNUL(node.GroupID),
		"summary":                          stripNUL(node.Summary),
		"first_episode_uuid":               stripNUL(node.FirstEpisodeUUID),
		"last_episode_uuid":                stripNUL(node.LastEpisodeUUID),
		"created_at":                       utils.FormatPythonISO(node.CreatedAt),
		"last_summarized_at":               isoOrNull(node.LastSummarizedAt),
		"last_summarized_episode_valid_at": isoOrNull(node.LastSummarizedEpisodeValidAt),
	})
	if err != nil {
		return err
	}
	query := qSagaSave
	if r.view.sharedKey() {
		query = qSagaSaveShared
	}
	_, err = execStatement(ctx, r.view, r.exec, opSagaSave, query, params)
	return err
}

// GetByUUID returns exactly one saga node; a missing UUID is an error.
func (r *SagaNodeRepo) GetByUUID(ctx context.Context, uuid string) (models.SagaNode, error) {
	if uuid == "" {
		return models.SagaNode{}, emptyUUIDError(opSagaGet, kindSagaNode)
	}
	params := map[string]any{"uuid": uuid}
	query := nodeReadStatement(r.view, params, qSagaByUUID, qSagaByUUIDShared, fmt.Sprintf("\nRETURN%s", qSagaReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opSagaGet, query, params)
	if err != nil {
		return models.SagaNode{}, err
	}
	nodes, err := sagasFromRows(rows)
	if err != nil {
		return models.SagaNode{}, err
	}
	if len(nodes) == 0 {
		return models.SagaNode{}, notFoundError(opSagaGet, kindSagaNode, uuid)
	}
	return nodes[0], nil
}

// GetByUUIDs returns the saga nodes for the given UUIDs, tolerating absent
// UUIDs and an empty list.
func (r *SagaNodeRepo) GetByUUIDs(ctx context.Context, uuids []string) ([]models.SagaNode, error) {
	if err := requireUUIDs(uuids, kindSagaNode); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	params := map[string]any{"uuids": uuids}
	query := nodeReadStatement(r.view, params, qSagaByUUIDs, qSagaByUUIDsShared, fmt.Sprintf("\nRETURN%s", qSagaReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opSagaGet, query, params)
	if err != nil {
		return nil, err
	}
	return sagasFromRows(rows)
}

// GetByGroupIDs reads saga nodes across the group IDs' graph keys with the
// shared merge, descending UUID sort and package-side limit. Empty results
// are tolerated.
func (r *SagaNodeRepo) GetByGroupIDs(ctx context.Context, groupIDs []string, limit int) ([]models.SagaNode, error) {
	var merged []models.SagaNode
	collect := func(rows []map[string]any) error {
		nodes, err := sagasFromRows(rows)
		if err != nil {
			return err
		}
		merged = append(merged, nodes...)
		return nil
	}
	if err := forEachGroupKey(ctx, r.view.root, r.exec, opSagaGet, groupIDs, limit,
		func(query string) string {
			return fmt.Sprintf("%s\nRETURN%s\nORDER BY s.uuid DESC%s", qSagaByGroup, qSagaReturn, query)
		},
		collect); err != nil {
		return nil, err
	}
	sortUUIDsDesc(merged, func(n models.SagaNode) string { return n.UUID })
	return applyLimit(merged, limit), nil
}

// forEachGroupKey runs one grouped read per group ID against that group's
// own graph key, in input order, so the caller's collect callback sees
// per-group rows in group order. Each group's statement passes through that
// key's readiness gate before dispatch; the per-graph LIMIT rides the query
// when limit is zero or positive, and the caller applies the final merged
// limit itself. An empty group list issues no statements.
func forEachGroupKey(
	ctx context.Context,
	root *Root,
	exec statementExecutor,
	op string,
	groupIDs []string,
	limit int,
	compose func(limitClause string) string,
	collect func(rows []map[string]any) error,
) error {
	if err := validateGroupIDs(groupIDs); err != nil {
		return err
	}
	for _, groupID := range groupIDs {
		params := map[string]any{"group_ids": []string{groupID}}
		limitClause := ""
		if limit >= 0 {
			params["limit"] = limit
			limitClause = "\nLIMIT $limit"
		}
		view := groupView(root, groupID)
		rows, err := execStatement(ctx, view, exec, op, compose(limitClause), params)
		if err != nil {
			return err
		}
		if err := collect(rows); err != nil {
			return err
		}
	}
	return nil
}

// isoOrNull renders an optional datetime: present values become Python-ISO
// strings, nil becomes the NullValue sentinel, which the parameter boundary
// turns into the null that removes the property.
func isoOrNull(t *time.Time) any {
	if t == nil {
		return NullValue{}
	}
	return utils.FormatPythonISO(*t)
}

// emptyUUIDError rejects an empty UUID before any dispatch.
func emptyUUIDError(op, kind string) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"cannot look up a %s by an empty UUID; supply the UUID of the record to read",
		kind,
	))
}

// GetByUUID returns exactly one episodic node; a missing UUID is an error.
func (r *EpisodicNodeRepo) GetByUUID(ctx context.Context, uuid string) (models.EpisodicNode, error) {
	if uuid == "" {
		return models.EpisodicNode{}, emptyUUIDError(opEpisodeGet, kindEpisodeNode)
	}
	episode, found, err := r.findByUUID(ctx, uuid)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	if !found {
		return models.EpisodicNode{}, notFoundError(opEpisodeGet, kindEpisodeNode, uuid)
	}
	return episode, nil
}

// GetByUUIDs returns the episodic nodes for the given UUIDs, tolerating
// absent UUIDs and an empty list.
func (r *EpisodicNodeRepo) GetByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error) {
	if err := requireUUIDs(uuids, kindEpisodeNode); err != nil {
		return nil, err
	}
	if len(uuids) == 0 {
		return nil, nil
	}
	params := map[string]any{"uuids": uuids}
	query := nodeReadStatement(r.view, params, qEpisodeByUUIDs, qEpisodeByUUIDsShared, fmt.Sprintf("\nRETURN DISTINCT%s", qEpisodeReturn))
	rows, err := execStatement(ctx, r.view, r.exec, opEpisodeGet, query, params)
	if err != nil {
		return nil, err
	}
	return episodesFromRows(rows)
}

// GetByGroupIDs reads episodic nodes across the group IDs' graph keys with
// the shared merge, descending UUID sort and package-side limit. Empty
// results are tolerated.
func (r *EpisodicNodeRepo) GetByGroupIDs(ctx context.Context, groupIDs []string, limit int) ([]models.EpisodicNode, error) {
	var merged []models.EpisodicNode
	collect := func(rows []map[string]any) error {
		episodes, err := episodesFromRows(rows)
		if err != nil {
			return err
		}
		merged = append(merged, episodes...)
		return nil
	}
	if err := forEachGroupKey(ctx, r.view.root, r.exec, opEpisodeGet, groupIDs, limit,
		func(query string) string {
			return fmt.Sprintf("%s\nRETURN DISTINCT%s\nORDER BY uuid DESC%s", qEpisodeByGroup, qEpisodeReturn, query)
		},
		collect); err != nil {
		return nil, err
	}
	sortUUIDsDesc(merged, func(n models.EpisodicNode) string { return n.UUID })
	return applyLimit(merged, limit), nil
}

// prevalidateEntityNodes validates a complete batch before the first
// statement: non-empty UUIDs, safe labels, flat attribute shapes and
// exact-dimension finite name embeddings. One invalid node rejects the
// whole batch with zero statements dispatched.
func prevalidateEntityNodes(nodes []models.EntityNode, dim int) error {
	for i, node := range nodes {
		if node.UUID == "" {
			return batchValidationError(opEntityNodeSave, i, kindEntityNode, "the UUID is empty; generate a UUID before saving")
		}
		if err := models.ValidateAttributes(node.Attributes); err != nil {
			return batchValidationError(opEntityNodeSave, i, kindEntityNode, err.Error())
		}
		for _, label := range node.Labels {
			if err := AssertLabel(label); err != nil {
				return batchValidationError(opEntityNodeSave, i, kindEntityNode, fmt.Sprintf("label rejected: %v", err))
			}
		}
		if err := embedder.CheckStored(node.NameEmbedding, dim); err != nil {
			return batchValidationError(opEntityNodeSave, i, kindEntityNode, fmt.Sprintf("name_embedding rejected: %v", err))
		}
	}
	return nil
}

// prevalidateEpisodes validates a complete episode batch before the first
// statement. created_at and valid_at are required: the read side rejects
// records missing them, so the write side refuses to produce one.
func prevalidateEpisodes(episodes []models.EpisodicNode) error {
	for i, episode := range episodes {
		if episode.UUID == "" {
			return batchValidationError(opEpisodeSave, i, kindEpisodeNode, "the UUID is empty; generate a UUID before saving")
		}
		switch episode.Source {
		case models.SourceMessage, models.SourceJSON, models.SourceText, models.SourceFactTriple:
		default:
			return batchValidationError(opEpisodeSave, i, kindEpisodeNode, fmt.Sprintf(
				"source %q is not one of message, json, text, fact_triple; set a known source kind", episode.Source))
		}
		if episode.CreatedAt.IsZero() {
			return batchValidationError(opEpisodeSave, i, kindEpisodeNode, "created_at is zero; set the creation timestamp before saving")
		}
		if episode.ValidAt.IsZero() {
			return batchValidationError(opEpisodeSave, i, kindEpisodeNode, "valid_at is zero; set the reference timestamp before saving")
		}
	}
	return nil
}

func prevalidateCommunities(nodes []models.CommunityNode, dim int) error {
	for i, node := range nodes {
		if node.UUID == "" {
			return batchValidationError(opCommunitySave, i, kindCommunityNode, "the UUID is empty; generate a UUID before saving")
		}
		if err := embedder.CheckStored(node.NameEmbedding, dim); err != nil {
			return batchValidationError(opCommunitySave, i, kindCommunityNode, fmt.Sprintf("name_embedding rejected: %v", err))
		}
	}
	return nil
}

func prevalidateSagas(nodes []models.SagaNode) error {
	for i, node := range nodes {
		if node.UUID == "" {
			return batchValidationError(opSagaSave, i, kindSagaNode, "the UUID is empty; generate a UUID before saving")
		}
	}
	return nil
}

// batchValidationError names the offending item so the caller can fix one
// node without re-validating the whole batch mentally.
func batchValidationError(op string, index int, kind, problem string) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"batch rejected before any write: %s at index %d: %s. Fix the item and resubmit the batch; nothing was written",
		kind, index, problem,
	))
}

// entityNodesFromRows converts read rows into entity nodes.
func entityNodesFromRows(rows []map[string]any) ([]models.EntityNode, error) {
	nodes := make([]models.EntityNode, 0, len(rows))
	for _, row := range rows {
		node, err := entityNodeFromRow(row)
		if err != nil {
			return nil, err
		}
		nodes = append(nodes, node)
	}
	return nodes, nil
}

func entityNodeFromRow(row map[string]any) (models.EntityNode, error) {
	attributes, err := DecodeProperties(rowMap(row, "attributes"))
	if err != nil {
		return models.EntityNode{}, err
	}
	createdAt, err := rowTime(row, "created_at", kindEntityNode)
	if err != nil {
		return models.EntityNode{}, err
	}
	labels, err := rowStringSlice(row, "labels")
	if err != nil {
		return models.EntityNode{}, err
	}
	// labels(n) carries the implicit Entity label plus any legacy
	// group-scoped label; the model keeps only the node's own labels.
	dynamic := fmt.Sprintf("Entity_%s", strings.ReplaceAll(rowStringDefault(row, "group_id"), "-", ""))
	own := make([]string, 0, len(labels))
	for _, label := range labels {
		if label != "Entity" && label != dynamic {
			own = append(own, label)
		}
	}
	return models.EntityNode{
		UUID:       rowStringDefault(row, "uuid"),
		Name:       rowStringDefault(row, "name"),
		Summary:    rowStringDefault(row, "summary"),
		GroupID:    rowStringDefault(row, "group_id"),
		Labels:     own,
		Attributes: attributes,
		CreatedAt:  createdAt,
	}, nil
}

func episodesFromRows(rows []map[string]any) ([]models.EpisodicNode, error) {
	episodes := make([]models.EpisodicNode, 0, len(rows))
	for _, row := range rows {
		episode, err := episodeFromRow(row)
		if err != nil {
			return nil, err
		}
		episodes = append(episodes, episode)
	}
	return episodes, nil
}

func episodeFromRow(row map[string]any) (models.EpisodicNode, error) {
	// The read side mirrors the pinned parser: a record missing created_at
	// or valid_at cannot become an episode and fails the read loudly.
	createdAt, err := rowTime(row, "created_at", kindEpisodeNode)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	if row["created_at"] == nil {
		return models.EpisodicNode{}, rowShapeError(kindEpisodeNode, "created_at", nil, "the stored record has no creation timestamp and cannot be read as an episode")
	}
	validAt, err := rowTime(row, "valid_at", kindEpisodeNode)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	if row["valid_at"] == nil {
		return models.EpisodicNode{}, rowShapeError(kindEpisodeNode, "valid_at", nil, "the stored record has no reference timestamp and cannot be read as an episode")
	}
	entityEdges, err := rowStringSlice(row, "entity_edges")
	if err != nil {
		return models.EpisodicNode{}, err
	}
	source := models.SourceKind(rowStringDefault(row, "source"))
	switch source {
	case models.SourceMessage, models.SourceJSON, models.SourceText, models.SourceFactTriple:
	default:
		return models.EpisodicNode{}, rowShapeError(kindEpisodeNode, "source", row["source"], fmt.Sprintf(
			"source %q is not one of message, json, text, fact_triple; the stored record predates or bypasses the known kinds", source))
	}
	return models.EpisodicNode{
		UUID:              rowStringDefault(row, "uuid"),
		Name:              rowStringDefault(row, "name"),
		GroupID:           rowStringDefault(row, "group_id"),
		Content:           rowStringDefault(row, "content"),
		Source:            source,
		SourceDescription: rowStringDefault(row, "source_description"),
		ValidAt:           validAt,
		CreatedAt:         createdAt,
		EntityEdges:       entityEdges,
	}, nil
}

func communitiesFromRows(rows []map[string]any) ([]models.CommunityNode, error) {
	nodes := make([]models.CommunityNode, 0, len(rows))
	for _, row := range rows {
		createdAt, err := rowTime(row, "created_at", kindCommunityNode)
		if err != nil {
			return nil, err
		}
		embedding, err := rowVector(row, "name_embedding", kindCommunityNode)
		if err != nil {
			return nil, err
		}
		nodes = append(nodes, models.CommunityNode{
			UUID:          rowStringDefault(row, "uuid"),
			Name:          rowStringDefault(row, "name"),
			GroupID:       rowStringDefault(row, "group_id"),
			Summary:       rowStringDefault(row, "summary"),
			NameEmbedding: embedding,
			CreatedAt:     createdAt,
		})
	}
	return nodes, nil
}

func sagasFromRows(rows []map[string]any) ([]models.SagaNode, error) {
	nodes := make([]models.SagaNode, 0, len(rows))
	for _, row := range rows {
		createdAt, err := rowTime(row, "created_at", kindSagaNode)
		if err != nil {
			return nil, err
		}
		lastSummarizedAt, err := rowTimePtr(row, "last_summarized_at", kindSagaNode)
		if err != nil {
			return nil, err
		}
		lastSummarizedValidAt, err := rowTimePtr(row, "last_summarized_episode_valid_at", kindSagaNode)
		if err != nil {
			return nil, err
		}
		nodes = append(nodes, models.SagaNode{
			UUID:                         rowStringDefault(row, "uuid"),
			Name:                         rowStringDefault(row, "name"),
			GroupID:                      rowStringDefault(row, "group_id"),
			Summary:                      rowStringDefault(row, "summary"),
			CreatedAt:                    createdAt,
			FirstEpisodeUUID:             rowStringDefault(row, "first_episode_uuid"),
			LastEpisodeUUID:              rowStringDefault(row, "last_episode_uuid"),
			LastSummarizedAt:             lastSummarizedAt,
			LastSummarizedEpisodeValidAt: lastSummarizedValidAt,
		})
	}
	return nodes, nil
}

// rowMap returns the column as a map; a missing column yields an empty map
// so property-map decoding sees no custom attributes.
func rowMap(row map[string]any, key string) map[string]any {
	if value, ok := row[key].(map[string]any); ok {
		return value
	}
	return map[string]any{}
}

// rowStringDefault returns the column as a string, empty when absent.
func rowStringDefault(row map[string]any, key string) string {
	if value, ok := row[key].(string); ok {
		return value
	}
	return ""
}

// rowStringSlice converts a column of strings; a missing column yields nil.
func rowStringSlice(row map[string]any, key string) ([]string, error) {
	raw, present := row[key]
	if !present || raw == nil {
		return nil, nil
	}
	items, ok := raw.([]any)
	if !ok {
		return nil, rowShapeError("record", key, raw, "expected a list of strings")
	}
	out := make([]string, len(items))
	for i, item := range items {
		text, ok := item.(string)
		if !ok {
			return nil, rowShapeError("record", key, item, "expected every list element to be a string")
		}
		out[i] = text
	}
	return out, nil
}

// rowVector decodes a stored vector column (the community name embedding)
// into the model's []float32. The pinned client hands a vecf32 property
// back as []float32, []float64 or a numeric []any depending on the reply
// shape; an absent or null column stays nil. Dimension and finiteness are
// enforced on save, so the read only rejects shapes that cannot be a
// vector at all instead of re-validating stored values.
func rowVector(row map[string]any, key, kind string) ([]float32, error) {
	raw := row[key]
	if raw == nil {
		return nil, nil //nolint:nilnil // an absent or null column is the valid no-vector result
	}
	switch typed := raw.(type) {
	case []float32:
		return typed, nil
	case []float64:
		out := make([]float32, len(typed))
		for i, value := range typed {
			out[i] = float32(value)
		}
		return out, nil
	case []any:
		out := make([]float32, len(typed))
		for i, element := range typed {
			value, ok := element.(float64)
			if !ok {
				return nil, rowShapeError(kind, key, element, "expected every vector element to be a number")
			}
			out[i] = float32(value)
		}
		return out, nil
	default:
		return nil, rowShapeError(kind, key, raw, "expected a stored float vector")
	}
}

// rowTime parses a required datetime column stored as a Python-ISO string.
func rowTime(row map[string]any, key, kind string) (time.Time, error) {
	raw := row[key]
	if raw == nil {
		return time.Time{}, nil
	}
	text, ok := raw.(string)
	if !ok {
		return time.Time{}, rowShapeError(kind, key, raw, "expected a stored ISO datetime string")
	}
	parsed, err := utils.ParseFlexible(text)
	if err != nil {
		return time.Time{}, rowShapeError(kind, key, raw, "the stored value is not a parseable ISO datetime")
	}
	return parsed, nil
}

// rowTimePtr parses an optional datetime column: absent or null stays nil.
func rowTimePtr(row map[string]any, key, kind string) (*time.Time, error) {
	raw := row[key]
	if raw == nil {
		return nil, nil //nolint:nilnil // an absent or null column is the nil no-value result
	}
	parsed, err := rowTime(row, key, kind)
	if err != nil {
		return nil, err
	}
	return &parsed, nil
}

// rowShapeError reports an unexpected value shape in a decoded record.
func rowShapeError(kind, key string, value any, problem string) error {
	return grapherr.NewValidationError("decode-record", fmt.Sprintf(
		"cannot decode %s record column %q (value %T): %s. The stored record does not match the expected shape; inspect the graph directly if this persists",
		kind, key, value, problem,
	))
}
