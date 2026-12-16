package driver

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// pipelineOps is the shared base of the moved pipeline mechanics: one root
// connection plus the graph view the operations are bound to. Every
// statement is fixed parameterized text dispatched through the view-gated
// path below; the view's group identifier supplies every in-query group
// value, so the bound scope selects both the graph key and the group
// filtering. The pinned client's parameter conversion (ToParams) runs here
// directly, NOT clientParams: the pipeline queries carry no UNWIND rows.
type pipelineOps struct {
	root *Root
	view *GraphView
}

// execViewQuery is the shared dispatch path of the fixed pipeline queries:
// cancellation check, readiness gate on the bound view, parameter
// conversion, then one raw statement through the root driver.
func (o pipelineOps) execViewQuery(ctx context.Context, op, query string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(op, err)
	}
	if err := o.view.EnsureReady(ctx); err != nil {
		return nil, err
	}
	converted, err := ToParams(params)
	if err != nil {
		return nil, err
	}
	return o.root.Execute(ctx, o.view.GraphKey(), query, converted)
}

// lookupOps carries the moved store lookups the extraction pipeline needs
// beyond the typed repositories: the prior-episode context window, the
// exact-name node lookup and the saga lookups.
type lookupOps struct{ pipelineOps }

const qPriorEpisodes = `
MATCH (e:Episodic)
WHERE e.valid_at <= $reference_time
AND e.group_id IN $group_ids
AND e.source = $source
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

const qNodesByNames = `
MATCH (n:Entity)
WHERE n.group_id IN $group_ids
AND n.name IN $names
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`

const qSagaByName = `
MATCH (s:Saga {name: $name, group_id: $group_id})
RETURN s.uuid AS uuid, s.name AS name, s.group_id AS group_id, s.created_at AS created_at,
s.first_episode_uuid AS first_episode_uuid, s.last_episode_uuid AS last_episode_uuid`

const qSagaPreviousEpisode = `
MATCH (s:Saga {uuid: $saga_uuid})-[:HAS_EPISODE]->(e:Episodic)
WHERE e.uuid <> $current_episode_uuid
RETURN e.uuid AS uuid
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT 1`

const qSagaPreviousEpisodeShared = `
MATCH (s:Saga {uuid: $saga_uuid, group_id: $group_id})-[r:HAS_EPISODE]->(e:Episodic)
WHERE e.uuid <> $current_episode_uuid
AND e.group_id = $group_id AND r.group_id = $group_id
RETURN e.uuid AS uuid
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT 1`

// PriorEpisodes returns the prior-episode window of one source at or
// before the reference time, newest first, then reversed in place into the
// chronological order the pipeline consumes.
func (o lookupOps) PriorEpisodes(ctx context.Context, reference time.Time, source models.SourceKind, limit int) ([]models.EpisodicNode, error) {
	const op = "prior-episodes"
	rows, err := o.execViewQuery(ctx, op, qPriorEpisodes, map[string]any{
		"reference_time": utils.FormatPythonISO(reference),
		"group_ids":      []string{o.view.GroupID()},
		"source":         string(source),
		"num_episodes":   limit,
	})
	if err != nil {
		return nil, err
	}
	episodes, err := pipelineEpisodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	// The query returns newest first; the pipeline consumes chronological
	// order, so reverse in place.
	slices.Reverse(episodes)
	return episodes, nil
}

// NodesByNames looks up entity nodes by exact name inside the bound scope.
// Names are deduplicated and sorted before dispatch; an empty set skips
// the query.
func (o lookupOps) NodesByNames(ctx context.Context, names []string) ([]models.EntityNode, error) {
	const op = "nodes-by-names"
	unique := make([]string, 0, len(names))
	for _, name := range names {
		if name != "" && !slices.Contains(unique, name) {
			unique = append(unique, name)
		}
	}
	slices.Sort(unique)
	if len(unique) == 0 {
		return nil, nil
	}
	rows, err := o.execViewQuery(ctx, op, qNodesByNames, map[string]any{
		"names":     unique,
		"group_ids": []string{o.view.GroupID()},
	})
	if err != nil {
		return nil, err
	}
	nodes, err := pipelineEntityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	return nodes, nil
}

// SagaByName returns the saga node of one name inside the bound scope; a
// missing name reports found=false, and only the first row decodes.
func (o lookupOps) SagaByName(ctx context.Context, name string) (models.SagaNode, bool, error) {
	const op = "saga-by-name"
	rows, err := o.execViewQuery(ctx, op, qSagaByName, map[string]any{
		"name":     name,
		"group_id": o.view.GroupID(),
	})
	if err != nil {
		return models.SagaNode{}, false, err
	}
	if len(rows) == 0 {
		return models.SagaNode{}, false, nil
	}
	row := rows[0]
	createdAt, err := pipelineRowTime(row, "created_at")
	if err != nil {
		return models.SagaNode{}, false, grapherr.QueryError(op, err)
	}
	return models.SagaNode{
		UUID:             rowStringDefault(row, "uuid"),
		GroupID:          rowStringDefault(row, "group_id"),
		Name:             rowStringDefault(row, "name"),
		CreatedAt:        createdAt,
		FirstEpisodeUUID: rowStringDefault(row, "first_episode_uuid"),
		LastEpisodeUUID:  rowStringDefault(row, "last_episode_uuid"),
	}, true, nil
}

// SagaPreviousEpisode returns the episode UUID the saga chain links before
// the given current episode, newest first; found=false when the chain
// carries none.
func (o lookupOps) SagaPreviousEpisode(ctx context.Context, sagaUUID, currentEpisodeUUID string) (string, bool, error) {
	const op = "saga-previous-episode"
	query := qSagaPreviousEpisode
	params := map[string]any{
		"saga_uuid":            sagaUUID,
		"current_episode_uuid": currentEpisodeUUID,
	}
	if o.view.sharedKey() {
		query = qSagaPreviousEpisodeShared
		params["group_id"] = o.view.GroupID()
	}
	rows, err := o.execViewQuery(ctx, op, query, params)
	if err != nil {
		return "", false, err
	}
	if len(rows) == 0 {
		return "", false, nil
	}
	return rowStringDefault(rows[0], "uuid"), true, nil
}

// Row decoding for the moved pipeline queries. The pinned client returns
// scalar properties, string lists for array properties and ISO strings for
// datetimes; timestamps parse through the shared flexible parser. These
// decoders keep the pipeline paths' historical wording, which differs from
// the typed repositories' record decoders.

func pipelineEpisodesFromRows(rows []map[string]any) ([]models.EpisodicNode, error) {
	episodes := make([]models.EpisodicNode, 0, len(rows))
	for i, row := range rows {
		createdAt, err := pipelineRowTime(row, "created_at")
		if err != nil {
			return nil, fmt.Errorf("episode row %d: %s", i, err.Error())
		}
		validAt, err := pipelineRowTime(row, "valid_at")
		if err != nil {
			return nil, fmt.Errorf("episode row %d: %s", i, err.Error())
		}
		entityEdges, err := pipelineRowStringList(row, "entity_edges")
		if err != nil {
			return nil, fmt.Errorf("episode row %d: %s", i, err.Error())
		}
		episodes = append(episodes, models.EpisodicNode{
			UUID:              rowStringDefault(row, "uuid"),
			GroupID:           rowStringDefault(row, "group_id"),
			Name:              rowStringDefault(row, "name"),
			Content:           rowStringDefault(row, "content"),
			Source:            models.SourceKind(rowStringDefault(row, "source")),
			SourceDescription: rowStringDefault(row, "source_description"),
			ValidAt:           validAt,
			CreatedAt:         createdAt,
			EntityEdges:       entityEdges,
		})
	}
	return episodes, nil
}

func pipelineEntityNodesFromRows(rows []map[string]any) ([]models.EntityNode, error) {
	nodes := make([]models.EntityNode, 0, len(rows))
	for i, row := range rows {
		createdAt, err := pipelineRowTime(row, "created_at")
		if err != nil {
			return nil, fmt.Errorf("entity node row %d: %s", i, err.Error())
		}
		labels, err := pipelineRowStringList(row, "labels")
		if err != nil {
			return nil, fmt.Errorf("entity node row %d: %s", i, err.Error())
		}
		// labels(n) carries the implicit Entity label plus any legacy
		// group-scoped label; the model keeps only the node's own labels.
		own := make([]string, 0, len(labels))
		dynamic := fmt.Sprintf("Entity_%s", strings.ReplaceAll(rowStringDefault(row, "group_id"), "-", ""))
		for _, label := range labels {
			if label != "Entity" && label != dynamic {
				own = append(own, label)
			}
		}
		attributes, err := DecodeProperties(rowMap(row, "attributes"))
		if err != nil {
			return nil, fmt.Errorf("entity node row %d: %s", i, err.Error())
		}
		nodes = append(nodes, models.EntityNode{
			UUID:       rowStringDefault(row, "uuid"),
			GroupID:    rowStringDefault(row, "group_id"),
			Name:       rowStringDefault(row, "name"),
			Summary:    rowStringDefault(row, "summary"),
			Labels:     own,
			Attributes: attributes,
			CreatedAt:  createdAt,
		})
	}
	return nodes, nil
}

func pipelineRowTime(row map[string]any, column string) (time.Time, error) {
	switch value := row[column].(type) {
	case string:
		parsed, err := utils.ParseFlexible(value)
		if err != nil {
			return time.Time{}, fmt.Errorf("column %q holds timestamp %q the parser rejects", column, value)
		}
		return parsed, nil
	case nil:
		return time.Time{}, fmt.Errorf("column %q is missing", column)
	default:
		return time.Time{}, fmt.Errorf("column %q is %T, not a timestamp string", column, value)
	}
}

func pipelineRowStringList(row map[string]any, column string) ([]string, error) {
	switch value := row[column].(type) {
	case nil:
		return nil, nil
	case []any:
		out := make([]string, 0, len(value))
		for i, item := range value {
			text, ok := item.(string)
			if !ok {
				return nil, fmt.Errorf("column %q element %d is %T, not a string", column, i, item)
			}
			out = append(out, text)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("column %q is %T, not a list", column, value)
	}
}
