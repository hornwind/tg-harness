package bolt

import (
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Operations and record names of the fact projection.
const (
	opFactConsistency = "validate-fact-projections"
	recordProjection  = "fact projection"
)

// factRelationParam is the relationship type whose canonical records own a
// projection. It travels as a parameter so no statement carries an
// interpolated type name.
const factRelationParam = string(relRelatesTo)

// qFactEntityEdgeSave writes one entity edge batch and the projection each
// edge derives, through one UNWIND and one server-side unit. The edge merge
// keeps the complete identity, the projection merge keeps the same identity in
// the same partition, and the projection property set is rebuilt from the
// canonical edge, so a projection can never grow a field the edge does not
// carry.
const qFactEntityEdgeSave = `
UNWIND $entity_edges AS edge
MATCH (source:Entity {uuid: edge.source_node_uuid, group_id: edge.group_id})
MATCH (target:Entity {uuid: edge.target_node_uuid, group_id: edge.group_id})
MERGE (source)-[r:RELATES_TO {uuid: edge.uuid, group_id: edge.group_id}]->(target)
SET r = edge
MERGE (f:GraphMemoryFact {uuid: r.uuid, group_id: r.group_id})
SET f = {uuid: r.uuid, group_id: r.group_id, source_node_uuid: source.uuid, target_node_uuid: target.uuid, name: r.name, fact: r.fact}
RETURN r.uuid AS uuid`

// qFactCount counts the projection records of one partition, so the operator
// inventory reports the derived population next to the domain counts.
const qFactCount = `
MATCH (f:GraphMemoryFact {group_id: $group_id})
RETURN count(f) AS total`

// qFactProjectionState reads the stored projection records of the requested
// identities: one row per identity with its record count, its widest label
// count, its incident relationship count and the copied endpoint fields. The
// caller decides the verdict, so the statement carries evidence only.
const qFactProjectionState = `
UNWIND $projections AS p
OPTIONAL MATCH (f:GraphMemoryFact {uuid: p.uuid, group_id: p.group_id})
OPTIONAL MATCH (f)-[r]-()
WITH p, f, count(r) AS incidents
WITH p.uuid AS uuid, p.group_id AS group_id,
     count(f) AS copies,
     max(size(labels(f))) AS label_count,
     sum(incidents) AS incidents,
     collect(f.source_node_uuid)[0] AS source_node_uuid,
     collect(f.target_node_uuid)[0] AS target_node_uuid
RETURN uuid, group_id, copies, label_count, incidents, source_node_uuid, target_node_uuid`

// qFactEdgeDelete removes one selected set of canonical fact edges together
// with the projections that mirror them, and refuses the whole set when any
// targeted projection is duplicated, ambiguously labeled or non-isolated.
// Nothing is mutated outside the allowed arm.
const qFactEdgeDelete = `
OPTIONAL MATCH (f:GraphMemoryFact {group_id: $group_id})
WHERE f.uuid IN $uuids
OPTIONAL MATCH (f)-[fr]-()
WITH f.uuid AS uuid, collect(DISTINCT f) AS copies, count(fr) AS incidents
WITH collect({uuid: uuid, node: copies[0], copies: size(copies),
              labels: size(labels(copies[0])), incidents: incidents}) AS raw
WITH [p IN raw WHERE p.uuid IS NOT NULL] AS projections,
     all(p IN raw WHERE p.uuid IS NULL
         OR (p.copies = 1 AND p.labels = 1 AND p.incidents = 0)) AS projection_safe
OPTIONAL MATCH (a:Entity {group_id: $group_id})-[e:RELATES_TO {group_id: $group_id}]->(b:Entity {group_id: $group_id})
WHERE e.uuid IN $uuids
WITH projections, projection_safe, collect(e) AS edges
FOREACH (edge IN CASE WHEN projection_safe THEN edges ELSE [] END | DELETE edge)
FOREACH (p IN CASE WHEN projection_safe THEN projections ELSE [] END | DETACH DELETE p.node)
RETURN size(edges) AS edges, projection_safe AS allowed`

// qFactGuardedNodeDeleteFmt is the projection-aware form of the guarded node
// destructive statement. It keeps the domain ownership gate untouched and adds
// the projection half: the projections of the RELATES_TO relationships the
// deletion removes are inspected for duplication, kind ambiguity and incident
// relationships, and one verdict folds both halves. The UUID is bound before
// the FOREACH because reading a property of a detached node answers null.
const qFactGuardedNodeDeleteFmt = `
MATCH %s
OPTIONAL MATCH (n)-[r]-()
WITH n, [rel IN collect(r) WHERE rel IS NOT NULL] AS incident
WITH n.uuid AS uuid, n AS node,
     [rel_uuid IN [rel IN incident | rel.uuid] WHERE rel_uuid IS NOT NULL] AS edge_uuids,
     [rel_uuid IN [rel IN incident WHERE type(rel) = $fact_relation | rel.uuid] WHERE rel_uuid IS NOT NULL] AS fact_uuids,
     all(rel IN incident
         WHERE type(rel) IN $owned_types
           AND rel.group_id = $group_id
           AND startNode(rel).group_id = $group_id
           AND endNode(rel).group_id = $group_id
           AND any(label IN labels(startNode(rel)) WHERE label IN $owned_labels)
           AND any(label IN labels(endNode(rel)) WHERE label IN $owned_labels)) AS safe
WITH collect({uuid: uuid, node: node, safe: safe, edge_uuids: edge_uuids, fact_uuids: fact_uuids}) AS targets
WITH targets,
     all(target IN targets WHERE target.safe) AS domain_safe,
     reduce(acc = [], target IN targets | acc + target.fact_uuids) AS fact_uuids
OPTIONAL MATCH (f:GraphMemoryFact {group_id: $group_id})
WHERE f.uuid IN fact_uuids
OPTIONAL MATCH (f)-[fr]-()
WITH targets, domain_safe, f.uuid AS fact_uuid, collect(DISTINCT f) AS copies, count(fr) AS incidents
WITH targets, domain_safe,
     collect({uuid: fact_uuid, node: copies[0], copies: size(copies),
              labels: size(labels(copies[0])), incidents: incidents}) AS raw
WITH targets,
     [p IN raw WHERE p.uuid IS NOT NULL] AS projections,
     domain_safe AND all(p IN raw WHERE p.uuid IS NULL
                         OR (p.copies = 1 AND p.labels = 1 AND p.incidents = 0)) AS allowed
UNWIND targets AS target
FOREACH (ignored IN CASE WHEN allowed THEN [1] ELSE [] END | DETACH DELETE target.node)
FOREACH (p IN CASE WHEN allowed THEN projections ELSE [] END | DETACH DELETE p.node)
RETURN target.uuid AS uuid, target.safe AS safe, target.edge_uuids AS edge_uuids, allowed AS allowed`

// factGuardedNodeDeleteStatement derives the projection-aware guarded
// statement of one node kind.
func factGuardedNodeDeleteStatement(kind nodeKind) (string, bool) {
	match, ok := guardedNodeMatchByKind[kind]
	if !ok {
		return "", false
	}
	return fmt.Sprintf(qFactGuardedNodeDeleteFmt, match), true
}

// qFactEdgePageFmt reads one deterministic page of one partition's canonical
// fact edges with their stored endpoints, which is what the sweep needs to
// build its complete guard-key set before it touches anything.
const qFactEdgePageFmt = `
MATCH (a:Entity {group_id: $group_id})-[e:RELATES_TO {group_id: $group_id}]->(b:Entity {group_id: $group_id})
RETURN e.uuid AS uuid, a.uuid AS source_node_uuid, b.uuid AS target_node_uuid
ORDER BY e.uuid ASC
LIMIT %d`

// qFactEdgeRevalidate re-reads the selected identities after their guard keys
// are held, so a sweep deletes exactly the rows it revalidated and never a
// page-sized snapshot taken before the locks.
const qFactEdgeRevalidate = `
MATCH (a:Entity {group_id: $group_id})-[e:RELATES_TO {group_id: $group_id}]->(b:Entity {group_id: $group_id})
WHERE e.uuid IN $uuids
RETURN e.uuid AS uuid, a.uuid AS source_node_uuid, b.uuid AS target_node_uuid`

// qFactOrphanPageFmt reads one page of projections that have no canonical edge
// in their own partition, so the orphan sweep never selects a paired record.
const qFactOrphanPageFmt = `
MATCH (f:GraphMemoryFact {group_id: $group_id})
OPTIONAL MATCH (:Entity {group_id: $group_id})-[e:RELATES_TO {uuid: f.uuid, group_id: $group_id}]->(:Entity {group_id: $group_id})
WITH f, e
WHERE e IS NULL
WITH f.uuid AS uuid ORDER BY uuid ASC LIMIT %d
RETURN uuid`

// qFactOrphanDelete removes one selected set of orphan projections, proving
// within the mutation itself that each identity is the single projection label,
// still has no canonical edge and no incident relationship. A set that fails the
// proof is refused whole, so a record no write or read path would accept is
// never deleted behind the operator's back.
const qFactOrphanDelete = `
UNWIND $projections AS p
OPTIONAL MATCH (f:GraphMemoryFact {uuid: p.uuid, group_id: $group_id})
OPTIONAL MATCH (f)-[ir]-()
WITH p, f, count(DISTINCT ir) AS incidents
OPTIONAL MATCH (:Entity {group_id: $group_id})-[e:RELATES_TO {uuid: p.uuid, group_id: $group_id}]->(:Entity {group_id: $group_id})
WITH p, f, incidents, count(DISTINCT e) AS edges
WITH p.uuid AS uuid, $group_id AS group_id, collect(DISTINCT f) AS copies,
     max(incidents) AS incidents, max(edges) AS edges
WITH collect({uuid: uuid, node: copies[0], copies: size(copies),
              labels: size(labels(copies[0])), incidents: incidents, edges: edges}) AS raw
WITH [p IN raw WHERE p.copies > 0] AS projections,
     all(p IN raw WHERE p.copies = 0
         OR (p.copies = 1 AND p.labels = 1 AND p.incidents = 0 AND p.edges = 0)) AS projection_safe
FOREACH (p IN CASE WHEN projection_safe THEN projections ELSE [] END | DETACH DELETE p.node)
RETURN size(projections) AS selected, projection_safe AS allowed`

// qFactEdgeConsistency is the edge-side half of the readiness check: it counts
// the canonical fact edges whose projection is missing, ambiguously labeled,
// non-isolated or does not copy the edge's endpoints and text. It carries no
// partition predicate on purpose, so the explicit empty partition and every
// stored partition are covered by one read.
const qFactEdgeConsistency = `
MATCH (a:Entity)-[e:RELATES_TO]->(b:Entity)
OPTIONAL MATCH (f:GraphMemoryFact {uuid: e.uuid, group_id: e.group_id})
OPTIONAL MATCH (f)-[fr]-()
WITH a, b, e, f, count(fr) AS incidents
RETURN sum(CASE WHEN f IS NULL THEN 1 ELSE 0 END) AS missing,
       sum(CASE WHEN f IS NOT NULL AND size(labels(f)) <> 1 THEN 1 ELSE 0 END) AS ambiguous,
       sum(CASE WHEN f IS NOT NULL AND incidents > 0 THEN 1 ELSE 0 END) AS nonisolated,
       sum(CASE WHEN f IS NOT NULL
                 AND (coalesce(f.source_node_uuid, '') <> a.uuid
                   OR coalesce(f.target_node_uuid, '') <> b.uuid
                   OR coalesce(f.name, '') <> coalesce(e.name, '')
                   OR coalesce(f.fact, '') <> coalesce(e.fact, ''))
                THEN 1 ELSE 0 END) AS stale`

// qFactProjectionConsistency is the projection-side half of the readiness
// check: it counts identities stored more than once and, for the records the
// edge-side read never reaches because they have no canonical edge, the
// orphaned, ambiguous and non-isolated defects. A record that does have an edge
// is judged by the edge-side read alone, so no defect is counted twice.
const qFactProjectionConsistency = `
MATCH (f:GraphMemoryFact)
OPTIONAL MATCH (f)-[ir]-()
WITH f, count(DISTINCT ir) AS incidents
WITH f, incidents, size(labels(f)) AS label_count
OPTIONAL MATCH (:Entity {group_id: f.group_id})-[e:RELATES_TO {uuid: f.uuid, group_id: f.group_id}]->(:Entity {group_id: f.group_id})
WITH f, incidents, label_count, count(DISTINCT e) AS edges
WITH f.uuid AS uuid, f.group_id AS group_id, count(*) AS copies,
     sum(CASE WHEN label_count = 1 THEN 0 ELSE 1 END) AS ambiguous_copies,
     sum(CASE WHEN incidents > 0 THEN 1 ELSE 0 END) AS nonisolated_copies,
     sum(edges) AS total_edges
RETURN sum(CASE WHEN total_edges = 0 THEN 1 ELSE 0 END) AS orphaned,
       sum(CASE WHEN copies > 1 THEN 1 ELSE 0 END) AS duplicated,
       sum(CASE WHEN total_edges = 0 AND ambiguous_copies > 0 THEN 1 ELSE 0 END) AS ambiguous,
       sum(CASE WHEN total_edges = 0 AND nonisolated_copies > 0 THEN 1 ELSE 0 END) AS nonisolated`

// projectionState is one requested projection identity's stored state. A
// projection is sound only as a single record with the one projection label and
// no incident relationship.
type projectionState struct {
	uuid       string
	groupID    string
	copies     int
	labelCount int
	incidents  int
}

// sound reports whether the stored state is exactly one isolated projection
// record.
func (p projectionState) sound() bool {
	return p.copies == 1 && p.labelCount == 1 && p.incidents == 0
}

// projectionStates reads the stored state of the given identities. The map is
// keyed by identity; a requested identity with no stored projection is present
// with a zero record count, so a caller never mistakes absence for a read it
// did not get.
func (s *Store) projectionStates(ctx context.Context, op string, keys []relKey) (map[relKey]projectionState, error) {
	unique := dedupeRelKeys(keys)
	if len(unique) == 0 {
		return map[relKey]projectionState{}, nil
	}
	rows, err := s.query(ctx, op, qFactProjectionState, map[string]any{"projections": projectionPayload(unique)})
	if err != nil {
		return nil, err
	}
	states := make(map[relKey]projectionState, len(unique))
	for _, row := range rows {
		state, err := projectionStateFromRow(row)
		if err != nil {
			return nil, err
		}
		states[projectionIdentity(state.groupID, state.uuid)] = state
	}
	return states, nil
}

// projectionStateFromRow decodes one stored projection state row.
func projectionStateFromRow(row map[string]any) (projectionState, error) {
	copies, err := rowCount(row, "copies", recordProjection)
	if err != nil {
		return projectionState{}, err
	}
	incidents, err := rowCount(row, "incidents", recordProjection)
	if err != nil {
		return projectionState{}, err
	}
	labelCount, present, err := rowNullableCount(row, "label_count", recordProjection)
	if err != nil {
		return projectionState{}, err
	}
	if !present && copies > 0 {
		return projectionState{}, rowShapeError(recordProjection, "label_count", row["label_count"],
			"a stored projection record always reports its label count")
	}
	return projectionState{
		uuid:       rowString(row, "uuid"),
		groupID:    rowString(row, "group_id"),
		copies:     copies,
		labelCount: labelCount,
		incidents:  incidents,
	}, nil
}

// validateProjections rejects the whole unit before any write when a targeted
// projection is stored more than once, carries a label besides the projection
// label, or has an incident relationship. An absent projection is accepted:
// the save creates it, and the destructive paths have nothing to remove.
func (s *Store) validateProjections(ctx context.Context, op string, keys []relKey) error {
	states, err := s.projectionStates(ctx, op, keys)
	if err != nil {
		return err
	}
	for _, key := range dedupeRelKeys(keys) {
		state, found := states[key]
		if !found || state.copies == 0 || state.sound() {
			continue
		}
		return projectionRefusal(op, key, state)
	}
	return nil
}

// projectionRefusal reports one unsound stored projection. The detail names the
// defect and the repair, because the operator has to act on the stored graph
// directly: this adapter never repairs a projection automatically.
func projectionRefusal(op string, key relKey, state projectionState) error {
	var defect string
	switch {
	case state.copies > 1:
		defect = fmt.Sprintf("%d projection records share this identity", state.copies)
	case state.labelCount != 1:
		defect = fmt.Sprintf("the projection record carries %d labels instead of the single %s label", state.labelCount, factProjectionLabel)
	default:
		defect = fmt.Sprintf("the projection record has %d incident relationships instead of none", state.incidents)
	}
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"the unit was refused before any write: the %s mirroring %s is not a sound projection, because %s. Repair that identity by hand - remove the extra records or labels and the incident relationships, or delete the projection so the next save recreates it - then retry; nothing was written",
		factProjectionLabel, key.describe(), defect))
}

// projectionPayload renders the identity payload of one projection set.
func projectionPayload(keys []relKey) []any {
	payload := make([]any, len(keys))
	for i, key := range keys {
		payload[i] = map[string]any{"uuid": key.uuid, "group_id": key.groupID}
	}
	return payload
}

// dedupeRelKeys removes repeated identities while keeping the first occurrence
// order, so a batch reads and reports each identity once.
func dedupeRelKeys(keys []relKey) []relKey {
	seen := make(map[relKey]struct{}, len(keys))
	out := make([]relKey, 0, len(keys))
	for _, key := range keys {
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, key)
	}
	return out
}

// collapsePreparedEdges keeps one prepared row per relationship identity: the
// last row the prepare loop produced for it, at the position of its first
// occurrence. The staged attribute map already carries the union of every
// repeated row, so the last row also carries the final base fields; sending the
// earlier rows as well would let the server's row order decide which values and
// which derived projection survive.
func collapsePreparedEdges(edges []models.EntityEdge, prepared []any) []any {
	first := make(map[relKey]int, len(edges))
	out := make([]any, 0, len(edges))
	for i, edge := range edges {
		key := projectionIdentity(edge.GroupID, edge.UUID)
		if at, seen := first[key]; seen {
			out[at] = prepared[i]
			continue
		}
		first[key] = len(out)
		out = append(out, prepared[i])
	}
	return out
}

// factEdgeIdentities renders the projection identities of one fact edge set.
func factEdgeIdentities(rows []relRow) []relKey {
	keys := make([]relKey, len(rows))
	for i, row := range rows {
		keys[i] = projectionIdentity(row.groupID, row.uuid)
	}
	return keys
}

// sweepFactEdges deletes every canonical fact edge of one partition in bounded
// pages, coupling each page with its projections.
//
// Each page is discovered read-only, then the complete key set of the page (the
// relationship identities and both endpoints) is held, the selected identities
// are revalidated, and only that revalidated set is deleted. The page is never
// widened after the locks, and a page that turns out to have vanished is simply
// rescanned, so an interrupted sweep resumes where it stopped.
func (s *Store) sweepFactEdges(ctx context.Context, op, partition string) error {
	for {
		if err := ctx.Err(); err != nil {
			return grapherr.NewCancelledError(op, err)
		}
		page, err := s.factEdgePage(ctx, op, partition)
		if err != nil {
			return err
		}
		if len(page) == 0 {
			return nil
		}
		if err := s.deleteFactEdgePage(ctx, op, partition, page); err != nil {
			return err
		}
	}
}

// factEdgePage reads one deterministic page of the partition's canonical fact
// edges with the endpoints they store.
func (s *Store) factEdgePage(ctx context.Context, op, partition string) ([]relRow, error) {
	rows, err := s.query(ctx, op, fmt.Sprintf(qFactEdgePageFmt, deleteSweepPage),
		map[string]any{"group_id": partition})
	if err != nil {
		return nil, err
	}
	return factEdgeRows(rows, partition), nil
}

// deleteFactEdgePage holds one page's complete guard-key set, revalidates the
// selected identities and deletes exactly that set with its projections.
func (s *Store) deleteFactEdgePage(ctx context.Context, op, partition string, page []relRow) error {
	keys := edgeGuardKeys(relRelatesTo, page)
	s.guard.Lock(keys...)
	defer s.guard.Unlock(keys...)

	selected, err := s.revalidateFactEdges(ctx, op, partition, page)
	if err != nil {
		return err
	}
	if len(selected) == 0 {
		return nil
	}
	matched, err := s.deleteFactEdges(ctx, op, partition, selected)
	if err != nil {
		return err
	}
	if matched != len(selected) {
		// The page is re-read from the top on every iteration, so a statement
		// that reports success without removing the rows it selected would make
		// the sweep spin forever. Reporting it is the only honest outcome: the
		// caller learns the page did not progress instead of waiting.
		return grapherr.NewValidationError(op, fmt.Sprintf(
			"the fact sweep of group partition %q selected %d relationships and the guarded statement matched %d of them: the page did not progress, so the sweep stops instead of repeating it. The completed pages stay deleted. Inspect the stored relationships of this partition directly, correct what the statement could not match, then re-invoke the deletion",
			partition, len(selected), matched))
	}
	return nil
}

// revalidateFactEdges re-reads the selected identities after their locks are
// held. An identity that disappeared is dropped, because it is already gone; an
// identity whose endpoint pair changed is a stored invariant violation and stops
// the sweep instead of deleting a relationship the page did not describe.
func (s *Store) revalidateFactEdges(ctx context.Context, op, partition string, page []relRow) ([]relRow, error) {
	uuids := make([]string, len(page))
	for i, row := range page {
		uuids[i] = row.uuid
	}
	rows, err := s.query(ctx, op, qFactEdgeRevalidate, map[string]any{"group_id": partition, "uuids": uuids})
	if err != nil {
		return nil, err
	}
	stored := factEdgeRows(rows, partition)
	current := make(map[string]endpointPair, len(stored))
	for _, row := range stored {
		current[row.uuid] = endpointPair{sourceUUID: row.source, targetUUID: row.target}
	}
	selected := make([]relRow, 0, len(page))
	for _, row := range page {
		pair, found := current[row.uuid]
		if !found {
			continue
		}
		if pair.sourceUUID != row.source || pair.targetUUID != row.target {
			return nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the group sweep stopped at %s: its stored endpoint pair changed after the page was read, and a relationship identity may not move endpoints. The completed pages stay deleted and this page was not attempted. Inspect the relationship directly, correct it, then re-invoke the deletion; it is idempotent",
				projectionIdentity(partition, row.uuid).describe()))
		}
		selected = append(selected, row)
	}
	return selected, nil
}

// deleteFactEdges dispatches the coupled delete of one selected set and
// reports how many canonical edges the statement matched.
func (s *Store) deleteFactEdges(ctx context.Context, op, partition string, rows []relRow) (int, error) {
	uuids := make([]string, len(rows))
	for i, row := range rows {
		uuids[i] = row.uuid
	}
	res, err := s.query(ctx, op, qFactEdgeDelete, map[string]any{"group_id": partition, "uuids": uuids})
	if err != nil {
		return 0, err
	}
	allowed, err := deleteVerdict(res)
	if err != nil {
		return 0, err
	}
	if !allowed {
		return 0, coupledDeleteRefusal(op, partition, uuids)
	}
	return rowCount(res[0], "edges", recordProjection)
}

// deleteVerdict decodes the single-row verdict of a coupled delete.
func deleteVerdict(rows []map[string]any) (bool, error) {
	if len(rows) != 1 {
		return false, rowShapeError(recordProjection, "allowed", len(rows),
			"a coupled destructive statement answers exactly one verdict row")
	}
	allowed, ok := rows[0]["allowed"].(bool)
	if !ok {
		return false, rowShapeError(recordProjection, "allowed", rows[0]["allowed"],
			"the coupled statement answers one boolean verdict")
	}
	if !allowed {
		return false, nil
	}
	return true, nil
}

// coupledDeleteRefusal reports a coupled delete the projection gate refused.
func coupledDeleteRefusal(op, partition string, uuids []string) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"the delete was refused before any mutation: at least one targeted %s record among the %d requested identities in group partition %q is duplicated, ambiguously labeled or has an incident relationship. The canonical edges and the projections are intact. Run the reserved namespace inventory for the partition, reconcile the listed records by hand, then retry",
		factProjectionLabel, len(uuids), partition))
}

// cleanupFactOrphans removes the partition's projections that have no canonical
// edge, in bounded guarded pages. Each page's identities are discovered
// read-only, their canonical edge keys are held, and the mutation itself proves
// that every selected identity still has no edge and no incident relationship.
func (s *Store) cleanupFactOrphans(ctx context.Context, op, partition string) error {
	var previous []string
	for {
		if err := ctx.Err(); err != nil {
			return grapherr.NewCancelledError(op, err)
		}
		uuids, err := s.factOrphanPage(ctx, op, partition)
		if err != nil {
			return err
		}
		if len(uuids) == 0 {
			return nil
		}
		if slices.Equal(uuids, previous) {
			// The page is re-read from the top, so an unchanged page after a
			// removal that reported success means nothing progressed. Reporting
			// it is the only honest outcome; repeating the page would not end.
			return grapherr.NewValidationError(op, fmt.Sprintf(
				"the orphan cleanup of group partition %q did not progress: the same %d orphan identities remain after a guarded removal reported success. The completed pages stay deleted and the cleanup stops instead of repeating itself. Inspect those records directly, remove what the statement could not match, then re-invoke the deletion",
				partition, len(uuids)))
		}
		if err := s.deleteFactOrphanPage(ctx, op, partition, uuids); err != nil {
			return err
		}
		previous = uuids
	}
}

// factOrphanPage reads one page of orphan projection identities.
func (s *Store) factOrphanPage(ctx context.Context, op, partition string) ([]string, error) {
	rows, err := s.query(ctx, op, fmt.Sprintf(qFactOrphanPageFmt, deleteSweepPage),
		map[string]any{"group_id": partition})
	if err != nil {
		return nil, err
	}
	uuids := make([]string, 0, len(rows))
	for _, row := range rows {
		uuids = append(uuids, rowString(row, "uuid"))
	}
	return uuids, nil
}

// deleteFactOrphanPage holds one orphan page's guard keys and dispatches its
// guarded removal.
func (s *Store) deleteFactOrphanPage(ctx context.Context, op, partition string, uuids []string) error {
	keys := make([]string, len(uuids))
	for i, uuid := range uuids {
		keys[i] = factProjectionGuardKey(projectionIdentity(partition, uuid))
	}
	s.guard.Lock(keys...)
	defer s.guard.Unlock(keys...)

	rows, err := s.query(ctx, op, qFactOrphanDelete, map[string]any{
		"group_id":    partition,
		"projections": projectionPayload(factProjectionKeys(partition, uuids)),
	})
	if err != nil {
		return err
	}
	allowed, err := deleteVerdict(rows)
	if err != nil {
		return err
	}
	if allowed {
		return nil
	}
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"the orphan cleanup of group partition %q was refused: at least one selected %s record is duplicated, ambiguously labeled, non-isolated, or has a canonical edge after all. The completed pages stay deleted and this page was not attempted. Run the reserved namespace inventory for the partition, reconcile the listed records by hand, then re-invoke the deletion; it is idempotent and never drops shared schema",
		partition, factProjectionLabel))
}

// factProjectionKeys renders the identities of one projection page.
func factProjectionKeys(partition string, uuids []string) []relKey {
	keys := make([]relKey, len(uuids))
	for i, uuid := range uuids {
		keys[i] = projectionIdentity(partition, uuid)
	}
	return keys
}

// factEdgeRows decodes the identity rows of one typed fact edge read.
func factEdgeRows(rows []map[string]any, partition string) []relRow {
	out := make([]relRow, 0, len(rows))
	for _, row := range rows {
		out = append(out, relRow{
			uuid:    rowString(row, "uuid"),
			groupID: partition,
			source:  rowString(row, "source_node_uuid"),
			target:  rowString(row, "target_node_uuid"),
		})
	}
	return out
}

// factConsistencyAnomalies is the decoded result of the readiness consistency
// read: one count per defect class. Zero counts mean the edge/projection
// bijection, the copied fields and the isolation invariant all hold.
type factConsistencyAnomalies struct {
	missing     int
	ambiguous   int
	nonisolated int
	stale       int
	orphaned    int
	duplicated  int
}

// total reports how many defect records the consistency read found.
func (a factConsistencyAnomalies) total() int {
	return a.missing + a.ambiguous + a.nonisolated + a.stale + a.orphaned + a.duplicated
}

// detail renders the populated defect counts, so the readiness failure names
// exactly what the operator has to repair.
func (a factConsistencyAnomalies) detail() string {
	var parts []string
	for _, entry := range []struct {
		name  string
		count int
	}{
		{"missing", a.missing},
		{"duplicated", a.duplicated},
		{"orphaned", a.orphaned},
		{"stale", a.stale},
		{"ambiguously-labeled", a.ambiguous},
		{"non-isolated", a.nonisolated},
	} {
		if entry.count > 0 {
			parts = append(parts, fmt.Sprintf("%d %s", entry.count, entry.name))
		}
	}
	return strings.Join(parts, ", ")
}

// memgraphValidateFactConsistency is the read-only check the Memgraph dialect
// runs before readiness is published. It never mutates, never backfills and
// never adopts: a defect fails initialization with the repair path, and an
// operator-run backfill or a hand repair makes the next retry pass.
func memgraphValidateFactConsistency(ctx context.Context, sess sessionHandle) error {
	anomalies, err := factConsistencyCounts(ctx, sess)
	if err != nil {
		return err
	}
	if anomalies.total() == 0 {
		return nil
	}
	return fmt.Errorf(
		"the stored %s records do not match the canonical fact edges (%s): every canonical RELATES_TO edge must have exactly one projection that copies its endpoints, name and fact text and has no incident relationship. Nothing was adopted, repaired or backfilled automatically. Quiesce the writers, run the recorded backfill runbook for the listed defect classes, resolve duplicated and isolated records by hand, then retry initialization",
		factProjectionLabel, anomalies.detail())
}

// factConsistencyCounts runs the two consistency reads and merges their counts.
func factConsistencyCounts(ctx context.Context, sess sessionHandle) (factConsistencyAnomalies, error) {
	var anomalies factConsistencyAnomalies
	edgeRows, err := sess.runStatement(ctx, qFactEdgeConsistency, nil)
	if err != nil {
		return anomalies, fmt.Errorf("reading the canonical fact edges failed: %w", err)
	}
	projectionRows, err := sess.runStatement(ctx, qFactProjectionConsistency, nil)
	if err != nil {
		return anomalies, fmt.Errorf("reading the stored %s records failed: %w", factProjectionLabel, err)
	}
	if len(edgeRows) != 1 || len(projectionRows) != 1 {
		return anomalies, fmt.Errorf("the consistency read answered %d edge rows and %d projection rows, want exactly one of each", len(edgeRows), len(projectionRows))
	}
	if anomalies.missing, err = rowCount(edgeRows[0], "missing", recordProjection); err != nil {
		return anomalies, err
	}
	if anomalies.ambiguous, err = rowCount(edgeRows[0], "ambiguous", recordProjection); err != nil {
		return anomalies, err
	}
	if anomalies.nonisolated, err = rowCount(edgeRows[0], "nonisolated", recordProjection); err != nil {
		return anomalies, err
	}
	if anomalies.stale, err = rowCount(edgeRows[0], "stale", recordProjection); err != nil {
		return anomalies, err
	}
	if anomalies.orphaned, err = rowCount(projectionRows[0], "orphaned", recordProjection); err != nil {
		return anomalies, err
	}
	if anomalies.duplicated, err = rowCount(projectionRows[0], "duplicated", recordProjection); err != nil {
		return anomalies, err
	}
	// The projection-side read also reports the ambiguity and isolation of
	// records that have no canonical edge; the edge-side read counted only
	// those that do, so the classes are summed.
	ambiguous, err := rowCount(projectionRows[0], "ambiguous", recordProjection)
	if err != nil {
		return anomalies, err
	}
	nonisolated, err := rowCount(projectionRows[0], "nonisolated", recordProjection)
	if err != nil {
		return anomalies, err
	}
	anomalies.ambiguous += ambiguous
	anomalies.nonisolated += nonisolated
	return anomalies, nil
}

// rowNullableCount decodes a count column that is null when the read had no
// records to aggregate.
func rowNullableCount(row map[string]any, key, kind string) (value int, present bool, err error) {
	if row[key] == nil {
		return 0, false, nil
	}
	count, err := rowCount(row, key, kind)
	if err != nil {
		return 0, false, err
	}
	return count, true, nil
}

// lexicalEnvelope is one decoded control envelope of a native lexical
// statement: the raw pre-filter document count the native search yielded and
// the candidates the statement produced.
type lexicalEnvelope struct {
	rawCount   int
	candidates []search.Candidate
}

// lexicalLimitError rejects a negative candidate limit before any dispatch,
// because the final slice would read it as an offset from the end and silently
// drop the last candidate.
func lexicalLimitError(scope string, limit int) error {
	if limit >= 0 {
		return nil
	}
	return grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
		"the %s lexical search was asked for %d candidates: a negative limit cannot be honored, because the statement's final slice would read it as an offset from the end and silently drop candidates. Pass zero for no candidates or a positive bound, then retry; nothing was dispatched", scope, limit))
}

// lexicalCompletion runs one native lexical search through the checked
// completion loop.
//
// Each attempt asks the native index for exactly `window` documents. The
// statement reports how many documents it yielded before any join, partition
// predicate, filter, deduplication or candidate slice, so a count equal to the
// window says only that the attempt may have been truncated: the attempt is
// discarded whole, the window doubles, and the query runs again from scratch.
// Candidates, ranks and scores are never carried across attempts, and the one
// unsaturated attempt alone supplies the result.
func (s *MemgraphSearcher) lexicalCompletion(ctx context.Context, scope, statement string, baseParams map[string]any, window, limit int) ([]search.Candidate, error) {
	for {
		// The statement text is identical across attempts: only the window
		// travels differently, so each attempt binds its own copy.
		params := maps.Clone(baseParams)
		params["search_limit"] = window
		rows, err := s.query(ctx, opMemgraphSearch, statement, params)
		if err != nil {
			return nil, err
		}
		envelope, err := decodeLexicalEnvelope(scope, rows, window, limit)
		if err != nil {
			return nil, err
		}
		if envelope.rawCount < window {
			return envelope.candidates, nil
		}
		next, ok := nextFactWindow(window)
		if !ok {
			return nil, grapherr.QueryError(opMemgraphSearch, fmt.Errorf(
				"the %s lexical window reached %d matching documents and cannot double again without overflowing: the native match set is larger than this adapter can enumerate in one bounded statement. Narrow the query with a filter, then retry; no candidates are returned",
				scope, window))
		}
		window = next
	}
}

// factLexicalCompletion runs the fact-scope lexical search through the checked
// completion loop.
//
// A zero limit keeps the control envelope but returns no candidates; a negative
// limit is rejected before any dispatch.
func (s *MemgraphSearcher) factLexicalCompletion(ctx context.Context, q search.Query, limit int, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	if err := lexicalLimitError("fact", limit); err != nil {
		return nil, err
	}
	if s.queryIsEmpty(q) {
		return nil, nil
	}
	statement, baseParams, err := MemgraphFactFulltextStatement(RenderTantivyBody(SurvivingTokens(q.Text)), limit, filter, s.partition)
	if err != nil {
		return nil, err
	}
	return s.lexicalCompletion(ctx, "fact", statement, baseParams, memgraphFactSearchWindow, limit)
}

// nextFactWindow doubles one saturated window, reporting false when the
// doubled window is no longer representable. It is the overflow boundary of
// the shared completion loop, kept out of the loop so it can be checked
// directly.
func nextFactWindow(window int) (int, bool) {
	if window > math.MaxInt/2 {
		return 0, false
	}
	return window * 2, true
}

// decodeLexicalEnvelope validates one control envelope before any nested row is
// decoded. Exactly one row is expected; the count must be an integer inside the
// requested window; the candidate list must be an explicit list of rows no
// larger than the requested limit; and a saturated attempt must carry no
// candidates at all, because its observation is discarded.
func decodeLexicalEnvelope(scope string, rows []map[string]any, window, limit int) (lexicalEnvelope, error) {
	if len(rows) != 1 {
		return lexicalEnvelope{}, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical statement answered %d envelope rows where exactly one is required: the completion loop cannot tell a saturated window from a complete one, so no candidates are returned. Report the statement that produced it instead of retrying",
			scope, len(rows)))
	}
	rawCount, err := envelopeRawCount(scope, rows[0], window)
	if err != nil {
		return lexicalEnvelope{}, err
	}
	nested, err := envelopeCandidateRows(scope, rows[0])
	if err != nil {
		return lexicalEnvelope{}, err
	}
	if rawCount == window && len(nested) > 0 {
		return lexicalEnvelope{}, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical attempt asked for %d documents and reported a saturated window together with %d candidates: a saturated attempt is discarded whole, so an envelope carrying candidates contradicts the completion contract. No candidates are returned; report the statement that produced it",
			scope, window, len(nested)))
	}
	if len(nested) > limit {
		return lexicalEnvelope{}, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical attempt answered %d candidates for a requested limit of %d: the statement's final slice and this reader disagree, so the ranking cannot be trusted. No candidates are returned; report the statement that produced it",
			scope, len(nested), limit))
	}
	candidates, err := candidatesFromRows(nested, opMemgraphSearch)
	if err != nil {
		return lexicalEnvelope{}, err
	}
	return lexicalEnvelope{rawCount: rawCount, candidates: candidates}, nil
}

// envelopeRawCount decodes the envelope's raw document count and rejects a
// count outside the requested window, which would mean the server answered a
// different question than the one asked.
func envelopeRawCount(scope string, row map[string]any, window int) (int, error) {
	value, present := row["raw_count"]
	if !present {
		return 0, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical envelope carries no %q column, so saturation cannot be detected and an incomplete window would read as a complete one. No candidates are returned; report the statement that produced it", scope, "raw_count"))
	}
	var count int64
	switch typed := value.(type) {
	case int64:
		count = typed
	case int:
		count = int64(typed)
	default:
		return 0, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical envelope column %q is %T instead of an integer count: the statement and this reader disagree, so saturation cannot be detected. No candidates are returned; report the statement that produced it", scope, "raw_count", value))
	}
	if count < 0 || count > int64(window) {
		return 0, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical envelope reports %d raw documents for a requested window of %d: a count outside the window contradicts the procedure contract, so neither a complete nor a saturated observation can be claimed. No candidates are returned; report the statement that produced it",
			scope, count, window))
	}
	return int(count), nil
}

// envelopeCandidateRows decodes the envelope's nested candidate list. The
// column must be present and non-null: an absent or null list is not the shape
// a valid statement produces and must not read as an empty result.
func envelopeCandidateRows(scope string, row map[string]any) ([]map[string]any, error) {
	value, present := row["candidates"]
	if !present {
		return nil, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical envelope carries no %q column, so a missing candidate list would read as an empty result. No candidates are returned; report the statement that produced it", scope, "candidates"))
	}
	if value == nil {
		return nil, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical envelope column %q is null instead of a candidate list: the statement and this reader disagree, so a missing list would read as an empty result. No candidates are returned; report the statement that produced it", scope, "candidates"))
	}
	switch typed := value.(type) {
	case []map[string]any:
		return typed, nil
	case []any:
		nested := make([]map[string]any, 0, len(typed))
		for i, item := range typed {
			entry, ok := item.(map[string]any)
			if !ok {
				return nil, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
					"the %s lexical envelope candidate %d is %T instead of a row: the statement and this reader disagree. No candidates are returned; report the statement that produced it",
					scope, i, item))
			}
			nested = append(nested, entry)
		}
		return nested, nil
	default:
		return nil, grapherr.NewValidationError(opMemgraphSearch, fmt.Sprintf(
			"the %s lexical envelope column %q is %T instead of a candidate list: the statement and this reader disagree. No candidates are returned; report the statement that produced it", scope, "candidates", value))
	}
}
