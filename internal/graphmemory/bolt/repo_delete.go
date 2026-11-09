package bolt

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// Operations named by the destructive failures.
const (
	opDeleteEntityEdges = "delete-entity-edges"
	opDeleteEntityNodes = "delete-entity-nodes"
	opDeleteEpisodeNode = "delete-episode-node"
	opDeleteCommunities = "delete-communities"
	opDeleteGroup       = "delete-group"
)

// deleteSweepPage bounds one page of a partition-wide node deletion. A page is
// one guarded unit, so the bound decides how much work one refusal or one
// interruption can leave behind, not how much work the sweep accepts.
const deleteSweepPage = 200

// qDeleteEntityEdges hard-deletes fact edges by typed identity: the type, the
// partition and both endpoint labels are fixed, and only the UUID list selects
// rows. A MENTIONS or HAS_MEMBER relationship carrying a colliding UUID is not
// matched and survives, because a UUID alone is never a delete key.
const qDeleteEntityEdges = `
MATCH (a:Entity {group_id: $group_id})-[e:RELATES_TO {group_id: $group_id}]->(b:Entity {group_id: $group_id})
WHERE e.uuid IN $uuids
DELETE e`

// qGuardedNodeDeleteFmt is the one node-destructive shape of this adapter. The
// match names the kind, partition and target identities; the incident
// relationships are inspected and the delete happens only when every one of
// them is owned. Ownership is decided by the enumerated namespace: a reserved
// type, the relationship and both endpoints in the requested partition, and both
// endpoints carrying a reserved kind label.
//
// The gate is per call, not per node: `allowed` folds the per-node verdicts, so
// one unsafe node in a batch leaves every node of the batch undeleted. That is
// deliberate - a partial delete whose sibling failed inspection would hide the
// foreign data the caller must resolve - and it is why the statement is one
// atomic unit rather than a delete per node.
//
// The UUID is bound before the FOREACH because reading a property of a node that
// was just detached can answer null, which would erase per-node observability.
const qGuardedNodeDeleteFmt = `
MATCH %s
OPTIONAL MATCH (n)-[r]-()
WITH n, [rel IN collect(r) WHERE rel IS NOT NULL] AS incident
WITH n.uuid AS uuid, n AS node,
     [rel_uuid IN [rel IN incident | rel.uuid] WHERE rel_uuid IS NOT NULL] AS edge_uuids,
     all(rel IN incident
         WHERE type(rel) IN $owned_types
           AND rel.group_id = $group_id
           AND startNode(rel).group_id = $group_id
           AND endNode(rel).group_id = $group_id
           AND any(label IN labels(startNode(rel)) WHERE label IN $owned_labels)
           AND any(label IN labels(endNode(rel)) WHERE label IN $owned_labels)) AS safe
WITH collect({uuid: uuid, node: node, safe: safe, edge_uuids: edge_uuids}) AS targets
WITH targets, all(target IN targets WHERE target.safe) AS allowed
UNWIND targets AS target
FOREACH (ignored IN CASE WHEN allowed THEN [1] ELSE [] END | DETACH DELETE target.node)
RETURN target.uuid AS uuid, target.safe AS safe, target.edge_uuids AS edge_uuids`

// guardedNodeMatchByKind is the match arm of the guarded shape per reserved node
// kind: the kind label and the partition select the population, and the UUID
// list selects the targets inside it.
var guardedNodeMatchByKind = map[nodeKind]string{
	kindEntityNode: `(n:Entity {group_id: $group_id})
WHERE n.uuid IN $uuids`,
	kindEpisodicNode: `(n:Episodic {group_id: $group_id})
WHERE n.uuid IN $uuids`,
	kindCommunityNode: `(n:Community {group_id: $group_id})
WHERE n.uuid IN $uuids`,
	kindSagaNode: `(n:Saga {group_id: $group_id})
WHERE n.uuid IN $uuids`,
}

// qPartitionPageFmt reads one page of a partition's node UUIDs in ascending
// order. The deterministic order is what makes an interrupted sweep resumable:
// re-invoking it walks the same sequence and skips what is already gone.
const qPartitionPageFmt = `%s
RETURN n.uuid AS uuid
ORDER BY n.uuid ASC
LIMIT %d`

// guardedNodeDeleteStatement derives the guarded statement of one node kind.
func guardedNodeDeleteStatement(kind nodeKind) (string, bool) {
	match, ok := guardedNodeMatchByKind[kind]
	if !ok {
		return "", false
	}
	return fmt.Sprintf(qGuardedNodeDeleteFmt, match), true
}

// resolvePartitionScope resolves one caller scope and validates it. The mapping
// runs first and the grammar second, mirroring the read paths: a malformed
// group ID maps verbatim and is then rejected, never silently repaired.
func resolvePartitionScope(group *string) (string, error) {
	partition := ResolvePartition(group)
	if err := ValidateGroupScope(partition); err != nil {
		return "", err
	}
	return partition, nil
}

// dedupeUUIDs sorts the request's UUIDs and drops duplicates, so one identity
// is dispatched once whatever the caller repeated.
func dedupeUUIDs(uuids []string) []string {
	out := slices.Clone(uuids)
	slices.Sort(out)
	return slices.Compact(out)
}

// DeleteEntityEdges hard-deletes RELATES_TO edges by typed identity
// (relationship type, group partition, UUIDs) with both endpoints constrained to
// same-group Entity nodes. Relationships of other kinds carrying colliding UUIDs
// are not matched and survive, and an empty UUID list dispatches nothing. The
// single statement is the atomic unit, and the per-identity lock is held across
// it so a concurrent attribute merge on the same identity cannot resurrect the
// edge around the delete.
func (s *Store) DeleteEntityEdges(ctx context.Context, group *string, uuids []string) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opDeleteEntityEdges, err)
	}
	partition, err := resolvePartitionScope(group)
	if err != nil {
		return err
	}
	if err := validateUUIDs(opDeleteEntityEdges, recordEntityEdge, uuids); err != nil {
		return err
	}
	uuids = dedupeUUIDs(uuids)
	if len(uuids) == 0 {
		return nil
	}
	keys := make([]string, len(uuids))
	for i, uuid := range uuids {
		keys[i] = factProjectionGuardKey(projectionIdentity(partition, uuid))
	}
	s.guard.Lock(keys...)
	defer s.guard.Unlock(keys...)

	if !s.facts.active() {
		return s.exec(ctx, opDeleteEntityEdges, qDeleteEntityEdges, map[string]any{
			"group_id": partition,
			"uuids":    uuids,
		})
	}
	// The projection half is inspected inside the mutation statement, under the
	// same identity locks: one unsafe projection preserves the whole unit, so a
	// refused call removes neither the canonical edges nor any projection.
	rows, err := s.query(ctx, opDeleteEntityEdges, qFactEdgeDelete, map[string]any{
		"group_id": partition,
		"uuids":    uuids,
	})
	if err != nil {
		return err
	}
	allowed, err := deleteVerdict(rows, opDeleteEntityEdges)
	if err != nil {
		return err
	}
	if !allowed {
		return coupledDeleteRefusal(opDeleteEntityEdges, partition, uuids)
	}
	return nil
}

// DeleteEntityNodes deletes entity nodes and their incident relationships only
// after every incident relationship is verified owned inside the same atomic
// statement; any foreign, malformed or cross-group incident relationship refuses
// the whole call before any mutation, with an error naming the refused nodes and
// stating that it deleted nothing. Nodes of other kinds carrying colliding
// UUIDs are not matched and survive. An empty UUID list dispatches nothing.
func (s *Store) DeleteEntityNodes(ctx context.Context, group *string, uuids []string) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opDeleteEntityNodes, err)
	}
	partition, err := resolvePartitionScope(group)
	if err != nil {
		return err
	}
	if err := validateUUIDs(opDeleteEntityNodes, recordEntityNode, uuids); err != nil {
		return err
	}
	uuids = dedupeUUIDs(uuids)
	if len(uuids) == 0 {
		return nil
	}
	keys := make([]string, len(uuids))
	for i, uuid := range uuids {
		keys[i] = guardKey(string(kindEntityNode), partition, uuid)
	}
	s.guard.Lock(keys...)
	defer s.guard.Unlock(keys...)

	_, _, refused, err := s.guardedNodeDelete(ctx, opDeleteEntityNodes, kindEntityNode, partition, uuids)
	if err != nil {
		return err
	}
	if len(refused) > 0 {
		return s.refusalError(opDeleteEntityNodes, partition, refused)
	}
	return nil
}

// DeleteEpisodeNode deletes one episodic node and its incident owned
// relationships in one guarded atomic unit and returns the incident relationship
// UUIDs, so the caller can report acknowledged cleanup counts. A refusal returns
// an error with no counts and no mutation. A blank UUID is a validation error; an
// absent episode, an already-deleted one and one living in another partition all
// answer zero work and no error, because the typed match cannot tell them apart
// and guessing would turn a caller mistake into a silent success.
func (s *Store) DeleteEpisodeNode(ctx context.Context, group *string, episodeUUID string) ([]string, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opDeleteEpisodeNode, err)
	}
	partition, err := resolvePartitionScope(group)
	if err != nil {
		return nil, err
	}
	if episodeUUID == "" {
		return nil, emptyUUIDError(opDeleteEpisodeNode, recordEpisodeNode)
	}
	key := guardKey(string(kindEpisodicNode), partition, episodeUUID)
	s.guard.Lock(key)
	defer s.guard.Unlock(key)

	incidents, deleted, refused, err := s.guardedNodeDelete(ctx, opDeleteEpisodeNode, kindEpisodicNode, partition, []string{episodeUUID})
	if err != nil {
		return nil, err
	}
	if len(refused) > 0 {
		return nil, s.refusalError(opDeleteEpisodeNode, partition, refused)
	}
	if len(deleted) == 0 {
		return nil, nil
	}
	slices.Sort(incidents)
	return slices.Compact(incidents), nil
}

// DeleteCommunities removes every community of one group partition together with
// its incident owned HAS_MEMBER relationships, mirroring the scoped community
// removal that runs before a rebuild. The removal sweeps the partition in pages,
// each page one guarded unit: a foreign or malformed relationship incident to a
// community refuses its page and stops the sweep with the completed pages left
// deleted.
func (s *Store) DeleteCommunities(ctx context.Context, group *string) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opDeleteCommunities, err)
	}
	partition, err := resolvePartitionScope(group)
	if err != nil {
		return err
	}
	// Community saves take no per-identity lock, so this partition-scoped key
	// serializes concurrent sweeps of one partition rather than individual
	// node writes.
	key := guardKey(string(kindCommunityNode), partition)
	s.guard.Lock(key)
	defer s.guard.Unlock(key)

	return s.deletePartitionKind(ctx, opDeleteCommunities, kindCommunityNode, partition)
}

// DeleteGroup deletes all graphmemory-owned data of the requested group
// partition: owned relationships first, then reserved-kind nodes, each kind one
// guarded unit per page. It never drops or alters the database, its shared
// indexes or any other partition, and never dispatches DDL. A partition without
// owned records is success that dispatches no write, so the operation is
// idempotent.
//
// The sweep is multi-unit, not atomic as a whole: an interruption leaves the
// completed units deleted and the later units intact, and re-invoking completes
// it. A refusal from any guarded unit stops the sweep with an error stating which
// units were completed and which were not attempted; the operator resolves the
// foreign data and re-invokes.
func (s *Store) DeleteGroup(ctx context.Context, group *string) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opDeleteGroup, err)
	}
	partition, err := resolvePartitionScope(group)
	if err != nil {
		return err
	}
	key := guardKey(partitionSweepScope, partition)
	s.guard.Lock(key)
	defer s.guard.Unlock(key)

	counts, err := s.countPartitionRecords(ctx, s.query, opDeleteGroup, partition)
	if err != nil {
		return err
	}
	units := sweepUnits(s.facts.active())
	index := 0
	for _, kind := range relKinds {
		if counts.rels[kind] == 0 {
			index++
			continue
		}
		if err := ctx.Err(); err != nil {
			return sweepStopped(partition, units, index, grapherr.NewCancelledError(opDeleteGroup, err))
		}
		if kind == relRelatesTo && s.facts.active() {
			// The fact sweep is paged so every page holds the complete key set
			// of the identities it deletes and removes each edge together with
			// its projection. A bulk delete would leave the projections behind.
			if err := s.sweepFactEdges(ctx, opDeleteGroup, partition); err != nil {
				return sweepStopped(partition, units, index, err)
			}
			index++
			continue
		}
		statement, ok := ownedRelDeleteStatement(kind)
		if !ok {
			return unknownKindError(opDeleteGroup, string(kind))
		}
		if err := s.exec(ctx, opDeleteGroup, statement, map[string]any{"group_id": partition}); err != nil {
			return sweepStopped(partition, units, index, err)
		}
		index++
	}
	for _, kind := range nodeKinds {
		if counts.nodes[kind] == 0 {
			index++
			continue
		}
		if err := ctx.Err(); err != nil {
			return sweepStopped(partition, units, index, grapherr.NewCancelledError(opDeleteGroup, err))
		}
		if err := s.deletePartitionKind(ctx, opDeleteGroup, kind, partition); err != nil {
			return sweepStopped(partition, units, index, err)
		}
		index++
	}
	if s.facts.active() {
		if err := ctx.Err(); err != nil {
			return sweepStopped(partition, units, index, grapherr.NewCancelledError(opDeleteGroup, err))
		}
		// The node sweep detached every remaining owned relationship, so an
		// unpaired projection left in the partition is an orphan. It is removed
		// only after the mutation proves the canonical edge is absent.
		if err := s.cleanupFactOrphans(ctx, opDeleteGroup, partition); err != nil {
			return sweepStopped(partition, units, index, err)
		}
		index++
	}
	return nil
}

// partitionSweepScope is the guard-scope prefix of a partition-wide deletion. It
// is not a node kind, so its keys never collide with the per-identity keys of the
// node and relationship operations.
const partitionSweepScope = "partition"

// guardedNodeDelete dispatches one guarded node-destructive statement and reports
// the incident relationship UUIDs of the nodes it deleted, their UUIDs, and the
// UUIDs the ownership predicate refused.
//
// The refusal verdict is authoritative for the whole call: the statement's gate
// deletes nothing when any target is unsafe, so a refusal discards the per-node
// verdicts of the safe siblings here. A caller therefore never sees counts for
// rows that were not touched, and the returned incident list is empty exactly
// when the refusal list is non-empty.
func (s *Store) guardedNodeDelete(ctx context.Context, op string, kind nodeKind, partition string, uuids []string) (incidents, deleted, refused []string, err error) {
	statement, ok := guardedNodeDeleteStatement(kind)
	if !ok {
		return nil, nil, nil, unknownKindError(op, string(kind))
	}
	params := map[string]any{
		"group_id":     partition,
		"uuids":        uuids,
		"owned_types":  ownedTypesParam(),
		"owned_labels": ownedLabelsParam(),
	}
	if s.facts.active() {
		// The projection-aware form keeps the domain gate and adds the
		// projections of the fact relationships this deletion removes, so one
		// verdict covers both halves of the unit.
		statement, ok = factGuardedNodeDeleteStatement(kind)
		if !ok {
			return nil, nil, nil, unknownKindError(op, string(kind))
		}
		params["fact_relation"] = factRelationParam
	}
	rows, err := s.query(ctx, op, statement, params)
	if err != nil {
		return nil, nil, nil, err
	}
	if len(rows) > 0 {
		// A projection-aware statement folds the derived-record gate into the
		// same statement and reports it separately, because the per-node
		// verdict describes only the domain half. When that gate refuses, the
		// statement deleted nothing, and the refusal names the projection
		// defect instead of blaming the domain relationships this call owns.
		if allowed, present := rows[0]["allowed"].(bool); present && !allowed {
			return nil, nil, nil, &guardedRefusal{err: grapherr.NewValidationError(op, fmt.Sprintf(
				"the guarded unit was refused before any mutation: at least one %s projection of the fact relationships this deletion removes is duplicated, ambiguously labeled or has an incident relationship. The nodes, their relationships and every projection are intact. Run the reserved namespace inventory for group partition %q, reconcile the listed records by hand, then retry",
				factProjectionLabel, partition))}
		}
	}
	for _, row := range rows {
		safe, ok := row["safe"].(bool)
		if !ok {
			return nil, nil, nil, rowShapeError(recordEntityNode, "safe", row["safe"],
				"the guarded statement answers one boolean ownership verdict per node")
		}
		if !safe {
			refused = append(refused, rowString(row, "uuid"))
			continue
		}
		edgeUUIDs, err := rowStringSlice(row, "edge_uuids", recordEntityNode)
		if err != nil {
			return nil, nil, nil, err
		}
		deleted = append(deleted, rowString(row, "uuid"))
		incidents = append(incidents, edgeUUIDs...)
	}
	if len(refused) > 0 {
		// The gate deleted nothing, so the safe siblings' verdicts describe
		// rows that still exist: reporting them as deleted or as cleaned
		// incident relationships would be a false cleanup count.
		return nil, nil, refused, nil
	}
	slices.Sort(deleted)
	return incidents, deleted, nil, nil
}

// deletePartitionKind deletes every node of one kind in the partition through
// guarded page units, in ascending UUID order.
func (s *Store) deletePartitionKind(ctx context.Context, op string, kind nodeKind, partition string) error {
	for {
		if err := ctx.Err(); err != nil {
			return grapherr.NewCancelledError(op, err)
		}
		uuids, err := s.pageKindUUIDs(ctx, op, kind, partition)
		if err != nil {
			return err
		}
		if len(uuids) == 0 {
			return nil
		}
		_, _, refused, err := s.guardedNodeDelete(ctx, op, kind, partition, uuids)
		if err != nil {
			return err
		}
		if len(refused) > 0 {
			return s.refusalError(op, partition, refused)
		}
	}
}

// pageKindUUIDs reads one page of a partition's node UUIDs of one kind.
func (s *Store) pageKindUUIDs(ctx context.Context, op string, kind nodeKind, partition string) ([]string, error) {
	match, ok := reservedNodeMatchByKind[kind]
	if !ok {
		return nil, unknownKindError(op, string(kind))
	}
	rows, err := s.query(ctx, op, fmt.Sprintf(qPartitionPageFmt, match, deleteSweepPage),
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

// refusalError reports a guarded deletion the ownership predicate refused. The
// wording is scoped to this one unit on purpose: the refusal can be the whole
// operation or one unit of a multi-unit sweep, and only the caller of the sweep
// knows what the earlier units already removed. The log line carries the
// operation, the partition and the UUIDs, never stored property payloads.
func (s *Store) refusalError(op, partition string, refused []string) error {
	s.root.logger.WithString("op", op).
		WithString("group_id", partition).
		WithInt("refused_nodes", len(refused)).
		WithString("node_uuids", strings.Join(refused, ",")).
		Warn("guarded node deletion refused: an incident relationship is outside the reserved namespace")
	return &guardedRefusal{err: validationErrorf(op,
		"%d of the requested nodes in group partition %q (%s) carry at least one incident relationship that graphmemory does not own - a foreign type, a group property different from the partition, an endpoint outside the reserved kinds, or no group at all. The guarded unit refuses the whole call and deleted nothing: these nodes and their incident relationships are intact. Run the reserved namespace inventory for this partition to list the offending relationships, remove or repair them, then retry",
		len(refused), partition, strings.Join(refused, ", "))}
}

// guardedRefusal marks a guarded deletion the ownership predicate refused. The
// guarded statement deletes nothing when any target is unsafe, so a caller may
// treat a marked error as proof that no row was touched. The marker is a type,
// deliberately: neither the validation kind nor the message text establishes a
// no-mutation outcome on its own, and both must stay usable for the ordinary
// rejections that prove nothing about the graph.
type guardedRefusal struct{ err error }

func (e *guardedRefusal) Error() string { return e.err.Error() }

func (e *guardedRefusal) Unwrap() error { return e.err }

// KnownNoMutation reports that the guarded statement deleted nothing.
func (e *guardedRefusal) KnownNoMutation() bool { return true }

// sweepUnits names every unit of a group deletion in execution order:
// relationships first so the node sweep sees only relationships it must refuse
// on, then nodes, then the derived-record cleanup when the profile persists
// derived records.
func sweepUnits(derived bool) []string {
	units := make([]string, 0, len(relKinds)+len(nodeKinds)+1)
	for _, kind := range relKinds {
		units = append(units, fmt.Sprintf("%s relationships", kind))
	}
	for _, kind := range nodeKinds {
		units = append(units, fmt.Sprintf("%s nodes", kind))
	}
	if derived {
		units = append(units, fmt.Sprintf("%s projections", factProjectionLabel))
	}
	return units
}

// sweepStopped reports a multi-unit group deletion that stopped at unit index.
// The error keeps the classifier of the failure that stopped the sweep and states
// what is known: completed units stay deleted, later units were not attempted.
func sweepStopped(partition string, units []string, index int, cause error) error {
	failure := grapherr.KindQuery
	if typed, ok := errors.AsType[*grapherr.Error](cause); ok {
		failure = typed.Kind
		switch {
		case typed.Cause != nil:
			cause = typed.Cause
		default:
			// The nested error's recovery line describes its own kind, not
			// what this unit already touched, and stating it twice reads as a
			// contradiction; keep only the detail.
			cause = errors.New(typed.Detail)
		}
	}
	return &grapherr.Error{
		Kind: failure,
		Op:   opDeleteGroup,
		Detail: fmt.Sprintf(
			"group deletion in partition %q stopped at unit %q after %s. The completed units stay deleted and every unit after the stopping one was not attempted, because the sweep is a sequence of atomic units and never one transaction. Re-invoke the deletion to resume: it is idempotent and skips what is already gone",
			partition, units[index], sweepProgress(units, index)),
		Cause: cause,
	}
}

// sweepProgress phrases how much of the sweep completed before the stop.
func sweepProgress(units []string, completed int) string {
	switch {
	case completed == 0:
		return "no unit completed"
	case completed == len(units):
		return fmt.Sprintf("all %d units completed", len(units))
	default:
		return fmt.Sprintf("%d of %d units completed (%s)",
			completed, len(units), strings.Join(units[:completed], ", "))
	}
}
