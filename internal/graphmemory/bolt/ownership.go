package bolt

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// Operations named by the ownership failures.
const (
	opClassifyNodeKinds  = "classify-node-kinds"
	opValidateNodeLabels = "validate-node-labels"
	opInventoryNamespace = "inventory-reserved-namespace"
)

// nodeKinds and relKinds list the reserved kinds in a fixed order. Every
// enumeration derived from them - the label and type lists, the ownership
// parameters of a guarded statement and the sweep order of a group deletion -
// is deterministic because of it; ranging over the maps below would produce a
// different order on every run.
var nodeKinds = []nodeKind{kindEntityNode, kindEpisodicNode, kindCommunityNode, kindSagaNode}

var relKinds = []relKind{relRelatesTo, relMentions, relHasMember, relHasEpisode, relNextEpisode}

// ReservedNodeLabels and ReservedRelationshipTypes are the node labels and
// relationship types owned exclusively by graphmemory in the configured
// database. Foreign data may coexist in the same database as long as it stays
// outside this namespace; foreign reuse of these names is unsupported and is
// surfaced by the adoption inventory instead of being guessed at.
var ReservedNodeLabels = reservedNodeLabels()

var ReservedRelationshipTypes = reservedRelationshipTypes()

// nodeKindBaseKeys and relTypeBaseKeys hold the model-defined base property
// keys of each reserved kind. Together with the label and type lists they form
// the reserved namespace: a stored record is graphmemory data only when its
// kind, group and base keys come from these sets.
var nodeKindBaseKeys = map[nodeKind][]string{
	kindEntityNode: {"uuid", "group_id", "name", "summary", "name_embedding", "labels", "created_at"},
	kindEpisodicNode: {"uuid", "group_id", "name", "content", "source", "source_description",
		"valid_at", "created_at", "entity_edges"},
	kindCommunityNode: {"uuid", "group_id", "name", "summary", "name_embedding", "created_at"},
	kindSagaNode: {"uuid", "group_id", "name", "summary", "created_at", "first_episode_uuid",
		"last_episode_uuid", "last_summarized_at", "last_summarized_episode_valid_at"},
}

// edgeIdentityKeys is the shared relationship base set: identity, group and
// endpoints with a creation timestamp.
var edgeIdentityKeys = []string{
	"uuid", "group_id", "source_node_uuid", "target_node_uuid", "created_at",
}

// relTypeBaseKeys holds the base property keys of each reserved relationship
// type. The four attribute-less kinds carry the shared identity set; only
// RELATES_TO additionally carries the entity-edge payload.
var relTypeBaseKeys = map[relKind][]string{
	relRelatesTo: append(slices.Clone(edgeIdentityKeys),
		"name", "fact", "fact_embedding", "episodes", "valid_at", "invalid_at",
		"expired_at", "reference_time"),
	relMentions:    slices.Clone(edgeIdentityKeys),
	relHasMember:   slices.Clone(edgeIdentityKeys),
	relHasEpisode:  slices.Clone(edgeIdentityKeys),
	relNextEpisode: slices.Clone(edgeIdentityKeys),
}

// ReservedPropertyKeys is the deduplicated union of every base property key
// across all reserved kinds.
var ReservedPropertyKeys = reservedPropertyKeys()

// reservedNodeLabels renders the reserved label list from the ordered kind
// list, so the two cannot disagree.
func reservedNodeLabels() []string {
	out := make([]string, len(nodeKinds))
	for i, kind := range nodeKinds {
		out[i] = string(kind)
	}
	return out
}

// reservedRelationshipTypes renders the reserved type list from the ordered
// kind list.
func reservedRelationshipTypes() []string {
	out := make([]string, len(relKinds))
	for i, kind := range relKinds {
		out[i] = string(kind)
	}
	return out
}

// reservedPropertyKeys collects the per-kind base keys into one sorted union.
func reservedPropertyKeys() []string {
	seen := make(map[string]struct{})
	var out []string
	for _, kind := range nodeKinds {
		for _, key := range nodeKindBaseKeys[kind] {
			if _, dup := seen[key]; !dup {
				seen[key] = struct{}{}
				out = append(out, key)
			}
		}
	}
	for _, kind := range relKinds {
		for _, key := range relTypeBaseKeys[kind] {
			if _, dup := seen[key]; !dup {
				seen[key] = struct{}{}
				out = append(out, key)
			}
		}
	}
	slices.Sort(out)
	return out
}

// IsReservedNodeLabel reports whether label is a reserved kind label.
func IsReservedNodeLabel(label string) bool { return slices.Contains(ReservedNodeLabels, label) }

// IsReservedRelationshipType reports whether relType is reserved.
func IsReservedRelationshipType(relType string) bool {
	return slices.Contains(ReservedRelationshipTypes, relType)
}

// ClassifyNodeKinds returns the single reserved kind label carried by the
// label set. Two or more reserved labels are an ambiguous kind: the record's
// kind would be undefined, so it is neither adopted nor written. Zero reserved
// labels mean the node is foreign data outside the reserved namespace, returned
// as owned=false with no error.
func ClassifyNodeKinds(labels []string) (kind string, owned bool, err error) {
	var found []string
	for _, label := range ReservedNodeLabels {
		if slices.Contains(labels, label) {
			found = append(found, label)
		}
	}
	switch len(found) {
	case 0:
		return "", false, nil
	case 1:
		return found[0], true, nil
	default:
		return "", false, validationErrorf(opClassifyNodeKinds,
			"the node carries %d reserved kind labels (%v): a graphmemory node has exactly one kind label, and a second one makes every kind lookup ambiguous. Remove all but the one the record belongs to and retry; this record was rejected instead of being assigned a guessed kind",
			len(found), found)
	}
}

// ValidateCustomLabels rejects custom secondary labels that collide with a
// reserved kind label: a node carrying two reserved kinds answers both kinds'
// lookups. The entity kind label is the one tolerated repeat, because the
// entity write path applies it itself and the label chain de-duplicates it, so
// a caller repeating it adds no ambiguity. Runs before any write dispatch.
func ValidateCustomLabels(labels []string) error {
	for _, label := range labels {
		if label == string(kindEntityNode) {
			continue
		}
		if IsReservedNodeLabel(label) {
			return validationErrorf(opValidateNodeLabels,
				"custom label %q names the reserved node kind %q: an entity node carrying it would be classified as both kinds and answer both kinds' lookups. Remove the label and retry; nothing was written",
				label, label)
		}
	}
	return nil
}

// RelationshipOwnership is the decoded ownership evidence of one stored
// relationship, as read back for inspection. The group fields are the stored
// group_id of the relationship and of both endpoints; an absent property
// decodes to the empty string, which no real partition equals, so a null group
// is reported as unowned instead of being guessed at.
type RelationshipOwnership struct {
	Type       string
	GroupID    string
	StartGroup string
	EndGroup   string
	StartKinds []string
	EndKinds   []string
}

// IsOwnedRelationship evaluates the exact ownership predicate: a reserved
// relationship type, the relationship and both endpoints in the requested
// group, and both endpoints carrying exactly one reserved kind. A missing or
// null group on the relationship or an endpoint, a foreign type, or an
// ambiguous endpoint kind makes the relationship not owned. There is no
// ownership marker property; ownership is exactly this predicate. It performs
// no I/O, so it evaluates stored evidence wherever it comes from: a guarded
// statement's parameters, an inventory read or a caller's inspection.
func IsOwnedRelationship(rel RelationshipOwnership, groupID string) bool {
	if !IsReservedRelationshipType(rel.Type) {
		return false
	}
	if rel.GroupID != groupID {
		return false
	}
	if rel.StartGroup != groupID || rel.EndGroup != groupID {
		return false
	}
	return singleReservedKind(rel.StartKinds) && singleReservedKind(rel.EndKinds)
}

// singleReservedKind reports whether the label set carries exactly one reserved
// kind label: zero means a foreign node, and two or more mean an ambiguous one.
func singleReservedKind(labels []string) bool {
	count := 0
	for _, label := range labels {
		if IsReservedNodeLabel(label) {
			count++
		}
	}
	return count == 1
}

// ownedTypesParam and ownedLabelsParam return the ownership parameters every
// guarded statement is bound with. They come from this package's enumeration
// constants, so the statement and the Go-side predicate cannot disagree about
// the namespace.
func ownedTypesParam() []string { return slices.Clone(ReservedRelationshipTypes) }

func ownedLabelsParam() []string { return slices.Clone(ReservedNodeLabels) }

// NamespaceInventory is the result of the operator-facing reserved namespace
// inspection. Adoption of a database that may hold prior or foreign data is an
// explicit operator action: run the inventory, resolve every anomaly it lists,
// and only then treat the namespace as owned. The inventory never mutates
// anything and records no adoption state, because no such state exists.
type NamespaceInventory struct {
	// NodesByKind and RelationshipsByType count the reserved records of the
	// inspected partition. Relationships count the owned ones: a reserved type
	// whose endpoints are not the kinds the type requires is reported as an
	// anomaly instead of being counted as data.
	NodesByKind         map[string]int
	RelationshipsByType map[string]int
	// AmbiguousNodes lists the UUIDs of partition nodes carrying two or more
	// reserved kind labels.
	AmbiguousNodes []string
	// UnownedGroupEdges lists the UUIDs of reserved-type relationships that
	// touch a node of the inspected partition but fail the ownership
	// predicate, whether because an endpoint lives in another group, carries
	// the wrong or an ambiguous kind label, or stores no group at all.
	UnownedGroupEdges []string
	// ForeignIncident lists the UUIDs of relationships outside the reserved
	// type set that are incident to a reserved-kind node of the partition.
	ForeignIncident []string
}

// InventoryReservedNamespace counts and validates the reserved namespace of one
// group partition without mutating anything. It is the explicit operator entry
// point required before adopting a database. Every anomaly it reports is
// evidence read from stored properties: a relationship that fails
// IsOwnedRelationship will make a guarded node deletion of this partition
// refuse, and a node carrying two reserved labels will be rejected by every
// typed read, so resolving the report is what makes the partition deletable and
// its data readable. The statement set is read-only by construction.
func (s *Store) InventoryReservedNamespace(ctx context.Context, group *string) (NamespaceInventory, error) {
	if err := ctx.Err(); err != nil {
		return NamespaceInventory{}, grapherr.NewCancelledError(opInventoryNamespace, err)
	}
	partition := ResolvePartition(group)
	if err := ValidateGroupScope(partition); err != nil {
		return NamespaceInventory{}, err
	}
	counts, err := s.countPartitionRecords(ctx, opInventoryNamespace, partition)
	if err != nil {
		return NamespaceInventory{}, err
	}
	inventory := NamespaceInventory{
		NodesByKind:         make(map[string]int, len(nodeKinds)),
		RelationshipsByType: make(map[string]int, len(relKinds)),
	}
	for _, kind := range nodeKinds {
		inventory.NodesByKind[string(kind)] = counts.nodes[kind]
	}
	for _, kind := range relKinds {
		inventory.RelationshipsByType[string(kind)] = counts.rels[kind]
	}
	ambiguous, err := s.ambiguousNodes(ctx, partition)
	if err != nil {
		return NamespaceInventory{}, err
	}
	inventory.AmbiguousNodes = ambiguous
	incidents, err := s.ownershipIncidents(ctx, partition)
	if err != nil {
		return NamespaceInventory{}, err
	}
	inventory.UnownedGroupEdges = incidents.unowned
	inventory.ForeignIncident = incidents.foreign
	return inventory, nil
}

// partitionCounts is the number of owned records per reserved kind and type in
// one partition.
type partitionCounts struct {
	nodes map[nodeKind]int
	rels  map[relKind]int
}

// reservedNodeMatchByKind is the partition match of one reserved node kind. The
// kind label plus the partition property select the population, so no statement
// here scans every node of the database. Every match binds the node as n, so the
// count, page and delete statements derived from it share one shape.
var reservedNodeMatchByKind = map[nodeKind]string{
	kindEntityNode:    `MATCH (n:Entity {group_id: $group_id})`,
	kindEpisodicNode:  `MATCH (n:Episodic {group_id: $group_id})`,
	kindCommunityNode: `MATCH (n:Community {group_id: $group_id})`,
	kindSagaNode:      `MATCH (n:Saga {group_id: $group_id})`,
}

// ownedRelMatchByKind is the partition match of one reserved relationship type.
// The type and the partition select the relationship, and both endpoint labels
// are fixed to the kinds the type requires, so the population of this match is
// exactly the owned relationships of that type in the partition.
var ownedRelMatchByKind = map[relKind]string{
	relRelatesTo:   `MATCH (a:Entity {group_id: $group_id})-[e:RELATES_TO {group_id: $group_id}]->(b:Entity {group_id: $group_id})`,
	relMentions:    `MATCH (a:Episodic {group_id: $group_id})-[e:MENTIONS {group_id: $group_id}]->(b:Entity {group_id: $group_id})`,
	relHasMember:   `MATCH (a:Community {group_id: $group_id})-[e:HAS_MEMBER {group_id: $group_id}]->(b:Entity {group_id: $group_id})`,
	relHasEpisode:  `MATCH (a:Saga {group_id: $group_id})-[e:HAS_EPISODE {group_id: $group_id}]->(b:Episodic {group_id: $group_id})`,
	relNextEpisode: `MATCH (a:Episodic {group_id: $group_id})-[e:NEXT_EPISODE {group_id: $group_id}]->(b:Episodic {group_id: $group_id})`,
}

// reservedNodeCountStatement derives the count statement of one node kind from
// its partition match.
func reservedNodeCountStatement(kind nodeKind) (string, bool) {
	match, ok := reservedNodeMatchByKind[kind]
	if !ok {
		return "", false
	}
	return fmt.Sprintf("%s\nRETURN count(n) AS total", match), true
}

// ownedRelCountStatement derives the count statement of one relationship type
// from the same match the delete uses, so a delete can never widen or narrow the
// population its count measured.
func ownedRelCountStatement(kind relKind) (string, bool) {
	match, ok := ownedRelMatchByKind[kind]
	if !ok {
		return "", false
	}
	return fmt.Sprintf("%s\nRETURN count(e) AS total", match), true
}

// ownedRelDeleteStatement derives the delete statement of one relationship type.
// Relationships are deleted before nodes, so the node sweep that follows sees
// only relationships it must refuse on.
func ownedRelDeleteStatement(kind relKind) (string, bool) {
	match, ok := ownedRelMatchByKind[kind]
	if !ok {
		return "", false
	}
	return fmt.Sprintf("%s\nDELETE e", match), true
}

// countPartitionRecords counts the owned records of one partition: one count per
// reserved node kind and one per reserved relationship type. Every count is a
// read, so a caller that finds nothing writes nothing.
func (s *Store) countPartitionRecords(ctx context.Context, op, partition string) (partitionCounts, error) {
	counts := partitionCounts{
		nodes: make(map[nodeKind]int, len(nodeKinds)),
		rels:  make(map[relKind]int, len(relKinds)),
	}
	params := map[string]any{"group_id": partition}
	for _, kind := range nodeKinds {
		statement, ok := reservedNodeCountStatement(kind)
		if !ok {
			return counts, unknownKindError(op, string(kind))
		}
		total, err := s.countStatement(ctx, op, recordEntityNode, statement, params)
		if err != nil {
			return counts, err
		}
		counts.nodes[kind] = total
	}
	for _, kind := range relKinds {
		statement, ok := ownedRelCountStatement(kind)
		if !ok {
			return counts, unknownKindError(op, string(kind))
		}
		total, err := s.countStatement(ctx, op, recordEntityEdge, statement, params)
		if err != nil {
			return counts, err
		}
		counts.rels[kind] = total
	}
	return counts, nil
}

// countStatement runs one count statement and decodes its single row. An empty
// result is a decode failure: a count always answers exactly one row.
func (s *Store) countStatement(ctx context.Context, op, record, statement string, params map[string]any) (int, error) {
	rows, err := s.query(ctx, op, statement, params)
	if err != nil {
		return 0, err
	}
	if len(rows) == 0 {
		return 0, rowShapeError(record, "total", nil, "the count statement returned no row")
	}
	return rowCount(rows[0], "total", record)
}

// qAmbiguousNodeScan matches the partition nodes carrying more than one reserved
// kind label. It reads the stored label set and lets ClassifyNodeKinds decide,
// so the statement states the population and the Go-side classification states
// the rule.
const qAmbiguousNodeScan = `
MATCH (n {group_id: $group_id})
WHERE size([label IN labels(n) WHERE label IN $owned_labels]) > 1
RETURN n.uuid AS uuid, labels(n) AS labels`

// ambiguousNodes lists the partition nodes whose kind is ambiguous. The label
// filter runs server-side and the classification runs again here, so a dialect
// that answers a wider set still reports only genuinely ambiguous nodes.
func (s *Store) ambiguousNodes(ctx context.Context, partition string) ([]string, error) {
	rows, err := s.query(ctx, opInventoryNamespace, qAmbiguousNodeScan, map[string]any{
		"group_id":     partition,
		"owned_labels": ownedLabelsParam(),
	})
	if err != nil {
		return nil, err
	}
	var out []string
	for _, row := range rows {
		labels, err := rowStringSlice(row, "labels", recordEntityNode)
		if err != nil {
			return nil, err
		}
		// The classification decides, so a dialect that answers a wider set
		// still reports only genuinely ambiguous nodes.
		if _, _, classifyErr := ClassifyNodeKinds(labels); classifyErr != nil {
			out = append(out, rowString(row, "uuid"))
		}
	}
	slices.Sort(out)
	return out, nil
}

// qOwnershipIncidentScan reads the ownership evidence of every relationship
// touching a node of the partition. It is an explicit operator inventory scan,
// not a hot path: the ownership rule itself is evaluated in Go by
// IsOwnedRelationship, so the statement carries evidence and no verdict.
const qOwnershipIncidentScan = `
MATCH (n {group_id: $group_id})-[r]-(m)
RETURN n.uuid AS node_uuid,
       labels(n) AS node_labels,
       type(r) AS rel_type,
       r.uuid AS rel_uuid,
       r.group_id AS rel_group_id,
       startNode(r).group_id AS start_group_id,
       endNode(r).group_id AS end_group_id,
       labels(startNode(r)) AS start_labels,
       labels(endNode(r)) AS end_labels`

// ownershipFindings is the anomaly pair the incident scan produces.
type ownershipFindings struct {
	unowned []string
	foreign []string
}

// ownershipIncidents classifies every relationship incident to a reserved-kind
// node of the partition: a reserved-type relationship failing the ownership
// predicate is reported as unowned, and a relationship outside the reserved type
// set is reported as foreign. Both categories are exactly what makes a guarded
// node deletion of the partition refuse, so clearing them is what the operator
// does before adopting a database or deleting a group.
func (s *Store) ownershipIncidents(ctx context.Context, partition string) (ownershipFindings, error) {
	rows, err := s.query(ctx, opInventoryNamespace, qOwnershipIncidentScan, map[string]any{"group_id": partition})
	if err != nil {
		return ownershipFindings{}, err
	}
	seen := make(map[string]struct{}, len(rows))
	var findings ownershipFindings
	for _, row := range rows {
		nodeLabels, err := rowStringSlice(row, "node_labels", recordEntityNode)
		if err != nil {
			return ownershipFindings{}, err
		}
		if !carriesReservedKind(nodeLabels) {
			continue
		}
		startLabels, err := rowStringSlice(row, "start_labels", recordEntityEdge)
		if err != nil {
			return ownershipFindings{}, err
		}
		endLabels, err := rowStringSlice(row, "end_labels", recordEntityEdge)
		if err != nil {
			return ownershipFindings{}, err
		}
		relUUID := rowString(row, "rel_uuid")
		if relUUID == "" {
			continue
		}
		if _, dup := seen[relUUID]; dup {
			continue
		}
		seen[relUUID] = struct{}{}
		verdict := RelationshipOwnership{
			Type:       rowString(row, "rel_type"),
			GroupID:    rowString(row, "rel_group_id"),
			StartGroup: rowString(row, "start_group_id"),
			EndGroup:   rowString(row, "end_group_id"),
			StartKinds: startLabels,
			EndKinds:   endLabels,
		}
		if IsOwnedRelationship(verdict, partition) {
			continue
		}
		if IsReservedRelationshipType(verdict.Type) {
			findings.unowned = append(findings.unowned, relUUID)
			continue
		}
		findings.foreign = append(findings.foreign, relUUID)
	}
	slices.Sort(findings.unowned)
	slices.Sort(findings.foreign)
	return findings, nil
}

// carriesReservedKind reports whether a stored label set carries at least one
// reserved kind label, which is what makes a node part of the reserved
// namespace.
func carriesReservedKind(labels []string) bool {
	return slices.ContainsFunc(labels, IsReservedNodeLabel)
}

// validationErrorf builds a validation failure: input or stored data that cannot
// be used as asked, reported before any write.
func validationErrorf(op, format string, args ...any) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(format, args...))
}

// rejectionDetail returns the detail of a classified failure, or the whole
// message of an unclassified one. A caller embedding the reason in its own error
// takes the detail, so the recovery guidance is not stated twice.
func rejectionDetail(err error) string {
	typed, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		return err.Error()
	}
	return typed.Detail
}
