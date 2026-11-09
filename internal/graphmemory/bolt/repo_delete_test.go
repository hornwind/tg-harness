package bolt

import (
	"context"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// fakeSeedTime is the creation timestamp every seeded record carries, so a
// hydrated record always has one.
const fakeSeedTime = "2026-01-01T00:00:00+00:00"

// fakeNode is one stored node of the fake graph: its identity properties, its
// complete label set and its stored property map.
type fakeNode struct {
	uuid  string
	group string
	// labels is the complete stored label set, which is what makes an
	// ambiguous node expressible.
	labels []string
	props  map[string]any
}

// fakeRel is one stored relationship. A nil group stands for a relationship
// whose group property is absent, which is the malformed shape the ownership
// predicate must refuse instead of guessing a group.
type fakeRel struct {
	uuid   string
	typ    string
	group  *string
	source *fakeNode
	target *fakeNode
	props  map[string]any
}

// graphFake is a stateful model of the statements these operations dispatch: it
// holds nodes and relationships, answers the reads the operations issue, applies
// the writes to its own state, and counts what it saw.
//
// It exists to prove three things a scripted row responder cannot: that a
// refused guarded statement changed nothing, that an empty input dispatches no
// statement at all, and that an idempotent re-invocation dispatches no mutating
// statement. It classifies a dispatched statement by the query text and refuses
// an unmodeled one, so a new production statement cannot enter the suite
// unmodeled.
type graphFake struct {
	mu         sync.Mutex
	nodes      []*fakeNode
	rels       []*fakeRel
	recorded   []recordedStatement
	dispatched int
	mutating   int
	writes     int
	// relSweepRemovals counts the rows the partition relationship sweep
	// removed, which is what proves the sweep itself deletes relationships
	// rather than leaving them to the node detach.
	relSweepRemovals int

	// failMutatingAt fails the Nth mutating dispatch, which scripts a partial
	// outcome in the middle of a sequential batch.
	failMutatingAt int
	// onMutation runs after every mutating dispatch, which lets a test cancel
	// the caller during a multi-unit sweep.
	onMutation func()
}

func (f *graphFake) newSession(context.Context) (sessionHandle, error) {
	return &graphFakeSession{fake: f}, nil
}

func (f *graphFake) beginTx(context.Context) (txHandle, error) {
	return &graphFakeTx{fake: f}, nil
}

func (f *graphFake) close(context.Context) error { return nil }

// graphFakeSession is one session over the fake graph.
type graphFakeSession struct {
	fake   *graphFake
	closed bool
}

func (s *graphFakeSession) runStatement(_ context.Context, query string, params map[string]any) ([]map[string]any, error) {
	if s.closed {
		return nil, errors.New("statement dispatched on a closed session")
	}
	return s.fake.handle(query, params)
}

func (s *graphFakeSession) close(context.Context) error {
	s.closed = true
	return nil
}

// graphFakeTx is one transaction over the fake graph; the operations under test
// use no transaction, and the type keeps the seam complete.
type graphFakeTx struct{ fake *graphFake }

func (t *graphFakeTx) runStatement(ctx context.Context, query string, params map[string]any) ([]map[string]any, error) {
	return t.fake.handle(query, params)
}

func (t *graphFakeTx) commit(context.Context) error   { return nil }
func (t *graphFakeTx) rollback(context.Context) error { return nil }
func (t *graphFakeTx) close(context.Context) error    { return nil }

// handle classifies one dispatched statement by its text and answers it.
func (f *graphFake) handle(query string, params map[string]any) ([]map[string]any, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.dispatched++
	f.recorded = append(f.recorded, recordedStatement{query: query, params: params})
	switch {
	case strings.Contains(query, "GraphMemoryFact"):
		return f.factStatement(query, params)
	case strings.Contains(query, "DETACH DELETE"):
		return f.guardedDetach(query, params)
	case strings.Contains(query, "\nDELETE e"):
		return f.deleteRels(query, params)
	case strings.Contains(query, "UNWIND $entity_edges"):
		return f.saveRels(params)
	case strings.Contains(query, "UNWIND $nodes"):
		return f.saveNode(query, params)
	case strings.Contains(query, "RETURN count(n) AS total"):
		return f.countNodes(query, params)
	case strings.Contains(query, "RETURN count(e) AS total"):
		return f.countRels(query, params)
	case strings.Contains(query, "ORDER BY n.uuid ASC"):
		return f.pageUUIDs(query, params)
	case strings.Contains(query, "AS node_labels"):
		return f.incidentScan(params)
	case strings.Contains(query, "size(["):
		return f.ambiguousScan(params)
	case strings.Contains(query, "properties(n) AS attributes"):
		return f.readNode(params)
	case strings.Contains(query, "properties(e) AS attributes"):
		return f.readRel(params)
	case strings.Contains(query, "RETURN startNode(e).uuid AS source_node_uuid"):
		return f.readRelPair(params)
	case strings.Contains(query, "a.uuid AS source_node_uuid"):
		return f.factEdgePage(query, params)
	case strings.Contains(query, "RETURN n.uuid AS uuid"):
		return f.nodeExists(query, params)
	default:
		return nil, fmt.Errorf("graphFake: unmodeled statement: %s", query)
	}
}

// dispatchCount reports how many statements were dispatched.
func (f *graphFake) dispatchCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.dispatched
}

// mutatingDispatchCount reports how many dispatched statements carried a write.
func (f *graphFake) mutatingDispatchCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.mutating
}

// writeCount reports how many dispatched statements changed at least one row,
// which is the only honest measure of "nothing was modified".
func (f *graphFake) writeCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.writes
}

// relSweepRemovalCount reports how many relationship rows the partition sweep
// deleted.
func (f *graphFake) relSweepRemovalCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.relSweepRemovals
}

// statements copies the recorded dispatches in order.
func (f *graphFake) statements() []recordedStatement {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]recordedStatement(nil), f.recorded...)
}

// beginMutation counts one mutating dispatch and applies the scripted failure.
func (f *graphFake) beginMutation() error {
	f.mutating++
	if f.failMutatingAt > 0 && f.mutating == f.failMutatingAt {
		return fmt.Errorf("scripted transport failure at mutating dispatch %d", f.mutating)
	}
	if f.onMutation != nil {
		f.onMutation()
	}
	return nil
}

// seedNode stores one node with the given kind labels.
func (f *graphFake) seedNode(uuid, group string, labels []string, props map[string]any) *fakeNode {
	f.mu.Lock()
	defer f.mu.Unlock()
	stored := maps.Clone(props)
	if stored == nil {
		stored = map[string]any{}
	}
	stored["uuid"] = uuid
	stored["group_id"] = group
	stored["created_at"] = fakeSeedTime
	node := &fakeNode{uuid: uuid, group: group, labels: slices.Clone(labels), props: stored}
	f.nodes = append(f.nodes, node)
	return node
}

// seedRel stores one relationship. A nil group writes no group property.
func (f *graphFake) seedRel(uuid, typ string, group *string, source, target *fakeNode) *fakeRel {
	f.mu.Lock()
	defer f.mu.Unlock()
	props := map[string]any{
		"uuid":             uuid,
		"source_node_uuid": source.uuid,
		"target_node_uuid": target.uuid,
		"created_at":       fakeSeedTime,
	}
	if group != nil {
		props["group_id"] = *group
	}
	rel := &fakeRel{uuid: uuid, typ: typ, group: group, source: source, target: target, props: props}
	f.rels = append(f.rels, rel)
	return rel
}

// removeRel drops one relationship from the fake graph.
func (f *graphFake) removeRel(rel *fakeRel) {
	f.rels = slices.DeleteFunc(f.rels, func(candidate *fakeRel) bool { return candidate == rel })
}

// removeNode drops one node from the fake graph.
func (f *graphFake) removeNode(node *fakeNode) {
	f.nodes = slices.DeleteFunc(f.nodes, func(candidate *fakeNode) bool { return candidate == node })
}

// findNode locates a node by its typed identity.
func (f *graphFake) findNode(uuid, group, kind string) *fakeNode {
	for _, node := range f.nodes {
		if node.uuid == uuid && node.group == group && slices.Contains(node.labels, kind) {
			return node
		}
	}
	return nil
}

// relsTouching lists the relationships incident to one node in either
// orientation.
func (f *graphFake) relsTouching(node *fakeNode) []*fakeRel {
	var out []*fakeRel
	for _, rel := range f.rels {
		if rel.source == node || rel.target == node {
			out = append(out, rel)
		}
	}
	return out
}

// hasNode reports whether any node carries the UUID and group, whatever its
// labels.
func (f *graphFake) hasNode(uuid, group string) bool {
	return slices.ContainsFunc(f.nodes, func(node *fakeNode) bool {
		return node.uuid == uuid && node.group == group
	})
}

// hasRel reports whether any relationship carries the type and UUID, whatever
// its group.
func (f *graphFake) hasRel(typ, uuid string) bool {
	return slices.ContainsFunc(f.rels, func(rel *fakeRel) bool {
		return rel.typ == typ && rel.uuid == uuid
	})
}

// saveNode applies one entity node save: the merge pattern finds or creates the
// identity, the label chain sets the label set and the statement replaces the
// property map with the row.
func (f *graphFake) saveNode(query string, params map[string]any) ([]map[string]any, error) {
	if err := f.beginMutation(); err != nil {
		return nil, err
	}
	rows, ok := params["nodes"].([]any)
	if !ok {
		return nil, fmt.Errorf("graphFake: node save parameter is %T", params["nodes"])
	}
	labels := labelChain(query)
	var out []map[string]any
	for _, raw := range rows {
		row, ok := raw.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("graphFake: node row is %T", raw)
		}
		uuid, _ := row["uuid"].(string)
		group, _ := row["group_id"].(string)
		node := f.findNode(uuid, group, string(kindEntityNode))
		if node == nil {
			node = &fakeNode{uuid: uuid, group: group}
			f.nodes = append(f.nodes, node)
		}
		node.labels = slices.Clone(labels)
		node.props = maps.Clone(row)
		out = append(out, map[string]any{"uuid": uuid})
	}
	if len(out) > 0 {
		f.writes++
	}
	return out, nil
}

// saveRels applies one entity edge save: each row matches both endpoints by
// typed identity, merges the relationship identity and replaces its property
// map.
func (f *graphFake) saveRels(params map[string]any) ([]map[string]any, error) {
	if err := f.beginMutation(); err != nil {
		return nil, err
	}
	rows, ok := params["entity_edges"].([]any)
	if !ok {
		return nil, fmt.Errorf("graphFake: edge save parameter is %T", params["entity_edges"])
	}
	var out []map[string]any
	for _, raw := range rows {
		row, ok := raw.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("graphFake: edge row is %T", raw)
		}
		uuid, _ := row["uuid"].(string)
		group, _ := row["group_id"].(string)
		sourceUUID, _ := row["source_node_uuid"].(string)
		targetUUID, _ := row["target_node_uuid"].(string)
		source := f.findNode(sourceUUID, group, string(kindEntityNode))
		target := f.findNode(targetUUID, group, string(kindEntityNode))
		if source == nil || target == nil {
			continue
		}
		rel := f.findFactRel(uuid, group)
		if rel == nil {
			rel = &fakeRel{uuid: uuid, typ: "RELATES_TO", group: new(group), source: source, target: target}
			f.rels = append(f.rels, rel)
		}
		rel.props = maps.Clone(row)
		out = append(out, map[string]any{"uuid": uuid})
	}
	if len(out) > 0 {
		f.writes++
	}
	return out, nil
}

// findFactRel locates a fact relationship by its typed identity.
func (f *graphFake) findFactRel(uuid, group string) *fakeRel {
	for _, rel := range f.rels {
		if rel.uuid == uuid && rel.typ == "RELATES_TO" && rel.group != nil && *rel.group == group {
			return rel
		}
	}
	return nil
}

// deleteRels applies the typed fact-edge delete: the relationship type and the
// endpoint kinds come from the statement, the partition and UUIDs from its
// parameters.
func (f *graphFake) deleteRels(query string, params map[string]any) ([]map[string]any, error) {
	if err := f.beginMutation(); err != nil {
		return nil, err
	}
	typ := relTypeIn(query)
	sourceKind, targetKind := endpointKinds(relKind(typ))
	group, _ := params["group_id"].(string)
	// A statement without the UUID predicate sweeps the whole typed population
	// of the partition, which is the form a group deletion dispatches.
	filtered := strings.Contains(query, "WHERE e.uuid IN $uuids")
	uuids := stringSet(params["uuids"])
	removed := 0
	f.rels = slices.DeleteFunc(f.rels, func(rel *fakeRel) bool {
		matched := rel.typ == typ &&
			rel.group != nil && *rel.group == group &&
			rel.source.group == group && rel.target.group == group &&
			slices.Contains(rel.source.labels, string(sourceKind)) &&
			slices.Contains(rel.target.labels, string(targetKind)) &&
			(!filtered || uuids[rel.uuid])
		if matched {
			removed++
		}
		return matched
	})
	if removed > 0 {
		f.writes++
		f.relSweepRemovals += removed
	}
	return nil, nil
}

// guardedDetach applies one guarded node-destructive statement: it evaluates the
// documented ownership predicate over the incident relationships, gates the whole
// call on every target being safe, and detaches only when the gate allows it.
func (f *graphFake) guardedDetach(query string, params map[string]any) ([]map[string]any, error) {
	if err := f.beginMutation(); err != nil {
		return nil, err
	}
	kind := nodeKindIn(query)
	group, _ := params["group_id"].(string)
	uuids := stringSet(params["uuids"])
	ownedTypes, _ := params["owned_types"].([]string)
	ownedLabels, _ := params["owned_labels"].([]string)
	var targets []*fakeNode
	for _, node := range f.nodes {
		if node.group != group || !slices.Contains(node.labels, string(kind)) {
			continue
		}
		if len(uuids) > 0 && !uuids[node.uuid] {
			continue
		}
		targets = append(targets, node)
	}
	slices.SortFunc(targets, func(a, b *fakeNode) int { return strings.Compare(a.uuid, b.uuid) })

	rows := make([]map[string]any, len(targets))
	allSafe := true
	for i, node := range targets {
		incident := f.relsTouching(node)
		safe := true
		edgeUUIDs := make([]any, 0, len(incident))
		for _, rel := range incident {
			if !fakeOwnedRelationship(rel, group, ownedTypes, ownedLabels) {
				safe = false
			}
			edgeUUIDs = append(edgeUUIDs, rel.uuid)
		}
		if !safe {
			allSafe = false
		}
		rows[i] = map[string]any{"uuid": node.uuid, "safe": safe, "edge_uuids": edgeUUIDs}
	}
	// The gate is read from the statement, not assumed: a statement that
	// deletes unconditionally is modeled as deleting unconditionally, which is
	// what makes the fold itself observable to a test.
	if !gateAllows(query, allSafe) {
		return rows, nil
	}
	touched := 0
	for _, node := range targets {
		for _, rel := range f.relsTouching(node) {
			f.removeRel(rel)
			touched++
		}
		f.removeNode(node)
		touched++
	}
	if touched > 0 {
		f.writes++
	}
	return rows, nil
}

// gateAllows evaluates the gate clause of one guarded statement. The documented
// form folds the per-node verdicts; an unconditional gate permits the delete
// whatever they say.
func gateAllows(query string, allSafe bool) bool {
	if strings.Contains(query, "true AS allowed") {
		return true
	}
	return allSafe
}

// fakeOwnedRelationship is the test-side reading of the ownership rule, written
// from the stored evidence rather than from the production predicate.
func fakeOwnedRelationship(rel *fakeRel, group string, types, labels []string) bool {
	if !slices.Contains(types, rel.typ) {
		return false
	}
	if rel.group == nil || *rel.group != group {
		return false
	}
	if rel.source.group != group || rel.target.group != group {
		return false
	}
	return oneReservedLabel(rel.source.labels, labels) && oneReservedLabel(rel.target.labels, labels)
}

// oneReservedLabel reports whether the set carries exactly one of the reserved
// labels.
func oneReservedLabel(nodeLabels, reserved []string) bool {
	count := 0
	for _, label := range nodeLabels {
		if slices.Contains(reserved, label) {
			count++
		}
	}
	return count == 1
}

// countNodes applies one partition node count.
func (f *graphFake) countNodes(query string, params map[string]any) ([]map[string]any, error) {
	kind := nodeKindIn(query)
	group, _ := params["group_id"].(string)
	total := 0
	for _, node := range f.nodes {
		if node.group == group && slices.Contains(node.labels, string(kind)) {
			total++
		}
	}
	return []map[string]any{{"total": int64(total)}}, nil
}

// countRels applies one owned relationship count.
func (f *graphFake) countRels(query string, params map[string]any) ([]map[string]any, error) {
	typ := relTypeIn(query)
	sourceKind, targetKind := endpointKinds(relKind(typ))
	group, _ := params["group_id"].(string)
	total := 0
	for _, rel := range f.rels {
		if rel.typ != typ || rel.group == nil || *rel.group != group {
			continue
		}
		if !slices.Contains(rel.source.labels, string(sourceKind)) || !slices.Contains(rel.target.labels, string(targetKind)) {
			continue
		}
		// The statement fixes the endpoint partitions too, so an endpoint in
		// another group puts the relationship outside the counted population.
		if rel.source.group != group || rel.target.group != group {
			continue
		}
		total++
	}
	return []map[string]any{{"total": int64(total)}}, nil
}

// pageUUIDs applies one partition page read.
func (f *graphFake) pageUUIDs(query string, params map[string]any) ([]map[string]any, error) {
	kind := nodeKindIn(query)
	group, _ := params["group_id"].(string)
	limit := pageLimit(query)
	var uuids []string
	for _, node := range f.nodes {
		if node.group == group && slices.Contains(node.labels, string(kind)) {
			uuids = append(uuids, node.uuid)
		}
	}
	slices.Sort(uuids)
	if limit > 0 && len(uuids) > limit {
		uuids = uuids[:limit]
	}
	rows := make([]map[string]any, len(uuids))
	for i, uuid := range uuids {
		rows[i] = map[string]any{"uuid": uuid}
	}
	return rows, nil
}

// ambiguousScan applies one ambiguous-kind node scan.
func (f *graphFake) ambiguousScan(params map[string]any) ([]map[string]any, error) {
	group, _ := params["group_id"].(string)
	ownedLabels, _ := params["owned_labels"].([]string)
	derived, _ := params["derived_label"].(string)
	var rows []map[string]any
	for _, node := range f.nodes {
		if node.group != group {
			continue
		}
		count := 0
		for _, label := range node.labels {
			if slices.Contains(ownedLabels, label) {
				count++
			}
		}
		// A derived-record node is ambiguous as soon as it carries any second
		// label, whatever namespace that label belongs to.
		carriesDerived := derived != "" && slices.Contains(node.labels, derived) && len(node.labels) > 1
		if count > 1 || carriesDerived {
			rows = append(rows, map[string]any{"uuid": node.uuid, "labels": anyStrings(node.labels)})
		}
	}
	return rows, nil
}

// incidentScan applies one ownership incident scan: one row per relationship
// touching a node of the partition, carrying the evidence and no verdict.
func (f *graphFake) incidentScan(params map[string]any) ([]map[string]any, error) {
	group, _ := params["group_id"].(string)
	var rows []map[string]any
	for _, node := range f.nodes {
		if node.group != group {
			continue
		}
		for _, rel := range f.relsTouching(node) {
			row := map[string]any{
				"node_uuid":      node.uuid,
				"node_labels":    anyStrings(node.labels),
				"rel_type":       rel.typ,
				"rel_uuid":       rel.uuid,
				"start_group_id": rel.source.group,
				"end_group_id":   rel.target.group,
				"start_labels":   anyStrings(rel.source.labels),
				"end_labels":     anyStrings(rel.target.labels),
			}
			if rel.group != nil {
				row["rel_group_id"] = *rel.group
			} else {
				row["rel_group_id"] = nil
			}
			rows = append(rows, row)
		}
	}
	return rows, nil
}

// readNode applies one typed entity node read, by UUID or by name set.
func (f *graphFake) readNode(params map[string]any) ([]map[string]any, error) {
	group, _ := params["group_id"].(string)
	if names, present := params["names"]; present {
		wanted := stringSet(names)
		var rows []map[string]any
		for _, node := range f.nodes {
			if node.group != group || !slices.Contains(node.labels, string(kindEntityNode)) {
				continue
			}
			if wanted[textProp(node.props, "name")] {
				rows = append(rows, graphNodeReadRow(node))
			}
		}
		return rows, nil
	}
	uuid, _ := params["uuid"].(string)
	node := f.findNode(uuid, group, string(kindEntityNode))
	if node == nil {
		return nil, nil
	}
	return []map[string]any{graphNodeReadRow(node)}, nil
}

// readRel applies one typed entity edge read.
func (f *graphFake) readRel(params map[string]any) ([]map[string]any, error) {
	uuid, _ := params["uuid"].(string)
	group, _ := params["group_id"].(string)
	rel := f.findFactRel(uuid, group)
	if rel == nil {
		return nil, nil
	}
	row := map[string]any{
		"uuid":             rel.uuid,
		"source_node_uuid": rel.source.uuid,
		"target_node_uuid": rel.target.uuid,
		"group_id":         rowValue(rel.props, "group_id"),
		"created_at":       rowValue(rel.props, "created_at"),
		"name":             rowValue(rel.props, "name"),
		"fact":             rowValue(rel.props, "fact"),
		"episodes":         rowValue(rel.props, "episodes"),
		"expired_at":       rowValue(rel.props, "expired_at"),
		"valid_at":         rowValue(rel.props, "valid_at"),
		"invalid_at":       rowValue(rel.props, "invalid_at"),
		"reference_time":   rowValue(rel.props, "reference_time"),
		"attributes":       maps.Clone(rel.props),
	}
	return []map[string]any{row}, nil
}

// readRelPair applies one stored endpoint pair read.
func (f *graphFake) readRelPair(params map[string]any) ([]map[string]any, error) {
	uuid, _ := params["uuid"].(string)
	group, _ := params["group_id"].(string)
	rel := f.findFactRel(uuid, group)
	if rel == nil {
		return nil, nil
	}
	return []map[string]any{{
		"source_node_uuid": rel.source.uuid,
		"target_node_uuid": rel.target.uuid,
	}}, nil
}

// nodeExists applies one typed endpoint existence read.
func (f *graphFake) nodeExists(query string, params map[string]any) ([]map[string]any, error) {
	kind := nodeKindIn(query)
	uuid, _ := params["uuid"].(string)
	group, _ := params["group_id"].(string)
	if f.findNode(uuid, group, string(kind)) == nil {
		return nil, nil
	}
	return []map[string]any{{"uuid": uuid}}, nil
}

// nodeReadRow renders one stored node as the projection the reads decode.
func graphNodeReadRow(node *fakeNode) map[string]any {
	return map[string]any{
		"uuid":       node.uuid,
		"name":       rowValue(node.props, "name"),
		"group_id":   node.group,
		"created_at": rowValue(node.props, "created_at"),
		"summary":    rowValue(node.props, "summary"),
		"labels":     anyStrings(node.labels),
		"attributes": maps.Clone(node.props),
	}
}

// rowValue reads one stored property, nil when the record does not carry it.
func rowValue(props map[string]any, key string) any { return props[key] }

// anyStrings widens a string slice into the list shape a decoded row carries.
func anyStrings(values []string) []any {
	out := make([]any, len(values))
	for i, value := range values {
		out[i] = value
	}
	return out
}

// stringSet collects the string elements of a parameter list.
func stringSet(raw any) map[string]bool {
	out := make(map[string]bool)
	switch values := raw.(type) {
	case []string:
		for _, value := range values {
			out[value] = true
		}
	case []any:
		for _, value := range values {
			if text, ok := value.(string); ok {
				out[text] = true
			}
		}
	}
	return out
}

// labelChain reads the interpolated label chain of one entity node save.
func labelChain(query string) []string {
	const marker = "\nSET n:"
	index := strings.Index(query, marker)
	if index < 0 {
		return nil
	}
	chain := query[index+len(marker):]
	if end := strings.IndexByte(chain, '\n'); end >= 0 {
		chain = chain[:end]
	}
	return strings.Split(chain, ":")
}

// nodeKindIn finds the reserved node kind a statement matches on.
func nodeKindIn(query string) nodeKind {
	for _, kind := range nodeKinds {
		if strings.Contains(query, fmt.Sprintf("(n:%s ", kind)) {
			return kind
		}
	}
	return ""
}

// relTypeIn finds the reserved relationship type a statement matches on.
func relTypeIn(query string) string {
	for _, kind := range relKinds {
		if strings.Contains(query, fmt.Sprintf("[e:%s ", kind)) {
			return string(kind)
		}
	}
	return ""
}

// pageLimit reads the interpolated LIMIT of one page statement.
func pageLimit(query string) int {
	index := strings.LastIndex(query, "LIMIT ")
	if index < 0 {
		return 0
	}
	value, err := strconv.Atoi(strings.TrimSpace(query[index+len("LIMIT "):]))
	if err != nil {
		return 0
	}
	return value
}

// graphHarness wires a store to the fake graph with readiness satisfied.
type graphHarness struct {
	store *Store
	fake  *graphFake
}

func newGraphHarness(t *testing.T) *graphHarness {
	t.Helper()
	root, err := newRoot(testConfig(), readyDialect())
	if err != nil {
		t.Fatalf("newRoot: %v", err)
	}
	fake := &graphFake{}
	root.connect = func(context.Context, targetSpec) (driverHandle, error) { return fake, nil }
	t.Cleanup(func() { _ = root.Close() })
	if err := root.EnsureReady(context.Background()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	return &graphHarness{store: NewStore(root), fake: fake}
}

// seedEntity stores one entity node of a partition.
func (h *graphHarness) seedEntity(uuid, group string) *fakeNode {
	return h.fake.seedNode(uuid, group, []string{string(kindEntityNode)}, nil)
}

// seedKind stores one node of a reserved kind.
func (h *graphHarness) seedKind(uuid, group string, kind nodeKind) *fakeNode {
	return h.fake.seedNode(uuid, group, []string{string(kind)}, nil)
}

// assertRefused requires a validation-kind refusal carrying every fragment.
func assertRefused(t *testing.T, err error, fragments ...string) {
	t.Helper()
	if err == nil {
		t.Fatal("want a refusal, got nil")
	}
	typed, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("want a classified error, got %T: %v", err, err)
	}
	if typed.Kind != grapherr.KindValidation {
		t.Fatalf("want a validation-kind refusal, got kind %v: %v", typed.Kind, err)
	}
	for _, fragment := range fragments {
		if !strings.Contains(err.Error(), fragment) {
			t.Fatalf("refusal lacks %q: %v", fragment, err)
		}
	}
}

// assertNoMutation proves that no dispatched statement changed a row.
func assertNoMutation(t *testing.T, fake *graphFake) {
	t.Helper()
	if writes := fake.writeCount(); writes != 0 {
		t.Fatalf("%d mutating statement(s) changed rows; the operation must fail before mutation", writes)
	}
}
func TestDeleteEntityEdgesKindRestricted(t *testing.T) {
	h := newGraphHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	episode := h.seedKind("e1", "g1", kindEpisodicNode)
	h.fake.seedRel("x", "RELATES_TO", new("g1"), first, second)
	h.fake.seedRel("x", "MENTIONS", new("g1"), episode, first)

	if err := h.store.DeleteEntityEdges(t.Context(), new("g1"), []string{"x"}); err != nil {
		t.Fatalf("DeleteEntityEdges: %v", err)
	}
	if h.fake.hasRel("RELATES_TO", "x") {
		t.Fatal("the fact edge sharing the deleted UUID survives")
	}
	if !h.fake.hasRel("MENTIONS", "x") {
		t.Fatal("a MENTIONS edge sharing the UUID was deleted: a UUID alone must never be a delete key")
	}
	if writes := h.fake.writeCount(); writes != 1 {
		t.Fatalf("want exactly one mutating statement, saw %d", writes)
	}
}

func TestDeleteEntityEdgesEmptyInputSkipsDispatch(t *testing.T) {
	h := newGraphHarness(t)
	if err := h.store.DeleteEntityEdges(t.Context(), new("g1"), nil); err != nil {
		t.Fatalf("DeleteEntityEdges: %v", err)
	}
	if dispatches := h.fake.dispatchCount(); dispatches != 0 {
		t.Fatalf("an empty UUID list dispatched %d statement(s)", dispatches)
	}
}

func TestDeleteEntityEdgesNoCascade(t *testing.T) {
	h := newGraphHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	h.fake.seedRel("x", "RELATES_TO", new("g1"), first, second)

	if err := h.store.DeleteEntityEdges(t.Context(), new("g1"), []string{"x", "x"}); err != nil {
		t.Fatalf("DeleteEntityEdges: %v", err)
	}
	if h.fake.hasRel("RELATES_TO", "x") {
		t.Fatal("the fact edge survives")
	}
	if !h.fake.hasNode("a", "g1") || !h.fake.hasNode("b", "g1") {
		t.Fatal("an edge delete cascaded into its endpoints")
	}
	if dispatches := h.fake.mutatingDispatchCount(); dispatches != 1 {
		t.Fatalf("a duplicated UUID dispatched %d mutating statements, want 1", dispatches)
	}
}

func TestGuardedNodeDeleteForeignEdgeFailsBeforeMutation(t *testing.T) {
	h := newGraphHarness(t)
	node := h.seedEntity("n", "g1")
	other := h.seedNodeInGroup(t, "foreign", "Widget")
	h.fake.seedRel("f1", "WORKS_WITH", new("g1"), node, other)

	err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"n"})
	assertRefused(t, err, "deleted nothing", "g1")
	assertNoMutation(t, h.fake)
	if !h.fake.hasNode("n", "g1") {
		t.Fatal("the refused node was deleted")
	}
	if !h.fake.hasRel("WORKS_WITH", "f1") {
		t.Fatal("the foreign relationship was detached")
	}
}

func TestGuardedNodeDeleteCrossGroupIncident(t *testing.T) {
	h := newGraphHarness(t)
	node := h.seedEntity("n", "g1")
	other := h.seedEntity("other", "g2")
	h.fake.seedRel("cross", "RELATES_TO", new("g1"), node, other)

	err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"n"})
	assertRefused(t, err, "deleted nothing", "are intact")
	assertNoMutation(t, h.fake)
	if !h.fake.hasRel("RELATES_TO", "cross") {
		t.Fatal("a cross-group relationship was detached")
	}
}

func TestGuardedNodeDeleteMalformedIncident(t *testing.T) {
	h := newGraphHarness(t)
	node := h.seedEntity("n", "g1")
	other := h.seedEntity("other", "g1")
	h.fake.seedRel("no-group", "RELATES_TO", nil, node, other)

	err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"n"})
	assertRefused(t, err, "deleted nothing", "are intact")
	assertNoMutation(t, h.fake)
	if !h.fake.hasRel("RELATES_TO", "no-group") {
		t.Fatal("a relationship without a group property was detached")
	}
}

func TestGuardedNodeDeleteBatchAllOrNothing(t *testing.T) {
	h := newGraphHarness(t)
	safe := h.seedEntity("safe", "g1")
	unsafe := h.seedEntity("unsafe", "g1")
	h.fake.seedRel("owned", "RELATES_TO", new("g1"), safe, unsafe)
	foreign := h.seedNodeInGroup(t, "widget", "Widget")
	h.fake.seedRel("foreign", "WORKS_WITH", new("g1"), unsafe, foreign)

	err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"safe", "unsafe"})
	assertRefused(t, err, "unsafe", "deleted nothing")
	assertNoMutation(t, h.fake)
	if !h.fake.hasNode("safe", "g1") || !h.fake.hasNode("unsafe", "g1") {
		t.Fatal("one unsafe member of the batch did not stop the whole call")
	}
	if !h.fake.hasRel("RELATES_TO", "owned") {
		t.Fatal("an owned relationship was detached by a refused call")
	}
}

func TestGuardedNodeDeleteOwnedIncidentSucceeds(t *testing.T) {
	h := newGraphHarness(t)
	episode := h.seedKind("ep", "g1", kindEpisodicNode)
	node := h.seedEntity("n", "g1")
	h.fake.seedRel("m1", "MENTIONS", new("g1"), episode, node)
	h.fake.seedRel("r1", "RELATES_TO", new("g1"), node, episode)

	if err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"n"}); err != nil {
		t.Fatalf("DeleteEntityNodes: %v", err)
	}
	if h.fake.hasNode("n", "g1") {
		t.Fatal("the node survives its successful deletion")
	}
	if h.fake.hasRel("MENTIONS", "m1") || h.fake.hasRel("RELATES_TO", "r1") {
		t.Fatal("an owned incident relationship survives the detach")
	}
	if !h.fake.hasNode("ep", "g1") {
		t.Fatal("a node that was only an incident endpoint was deleted")
	}
}

// TestGuardedNodeDeleteRefusalMarksKnownNoMutation pins the storage half of the
// no-mutation contract: a refusal the guarded statement proved possible before
// any row changed carries the structural marker, and a failure that proves
// nothing about the graph does not.
func TestGuardedNodeDeleteRefusalMarksKnownNoMutation(t *testing.T) {
	t.Run("ownership refusal is marked", func(t *testing.T) {
		h := newGraphHarness(t)
		node := h.seedEntity("n", "g1")
		other := h.seedNodeInGroup(t, "foreign", "Widget")
		h.fake.seedRel("f1", "WORKS_WITH", new("g1"), node, other)

		err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"n"})
		assertRefused(t, err, "deleted nothing", "g1")
		var marked interface{ KnownNoMutation() bool }
		if !errors.As(err, &marked) || !marked.KnownNoMutation() {
			t.Fatalf("the ownership refusal must carry the no-mutation marker: %v", err)
		}
	})

	t.Run("transport failure stays unmarked", func(t *testing.T) {
		h := newGraphHarness(t)
		h.seedEntity("n", "g1")
		h.fake.failMutatingAt = 1

		err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"n"})
		if err == nil {
			t.Fatal("want the scripted transport failure, got nil")
		}
		var marked interface{ KnownNoMutation() bool }
		if errors.As(err, &marked) {
			t.Fatalf("a transport failure must not carry the no-mutation marker: %v", err)
		}
	})
}

// TestGuardedNodeDeleteRemovesOwnedMembershipEdge pins that a membership edge is
// not in the refusal set and is detached atomically with the node, while its
// other endpoint survives.
func TestGuardedNodeDeleteRemovesOwnedMembershipEdge(t *testing.T) {
	h := newGraphHarness(t)
	community := h.seedKind("c1", "g1", kindCommunityNode)
	node := h.seedEntity("n", "g1")
	h.fake.seedRel("mem", "HAS_MEMBER", new("g1"), community, node)

	if err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"n"}); err != nil {
		t.Fatalf("DeleteEntityNodes: %v", err)
	}
	if h.fake.hasNode("n", "g1") {
		t.Fatal("the node survives its successful deletion")
	}
	if h.fake.hasRel("HAS_MEMBER", "mem") {
		t.Fatal("the membership edge survives the detach")
	}
	if !h.fake.hasNode("c1", "g1") {
		t.Fatal("the community endpoint was deleted with the node")
	}
}

func TestDeleteEpisodeReturnsIncidentEdgeUUIDs(t *testing.T) {
	h := newGraphHarness(t)
	episode := h.seedKind("ep", "g1", kindEpisodicNode)
	successor := h.seedKind("ep2", "g1", kindEpisodicNode)
	entity := h.seedEntity("n", "g1")
	saga := h.seedKind("s", "g1", kindSagaNode)
	h.fake.seedRel("m1", "MENTIONS", new("g1"), episode, entity)
	h.fake.seedRel("n1", "NEXT_EPISODE", new("g1"), episode, successor)
	h.fake.seedRel("h1", "HAS_EPISODE", new("g1"), saga, episode)

	incidents, err := h.store.DeleteEpisodeNode(t.Context(), new("g1"), "ep")
	if err != nil {
		t.Fatalf("DeleteEpisodeNode: %v", err)
	}
	want := []string{"h1", "m1", "n1"}
	if !slices.Equal(incidents, want) {
		t.Fatalf("incident UUIDs = %v, want %v", incidents, want)
	}
	if h.fake.hasNode("ep", "g1") {
		t.Fatal("the episode survives")
	}
	for _, uuid := range want {
		if slices.ContainsFunc([]string{"MENTIONS", "NEXT_EPISODE", "HAS_EPISODE"}, func(typ string) bool {
			return h.fake.hasRel(typ, uuid)
		}) {
			t.Fatalf("the incident relationship %s survives the detach", uuid)
		}
	}
	if !h.fake.hasNode("s", "g1") || !h.fake.hasNode("ep2", "g1") || !h.fake.hasNode("n", "g1") {
		t.Fatal("an incident endpoint was deleted with the episode")
	}
}

func TestDeleteEpisodeMissesAreIndistinguishable(t *testing.T) {
	t.Run("absent", func(t *testing.T) {
		h := newGraphHarness(t)
		incidents, err := h.store.DeleteEpisodeNode(t.Context(), new("g1"), "missing")
		if err != nil || incidents != nil {
			t.Fatalf("absent episode = (%v, %v), want (nil, nil)", incidents, err)
		}
		assertNoMutation(t, h.fake)
	})
	t.Run("other-group", func(t *testing.T) {
		h := newGraphHarness(t)
		h.seedKind("ep", "g2", kindEpisodicNode)
		incidents, err := h.store.DeleteEpisodeNode(t.Context(), new("g1"), "ep")
		if err != nil || incidents != nil {
			t.Fatalf("cross-group episode = (%v, %v), want (nil, nil)", incidents, err)
		}
		assertNoMutation(t, h.fake)
		if !h.fake.hasNode("ep", "g2") {
			t.Fatal("the episode of another partition was deleted")
		}
	})
	t.Run("already-deleted", func(t *testing.T) {
		h := newGraphHarness(t)
		h.seedKind("ep", "g1", kindEpisodicNode)
		if _, err := h.store.DeleteEpisodeNode(t.Context(), new("g1"), "ep"); err != nil {
			t.Fatalf("first deletion: %v", err)
		}
		incidents, err := h.store.DeleteEpisodeNode(t.Context(), new("g1"), "ep")
		if err != nil || incidents != nil {
			t.Fatalf("repeated deletion = (%v, %v), want (nil, nil)", incidents, err)
		}
	})
}

func TestDeleteGroupIdempotent(t *testing.T) {
	h := newGraphHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	episode := h.seedKind("e1", "g1", kindEpisodicNode)
	h.fake.seedRel("r1", "RELATES_TO", new("g1"), first, second)
	h.fake.seedRel("m1", "MENTIONS", new("g1"), episode, first)

	if err := h.store.DeleteGroup(t.Context(), new("g1")); err != nil {
		t.Fatalf("DeleteGroup: %v", err)
	}
	if h.fake.hasNode("a", "g1") || h.fake.hasNode("b", "g1") || h.fake.hasNode("e1", "g1") {
		t.Fatal("an owned node survives the group deletion")
	}
	if h.fake.hasRel("RELATES_TO", "r1") || h.fake.hasRel("MENTIONS", "m1") {
		t.Fatal("an owned relationship survives the group deletion")
	}
	// The relationship units must delete the rows themselves: the node detach
	// afterwards cannot be the only thing that removed them.
	if removed := h.fake.relSweepRemovalCount(); removed != 2 {
		t.Fatalf("the relationship sweep removed %d rows, want both seeded relationships", removed)
	}
	writes := h.fake.writeCount()
	mutations := h.fake.mutatingDispatchCount()

	if err := h.store.DeleteGroup(t.Context(), new("g1")); err != nil {
		t.Fatalf("repeated DeleteGroup: %v", err)
	}
	if got := h.fake.writeCount(); got != writes {
		t.Fatalf("the repeated call changed %d more statements", got-writes)
	}
	if got := h.fake.mutatingDispatchCount(); got != mutations {
		t.Fatalf("the repeated call dispatched %d mutating statement(s)", got-mutations)
	}
}

func TestDeleteGroupDefaultPartitionSpellingsAgree(t *testing.T) {
	replay := func(group *string) []recordedStatement {
		h := newGraphHarness(t)
		first := h.seedEntity("a", reservedPartition)
		second := h.seedEntity("b", reservedPartition)
		h.fake.seedRel("r1", "RELATES_TO", new(reservedPartition), first, second)
		if err := h.store.DeleteGroup(t.Context(), group); err != nil {
			t.Fatalf("DeleteGroup: %v", err)
		}
		return h.fake.statements()
	}
	nilRun := replay(nil)
	underscoreRun := replay(new(reservedPartition))
	if len(nilRun) != len(underscoreRun) {
		t.Fatalf("nil dispatched %d statements and %q dispatched %d", len(nilRun), reservedPartition, len(underscoreRun))
	}
	for i := range nilRun {
		if nilRun[i].query != underscoreRun[i].query {
			t.Fatalf("statement %d differs between the two default-partition spellings", i)
		}
		if fmt.Sprintf("%v", nilRun[i].params) != fmt.Sprintf("%v", underscoreRun[i].params) {
			t.Fatalf("statement %d parameters differ between the two default-partition spellings", i)
		}
	}
}

func TestDeleteGroupExplicitEmptyPartitionDistinct(t *testing.T) {
	h := newGraphHarness(t)
	h.seedEntity("default", reservedPartition)
	h.seedEntity("explicit", "")

	if err := h.store.DeleteGroup(t.Context(), new("")); err != nil {
		t.Fatalf("DeleteGroup: %v", err)
	}
	if h.fake.hasNode("explicit", "") {
		t.Fatal("the explicit-empty partition was not deleted")
	}
	if !h.fake.hasNode("default", reservedPartition) {
		t.Fatal("the reserved default partition was deleted by the explicit-empty sweep")
	}
	for _, statement := range h.fake.statements() {
		if group, ok := statement.params["group_id"].(string); ok && group == reservedPartition {
			t.Fatal("the explicit-empty sweep filtered on the reserved default partition")
		}
		if strings.Contains(statement.query, "\nDELETE e") {
			t.Fatal("a partition without relationships dispatched a relationship sweep")
		}
	}
}

func TestDeleteGroupIsolation(t *testing.T) {
	h := newGraphHarness(t)
	a1 := h.seedEntity("a1", "A")
	a2 := h.seedEntity("a2", "A")
	b1 := h.seedEntity("b1", "B")
	b2 := h.seedEntity("b2", "B")
	h.fake.seedRel("ra", "RELATES_TO", new("A"), a1, a2)
	h.fake.seedRel("rb", "RELATES_TO", new("B"), b1, b2)

	if err := h.store.DeleteGroup(t.Context(), new("A")); err != nil {
		t.Fatalf("DeleteGroup: %v", err)
	}
	if h.fake.hasNode("a1", "A") || h.fake.hasRel("RELATES_TO", "ra") {
		t.Fatal("the swept partition keeps owned rows")
	}
	if !h.fake.hasNode("b1", "B") || !h.fake.hasNode("b2", "B") || !h.fake.hasRel("RELATES_TO", "rb") {
		t.Fatal("another partition was touched")
	}
	for _, statement := range h.fake.statements() {
		if group, ok := statement.params["group_id"].(string); ok && group == "B" {
			t.Fatal("a statement of the sweep carried the other partition")
		}
		if hasDDL(statement.query) {
			t.Fatalf("the sweep dispatched DDL: %s", statement.query)
		}
	}
}

func TestDeleteGroupCancellationReportsScope(t *testing.T) {
	h := newGraphHarness(t)
	first := h.seedEntity("a", "A")
	second := h.seedEntity("b", "A")
	h.fake.seedRel("r1", "RELATES_TO", new("A"), first, second)

	ctx, cancel := context.WithCancel(t.Context())
	h.fake.onMutation = cancel

	err := h.store.DeleteGroup(ctx, new("A"))
	typed, ok := errors.AsType[*grapherr.Error](err)
	if !ok || typed.Kind != grapherr.KindCancelled {
		t.Fatalf("want a cancellation-kind error, got %T: %v", err, err)
	}
	for _, fragment := range []string{"stopped at unit", "units completed", "completed units stay deleted", "Re-invoke"} {
		if !strings.Contains(err.Error(), fragment) {
			t.Fatalf("the cancellation does not state the scope (%q): %v", fragment, err)
		}
	}
	if !h.fake.hasNode("a", "A") {
		t.Fatal("the units after the stopping one were attempted")
	}
}

func TestDeleteGroupRefusalReportsScope(t *testing.T) {
	h := newGraphHarness(t)
	owned := h.seedEntity("owned", "A")
	h.seedEntity("other", "A")
	foreign := h.seedNodeInGroup(t, "widget", "Widget")
	stray := h.fake.seedRel("stray", "WORKS_WITH", new("A"), owned, foreign)

	err := h.store.DeleteGroup(t.Context(), new("A"))
	assertRefused(t, err, "stopped at unit", "not attempted", "deleted nothing")

	h.fake.removeRel(stray)
	if err := h.store.DeleteGroup(t.Context(), new("A")); err != nil {
		t.Fatalf("re-invoked DeleteGroup after repair: %v", err)
	}
	if h.fake.hasNode("owned", "A") {
		t.Fatal("the re-invoked sweep did not complete")
	}
}

func TestDeleteCommunitiesGuarded(t *testing.T) {
	t.Run("owned-membership", func(t *testing.T) {
		h := newGraphHarness(t)
		community := h.seedKind("c1", "g1", kindCommunityNode)
		member := h.seedEntity("m1", "g1")
		h.fake.seedRel("mem", "HAS_MEMBER", new("g1"), community, member)

		if err := h.store.DeleteCommunities(t.Context(), new("g1")); err != nil {
			t.Fatalf("DeleteCommunities: %v", err)
		}
		if h.fake.hasNode("c1", "g1") || h.fake.hasRel("HAS_MEMBER", "mem") {
			t.Fatal("the community or its membership survives")
		}
		if !h.fake.hasNode("m1", "g1") {
			t.Fatal("a member was deleted with the community")
		}
	})
	t.Run("foreign-incident", func(t *testing.T) {
		h := newGraphHarness(t)
		community := h.seedKind("c1", "g1", kindCommunityNode)
		other := h.fake.seedNode("x", "g1", []string{"Widget", string(kindCommunityNode)}, nil)
		h.fake.seedRel("bad", "RELATED", new("g1"), community, other)

		err := h.store.DeleteCommunities(t.Context(), new("g1"))
		assertRefused(t, err, "deleted nothing", "are intact")
		assertNoMutation(t, h.fake)
		if !h.fake.hasNode("c1", "g1") {
			t.Fatal("the community was deleted despite the refusal")
		}
	})
}

func TestEveryDetachDeleteIsGuarded(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("listing the package: %v", err)
	}
	fset := token.NewFileSet()
	// A domain-node deletion must prove the ownership predicate; a derived-record
	// deletion must prove, inside the same statement, that the record is the
	// single isolated projection of the identity it names. Both forms carry the
	// partition, so a statement that carries neither gate fails.
	domainMarkers := []string{"all(", "$owned_types", "$owned_labels", "startNode(", "endNode(", "group_id = $group_id",
		"all(target IN targets WHERE target.safe)"}
	projectionMarkers := []string{"all(p IN raw WHERE", "p.copies = 1", "p.incidents = 0", "$group_id",
		"GraphMemoryFact", "CASE WHEN projection_safe"}
	var found []string
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".go") {
			continue
		}
		file, parseErr := parser.ParseFile(fset, entry.Name(), nil, 0)
		if parseErr != nil {
			t.Fatalf("parsing %s: %v", entry.Name(), parseErr)
		}
		{
			ast.Inspect(file, func(node ast.Node) bool {
				decl, ok := node.(*ast.GenDecl)
				if !ok || decl.Tok != token.CONST {
					return true
				}
				for _, spec := range decl.Specs {
					valueSpec, ok := spec.(*ast.ValueSpec)
					if !ok {
						continue
					}
					for i, value := range valueSpec.Values {
						literal, ok := value.(*ast.BasicLit)
						if !ok || literal.Kind != token.STRING {
							continue
						}
						text, err := strconv.Unquote(literal.Value)
						if err != nil || !strings.Contains(text, "DETACH DELETE") {
							continue
						}
						name := fmt.Sprintf("%s[%d]", valueSpec.Names[min(i, len(valueSpec.Names)-1)].Name, i)
						found = append(found, name)
						domain := missingMarkers(text, domainMarkers)
						projection := missingMarkers(text, projectionMarkers)
						switch {
						case len(domain) == 0, len(projection) == 0:
						case len(domain) < len(projection):
							t.Fatalf("%s detaches without the ownership marker %q", name, domain[0])
						default:
							t.Fatalf("%s detaches without the derived-record gate marker %q", name, projection[0])
						}
					}
				}
				return true
			})
		}
	}
	if len(found) == 0 {
		t.Fatal("no DETACH DELETE constant found: the gate would be vacuous")
	}
	if !slices.ContainsFunc(found, func(name string) bool { return strings.HasPrefix(name, "qGuardedNodeDeleteFmt") }) {
		t.Fatalf("the gate did not inspect the guarded statement, saw %v", found)
	}
	if !slices.ContainsFunc(found, func(name string) bool { return strings.HasPrefix(name, "qFactGuardedNodeDeleteFmt") }) {
		t.Fatalf("the gate did not inspect the projection-aware guarded statement, saw %v", found)
	}
	if !slices.ContainsFunc(found, func(name string) bool { return strings.HasPrefix(name, "qFactEdgeDelete") }) {
		t.Fatalf("the gate did not inspect a projection-gated deletion, saw %v", found)
	}
	// The coupled fact delete removes a canonical edge and its projection in one
	// unit, so both arms must sit inside the verdict: an edge FOREACH outside it
	// would destroy the whole selected set on one unsafe sibling.
	if !strings.Contains(qFactEdgeDelete, "CASE WHEN projection_safe THEN edges") {
		t.Fatal("qFactEdgeDelete removes its canonical edges outside the projection verdict arm")
	}
}

// missingMarkers returns the markers the statement text does not carry.
func missingMarkers(text string, markers []string) []string {
	var missing []string
	for _, marker := range markers {
		if !strings.Contains(text, marker) {
			missing = append(missing, marker)
		}
	}
	return missing
}

// seedNodeInGroup stores one node whose label set has no reserved kind label.
func (h *graphHarness) seedNodeInGroup(t *testing.T, uuid, label string) *fakeNode {
	t.Helper()
	return h.fake.seedNode(uuid, "g1", []string{label}, nil)
}

// hasDDL reports whether a statement is schema-changing.
func hasDDL(query string) bool {
	upper := strings.ToUpper(query)
	for _, verb := range []string{"CREATE INDEX", "CREATE CONSTRAINT", "DROP INDEX", "DROP CONSTRAINT", "DROP "} {
		if strings.Contains(upper, verb) {
			return true
		}
	}
	return false
}
