package bolt

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// factDialect is the scripted dialect of the projection fixtures: the shared
// engine still installs an empty plan, but the store under test reports the
// Memgraph projection policy, so the derived-record statements are exercised.
type factDialect struct {
	*fakeDialect
	consistencyErr error
}

func (factDialect) factProjection() factProjection { return factProjection{enabled: true} }

func (d factDialect) validateConsistency(context.Context, sessionHandle) error {
	return d.consistencyErr
}

// newFactHarness wires a store to the fake graph with the projection policy
// active and readiness satisfied.
func newFactHarness(t *testing.T) *graphHarness {
	t.Helper()
	root, err := newRoot(testConfig(), factDialect{fakeDialect: &fakeDialect{database: "fakedb"}})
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

// seedProjection stores one projection record under its derived identity.
func (h *graphHarness) seedProjection(uuid, group, source, target, name, fact string, labels ...string) *fakeNode {
	props := map[string]any{
		"uuid":             uuid,
		"group_id":         group,
		"source_node_uuid": source,
		"target_node_uuid": target,
		"name":             name,
		"fact":             fact,
	}
	if len(labels) == 0 {
		labels = []string{factProjectionLabel}
	}
	return h.fake.seedNode(uuid, group, labels, props)
}

// seedFactEdge stores one canonical fact edge carrying the text a congruent
// projection copies.
func (h *graphHarness) seedFactEdge(uuid, group string, source, target *fakeNode, name, fact string) *fakeRel {
	rel := h.fake.seedRel(uuid, string(relRelatesTo), new(group), source, target)
	rel.props["name"] = name
	rel.props["fact"] = fact
	return rel
}

// factEdge builds one entity edge with the fields the projection copies.
func factEdge(uuid, group, source, target, name, fact string) models.EntityEdge {
	return models.EntityEdge{
		UUID:           uuid,
		GroupID:        group,
		SourceNodeUUID: source,
		TargetNodeUUID: target,
		Name:           name,
		Fact:           fact,
		FactEmbedding:  testVector(1024, 0.5),
		CreatedAt:      testTime(),
	}
}

// TestFactProjectionPolicyIsProviderPrivate pins the policy selection and the
// namespace separation: Memgraph reserves the projection label privately,
// Neo4j keeps the baseline namespace, and the exported enumeration is untouched
// by either.
func TestFactProjectionPolicyIsProviderPrivate(t *testing.T) {
	t.Parallel()

	memgraph := memgraphDialect{}.factProjection()
	if !memgraph.active() {
		t.Fatal("the Memgraph profile must persist the fact projection")
	}
	if !slices.Contains(memgraph.reservedLabels(), factProjectionLabel) {
		t.Fatalf("the Memgraph profile does not reserve %s", factProjectionLabel)
	}
	if neo4j := (neo4jDialect{}).factProjection(); neo4j.active() {
		t.Fatal("the Neo4j profile must keep the baseline mechanics")
	}
	wantLabels := []string{"Entity", "Episodic", "Community", "Saga"}
	if !slices.Equal(ReservedNodeLabels, wantLabels) {
		t.Fatalf("the exported reserved labels changed: %v", ReservedNodeLabels)
	}
	if slices.Contains(nodeKinds, nodeKind(factProjectionLabel)) {
		t.Fatal("the projection label entered the domain kind list")
	}
	if got := projectionIdentity("g1", "x"); got != (relKey{kind: relRelatesTo, groupID: "g1", uuid: "x"}) {
		t.Fatalf("projection identity = %+v", got)
	}
	if got, want := factProjectionGuardKey(projectionIdentity("g1", "x")), guardKey(string(relRelatesTo), "g1", "x"); got != want {
		t.Fatalf("projection guard key = %q, want the canonical edge key %q", got, want)
	}
}

// TestFactProjectionSaveCreatesCongruentRecord pins the coupled save: each
// canonical edge and its projection are written by one statement, and the
// projection copies exactly the edge's identity, partition, endpoints and text.
func TestFactProjectionSaveCreatesCongruentRecord(t *testing.T) {
	h := newFactHarness(t)
	h.seedEntity("a", "g1")
	h.seedEntity("b", "g1")

	err := h.store.SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{
		factEdge("e1", "g1", "a", "b", "works_at", "ada works at quasar"),
	})
	if err != nil {
		t.Fatalf("SaveEntityEdgeBatch: %v", err)
	}
	copies := h.fake.projections("e1", "g1")
	if len(copies) != 1 {
		t.Fatalf("projections = %d, want one", len(copies))
	}
	got := copies[0].props
	want := map[string]any{
		"uuid":             "e1",
		"group_id":         "g1",
		"source_node_uuid": "a",
		"target_node_uuid": "b",
		"name":             "works_at",
		"fact":             "ada works at quasar",
	}
	for key, value := range want {
		if got[key] != value {
			t.Fatalf("projection %s = %v, want %v", key, got[key], value)
		}
	}
	if len(got) != len(want) {
		t.Fatalf("projection carries %d properties, want exactly %d: %v", len(got), len(want), got)
	}
	if !slices.Equal(copies[0].labels, []string{factProjectionLabel}) {
		t.Fatalf("projection labels = %v", copies[0].labels)
	}
	if rel := h.fake.findFactRel("e1", "g1"); rel == nil {
		t.Fatal("the canonical edge was not written")
	}
	if mutations := h.fake.mutatingDispatchCount(); mutations != 1 {
		t.Fatalf("the coupled save dispatched %d mutating statements, want one", mutations)
	}
}

// TestFactProjectionSaveReplacesText pins update semantics: a later save
// rewrites the projected text from the final row, so a term that left the fact
// leaves the projection too.
func TestFactProjectionSaveReplacesText(t *testing.T) {
	h := newFactHarness(t)
	h.seedEntity("a", "g1")
	h.seedEntity("b", "g1")

	if err := h.store.SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{
		factEdge("e1", "g1", "a", "b", "works_at", "ada works at quasar"),
	}); err != nil {
		t.Fatalf("first save: %v", err)
	}
	if err := h.store.SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{
		factEdge("e1", "g1", "a", "b", "works_at", "ada works at nebula"),
	}); err != nil {
		t.Fatalf("second save: %v", err)
	}
	copies := h.fake.projections("e1", "g1")
	if len(copies) != 1 {
		t.Fatalf("projections = %d, want one", len(copies))
	}
	if fact, _ := copies[0].props["fact"].(string); fact != "ada works at nebula" {
		t.Fatalf("projected fact = %q, want the replacement text", fact)
	}
	if strings.Contains(fmt.Sprint(copies[0].props), "quasar") {
		t.Fatalf("the projection kept the replaced term: %v", copies[0].props)
	}
}

// TestFactProjectionSaveCollapsesDuplicateIdentities pins the final-row rule:
// repeated identities of one batch reach the server once, carrying the merged
// attributes and the last base fields, so the projection is derived from the
// row the caller submitted last.
func TestFactProjectionSaveCollapsesDuplicateIdentities(t *testing.T) {
	h := newFactHarness(t)
	h.seedEntity("a", "g1")
	h.seedEntity("b", "g1")

	first := factEdge("e1", "g1", "a", "b", "works_at", "first fact")
	first.Attributes = models.Attributes{"origin": "manual"}
	second := factEdge("e1", "g1", "a", "b", "knows", "second fact")
	second.Attributes = models.Attributes{"confidence": int64(2)}

	if err := h.store.SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{first, second}); err != nil {
		t.Fatalf("SaveEntityEdgeBatch: %v", err)
	}
	copies := h.fake.projections("e1", "g1")
	if len(copies) != 1 {
		t.Fatalf("projections = %d, want one", len(copies))
	}
	if name, _ := copies[0].props["name"].(string); name != "knows" {
		t.Fatalf("projected name = %q, want the final row", name)
	}
	if fact, _ := copies[0].props["fact"].(string); fact != "second fact" {
		t.Fatalf("projected fact = %q, want the final row", fact)
	}
	rel := h.fake.findFactRel("e1", "g1")
	if rel == nil {
		t.Fatal("the canonical edge is missing")
	}
	if rel.props["origin"] != "manual" || rel.props["confidence"] != int64(2) {
		t.Fatalf("the attribute union was lost: %v", rel.props)
	}
	var saveParams map[string]any
	for _, statement := range h.fake.statements() {
		if strings.Contains(statement.query, "UNWIND $entity_edges") {
			saveParams = statement.params
		}
	}
	rows, _ := saveParams["entity_edges"].([]any)
	if len(rows) != 1 {
		t.Fatalf("the save dispatched %d rows for one identity, want one", len(rows))
	}
}

// TestFactProjectionSaveRefusesUnsoundStoredProjection pins the pre-write gate:
// a duplicated, ambiguously labeled or connected projection refuses the batch
// before any semantic write.
func TestFactProjectionSaveRefusesUnsoundStoredProjection(t *testing.T) {
	tests := []struct {
		name  string
		seed  func(*graphHarness)
		wants []string
	}{
		{
			name: "duplicate records",
			seed: func(h *graphHarness) {
				h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
				h.seedProjection("e1", "g1", "a", "b", "works_at", "two")
			},
			wants: []string{"2 projection records share this identity", "nothing was written"},
		},
		{
			name: "ambiguous labels",
			seed: func(h *graphHarness) {
				h.seedProjection("e1", "g1", "a", "b", "works_at", "one", "Entity", factProjectionLabel)
			},
			wants: []string{"carries 2 labels", "nothing was written"},
		},
		{
			name: "incident relationship",
			seed: func(h *graphHarness) {
				projection := h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
				literal := h.fake.seedNode("x", "g1", []string{"Literal"}, nil)
				h.fake.seedRel("r1", "MENTIONS", new("g1"), literal, projection)
			},
			wants: []string{"1 incident relationships", "nothing was written"},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			h := newFactHarness(t)
			h.seedEntity("a", "g1")
			h.seedEntity("b", "g1")
			test.seed(h)
			before := h.fake.statements()

			err := h.store.SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{
				factEdge("e1", "g1", "a", "b", "works_at", "replacement"),
			})
			assertRefused(t, err, test.wants...)
			if h.fake.writeCount() != 0 {
				t.Fatalf("the refused save changed %d records", h.fake.writeCount())
			}
			for _, statement := range h.fake.statements()[len(before):] {
				if strings.Contains(statement.query, "MERGE") || strings.Contains(statement.query, "DELETE") {
					t.Fatalf("the refused save dispatched a mutating statement: %s", statement.query)
				}
			}
		})
	}
}

// TestFactProjectionOnlyRefusesAProjectionLabelOnEntities pins the write-side
// namespace separation: the projection label is not a legal entity custom label
// on a profile that reserves it, and the rejection costs no dispatch.
func TestFactProjectionOnlyRefusesAProjectionLabelOnEntities(t *testing.T) {
	h := newFactHarness(t)
	node := models.EntityNode{
		UUID:          "n1",
		GroupID:       "g1",
		Name:          "n1",
		Labels:        []string{factProjectionLabel},
		NameEmbedding: testVector(1024, 0.5),
		CreatedAt:     testTime(),
	}
	err := h.store.SaveEntityNode(t.Context(), node)
	assertRefused(t, err, factProjectionLabel, "derived fact-projection namespace", "nothing was written")
	if dispatches := h.fake.dispatchCount(); dispatches != 0 {
		t.Fatalf("the rejected save dispatched %d statement(s)", dispatches)
	}
	if err := h.store.MergeNodeAttributes(t.Context(), new("g1"), node); err == nil {
		t.Fatal("the update path accepted the projection label")
	}
}

// TestFactProjectionRefusesAnAmbiguousStoredEntity pins the read-side rule: an
// entity carrying the projection label has an undefined kind and is refused
// instead of being hydrated as domain data.
func TestFactProjectionRefusesAnAmbiguousStoredEntity(t *testing.T) {
	h := newFactHarness(t)
	h.fake.seedNode("n1", "g1", []string{string(kindEntityNode), factProjectionLabel}, map[string]any{"name": "n1"})

	_, err := h.store.GetEntityNodeByUUID(t.Context(), "g1", "n1")
	assertRefused(t, err, "ambiguous", factProjectionLabel)

	// The refusal names the read the caller actually invoked, not a fixed one.
	_, err = h.store.GetEntityNodesByNames(t.Context(), "g1", []string{"n1"})
	assertRefused(t, err, opGetEntityNodesByNames, factProjectionLabel)
}

// TestFactOrphanCleanupRefusesAmbiguousProjection pins the orphan gate: a
// record no write or read path would accept is never detached behind the
// operator's back.
func TestFactOrphanCleanupRefusesAmbiguousProjection(t *testing.T) {
	h := newFactHarness(t)
	h.seedProjection("orphan", "g1", "a", "b", "works_at", "text", factProjectionLabel, "Widget")

	err := h.store.DeleteGroup(t.Context(), new("g1"))
	assertRefused(t, err, "orphan cleanup", "refused")
	if len(h.fake.projections("orphan", "g1")) != 1 {
		t.Fatal("the ambiguously labeled orphan was deleted")
	}
}

// TestFactProjectionDeleteIsCoupled pins the direct edge deletion: the selected
// canonical edge and its projection leave in one statement.
func TestFactProjectionDeleteIsCoupled(t *testing.T) {
	h := newFactHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	h.fake.seedRel("e1", "RELATES_TO", new("g1"), first, second)
	h.seedProjection("e1", "g1", "a", "b", "works_at", "ada works at quasar")
	h.seedProjection("e2", "g1", "a", "b", "works_at", "unrelated")

	if err := h.store.DeleteEntityEdges(t.Context(), new("g1"), []string{"e1"}); err != nil {
		t.Fatalf("DeleteEntityEdges: %v", err)
	}
	if h.fake.hasRel("RELATES_TO", "e1") {
		t.Fatal("the canonical edge survived")
	}
	if len(h.fake.projections("e1", "g1")) != 0 {
		t.Fatal("the projection survived its canonical edge")
	}
	if len(h.fake.projections("e2", "g1")) != 1 {
		t.Fatal("an unrelated projection was deleted")
	}
	if len(h.fake.statements()) != 1 {
		t.Fatalf("the coupled delete dispatched %d statements, want one", len(h.fake.statements()))
	}
}

// TestFactProjectionDeleteRefusesTheWholeUnit pins the all-or-nothing gate: one
// unsound projection preserves the canonical edges and every projection.
func TestFactProjectionDeleteRefusesTheWholeUnit(t *testing.T) {
	h := newFactHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	literal := h.fake.seedNode("x", "g1", []string{"Literal"}, nil)
	h.fake.seedRel("e1", "RELATES_TO", new("g1"), first, second)
	h.fake.seedRel("e2", "RELATES_TO", new("g1"), first, second)
	broken := h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
	h.fake.seedRel("r1", "MENTIONS", new("g1"), literal, broken)
	h.seedProjection("e2", "g1", "a", "b", "works_at", "two")

	err := h.store.DeleteEntityEdges(t.Context(), new("g1"), []string{"e1", "e2"})
	assertRefused(t, err, "refused before any mutation", "intact")
	if !h.fake.hasRel("RELATES_TO", "e1") || !h.fake.hasRel("RELATES_TO", "e2") {
		t.Fatal("a refused unit deleted a canonical edge")
	}
	if len(h.fake.projections("e1", "g1")) != 1 || len(h.fake.projections("e2", "g1")) != 1 {
		t.Fatal("a refused unit deleted a projection")
	}
}

// TestFactProjectionGuardedNodeDeleteRemovesPairedRecords pins the guarded node
// deletion: the node, its owned incident relationships and their projections
// leave together, and the reported incident UUIDs stay the canonical ones.
func TestFactProjectionGuardedNodeDeleteRemovesPairedRecords(t *testing.T) {
	h := newFactHarness(t)
	target := h.seedEntity("a", "g1")
	other := h.seedEntity("b", "g1")
	h.fake.seedRel("e1", "RELATES_TO", new("g1"), target, other)
	h.fake.seedRel("e2", "RELATES_TO", new("g1"), other, target)
	h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
	h.seedProjection("e2", "g1", "b", "a", "works_at", "two")
	h.seedProjection("e3", "g1", "b", "a", "works_at", "three")

	if err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"a"}); err != nil {
		t.Fatalf("DeleteEntityNodes: %v", err)
	}
	if h.fake.hasNode("a", "g1") {
		t.Fatal("the node survived")
	}
	if len(h.fake.projections("e1", "g1")) != 0 || len(h.fake.projections("e2", "g1")) != 0 {
		t.Fatal("a projection of a removed incident relationship survived")
	}
	if len(h.fake.projections("e3", "g1")) != 1 {
		t.Fatal("a projection outside the removed incident relationships was deleted")
	}
}

// TestFactProjectionGuardedNodeDeleteRefusesUnsoundProjection pins the
// projection half of the whole-unit gate: an unsound projection of an incident
// fact edge preserves the node, its relationships and every projection.
func TestFactProjectionGuardedNodeDeleteRefusesUnsoundProjection(t *testing.T) {
	h := newFactHarness(t)
	target := h.seedEntity("a", "g1")
	other := h.seedEntity("b", "g1")
	h.fake.seedRel("e1", "RELATES_TO", new("g1"), target, other)
	broken := h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
	h.fake.seedRel("r1", "MENTIONS", new("g1"), other, broken)

	err := h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"a"})
	assertRefused(t, err, factProjectionLabel, "refused before any mutation", "intact")
	if !h.fake.hasNode("a", "g1") {
		t.Fatal("the refused unit deleted the node")
	}
	if !h.fake.hasRel("RELATES_TO", "e1") || len(h.fake.projections("e1", "g1")) != 1 {
		t.Fatal("the refused unit deleted a paired record")
	}
}

// TestFactProjectionEpisodeDeletionNeverSelectsProjections pins the UUID
// collision rule: removing an episode removes its MENTIONS edges and leaves a
// projection that happens to share a UUID untouched.
func TestFactProjectionEpisodeDeletionNeverSelectsProjections(t *testing.T) {
	h := newFactHarness(t)
	episode := h.seedKind("x", "g1", kindEpisodicNode)
	entity := h.seedEntity("a", "g1")
	h.fake.seedRel("x", "MENTIONS", new("g1"), episode, entity)
	h.seedProjection("x", "g1", "a", "b", "works_at", "shared uuid")

	incidents, err := h.store.DeleteEpisodeNode(t.Context(), new("g1"), "x")
	if err != nil {
		t.Fatalf("DeleteEpisodeNode: %v", err)
	}
	if !slices.Equal(incidents, []string{"x"}) {
		t.Fatalf("incident UUIDs = %v, want [x]", incidents)
	}
	if len(h.fake.projections("x", "g1")) != 1 {
		t.Fatal("an episode deletion selected a projection by UUID collision")
	}
}

// TestFactProjectionGroupDeleteSweepsPairedRecordsAndOrphans pins the group
// deletion: fact edges and their projections leave page by page, an orphaned
// projection is cleaned up, one completing unit was not claimed early, and the
// other partition keeps its reserved reads.
func TestFactProjectionGroupDeleteSweepsPairedRecordsAndOrphans(t *testing.T) {
	h := newFactHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	h.fake.seedRel("e1", "RELATES_TO", new("g1"), first, second)
	h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
	h.seedProjection("orphan", "g1", "a", "b", "works_at", "orphaned")
	outside := h.seedProjection("e9", "g2", "c", "d", "works_at", "other group")

	if err := h.store.DeleteGroup(t.Context(), new("g1")); err != nil {
		t.Fatalf("DeleteGroup: %v", err)
	}
	if h.fake.hasRel("RELATES_TO", "e1") {
		t.Fatal("the fact edge survived")
	}
	if len(h.fake.projections("e1", "g1")) != 0 || len(h.fake.projections("orphan", "g1")) != 0 {
		t.Fatal("the group retained a projection")
	}
	if len(h.fake.projections("e9", "g2")) != 1 {
		t.Fatalf("another partition lost a projection: %v", outside.props)
	}
}

// TestFactProjectionGroupSweepReportsProgress pins the honest partial outcome:
// a refused orphan cleanup stops the sweep and names what completed.
func TestFactProjectionGroupSweepReportsProgress(t *testing.T) {
	h := newFactHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	literal := h.fake.seedNode("lit", "g1", []string{"Literal"}, nil)
	h.fake.seedRel("e1", "RELATES_TO", new("g1"), first, second)
	h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
	broken := h.seedProjection("orphan", "g1", "a", "b", "works_at", "orphaned")
	h.fake.seedRel("r1", "WORKS_WITH", new("g1"), literal, broken)

	err := h.store.DeleteGroup(t.Context(), new("g1"))
	assertRefused(t, err, "stopped at unit", "not attempted")
	if h.fake.hasRel("RELATES_TO", "e1") || len(h.fake.projections("e1", "g1")) != 0 {
		t.Fatal("the fact unit was reported completed but left a paired record behind")
	}
	if len(h.fake.projections("orphan", "g1")) != 1 {
		t.Fatal("the stopping unit mutated an orphan projection")
	}
	if err := h.store.DeleteGroup(t.Context(), new("g1")); err == nil {
		t.Fatal("the re-invocation must report the same refusal, not claim success")
	}
}

// TestFactInventoryCountsProjections pins the operator count: the derived
// population is reported next to the domain counts and the domain fields keep
// their shape.
func TestFactInventoryCountsProjections(t *testing.T) {
	h := newFactHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	h.seedFactEdge("e1", "g1", first, second, "works_at", "one")
	h.seedFactEdge("e2", "g1", second, first, "knows", "two")
	h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
	h.seedProjection("e2", "g1", "b", "a", "knows", "two")

	inventory, err := h.store.InventoryReservedNamespace(t.Context(), new("g1"))
	if err != nil {
		t.Fatalf("InventoryReservedNamespace: %v", err)
	}
	if got := inventory.NodesByKind[factProjectionLabel]; got != 2 {
		t.Fatalf("%s count = %d, want 2", factProjectionLabel, got)
	}
	if inventory.NodesByKind["Entity"] != 2 {
		t.Fatalf("entity count = %d, want 2", inventory.NodesByKind["Entity"])
	}
	if inventory.RelationshipsByType["RELATES_TO"] != 2 {
		t.Fatalf("fact edge count = %d, want 2", inventory.RelationshipsByType["RELATES_TO"])
	}
	if mutations := h.fake.mutatingDispatchCount(); mutations != 0 {
		t.Fatalf("the inventory dispatched %d mutating statement(s)", mutations)
	}
}

// TestFactInventoryReportsProjectionAnomalies pins the anomaly report: the
// derived-record defects travel as a classified error while the counts it read
// are still returned.
func TestFactInventoryReportsProjectionAnomalies(t *testing.T) {
	h := newFactHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	h.seedProjection("orphan", "g1", "a", "b", "works_at", "no canonical edge")

	h.seedFactEdge("dup", "g1", first, second, "works_at", "one")
	h.seedProjection("dup", "g1", "a", "b", "works_at", "one")
	h.seedProjection("dup", "g1", "a", "b", "works_at", "one")

	h.seedFactEdge("stale", "g1", first, second, "works_at", "current text")
	h.seedProjection("stale", "g1", "a", "b", "works_at", "old text")

	inventory, err := h.store.InventoryReservedNamespace(t.Context(), new("g1"))
	assertRefused(t, err, "3 derived-record defects", "1 orphaned", "1 duplicated", "1 stale", "backfill runbook")
	if inventory.NodesByKind[factProjectionLabel] != 4 {
		t.Fatalf("the anomaly report dropped the counts it read: %v", inventory.NodesByKind)
	}
}

// TestFactConsistencyCountsOneDefectPerRecord pins the split between the two
// consistency reads: a defective projection that still has a canonical edge is
// counted by the edge-side read only, so the merged counts never double.
func TestFactConsistencyCountsOneDefectPerRecord(t *testing.T) {
	h := newFactHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	literal := h.seedNodeInGroup(t, "lit", "Literal")
	h.seedFactEdge("e1", "g1", first, second, "works_at", "one")
	broken := h.seedProjection("e1", "g1", "a", "b", "works_at", "one")
	h.fake.seedRel("r1", "WORKS_WITH", new("g1"), literal, broken)

	_, err := h.store.InventoryReservedNamespace(t.Context(), new("g1"))
	assertRefused(t, err, "1 derived-record defects", "1 non-isolated")
	if strings.Contains(err.Error(), "2 non-isolated") {
		t.Fatalf("the non-isolated defect was counted twice: %v", err)
	}
}

// TestFactInventoryWorksWhileReadinessFailed pins the control-session entry:
// the operator can inspect a database whose readiness already failed, and the
// inventory never recurses into that gate.
func TestFactInventoryWorksWhileReadinessFailed(t *testing.T) {
	root, err := newRoot(testConfig(), factDialect{
		fakeDialect:    &fakeDialect{database: "fakedb"},
		consistencyErr: errors.New("derived records disagree with their edges"),
	})
	if err != nil {
		t.Fatalf("newRoot: %v", err)
	}
	fake := &graphFake{}
	root.connect = func(context.Context, targetSpec) (driverHandle, error) { return fake, nil }
	t.Cleanup(func() { _ = root.Close() })
	if err := root.EnsureReady(t.Context()); err == nil {
		t.Fatal("want a readiness failure from the consistency hook")
	}
	if state := recordedState(t, root); state != stateFailed {
		t.Fatalf("readiness state = %v, want failed", state)
	}
	store := NewStore(root)
	inventory, err := store.InventoryReservedNamespace(t.Context(), new("g1"))
	if err != nil {
		t.Fatalf("the inventory must stay reachable after a failed readiness: %v", err)
	}
	if inventory.NodesByKind[factProjectionLabel] != 0 {
		t.Fatalf("projection count = %d, want 0", inventory.NodesByKind[factProjectionLabel])
	}
}

// TestFactReadinessValidationFailsClosed pins the initialization hook: nonzero
// consistency counts fail readiness with the repair path, the failure is sticky,
// and a retry against a repaired database publishes ready.
func TestFactReadinessValidationFailsClosed(t *testing.T) {
	h := newProviderHarness(t, memgraphDialect{})
	server := memgraphCatalogServer()
	edgeRow := cleanEdgeConsistency()
	edgeRow["missing"] = int64(3)
	h.driver.script = func(ctx context.Context, cypher string) ([]map[string]any, error) {
		if cypher == qFactEdgeConsistency {
			return []map[string]any{edgeRow}, nil
		}
		return server(ctx, cypher)
	}

	err := h.root.EnsureReady(t.Context())
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindReadiness {
		t.Fatalf("readiness = %v, want a readiness-kind failure", err)
	}
	assertContains(t, err.Error(), "3 missing", "backfill runbook")
	if state := recordedState(t, h.root); state != stateFailed {
		t.Fatalf("readiness state = %v, want the sticky failed state", state)
	}
	if err := h.root.EnsureReady(t.Context()); err == nil {
		t.Fatal("the ordinary entry cleared a sticky failure")
	}

	h.driver.script = server
	if err := h.root.RetryInitialization(t.Context()); err != nil {
		t.Fatalf("the retry against a repaired database failed: %v", err)
	}
	if state := recordedState(t, h.root); state != stateReady {
		t.Fatalf("readiness state = %v, want ready", state)
	}
}

// assertContains requires every fragment in the rendered error.
func assertContains(t *testing.T, got string, fragments ...string) {
	t.Helper()
	for _, fragment := range fragments {
		if !strings.Contains(got, fragment) {
			t.Fatalf("failure %q does not name %q", got, fragment)
		}
	}
}

// projections lists the stored projection nodes of one identity.
func (f *graphFake) projections(uuid, group string) []*fakeNode {
	var out []*fakeNode
	for _, node := range f.nodes {
		if node.uuid == uuid && node.group == group && slices.Contains(node.labels, factProjectionLabel) {
			out = append(out, node)
		}
	}
	return out
}

// canonicalFactEdges lists the typed fact edges of the fake graph, optionally
// filtered to one partition.
func (f *graphFake) canonicalFactEdges(group string) []*fakeRel {
	var out []*fakeRel
	for _, rel := range f.rels {
		if rel.typ != string(relRelatesTo) || rel.group == nil {
			continue
		}
		if group != "" && *rel.group != group {
			continue
		}
		if !slices.Contains(rel.source.labels, string(kindEntityNode)) ||
			!slices.Contains(rel.target.labels, string(kindEntityNode)) {
			continue
		}
		out = append(out, rel)
	}
	return out
}

// projectionProps is the copied property set of one canonical edge.
func projectionProps(row map[string]any) map[string]any {
	props := make(map[string]any, 6)
	for _, key := range []string{"uuid", "group_id", "source_node_uuid", "target_node_uuid", "name", "fact"} {
		props[key] = row[key]
	}
	return props
}

// factStatement models every derived-record statement this adapter dispatches.
func (f *graphFake) factStatement(query string, params map[string]any) ([]map[string]any, error) {
	switch {
	case strings.Contains(query, "AS missing"):
		return f.edgeConsistency()
	case strings.Contains(query, "AS orphaned"):
		return f.projectionConsistency()
	case strings.Contains(query, "UNWIND $entity_edges"):
		return f.saveFactRels(params)
	case strings.Contains(query, "label_count"):
		return f.projectionStateRows(params)
	case strings.Contains(query, "fact_uuids"):
		return f.factGuardedDetach(query, params)
	case strings.Contains(query, "size(projections) AS selected"):
		return f.factDeleteOrphans(query, params)
	case strings.Contains(query, "projection_safe AS allowed"):
		return f.factDeleteEdges(query, params)
	case strings.Contains(query, "WHERE e IS NULL"):
		return f.factOrphanPage(query, params)
	case strings.Contains(query, "RETURN e.uuid AS uuid, a.uuid AS source_node_uuid"):
		return f.factEdgePage(query, params)
	case strings.Contains(query, "count(f) AS total"):
		return f.countProjections(params)
	default:
		return nil, fmt.Errorf("graphFake: unmodeled projection statement: %s", query)
	}
}

// saveFactRels applies the coupled save: the canonical edge batch first, then
// the projection each final row derives.
func (f *graphFake) saveFactRels(params map[string]any) ([]map[string]any, error) {
	rows, err := f.saveRels(params)
	if err != nil {
		return nil, err
	}
	saved, _ := params["entity_edges"].([]any)
	for _, raw := range saved {
		row, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		uuid, _ := row["uuid"].(string)
		group, _ := row["group_id"].(string)
		existing := f.projections(uuid, group)
		if len(existing) == 0 {
			f.nodes = append(f.nodes, &fakeNode{
				uuid:   uuid,
				group:  group,
				labels: []string{factProjectionLabel},
				props:  projectionProps(row),
			})
			continue
		}
		existing[0].props = projectionProps(row)
	}
	return rows, nil
}

// projectionStateRows answers the stored-state read of the requested
// identities.
func (f *graphFake) projectionStateRows(params map[string]any) ([]map[string]any, error) {
	requested, _ := params["projections"].([]any)
	rows := make([]map[string]any, 0, len(requested))
	for _, raw := range requested {
		item, _ := raw.(map[string]any)
		uuid, _ := item["uuid"].(string)
		group, _ := item["group_id"].(string)
		copies := f.projections(uuid, group)
		row := map[string]any{
			"uuid":             uuid,
			"group_id":         group,
			"copies":           int64(len(copies)),
			"incidents":        int64(f.projectionIncidents(copies)),
			"label_count":      nil,
			"source_node_uuid": nil,
			"target_node_uuid": nil,
		}
		if len(copies) > 0 {
			row["label_count"] = int64(widestLabelCount(copies))
			row["source_node_uuid"] = copies[0].props["source_node_uuid"]
			row["target_node_uuid"] = copies[0].props["target_node_uuid"]
		}
		rows = append(rows, row)
	}
	return rows, nil
}

// factDeleteEdges applies the coupled destructive statement of one selected
// set. The edge arm is read from the statement text, not assumed: a FOREACH the
// statement leaves ungated deletes whatever the projection verdict says, which
// is what makes the gate itself observable to a test.
func (f *graphFake) factDeleteEdges(query string, params map[string]any) ([]map[string]any, error) {
	if err := f.beginMutation(); err != nil {
		return nil, err
	}
	group, _ := params["group_id"].(string)
	uuids := stringKeys(params["uuids"])
	matched := f.countSelectedFactEdges(group, uuids)
	safe := f.projectionsSound(group, uuids)
	if !safe && strings.Contains(query, "CASE WHEN projection_safe THEN edges") {
		return []map[string]any{{"edges": int64(matched), "allowed": false}}, nil
	}
	f.removeFactEdges(group, uuids)
	if safe {
		f.removeProjections(group, uuids)
	}
	return []map[string]any{{"edges": int64(matched), "allowed": safe}}, nil
}

// countSelectedFactEdges counts the typed fact edges the statement's identity
// filter selects, whatever the verdict later decides about deleting them.
func (f *graphFake) countSelectedFactEdges(group string, uuids []string) int {
	selected := make(map[string]bool, len(uuids))
	for _, uuid := range uuids {
		selected[uuid] = true
	}
	count := 0
	for _, rel := range f.canonicalFactEdges(group) {
		if selected[rel.uuid] {
			count++
		}
	}
	return count
}

// factGuardedDetach applies the projection-aware guarded node deletion.
func (f *graphFake) factGuardedDetach(query string, params map[string]any) ([]map[string]any, error) {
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

	domainSafe := true
	var factUUIDs []string
	rows := make([]map[string]any, len(targets))
	for i, node := range targets {
		incident := f.relsTouching(node)
		safe := true
		edgeUUIDs := make([]any, 0, len(incident))
		for _, rel := range incident {
			if !fakeOwnedRelationship(rel, group, ownedTypes, ownedLabels) {
				safe = false
			}
			edgeUUIDs = append(edgeUUIDs, rel.uuid)
			if rel.typ == string(relRelatesTo) {
				factUUIDs = append(factUUIDs, rel.uuid)
			}
		}
		if !safe {
			domainSafe = false
		}
		rows[i] = map[string]any{"uuid": node.uuid, "safe": safe, "edge_uuids": edgeUUIDs}
	}
	allowed := domainSafe && f.projectionsSound(group, factUUIDs)
	for i := range rows {
		rows[i]["allowed"] = allowed
	}
	if !allowed {
		return rows, nil
	}
	for _, node := range targets {
		for _, rel := range f.relsTouching(node) {
			f.removeRel(rel)
		}
		f.removeNode(node)
	}
	f.removeProjections(group, factUUIDs)
	if len(targets) > 0 {
		f.writes++
	}
	return rows, nil
}

// factOrphanPage answers the orphan projection page read.
func (f *graphFake) factOrphanPage(query string, params map[string]any) ([]map[string]any, error) {
	group, _ := params["group_id"].(string)
	var uuids []string
	for _, node := range f.nodes {
		if node.group != group || !slices.Contains(node.labels, factProjectionLabel) {
			continue
		}
		if f.hasCanonicalEdge(node.uuid, group) {
			continue
		}
		uuids = append(uuids, node.uuid)
	}
	slices.Sort(uuids)
	if limit := pageLimit(query); limit > 0 && len(uuids) > limit {
		uuids = uuids[:limit]
	}
	rows := make([]map[string]any, len(uuids))
	for i, uuid := range uuids {
		rows[i] = map[string]any{"uuid": uuid}
	}
	return rows, nil
}

// factDeleteOrphans applies the guarded orphan removal. The label condition is
// read from the statement, not assumed: a statement that drops it deletes an
// ambiguously labeled record, which is what makes that predicate observable.
func (f *graphFake) factDeleteOrphans(query string, params map[string]any) ([]map[string]any, error) {
	if err := f.beginMutation(); err != nil {
		return nil, err
	}
	checksLabels := strings.Contains(query, "p.labels = 1")
	group, _ := params["group_id"].(string)
	requested, _ := params["projections"].([]any)
	selected := 0
	allowed := true
	var uuids []string
	for _, raw := range requested {
		item, _ := raw.(map[string]any)
		uuid, _ := item["uuid"].(string)
		copies := f.projections(uuid, group)
		if len(copies) == 0 {
			continue
		}
		selected++
		uuids = append(uuids, uuid)
		if len(copies) != 1 || f.projectionIncidents(copies) != 0 {
			allowed = false
		}
		if checksLabels && widestLabelCount(copies) != 1 {
			allowed = false
		}
		if f.hasCanonicalEdge(uuid, group) {
			allowed = false
		}
	}
	if allowed {
		f.removeProjections(group, uuids)
	}
	return []map[string]any{{"selected": int64(selected), "allowed": allowed}}, nil
}

// factEdgePage answers the sweep page and revalidation reads.
func (f *graphFake) factEdgePage(query string, params map[string]any) ([]map[string]any, error) {
	group, _ := params["group_id"].(string)
	filter, filtered := params["uuids"]
	selected := stringSet(filter)
	rows := make([]map[string]any, 0)
	for _, rel := range f.canonicalFactEdges(group) {
		if filtered && !selected[rel.uuid] {
			continue
		}
		rows = append(rows, map[string]any{
			"uuid":             rel.uuid,
			"source_node_uuid": rel.source.uuid,
			"target_node_uuid": rel.target.uuid,
		})
	}
	slices.SortFunc(rows, func(a, b map[string]any) int {
		return strings.Compare(a["uuid"].(string), b["uuid"].(string))
	})
	if !filtered {
		if limit := pageLimit(query); limit > 0 && len(rows) > limit {
			rows = rows[:limit]
		}
	}
	return rows, nil
}

// countProjections answers the operator count of one partition.
func (f *graphFake) countProjections(params map[string]any) ([]map[string]any, error) {
	group, _ := params["group_id"].(string)
	total := 0
	for _, node := range f.nodes {
		if node.group == group && slices.Contains(node.labels, factProjectionLabel) {
			total++
		}
	}
	return []map[string]any{{"total": int64(total)}}, nil
}

// edgeConsistency derives the edge-side consistency counts from the fake graph.
func (f *graphFake) edgeConsistency() ([]map[string]any, error) {
	missing, ambiguous, nonisolated, stale := 0, 0, 0, 0
	for _, rel := range f.canonicalFactEdges("") {
		copies := f.projections(rel.uuid, *rel.group)
		if len(copies) == 0 {
			missing++
			continue
		}
		// The statement answers one row per stored copy, so every defect is
		// counted per row, exactly as the aggregate does.
		for _, copy := range copies {
			if len(copy.labels) != 1 {
				ambiguous++
			}
			if len(f.relsTouching(copy)) > 0 {
				nonisolated++
			}
			if copy.props["source_node_uuid"] != rel.source.uuid ||
				copy.props["target_node_uuid"] != rel.target.uuid ||
				textProp(copy.props, "name") != textProp(rel.props, "name") ||
				textProp(copy.props, "fact") != textProp(rel.props, "fact") {
				stale++
			}
		}
	}
	return []map[string]any{{
		"missing":     int64(missing),
		"ambiguous":   int64(ambiguous),
		"nonisolated": int64(nonisolated),
		"stale":       int64(stale),
	}}, nil
}

// projectionConsistency derives the projection-side consistency counts from the
// fake graph.
func (f *graphFake) projectionConsistency() ([]map[string]any, error) {
	type identity struct{ uuid, group string }
	grouped := make(map[identity][]*fakeNode)
	var order []identity
	for _, node := range f.nodes {
		if !slices.Contains(node.labels, factProjectionLabel) {
			continue
		}
		key := identity{uuid: node.uuid, group: node.group}
		if _, seen := grouped[key]; !seen {
			order = append(order, key)
		}
		grouped[key] = append(grouped[key], node)
	}
	orphaned, duplicated, ambiguous, nonisolated := 0, 0, 0, 0
	for _, key := range order {
		copies := grouped[key]
		// Duplication is counted for every identity; the other defects only for
		// records the edge-side read never reaches, so nothing is counted twice.
		if len(copies) > 1 {
			duplicated++
		}
		if f.hasCanonicalEdge(key.uuid, key.group) {
			continue
		}
		orphaned++
		if widestLabelCount(copies) != 1 {
			ambiguous++
		}
		if f.projectionIncidents(copies) > 0 {
			nonisolated++
		}
	}
	return []map[string]any{{
		"orphaned":    int64(orphaned),
		"duplicated":  int64(duplicated),
		"ambiguous":   int64(ambiguous),
		"nonisolated": int64(nonisolated),
	}}, nil
}

// projectionsSound reports whether every named identity is either absent or
// exactly one isolated, single-label projection.
func (f *graphFake) projectionsSound(group string, uuids []string) bool {
	for _, uuid := range uuids {
		copies := f.projections(uuid, group)
		if len(copies) == 0 {
			continue
		}
		if len(copies) != 1 || widestLabelCount(copies) != 1 || f.projectionIncidents(copies) != 0 {
			return false
		}
	}
	return true
}

// removeFactEdges removes the typed fact edges of one selected set and reports
// how many it removed.
func (f *graphFake) removeFactEdges(group string, uuids []string) int {
	selected := make(map[string]bool, len(uuids))
	for _, uuid := range uuids {
		selected[uuid] = true
	}
	removed := 0
	f.rels = slices.DeleteFunc(f.rels, func(rel *fakeRel) bool {
		if rel.typ != string(relRelatesTo) || rel.group == nil || *rel.group != group || !selected[rel.uuid] {
			return false
		}
		if rel.source.group != group || rel.target.group != group {
			return false
		}
		if !slices.Contains(rel.source.labels, string(kindEntityNode)) ||
			!slices.Contains(rel.target.labels, string(kindEntityNode)) {
			return false
		}
		removed++
		return true
	})
	if removed > 0 {
		f.writes++
	}
	return removed
}

// removeProjections removes the projection records of one selected set.
func (f *graphFake) removeProjections(group string, uuids []string) {
	selected := make(map[string]bool, len(uuids))
	for _, uuid := range uuids {
		selected[uuid] = true
	}
	before := len(f.nodes)
	f.nodes = slices.DeleteFunc(f.nodes, func(node *fakeNode) bool {
		return node.group == group && selected[node.uuid] && slices.Contains(node.labels, factProjectionLabel)
	})
	if len(f.nodes) != before {
		f.writes++
	}
}

// hasCanonicalEdge reports whether one identity has a typed fact edge.
func (f *graphFake) hasCanonicalEdge(uuid, group string) bool {
	return slices.ContainsFunc(f.canonicalFactEdges(group), func(rel *fakeRel) bool { return rel.uuid == uuid })
}

// projectionIncidents counts the incident relationships of every projection
// copy.
func (f *graphFake) projectionIncidents(copies []*fakeNode) int {
	total := 0
	for _, node := range copies {
		total += len(f.relsTouching(node))
	}
	return total
}

// widestLabelCount reports the largest stored label count of a projection set.
func widestLabelCount(copies []*fakeNode) int {
	widest := 0
	for _, node := range copies {
		widest = max(widest, len(node.labels))
	}
	return widest
}

// stringKeys collects a string parameter list into a set.
func stringKeys(raw any) []string {
	switch values := raw.(type) {
	case []string:
		return slices.Clone(values)
	case []any:
		out := make([]string, 0, len(values))
		for _, value := range values {
			if text, ok := value.(string); ok {
				out = append(out, text)
			}
		}
		return out
	default:
		return nil
	}
}

// textProp reads a stored string property, treating null as the empty string.
func textProp(props map[string]any, key string) string {
	text, _ := props[key].(string)
	return text
}
