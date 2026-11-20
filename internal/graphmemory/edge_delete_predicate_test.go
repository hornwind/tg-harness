package graphmemory

import (
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// TestDeleteEntityEdgeDispatchesRelatesToPredicate pins the routing: a
// successful deletion dispatches through the kind-restricted predicate
// path (the "relates-to-delete" marker), never through the broad
// edge-delete path (the "edge-delete" marker).
func TestDeleteEntityEdgeDispatchesRelatesToPredicate(t *testing.T) {
	t.Parallel()
	scenario := newEdgeDeleteEnv(t)
	seedScopedEdge(scenario.env.store, testGroupID)

	result, err := scenario.env.g.DeleteEntityEdge(t.Context(), nil, edgeDeleteUUID)
	if err != nil || result.Deleted != 1 {
		t.Fatalf("seeded edge must delete exactly once, got result %d err %v", result.Deleted, err)
	}
	order := scenario.env.store.writeOrder()
	if !slices.Contains(order, "relates-to-delete") {
		t.Fatalf("the delete leg must dispatch the RELATES_TO predicate, write order %v", order)
	}
	if slices.Contains(order, "edge-delete") {
		t.Fatalf("the delete leg must no longer dispatch the broad statement, write order %v", order)
	}
	if _, ok := helperStoredEdge(scenario.env.store, edgeDeleteUUID); ok {
		t.Fatal("the requested edge must be gone")
	}
}

// TestDeleteEntityEdgeCollisionKindsStayUntouched is a regression pin,
// green by design: the scoped resolve leg reads only RELATES_TO fact
// edges, so a UUID that exists as a MENTIONS relationship or as an
// entity node resolves as missing - zero count, no dispatch through
// either delete path, and the colliding records survive.
func TestDeleteEntityEdgeCollisionKindsStayUntouched(t *testing.T) {
	t.Parallel()
	scenario := newEdgeDeleteEnv(t)
	collideUUID := edgeDeleteUUID
	scenario.env.store.mu.Lock()
	scenario.env.store.mentions = append(scenario.env.store.mentions, models.MentionsEdge{
		UUID: collideUUID, GroupID: testGroupID,
		SourceNodeUUID: "ep-collide", TargetNodeUUID: "node-collide",
	})
	scenario.env.store.entities[collideUUID] = models.EntityNode{
		UUID: collideUUID, GroupID: testGroupID, Name: "CollidingEntity",
	}
	scenario.env.store.mu.Unlock()

	result, err := scenario.env.g.DeleteEntityEdge(t.Context(), nil, collideUUID)
	if err != nil {
		t.Fatalf("a UUID colliding with non-fact records must resolve as missing, got error: %v", err)
	}
	if result.Deleted != 0 {
		t.Fatalf("collision must return zero, got %d", result.Deleted)
	}
	for _, marker := range scenario.env.store.writeOrder() {
		if marker == "relates-to-delete" || marker == "edge-delete" {
			t.Fatalf("collision must dispatch no delete, saw marker %q (order %v)", marker, scenario.env.store.writeOrder())
		}
	}
	scenario.env.store.mu.Lock()
	defer scenario.env.store.mu.Unlock()
	if len(scenario.env.store.mentions) != 1 {
		t.Fatalf("the MENTIONS relationship must survive, got %d rows", len(scenario.env.store.mentions))
	}
	if _, ok := scenario.env.store.entities[collideUUID]; !ok {
		t.Fatal("the entity node sharing the UUID must survive")
	}
}

// TestDeleteEntityEdgeNoCascade pins the orchestration: a successful
// deletion dispatches exactly one predicate delete and nothing else - no
// node delete, no episode delete - so summaries, episodes and mentions
// are untouched.
func TestDeleteEntityEdgeNoCascade(t *testing.T) {
	t.Parallel()
	scenario := newEdgeDeleteEnv(t)
	seedScopedEdge(scenario.env.store, testGroupID)
	scenario.env.store.mu.Lock()
	scenario.env.store.episodes["ep-1"] = models.EpisodicNode{UUID: "ep-1", GroupID: testGroupID, Content: "episode body"}
	scenario.env.store.entities["node-1"] = models.EntityNode{UUID: "node-1", GroupID: testGroupID, Name: "Alice"}
	scenario.env.store.mentions = append(scenario.env.store.mentions, models.MentionsEdge{
		UUID: "mention-1", GroupID: testGroupID,
		SourceNodeUUID: "ep-1", TargetNodeUUID: "node-1",
	})
	scenario.env.store.mu.Unlock()

	result, err := scenario.env.g.DeleteEntityEdge(t.Context(), nil, edgeDeleteUUID)
	if err != nil || result.Deleted != 1 {
		t.Fatalf("seeded edge must delete exactly once, got result %d err %v", result.Deleted, err)
	}
	if got := countEdgeDeletes(scenario.env.store); got != 1 {
		t.Fatalf("exactly one predicate delete expected, got %d (order %v)", got, scenario.env.store.writeOrder())
	}
	for _, marker := range scenario.env.store.writeOrder() {
		if marker == "node-delete" || marker == "episode-delete" || marker == "edge-delete" {
			t.Fatalf("edge deletion must not cascade, saw marker %q (order %v)", marker, scenario.env.store.writeOrder())
		}
	}
	scenario.env.store.mu.Lock()
	_, entitySurvives := scenario.env.store.entities["node-1"]
	mentionRows := len(scenario.env.store.mentions)
	scenario.env.store.mu.Unlock()
	if !entitySurvives {
		t.Fatal("the entity must survive edge deletion")
	}
	if mentionRows != 1 {
		t.Fatalf("the MENTIONS relationship must survive, got %d rows", mentionRows)
	}
	if !helperStoredEpisode(scenario.env.store, "ep-1") {
		t.Fatal("the episode must survive edge deletion")
	}
	if _, ok := helperStoredEdge(scenario.env.store, edgeDeleteUUID); ok {
		t.Fatal("the requested edge must be gone")
	}
}
