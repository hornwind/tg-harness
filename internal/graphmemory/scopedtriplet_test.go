package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// scopedSeqUUID renders the nth draw of the injected sequence source, so a
// scenario can name the preallocated endpoint, proposed-edge and synthetic
// episode UUIDs deterministically.
func scopedSeqUUID(n int) string {
	return fmt.Sprintf("00000000-0000-4000-8000-%012d", n)
}

// requireEpisodeLessWrites pins the episode-less contract on store state:
// no episode node and no MENTIONS link is ever written on this path.
func requireEpisodeLessWrites(t *testing.T, store *recordingStores) {
	t.Helper()
	order := store.writeOrder()
	if slices.Contains(order, "episode") || slices.Contains(order, "mentions") {
		t.Fatalf("the scoped triplet path writes no episode and no mentions, got %v", order)
	}
}

// failingNodeRepo fails the entity batch save on demand and delegates every
// other operation, because the recording store has no failure hook on the
// batch saves.
type failingNodeRepo struct{ inner storeEntities }

func (failingNodeRepo) SaveBatch(context.Context, []models.EntityNode) error {
	return grapherr.QueryError("scripted-node-save", errors.New("the entity batch save failed"))
}

func (f failingNodeRepo) GetByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error) {
	return f.inner.GetByUUIDs(ctx, uuids)
}

// failingEdgeRepo fails the edge batch save on demand and delegates every
// other operation.
type failingEdgeRepo struct{ inner storeEdges }

func (failingEdgeRepo) SaveEntityEdgeBatch(context.Context, []models.EntityEdge) error {
	return grapherr.QueryError("scripted-edge-save", errors.New("the edge batch save failed"))
}

func (f failingEdgeRepo) SaveMentionsBatch(ctx context.Context, edges []models.MentionsEdge) error {
	return f.inner.SaveMentionsBatch(ctx, edges)
}

func (f failingEdgeRepo) SaveNextEpisodeBatch(ctx context.Context, edges []models.NextEpisodeEdge) error {
	return f.inner.SaveNextEpisodeBatch(ctx, edges)
}

func (f failingEdgeRepo) SaveHasEpisodeBatch(ctx context.Context, edges []models.HasEpisodeEdge) error {
	return f.inner.SaveHasEpisodeBatch(ctx, edges)
}

func (f failingEdgeRepo) SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	return f.inner.SaveEpisodeGetOrUpdate(ctx, episode)
}

func (f failingEdgeRepo) GetEntityEdgeByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error) {
	return f.inner.GetEntityEdgeByUUIDs(ctx, uuids)
}

// failEntitySaves swaps the env's entity repository for one whose batch
// save always fails, leaving every other slot wired as before.
func failEntitySaves(env *scriptedEnv) {
	env.wrapOps(func(bundle scopedStorage) scopedStorage {
		bundle.entities = failingNodeRepo{bundle.entities}
		return bundle
	})
}

// failEdgeSaves swaps the env's edge repository for one whose batch save
// always fails, leaving every other slot wired as before.
func failEdgeSaves(env *scriptedEnv) {
	env.wrapOps(func(bundle scopedStorage) scopedStorage {
		bundle.edges = failingEdgeRepo{bundle.edges}
		return bundle
	})
}

func TestAddTripletScopedSyntheticSupportSuppressed(t *testing.T) {
	t.Parallel()

	t.Run("scoped_dedupe_keeps_real_support_only", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
		store := env.store
		// The submitted endpoints are both new, so they resolve onto the
		// first two sequence draws and the stored duplicate must carry that
		// exact pair.
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-r1", GroupID: testGroupID,
			SourceNodeUUID: scopedSeqUUID(1), TargetNodeUUID: scopedSeqUUID(2),
			Name: "HOSTS", Fact: "Amsterdam hosts a famous museum",
			Episodes: []string{"ep-real"},
		})
		env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
			return []search.Candidate{{UUID: "edge-r1"}}, nil
		}
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`
		// The synthetic dedupe episode is the fourth draw, after both
		// endpoint preallocations and the proposed fact UUID.
		syntheticUUID := scopedSeqUUID(4)

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Amsterdam", TargetName: "Rotterdam",
			EdgeName: "HOSTS", Fact: "Amsterdam hosts the Rijksmuseum",
		})
		requireNoError(t, err)

		if res.Outcome != OutcomeCompleted || res.EdgeUUID != "edge-r1" {
			t.Fatalf("outcome = %s edge = %s, want completed retention of edge-r1", res.Outcome, res.EdgeUUID)
		}
		stored, ok := helperStoredEdge(store, "edge-r1")
		if !ok {
			t.Fatal("the retained duplicate must be saved")
		}
		if !slices.Contains(stored.Episodes, "ep-real") {
			t.Fatalf("the retained edge must keep its pre-existing real support, got %v", stored.Episodes)
		}
		if slices.Contains(stored.Episodes, syntheticUUID) {
			t.Fatalf("the synthetic dedupe episode %s must never persist as fact support, got %v", syntheticUUID, stored.Episodes)
		}
		if helperStoredEpisode(store, syntheticUUID) {
			t.Fatal("the synthetic dedupe episode is never stored as a node")
		}
		requireEpisodeLessWrites(t, store)
	})

	t.Run("raw_caller_attribution_survives_the_strip", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
		store := env.store
		helperSeedNode(store, "node-src", "Amsterdam", "stored summary")
		// The new target endpoint takes the first draw, the generated edge
		// UUID the second, the synthetic episode the third.
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-r2", GroupID: testGroupID,
			SourceNodeUUID: "node-src", TargetNodeUUID: scopedSeqUUID(1),
			Name: "HOSTS", Fact: "Amsterdam hosts a famous museum",
			Episodes: []string{"ep-real"},
		})
		env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
			return []search.Candidate{{UUID: "edge-r2"}}, nil
		}
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`
		syntheticUUID := scopedSeqUUID(3)

		_, err := env.g.AddTriplet(t.Context(),
			models.EntityNode{UUID: "node-src", GroupID: testGroupID, Name: "Amsterdam"},
			models.EntityNode{GroupID: testGroupID, Name: "Rotterdam"},
			models.EntityEdge{GroupID: testGroupID, Name: "HOSTS",
				Fact: "Amsterdam hosts the Rijksmuseum", Episodes: []string{"ep-caller"}},
			nil)
		requireNoError(t, err)

		stored, ok := helperStoredEdge(store, "edge-r2")
		if !ok {
			t.Fatal("the retained duplicate must be saved")
		}
		want := []string{"ep-real", "ep-caller"}
		if !slices.Equal(stored.Episodes, want) {
			t.Fatalf("stored support = %v, want the real and caller attribution without the synthetic episode %s", stored.Episodes, syntheticUUID)
		}
		if helperStoredEpisode(store, syntheticUUID) {
			t.Fatal("the synthetic dedupe episode is never stored as a node")
		}
	})
}

func TestAddTripletScopedOutcomeClassification(t *testing.T) {
	t.Parallel()

	t.Run("search_failure_stays_predispatch", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
			return nil, grapherr.QueryError("scripted-search", errors.New("duplicate-search-unavailable"))
		}

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Amsterdam", TargetName: "Rotterdam",
			EdgeName: "HOSTS", Fact: "Amsterdam hosts the Rijksmuseum",
		})
		if err == nil {
			t.Fatal("the failed search must surface its error")
		}
		if !strings.Contains(err.Error(), "duplicate-search-unavailable") {
			t.Fatalf("the original search failure must surface unchanged, got %v", err)
		}
		if partial, ok := errors.AsType[*PartialOrUnknownError](err); ok {
			t.Fatalf("a predispatch failure must never carry the unknown-outcome marker, got %+v", partial)
		}
		if res.Outcome != OutcomePredispatchFailed {
			t.Fatalf("outcome = %s, want predispatch-failed", res.Outcome)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("a predispatch failure writes nothing, got %v", order)
		}
	})

	t.Run("entity_save_failure_is_partial_or_unknown", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		failEntitySaves(env)

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Amsterdam", TargetName: "Rotterdam",
			EdgeName: "HOSTS", Fact: "Amsterdam hosts the Rijksmuseum",
		})
		if err == nil {
			t.Fatal("the failed entity save must surface its error")
		}
		partial, ok := errors.AsType[*PartialOrUnknownError](err)
		if !ok {
			t.Fatalf("an entity-save failure is dispatched-and-unknown, got %v", err)
		}
		if partial.Op != opAddTriplet {
			t.Fatalf("marker op = %q, want %q", partial.Op, opAddTriplet)
		}
		if partial.TargetUUID != scopedSeqUUID(3) || res.ProposedEdgeUUID != scopedSeqUUID(3) {
			t.Fatalf("marker target = %q proposed = %q, want the proposed fact UUID %s", partial.TargetUUID, res.ProposedEdgeUUID, scopedSeqUUID(3))
		}
		if ge, ok := errors.AsType[*grapherr.Error](err); !ok || ge.Kind != grapherr.KindQuery {
			t.Fatalf("the taxonomy must stay classifiable through the marker, got %v", err)
		}
		if res.Outcome != OutcomePartialOrUnknown {
			t.Fatalf("outcome = %s, want partial-or-unknown", res.Outcome)
		}
		requireEpisodeLessWrites(t, env.store)
	})

	t.Run("edge_save_failure_is_partial_or_unknown", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		failEdgeSaves(env)

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Amsterdam", TargetName: "Rotterdam",
			EdgeName: "HOSTS", Fact: "Amsterdam hosts the Rijksmuseum",
		})
		if err == nil {
			t.Fatal("the failed edge save must surface its error")
		}
		if _, ok := errors.AsType[*PartialOrUnknownError](err); !ok {
			t.Fatalf("an edge-save failure after a dispatched entity save is unknown-outcome, got %v", err)
		}
		if res.Outcome != OutcomePartialOrUnknown || res.ProposedEdgeUUID != scopedSeqUUID(3) {
			t.Fatalf("outcome = %s proposed = %s, want partial-or-unknown with the proposed UUID", res.Outcome, res.ProposedEdgeUUID)
		}
		if order := env.store.writeOrder(); !slices.Contains(order, "entity") || slices.Contains(order, "relates") {
			t.Fatalf("the entity write must have happened before the failed edge save, got %v", order)
		}
		requireEpisodeLessWrites(t, env.store)
	})
}

func TestAddTripletScopedRetainedIdentity(t *testing.T) {
	t.Parallel()

	t.Run("reverse_orientation_reports_retained_endpoints", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
		store := env.store
		// The stored duplicate runs target->source relative to the
		// submission; the same pair in either orientation may win the dedupe.
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-rev", GroupID: testGroupID,
			SourceNodeUUID: scopedSeqUUID(2), TargetNodeUUID: scopedSeqUUID(1),
			Name: "HOSTED_BY", Fact: "Rotterdam is hosted by Amsterdam",
			Episodes: []string{"ep-old"},
		})
		env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
			return []search.Candidate{{UUID: "edge-rev"}}, nil
		}
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Amsterdam", TargetName: "Rotterdam",
			EdgeName: "HOSTS", Fact: "Amsterdam hosts the Rijksmuseum",
		})
		requireNoError(t, err)

		if res.EdgeUUID != "edge-rev" {
			t.Fatalf("retained edge = %s, want the stored reverse-orientation duplicate edge-rev", res.EdgeUUID)
		}
		if res.SourceNodeUUID != scopedSeqUUID(2) || res.TargetNodeUUID != scopedSeqUUID(1) {
			t.Fatalf("retained endpoints = %s->%s, want the stored edge's swapped pair %s->%s",
				res.SourceNodeUUID, res.TargetNodeUUID, scopedSeqUUID(2), scopedSeqUUID(1))
		}
		if res.ProposedEdgeUUID != scopedSeqUUID(3) || res.ProposedEdgeUUID == res.EdgeUUID {
			t.Fatalf("proposed UUID = %s, want the internally generated %s distinct from the retained edge", res.ProposedEdgeUUID, scopedSeqUUID(3))
		}
		if len(res.Edges) == 0 || res.Edges[0].UUID != "edge-rev" {
			t.Fatalf("Edges[0] must be the retained fact, got %+v", res.Edges)
		}
		requireEpisodeLessWrites(t, store)
	})

	t.Run("self_loop_counts_one_node", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		node := helperSeedNode(store, "node-obo", "Ouroboros", "self reference")
		env.queries.nameCandidates[normalizeNameExact("Ouroboros")] = []models.EntityNode{node}

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Ouroboros", TargetName: "Ouroboros",
			EdgeName: "SELF", Fact: "Ouroboros bites its tail",
		})
		requireNoError(t, err)

		if res.EdgeUUID != scopedSeqUUID(3) {
			t.Fatalf("retained edge = %s, want the proposed new loop edge %s", res.EdgeUUID, scopedSeqUUID(3))
		}
		if res.SourceNodeUUID != "node-obo" || res.TargetNodeUUID != "node-obo" {
			t.Fatalf("the loop must sit on the single entity, got %s->%s", res.SourceNodeUUID, res.TargetNodeUUID)
		}
		if res.NodesSaved != 1 || res.EdgesSaved != 1 {
			t.Fatalf("unique persisted counts = %d nodes %d edges, want 1 and 1", res.NodesSaved, res.EdgesSaved)
		}
		stored, ok := helperStoredEdge(store, scopedSeqUUID(3))
		if !ok || stored.SourceNodeUUID != "node-obo" || stored.TargetNodeUUID != "node-obo" {
			t.Fatalf("the stored loop edge must persist on the one entity, got ok=%v edge=%+v", ok, stored)
		}
		// Both preallocated endpoint UUIDs lost to name resolution; neither
		// may appear as a stored node.
		for _, n := range []int{1, 2} {
			if _, ok := helperStoredNode(store, scopedSeqUUID(n)); ok {
				t.Fatalf("the bypassed preallocation %s must never persist as a node", scopedSeqUUID(n))
			}
		}
		requireEpisodeLessWrites(t, store)
	})
}

func TestAddTripletScopedPreallocationAndFallback(t *testing.T) {
	t.Parallel()

	t.Run("omitted_uuids_persist_under_preallocated_draws", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Utrecht", TargetName: "Eindhoven",
			EdgeName: "CONNECTS", Fact: "Utrecht connects to Eindhoven",
		})
		requireNoError(t, err)

		if res.SourceNodeUUID != scopedSeqUUID(1) || res.TargetNodeUUID != scopedSeqUUID(2) {
			t.Fatalf("endpoints = %s->%s, want the first two preallocated draws", res.SourceNodeUUID, res.TargetNodeUUID)
		}
		if res.EdgeUUID != scopedSeqUUID(3) || res.ProposedEdgeUUID != scopedSeqUUID(3) {
			t.Fatalf("edge = %s proposed = %s, want the third draw on both", res.EdgeUUID, res.ProposedEdgeUUID)
		}
		for _, n := range []int{1, 2} {
			node, ok := helperStoredNode(store, scopedSeqUUID(n))
			if !ok {
				t.Fatalf("endpoint %s must persist under its preallocated UUID", scopedSeqUUID(n))
			}
			if node.GroupID != testGroupID {
				t.Fatalf("endpoint %s group = %q, want the trusted group", scopedSeqUUID(n), node.GroupID)
			}
		}
		if res.NodesSaved != 2 {
			t.Fatalf("unique node count = %d, want 2", res.NodesSaved)
		}
		requireEpisodeLessWrites(t, store)
	})

	t.Run("same_name_stored_entity_wins_over_preallocation", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		stored := helperSeedNode(store, "node-kept", "Rotterdam", "kept summary")
		env.queries.nameCandidates[normalizeNameExact("Rotterdam")] = []models.EntityNode{stored}

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Amsterdam", TargetName: "Rotterdam",
			EdgeName: "NEAR", Fact: "Amsterdam sits near Rotterdam",
		})
		requireNoError(t, err)

		if res.TargetNodeUUID != "node-kept" {
			t.Fatalf("target = %s, want the stored same-name entity node-kept", res.TargetNodeUUID)
		}
		if _, ok := helperStoredNode(store, scopedSeqUUID(2)); ok {
			t.Fatal("the bypassed target preallocation must never persist as a node")
		}
		if res.NodesSaved != 2 {
			t.Fatalf("unique node count = %d, want 2 (one new, one stored)", res.NodesSaved)
		}
		requireEpisodeLessWrites(t, store)
	})

	t.Run("supplied_uuid_keeps_stored_name", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		helperSeedNode(store, "node-stored", "Utrecht", "stored summary")

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID:        testGroupID,
			SourceNodeUUID: "node-stored", SourceName: "A Totally Different Name",
			TargetName: "Eindhoven",
			EdgeName:   "CONNECTS", Fact: "Utrecht connects to Eindhoven",
		})
		requireNoError(t, err)

		if res.SourceNodeUUID != "node-stored" {
			t.Fatalf("source = %s, want the stored node the supplied UUID hit", res.SourceNodeUUID)
		}
		stored, ok := helperStoredNode(store, "node-stored")
		if !ok || stored.Name != "Utrecht" {
			t.Fatalf("a stored node hit by UUID keeps its stored name, got ok=%v name=%q", ok, stored.Name)
		}
		requireEpisodeLessWrites(t, store)
	})
}

func TestAddTripletScopedGroupStampsAllRecords(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	// A group distinct from the config default proves the stamp comes from
	// the input, not from the environment.
	const scopedGroup = "scoped-group"

	res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
		GroupID: scopedGroup, SourceName: "Amsterdam", TargetName: "Rotterdam",
		EdgeName: "HOSTS", Fact: "Amsterdam hosts the Rijksmuseum",
	})
	requireNoError(t, err)

	for _, n := range []int{1, 2} {
		node, ok := helperStoredNode(store, scopedSeqUUID(n))
		if !ok || node.GroupID != scopedGroup {
			t.Fatalf("endpoint %s group = %q ok=%v, want the trusted group %q", scopedSeqUUID(n), node.GroupID, ok, scopedGroup)
		}
	}
	edge, ok := helperStoredEdge(store, scopedSeqUUID(3))
	if !ok || edge.GroupID != scopedGroup {
		t.Fatalf("edge group = %q ok=%v, want the trusted group %q", edge.GroupID, ok, scopedGroup)
	}
	if res.EdgeUUID != scopedSeqUUID(3) {
		t.Fatalf("edge = %s, want the proposed third draw", res.EdgeUUID)
	}
	requireEpisodeLessWrites(t, store)
}

func TestAddTripletScopedTemporalPins(t *testing.T) {
	t.Parallel()

	t.Run("inferred_bound_and_host_created_at", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"2026-02-01T08:30:00Z","invalid_at":""}`

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Utrecht", TargetName: "Eindhoven",
			EdgeName: "CONNECTS", Fact: "Utrecht connects to Eindhoven",
		})
		requireNoError(t, err)

		stored, ok := helperStoredEdge(store, scopedSeqUUID(3))
		if !ok {
			t.Fatal("the new edge must be saved")
		}
		wantValidAt := time.Date(2026, 2, 1, 8, 30, 0, 0, time.UTC)
		if stored.ValidAt == nil || !stored.ValidAt.Equal(wantValidAt) {
			t.Fatalf("valid_at = %v, want the inferred value %v, never the clock's now", stored.ValidAt, wantValidAt)
		}
		if stored.CreatedAt.IsZero() || !stored.CreatedAt.Equal(fixedNow) {
			t.Fatalf("created_at = %v, want the host clock's %v", stored.CreatedAt, fixedNow)
		}
		node, _ := helperStoredNode(store, scopedSeqUUID(1))
		if node.CreatedAt.IsZero() || !node.CreatedAt.Equal(fixedNow) {
			t.Fatalf("node created_at = %v, want the host clock's %v", node.CreatedAt, fixedNow)
		}
		if res.Outcome != OutcomeCompleted {
			t.Fatalf("outcome = %s, want completed", res.Outcome)
		}
		requireEpisodeLessWrites(t, store)
	})

	t.Run("unparseable_inference_leaves_edge_undated", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		env.llm.responses["EdgeTimestamps"] = `not-json`

		res, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID: testGroupID, SourceName: "Utrecht", TargetName: "Eindhoven",
			EdgeName: "CONNECTS", Fact: "Utrecht connects to Eindhoven",
		})
		requireNoError(t, err)

		stored, ok := helperStoredEdge(store, scopedSeqUUID(3))
		if !ok {
			t.Fatal("the undated edge must still be saved")
		}
		if stored.ValidAt != nil || stored.InvalidAt != nil {
			t.Fatalf("failed date inference must leave the fact undated, got valid_at=%v invalid_at=%v", stored.ValidAt, stored.InvalidAt)
		}
		if res.Outcome != OutcomeCompleted {
			t.Fatalf("a failed inference still completes, got %s", res.Outcome)
		}
		requireEpisodeLessWrites(t, store)
	})
}
