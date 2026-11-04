package graphmemory

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func (f *fakeEpisodeHelpers) deleteRelatesToEdges(_ context.Context, _ *driver.GraphView, uuids []string) error {
	f.store.record("relates-to-delete")
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	for _, uuid := range uuids {
		delete(f.store.edges, uuid)
	}
	return nil
}

func (f *fakeEpisodeHelpers) deleteEpisodicNode(_ context.Context, _ *driver.GraphView, uuid string) error {
	f.store.record("episodic-node-delete")
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	delete(f.store.episodes, uuid)
	// The detach removes the episode node and its incident MENTIONS edges;
	// saga-chain records stay as dangling references, exactly like the
	// broad episode-delete fake the removal flow already uses.
	mentions := f.store.mentions[:0]
	for _, mention := range f.store.mentions {
		if mention.SourceNodeUUID != uuid && mention.TargetNodeUUID != uuid {
			mentions = append(mentions, mention)
		}
	}
	f.store.mentions = mentions
	return nil
}

// scriptedPredicateHelpers records the dispatched view groups and UUIDs
// and scripts dispatch failures. The delegate runs first so a scripted
// failure still records the marker and mutates the store: the dispatch
// happened and the remote outcome is unknown, which is the semantics
// under test.
type scriptedPredicateHelpers struct {
	*fakeEpisodeHelpers
	*fakeQueries
	edgeGroups    []string
	edgeUUIDs     [][]string
	episodeGroups []string
	episodeUUIDs  []string
	edgeErr       error
	episodeErr    error
}

func (h *scriptedPredicateHelpers) deleteRelatesToEdges(ctx context.Context, view *driver.GraphView, uuids []string) error {
	h.edgeGroups = append(h.edgeGroups, view.GroupID())
	h.edgeUUIDs = append(h.edgeUUIDs, slices.Clone(uuids))
	if err := h.fakeEpisodeHelpers.deleteRelatesToEdges(ctx, view, uuids); err != nil {
		return err
	}
	return h.edgeErr
}

func (h *scriptedPredicateHelpers) deleteEpisodicNode(ctx context.Context, view *driver.GraphView, uuid string) error {
	h.episodeGroups = append(h.episodeGroups, view.GroupID())
	h.episodeUUIDs = append(h.episodeUUIDs, uuid)
	if err := h.fakeEpisodeHelpers.deleteEpisodicNode(ctx, view, uuid); err != nil {
		return err
	}
	return h.episodeErr
}

// predicateRoutingEnv builds the scripted env with the predicate fake
// installed on the queries seam, so the seam resolution picks it up.
func predicateRoutingEnv(t *testing.T) (*scriptedEnv, *scriptedPredicateHelpers) {
	t.Helper()
	env := newScriptedEnv(t)
	helpers := &scriptedPredicateHelpers{
		fakeEpisodeHelpers: newFakeEpisodeHelpers(env.store),
		fakeQueries:        env.queries,
	}
	env.g.queries = helpers
	return env, helpers
}

func seedPredicateEdge(store *recordingStores) {
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-1", GroupID: testGroupID, Name: "RELATES_TO",
		Fact: "fact of edge-1", Episodes: []string{"ep-1"},
	})
}

func TestDeletionPredicateConstruction(t *testing.T) {
	t.Parallel()
	// Runtime value assertions on the constant text: each destructive
	// statement must name its one record kind and no other, so a UUID
	// collision across kinds can never authorize deleting the wrong
	// record.
	tests := []struct {
		name      string
		statement string
		required  []string
		forbidden []string
	}{
		{
			name:      "relates-to edge delete is RELATES_TO-only",
			statement: qDeleteRelatesToEdges,
			required:  []string{"RELATES_TO", "DELETE e"},
			forbidden: []string{"MENTIONS", "HAS_MEMBER"},
		},
		{
			name:      "episodic node delete is Episodic-only",
			statement: qDeleteEpisodicNode,
			required:  []string{":Episodic", "DETACH DELETE", "RETURN edge_uuids"},
			forbidden: []string{":Entity", ":Community"},
		},
		{
			name:      "entity node delete stays Entity-only",
			statement: qDeleteEntityNodes,
			required:  []string{":Entity"},
			forbidden: []string{":Episodic", ":Community"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			for _, want := range tc.required {
				if !strings.Contains(tc.statement, want) {
					t.Errorf("statement must contain %q:\n%s", want, tc.statement)
				}
			}
			for _, banned := range tc.forbidden {
				if strings.Contains(tc.statement, banned) {
					t.Errorf("statement must not contain %q:\n%s", banned, tc.statement)
				}
			}
		})
	}
}

func TestDeletionPredicatesSeamResolution(t *testing.T) {
	t.Parallel()
	t.Run("plain scripted env falls back to the root-backed implementation", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		resolved := env.g.deletionPredicates()
		if _, ok := resolved.(rootEpisodeHelpers); !ok {
			t.Fatalf("a queries seam without the predicate operations must resolve to the root-backed helpers, got %T", resolved)
		}
	})

	t.Run("widened env picks up the installed fake", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		predicates := env.g.deletionPredicates()
		if _, ok := predicates.(helperEnvFake); !ok {
			t.Fatalf("the widened queries seam must carry the predicate operations, got %T", predicates)
		}
		seedPredicateEdge(env.store)
		helperSeedEpisode(env.store, "ep-1", helperTimeBase)
		helperSeedNode(env.store, "node-1", "Lin", "summary of Lin")
		helperSeedMention(env.store, "ep-1", "node-1")
		groupID := testGroupID
		view := env.root.View(&groupID)

		if err := predicates.deleteRelatesToEdges(t.Context(), view, []string{"edge-1"}); err != nil {
			t.Fatalf("edge delete through the seam: %v", err)
		}
		if err := predicates.deleteEpisodicNode(t.Context(), view, "ep-1"); err != nil {
			t.Fatalf("episode delete through the seam: %v", err)
		}

		if _, ok := helperStoredEdge(env.store, "edge-1"); ok {
			t.Fatal("the seeded edge must leave the store through the seam")
		}
		if helperStoredEpisode(env.store, "ep-1") {
			t.Fatal("the seeded episode must leave the store through the seam")
		}
		if mentions := env.store.savedMentions(); len(mentions) != 0 {
			t.Fatalf("the episode's incident mentions must be pruned, got %v", mentions)
		}
		order := env.store.writeOrder()
		if !slices.Contains(order, "relates-to-delete") {
			t.Fatalf("the write order must carry the edge-delete marker, got %v", order)
		}
		if !slices.Contains(order, "episodic-node-delete") {
			t.Fatalf("the write order must carry the episode-delete marker, got %v", order)
		}
	})
}

func TestDeletionPredicateRouting(t *testing.T) {
	t.Parallel()
	t.Run("happy path records the dispatched groups and uuids", func(t *testing.T) {
		t.Parallel()
		env, helpers := predicateRoutingEnv(t)
		seedPredicateEdge(env.store)
		helperSeedEpisode(env.store, "ep-1", helperTimeBase)
		helperSeedNode(env.store, "node-1", "Lin", "summary of Lin")
		helperSeedMention(env.store, "ep-1", "node-1")

		edgeGroup := testGroupID
		episodeGroup := "othergroup"
		if err := env.g.deletionPredicates().deleteRelatesToEdges(t.Context(), env.root.View(&edgeGroup), []string{"edge-1"}); err != nil {
			t.Fatalf("edge delete dispatch: %v", err)
		}
		if err := env.g.deletionPredicates().deleteEpisodicNode(t.Context(), env.root.View(&episodeGroup), "ep-1"); err != nil {
			t.Fatalf("episode delete dispatch: %v", err)
		}

		if !slices.Equal(helpers.edgeGroups, []string{edgeGroup}) {
			t.Fatalf("edge dispatch groups = %v, want [%s]", helpers.edgeGroups, edgeGroup)
		}
		if !slices.Equal(helpers.episodeGroups, []string{episodeGroup}) {
			t.Fatalf("episode dispatch groups = %v, want [%s]", helpers.episodeGroups, episodeGroup)
		}
		if len(helpers.edgeUUIDs) != 1 || !slices.Equal(helpers.edgeUUIDs[0], []string{"edge-1"}) {
			t.Fatalf("edge dispatch uuids = %v, want [[edge-1]]", helpers.edgeUUIDs)
		}
		if !slices.Equal(helpers.episodeUUIDs, []string{"ep-1"}) {
			t.Fatalf("episode dispatch uuids = %v, want [ep-1]", helpers.episodeUUIDs)
		}
		if _, ok := helperStoredEdge(env.store, "edge-1"); ok {
			t.Fatal("the seeded edge must be gone after the dispatch")
		}
		if helperStoredEpisode(env.store, "ep-1") {
			t.Fatal("the seeded episode must be gone after the dispatch")
		}
		if mentions := env.store.savedMentions(); len(mentions) != 0 {
			t.Fatalf("the episode's incident mentions must be pruned, got %v", mentions)
		}
	})

	t.Run("scripted edge failure surfaces after the delegate ran", func(t *testing.T) {
		t.Parallel()
		env, helpers := predicateRoutingEnv(t)
		seedPredicateEdge(env.store)
		groupID := testGroupID
		view := env.root.View(&groupID)
		helpers.edgeErr = grapherr.NewTransportError("scripted", errors.New("connection reset"))

		err := env.g.deletionPredicates().deleteRelatesToEdges(t.Context(), view, []string{"edge-1"})
		if !errors.Is(err, helpers.edgeErr) {
			t.Fatalf("the scripted dispatch failure must surface, got %v", err)
		}
		if _, ok := helperStoredEdge(env.store, "edge-1"); ok {
			t.Fatal("the delegate runs before the scripted failure, so the edge must already be gone from the store")
		}
		if !slices.Contains(env.store.writeOrder(), "relates-to-delete") {
			t.Fatalf("the dispatch marker must be recorded even on failure, got %v", env.store.writeOrder())
		}
	})

	t.Run("scripted episode failure surfaces after the delegate ran", func(t *testing.T) {
		t.Parallel()
		env, helpers := predicateRoutingEnv(t)
		helperSeedEpisode(env.store, "ep-1", helperTimeBase)
		helperSeedNode(env.store, "node-1", "Lin", "summary of Lin")
		helperSeedMention(env.store, "ep-1", "node-1")
		groupID := testGroupID
		view := env.root.View(&groupID)
		helpers.episodeErr = grapherr.NewTransportError("scripted", errors.New("connection reset"))

		err := env.g.deletionPredicates().deleteEpisodicNode(t.Context(), view, "ep-1")
		if !errors.Is(err, helpers.episodeErr) {
			t.Fatalf("the scripted dispatch failure must surface, got %v", err)
		}
		if helperStoredEpisode(env.store, "ep-1") {
			t.Fatal("the delegate runs before the scripted failure, so the episode must already be gone from the store")
		}
		if !slices.Contains(env.store.writeOrder(), "episodic-node-delete") {
			t.Fatalf("the dispatch marker must be recorded even on failure, got %v", env.store.writeOrder())
		}
	})
}

func TestDeleteRelatesToEdgesEmptyInputSkipsDispatch(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	h := rootEpisodeHelpers{rootQueries{root: env.root}}
	groupID := testGroupID
	view := env.root.View(&groupID)
	if err := h.deleteRelatesToEdges(t.Context(), view, nil); err != nil {
		t.Fatalf("a nil uuid list must be a no-op, got %v", err)
	}
	if err := h.deleteRelatesToEdges(t.Context(), view, []string{}); err != nil {
		t.Fatalf("an empty uuid list must be a no-op, got %v", err)
	}
	if order := env.store.writeOrder(); len(order) != 0 {
		t.Fatalf("no statement may be dispatched for an empty list, got %v", order)
	}
}
