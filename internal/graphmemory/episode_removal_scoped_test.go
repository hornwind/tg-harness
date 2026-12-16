package graphmemory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// removalHelpersFake widens the episode-helpers fake with the incident
// RELATES_TO read behind the retention rule plus per-leg failure hooks. The
// scripted delete failures run the inherited fake first (mutating the store
// and recording the marker), then return the scripted error: the dispatch
// happened, the remote outcome is unknown.
type removalHelpersFake struct {
	*fakeEpisodeHelpers
	failIncident        error
	failMentioned       error
	failEpisodesByNode  error
	failRelatesToDelete error
	failEpisodicDelete  error
	failNodeDelete      error
}

func (f *removalHelpersFake) MentionedNodes(ctx context.Context, episodeUUIDs []string) ([]models.EntityNode, error) {
	if f.failMentioned != nil {
		return nil, f.failMentioned
	}
	return f.fakeEpisodeHelpers.MentionedNodes(ctx, episodeUUIDs)
}

func (f *removalHelpersFake) EpisodesByNode(ctx context.Context, nodeUUID string) ([]models.EpisodicNode, error) {
	if f.failEpisodesByNode != nil {
		return nil, f.failEpisodesByNode
	}
	return f.fakeEpisodeHelpers.EpisodesByNode(ctx, nodeUUID)
}

func (f *removalHelpersFake) IncidentEntityEdges(ctx context.Context, nodeUUIDs []string) ([]models.EntityEdge, error) {
	if f.failIncident != nil {
		return nil, f.failIncident
	}
	return f.fakeEpisodeHelpers.IncidentEntityEdges(ctx, nodeUUIDs)
}

func (f *removalHelpersFake) deleteRelatesToEdgesIn(ctx context.Context, group string, uuids []string) error {
	if err := f.fakeEpisodeHelpers.deleteRelatesToEdgesIn(ctx, group, uuids); err != nil {
		return err
	}
	return f.failRelatesToDelete
}

func (f *removalHelpersFake) deleteEpisodicNodeIn(ctx context.Context, group string, uuid string) error {
	if err := f.fakeEpisodeHelpers.deleteEpisodicNodeIn(ctx, group, uuid); err != nil {
		return err
	}
	return f.failEpisodicDelete
}

func (f *removalHelpersFake) DeleteEntityNodes(ctx context.Context, uuids []string) error {
	if err := f.fakeEpisodeHelpers.DeleteEntityNodes(ctx, uuids); err != nil {
		return err
	}
	return f.failNodeDelete
}

// newScopedRemovalEnv builds the scripted env with the removal operations
// installed over the shared store.
func newScopedRemovalEnv(t *testing.T) (*scriptedEnv, *removalHelpersFake) {
	t.Helper()
	env := newScriptedEnv(t)
	helpers := &removalHelpersFake{fakeEpisodeHelpers: newFakeEpisodeHelpers(env.store)}
	env.helpers = helpers
	env.wire(env.g)
	return env, helpers
}

// installRemovalRepos reassigns the env's operation set with per-leg
// overrides; a nil override keeps the default recording store.
func installRemovalRepos(env *scriptedEnv, episodes storeEpisodes, edges storeEdges, entities storeEntities) {
	env.wrapOps(func(bundle scopedStorage) scopedStorage {
		if episodes != nil {
			bundle.episodes = episodes
		}
		if edges != nil {
			bundle.edges = edges
		}
		if entities != nil {
			bundle.entities = entities
		}
		return bundle
	})
}

// groupFilterEpisodes resolves episodes the way the production per-view
// repository does: only episodes of the view's group are visible, so a UUID
// owned by another group's graph key reads as not-found.
type groupFilterEpisodes struct {
	*recordingStores
	groupID string
}

func (s groupFilterEpisodes) GetByUUID(ctx context.Context, uuid string) (models.EpisodicNode, error) {
	episode, err := s.recordingStores.GetByUUID(ctx, uuid)
	if err != nil {
		return models.EpisodicNode{}, err
	}
	if episode.GroupID != s.groupID {
		return models.EpisodicNode{}, &grapherr.Error{
			Kind: grapherr.KindQuery,
			Op:   "episode-get",
			Detail: fmt.Sprintf(
				"episode node %s not found; it may have been deleted. Verify the identifier and retry, or list by group ID to see what remains",
				uuid),
			Cause: driver.ErrNotFound,
		}
	}
	return episode, nil
}

// failingEdges scripts the support-cleanup read leg: the lookup fails before
// anything is dispatched, which must stay a definite predispatch failure.
type failingEdgeReads struct {
	*recordingStores
	err error
}

func (s failingEdgeReads) GetEntityEdgeByUUIDs(_ context.Context, _ []string) ([]models.EntityEdge, error) {
	return nil, s.err
}

// lostAckEdges models a support-update dispatch whose statement reached the
// server but whose acknowledgement was lost: the delegate records the write
// first, then the scripted failure surfaces. cancel, when set, cancels the
// operation context after the recording, modeling a cancellation that hit
// mid-cleanup once the statement was already out.
type lostAckEdges struct {
	*recordingStores
	err    error
	cancel context.CancelFunc
}

func (s lostAckEdges) SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error {
	if err := s.recordingStores.SaveEntityEdgeBatch(ctx, edges); err != nil {
		return err
	}
	if s.cancel != nil {
		s.cancel()
	}
	return s.err
}

type refusingEdgeSave struct {
	*recordingStores
	err error
}

func (s refusingEdgeSave) SaveEntityEdgeBatch(context.Context, []models.EntityEdge) error {
	return s.err
}

type refusingRemovalDeletion struct {
	pipelineDeletion
	err error
}

func (d refusingRemovalDeletion) DeleteRelatesToEdges(context.Context, []string) error {
	return d.err
}

// failingEntities scripts the survivor summary-save leg: rejectErr fails the
// save before it records; lostAckErr records the save first and then fails,
// so the write landed while the caller still sees an error.
type failingEntitySaves struct {
	nodeRepoAdapter
	rejectErr  error
	lostAckErr error
}

func (s failingEntitySaves) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	if s.rejectErr != nil {
		return s.rejectErr
	}
	if err := s.nodeRepoAdapter.SaveBatch(ctx, nodes); err != nil {
		return err
	}
	return s.lostAckErr
}

func scopedSeedEpisodeInGroup(store *recordingStores, uuid, groupID string, validAt time.Time, entityEdges ...string) {
	store.mu.Lock()
	defer store.mu.Unlock()
	store.episodes[uuid] = models.EpisodicNode{
		UUID:        uuid,
		GroupID:     groupID,
		Name:        fmt.Sprintf("name of %s", uuid),
		Source:      models.SourceText,
		Content:     fmt.Sprintf("content of %s", uuid),
		ValidAt:     validAt,
		CreatedAt:   validAt,
		EntityEdges: entityEdges,
	}
}

// newScopedRemovalScenario seeds the canonical support-cleanup fixture on
// the scoped removal env: one removed episode attributing a shared edge
// (also supported by a second episode) and an emptied orphan edge, over one
// node only the removed episode mentions and one node both episodes mention.
// A third edge sits in the episode's persisted list but is attributed only
// to the other episode, plus one stale edge with no attribution at all.
func newScopedRemovalScenario(t *testing.T) (*scriptedEnv, models.EntityEdge) {
	t.Helper()
	env, _ := newScopedRemovalEnv(t)
	store := env.store
	sharedAt := helperTimeBase.Add(2 * time.Hour)
	helperSeedEpisode(store, "ep-removed", helperTimeBase, "edge-shared", "edge-orphan", "edge-foreign", "edge-stale")
	helperSeedEpisode(store, "ep-other", helperTimeBase.Add(24*time.Hour), "edge-shared")
	helperSeedNode(store, "node-a", "node-a", "summary of node-a")
	helperSeedNode(store, "node-b", "node-b", "summary of node-b")
	helperSeedMention(store, "ep-removed", "node-a")
	helperSeedMention(store, "ep-removed", "node-b")
	helperSeedMention(store, "ep-other", "node-b")
	shared := models.EntityEdge{
		UUID: "edge-shared", GroupID: testGroupID,
		SourceNodeUUID: "node-a", TargetNodeUUID: "node-b",
		Name: "SUPPORTS", Fact: "node-a supports node-b",
		Episodes: []string{"ep-removed", "ep-other"}, ValidAt: &sharedAt,
	}
	helperSeedEdge(store, shared)
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-orphan", GroupID: testGroupID,
		SourceNodeUUID: "node-b", TargetNodeUUID: "node-a",
		Name: "ORPHANS", Fact: "node-b orphans node-a",
		Episodes: []string{"ep-removed"}, ValidAt: &sharedAt,
	})
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-foreign", GroupID: testGroupID,
		SourceNodeUUID: "node-b", TargetNodeUUID: "node-b",
		Name: "FOREIGN", Fact: "node-b stands alone",
		Episodes: []string{"ep-other"}, ValidAt: &sharedAt,
	})
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-stale", GroupID: testGroupID,
		SourceNodeUUID: "node-b", TargetNodeUUID: "node-b",
		Name: "STALE", Fact: "a stale edge with no attribution",
		Episodes: nil, ValidAt: &sharedAt,
	})
	env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-b","summary":"rebuilt summary of node-b"}]}`
	return env, shared
}

func requireScopedZeroCompleted(t *testing.T, res ScopedEpisodeRemovalResult) {
	t.Helper()
	if res.EpisodeDeleted != 0 || res.FactsDeleted != 0 || res.FactsUpdated != 0 || res.EntitiesDeleted != 0 {
		t.Fatalf("a miss must carry zero counts, got %+v", res)
	}
	if res.SummaryRefresh != SummaryRefreshComplete {
		t.Fatalf("a miss must report a complete summary refresh, got %q", res.SummaryRefresh)
	}
}

func requireScopedZeroCounts(t *testing.T, res ScopedEpisodeRemovalResult) {
	t.Helper()
	if res.EpisodeDeleted != 0 || res.FactsDeleted != 0 || res.FactsUpdated != 0 || res.EntitiesDeleted != 0 {
		t.Fatalf("a failed removal must carry no counts, got %+v", res)
	}
}

func requireScopedFullCounts(t *testing.T, res ScopedEpisodeRemovalResult) {
	t.Helper()
	if res.EpisodeDeleted != 1 {
		t.Fatalf("the episode delete was acknowledged, got %+v", res)
	}
	if res.FactsDeleted != 0 || res.FactsUpdated != 0 || res.EntitiesDeleted != 0 {
		t.Fatalf("no other deletion may be inflated on a summary warning, got %+v", res)
	}
}

// chainState snapshots every repair surface the scoped removal must not
// touch, serialized for byte comparison.
func chainState(t *testing.T, store *recordingStores) string {
	t.Helper()
	store.mu.Lock()
	defer store.mu.Unlock()
	encoded, err := json.Marshal(struct {
		Next  []models.NextEpisodeEdge   `json:"next"`
		Has   []models.HasEpisodeEdge    `json:"has"`
		Sagas map[string]models.SagaNode `json:"sagas"`
	}{
		Next:  slices.Clone(store.nextEdges),
		Has:   slices.Clone(store.hasEdges),
		Sagas: maps.Clone(store.sagas),
	})
	if err != nil {
		t.Fatalf("chain state marshal: %v", err)
	}
	return string(encoded)
}

func communityState(t *testing.T, env *scriptedEnv) string {
	t.Helper()
	encoded, err := json.Marshal(struct {
		Communities []models.CommunityNode           `json:"communities"`
		Memberships []models.CommunityMembershipEdge `json:"memberships"`
	}{env.commStores.savedCommunities(), env.commStores.savedMemberships()})
	if err != nil {
		t.Fatalf("community state marshal: %v", err)
	}
	return string(encoded)
}

// TestScopedRemovalMissVariantsIdenticalZero pins the miss identity: a
// never-existing UUID, an episode a prior removal already deleted, and an
// episode owned by another group's graph key all return the identical
// completed zero result, mutate nothing, and never reach a model.
func TestScopedRemovalMissVariantsIdenticalZero(t *testing.T) {
	t.Parallel()
	failEveryModelCall := func(env *scriptedEnv) {
		env.llm.fail = func(llmCall, int) error {
			return errors.New("no model call may happen on a removal miss")
		}
		if emb, ok := env.emb.(*fakeEmbedder); ok {
			emb.fail = func([]string) error {
				return errors.New("no embedding call may happen on a removal miss")
			}
		}
	}

	t.Run("never existing uuid", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		failEveryModelCall(env)
		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-nobody")
		requireNoError(t, err)
		requireScopedZeroCompleted(t, res)
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("a miss dispatches nothing, got order %v", order)
		}
	})

	t.Run("already removed episode", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		failEveryModelCall(env)
		helperSeedEpisode(env.store, "ep-gone", helperTimeBase)
		first, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-gone")
		requireNoError(t, err)
		if first.EpisodeDeleted != 1 {
			t.Fatalf("the first removal must acknowledge the delete, got %+v", first)
		}
		before := len(env.store.writeOrder())
		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-gone")
		requireNoError(t, err)
		requireScopedZeroCompleted(t, res)
		if after := env.store.writeOrder(); len(after) != before {
			t.Fatalf("the retry must dispatch nothing new, got %v", after[before:])
		}
	})

	t.Run("episode owned by another group", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		failEveryModelCall(env)
		scopedSeedEpisodeInGroup(env.store, "ep-foreign-group", "othergroup", helperTimeBase)
		installRemovalRepos(env, groupFilterEpisodes{recordingStores: env.store, groupID: testGroupID}, nil, nil)
		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-foreign-group")
		requireNoError(t, err)
		requireScopedZeroCompleted(t, res)
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("a cross-group miss dispatches nothing, got order %v", order)
		}
	})
}

// TestScopedRemovalReadFailuresArePredispatch pins that every planning read
// failure is a plain classified error: the original error instance passes
// through unchanged, never the unknown-outcome marker, with zero counts.
func TestScopedRemovalReadFailuresArePredispatch(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		script func(t *testing.T) (*scriptedEnv, *removalHelpersFake, error)
	}{
		{
			name: "episode resolve read failure",
			script: func(t *testing.T) (*scriptedEnv, *removalHelpersFake, error) {
				env, helpers := newScopedRemovalEnv(t)
				helperSeedEpisode(env.store, "ep-1", helperTimeBase)
				want := grapherr.NewTransportError("scripted-episode-read", errors.New("connection reset"))
				env.store.getByUUIDFail = func(string) error { return want }
				return env, helpers, want
			},
		},
		{
			name: "support edge read failure",
			script: func(t *testing.T) (*scriptedEnv, *removalHelpersFake, error) {
				env, helpers := newScopedRemovalEnv(t)
				helperSeedEpisode(env.store, "ep-1", helperTimeBase, "edge-1")
				helperSeedEdge(env.store, models.EntityEdge{
					UUID: "edge-1", GroupID: testGroupID, Name: "RELATES_TO",
					Fact: "fact of edge-1", Episodes: []string{"ep-1"},
				})
				want := grapherr.NewTransportError("scripted-edge-read", errors.New("connection reset"))
				installRemovalRepos(env, nil, failingEdgeReads{recordingStores: env.store, err: want}, nil)
				return env, helpers, want
			},
		},
		{
			name: "mentioned nodes read failure",
			script: func(t *testing.T) (*scriptedEnv, *removalHelpersFake, error) {
				env, helpers := newScopedRemovalEnv(t)
				helperSeedEpisode(env.store, "ep-1", helperTimeBase)
				helpers.failMentioned = grapherr.NewTransportError("scripted-mentioned", errors.New("connection reset"))
				return env, helpers, helpers.failMentioned
			},
		},
		{
			name: "per node episode read failure",
			script: func(t *testing.T) (*scriptedEnv, *removalHelpersFake, error) {
				env, helpers := newScopedRemovalEnv(t)
				helperSeedEpisode(env.store, "ep-1", helperTimeBase)
				helperSeedNode(env.store, "node-a", "node-a", "summary of node-a")
				helperSeedMention(env.store, "ep-1", "node-a")
				helpers.failEpisodesByNode = grapherr.NewTransportError("scripted-episodes-by-node", errors.New("connection reset"))
				return env, helpers, helpers.failEpisodesByNode
			},
		},
		{
			name: "incident edge read failure",
			script: func(t *testing.T) (*scriptedEnv, *removalHelpersFake, error) {
				env, helpers := newScopedRemovalEnv(t)
				helperSeedEpisode(env.store, "ep-1", helperTimeBase)
				helperSeedNode(env.store, "node-a", "node-a", "summary of node-a")
				helperSeedMention(env.store, "ep-1", "node-a")
				helpers.failIncident = grapherr.NewTransportError("scripted-incident", errors.New("connection reset"))
				return env, helpers, helpers.failIncident
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env, _, want := tc.script(t)
			res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-1")
			if err == nil {
				t.Fatal("a genuine read failure must surface as an error, never a fake miss")
			}
			if !errors.Is(err, want) {
				t.Fatalf("below the boundary the original error instance must pass through unchanged, got %v", err)
			}
			if _, partial := errors.AsType[*PartialOrUnknownError](err); partial {
				t.Fatalf("a read failure dispatched nothing, it must never carry the unknown-outcome marker: %v", err)
			}
			requireScopedZeroCounts(t, res)
			if got := ClassifyScopedRemoval(res, err); got != OutcomePredispatchFailed {
				t.Fatalf("a read failure classifies as predispatch-failed, got %q", got)
			}
		})
	}
}

// TestScopedRemovalSupportCleanupExact pins the support-cleanup contract on
// the canonical fixture: the shared edge keeps the other episode's
// attribution with a regenerated fact embedding and untouched provenance,
// the emptied edge is hard-deleted, non-attributing and attribution-free
// edges in the list stay untouched, and the pinned dispatch order holds.
func TestScopedRemovalSupportCleanupExact(t *testing.T) {
	t.Parallel()
	env, shared := newScopedRemovalScenario(t)

	res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
	requireNoError(t, err)

	if res.EpisodeDeleted != 1 || res.FactsUpdated != 1 || res.FactsDeleted != 1 || res.EntitiesDeleted != 0 {
		t.Fatalf("counts = %+v, want EpisodeDeleted=1 FactsUpdated=1 FactsDeleted=1 EntitiesDeleted=0", res)
	}
	if res.SummaryRefresh != SummaryRefreshStaleKept {
		t.Fatalf("summary refresh = %q, want stale-kept: node-a keeps its prior summary", res.SummaryRefresh)
	}
	if got := ClassifyScopedRemoval(res, nil); got != OutcomeCompletedWithWarning {
		t.Fatalf("a kept stale summary classifies as completed-with-warning, got %q", got)
	}

	// Pinned dispatch order: the shared-edge save, the fact delete, the
	// episode delete, then the one survivor rebuild save (node-b). Node-a
	// is not saved. The legacy broad statements never appear.
	order := env.store.writeOrder()
	if len(order) != 4 {
		t.Fatalf("write order = %v, want the four-entry pinned sequence: node-a is not saved", order)
	}
	if want := []string{"relates", "relates-to-delete", "episodic-node-delete"}; !slices.Equal(order[:3], want) {
		t.Fatalf("dispatch order = %v, want the pinned prefix %v", order, want)
	}
	if !slices.Equal(order[3:], []string{"entity"}) {
		t.Fatalf("survivor rebuild saves = %v, want exactly one rebuild save (node-b); the zero-episode survivor must not be saved (order %v)", order[3:], order)
	}
	for _, banned := range []string{"edge-delete", "episode-delete"} {
		if slices.Contains(order, banned) {
			t.Fatalf("the scoped path must never dispatch the legacy broad statements, got %v", order)
		}
	}

	savedShared, ok := helperStoredEdge(env.store, "edge-shared")
	if !ok {
		t.Fatal("the shared edge must survive the removal")
	}
	if !slices.Equal(savedShared.Episodes, []string{"ep-other"}) {
		t.Fatalf("shared edge episodes = %v, want [ep-other]", savedShared.Episodes)
	}
	if savedShared.FactEmbedding == nil {
		t.Fatal("the shared edge must regain its fact embedding before the save")
	}
	if savedShared.InvalidAt != nil {
		t.Fatalf("the remove path never sets invalid_at, got %v", savedShared.InvalidAt)
	}
	if savedShared.Name != shared.Name || savedShared.Fact != shared.Fact ||
		savedShared.SourceNodeUUID != shared.SourceNodeUUID || savedShared.TargetNodeUUID != shared.TargetNodeUUID ||
		!savedShared.ValidAt.Equal(*shared.ValidAt) {
		t.Fatalf("the support update must preserve the edge's provenance and temporal fields, got %+v", savedShared)
	}

	if _, ok := helperStoredEdge(env.store, "edge-orphan"); ok {
		t.Fatal("the emptied edge must be hard-deleted from the graph")
	}
	foreign, ok := helperStoredEdge(env.store, "edge-foreign")
	if !ok || !slices.Equal(foreign.Episodes, []string{"ep-other"}) {
		t.Fatalf("the non-attributing edge must stay untouched, got ok=%v episodes=%v", ok, foreign.Episodes)
	}
	stale, ok := helperStoredEdge(env.store, "edge-stale")
	if !ok || len(stale.Episodes) != 0 {
		t.Fatalf("the attribution-free stale edge must stay untouched, got ok=%v episodes=%v", ok, stale.Episodes)
	}
	if helperStoredEpisode(env.store, "ep-removed") {
		t.Fatal("the removed episode must be gone")
	}

	// node-a loses its only mentioner but survives on the retained shared
	// edge; its prior summary is kept byte for byte with no generation call
	// (the only model call serves node-b).
	nodeA, ok := helperStoredNode(env.store, "node-a")
	if !ok {
		t.Fatal("the zero-mentioner node survives on its retained incident fact edge")
	}
	if nodeA.Summary != "summary of node-a" {
		t.Fatalf("the zero-remaining-episode survivor's summary must keep the prior summary byte for byte, got %q", nodeA.Summary)
	}
	if nodeA.NameEmbedding != nil {
		t.Fatal("the zero-episode survivor must not be saved; a regeneration would set a vector")
	}
	// The stored row is exactly the seeded row: no save occurred, so nothing
	// was rewritten, including the summary and the (absent) prior embedding.
	wantNodeA := models.EntityNode{
		UUID:      "node-a",
		GroupID:   testGroupID,
		Name:      "node-a",
		Summary:   "summary of node-a",
		CreatedAt: helperTimeBase,
	}
	if !reflect.DeepEqual(nodeA, wantNodeA) {
		t.Fatalf("stored row = %+v, want the seeded row untouched", nodeA)
	}
	nodeB, ok := helperStoredNode(env.store, "node-b")
	if !ok || nodeB.Summary != "rebuilt summary of node-b" {
		t.Fatalf("survivor summary = %q ok=%v, want the rebuilt summary", nodeB.Summary, ok)
	}
	generationCalls := 0
	for _, call := range env.llm.callList() {
		if call.Schema == "SummarizedEntities" {
			generationCalls++
		}
	}
	if generationCalls != 1 {
		t.Fatalf("summary generation calls = %d, want 1 (the zero-remaining survivor generates nothing)", generationCalls)
	}
}

// TestScopedRemovalEntityRetention pins the retention rule case by case: a
// distinct second-episode mentioner survives, duplicate MENTIONS links from
// the removed episode alone do not keep a node alive, retained incident fact
// edges (including self-loops) retain a zero-mentioner node whose prior
// summary is kept and reported stale, and a node whose only incident edges
// are the ones this removal deletes dies with the episode.
func TestScopedRemovalEntityRetention(t *testing.T) {
	t.Parallel()

	t.Run("distinct second mentioner survives", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		store := env.store
		helperSeedEpisode(store, "ep-removed", helperTimeBase)
		helperSeedEpisode(store, "ep-other", helperTimeBase.Add(time.Hour))
		helperSeedNode(store, "node-a", "node-a", "summary of node-a")
		helperSeedMention(store, "ep-removed", "node-a")
		helperSeedMention(store, "ep-other", "node-a")
		env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-a","summary":"rebuilt summary of node-a"}]}`

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.EntitiesDeleted != 0 {
			t.Fatalf("a node with a remaining mentioner survives, got %+v", res)
		}
		survivor, ok := helperStoredNode(store, "node-a")
		if !ok || survivor.Summary != "rebuilt summary of node-a" {
			t.Fatalf("survivor = %q ok=%v, want the rebuilt summary over the remaining episode", survivor.Summary, ok)
		}
		if want := []string{"episodic-node-delete", "entity"}; !slices.Equal(store.writeOrder(), want) {
			t.Fatalf("write order = %v, want %v", store.writeOrder(), want)
		}
	})

	t.Run("duplicate mentions from the removed episode alone die", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		store := env.store
		helperSeedEpisode(store, "ep-removed", helperTimeBase)
		helperSeedNode(store, "node-solo", "node-solo", "summary of node-solo")
		helperSeedMention(store, "ep-removed", "node-solo")
		helperSeedMention(store, "ep-removed", "node-solo")

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		// Retention counts distinct mentioning episodes, not MENTIONS edge
		// rows: both duplicate links come from the removed episode, so the
		// node has no remaining mentioner and dies with it.
		if res.EntitiesDeleted != 1 {
			t.Fatalf("the duplicate-mention node must die, got %+v", res)
		}
		if _, ok := helperStoredNode(store, "node-solo"); ok {
			t.Fatal("the duplicate-mention node must be deleted")
		}
		if want := []string{"node-delete", "episodic-node-delete"}; !slices.Equal(store.writeOrder(), want) {
			t.Fatalf("write order = %v, want %v", store.writeOrder(), want)
		}
	})

	t.Run("retained incident edge retains a zero mentioner with its prior summary kept", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		store := env.store
		helperSeedEpisode(store, "ep-removed", helperTimeBase)
		helperSeedNode(store, "node-a", "node-a", "summary of node-a")
		helperSeedNode(store, "node-b", "node-b", "summary of node-b")
		helperSeedMention(store, "ep-removed", "node-a")
		at := helperTimeBase.Add(3 * time.Hour)
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-direct", GroupID: testGroupID,
			SourceNodeUUID: "node-a", TargetNodeUUID: "node-b",
			Name: "DIRECT", Fact: "a direct triplet fact",
			Episodes: []string{"ep-external"}, ValidAt: &at,
		})
		env.llm.fail = func(llmCall, int) error {
			return errors.New("a zero-remaining-episode survivor generates no summary")
		}

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.EntitiesDeleted != 0 {
			t.Fatalf("the incident-supported node survives, got %+v", res)
		}
		if res.SummaryRefresh != SummaryRefreshStaleKept {
			t.Fatalf("the zero-remaining survivor keeps its prior summary and reports stale-kept, got %q", res.SummaryRefresh)
		}
		survivor, ok := helperStoredNode(store, "node-a")
		if !ok {
			t.Fatal("the zero-mentioner node survives on its retained incident fact edge")
		}
		if survivor.Summary != "summary of node-a" {
			t.Fatalf("the prior summary must persist byte for byte, got %q", survivor.Summary)
		}
		if survivor.NameEmbedding != nil {
			t.Fatal("no node save may run for a zero-episode survivor")
		}
		if slices.Contains(store.writeOrder(), "node-delete") {
			t.Fatalf("no node delete may dispatch, got %v", store.writeOrder())
		}
		if want := []string{"episodic-node-delete"}; !slices.Equal(store.writeOrder(), want) {
			t.Fatalf("write order = %v, want %v: the episode detach is the only write this removal dispatches", store.writeOrder(), want)
		}
		if calls := env.llm.callList(); len(calls) != 0 {
			t.Fatalf("summarization calls = %d, want 0 for a zero-episode survivor", len(calls))
		}
	})

	t.Run("only incident edges are the removed ones dies", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		store := env.store
		helperSeedEpisode(store, "ep-removed", helperTimeBase, "edge-doomed")
		helperSeedNode(store, "node-a", "node-a", "summary of node-a")
		helperSeedNode(store, "node-b", "node-b", "summary of node-b")
		helperSeedMention(store, "ep-removed", "node-a")
		helperSeedMention(store, "ep-removed", "node-b")
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-doomed", GroupID: testGroupID,
			SourceNodeUUID: "node-a", TargetNodeUUID: "node-b",
			Name: "DOOMED", Fact: "this fact dies with the episode",
			Episodes: []string{"ep-removed"},
		})

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.EntitiesDeleted != 2 || res.FactsDeleted != 1 {
			t.Fatalf("counts = %+v, want both endpoints deleted with the emptied fact", res)
		}
		if _, ok := helperStoredNode(store, "node-a"); ok {
			t.Fatal("the node whose only incident edge is the deleted fact dies")
		}
		if _, ok := helperStoredNode(store, "node-b"); ok {
			t.Fatal("the second endpoint of the deleted fact dies with it")
		}
		// Full pinned order with every destructive leg present.
		if want := []string{"relates-to-delete", "node-delete", "episodic-node-delete"}; !slices.Equal(store.writeOrder(), want) {
			t.Fatalf("write order = %v, want %v", store.writeOrder(), want)
		}
	})

	t.Run("unmentioned entity never considered", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		store := env.store
		helperSeedEpisode(store, "ep-removed", helperTimeBase)
		helperSeedEpisode(store, "ep-other", helperTimeBase.Add(time.Hour))
		helperSeedNode(store, "node-a", "node-a", "summary of node-a")
		helperSeedNode(store, "node-lonely", "node-lonely", "lonely summary")
		helperSeedMention(store, "ep-removed", "node-a")
		helperSeedMention(store, "ep-other", "node-a")
		env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-a","summary":"rebuilt summary of node-a"}]}`

		_, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		lonely, ok := helperStoredNode(store, "node-lonely")
		if !ok || lonely.Summary != "lonely summary" {
			t.Fatalf("an unmentioned entity is never a candidate, got ok=%v summary=%q", ok, lonely.Summary)
		}
		entitySaves := 0
		for _, entry := range store.writeOrder() {
			if entry == "entity" {
				entitySaves++
			}
		}
		if entitySaves != 1 {
			t.Fatalf("only the mentioned survivor is rebuilt, entity saves = %d (order %v)", entitySaves, store.writeOrder())
		}
		survivor, ok := helperStoredNode(store, "node-a")
		if !ok || survivor.Summary != "rebuilt summary of node-a" {
			t.Fatalf("the mentioned survivor must be rebuilt and saved, got %q ok=%v", survivor.Summary, ok)
		}
	})

	t.Run("self loop incident edge retains a zero mentioner", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		store := env.store
		helperSeedEpisode(store, "ep-removed", helperTimeBase)
		helperSeedNode(store, "node-obo", "node-obo", "summary of node-obo")
		helperSeedMention(store, "ep-removed", "node-obo")
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-self", GroupID: testGroupID,
			SourceNodeUUID: "node-obo", TargetNodeUUID: "node-obo",
			Name: "SELF", Fact: "node-obo relates to itself",
			Episodes: []string{"ep-external"},
		})

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.EntitiesDeleted != 0 {
			t.Fatalf("a self-loop incident edge is retained support, got %+v", res)
		}
		if _, ok := helperStoredNode(store, "node-obo"); !ok {
			t.Fatal("the self-loop-supported node must survive")
		}
	})
}

// TestScopedRemovalSummaryWarningMatrix pins the summary-refresh outcomes:
// every rebuild failure after acknowledged cleanup yields a nil error, the
// full acknowledged counts, and an incomplete-or-unknown refresh; no
// survivors at all completes without any rebuild.
func TestScopedRemovalSummaryWarningMatrix(t *testing.T) {
	t.Parallel()
	// seedSurvivor builds the minimal one-survivor fixture: node-a is also
	// mentioned by ep-other, so it survives with remaining support and no
	// fact edges exist (the cleanup legs have nothing to do).
	seedSurvivor := func(env *scriptedEnv) {
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helperSeedEpisode(env.store, "ep-other", helperTimeBase.Add(time.Hour))
		helperSeedNode(env.store, "node-a", "node-a", "summary of node-a")
		helperSeedMention(env.store, "ep-removed", "node-a")
		helperSeedMention(env.store, "ep-other", "node-a")
		env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-a","summary":"rebuilt summary of node-a"}]}`
	}

	t.Run("generation failure", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		seedSurvivor(env)
		env.llm.fail = func(call llmCall, _ int) error {
			if call.Schema == "SummarizedEntities" {
				return grapherr.QueryError("scripted-llm", errors.New("summary generation failed"))
			}
			return nil
		}

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		requireScopedFullCounts(t, res)
		if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
			t.Fatalf("summary refresh = %q, want incomplete-or-unknown", res.SummaryRefresh)
		}
		kept, ok := helperStoredNode(env.store, "node-a")
		if !ok || kept.Summary != "summary of node-a" {
			t.Fatalf("a failed rebuild never writes a partial summary, got %q ok=%v", kept.Summary, ok)
		}
		if got := ClassifyScopedRemoval(res, nil); got != OutcomeCompletedWithWarning {
			t.Fatalf("a summary warning classifies as completed-with-warning, got %q", got)
		}
	})

	t.Run("embedding failure", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		seedSurvivor(env)
		if emb, ok := env.emb.(*fakeEmbedder); ok {
			emb.fail = func([]string) error {
				return errors.New("scripted embedding failure")
			}
		}

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		requireScopedFullCounts(t, res)
		if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
			t.Fatalf("summary refresh = %q, want incomplete-or-unknown", res.SummaryRefresh)
		}
	})

	t.Run("summary save failure", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		seedSurvivor(env)
		installRemovalRepos(env, nil, nil, failingEntitySaves{
			nodeRepoAdapter: nodeRepoAdapter{env.store},
			rejectErr:       grapherr.NewTransportError("scripted-entity-save", errors.New("connection reset")),
		})

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		requireScopedFullCounts(t, res)
		if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
			t.Fatalf("summary refresh = %q, want incomplete-or-unknown", res.SummaryRefresh)
		}
		if slices.Contains(env.store.writeOrder(), "entity") {
			t.Fatalf("a rejected save records nothing, got %v", env.store.writeOrder())
		}
	})

	t.Run("summary save lost acknowledgement", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		seedSurvivor(env)
		installRemovalRepos(env, nil, nil, failingEntitySaves{
			nodeRepoAdapter: nodeRepoAdapter{env.store},
			lostAckErr:      grapherr.NewTransportError("scripted-entity-save", errors.New("connection reset")),
		})

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		requireScopedFullCounts(t, res)
		if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
			t.Fatalf("summary refresh = %q, want incomplete-or-unknown", res.SummaryRefresh)
		}
		// The write landed before the acknowledgement was lost, so the store
		// carries the rebuilt summary even though the leg reports failure.
		saved, ok := helperStoredNode(env.store, "node-a")
		if !ok || saved.Summary != "rebuilt summary of node-a" {
			t.Fatalf("the lost-ack save is still recorded in the store, got %q ok=%v", saved.Summary, ok)
		}
	})

	t.Run("cancellation between cleanup and summaries", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		seedSurvivor(env)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		res, err := env.g.RemoveEpisodeScoped(ctx, nil, "ep-removed")
		requireNoError(t, err)
		// The cleanup is confirmed, so cancellation hitting only the summary
		// leg stays a warning, never a partial-or-unknown error.
		requireScopedFullCounts(t, res)
		if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
			t.Fatalf("summary refresh = %q, want incomplete-or-unknown", res.SummaryRefresh)
		}
		if slices.Contains(env.store.writeOrder(), "entity") {
			t.Fatalf("a canceled fan-out rebuilds nothing, got %v", env.store.writeOrder())
		}
		if got := ClassifyScopedRemoval(res, nil); got != OutcomeCompletedWithWarning {
			t.Fatalf("a summary warning classifies as completed-with-warning, got %q", got)
		}
	})

	t.Run("no survivors completes without any rebuild", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helperSeedNode(env.store, "node-solo", "node-solo", "summary of node-solo")
		helperSeedMention(env.store, "ep-removed", "node-solo")
		env.llm.fail = func(llmCall, int) error {
			return errors.New("no model call may happen without survivors")
		}

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.EntitiesDeleted != 1 || res.SummaryRefresh != SummaryRefreshComplete {
			t.Fatalf("no survivors means a complete refresh with the orphan delete, got %+v", res)
		}
		if slices.Contains(env.store.writeOrder(), "entity") {
			t.Fatalf("no entity save may run without survivors, got %v", env.store.writeOrder())
		}
	})
}

// TestScopedRemovalBoundaryUnknownOutcomes pins the first-dispatch
// boundary: a failure at any dispatch site - including a lost
// acknowledgement and a cancellation that hits mid-cleanup - returns the
// typed unknown-outcome error carrying the op and the episode UUID, with a
// zero result and a classifiable wrapped error.
func TestScopedRemovalBoundaryUnknownOutcomes(t *testing.T) {
	t.Parallel()
	assertUnknown := func(t *testing.T, res ScopedEpisodeRemovalResult, err error, wantKind grapherr.Kind) {
		t.Helper()
		if err == nil {
			t.Fatal("a dispatch failure must surface as an error")
		}
		marker, ok := errors.AsType[*PartialOrUnknownError](err)
		if !ok {
			t.Fatalf("a failure at/after a dispatch must carry the unknown-outcome marker, got %v", err)
		}
		if marker.Op != opRemoveEpisodeScoped {
			t.Fatalf("marker op = %q, want %q", marker.Op, opRemoveEpisodeScoped)
		}
		if marker.TargetUUID != "ep-removed" {
			t.Fatalf("marker target = %q, want the removed episode UUID", marker.TargetUUID)
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != wantKind {
			t.Fatalf("the wrapped error must stay classifiable as %v through the unwrap chain, got %v", wantKind, err)
		}
		requireScopedZeroCounts(t, res)
		if got := ClassifyScopedRemoval(res, err); got != OutcomePartialOrUnknown {
			t.Fatalf("a dispatch failure classifies as partial-or-unknown, got %q", got)
		}
	}

	t.Run("update save lost acknowledgement", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalScenario(t)
		installRemovalRepos(env, nil, lostAckEdges{
			recordingStores: env.store,
			err:             grapherr.NewTransportError("scripted-edge-save", errors.New("connection reset")),
		}, nil)

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		assertUnknown(t, res, err, grapherr.KindTransport)
		if !slices.Contains(env.store.writeOrder(), "relates") {
			t.Fatalf("the lost-ack dispatch still recorded its write, got %v", env.store.writeOrder())
		}
	})

	t.Run("fact delete dispatch failure", func(t *testing.T) {
		t.Parallel()
		env, helpers := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase, "edge-doomed")
		helperSeedNode(env.store, "node-a", "node-a", "summary of node-a")
		helperSeedMention(env.store, "ep-removed", "node-a")
		helperSeedEdge(env.store, models.EntityEdge{
			UUID: "edge-doomed", GroupID: testGroupID,
			SourceNodeUUID: "node-a", TargetNodeUUID: "node-a",
			Name: "DOOMED", Fact: "this fact dies with the episode",
			Episodes: []string{"ep-removed"},
		})
		helpers.failRelatesToDelete = grapherr.NewTransportError("scripted-fact-delete", errors.New("connection reset"))

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		assertUnknown(t, res, err, grapherr.KindTransport)
		if !slices.Contains(env.store.writeOrder(), "relates-to-delete") {
			t.Fatalf("the delegate ran before the scripted failure, got %v", env.store.writeOrder())
		}
	})

	t.Run("node delete dispatch failure", func(t *testing.T) {
		t.Parallel()
		env, helpers := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helperSeedNode(env.store, "node-solo", "node-solo", "summary of node-solo")
		helperSeedMention(env.store, "ep-removed", "node-solo")
		helpers.failNodeDelete = grapherr.QueryError("scripted-node-delete", errors.New("server error"))

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		assertUnknown(t, res, err, grapherr.KindQuery)
		if !slices.Contains(env.store.writeOrder(), "node-delete") {
			t.Fatalf("the delegate ran before the scripted failure, got %v", env.store.writeOrder())
		}
	})

	t.Run("episode delete dispatch failure", func(t *testing.T) {
		t.Parallel()
		env, helpers := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helpers.failEpisodicDelete = grapherr.NewTransportError("scripted-episode-delete", errors.New("connection reset"))

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		assertUnknown(t, res, err, grapherr.KindTransport)
		if !slices.Contains(env.store.writeOrder(), "episodic-node-delete") {
			t.Fatalf("the delegate ran before the scripted failure, got %v", env.store.writeOrder())
		}
	})

	t.Run("mid cleanup context cancellation", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalScenario(t)
		ctx, cancel := context.WithCancel(t.Context())
		installRemovalRepos(env, nil, lostAckEdges{
			recordingStores: env.store,
			err:             grapherr.NewCancelledError("scripted-edge-save", context.Canceled),
			cancel:          cancel,
		}, nil)

		res, err := env.g.RemoveEpisodeScoped(ctx, nil, "ep-removed")
		assertUnknown(t, res, err, grapherr.KindCancelled)
		if !slices.Contains(env.store.writeOrder(), "relates") {
			t.Fatalf("the statement went out before the cancellation surfaced, got %v", env.store.writeOrder())
		}
	})
}

func TestScopedRemovalKnownNoMutationMarker(t *testing.T) {
	t.Parallel()

	t.Run("first update refusal remains unchanged", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalScenario(t)
		refusal := &markedRefusal{err: grapherr.NewValidationError(opRemoveEpisodeScoped, "storage rejected the batch before dispatch")}
		installRemovalRepos(env, nil, refusingEdgeSave{recordingStores: env.store, err: refusal}, nil)

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		if res.EpisodeDeleted != 0 || res.FactsDeleted != 0 || res.FactsUpdated != 0 || res.EntitiesDeleted != 0 {
			t.Fatalf("a predispatch refusal must carry no counts, got %+v", res)
		}
		if err != refusal {
			t.Fatalf("the marked storage refusal must be returned unchanged, got %T: %v", err, err)
		}
		if _, partial := errors.AsType[*PartialOrUnknownError](err); partial {
			t.Fatalf("a marked first-call refusal is not an unknown outcome: %v", err)
		}
		if got := ClassifyScopedRemoval(res, err); got != OutcomePredispatchFailed {
			t.Fatalf("a marked first-call refusal classifies as predispatch-failed, got %q", got)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("the refused first batch must dispatch no semantic writes, got %v", order)
		}
	})

	t.Run("ordinary first update error remains unknown", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalScenario(t)
		failure := grapherr.NewValidationError(opRemoveEpisodeScoped, "storage rejected the batch")
		installRemovalRepos(env, nil, refusingEdgeSave{recordingStores: env.store, err: failure}, nil)

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		marker, ok := errors.AsType[*PartialOrUnknownError](err)
		if !ok || marker.Op != opRemoveEpisodeScoped || marker.TargetUUID != "ep-removed" {
			t.Fatalf("an unmarked first-call failure remains unknown, got %T: %v", err, err)
		}
		if !errors.Is(err, failure) {
			t.Fatalf("the unknown-outcome marker must preserve the storage error, got %v", err)
		}
		requireScopedZeroCounts(t, res)
		if got := ClassifyScopedRemoval(res, err); got != OutcomePartialOrUnknown {
			t.Fatalf("an unmarked first-call failure classifies as partial-or-unknown, got %q", got)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("the scripted storage failure dispatched no semantic writes, got %v", order)
		}
	})

	t.Run("later refusal stays unknown after successful update", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalScenario(t)
		refusal := &markedRefusal{err: grapherr.NewValidationError(opRemoveEpisodeScoped, "storage rejected the delete before dispatch")}
		env.wrapOps(func(bundle scopedStorage) scopedStorage {
			bundle.deletion = refusingRemovalDeletion{pipelineDeletion: bundle.deletion, err: refusal}
			return bundle
		})

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		marker, ok := errors.AsType[*PartialOrUnknownError](err)
		if !ok || marker.Op != opRemoveEpisodeScoped || marker.TargetUUID != "ep-removed" {
			t.Fatalf("a later marked refusal remains unknown after an earlier write, got %T: %v", err, err)
		}
		if !errors.Is(err, refusal) {
			t.Fatalf("the unknown-outcome marker must preserve the later refusal, got %v", err)
		}
		requireScopedZeroCounts(t, res)
		if !slices.Contains(env.store.writeOrder(), "relates") {
			t.Fatalf("the shared-edge update must be acknowledged before the refusal, got %v", env.store.writeOrder())
		}
		if got := ClassifyScopedRemoval(res, err); got != OutcomePartialOrUnknown {
			t.Fatalf("a later refusal classifies as partial-or-unknown, got %q", got)
		}
	})
}

// TestScopedRemovalClassification pins the four-way outcome mapping of the
// classifier over the result and error shapes the removal produces.
func TestScopedRemovalClassification(t *testing.T) {
	t.Parallel()
	var crossed dispatchBoundary
	crossed.Cross()
	unknown := crossed.wrapFailure(opRemoveEpisodeScoped, "ep-1",
		grapherr.NewTransportError("scripted", errors.New("connection reset")))
	tests := []struct {
		name string
		res  ScopedEpisodeRemovalResult
		err  error
		want MutationOutcome
	}{
		{
			name: "complete result is completed",
			res:  ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: SummaryRefreshComplete},
			want: OutcomeCompleted,
		},
		{
			name: "zero miss result is completed",
			res:  ScopedEpisodeRemovalResult{SummaryRefresh: SummaryRefreshComplete},
			want: OutcomeCompleted,
		},
		{
			name: "incomplete summaries warn",
			res:  ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: SummaryRefreshIncompleteOrUnknown},
			want: OutcomeCompletedWithWarning,
		},
		{
			name: "stale-kept warns",
			res:  ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: SummaryRefreshStaleKept},
			want: OutcomeCompletedWithWarning,
		},
		{
			name: "stale-and-incomplete warns",
			res:  ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: SummaryRefreshStaleAndIncomplete},
			want: OutcomeCompletedWithWarning,
		},
		{
			name: "unrecognized state warns conservatively",
			res:  ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: SummaryRefreshState("partially-refreshed")},
			want: OutcomeCompletedWithWarning,
		},
		{
			name: "unknown outcome marker is partial or unknown",
			res:  ScopedEpisodeRemovalResult{},
			err:  unknown,
			want: OutcomePartialOrUnknown,
		},
		{
			name: "plain error is predispatch failed",
			res:  ScopedEpisodeRemovalResult{},
			err:  grapherr.NewValidationError(opRemoveEpisodeScoped, "scripted"),
			want: OutcomePredispatchFailed,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := ClassifyScopedRemoval(tc.res, tc.err); got != tc.want {
				t.Fatalf("outcome = %q, want %q", got, tc.want)
			}
		})
	}
}

// TestScopedRemovalKindCollisionSafe pins that a UUID naming an Entity or
// Community node, but no episode, is a miss: both records survive and no
// destructive statement is dispatched.
func TestScopedRemovalKindCollisionSafe(t *testing.T) {
	t.Parallel()

	t.Run("entity node sharing the uuid is not an episode", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedNode(env.store, "ep-collide", "Not An Episode", "entity summary")

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-collide")
		requireNoError(t, err)
		requireScopedZeroCompleted(t, res)
		node, ok := helperStoredNode(env.store, "ep-collide")
		if !ok || node.Summary != "entity summary" {
			t.Fatalf("the colliding entity node must remain untouched, got ok=%v summary=%q", ok, node.Summary)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("a kind collision dispatches nothing, got %v", order)
		}
	})

	t.Run("community node sharing the uuid is not an episode", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		community := models.CommunityNode{
			UUID: "ep-collide", GroupID: testGroupID, Name: "community one",
			Summary: "community summary", CreatedAt: helperTimeBase,
		}
		env.commStores.communities = append(env.commStores.communities, community)
		before := communityState(t, env)

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-collide")
		requireNoError(t, err)
		requireScopedZeroCompleted(t, res)
		if after := communityState(t, env); before != after {
			t.Fatalf("the colliding community must remain byte-identical\nbefore: %s\nafter:  %s", before, after)
		}
		if ops := env.commQ.opLog(); len(ops) != 0 {
			t.Fatalf("a kind collision queries no communities, got %v", ops)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("a kind collision dispatches nothing, got %v", order)
		}
	})
}

// TestScopedRemovalNoForbiddenRepair pins that the scoped removal leaves
// every repair surface untouched: saga-chain edges and watermarks stay
// byte-identical (dangling where the removed episode was), communities are
// neither queried nor written.
func TestScopedRemovalNoForbiddenRepair(t *testing.T) {
	t.Parallel()
	env, _ := newScopedRemovalScenario(t)
	store := env.store
	helperSeedSaga(store, models.SagaNode{
		UUID: "saga-1", GroupID: testGroupID, Name: "the-saga",
		CreatedAt: helperTimeBase, FirstEpisodeUUID: "ep-removed", LastEpisodeUUID: "ep-removed",
	})
	helperSeedNextEdge(store, "next-removed", "ep-removed", "ep-other")
	helperSeedNextEdge(store, "next-other", "ep-other", "ep-removed")
	helperSeedHasEpisodeEdge(store, "saga-1", "ep-removed")
	env.commStores.communities = append(env.commStores.communities, models.CommunityNode{
		UUID: "community-1", GroupID: testGroupID, Name: "community one",
		Summary: "community summary", CreatedAt: helperTimeBase,
	})
	env.commStores.memberships = append(env.commStores.memberships, models.CommunityMembershipEdge{
		UUID: "membership-1", GroupID: testGroupID,
		SourceNodeUUID: "community-1", TargetNodeUUID: "node-a", CreatedAt: helperTimeBase,
	})
	beforeChains := chainState(t, store)
	beforeCommunities := communityState(t, env)

	res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
	requireNoError(t, err)
	if res.EpisodeDeleted != 1 {
		t.Fatalf("the removal itself completes, got %+v", res)
	}

	if after := chainState(t, store); beforeChains != after {
		t.Fatalf("saga chains and watermarks must stay byte-identical\nbefore: %s\nafter:  %s", beforeChains, after)
	}
	if after := communityState(t, env); beforeCommunities != after {
		t.Fatalf("communities must stay byte-identical\nbefore: %s\nafter:  %s", beforeCommunities, after)
	}
	if ops := env.commQ.opLog(); len(ops) != 0 {
		t.Fatalf("the scoped path queries no communities, got %v", ops)
	}
	order := store.writeOrder()
	for _, banned := range []string{"saga", "next-episode", "has-episode"} {
		if slices.Contains(order, banned) {
			t.Fatalf("the scoped path never repairs saga chains, got %v", order)
		}
	}
}

// TestAggregateSummaryRefresh pins the fold of per-survivor summary
// outcomes into the durable state: every condition a survivor reports
// survives the fold, and a fan-out that stopped submitting still forces an
// incomplete condition even when every written slot looks complete.
func TestAggregateSummaryRefresh(t *testing.T) {
	t.Parallel()
	fanErr := errors.New("fan-out stopped")
	tests := []struct {
		name     string
		outcomes []summaryOutcome
		fanErr   error
		want     SummaryRefreshState
	}{
		{
			name: "no survivors",
			want: SummaryRefreshComplete,
		},
		{
			name:   "no survivors with a stopped fan-out",
			fanErr: fanErr,
			want:   SummaryRefreshComplete,
		},
		{
			name:     "all rebuilt",
			outcomes: []summaryOutcome{summaryOutcomeComplete, summaryOutcomeComplete},
			want:     SummaryRefreshComplete,
		},
		{
			name:     "one kept prior",
			outcomes: []summaryOutcome{summaryOutcomeKeptPrior},
			want:     SummaryRefreshStaleKept,
		},
		{
			name:     "rebuilt plus kept prior",
			outcomes: []summaryOutcome{summaryOutcomeComplete, summaryOutcomeKeptPrior},
			want:     SummaryRefreshStaleKept,
		},
		{
			name:     "one failed",
			outcomes: []summaryOutcome{summaryOutcomeIncomplete},
			want:     SummaryRefreshIncompleteOrUnknown,
		},
		{
			name:     "rebuilt plus failed",
			outcomes: []summaryOutcome{summaryOutcomeComplete, summaryOutcomeIncomplete},
			want:     SummaryRefreshIncompleteOrUnknown,
		},
		{
			name:     "kept prior plus failed",
			outcomes: []summaryOutcome{summaryOutcomeKeptPrior, summaryOutcomeIncomplete},
			want:     SummaryRefreshStaleAndIncomplete,
		},
		{
			name:     "rebuilt plus kept prior plus failed",
			outcomes: []summaryOutcome{summaryOutcomeComplete, summaryOutcomeKeptPrior, summaryOutcomeIncomplete},
			want:     SummaryRefreshStaleAndIncomplete,
		},
		{
			name:     "stopped fan-out with every written slot complete",
			outcomes: []summaryOutcome{summaryOutcomeComplete, summaryOutcomeComplete},
			fanErr:   fanErr,
			want:     SummaryRefreshIncompleteOrUnknown,
		},
		{
			name:     "stopped fan-out with a kept prior survivor",
			outcomes: []summaryOutcome{summaryOutcomeKeptPrior},
			fanErr:   fanErr,
			want:     SummaryRefreshStaleAndIncomplete,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := aggregateSummaryRefresh(tc.outcomes, tc.fanErr); got != tc.want {
				t.Fatalf("aggregateSummaryRefresh(%v, %v) = %q, want %q", tc.outcomes, tc.fanErr, got, tc.want)
			}
		})
	}
}

// seedRetainedZeroEpisodeNode seeds a node no remaining episode mentions but
// a retained incident fact edge keeps alive.
func seedRetainedZeroEpisodeNode(env *scriptedEnv, uuid, summary string) {
	helperSeedNode(env.store, uuid, uuid, summary)
	helperSeedMention(env.store, "ep-removed", uuid)
	helperSeedEdge(env.store, models.EntityEdge{
		UUID:           fmt.Sprintf("edge-keep-%s", uuid),
		GroupID:        testGroupID,
		SourceNodeUUID: uuid,
		TargetNodeUUID: uuid,
		Name:           "KEEPS",
		Fact:           fmt.Sprintf("%s is kept by a fact outside the removed episode", uuid),
		Episodes:       []string{"ep-external"},
	})
}

// seedRebuiltSurvivor seeds a node with one remaining mentioning episode.
func seedRebuiltSurvivor(env *scriptedEnv, uuid string) {
	helperSeedNode(env.store, uuid, uuid, fmt.Sprintf("prior summary of %s", uuid))
	helperSeedMention(env.store, "ep-removed", uuid)
	helperSeedMention(env.store, "ep-other", uuid)
}

// summaryCalls counts scripted summarization calls.
func summaryCalls(env *scriptedEnv) int {
	calls := 0
	for _, call := range env.llm.callList() {
		if call.Schema == "SummarizedEntities" {
			calls++
		}
	}
	return calls
}

// entitySaveCount counts recorded node saves.
func entitySaveCount(env *scriptedEnv) int {
	writes := 0
	for _, entry := range env.store.writeOrder() {
		if entry == "entity" {
			writes++
		}
	}
	return writes
}

// TestScopedRemovalSummaryRetentionOutcomes pins the removal's aggregate
// summary-refresh states end to end: a zero-episode survivor keeps or lacks
// a prior summary, a survivor with remaining episodes rebuilds, and mixed
// survivors fold into the combined states without extra writes.
func TestScopedRemovalSummaryRetentionOutcomes(t *testing.T) {
	t.Parallel()

	t.Run("zero-episode survivor keeps a non-empty prior summary", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		seedRetainedZeroEpisodeNode(env, "node-kept", "prior summary of node-kept")
		seeded, ok := helperStoredNode(env.store, "node-kept")
		if !ok {
			t.Fatal("the seeded node must be readable")
		}
		seeded.NameEmbedding = []float32{0.25, 0.5, 0.75, 1}
		env.store.mu.Lock()
		env.store.entities["node-kept"] = seeded
		env.store.mu.Unlock()

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.SummaryRefresh != SummaryRefreshStaleKept {
			t.Fatalf("summary refresh = %q, want %q", res.SummaryRefresh, SummaryRefreshStaleKept)
		}
		kept, ok := helperStoredNode(env.store, "node-kept")
		if !ok {
			t.Fatal("the incident-supported node must survive")
		}
		if kept.Summary != "prior summary of node-kept" {
			t.Fatalf("summary = %q, want the prior summary byte for byte", kept.Summary)
		}
		if !slices.Equal(kept.NameEmbedding, seeded.NameEmbedding) {
			t.Fatalf("name embedding = %v, want the prior vector untouched", kept.NameEmbedding)
		}
		if slices.Contains(env.store.writeOrder(), "entity") {
			t.Fatalf("the zero-episode survivor must not be saved, got %v", env.store.writeOrder())
		}
		if got := summaryCalls(env); got != 0 {
			t.Fatalf("summarization calls = %d, want 0", got)
		}
	})

	t.Run("zero-episode survivor with an empty prior summary reports complete", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		seedRetainedZeroEpisodeNode(env, "node-empty", "")

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.SummaryRefresh != SummaryRefreshComplete {
			t.Fatalf("summary refresh = %q, want %q: nothing was ever summarized for this node", res.SummaryRefresh, SummaryRefreshComplete)
		}
		kept, ok := helperStoredNode(env.store, "node-empty")
		if !ok {
			t.Fatal("the incident-supported node must survive")
		}
		if kept.Summary != "" {
			t.Fatalf("summary = %q, want the empty prior summary kept", kept.Summary)
		}
		if kept.NameEmbedding != nil {
			t.Fatalf("the zero-episode survivor must not be saved, got embedding %v", kept.NameEmbedding)
		}
		if slices.Contains(env.store.writeOrder(), "entity") {
			t.Fatalf("nothing was rebuilt, so nothing may be saved, got %v", env.store.writeOrder())
		}
		if got := summaryCalls(env); got != 0 {
			t.Fatalf("summarization calls = %d, want 0", got)
		}
	})

	t.Run("survivor with remaining episodes rebuilds and reports complete", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helperSeedEpisode(env.store, "ep-other", helperTimeBase.Add(time.Hour))
		seedRebuiltSurvivor(env, "node-rebuilt")
		env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-rebuilt","summary":"rebuilt summary of node-rebuilt"}]}`

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.SummaryRefresh != SummaryRefreshComplete {
			t.Fatalf("summary refresh = %q, want %q", res.SummaryRefresh, SummaryRefreshComplete)
		}
		rebuilt, ok := helperStoredNode(env.store, "node-rebuilt")
		if !ok || rebuilt.Summary != "rebuilt summary of node-rebuilt" {
			t.Fatalf("stored summary = %q ok=%v, want the scripted rebuild", rebuilt.Summary, ok)
		}
		if got := summaryCalls(env); got != 1 {
			t.Fatalf("summarization calls = %d, want 1", got)
		}
		if got := entitySaveCount(env); got != 1 {
			t.Fatalf("node saves = %d, want exactly one (order %v)", got, env.store.writeOrder())
		}
	})

	t.Run("rebuilt plus stale reports stale-kept", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helperSeedEpisode(env.store, "ep-other", helperTimeBase.Add(time.Hour))
		seedRebuiltSurvivor(env, "node-rebuilt")
		seedRetainedZeroEpisodeNode(env, "node-kept", "prior summary of node-kept")
		env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-rebuilt","summary":"rebuilt summary of node-rebuilt"}]}`

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.SummaryRefresh != SummaryRefreshStaleKept {
			t.Fatalf("summary refresh = %q, want %q", res.SummaryRefresh, SummaryRefreshStaleKept)
		}
		rebuilt, ok := helperStoredNode(env.store, "node-rebuilt")
		if !ok || rebuilt.Summary != "rebuilt summary of node-rebuilt" {
			t.Fatalf("rebuilt summary = %q ok=%v, want the scripted rebuild", rebuilt.Summary, ok)
		}
		kept, ok := helperStoredNode(env.store, "node-kept")
		if !ok || kept.Summary != "prior summary of node-kept" {
			t.Fatalf("stale summary = %q ok=%v, want the prior summary byte for byte", kept.Summary, ok)
		}
		if got := entitySaveCount(env); got != 1 {
			t.Fatalf("node saves = %d, want exactly one (order %v)", got, env.store.writeOrder())
		}
	})

	t.Run("failed plus stale reports stale-and-incomplete", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helperSeedEpisode(env.store, "ep-other", helperTimeBase.Add(time.Hour))
		seedRebuiltSurvivor(env, "node-rebuilt")
		seedRetainedZeroEpisodeNode(env, "node-kept", "prior summary of node-kept")
		env.llm.fail = func(call llmCall, _ int) error {
			if call.Schema == "SummarizedEntities" && strings.Contains(call.User, "node-rebuilt") {
				return grapherr.QueryError("scripted-llm", errors.New("summary generation failed"))
			}
			return nil
		}

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.SummaryRefresh != SummaryRefreshStaleAndIncomplete {
			t.Fatalf("summary refresh = %q, want %q", res.SummaryRefresh, SummaryRefreshStaleAndIncomplete)
		}
		rebuilt, ok := helperStoredNode(env.store, "node-rebuilt")
		if !ok || rebuilt.Summary != "prior summary of node-rebuilt" {
			t.Fatalf("failed rebuild summary = %q ok=%v, want the prior summary preserved", rebuilt.Summary, ok)
		}
		kept, ok := helperStoredNode(env.store, "node-kept")
		if !ok || kept.Summary != "prior summary of node-kept" {
			t.Fatalf("stale summary = %q ok=%v, want the prior summary byte for byte", kept.Summary, ok)
		}
		if slices.Contains(env.store.writeOrder(), "entity") {
			t.Fatalf("the failed rebuild saves nothing, got %v", env.store.writeOrder())
		}
	})

	t.Run("no survivors reports complete", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.SummaryRefresh != SummaryRefreshComplete {
			t.Fatalf("summary refresh = %q, want %q: there is no summary leg", res.SummaryRefresh, SummaryRefreshComplete)
		}
		if got := summaryCalls(env); got != 0 {
			t.Fatalf("summarization calls = %d, want 0", got)
		}
		if slices.Contains(env.store.writeOrder(), "entity") {
			t.Fatalf("no survivors means no rebuild saves, got %v", env.store.writeOrder())
		}
	})
}

// TestScopedRemovalFanoutCancellationNotComplete proves the cancellation path
// reports incomplete and never complete. The non-nil fan-out error alone
// forces the incomplete condition, so this test cannot isolate the
// per-survivor execution-status rule; TestAggregateSummaryRefresh covers that
// rule in isolation with a nil fanErr and an unexecuted slot.
func TestScopedRemovalFanoutCancellationNotComplete(t *testing.T) {
	t.Parallel()
	env, _ := newScopedRemovalEnv(t)
	helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
	seedRetainedZeroEpisodeNode(env, "node-empty", "")

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	res, err := env.g.RemoveEpisodeScoped(ctx, nil, "ep-removed")
	requireNoError(t, err)
	requireScopedFullCounts(t, res)
	if res.SummaryRefresh == SummaryRefreshComplete {
		t.Fatal("a survivor the fan-out never executed must never be reported complete, even with an empty prior summary")
	}
	if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
		t.Fatalf("summary refresh = %q, want %q (no stale survivor exists)", res.SummaryRefresh, SummaryRefreshIncompleteOrUnknown)
	}
	if slices.Contains(env.store.writeOrder(), "entity") {
		t.Fatalf("a canceled fan-out rebuilds nothing, got %v", env.store.writeOrder())
	}
}

// seedRemovalSurvivor seeds the removed episode, one survivor node with the
// given prior summary, and the given number of remaining mentioning
// episodes, each with a stored body.
func seedRemovalSurvivor(env *scriptedEnv, nodeUUID, prior string, episodes int) {
	helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
	helperSeedNode(env.store, nodeUUID, nodeUUID, prior)
	helperSeedMention(env.store, "ep-removed", nodeUUID)
	for i := range episodes {
		uuid := fmt.Sprintf("ep-%s-%02d", nodeUUID, i)
		helperSeedEpisode(env.store, uuid, helperTimeBase.Add(time.Duration(i+1)*time.Hour))
		helperSeedMention(env.store, uuid, nodeUUID)
	}
}

// TestScopedRemovalGuardedRebuildMatrix pins the summary-refresh states a
// removal reports for one survivor: an every-batch licensed skip splits by
// the prior summary, a skip does not stop a later batch from supplying the
// text, and a later failed batch leaves the summary stale without a save.
func TestScopedRemovalGuardedRebuildMatrix(t *testing.T) {
	t.Parallel()

	// Every batch skipped, twelve remaining episodes: two batches, both
	// licensed skips, no save and no embedding call.
	skipCases := []struct {
		name  string
		prior string
		want  SummaryRefreshState
	}{
		{name: "non-empty prior reports stale-kept", prior: "prior summary of node-a", want: SummaryRefreshStaleKept},
		{name: "empty prior reports complete", prior: "", want: SummaryRefreshComplete},
	}
	for _, tc := range skipCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env, _ := newScopedRemovalEnv(t)
			seedRemovalSurvivor(env, "node-a", tc.prior, 12)
			env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
			counting := &countingEmbedder{inner: env.emb}
			env.emb = counting
			env.rebuild(*env.baseConfig())

			res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
			requireNoError(t, err)
			requireScopedFullCounts(t, res)
			if res.SummaryRefresh != tc.want {
				t.Fatalf("summary refresh = %q, want %q", res.SummaryRefresh, tc.want)
			}
			if got := summaryCalls(env); got != 2 {
				t.Fatalf("summary calls = %d, want 2 licensed skips", got)
			}
			if counting.calls != 0 {
				t.Fatalf("a licensed skip must not embed, got %d calls", counting.calls)
			}
			if entitySaveCount(env) != 0 {
				t.Fatalf("a licensed skip must not save, order %v", env.store.writeOrder())
			}
			kept, ok := helperStoredNode(env.store, "node-a")
			if !ok || kept.Summary != tc.prior {
				t.Fatalf("stored summary = %q ok=%v, want the prior summary", kept.Summary, ok)
			}
			wantClass := OutcomeCompletedWithWarning
			if tc.want == SummaryRefreshComplete {
				wantClass = OutcomeCompleted
			}
			if got := ClassifyScopedRemoval(res, nil); got != wantClass {
				t.Fatalf("classification = %q, want %q", got, wantClass)
			}
		})
	}

	t.Run("first batch skipped and a later batch summarizes", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		seedRemovalSurvivor(env, "node-a", "prior summary of node-a", 12)
		responder := &summaryBatchResponder{name: "node-a", answer: func(call int) string {
			if call == 1 {
				return `{"summaries":[]}`
			}
			return `{"summaries":[{"name":"node-a","summary":"later batch text"}]}`
		}}
		env.llm.respond = responder.respond

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		if res.SummaryRefresh != SummaryRefreshComplete {
			t.Fatalf("summary refresh = %q, want complete", res.SummaryRefresh)
		}
		if got := responder.count(); got != 2 {
			t.Fatalf("summary calls = %d, want 2", got)
		}
		if got := entitySaveCount(env); got != 1 {
			t.Fatalf("node saves = %d, want exactly 1, order %v", got, env.store.writeOrder())
		}
		stored, ok := helperStoredNode(env.store, "node-a")
		if !ok || stored.Summary != "later batch text" {
			t.Fatalf("stored summary = %q ok=%v, want the later batch's text", stored.Summary, ok)
		}
	})

	t.Run("a later batch failure reports incomplete", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		seedRemovalSurvivor(env, "node-a", "prior summary of node-a", 12)
		responder := &summaryBatchResponder{name: "node-a", answer: func(call int) string {
			if call == 1 {
				return `{"summaries":[{"name":"node-a","summary":"first batch text"}]}`
			}
			return `{"summaries":[]}`
		}}
		env.llm.respond = responder.respond

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		requireScopedFullCounts(t, res)
		if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
			t.Fatalf("summary refresh = %q, want incomplete-or-unknown", res.SummaryRefresh)
		}
		if got := responder.count(); got != 2 {
			t.Fatalf("summary calls = %d, want 2: later batches must not run", got)
		}
		if entitySaveCount(env) != 0 {
			t.Fatalf("a failed rebuild must not save, order %v", env.store.writeOrder())
		}
		stored, ok := helperStoredNode(env.store, "node-a")
		if !ok || stored.Summary != "prior summary of node-a" {
			t.Fatalf("stored summary = %q ok=%v, want the prior summary", stored.Summary, ok)
		}
		if got := ClassifyScopedRemoval(res, nil); got != OutcomeCompletedWithWarning {
			t.Fatalf("an incomplete refresh classifies as completed-with-warning, got %q", got)
		}
	})
}

// TestScopedRemovalLegacyBlankBodies pins the stored-body preflight end to
// end: one blank body blocks the whole rebuild before any model call, and
// an all-blank remaining set reaches no summarizer and saves nothing.
func TestScopedRemovalLegacyBlankBodies(t *testing.T) {
	t.Parallel()

	t.Run("one blank body among non-empty bodies blocks the whole rebuild", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helperSeedNode(env.store, "node-a", "node-a", "prior summary of node-a")
		helperSeedMention(env.store, "ep-removed", "node-a")
		helperSeedEpisode(env.store, "ep-filled", helperTimeBase.Add(time.Hour))
		helperSeedMention(env.store, "ep-filled", "node-a")
		helperSeedEpisodeWithContent(env.store, "ep-blank", helperTimeBase.Add(2*time.Hour), "   ")
		helperSeedMention(env.store, "ep-blank", "node-a")
		env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-a","summary":"rebuilt summary of node-a"}]}`

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		requireScopedFullCounts(t, res)
		if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
			t.Fatalf("summary refresh = %q, want incomplete-or-unknown", res.SummaryRefresh)
		}
		if got := summaryCalls(env); got != 0 {
			t.Fatalf("a preflight failure must not call the summarizer, got %d calls", got)
		}
		if entitySaveCount(env) != 0 {
			t.Fatalf("a preflight failure must not save, order %v", env.store.writeOrder())
		}
		stored, ok := helperStoredNode(env.store, "node-a")
		if !ok || stored.Summary != "prior summary of node-a" {
			t.Fatalf("stored summary = %q ok=%v, want the prior summary", stored.Summary, ok)
		}
	})

	t.Run("every remaining body blank blocks the whole rebuild", func(t *testing.T) {
		t.Parallel()
		env, _ := newScopedRemovalEnv(t)
		helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
		helperSeedNode(env.store, "node-a", "node-a", "prior summary of node-a")
		helperSeedMention(env.store, "ep-removed", "node-a")
		helperSeedEpisodeWithContent(env.store, "ep-blank-1", helperTimeBase.Add(time.Hour), "")
		helperSeedMention(env.store, "ep-blank-1", "node-a")
		helperSeedEpisodeWithContent(env.store, "ep-blank-2", helperTimeBase.Add(2*time.Hour), " ")
		helperSeedMention(env.store, "ep-blank-2", "node-a")

		res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
		requireNoError(t, err)
		requireScopedFullCounts(t, res)
		if res.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
			t.Fatalf("summary refresh = %q, want incomplete-or-unknown", res.SummaryRefresh)
		}
		if got := summaryCalls(env); got != 0 {
			t.Fatalf("blank bodies must not reach the summarizer, got %d calls", got)
		}
		if entitySaveCount(env) != 0 {
			t.Fatalf("blank bodies must not produce a save, order %v", env.store.writeOrder())
		}
		if got := ClassifyScopedRemoval(res, nil); got != OutcomeCompletedWithWarning {
			t.Fatalf("the refreshed warning path classifies as completed-with-warning, got %q", got)
		}
	})
}

// TestScopedRemovalRetriedDeletionPerformsNoRepair pins the retry: once the
// episode UUID no longer resolves, the removal reports a complete zero-count
// result and cannot know that the earlier attempt left a survivor stale.
func TestScopedRemovalRetriedDeletionPerformsNoRepair(t *testing.T) {
	t.Parallel()
	env, _ := newScopedRemovalEnv(t)
	helperSeedEpisode(env.store, "ep-removed", helperTimeBase)
	helperSeedNode(env.store, "node-a", "node-a", "prior summary of node-a")
	helperSeedMention(env.store, "ep-removed", "node-a")
	helperSeedEpisode(env.store, "ep-other", helperTimeBase.Add(time.Hour))
	helperSeedMention(env.store, "ep-other", "node-a")
	env.llm.fail = func(call llmCall, _ int) error {
		if call.Schema == "SummarizedEntities" {
			return grapherr.QueryError("scripted-llm", errors.New("summary generation failed"))
		}
		return nil
	}

	first, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
	requireNoError(t, err)
	if first.SummaryRefresh != SummaryRefreshIncompleteOrUnknown {
		t.Fatalf("the first removal must leave the refresh incomplete, got %q", first.SummaryRefresh)
	}
	callsAfterFirst := summaryCalls(env)

	// A later attempt with the same UUID has nothing to resolve. It must not
	// re-run the refresh, repair it, or touch the survivor.
	env.llm.fail = nil
	env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-a","summary":"repaired summary"}]}`
	retry, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
	requireNoError(t, err)
	requireScopedZeroCompleted(t, retry)
	if got := summaryCalls(env); got != callsAfterFirst {
		t.Fatalf("summary calls changed from %d to %d: a retried miss must not run the rebuild", callsAfterFirst, got)
	}
	stored, ok := helperStoredNode(env.store, "node-a")
	if !ok || stored.Summary != "prior summary of node-a" {
		t.Fatalf("stored summary = %q ok=%v, want the untouched prior summary", stored.Summary, ok)
	}
	if got := ClassifyScopedRemoval(retry, nil); got != OutcomeCompleted {
		t.Fatalf("a miss still classifies as completed, got %q", got)
	}
}
