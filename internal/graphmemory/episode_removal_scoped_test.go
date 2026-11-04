package graphmemory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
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

func (f *removalHelpersFake) mentionedNodes(ctx context.Context, view *driver.GraphView, episodeUUIDs []string) ([]models.EntityNode, error) {
	if f.failMentioned != nil {
		return nil, f.failMentioned
	}
	return f.fakeEpisodeHelpers.mentionedNodes(ctx, view, episodeUUIDs)
}

func (f *removalHelpersFake) episodesByNode(ctx context.Context, view *driver.GraphView, nodeUUID string) ([]models.EpisodicNode, error) {
	if f.failEpisodesByNode != nil {
		return nil, f.failEpisodesByNode
	}
	return f.fakeEpisodeHelpers.episodesByNode(ctx, view, nodeUUID)
}

// incidentEntityEdges scans the shared store's fact edges for endpoint
// membership in either orientation, distinct by UUID. A self-loop edge
// (source equals target) matches once and counts as incident support.
func (f *removalHelpersFake) incidentEntityEdges(_ context.Context, _ *driver.GraphView, nodeUUIDs []string) ([]models.EntityEdge, error) {
	if f.failIncident != nil {
		return nil, f.failIncident
	}
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	set := make(map[string]struct{}, len(nodeUUIDs))
	for _, uuid := range nodeUUIDs {
		set[uuid] = struct{}{}
	}
	var out []models.EntityEdge
	for _, edge := range f.store.edges {
		if _, source := set[edge.SourceNodeUUID]; source {
			out = append(out, edge)
			continue
		}
		if _, target := set[edge.TargetNodeUUID]; target {
			out = append(out, edge)
		}
	}
	slices.SortFunc(out, func(a, b models.EntityEdge) int { return strings.Compare(a.UUID, b.UUID) })
	return distinctByUUID(out, func(edge models.EntityEdge) string { return edge.UUID }), nil
}

func (f *removalHelpersFake) deleteRelatesToEdges(ctx context.Context, view *driver.GraphView, uuids []string) error {
	if err := f.fakeEpisodeHelpers.deleteRelatesToEdges(ctx, view, uuids); err != nil {
		return err
	}
	return f.failRelatesToDelete
}

func (f *removalHelpersFake) deleteEpisodicNode(ctx context.Context, view *driver.GraphView, uuid string) error {
	if err := f.fakeEpisodeHelpers.deleteEpisodicNode(ctx, view, uuid); err != nil {
		return err
	}
	return f.failEpisodicDelete
}

func (f *removalHelpersFake) deleteEntityNodes(ctx context.Context, view *driver.GraphView, uuids []string) error {
	if err := f.fakeEpisodeHelpers.deleteEntityNodes(ctx, view, uuids); err != nil {
		return err
	}
	return f.failNodeDelete
}

// removalEnvFake is the combined queries seam of the scoped removal path:
// it satisfies the graph lookups, the episode helpers, the incident read and
// the deletion predicates at once, exactly what the production seam
// resolutions pick up from g.queries.
type removalEnvFake struct {
	*fakeQueries
	*removalHelpersFake
}

// newScopedRemovalEnv builds the scripted env with the removal seam
// installed over the shared store.
func newScopedRemovalEnv(t *testing.T) (*scriptedEnv, *removalHelpersFake) {
	t.Helper()
	env := newScriptedEnv(t)
	helpers := &removalHelpersFake{fakeEpisodeHelpers: newFakeEpisodeHelpers(env.store)}
	env.g.queries = removalEnvFake{env.queries, helpers}
	return env, helpers
}

// installRemovalRepos reassigns the env's repo bundle with per-leg
// overrides; a nil override keeps the default recording store.
func installRemovalRepos(env *scriptedEnv, episodes episodesStore, edges edgesStore, entities entitiesStore) {
	env.g.reposFor = func(*driver.GraphView) repoBundle {
		bundle := repoBundle{
			episodes:       env.store,
			entities:       nodeRepoAdapter{env.store},
			edges:          env.store,
			sagas:          sagaRepoAdapter{env.store},
			communityNodes: env.commStores,
			memberships:    env.commStores,
		}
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
	}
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
func newScopedRemovalScenario(t *testing.T) (*scriptedEnv, *removalHelpersFake, models.EntityEdge) {
	t.Helper()
	env, helpers := newScopedRemovalEnv(t)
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
	return env, helpers, shared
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
	env, _, shared := newScopedRemovalScenario(t)

	res, err := env.g.RemoveEpisodeScoped(t.Context(), nil, "ep-removed")
	requireNoError(t, err)

	if res.EpisodeDeleted != 1 || res.FactsUpdated != 1 || res.FactsDeleted != 1 || res.EntitiesDeleted != 0 {
		t.Fatalf("counts = %+v, want EpisodeDeleted=1 FactsUpdated=1 FactsDeleted=1 EntitiesDeleted=0", res)
	}
	if res.SummaryRefresh != SummaryRefreshComplete {
		t.Fatalf("summary refresh = %q, want complete", res.SummaryRefresh)
	}
	if got := ClassifyScopedRemoval(res, nil); got != OutcomeCompleted {
		t.Fatalf("a fully acknowledged removal classifies as completed, got %q", got)
	}

	// Pinned dispatch order: the shared-edge save, the fact delete, the
	// episode delete, then the two survivor rebuild saves (concurrent, so
	// unordered among themselves). The legacy broad statements never appear.
	order := env.store.writeOrder()
	if len(order) != 5 {
		t.Fatalf("write order = %v, want the five-entry pinned sequence", order)
	}
	if want := []string{"relates", "relates-to-delete", "episodic-node-delete"}; !slices.Equal(order[:3], want) {
		t.Fatalf("dispatch order = %v, want the pinned prefix %v", order, want)
	}
	if !slices.Equal(order[3:], []string{"entity", "entity"}) {
		t.Fatalf("survivor rebuild saves = %v, want exactly two entity saves (order %v)", order[3:], order)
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
	// edge; its episode-derived summary resets to empty and persists with no
	// generation call (the only model call serves node-b).
	nodeA, ok := helperStoredNode(env.store, "node-a")
	if !ok {
		t.Fatal("the zero-mentioner node survives on its retained incident fact edge")
	}
	if nodeA.Summary != "" {
		t.Fatalf("the zero-remaining-episode survivor's summary must reset to empty, got %q", nodeA.Summary)
	}
	if nodeA.NameEmbedding == nil {
		t.Fatal("the reset survivor is still saved with a regenerated name embedding")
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
// edges (including self-loops) retain a zero-mentioner node whose summary
// resets and persists, and a node whose only incident edges are the ones
// this removal deletes dies with the episode.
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

	t.Run("retained incident edge retains a zero mentioner with a persisted empty summary", func(t *testing.T) {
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
		if res.SummaryRefresh != SummaryRefreshComplete {
			t.Fatalf("the zero-remaining survivor rebuild completes without generation, got %q", res.SummaryRefresh)
		}
		survivor, ok := helperStoredNode(store, "node-a")
		if !ok {
			t.Fatal("the zero-mentioner node survives on its retained incident fact edge")
		}
		if survivor.Summary != "" {
			t.Fatalf("the reset summary must persist as empty, got %q", survivor.Summary)
		}
		if survivor.NameEmbedding == nil {
			t.Fatal("the reset survivor is saved with a regenerated name embedding")
		}
		if slices.Contains(store.writeOrder(), "node-delete") {
			t.Fatalf("no node delete may dispatch, got %v", store.writeOrder())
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
		env, _, _ := newScopedRemovalScenario(t)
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
		env, _, _ := newScopedRemovalScenario(t)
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
	env, _, _ := newScopedRemovalScenario(t)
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
