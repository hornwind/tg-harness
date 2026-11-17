package graphmemory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// fakeEpisodeHelpers scripts the episode-helpers seam over the recording
// store's shared graph state, so removals mutate the same in-memory graph
// the pipeline's writes build on. The episode delete mirrors the pinned
// detach semantics: the episode's incident MENTIONS, NEXT_EPISODE and
// HAS_EPISODE edges die with it, and nothing is relinked.
type fakeEpisodeHelpers struct {
	store *recordingStores
}

func newFakeEpisodeHelpers(store *recordingStores) *fakeEpisodeHelpers {
	return &fakeEpisodeHelpers{store: store}
}

// MentionedNodes returns one RAW row per MENTIONS edge, deliberately
// without deduplication: the pinned query collapses duplicates
// server-side through RETURN DISTINCT, and the production consume path
// mirrors that collapse, so the scripted seam must surface raw duplicate
// rows to keep that behavior under test.
func (f *fakeEpisodeHelpers) MentionedNodes(_ context.Context, episodeUUIDs []string) ([]models.EntityNode, error) {
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	episodeSet := make(map[string]struct{}, len(episodeUUIDs))
	for _, uuid := range episodeUUIDs {
		episodeSet[uuid] = struct{}{}
	}
	var out []models.EntityNode
	for _, mention := range f.store.mentions {
		if _, attributed := episodeSet[mention.SourceNodeUUID]; !attributed {
			continue
		}
		node, ok := f.store.entities[mention.TargetNodeUUID]
		if !ok {
			continue
		}
		out = append(out, node)
	}
	return out, nil
}

func (f *fakeEpisodeHelpers) NodeEpisodeCount(_ context.Context, nodeUUID string) (int, error) {
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	// Counts MENTIONS edges, not distinct episodes: a replayed episode
	// with duplicated MENTIONS inflates the count exactly like the pinned
	// count(*) query.
	count := 0
	for _, mention := range f.store.mentions {
		if mention.TargetNodeUUID == nodeUUID {
			count++
		}
	}
	return count, nil
}

// EpisodesByNode returns one RAW row per MENTIONS edge, without
// deduplication, mirroring what the store emits before the pinned
// DISTINCT collapses it.
func (f *fakeEpisodeHelpers) EpisodesByNode(_ context.Context, nodeUUID string) ([]models.EpisodicNode, error) {
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	var out []models.EpisodicNode
	for _, mention := range f.store.mentions {
		if mention.TargetNodeUUID != nodeUUID {
			continue
		}
		episode, ok := f.store.episodes[mention.SourceNodeUUID]
		if !ok {
			continue
		}
		out = append(out, episode)
	}
	return out, nil
}

func (f *fakeEpisodeHelpers) DeleteEntityEdges(_ context.Context, uuids []string) error {
	f.store.record("edge-delete")
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	for _, uuid := range uuids {
		delete(f.store.edges, uuid)
	}
	return nil
}

func (f *fakeEpisodeHelpers) DeleteEntityNodes(_ context.Context, uuids []string) error {
	f.store.record("node-delete")
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	for _, uuid := range uuids {
		delete(f.store.entities, uuid)
	}
	return nil
}

func (f *fakeEpisodeHelpers) DeleteEpisode(_ context.Context, uuid string) error {
	f.store.record("episode-delete")
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	delete(f.store.episodes, uuid)
	// The detach removes the episode node and its MENTIONS edges; the
	// removal flow itself never touches the saga-chain records, so the
	// scripted store keeps them as dangling references into the deleted
	// episode - exactly the preserved hole the no-relinking assertions
	// observe. (The production statement is the pinned DETACH DELETE,
	// which physically kills every incident edge; the flow performs no
	// chain repair either way.)
	mentions := f.store.mentions[:0]
	for _, mention := range f.store.mentions {
		if mention.SourceNodeUUID != uuid && mention.TargetNodeUUID != uuid {
			mentions = append(mentions, mention)
		}
	}
	f.store.mentions = mentions
	return nil
}

// RetrieveEpisodes applies the window over the whole store: the contract
// method carries no group, so the unfiltered form is the fake's own
// surface and every scripted binding supplies the group through
// retrieveEpisodesIn.
func (f *fakeEpisodeHelpers) RetrieveEpisodes(ctx context.Context, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error) {
	return f.retrieveEpisodesIn(ctx, nil, reference, lastN, source, saga)
}

// retrieveEpisodesIn applies the pinned window rules, filtered to one
// group when the binding supplies it: episodes at or before the
// reference, saga membership, source, newest-first then reversed in
// place.
func (f *fakeEpisodeHelpers) retrieveEpisodesIn(_ context.Context, group *string, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error) {
	f.store.mu.Lock()
	defer f.store.mu.Unlock()
	var sagaUUID string
	if saga != nil {
		if found, ok := f.store.sagas[*saga]; ok {
			sagaUUID = found.UUID
		}
	}
	members := make(map[string]struct{})
	if saga != nil {
		for _, edge := range f.store.hasEdges {
			if edge.SourceNodeUUID == sagaUUID {
				members[edge.TargetNodeUUID] = struct{}{}
			}
		}
	}
	var matches []models.EpisodicNode
	for _, episode := range f.store.episodes {
		if group != nil && episode.GroupID != *group {
			continue
		}
		if episode.ValidAt.After(reference) {
			continue
		}
		if saga != nil {
			if _, member := members[episode.UUID]; !member {
				continue
			}
		}
		if source != nil && episode.Source != *source {
			continue
		}
		matches = append(matches, episode)
	}
	slices.SortFunc(matches, func(a, b models.EpisodicNode) int {
		if !a.ValidAt.Equal(b.ValidAt) {
			return b.ValidAt.Compare(a.ValidAt)
		}
		return b.CreatedAt.Compare(a.CreatedAt)
	})
	if lastN >= 0 && len(matches) > lastN {
		matches = matches[:lastN]
	}
	slices.Reverse(matches)
	return matches, nil
}

// IncidentEntityEdges scans the shared store's fact edges for endpoint
// membership in either orientation, distinct by UUID. A self-loop edge
// (source equals target) matches once and counts as incident support.
func (f *fakeEpisodeHelpers) IncidentEntityEdges(_ context.Context, nodeUUIDs []string) ([]models.EntityEdge, error) {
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

// groupScopedHelpers is the fake's group-aware surface: the episode
// window filters by the group of the scope it was bound to, which the
// contract methods no longer receive as an argument.
type groupScopedHelpers interface {
	pipelineHelpers
	retrieveEpisodesIn(ctx context.Context, group *string, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error)
}

// groupScopedRemoval adds the incident read the retention rule needs.
type groupScopedRemoval interface {
	pipelineRemoval
	retrieveEpisodesIn(ctx context.Context, group *string, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error)
}

// scopedHelpers binds the scripted helper fake to one resolved group
// scope. The binding, not the contract, supplies the group.
type scopedHelpers struct {
	groupScopedHelpers
	group string
}

func (s scopedHelpers) RetrieveEpisodes(ctx context.Context, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error) {
	return s.retrieveEpisodesIn(ctx, &s.group, reference, lastN, source, saga)
}

// scopedRemovalHelpers is scopedHelpers plus the incident read.
type scopedRemovalHelpers struct {
	groupScopedRemoval
	group string
}

func (s scopedRemovalHelpers) RetrieveEpisodes(ctx context.Context, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error) {
	return s.retrieveEpisodesIn(ctx, &s.group, reference, lastN, source, saga)
}

// newHelpersEnv builds the scripted env with the episode helpers wired
// over the shared store. Every scripted env is wired that way; the
// constructor stays as the named fixture the helper tests build on.
func newHelpersEnv(t *testing.T) *scriptedEnv {
	t.Helper()
	return newScriptedEnv(t)
}

// Seed and read helpers over the recording store's in-memory graph. The
// seeds write the maps directly so the write-order log only carries what
// the operation under test actually wrote.

var helperTimeBase = time.Date(2026, 1, 1, 9, 0, 0, 0, time.UTC)

func helperSeedEpisode(store *recordingStores, uuid string, validAt time.Time, entityEdges ...string) {
	episode := models.EpisodicNode{
		UUID:        uuid,
		GroupID:     testGroupID,
		Name:        fmt.Sprintf("name of %s", uuid),
		Source:      models.SourceText,
		Content:     fmt.Sprintf("content of %s", uuid),
		ValidAt:     validAt,
		CreatedAt:   validAt,
		EntityEdges: entityEdges,
	}
	store.mu.Lock()
	store.episodes[uuid] = episode
	store.mu.Unlock()
}

func helperSeedNode(store *recordingStores, uuid, name, summary string) models.EntityNode {
	node := models.EntityNode{
		UUID:      uuid,
		GroupID:   testGroupID,
		Name:      name,
		Summary:   summary,
		CreatedAt: helperTimeBase,
	}
	store.mu.Lock()
	store.entities[uuid] = node
	store.mu.Unlock()
	return node
}

func helperSeedEdge(store *recordingStores, edge models.EntityEdge) {
	store.mu.Lock()
	store.edges[edge.UUID] = edge
	store.mu.Unlock()
}

func helperSeedMention(store *recordingStores, episodeUUID, nodeUUID string) {
	store.mu.Lock()
	store.mentions = append(store.mentions, models.MentionsEdge{
		UUID:           fmt.Sprintf("mention-%s-%d", episodeUUID, len(store.mentions)),
		GroupID:        testGroupID,
		SourceNodeUUID: episodeUUID,
		TargetNodeUUID: nodeUUID,
		CreatedAt:      helperTimeBase,
	})
	store.mu.Unlock()
}

func helperSeedNextEdge(store *recordingStores, uuid, from, to string) {
	store.mu.Lock()
	store.nextEdges = append(store.nextEdges, models.NextEpisodeEdge{
		UUID: uuid, GroupID: testGroupID, SourceNodeUUID: from, TargetNodeUUID: to, CreatedAt: helperTimeBase,
	})
	store.mu.Unlock()
}

func helperSeedHasEpisodeEdge(store *recordingStores, sagaUUID, episodeUUID string) {
	store.mu.Lock()
	store.hasEdges = append(store.hasEdges, models.HasEpisodeEdge{
		UUID: fmt.Sprintf("has-%s-%s", sagaUUID, episodeUUID), GroupID: testGroupID,
		SourceNodeUUID: sagaUUID, TargetNodeUUID: episodeUUID, CreatedAt: helperTimeBase,
	})
	store.mu.Unlock()
}

func helperSeedSaga(store *recordingStores, saga models.SagaNode) {
	store.mu.Lock()
	store.sagas[saga.Name] = saga
	store.mu.Unlock()
}

func helperStoredNode(store *recordingStores, uuid string) (models.EntityNode, bool) {
	store.mu.Lock()
	defer store.mu.Unlock()
	node, ok := store.entities[uuid]
	return node, ok
}

func helperStoredEdge(store *recordingStores, uuid string) (models.EntityEdge, bool) {
	store.mu.Lock()
	defer store.mu.Unlock()
	edge, ok := store.edges[uuid]
	return edge, ok
}

func helperStoredEpisode(store *recordingStores, uuid string) bool {
	store.mu.Lock()
	defer store.mu.Unlock()
	_, ok := store.episodes[uuid]
	return ok
}

func helperNextEdges(store *recordingStores) []models.NextEpisodeEdge {
	store.mu.Lock()
	defer store.mu.Unlock()
	return slices.Clone(store.nextEdges)
}

func helperRemovals(q *fakeCommunityQueries) []string {
	q.mu.Lock()
	defer q.mu.Unlock()
	return slices.Clone(q.removals)
}

func opFirstIndex(order []string, op string) int {
	for i, entry := range order {
		if entry == op {
			return i
		}
	}
	return -1
}

// removalScenario seeds the canonical removal fixture: one removed
// episode attributing a shared edge (also supported by a second episode)
// and an orphan edge, over a node that dies with the episode and a node
// that survives. A third edge sits in the episode's persisted list but is
// attributed only to the other episode.
type removalScenario struct {
	env        *scriptedEnv
	removedAt  time.Time
	otherAt    time.Time
	sharedEdge models.EntityEdge
}

func newRemovalScenario(t *testing.T) *removalScenario {
	t.Helper()
	env := newHelpersEnv(t)
	scenario := &removalScenario{
		env:       env,
		removedAt: helperTimeBase,
		otherAt:   helperTimeBase.Add(24 * time.Hour),
	}
	store := env.store
	helperSeedEpisode(store, "ep-removed", scenario.removedAt, "edge-shared", "edge-orphan", "edge-foreign", "edge-stale")
	helperSeedEpisode(store, "ep-other", scenario.otherAt, "edge-shared")
	helperSeedNode(store, "node-a", "node-a", "summary of node-a")
	helperSeedNode(store, "node-b", "node-b", "summary of node-b")
	helperSeedMention(store, "ep-removed", "node-a")
	helperSeedMention(store, "ep-removed", "node-b")
	helperSeedMention(store, "ep-other", "node-b")
	shared := helperTimeBase.Add(2 * time.Hour)
	scenario.sharedEdge = models.EntityEdge{
		UUID: "edge-shared", GroupID: testGroupID,
		SourceNodeUUID: "node-a", TargetNodeUUID: "node-b",
		Name: "SUPPORTS", Fact: "node-a supports node-b",
		Episodes: []string{"ep-removed", "ep-other"}, ValidAt: &shared,
	}
	helperSeedEdge(store, scenario.sharedEdge)
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-orphan", GroupID: testGroupID,
		SourceNodeUUID: "node-b", TargetNodeUUID: "node-a",
		Name: "ORPHANS", Fact: "node-b orphans node-a",
		Episodes: []string{"ep-removed"}, ValidAt: &shared,
	})
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-foreign", GroupID: testGroupID,
		SourceNodeUUID: "node-b", TargetNodeUUID: "node-b",
		Name: "FOREIGN", Fact: "node-b stands alone",
		Episodes: []string{"ep-other"}, ValidAt: &shared,
	})
	// A stale edge in the episode's list carrying no attribution at all:
	// the episode never attributed it, so the removal leaves it alone.
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-stale", GroupID: testGroupID,
		SourceNodeUUID: "node-b", TargetNodeUUID: "node-b",
		Name: "STALE", Fact: "a stale edge with no attribution",
		Episodes: nil, ValidAt: &shared,
	})
	env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"node-b","summary":"rebuilt summary of node-b"}]}`
	return scenario
}

func TestRemoveEpisodeCleanupOrder(t *testing.T) {
	t.Parallel()
	scenario := newRemovalScenario(t)
	env := scenario.env

	requireNoError(t, env.g.RemoveEpisode(t.Context(), "ep-removed"))

	order := env.store.writeOrder()
	// Exactly one shared-edge save (the non-attributing edge in the
	// episode's list must not be rewritten), then the three deletes, then
	// the one surviving node's rebuild save.
	if want := []string{"relates", "edge-delete", "node-delete", "episode-delete", "entity"}; !slices.Equal(order, want) {
		t.Fatalf("write order = %v, want the pinned sequence %v", order, want)
	}
	relates, edgeDelete, nodeDelete, episodeDelete, entitySave :=
		opFirstIndex(order, "relates"), opFirstIndex(order, "edge-delete"),
		opFirstIndex(order, "node-delete"), opFirstIndex(order, "episode-delete"),
		opFirstIndex(order, "entity")
	if relates >= edgeDelete || edgeDelete >= nodeDelete || nodeDelete >= episodeDelete || episodeDelete >= entitySave {
		t.Fatal("unreachable: the exact-sequence check above already pinned the order")
	}

	// The shared edge keeps the other episode's attribution, regained a
	// fact embedding for the save, and was never invalidated.
	shared, ok := helperStoredEdge(env.store, "edge-shared")
	if !ok {
		t.Fatal("the shared edge must survive the removal")
	}
	if !slices.Equal(shared.Episodes, []string{"ep-other"}) {
		t.Fatalf("shared edge episodes = %v, want [ep-other]", shared.Episodes)
	}
	if shared.FactEmbedding == nil {
		t.Fatal("the shared edge must regain its fact embedding before the save")
	}
	if shared.InvalidAt != nil {
		t.Fatalf("the remove path never sets invalid_at, got %v", shared.InvalidAt)
	}

	// Orphan edge hard-deleted; the foreign edge in the episode's list
	// stays untouched because the episode never attributed it.
	if _, ok := helperStoredEdge(env.store, "edge-orphan"); ok {
		t.Fatal("the orphaned edge must be hard-deleted from the graph")
	}
	foreign, ok := helperStoredEdge(env.store, "edge-foreign")
	if !ok || !slices.Equal(foreign.Episodes, []string{"ep-other"}) {
		t.Fatalf("the non-attributing edge must stay untouched, got ok=%v episodes=%v", ok, foreign.Episodes)
	}
	if stale, ok := helperStoredEdge(env.store, "edge-stale"); !ok || len(stale.Episodes) != 0 {
		t.Fatalf("the attribution-free stale edge must stay untouched, got ok=%v episodes=%v", ok, stale.Episodes)
	}

	if _, ok := helperStoredNode(env.store, "node-a"); ok {
		t.Fatal("the only-this-episode node must be deleted")
	}
	if helperStoredEpisode(env.store, "ep-removed") {
		t.Fatal("the removed episode must be deleted")
	}
	survivor, ok := helperStoredNode(env.store, "node-b")
	if !ok {
		t.Fatal("the node shared with another episode must survive")
	}
	if survivor.Summary != "rebuilt summary of node-b" {
		t.Fatalf("survivor summary = %q, want the rebuilt summary", survivor.Summary)
	}
	if survivor.NameEmbedding == nil {
		t.Fatal("the surviving node's save must carry a regenerated name embedding")
	}
}

func TestRemoveEpisodeDetachesSagaEdgesWithoutRelinking(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	// The removal performs no chain repair: the surviving episode's
	// NEXT_EPISODE keeps referencing the removed episode (a dangling
	// reference once the episode node is gone) and no A->C bypass edge
	// appears. The assertions below pin that hole.
	helperSeedEpisode(store, "ep-a", helperTimeBase)
	helperSeedEpisode(store, "ep-b", helperTimeBase.Add(time.Hour))
	helperSeedEpisode(store, "ep-c", helperTimeBase.Add(2*time.Hour))
	helperSeedNextEdge(store, "next-a-b", "ep-a", "ep-b")
	helperSeedNextEdge(store, "next-b-c", "ep-b", "ep-c")

	requireNoError(t, env.g.RemoveEpisode(t.Context(), "ep-b"))

	next := helperNextEdges(store)
	aIndex := slices.IndexFunc(next, func(edge models.NextEpisodeEdge) bool {
		return edge.SourceNodeUUID == "ep-a"
	})
	if aIndex < 0 {
		t.Fatal("ep-a's NEXT_EPISODE edge must still exist after removing the middle episode")
	}
	if aEdge := next[aIndex]; aEdge.TargetNodeUUID != "ep-b" {
		t.Fatalf("ep-a's NEXT_EPISODE must keep referencing the removed episode (dangling), got target %s", aEdge.TargetNodeUUID)
	}
	if slices.ContainsFunc(next, func(edge models.NextEpisodeEdge) bool {
		return edge.SourceNodeUUID == "ep-a" && edge.TargetNodeUUID == "ep-c"
	}) {
		t.Fatal("no new ep-a to ep-c edge may appear: the chain is never relinked")
	}
	if helperStoredEpisode(store, "ep-b") {
		t.Fatal("the removed episode must be gone")
	}
	if !helperStoredEpisode(store, "ep-a") {
		t.Fatal("the neighboring episode must remain")
	}
}

func TestRemoveEpisodeLeavesWatermarksDangling(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	// The removed episode is both the saga's first and last episode; the
	// pinned removal never touches saga watermarks, so both references
	// stay dangling by design.
	saga := models.SagaNode{
		UUID: "saga-1", GroupID: testGroupID, Name: "the-saga",
		CreatedAt: helperTimeBase, FirstEpisodeUUID: "ep-b", LastEpisodeUUID: "ep-b",
	}
	helperSeedSaga(store, saga)
	helperSeedEpisode(store, "ep-a", helperTimeBase)
	helperSeedEpisode(store, "ep-b", helperTimeBase.Add(time.Hour))
	helperSeedHasEpisodeEdge(store, saga.UUID, "ep-a")
	helperSeedHasEpisodeEdge(store, saga.UUID, "ep-b")

	requireNoError(t, env.g.RemoveEpisode(t.Context(), "ep-b"))

	after, ok := store.saga("the-saga")
	if !ok {
		t.Fatal("the saga node must survive the removal")
	}
	if after != saga {
		t.Fatalf("saga watermarks must stay untouched (dangling by design), got %+v want %+v", after, saga)
	}
	if slices.Contains(env.store.writeOrder(), "saga") {
		t.Fatalf("the remove path never writes sagas, got order %v", env.store.writeOrder())
	}
}

func TestRemoveEpisodeCommunityUntouched(t *testing.T) {
	t.Parallel()
	scenario := newRemovalScenario(t)
	env := scenario.env

	community := models.CommunityNode{
		UUID: "community-1", GroupID: testGroupID, Name: "community one",
		Summary: "community summary", CreatedAt: helperTimeBase,
	}
	membership := models.CommunityMembershipEdge{
		UUID: "membership-1", GroupID: testGroupID,
		SourceNodeUUID: "community-1", TargetNodeUUID: "node-b", CreatedAt: helperTimeBase,
	}
	env.commStores.communities = append(env.commStores.communities, community)
	env.commStores.memberships = append(env.commStores.memberships, membership)
	before, err := json.Marshal(struct {
		Communities []models.CommunityNode           `json:"communities"`
		Memberships []models.CommunityMembershipEdge `json:"memberships"`
	}{env.commStores.savedCommunities(), env.commStores.savedMemberships()})
	requireNoError(t, err)

	requireNoError(t, env.g.RemoveEpisode(t.Context(), "ep-removed"))

	after, err := json.Marshal(struct {
		Communities []models.CommunityNode           `json:"communities"`
		Memberships []models.CommunityMembershipEdge `json:"memberships"`
	}{env.commStores.savedCommunities(), env.commStores.savedMemberships()})
	requireNoError(t, err)
	if string(before) != string(after) {
		t.Fatalf("community state must stay byte-identical across a removal\nbefore: %s\nafter:  %s", before, after)
	}
	if ops := env.commQ.opLog(); len(ops) != 0 {
		t.Fatalf("the remove path must not query communities, got %v", ops)
	}
}

func TestRemoveEpisodeOrphanedEdgesHardDeleted(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	at := helperTimeBase.Add(3 * time.Hour)
	helperSeedEpisode(store, "ep-solo", at, "edge-solo")
	helperSeedNode(store, "node-solo", "node-solo", "solo summary")
	helperSeedMention(store, "ep-solo", "node-solo")
	helperSeedEdge(store, models.EntityEdge{
		UUID: "edge-solo", GroupID: testGroupID,
		SourceNodeUUID: "node-solo", TargetNodeUUID: "node-solo",
		Name: "SELF", Fact: "node-solo relates to itself",
		Episodes: []string{"ep-solo"}, ValidAt: &at,
	})

	requireNoError(t, env.g.RemoveEpisode(t.Context(), "ep-solo"))

	if _, ok := helperStoredEdge(store, "edge-solo"); ok {
		t.Fatal("the orphaned RELATES_TO edge must be gone from the graph")
	}
	if order := env.store.writeOrder(); slices.Contains(order, "relates") {
		t.Fatalf("a hard delete must not write the orphan back, got order %v", order)
	}
	if _, ok := helperStoredNode(store, "node-solo"); ok {
		t.Fatal("the only-mention node dies with its episode")
	}
}

// batchCountingLLM counts per-node summary-batch calls by the node name
// in the prompt and answers with a summary carrying the batch index.
type batchCountingLLM struct {
	mu     sync.Mutex
	calls  map[string]int
	answer func(name string, batch int) string
}

func (b *batchCountingLLM) respond(call llmCall) (string, bool) {
	if call.Schema != "SummarizedEntities" {
		return "", false
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	name := "unknown"
	for _, candidate := range []string{"Alpha", "Beta"} {
		if strings.Contains(call.User, candidate) {
			name = candidate
		}
	}
	b.calls[name]++
	return b.answer(name, b.calls[name]), true
}

func (b *batchCountingLLM) count(name string) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.calls[name]
}

func TestRemoveEpisodeSummaryRebuildBatchesOf10EpisodesPerNode(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store

	// Alpha survives with 25 remaining episodes (3 batches: 10, 10, 5),
	// Beta with 1 (a single batch), Gamma with 0: its two MENTIONS edges
	// both come from the removed episode, so the edge count (not distinct
	// episodes) keeps it alive while nothing remains to summarize.
	helperSeedEpisode(store, "ep-removed", helperTimeBase)
	helperSeedNode(store, "node-alpha", "Alpha", "alpha before")
	helperSeedNode(store, "node-beta", "Beta", "beta before")
	helperSeedNode(store, "node-gamma", "Gamma", "gamma before")
	helperSeedMention(store, "ep-removed", "node-alpha")
	helperSeedMention(store, "ep-removed", "node-beta")
	helperSeedMention(store, "ep-removed", "node-gamma")
	helperSeedMention(store, "ep-removed", "node-gamma")
	for i := range 26 {
		uuid := fmt.Sprintf("ep-%02d", i)
		validAt := helperTimeBase.Add(time.Duration(i+2) * time.Hour)
		helperSeedEpisode(store, uuid, validAt)
		helperSeedMention(store, uuid, "node-alpha")
		if i == 0 {
			helperSeedMention(store, uuid, "node-beta")
		}
	}
	// The batch unit is episodes: sorted remaining episodes for Alpha are
	// ep-00..ep-25 (ep-removed excluded), so batch one carries ep-00
	// through ep-09 and never ep-10.
	batches := &batchCountingLLM{calls: map[string]int{}, answer: func(name string, batch int) string {
		return fmt.Sprintf(`{"summaries":[{"name":%q,"summary":"%s batch %d"}]}`, name, name, batch)
	}}
	env.llm.respond = batches.respond
	env.llm.gateSchema = "SummarizedEntities"
	env.llm.gateCount = 2

	requireNoError(t, env.g.RemoveEpisode(t.Context(), "ep-removed"))

	if got := batches.count("Alpha"); got != 3 {
		t.Fatalf("Alpha rebuild LLM calls = %d, want 3 (25 episodes in batches of 10)", got)
	}
	if got := batches.count("Beta"); got != 1 {
		t.Fatalf("Beta rebuild LLM calls = %d, want 1", got)
	}
	if got := batches.count("unknown"); got != 0 {
		t.Fatalf("Gamma must rebuild with zero LLM calls (no remaining episodes), got %d", got)
	}
	alpha, ok := helperStoredNode(store, "node-alpha")
	if !ok || alpha.Summary != "Alpha batch 3" {
		t.Fatalf("Alpha summary = %q ok=%v, want the final batch's output", alpha.Summary, ok)
	}
	beta, ok := helperStoredNode(store, "node-beta")
	if !ok || beta.Summary != "Beta batch 1" {
		t.Fatalf("Beta summary = %q ok=%v, want the single batch's output", beta.Summary, ok)
	}
	gamma, ok := helperStoredNode(store, "node-gamma")
	if !ok {
		t.Fatal("Gamma survives its episode's removal")
	}
	if gamma.Summary != "gamma before" {
		t.Fatalf("Gamma keeps its prior summary; nothing remains to rebuild from, got %q", gamma.Summary)
	}
	if gamma.NameEmbedding != nil {
		t.Fatal("Gamma must not be saved: a save would set a name embedding")
	}
	// Exactly two node saves remain (Alpha and Beta); the zero-episode survivor
	// contributes none.
	entityWrites := 0
	for _, entry := range store.writeOrder() {
		if entry == "entity" {
			entityWrites++
		}
	}
	if entityWrites != 2 {
		t.Fatalf("node saves = %d, want 2 (Alpha and Beta only; order %v)", entityWrites, store.writeOrder())
	}
	wantGamma := models.EntityNode{
		UUID:      "node-gamma",
		GroupID:   testGroupID,
		Name:      "Gamma",
		Summary:   "gamma before",
		CreatedAt: helperTimeBase,
	}
	if !reflect.DeepEqual(gamma, wantGamma) {
		t.Fatalf("Gamma's stored row must be untouched, got %+v", gamma)
	}
	if peak := env.llm.peakInFlight(); peak < 2 {
		t.Fatalf("surviving nodes must rebuild concurrently (peak in flight = %d), want at least 2", peak)
	}

	// Batch composition: the first Alpha call carries episodes ep-00
	// through ep-09 and nothing later.
	firstAlpha := -1
	for i, call := range env.llm.callList() {
		if call.Schema == "SummarizedEntities" && strings.Contains(call.User, "Alpha") {
			firstAlpha = i
			break
		}
	}
	if firstAlpha < 0 {
		t.Fatal("no Alpha summary call was recorded")
	}
	user := env.llm.callList()[firstAlpha].User
	for _, want := range []string{"content of ep-00", "content of ep-09"} {
		if !strings.Contains(user, want) {
			t.Fatalf("the first batch prompt must carry %s", want)
		}
	}
	if strings.Contains(user, "content of ep-10") {
		t.Fatal("the first batch must stop at ten episodes")
	}
}

func TestRemoveEpisodeRebuildFailureSwallowed(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	helperSeedEpisode(store, "ep-removed", helperTimeBase)
	helperSeedEpisode(store, "ep-other", helperTimeBase.Add(time.Hour))
	helperSeedNode(store, "node-alpha", "Alpha", "alpha before")
	helperSeedNode(store, "node-beta", "Beta", "beta before")
	for _, pair := range [][2]string{{"ep-removed", "node-alpha"}, {"ep-removed", "node-beta"}, {"ep-other", "node-alpha"}, {"ep-other", "node-beta"}} {
		helperSeedMention(store, pair[0], pair[1])
	}
	env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"Alpha","summary":"alpha rebuilt"}]}`
	env.llm.fail = func(call llmCall, _ int) error {
		if call.Schema == "SummarizedEntities" && strings.Contains(call.User, "Beta") {
			return grapherr.QueryError("scripted-llm", errors.New("summary generation failed"))
		}
		return nil
	}

	// The pinned contract swallows per-node rebuild failures: the removal
	// itself still succeeds.
	if err := env.g.RemoveEpisode(t.Context(), "ep-removed"); err != nil {
		t.Fatalf("rebuild failure is swallowed upstream: RemoveEpisode succeeds, got %v", err)
	}

	beta, ok := helperStoredNode(store, "node-beta")
	if !ok || beta.Summary != "beta before" {
		t.Fatalf("the failed node's stored summary must keep its prior value, got %q ok=%v", beta.Summary, ok)
	}
	if beta.NameEmbedding != nil {
		t.Fatal("the failed node must not be re-saved (a successful rebuild would have embedded its name)")
	}
	alpha, ok := helperStoredNode(store, "node-alpha")
	if !ok || alpha.Summary != "alpha rebuilt" {
		t.Fatalf("the healthy node rebuilds normally, got %q ok=%v", alpha.Summary, ok)
	}
}

func TestRemoveEpisodeMissingUUID(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)

	err := env.g.RemoveEpisode(t.Context(), "ep-nobody")
	requireQueryKind(t, err)
	if !strings.Contains(err.Error(), "ep-nobody") {
		t.Fatalf("the error must name the missing episode: %v", err)
	}
}

func TestAddTripletFullFlow(t *testing.T) {
	t.Parallel()

	t.Run("dedupe_invalidation_and_conflict", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
		store := env.store

		stored := helperSeedNode(store, "node-src", "Amsterdam", "stored summary")
		if stored.UUID == "" {
			t.Fatal("seed node needs a UUID")
		}
		// An unrelated stored edge reusing the caller's edge UUID with
		// different endpoints: saving over it is forbidden.
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-1", GroupID: testGroupID,
			SourceNodeUUID: "node-x", TargetNodeUUID: "node-y",
			Name: "OTHER", Fact: "an unrelated stored fact", Episodes: []string{"ep-old"},
		})
		march := helperTimeBase.Add(90 * 24 * time.Hour)
		february := helperTimeBase.Add(60 * 24 * time.Hour)
		// The target endpoint is new, so its UUID comes from the injected
		// sequence source: the first draw of this call.
		newTargetUUID := "00000000-0000-4000-8000-000000000001"
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-r1", GroupID: testGroupID,
			SourceNodeUUID: "node-src", TargetNodeUUID: newTargetUUID,
			Name: "HOSTS", Fact: "Amsterdam hosts a famous museum",
			Episodes: []string{"ep-old"}, ValidAt: &march,
		})
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-x1", GroupID: testGroupID,
			SourceNodeUUID: "node-p", TargetNodeUUID: "node-q",
			Name: "CLOSED", Fact: "The museum closed for renovation",
			Episodes: []string{"ep-old"}, ValidAt: &february,
		})
		env.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
			if hasEndpointFilter {
				return []search.Candidate{{UUID: "edge-r1"}}, nil
			}
			return []search.Candidate{{UUID: "edge-r1"}, {UUID: "edge-x1"}}, nil
		}
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[1]}`

		source := models.EntityNode{
			UUID: "node-src", GroupID: testGroupID, Name: "Amsterdam",
			Summary: "caller summary", Labels: []string{"City"},
			Attributes: models.Attributes{"population": int64(900000)},
		}
		target := models.EntityNode{GroupID: testGroupID, Name: "Rotterdam"}
		edge := models.EntityEdge{
			UUID: "edge-1", GroupID: testGroupID, Name: "HOSTS",
			Fact: "Amsterdam hosts the Rijksmuseum", Episodes: []string{"ep-caller"},
		}

		res, err := env.g.AddTriplet(t.Context(), source, target, edge, nil)
		requireNoError(t, err)

		// Stored endpoint wins, carrying the caller's merged payload and
		// a regenerated embedding (store loads carry none).
		if len(res.Nodes) != 2 {
			t.Fatalf("result nodes = %d, want 2", len(res.Nodes))
		}
		gotSource := res.Nodes[0]
		if gotSource.UUID != "node-src" || gotSource.Summary != "caller summary" {
			t.Fatalf("source endpoint = %+v, want the stored node with the caller summary", gotSource)
		}
		if gotSource.Attributes["population"] != int64(900000) || !slices.Contains(gotSource.Labels, "City") {
			t.Fatalf("caller attributes and labels must merge over the resolved node, got %+v", gotSource)
		}
		if gotSource.NameEmbedding == nil {
			t.Fatal("saved nodes must carry name embeddings")
		}
		gotTarget := res.Nodes[1]
		if gotTarget.UUID != newTargetUUID {
			t.Fatalf("new endpoint UUID = %s, want the injected sequence UUID %s", gotTarget.UUID, newTargetUUID)
		}

		if len(res.Edges) != 2 {
			t.Fatalf("result edges = %d, want the resolved duplicate plus the invalidated edge", len(res.Edges))
		}
		resolved := res.Edges[0]
		if resolved.UUID != "edge-r1" {
			t.Fatalf("resolved edge = %s, want the stored duplicate edge-r1", resolved.UUID)
		}
		dedupeUUID := "00000000-0000-4000-8000-000000000003"
		if !slices.Contains(resolved.Episodes, "ep-caller") {
			t.Fatalf("the resolved edge must carry the caller attribution, got %v", resolved.Episodes)
		}
		if slices.Contains(resolved.Episodes, dedupeUUID) {
			t.Fatalf("the synthetic dedupe episode %s must never persist as fact support, got %v", dedupeUUID, resolved.Episodes)
		}
		invalidated := res.Edges[1]
		if invalidated.UUID != "edge-x1" || invalidated.InvalidAt == nil || invalidated.ExpiredAt == nil {
			t.Fatalf("the contradicted edge must be invalidated, got %+v", invalidated)
		}
		if !invalidated.InvalidAt.Equal(march) {
			t.Fatalf("invalidation bound = %v, want the resolved edge's validity start %v", invalidated.InvalidAt, march)
		}
		for _, uuid := range []string{"edge-r1", "edge-x1"} {
			saved, ok := helperStoredEdge(store, uuid)
			if !ok || saved.FactEmbedding == nil {
				t.Fatalf("edge %s must be saved with a fact embedding (ok=%v)", uuid, ok)
			}
		}
		conflict, ok := helperStoredEdge(store, "edge-1")
		if !ok || conflict.SourceNodeUUID != "node-x" {
			t.Fatalf("the colliding stored edge must remain untouched, got ok=%v edge=%+v", ok, conflict)
		}
		if _, ok := helperStoredEdge(store, "00000000-0000-4000-8000-000000000002"); ok {
			t.Fatal("the regenerated edge UUID must not be saved when the duplicate wins")
		}
		if helperStoredEpisode(store, dedupeUUID) {
			t.Fatal("the synthetic dedupe episode is never persisted")
		}
		if slices.Contains(store.writeOrder(), "episode") {
			t.Fatalf("no episode write may happen, got %v", store.writeOrder())
		}
		env.searcher.mu.Lock()
		calls := slices.Clone(env.searcher.calls)
		env.searcher.mu.Unlock()
		// The hybrid recipe runs two methods per search, so each of the
		// pair-scoped and the graph-wide search contributes two calls.
		if len(calls) != 4 || !calls[0].HasEndpointFilter || !calls[1].HasEndpointFilter || calls[2].HasEndpointFilter || calls[3].HasEndpointFilter {
			t.Fatalf("the duplicate search must run pair-scoped then graph-wide, got %+v", calls)
		}
		if got := env.llm.schemaOrder(); !slices.Equal(got, []string{"EdgeTimestamps", "EdgeDuplicate"}) {
			t.Fatalf("the object flow dates the incoming fact before dedupe, got %v", got)
		}
	})

	t.Run("new_endpoints_timestamps_and_uuids", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"2026-02-01T08:30:00Z","invalid_at":""}`

		source := models.EntityNode{GroupID: testGroupID, Name: "Utrecht"}
		target := models.EntityNode{GroupID: testGroupID, Name: "Eindhoven"}
		edge := models.EntityEdge{
			GroupID: testGroupID, Name: "CONNECTS", Fact: "Utrecht connects to Eindhoven",
		}
		res, err := env.g.AddTriplet(t.Context(), source, target, edge, nil)
		requireNoError(t, err)

		for i, node := range res.Nodes {
			want := fmt.Sprintf("00000000-0000-4000-8000-%012d", i+1)
			if node.UUID != want {
				t.Fatalf("node %d UUID = %s, want the injected sequence UUID %s", i, node.UUID, want)
			}
			if _, ok := helperStoredNode(store, node.UUID); !ok {
				t.Fatalf("new endpoint %s must be created and saved", node.UUID)
			}
		}
		if len(res.Edges) != 1 {
			t.Fatalf("result edges = %d, want 1", len(res.Edges))
		}
		saved := res.Edges[0]
		if saved.UUID != "00000000-0000-4000-8000-000000000003" {
			t.Fatalf("edge UUID = %s, want the third injected UUID (after both endpoints)", saved.UUID)
		}
		if saved.ValidAt == nil || !saved.ValidAt.Equal(time.Date(2026, 2, 1, 8, 30, 0, 0, time.UTC)) {
			t.Fatalf("an undated new edge extracts its bounds, got %+v", saved.ValidAt)
		}
		// Episode provenance only joins an edge when the dedupe resolves
		// onto a stored duplicate; a brand-new edge keeps the caller's
		// attribution untouched.
		if len(saved.Episodes) != 0 {
			t.Fatalf("a new edge keeps the caller's attribution, got %v", saved.Episodes)
		}
		if got := env.llm.schemaOrder(); !slices.Equal(got, []string{"EdgeTimestamps"}) {
			t.Fatalf("a duplicate-free add runs only the timestamp prompt, got %v", got)
		}
	})

	t.Run("source_equals_target_accepted", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		// The pinned flow raises no self-loop rejection; one entity
		// resolved onto both endpoints yields the loop exactly as any
		// other pair would.
		node := helperSeedNode(env.store, "node-obo", "Ouroboros", "self reference")
		edge := models.EntityEdge{GroupID: testGroupID, Name: "SELF", Fact: "Ouroboros bites its tail"}
		res, err := env.g.AddTriplet(t.Context(), node, node, edge, nil)
		requireNoError(t, err)
		if res.Edges[0].SourceNodeUUID != "node-obo" || res.Edges[0].TargetNodeUUID != "node-obo" {
			t.Fatalf("a self-loop keeps both endpoints on the one entity, got %+v", res.Edges[0])
		}
	})

	t.Run("empty_names_rejected", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		edge := models.EntityEdge{GroupID: testGroupID, Name: "X", Fact: "f"}
		if _, err := env.g.AddTriplet(t.Context(), models.EntityNode{Name: " ", GroupID: testGroupID}, models.EntityNode{Name: "B", GroupID: testGroupID}, edge, nil); err == nil {
			t.Fatal("a blank source name must be rejected")
		} else {
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != grapherr.KindValidation {
				t.Fatalf("blank name error kind = %+v, want Validation", err)
			}
		}
		if _, err := env.g.AddTriplet(t.Context(), models.EntityNode{Name: "A", GroupID: testGroupID}, models.EntityNode{Name: "", GroupID: testGroupID}, edge, nil); err == nil {
			t.Fatal("an empty target name must be rejected")
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("rejected triplets write nothing, got %v", order)
		}
		if got := env.llm.schemaOrder(); len(got) != 0 {
			t.Fatalf("rejected triplets never reach the LLM, got %v", got)
		}
	})
}

// TestAddTripletSamePairEndpointFilter pins the endpoint-pair semantics of
// AddTriplet's duplicate search: only same-pair edges in either
// orientation may win the dedupe, self-loops on either endpoint of a
// distinct requested pair cannot replace the triplet, and requested
// endpoints that are equal keep self-loop candidates.
func TestAddTripletSamePairEndpointFilter(t *testing.T) {
	t.Parallel()

	t.Run("self_loop_cannot_replace_distinct_pair", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		store := env.store
		helperSeedNode(store, "node-src", "Amsterdam", "stored summary")
		newTargetUUID := "00000000-0000-4000-8000-000000000001"
		selfLoop := models.EntityEdge{
			UUID: "edge-self", GroupID: testGroupID,
			SourceNodeUUID: "node-src", TargetNodeUUID: "node-src",
			Name: "SELF", Fact: "Amsterdam surrounds itself",
			Episodes: []string{"ep-old"},
		}
		helperSeedEdge(store, selfLoop)
		env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
			return []search.Candidate{{UUID: "edge-self"}}, nil
		}
		// The response names the self-loop as duplicate id 0: without the
		// same-pair filter it would win; with it, the id falls outside the
		// (empty) related list and the requested a->b edge survives.
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`

		res, err := env.g.AddTriplet(t.Context(),
			models.EntityNode{UUID: "node-src", GroupID: testGroupID, Name: "Amsterdam"},
			models.EntityNode{GroupID: testGroupID, Name: "Rotterdam"},
			models.EntityEdge{UUID: "edge-new", GroupID: testGroupID, Name: "HOSTS",
				Fact: "Amsterdam hosts the Rijksmuseum"},
			nil)
		requireNoError(t, err)

		resolved := res.Edges[0]
		if resolved.UUID != "edge-new" ||
			resolved.SourceNodeUUID != "node-src" || resolved.TargetNodeUUID != newTargetUUID {
			t.Fatalf("resolved edge = %+v, want the requested a->b triplet, never the self-loop", resolved)
		}
		if saved, ok := helperStoredEdge(store, "edge-new"); !ok || saved.TargetNodeUUID != newTargetUUID {
			t.Fatalf("the requested edge must be stored on the requested pair, got ok=%v edge=%+v", ok, saved)
		}
		untouched, ok := helperStoredEdge(store, "edge-self")
		if !ok || !slices.Equal(untouched.Episodes, []string{"ep-old"}) || untouched.ExpiredAt != nil {
			t.Fatalf("the self-loop must stay untouched, got ok=%v edge=%+v", ok, untouched)
		}
	})

	t.Run("reverse_orientation_candidate_remains", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
		store := env.store
		helperSeedNode(store, "node-src", "Amsterdam", "stored summary")
		newTargetUUID := "00000000-0000-4000-8000-000000000001"
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-rev", GroupID: testGroupID,
			SourceNodeUUID: newTargetUUID, TargetNodeUUID: "node-src",
			Name: "HOSTED_BY", Fact: "Rotterdam is hosted by Amsterdam",
			Episodes: []string{"ep-old"},
		})
		env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
			return []search.Candidate{{UUID: "edge-rev"}}, nil
		}
		env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`

		res, err := env.g.AddTriplet(t.Context(),
			models.EntityNode{UUID: "node-src", GroupID: testGroupID, Name: "Amsterdam"},
			models.EntityNode{GroupID: testGroupID, Name: "Rotterdam"},
			models.EntityEdge{UUID: "edge-new", GroupID: testGroupID, Name: "HOSTS",
				Fact: "Amsterdam hosts the Rijksmuseum"},
			nil)
		requireNoError(t, err)

		// The reverse orientation is the same pair: the stored duplicate
		// still wins the dedupe.
		if res.Edges[0].UUID != "edge-rev" {
			t.Fatalf("resolved edge = %s, want the stored reverse-orientation duplicate edge-rev", res.Edges[0].UUID)
		}
	})

	t.Run("requested_endpoints_equal_keeps_self_loop_duplicate", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"","invalid_at":""}`
		store := env.store
		helperSeedNode(store, "node-obo", "Ouroboros", "self reference")
		helperSeedEdge(store, models.EntityEdge{
			UUID: "edge-obo-self", GroupID: testGroupID,
			SourceNodeUUID: "node-obo", TargetNodeUUID: "node-obo",
			Name: "SELF", Fact: "Ouroboros bites its tail",
			Episodes: []string{"ep-old"},
		})
		env.searcher.candidates = func(_ search.Method, _ search.Query, _ bool) ([]search.Candidate, error) {
			return []search.Candidate{{UUID: "edge-obo-self"}}, nil
		}
		node := models.EntityNode{UUID: "node-obo", GroupID: testGroupID, Name: "Ouroboros"}

		res, err := env.g.AddTriplet(t.Context(), node, node, models.EntityEdge{
			GroupID: testGroupID, Name: "SELF", Fact: "Ouroboros bites its tail",
			Episodes: []string{"ep-caller"},
		}, nil)
		requireNoError(t, err)

		// A requested a->a triplet dedupes onto the stored a->a fact: the
		// verbatim reuse keeps the stored edge with the added provenance.
		if res.Edges[0].UUID != "edge-obo-self" {
			t.Fatalf("resolved edge = %s, want the stored self-loop duplicate edge-obo-self", res.Edges[0].UUID)
		}
		if !slices.Contains(res.Edges[0].Episodes, "ep-caller") {
			t.Fatalf("the reused self-loop must carry the caller provenance, got %v", res.Edges[0].Episodes)
		}
	})
}

func TestRetrieveEpisodesFilters(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store

	seedWindowEpisode := func(uuid, groupID string, day int, source models.SourceKind) {
		validAt := helperTimeBase.Add(time.Duration(day) * 24 * time.Hour)
		store.mu.Lock()
		store.episodes[uuid] = models.EpisodicNode{
			UUID: uuid, GroupID: groupID, Name: fmt.Sprintf("name of %s", uuid),
			Source: source, Content: fmt.Sprintf("content of %s", uuid),
			ValidAt: validAt, CreatedAt: validAt.Add(time.Minute),
		}
		store.mu.Unlock()
	}
	seedWindowEpisode("ep-1", testGroupID, 5, models.SourceMessage)
	seedWindowEpisode("ep-2", testGroupID, 10, models.SourceText)
	seedWindowEpisode("ep-3", testGroupID, 15, models.SourceText)
	seedWindowEpisode("ep-4", testGroupID, 20, models.SourceText)
	seedWindowEpisode("ep-g2", "othergroup", 12, models.SourceText)
	helperSeedSaga(store, models.SagaNode{UUID: "saga-1", GroupID: testGroupID, Name: "the-saga", CreatedAt: helperTimeBase})
	helperSeedHasEpisodeEdge(store, "saga-1", "ep-1")
	helperSeedHasEpisodeEdge(store, "saga-1", "ep-2")

	day := func(n int) time.Time { return helperTimeBase.Add(time.Duration(n) * 24 * time.Hour) }
	end := func(n int) *time.Time { at := day(n); return &at }
	uuids := func(episodes []models.EpisodicNode) []string {
		out := make([]string, len(episodes))
		for i, episode := range episodes {
			out[i] = episode.UUID
		}
		return out
	}

	t.Run("upper_bound_chronological", func(t *testing.T) {
		t.Parallel()
		got, err := env.g.RetrieveEpisodes(t.Context(), EpisodeFilter{EndTime: end(15), GroupIDs: []string{testGroupID}})
		requireNoError(t, err)
		if want := []string{"ep-1", "ep-2", "ep-3"}; !slices.Equal(uuids(got), want) {
			t.Fatalf("episodes = %v, want %v in chronological order at or before the bound", uuids(got), want)
		}
	})

	t.Run("default_window_three", func(t *testing.T) {
		t.Parallel()
		got, err := env.g.RetrieveEpisodes(t.Context(), EpisodeFilter{EndTime: end(30), GroupIDs: []string{testGroupID}})
		requireNoError(t, err)
		if want := []string{"ep-2", "ep-3", "ep-4"}; !slices.Equal(uuids(got), want) {
			t.Fatalf("episodes = %v, want the newest three %v (nil LastN means the default window)", uuids(got), want)
		}
	})

	t.Run("last_n_within_bound", func(t *testing.T) {
		t.Parallel()
		lastN := 2
		got, err := env.g.RetrieveEpisodes(t.Context(), EpisodeFilter{LastN: &lastN, EndTime: end(15), GroupIDs: []string{testGroupID}})
		requireNoError(t, err)
		if want := []string{"ep-2", "ep-3"}; !slices.Equal(uuids(got), want) {
			t.Fatalf("episodes = %v, want %v: LastN takes the newest episodes at or before the bound", uuids(got), want)
		}
	})

	t.Run("source_filter", func(t *testing.T) {
		t.Parallel()
		message := models.SourceMessage
		got, err := env.g.RetrieveEpisodes(t.Context(), EpisodeFilter{EndTime: end(30), Source: &message, GroupIDs: []string{testGroupID}})
		requireNoError(t, err)
		if want := []string{"ep-1"}; !slices.Equal(uuids(got), want) {
			t.Fatalf("episodes = %v, want only the message episode %v", uuids(got), want)
		}
	})

	t.Run("saga_filter", func(t *testing.T) {
		t.Parallel()
		saga := "the-saga"
		message := models.SourceMessage
		got, err := env.g.RetrieveEpisodes(t.Context(), EpisodeFilter{EndTime: end(30), SagaID: &saga, Source: &message, GroupIDs: []string{testGroupID}})
		requireNoError(t, err)
		if want := []string{"ep-1"}; !slices.Equal(uuids(got), want) {
			t.Fatalf("episodes = %v, want the saga's message member %v", uuids(got), want)
		}
	})

	t.Run("groups_concatenate_in_order", func(t *testing.T) {
		t.Parallel()
		lastN := 10
		got, err := env.g.RetrieveEpisodes(t.Context(), EpisodeFilter{LastN: &lastN, EndTime: end(30), GroupIDs: []string{"othergroup", testGroupID}})
		requireNoError(t, err)
		if want := []string{"ep-g2", "ep-1", "ep-2", "ep-3", "ep-4"}; !slices.Equal(uuids(got), want) {
			t.Fatalf("episodes = %v, want per-group chronological lists concatenated in group order %v", uuids(got), want)
		}
	})

	t.Run("end_time_required", func(t *testing.T) {
		t.Parallel()
		_, err := env.g.RetrieveEpisodes(t.Context(), EpisodeFilter{})
		ge, ok := errors.AsType[*grapherr.Error](err)
		if err == nil || !ok || ge.Kind != grapherr.KindValidation {
			t.Fatalf("nil EndTime error kind = %+v, want Validation", err)
		}
	})

	t.Run("invalid_group_rejected", func(t *testing.T) {
		t.Parallel()
		_, err := env.g.RetrieveEpisodes(t.Context(), EpisodeFilter{EndTime: end(30), GroupIDs: []string{"bad group!"}})
		ge, ok := errors.AsType[*grapherr.Error](err)
		if err == nil || !ok || ge.Kind != grapherr.KindValidation {
			t.Fatalf("invalid group error kind = %+v, want Validation", err)
		}
	})
}

func TestGetNodesAndEdgesByEpisode(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store

	at := helperTimeBase.Add(time.Hour)
	helperSeedEpisode(store, "ep-content", at, "edge-1", "edge-2", "edge-missing")
	helperSeedNode(store, "node-a", "node-a", "summary a")
	helperSeedNode(store, "node-b", "node-b", "summary b")
	helperSeedMention(store, "ep-content", "node-a")
	helperSeedMention(store, "ep-content", "node-b")
	helperSeedEdge(store, models.EntityEdge{UUID: "edge-1", GroupID: testGroupID, SourceNodeUUID: "node-a", TargetNodeUUID: "node-b", Name: "E1", Fact: "one", Episodes: []string{"ep-content"}})
	helperSeedEdge(store, models.EntityEdge{UUID: "edge-2", GroupID: testGroupID, SourceNodeUUID: "node-b", TargetNodeUUID: "node-a", Name: "E2", Fact: "two", Episodes: []string{"ep-content"}})

	contents, err := env.g.GetNodesAndEdgesByEpisode(t.Context(), "ep-content")
	requireNoError(t, err)
	if len(contents.Edges) != 2 || contents.Edges[0].UUID != "edge-1" || contents.Edges[1].UUID != "edge-2" {
		t.Fatalf("edges = %+v, want the episode's two persisted edges in list order", contents.Edges)
	}
	if len(contents.Nodes) != 2 || contents.Nodes[0].UUID != "node-a" || contents.Nodes[1].UUID != "node-b" {
		t.Fatalf("nodes = %+v, want the two mentioned entities", contents.Nodes)
	}

	_, err = env.g.GetNodesAndEdgesByEpisode(t.Context(), "ep-nobody")
	requireQueryKind(t, err)
	if !strings.Contains(err.Error(), "ep-nobody") {
		t.Fatalf("the error must name the missing episode: %v", err)
	}
}

// TestRemoveEpisodeCollapsesDuplicateMentionRows pins the DISTINCT
// collapse behaviorally: the scripted seam returns one raw row per
// MENTIONS edge (no fake-side dedup), so duplicated MENTIONS edges reach
// the production consume path and must be collapsed there - one survivor
// rebuild, one save, one batch of exactly the distinct episodes.
func TestRemoveEpisodeCollapsesDuplicateMentionRows(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store

	helperSeedEpisode(store, "ep-removed", helperTimeBase)
	helperSeedNode(store, "node-solo", "Solo", "solo before")
	// Two MENTIONS edges from the removed episode duplicate the node row;
	// the edge count (not distinct episodes) keeps the node alive.
	helperSeedMention(store, "ep-removed", "node-solo")
	helperSeedMention(store, "ep-removed", "node-solo")
	for i := range 10 {
		uuid := fmt.Sprintf("ep-%02d", i)
		helperSeedEpisode(store, uuid, helperTimeBase.Add(time.Duration(i+2)*time.Hour))
		helperSeedMention(store, uuid, "node-solo")
	}
	// A duplicated MENTIONS edge on a surviving episode would double that
	// episode inside the rebuild input and push the distinct ten over the
	// batch boundary into a second batch.
	helperSeedMention(store, "ep-05", "node-solo")

	calls := 0
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "SummarizedEntities" || !strings.Contains(call.User, "Solo") {
			return "", false
		}
		calls++
		return `{"summaries":[{"name":"Solo","summary":"solo rebuilt"}]}`, true
	}

	requireNoError(t, env.g.RemoveEpisode(t.Context(), "ep-removed"))

	if calls != 1 {
		t.Fatalf("summary LLM calls = %d, want 1: ten distinct remaining episodes form exactly one batch", calls)
	}
	var prompt string
	for _, call := range env.llm.callList() {
		if call.Schema == "SummarizedEntities" && strings.Contains(call.User, "Solo") {
			prompt = call.User
		}
	}
	if count := strings.Count(prompt, "content of ep-05"); count != 1 {
		t.Fatalf("the duplicated episode must appear exactly once in the batch prompt, got %d", count)
	}
	if !strings.Contains(prompt, "content of ep-00") || !strings.Contains(prompt, "content of ep-09") {
		t.Fatal("the single batch must carry all ten distinct episodes")
	}
	order := store.writeOrder()
	entityWrites := 0
	for _, entry := range order {
		if entry == "entity" {
			entityWrites++
		}
	}
	if entityWrites != 1 {
		t.Fatalf("one survivor means exactly one rebuild save, entity writes = %d (order %v)", entityWrites, order)
	}
	node, ok := helperStoredNode(store, "node-solo")
	if !ok || node.Summary != "solo rebuilt" {
		t.Fatalf("survivor summary = %q ok=%v, want the rebuilt summary", node.Summary, ok)
	}
}

func TestBuildCommunitiesDelegates(t *testing.T) {
	t.Parallel()

	newBuildEnv := func(t *testing.T) *scriptedEnv {
		t.Helper()
		env := newScriptedEnv(t)
		// One isolated entity per group fakes a one-community build per
		// group; the community prompts are scripted statically.
		env.commQ.entities = []models.EntityNode{{
			UUID: "entity-1", GroupID: "_", Name: "Solo Entity",
			Summary: "summary of the solo entity", CreatedAt: helperTimeBase,
		}}
		env.store.mu.Lock()
		env.store.entities["entity-1"] = env.commQ.entities[0]
		env.store.mu.Unlock()
		env.llm.responses["Summary"] = `{"summary":"merged community summary"}`
		env.llm.responses["SummaryDescription"] = `{"description":"A community of related entities"}`
		return env
	}

	t.Run("nil_group_builds_default_scope", func(t *testing.T) {
		t.Parallel()
		env := newBuildEnv(t)
		communities, edges, err := env.g.BuildCommunities(t.Context(), nil)
		requireNoError(t, err)
		if got := helperRemovals(env.commQ); !slices.Equal(got, []string{"_"}) {
			t.Fatalf("a nil group list resolves to the whole graph (the default scope), removals = %v", got)
		}
		if len(communities) != 1 || len(edges) != 1 {
			t.Fatalf("communities = %d edges = %d, want one community with one membership", len(communities), len(edges))
		}
		if len(env.commStores.savedCommunities()) != 1 {
			t.Fatal("the built community must be saved")
		}
	})

	t.Run("empty_group_builds_default_scope", func(t *testing.T) {
		t.Parallel()
		env := newBuildEnv(t)
		_, _, err := env.g.BuildCommunities(t.Context(), []string{})
		requireNoError(t, err)
		if got := helperRemovals(env.commQ); !slices.Equal(got, []string{"_"}) {
			t.Fatalf("an empty group list behaves like nil, removals = %v", got)
		}
	})

	t.Run("multi_group_merges_in_order", func(t *testing.T) {
		t.Parallel()
		env := newBuildEnv(t)
		communities, _, err := env.g.BuildCommunities(t.Context(), []string{"groupone", "grouptwo"})
		requireNoError(t, err)
		if got := helperRemovals(env.commQ); !slices.Equal(got, []string{"groupone", "grouptwo"}) {
			t.Fatalf("each group rebuilds in list order, removals = %v", got)
		}
		if len(communities) != 2 {
			t.Fatalf("multi-group builds merge by concatenation, got %d communities, want 2", len(communities))
		}
	})

	t.Run("invalid_group_rejected", func(t *testing.T) {
		t.Parallel()
		env := newBuildEnv(t)
		_, _, err := env.g.BuildCommunities(t.Context(), []string{"validgroup", "bad group!"})
		ge, ok := errors.AsType[*grapherr.Error](err)
		if err == nil || !ok || ge.Kind != grapherr.KindValidation {
			t.Fatalf("invalid group error kind = %+v, want Validation", err)
		}
		if got := helperRemovals(env.commQ); len(got) != 0 {
			t.Fatalf("a rejected build touches nothing, removals = %v", got)
		}
	})
}

// viewScopedEntities serves one graph key's seeded nodes and mirrors the
// production repo's empty-list short-circuit. calls counts every invocation
// that passes the short-circuit (statement dispatches) - a different signal
// from the view resolutions the env below records.
type viewScopedEntities struct {
	nodes map[string]models.EntityNode // seeded nodes of this key only
	calls *int                         // incremented per non-short-circuited call
}

func (viewScopedEntities) SaveBatch(context.Context, []models.EntityNode) error {
	return nil // read-path fake: the save side is never exercised here
}

func (e viewScopedEntities) GetByUUIDs(_ context.Context, uuids []string) ([]models.EntityNode, error) {
	if len(uuids) == 0 {
		return nil, nil
	}
	if e.calls != nil {
		*e.calls++
	}
	var out []models.EntityNode
	for _, uuid := range uuids {
		if node, ok := e.nodes[uuid]; ok {
			out = append(out, node)
		}
	}
	return out, nil
}

// nodesByUUIDsEnv rides the scope binding with one fake entity store per
// graph key. queriedKeys records every scope resolution (the binding
// resolves the key even for an empty UUID list), while the fake's shared
// counter records statement dispatches (calls that passed the empty-list
// short-circuit). Only entities is replaced: every other operation set
// stays wired.
type nodesByUUIDsEnv struct {
	env         *scriptedEnv
	queriedKeys []string
	dispatches  int
}

func newNodesByUUIDsEnv(t *testing.T, nodesByKey map[string]map[string]models.EntityNode) *nodesByUUIDsEnv {
	t.Helper()
	scenario := &nodesByUUIDsEnv{env: newHelpersEnv(t)}
	scenario.env.wrapOpsGrouped(func(groupID *string, bundle scopedStorage) scopedStorage {
		key := scenario.env.root.View(groupID).GraphKey()
		scenario.queriedKeys = append(scenario.queriedKeys, key)
		bundle.entities = viewScopedEntities{nodes: nodesByKey[key], calls: &scenario.dispatches}
		return bundle
	})
	return scenario
}

func TestGetNodesByUUIDsScopedToRequestedGroup(t *testing.T) {
	t.Parallel()
	alice := models.EntityNode{
		UUID: "node-a", GroupID: "100200300", Name: "Alice",
		Summary: "summary of Alice", Labels: []string{"person"},
		Attributes: models.Attributes{"role": "admin"}, CreatedAt: helperTimeBase,
	}
	scenario := newNodesByUUIDsEnv(t, map[string]map[string]models.EntityNode{
		"100200300": {"node-a": alice},
		"999888777": {"node-x": {UUID: "node-x", GroupID: "999888777", Name: "Bob"}},
	})

	nodes, err := scenario.env.g.GetNodesByUUIDs(t.Context(), "100200300", []string{"node-a", "node-x"})
	requireNoError(t, err)
	if len(nodes) != 1 || !reflect.DeepEqual(nodes[0], alice) {
		t.Fatalf("nodes = %+v, want exactly the requested group's node-a with every field intact", nodes)
	}
	if want := []string{"100200300"}; !slices.Equal(scenario.queriedKeys, want) {
		t.Fatalf("graph keys resolved = %v, want one resolution on the requested group's own key only", scenario.queriedKeys)
	}
}

func TestGetNodesByUUIDsMissingUUIDsAreSimplyAbsent(t *testing.T) {
	t.Parallel()
	scenario := newNodesByUUIDsEnv(t, map[string]map[string]models.EntityNode{
		"100200300": {"node-a": {UUID: "node-a", GroupID: "100200300", Name: "Alice"}},
		"999888777": {"node-x": {UUID: "node-x", GroupID: "999888777", Name: "Bob"}},
	})

	nodes, err := scenario.env.g.GetNodesByUUIDs(t.Context(), "100200300", []string{"node-a", "node-missing"})
	requireNoError(t, err)
	if len(nodes) != 1 || nodes[0].UUID != "node-a" {
		t.Fatalf("partial result = %+v, want only the seeded node with no missing marker", nodes)
	}
	if len(scenario.queriedKeys) != 1 {
		t.Fatalf("a partial result must not trigger a second lookup, graph keys resolved = %v", scenario.queriedKeys)
	}

	// Every requested UUID lives only under the other group's key: the
	// result is empty, the error stays nil, and no unscoped retry runs.
	nodes, err = scenario.env.g.GetNodesByUUIDs(t.Context(), "100200300", []string{"node-x"})
	requireNoError(t, err)
	if len(nodes) != 0 {
		t.Fatalf("all-foreign request returned %+v, want an empty result with a nil error", nodes)
	}
	if want := []string{"100200300", "100200300"}; !slices.Equal(scenario.queriedKeys, want) {
		t.Fatalf("graph keys resolved = %v, want each call to touch only its own group's key", scenario.queriedKeys)
	}
}

func TestGetNodesByUUIDsEmptyListNoDispatch(t *testing.T) {
	t.Parallel()
	scenario := newNodesByUUIDsEnv(t, map[string]map[string]models.EntityNode{
		"100200300": {"node-a": {UUID: "node-a", GroupID: "100200300", Name: "Alice"}},
	})

	nodes, err := scenario.env.g.GetNodesByUUIDs(t.Context(), "100200300", []string{})
	requireNoError(t, err)
	if len(nodes) != 0 {
		t.Fatalf("empty request returned %+v, want an empty result", nodes)
	}
	// The wrapper resolves the view before dispatching (one resolution),
	// while the fake mirrors the production empty-list short-circuit: zero
	// statement dispatches.
	if want := []string{"100200300"}; !slices.Equal(scenario.queriedKeys, want) {
		t.Fatalf("graph keys resolved = %v, want exactly one view resolution", scenario.queriedKeys)
	}
	if scenario.dispatches != 0 {
		t.Fatalf("statement dispatches = %d, want zero on an empty UUID list", scenario.dispatches)
	}
}

func TestGetNodesByUUIDsInvalidGroupRejected(t *testing.T) {
	t.Parallel()
	scenario := newNodesByUUIDsEnv(t, map[string]map[string]models.EntityNode{
		"100200300": {"node-a": {UUID: "node-a", GroupID: "100200300", Name: "Alice"}},
	})

	nodes, err := scenario.env.g.GetNodesByUUIDs(t.Context(), "chat group!", []string{"node-a"})
	if err == nil || len(nodes) != 0 {
		t.Fatalf("an invalid group ID must fail with no nodes, got %+v / %v", nodes, err)
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindValidation {
		t.Fatalf("invalid group error kind = %+v, want Validation", err)
	}
	if !strings.Contains(err.Error(), "chat group!") {
		t.Fatalf("the error must name the rejected group ID: %v", err)
	}
	if len(scenario.queriedKeys) != 0 {
		t.Fatalf("a rejected group ID resolves no view, graph keys resolved = %v", scenario.queriedKeys)
	}
}

func TestRebuildSummaryZeroRemainingKeepsPrior(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name  string
		prior string
		want  summaryOutcome
	}{
		{name: "non-empty prior summary is kept", prior: "prior summary content", want: summaryOutcomeKeptPrior},
		{name: "empty prior summary reports complete", prior: "", want: summaryOutcomeComplete},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newHelpersEnv(t)
			store := env.store
			helperSeedEpisode(store, "ep-removed", helperTimeBase)
			node := helperSeedNode(store, "node-a", "node-a", tc.prior)
			helperSeedMention(store, "ep-removed", "node-a")

			counting := &countingEmbedder{inner: env.emb}
			env.emb = counting
			env.rebuild(*env.baseConfig())

			outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
			requireNoError(t, err)
			if outcome != tc.want {
				t.Fatalf("outcome = %v, want %v", outcome, tc.want)
			}
			if node.Summary != tc.prior {
				t.Fatalf("summary = %q, want the prior summary byte-identical", node.Summary)
			}
			if schemas := env.llm.schemaOrder(); slices.Contains(schemas, "SummarizedEntities") {
				t.Fatalf("a zero-episode survivor must not call the summarizer, got calls %v", schemas)
			}
			if counting.calls != 0 {
				t.Fatalf("a zero-episode survivor must not embed, got %d calls", counting.calls)
			}
			if order := store.writeOrder(); slices.Contains(order, "entity") {
				t.Fatalf("a zero-episode survivor must not be saved, got write order %v", order)
			}
		})
	}
}

// helperSeedEpisodeWithContent seeds an episode whose stored body is the
// given text verbatim, including a blank one for fixtures that model
// episodes stored without content.
func helperSeedEpisodeWithContent(store *recordingStores, uuid string, validAt time.Time, content string) {
	helperSeedEpisode(store, uuid, validAt)
	store.mu.Lock()
	episode := store.episodes[uuid]
	episode.Content = content
	store.episodes[uuid] = episode
	store.mu.Unlock()
}

func TestRebuildSummaryPreflightRejectsBlankEpisodeBody(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		content string
	}{
		{name: "absent body", content: ""},
		{name: "whitespace-only body", content: " \n\t "},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newHelpersEnv(t)
			store := env.store
			node := helperSeedNode(store, "node-a", "node-a", "prior summary of node-a")
			helperSeedEpisodeWithContent(store, "ep-ok", helperTimeBase, "content of ep-ok")
			helperSeedEpisodeWithContent(store, "ep-blank", helperTimeBase.Add(time.Hour), tc.content)
			helperSeedMention(store, "ep-ok", "node-a")
			helperSeedMention(store, "ep-blank", "node-a")

			counting := &countingEmbedder{inner: env.emb}
			env.emb = counting
			env.rebuild(*env.baseConfig())

			outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
			if outcome != summaryOutcomeIncomplete {
				t.Fatalf("outcome = %v, want incomplete", outcome)
			}
			requireQueryKind(t, err)
			if !strings.Contains(err.Error(), "ep-blank") {
				t.Fatalf("the error must name the empty episode, got %v", err)
			}
			if strings.Contains(err.Error(), "content of ep-ok") {
				t.Fatalf("the error must not carry episode text, got %v", err)
			}
			if schemas := env.llm.schemaOrder(); slices.Contains(schemas, "SummarizedEntities") {
				t.Fatalf("a preflight failure must not call the summarizer, got %v", schemas)
			}
			if counting.calls != 0 {
				t.Fatalf("a preflight failure must not embed, got %d calls", counting.calls)
			}
			if slices.Contains(store.writeOrder(), "entity") {
				t.Fatalf("a preflight failure must not save, got %v", store.writeOrder())
			}
			stored, ok := helperStoredNode(store, "node-a")
			if !ok || stored.Summary != "prior summary of node-a" {
				t.Fatalf("stored summary = %q ok=%v, want the prior summary byte-identical", stored.Summary, ok)
			}
			if node.Summary != "prior summary of node-a" {
				t.Fatalf("in-memory summary = %q, want it untouched", node.Summary)
			}
		})
	}

	t.Run("first blank in effective-time order is named", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		node := helperSeedNode(store, "node-a", "node-a", "prior summary of node-a")
		// Seeded late first on purpose: the report must follow effective
		// time, not insertion order.
		helperSeedEpisodeWithContent(store, "ep-late-blank", helperTimeBase.Add(2*time.Hour), "  ")
		helperSeedEpisodeWithContent(store, "ep-early-blank", helperTimeBase.Add(time.Hour), "")
		helperSeedMention(store, "ep-late-blank", "node-a")
		helperSeedMention(store, "ep-early-blank", "node-a")

		outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
		if outcome != summaryOutcomeIncomplete {
			t.Fatalf("outcome = %v, want incomplete", outcome)
		}
		requireQueryKind(t, err)
		if !strings.Contains(err.Error(), "ep-early-blank") {
			t.Fatalf("the error must name the earliest blank episode, got %v", err)
		}
	})
}

// summaryBatchResponder scripts per-batch summary responses for one node
// name and counts the calls, so a test can drive a multi-batch rebuild.
// It runs on a worker goroutine: never call t.Fatal from inside it.
type summaryBatchResponder struct {
	mu     sync.Mutex
	name   string
	calls  int
	answer func(call int) string
}

func (r *summaryBatchResponder) respond(call llmCall) (string, bool) {
	if call.Schema != "SummarizedEntities" || !strings.Contains(call.User, r.name) {
		return "", false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.calls++
	return r.answer(r.calls), true
}

func (r *summaryBatchResponder) count() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.calls
}

// seedRebuildSurvivor seeds one node with the given prior summary and the
// given number of remaining mentioning episodes, all with stored bodies.
func seedRebuildSurvivor(store *recordingStores, prior string, episodes int) models.EntityNode {
	const nodeUUID = "node-a"
	node := helperSeedNode(store, nodeUUID, nodeUUID, prior)
	for i := range episodes {
		uuid := fmt.Sprintf("%s-ep-%02d", nodeUUID, i)
		helperSeedEpisode(store, uuid, helperTimeBase.Add(time.Duration(i+1)*time.Hour))
		helperSeedMention(store, uuid, nodeUUID)
	}
	return node
}

// TestRebuildSummaryBatchPolicy covers every non-skip batch outcome.
func TestRebuildSummaryBatchPolicy(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name     string
		episodes int
		answer   func(call int) string
	}{
		{name: "unmatched-only result", episodes: 2, answer: func(int) string {
			return `{"summaries":[{"name":"someone-else","summary":"text"}]}`
		}},
		{name: "empty array after text exists", episodes: 11, answer: func(call int) string {
			// The first batch lands text, so the empty second batch is an
			// absent match, not a licensed skip.
			if call == 1 {
				return `{"summaries":[{"name":"node-a","summary":"first batch text"}]}`
			}
			return `{"summaries":[]}`
		}},
		{name: "parser-skipped entry while the candidate is empty", episodes: 2, answer: func(int) string {
			return `{"summaries":[{"name":"node-a"}]}`
		}},
		{name: "matched but empty summary", episodes: 2, answer: func(int) string {
			return `{"summaries":[{"name":"node-a","summary":""}]}`
		}},
		{name: "matched but whitespace summary", episodes: 2, answer: func(int) string {
			return `{"summaries":[{"name":"node-a","summary":"   "}]}`
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newHelpersEnv(t)
			store := env.store
			node := seedRebuildSurvivor(store, "prior summary of node-a", tc.episodes)
			env.llm.respond = (&summaryBatchResponder{name: "node-a", answer: tc.answer}).respond

			outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
			if outcome != summaryOutcomeIncomplete {
				t.Fatalf("outcome = %v, want incomplete", outcome)
			}
			ge := requireValidationError(t, err)
			if !strings.Contains(ge.Error(), "node-a") {
				t.Fatalf("the error must name the node, got %v", err)
			}
			if slices.Contains(store.writeOrder(), "entity") {
				t.Fatalf("a failed batch must not save, got %v", store.writeOrder())
			}
			stored, ok := helperStoredNode(store, "node-a")
			if !ok || stored.Summary != "prior summary of node-a" {
				t.Fatalf("stored summary = %q ok=%v, want the prior summary", stored.Summary, ok)
			}
		})
	}
}

// TestRebuildSummaryLicensedSkip pins the all-batches-skip outcome: the
// node keeps its prior text without any embedding or save, and an empty
// prior reports nothing to refresh.
func TestRebuildSummaryLicensedSkip(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name  string
		prior string
		want  summaryOutcome
	}{
		{name: "non-empty prior stays stale-kept", prior: "prior summary of node-a", want: summaryOutcomeKeptPrior},
		{name: "empty prior reports complete", prior: "", want: summaryOutcomeComplete},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newHelpersEnv(t)
			store := env.store
			counting := &countingEmbedder{inner: env.emb}
			env.emb = counting
			env.rebuild(*env.baseConfig())
			node := seedRebuildSurvivor(store, tc.prior, 12)
			responder := &summaryBatchResponder{name: "node-a", answer: func(int) string {
				return `{"summaries":[]}`
			}}
			env.llm.respond = responder.respond

			outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
			requireNoError(t, err)
			if outcome != tc.want {
				t.Fatalf("outcome = %v, want %v", outcome, tc.want)
			}
			if got := responder.count(); got != 2 {
				t.Fatalf("summary batches = %d, want 2", got)
			}
			if counting.calls != 0 {
				t.Fatalf("a licensed skip must not embed, got %d calls", counting.calls)
			}
			if slices.Contains(store.writeOrder(), "entity") {
				t.Fatalf("a licensed skip must not save, got %v", store.writeOrder())
			}
			stored, ok := helperStoredNode(store, "node-a")
			if !ok || stored.Summary != tc.prior {
				t.Fatalf("stored summary = %q ok=%v, want %q", stored.Summary, ok, tc.prior)
			}
		})
	}
}

// TestRebuildSummaryFirstBatchEmptyThenSummarizes pins the skip as a
// continue, not a failure: a later batch still supplies the text.
func TestRebuildSummaryFirstBatchEmptyThenSummarizes(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	node := seedRebuildSurvivor(store, "prior summary of node-a", 12)
	responder := &summaryBatchResponder{name: "node-a", answer: func(call int) string {
		if call == 1 {
			return `{"summaries":[]}`
		}
		return `{"summaries":[{"name":"node-a","summary":"second batch text"}]}`
	}}
	env.llm.respond = responder.respond

	outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
	requireNoError(t, err)
	if outcome != summaryOutcomeComplete {
		t.Fatalf("outcome = %v, want complete", outcome)
	}
	if got := responder.count(); got != 2 {
		t.Fatalf("summary batches = %d, want 2", got)
	}
	if node.Summary != "second batch text" {
		t.Fatalf("in-memory summary = %q, want the second batch text", node.Summary)
	}
}

// TestRebuildSummaryLastMatchingEntryWins pins the fold's last-match
// semantics: a later entry overwrites an earlier one, and a blank last
// match fails instead of storing the earlier text.
func TestRebuildSummaryLastMatchingEntryWins(t *testing.T) {
	t.Parallel()

	t.Run("last matching entry wins", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		node := seedRebuildSurvivor(store, "prior summary of node-a", 2)
		env.llm.respond = (&summaryBatchResponder{name: "node-a", answer: func(int) string {
			return `{"summaries":[{"name":"node-a","summary":"first entry"},{"name":"NODE-A","summary":"last entry"}]}`
		}}).respond

		outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
		requireNoError(t, err)
		if outcome != summaryOutcomeComplete {
			t.Fatalf("outcome = %v, want complete", outcome)
		}
		if node.Summary != "last entry" {
			t.Fatalf("in-memory summary = %q, want the last matching entry", node.Summary)
		}
	})

	t.Run("blank last matching entry fails", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		node := seedRebuildSurvivor(store, "prior summary of node-a", 2)
		env.llm.respond = (&summaryBatchResponder{name: "node-a", answer: func(int) string {
			return `{"summaries":[{"name":"node-a","summary":"first entry"},{"name":"node-a","summary":""}]}`
		}}).respond

		outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
		if outcome != summaryOutcomeIncomplete {
			t.Fatalf("outcome = %v, want incomplete", outcome)
		}
		_ = requireValidationError(t, err)
	})
}

// TestRebuildSummaryStopsAtFirstFailedBatch pins the failure ordering: the
// rebuild returns on the first bad batch and never asks for a later one.
func TestRebuildSummaryStopsAtFirstFailedBatch(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	node := seedRebuildSurvivor(store, "prior summary of node-a", 12)
	responder := &summaryBatchResponder{name: "node-a", answer: func(call int) string {
		if call == 1 {
			return `{"summaries":[{"name":"node-a","summary":"first batch text"}]}`
		}
		return `{"summaries":[{"name":"other","summary":"x"}]}`
	}}
	env.llm.respond = responder.respond

	outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
	if outcome != summaryOutcomeIncomplete {
		t.Fatalf("outcome = %v, want incomplete", outcome)
	}
	_ = requireValidationError(t, err)
	if got := responder.count(); got != 2 {
		t.Fatalf("summary batches = %d, want the rebuild to stop at 2", got)
	}
}

// TestRebuildSummaryParseAndModelErrorsKeepKind pins that the node
// annotation does not reclassify a parser or model failure.
func TestRebuildSummaryParseAndModelErrorsKeepKind(t *testing.T) {
	t.Parallel()

	t.Run("malformed summaries shape stays validation", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		node := seedRebuildSurvivor(store, "prior summary of node-a", 2)
		env.llm.responses["SummarizedEntities"] = `{"summaries":{}}`

		outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
		if outcome != summaryOutcomeIncomplete {
			t.Fatalf("outcome = %v, want incomplete", outcome)
		}
		ge := requireValidationError(t, err)
		if !strings.Contains(err.Error(), "node-a") {
			t.Fatalf("the error must name the node, got %v", ge)
		}
	})

	t.Run("model failure stays transport", func(t *testing.T) {
		t.Parallel()
		env := newHelpersEnv(t)
		store := env.store
		node := seedRebuildSurvivor(store, "prior summary of node-a", 2)
		env.llm.fail = func(call llmCall, _ int) error {
			if call.Schema == "SummarizedEntities" {
				return grapherr.NewTransportError("scripted-llm", errors.New("connection reset"))
			}
			return nil
		}

		outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
		if outcome != summaryOutcomeIncomplete {
			t.Fatalf("outcome = %v, want incomplete", outcome)
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindTransport {
			t.Fatalf("error = %v, want the transport kind preserved", err)
		}
		if !strings.Contains(err.Error(), "node-a") {
			t.Fatalf("the error must name the node, got %v", ge)
		}
	})
}

// TestRebuildSummarySuccessSavesOnceAndAssigns drives two batches over one
// survivor and pins the success contract: one save, the final batch's text,
// one embedding regeneration, and the node updated only after the save.
func TestRebuildSummarySuccessSavesOnceAndAssigns(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	node := helperSeedNode(store, "node-a", "node-a", "prior summary of node-a")
	for i := range 11 {
		uuid := fmt.Sprintf("ep-%02d", i)
		helperSeedEpisode(store, uuid, helperTimeBase.Add(time.Duration(i+1)*time.Hour))
		helperSeedMention(store, uuid, "node-a")
	}
	responder := &summaryBatchResponder{name: "node-a", answer: func(call int) string {
		if call == 1 {
			return `{"summaries":[{"name":"node-a","summary":"first batch text"}]}`
		}
		return `{"summaries":[{"name":"node-a","summary":"second batch text"}]}`
	}}
	env.llm.respond = responder.respond
	counting := &countingEmbedder{inner: env.emb}
	env.emb = counting
	env.rebuild(*env.baseConfig())

	outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
	requireNoError(t, err)
	if outcome != summaryOutcomeComplete {
		t.Fatalf("outcome = %v, want complete", outcome)
	}
	if got := responder.count(); got != 2 {
		t.Fatalf("summary calls = %d, want 2 (eleven episodes over batches of ten)", got)
	}
	if counting.calls != 1 {
		t.Fatalf("embedding calls = %d, want exactly 1 name regeneration", counting.calls)
	}
	if got := entityWriteCount(store); got != 1 {
		t.Fatalf("node saves = %d, want exactly 1, order %v", got, store.writeOrder())
	}
	stored, ok := helperStoredNode(store, "node-a")
	if !ok || stored.Summary != "second batch text" {
		t.Fatalf("stored summary = %q ok=%v, want the final batch's text", stored.Summary, ok)
	}
	if stored.NameEmbedding == nil {
		t.Fatal("the saved node must carry a regenerated name embedding")
	}
	if node.Summary != "second batch text" || node.NameEmbedding == nil {
		t.Fatalf("the caller's node must carry the saved state, got summary %q embedding %v", node.Summary, node.NameEmbedding)
	}
}

func entityWriteCount(store *recordingStores) int {
	writes := 0
	for _, entry := range store.writeOrder() {
		if entry == "entity" {
			writes++
		}
	}
	return writes
}

// TestRebuildSummaryEmbeddingFailureLeavesNodeUntouched pins the embedding
// failure before the save dispatch: nothing is persisted and the caller's
// node keeps the state it arrived with.
func TestRebuildSummaryEmbeddingFailureLeavesNodeUntouched(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	node := seedRebuildSurvivor(store, "prior summary of node-a", 2)
	env.llm.respond = (&summaryBatchResponder{name: "node-a", answer: func(int) string {
		return `{"summaries":[{"name":"node-a","summary":"rebuilt summary of node-a"}]}`
	}}).respond
	env.emb.(*fakeEmbedder).fail = func([]string) error {
		return errors.New("scripted embedding failure")
	}

	outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
	if outcome != summaryOutcomeIncomplete {
		t.Fatalf("outcome = %v, want incomplete", outcome)
	}
	if err == nil {
		t.Fatal("an embedding failure must surface an error")
	}
	if got := entityWriteCount(store); got != 0 {
		t.Fatalf("an embedding failure must dispatch no save, got %d entity writes (order %v)", got, store.writeOrder())
	}
	if node.Summary != "prior summary of node-a" {
		t.Fatalf("in-memory summary = %q, want the prior summary", node.Summary)
	}
	if node.NameEmbedding != nil {
		t.Fatal("the failed refresh must not publish an embedding to the caller's node")
	}
	stored, ok := helperStoredNode(store, "node-a")
	if !ok || stored.Summary != "prior summary of node-a" {
		t.Fatalf("stored summary = %q ok=%v, want the prior summary", stored.Summary, ok)
	}
}

// TestRebuildSummarySaveFailureLeavesNodeUntouched pins the rejected save:
// the store records nothing and the caller's node keeps the prior state.
func TestRebuildSummarySaveFailureLeavesNodeUntouched(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	store := env.store
	node := seedRebuildSurvivor(store, "prior summary of node-a", 2)
	env.llm.respond = (&summaryBatchResponder{name: "node-a", answer: func(int) string {
		return `{"summaries":[{"name":"node-a","summary":"rebuilt summary of node-a"}]}`
	}}).respond
	env.wrapOps(func(bundle scopedStorage) scopedStorage {
		bundle.entities = failingEntitySaves{
			nodeRepoAdapter: nodeRepoAdapter{store},
			rejectErr:       grapherr.NewTransportError("scripted-entity-save", errors.New("connection reset")),
		}
		return bundle
	})

	outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
	if outcome != summaryOutcomeIncomplete {
		t.Fatalf("outcome = %v, want incomplete", outcome)
	}
	if err == nil {
		t.Fatal("a rejected save must surface an error")
	}
	if got := entityWriteCount(store); got != 0 {
		t.Fatalf("a rejected save records nothing, got %d entity writes (order %v)", got, store.writeOrder())
	}
	if node.Summary != "prior summary of node-a" {
		t.Fatalf("in-memory summary = %q, want the prior summary", node.Summary)
	}
	if node.NameEmbedding != nil {
		t.Fatal("a rejected save must not publish an embedding to the caller's node")
	}
	stored, ok := helperStoredNode(store, "node-a")
	if !ok || stored.Summary != "prior summary of node-a" {
		t.Fatalf("stored summary = %q ok=%v, want the prior summary", stored.Summary, ok)
	}
}

// TestRebuildNodeSummaryAfterRemovalRestoresPrior pins the unscoped
// wrapper's posture across every failure class: the caller's node keeps the
// prior summary in memory, and a lost acknowledgement is not reported as
// unchanged storage because the write may have landed.
func TestRebuildNodeSummaryAfterRemovalRestoresPrior(t *testing.T) {
	t.Parallel()

	const (
		prior     = "prior summary of node-a"
		candidate = "rebuilt summary of node-a"
	)

	cases := []struct {
		name string
		// prepare installs the failure under test after the fixture is seeded.
		prepare func(env *scriptedEnv, store *recordingStores)
		// saveLanded marks the lost-acknowledgement class, where the write
		// reached the store before the error surfaced.
		saveLanded bool
	}{
		{name: "model failure", prepare: func(env *scriptedEnv, _ *recordingStores) {
			env.llm.fail = func(call llmCall, _ int) error {
				if call.Schema == "SummarizedEntities" {
					return grapherr.QueryError("scripted-llm", errors.New("summary generation failed"))
				}
				return nil
			}
		}},
		{name: "embedding failure", prepare: func(env *scriptedEnv, _ *recordingStores) {
			env.emb.(*fakeEmbedder).fail = func([]string) error {
				return errors.New("scripted embedding failure")
			}
		}},
		{name: "rejected save", prepare: func(env *scriptedEnv, store *recordingStores) {
			env.wrapOps(func(bundle scopedStorage) scopedStorage {
				bundle.entities = failingEntitySaves{
					nodeRepoAdapter: nodeRepoAdapter{store},
					rejectErr:       grapherr.NewTransportError("scripted-entity-save", errors.New("connection reset")),
				}
				return bundle
			})
		}},
		{name: "lost acknowledgement", saveLanded: true, prepare: func(env *scriptedEnv, store *recordingStores) {
			env.wrapOps(func(bundle scopedStorage) scopedStorage {
				bundle.entities = failingEntitySaves{
					nodeRepoAdapter: nodeRepoAdapter{store},
					lostAckErr:      grapherr.NewTransportError("scripted-entity-save", errors.New("connection reset")),
				}
				return bundle
			})
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newHelpersEnv(t)
			store := env.store
			node := seedRebuildSurvivor(store, prior, 2)
			env.llm.respond = (&summaryBatchResponder{name: "node-a", answer: func(int) string {
				return fmt.Sprintf(`{"summaries":[{"name":"node-a","summary":%q}]}`, candidate)
			}}).respond
			tc.prepare(env, store)

			env.g.rebuildNodeSummaryAfterRemoval(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")

			if node.Summary != prior {
				t.Fatalf("in-memory summary = %q, want the prior summary restored", node.Summary)
			}
			if node.NameEmbedding != nil {
				t.Fatal("a failed refresh must not publish an embedding to the caller's node")
			}
			stored, ok := helperStoredNode(store, "node-a")
			if !ok {
				t.Fatal("the store must still hold the node")
			}
			if tc.saveLanded {
				if stored.Summary != candidate {
					t.Fatalf("the lost save landed, so the store must carry %q, got %q", candidate, stored.Summary)
				}
				if got := entityWriteCount(store); got != 1 {
					t.Fatalf("the lost save dispatched once, got %d entity writes (order %v)", got, store.writeOrder())
				}
				return
			}
			if stored.Summary != prior {
				t.Fatalf("storage must keep the prior summary, got %q", stored.Summary)
			}
			if got := entityWriteCount(store); got != 0 {
				t.Fatalf("a failure before the save dispatch records no entity write, got %d (order %v)", got, store.writeOrder())
			}
		})
	}
}

// TestRebuildSummaryLaterBatchFailuresStop drives twelve remaining episodes
// so a valid first batch precedes a failing second one, and pins that no
// later batch runs and nothing is saved.
func TestRebuildSummaryLaterBatchFailuresStop(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name     string
		response string
	}{
		{name: "empty list", response: `{"summaries":[]}`},
		{name: "empty string summary", response: `{"summaries":[{"name":"node-a","summary":""}]}`},
		{name: "whitespace summary", response: `{"summaries":[{"name":"node-a","summary":"   "}]}`},
		{name: "non-matching name", response: `{"summaries":[{"name":"someone-else","summary":"text"}]}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newHelpersEnv(t)
			store := env.store
			node := seedRebuildSurvivor(store, "prior summary of node-a", 12)

			responder := &summaryBatchResponder{name: "node-a", answer: func(call int) string {
				if call == 1 {
					return `{"summaries":[{"name":"node-a","summary":"first batch text"}]}`
				}
				return tc.response
			}}
			env.llm.respond = responder.respond

			outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "ep-removed")
			if outcome != summaryOutcomeIncomplete {
				t.Fatalf("outcome = %v, want incomplete", outcome)
			}
			_ = requireValidationError(t, err)
			if got := responder.count(); got != 2 {
				t.Fatalf("summary calls = %d, want 2: later batches must not run", got)
			}
			if entitySaveCount(env) != 0 {
				t.Fatalf("a failed rebuild must not save, order %v", store.writeOrder())
			}
			stored, ok := helperStoredNode(store, "node-a")
			if !ok || stored.Summary != "prior summary of node-a" {
				t.Fatalf("stored summary = %q ok=%v, want the prior summary byte-identical", stored.Summary, ok)
			}
			if node.Summary != "prior summary of node-a" {
				t.Fatalf("in-memory summary = %q, want it untouched", node.Summary)
			}
		})
	}
}
