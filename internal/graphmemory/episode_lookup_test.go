package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// keyEpisodes serves one graph key's seeded episodes. The nil-embedded
// interface makes any call outside GetByUUIDs panic loudly, and calls
// mirrors the production repo's empty-list short-circuit: only a
// non-empty list counts as a statement dispatch.
type keyEpisodes struct {
	episodesStore
	episodes map[string]models.EpisodicNode
	calls    *int
}

func (k keyEpisodes) GetByUUIDs(_ context.Context, uuids []string) ([]models.EpisodicNode, error) {
	if len(uuids) == 0 {
		return nil, nil
	}
	if k.calls != nil {
		*k.calls++
	}
	// One row per requested UUID, duplicates included: the engine-side
	// collapse is what keeps the later legs single-shaped.
	var out []models.EpisodicNode
	for _, uuid := range uuids {
		if episode, ok := k.episodes[uuid]; ok {
			out = append(out, episode)
		}
	}
	return out, nil
}

// keyEdges is keyEpisodes' edge-store counterpart over GetEntityEdgeByUUIDs.
type keyEdges struct {
	edgesStore
	edges map[string]models.EntityEdge
	calls *int
}

func (k keyEdges) GetEntityEdgeByUUIDs(_ context.Context, uuids []string) ([]models.EntityEdge, error) {
	if len(uuids) == 0 {
		return nil, nil
	}
	if k.calls != nil {
		*k.calls++
	}
	var out []models.EntityEdge
	for _, uuid := range uuids {
		if edge, ok := k.edges[uuid]; ok {
			out = append(out, edge)
		}
	}
	return out, nil
}

// failingEpisodes fails the batch episode read before delegating to the
// wired store, so a scenario can prove a genuine storage failure is never
// mistaken for absence.
type failingEpisodes struct {
	episodesStore
	fail func(uuids []string) error
}

func (f failingEpisodes) GetByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error) {
	if err := f.fail(uuids); err != nil {
		return nil, err
	}
	return f.episodesStore.GetByUUIDs(ctx, uuids)
}

// failingEntityEdges fails the batch edge read before delegating to the
// wired store. Named differently from the before-persist fake because both
// live in this package's test scope.
type failingEntityEdges struct {
	edgesStore
	fail func(uuids []string) error
}

func (f failingEntityEdges) GetEntityEdgeByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error) {
	if err := f.fail(uuids); err != nil {
		return nil, err
	}
	return f.edgesStore.GetEntityEdgeByUUIDs(ctx, uuids)
}

// scopedQueries combines the scripted queries seam with the episode-helper
// operations, embedding the INTERFACE (not the concrete helper) so a
// recording or failing wrapper installed as the embedded value wins the
// mentionedNodes dispatch.
type scopedQueries struct {
	*fakeQueries
	episodeHelpers
}

// recordingMentions records every mentionedNodes invocation and optionally
// fails it before delegating to the shared-store implementation.
type recordingMentions struct {
	episodeHelpers
	mu     sync.Mutex
	calls  [][]string
	failOn func(uuids []string) error
}

func (r *recordingMentions) mentionedNodes(ctx context.Context, view *driver.GraphView, uuids []string) ([]models.EntityNode, error) {
	r.mu.Lock()
	r.calls = append(r.calls, slices.Clone(uuids))
	r.mu.Unlock()
	if r.failOn != nil {
		if err := r.failOn(uuids); err != nil {
			return nil, err
		}
	}
	return r.episodeHelpers.mentionedNodes(ctx, view, uuids)
}

func (r *recordingMentions) recordedCalls() [][]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.calls)
}

// scopedEpisodeLookup rides the reposFor seam with one episode and one
// edge store per graph key and records every view resolution, while a
// recordingMentions wrapper rides the queries seam so the MENTIONS
// traversal's inputs stay observable. Mentioned entities still resolve
// through the shared recording store: mentions and entity nodes are seeded
// there with the helper seeds.
type scopedEpisodeLookup struct {
	env          *scriptedEnv
	rec          *recordingMentions
	episodes     map[string]map[string]models.EpisodicNode
	edges        map[string]map[string]models.EntityEdge
	queriedKeys  []string
	episodeReads int
	edgeReads    int
}

func newScopedEpisodeLookup(t *testing.T) *scopedEpisodeLookup {
	t.Helper()
	env := newScriptedEnv(t)
	scenario := &scopedEpisodeLookup{
		env:      env,
		episodes: map[string]map[string]models.EpisodicNode{},
		edges:    map[string]map[string]models.EntityEdge{},
	}
	scenario.rec = &recordingMentions{episodeHelpers: newFakeEpisodeHelpers(env.store)}
	env.g.queries = scopedQueries{fakeQueries: env.queries, episodeHelpers: scenario.rec}
	env.g.reposFor = func(view *driver.GraphView) repoBundle {
		scenario.queriedKeys = append(scenario.queriedKeys, view.GraphKey())
		return repoBundle{
			episodes: keyEpisodes{episodes: scenario.episodes[view.GraphKey()], calls: &scenario.episodeReads},
			edges:    keyEdges{edges: scenario.edges[view.GraphKey()], calls: &scenario.edgeReads},
		}
	}
	return scenario
}

func (s *scopedEpisodeLookup) seedEpisode(key, uuid string, entityEdges ...string) {
	if s.episodes[key] == nil {
		s.episodes[key] = map[string]models.EpisodicNode{}
	}
	s.episodes[key][uuid] = models.EpisodicNode{
		UUID:        uuid,
		GroupID:     key,
		Name:        fmt.Sprintf("name of %s", uuid),
		Source:      models.SourceText,
		Content:     fmt.Sprintf("content of %s", uuid),
		ValidAt:     helperTimeBase,
		CreatedAt:   helperTimeBase,
		EntityEdges: entityEdges,
	}
}

func (s *scopedEpisodeLookup) seedEdge(key string, edge models.EntityEdge) {
	if s.edges[key] == nil {
		s.edges[key] = map[string]models.EntityEdge{}
	}
	s.edges[key][edge.UUID] = edge
}

func TestGetNodesAndEdgesByEpisodeUUIDsUnionAndDedup(t *testing.T) {
	t.Parallel()

	scenario := newScopedEpisodeLookup(t)
	scenario.seedEpisode("100200300", "ep-1", "edge-1", "edge-2")
	scenario.seedEpisode("100200300", "ep-2", "edge-1", "edge-3")
	scenario.seedEdge("100200300", models.EntityEdge{
		UUID: "edge-1", GroupID: "100200300", Name: "works at",
		Fact: "Lin works at Vondelpark", CreatedAt: helperTimeBase,
	})
	scenario.seedEdge("100200300", models.EntityEdge{
		UUID: "edge-2", GroupID: "100200300", Name: "parked at",
		Fact: "the bicycle is parked at Vondelpark", CreatedAt: helperTimeBase,
		InvalidAt: new(helperTimeBase),
	})
	scenario.seedEdge("100200300", models.EntityEdge{
		UUID: "edge-3", GroupID: "100200300", Name: "rides",
		Fact: "Lin rides a bicycle", CreatedAt: helperTimeBase,
	})
	helperSeedNode(scenario.env.store, "node-a", "Lin", "summary of Lin")
	helperSeedMention(scenario.env.store, "ep-1", "node-a")
	helperSeedMention(scenario.env.store, "ep-2", "node-a")

	contents, err := scenario.env.g.GetNodesAndEdgesByEpisodeUUIDs(
		t.Context(), "100200300", []string{"ep-1", "ep-2", "ep-1"})
	requireNoError(t, err)

	if len(contents.Nodes) != 1 || contents.Nodes[0].UUID != "node-a" {
		t.Fatalf("nodes = %+v, want the entity both episodes mention exactly once", contents.Nodes)
	}
	gotEdges := make([]string, 0, len(contents.Edges))
	for _, edge := range contents.Edges {
		gotEdges = append(gotEdges, edge.UUID)
	}
	if want := []string{"edge-1", "edge-2", "edge-3"}; !slices.Equal(gotEdges, want) {
		t.Fatalf("edge UUIDs = %v, want each referenced edge exactly once in first-seen order", gotEdges)
	}
	// Historical facts flow through: no current-fact filter runs on this path.
	if contents.Edges[1].InvalidAt == nil {
		t.Fatal("edge-2 carries InvalidAt and must be returned with it intact")
	}
	if scenario.episodeReads != 1 || scenario.edgeReads != 1 {
		t.Fatalf("dispatches = episodes %d / edges %d, want exactly one batch dispatch per store",
			scenario.episodeReads, scenario.edgeReads)
	}
}

func TestGetNodesAndEdgesByEpisodeUUIDsScopedToGroup(t *testing.T) {
	t.Parallel()

	scenario := newScopedEpisodeLookup(t)
	scenario.seedEpisode("100200300", "ep-in", "edge-in")
	scenario.seedEpisode("999888777", "ep-out", "edge-out")
	scenario.seedEdge("100200300", models.EntityEdge{
		UUID: "edge-in", GroupID: "100200300", Name: "knows",
		Fact: "Lin knows Tomas", CreatedAt: helperTimeBase,
	})
	scenario.seedEdge("999888777", models.EntityEdge{
		UUID: "edge-out", GroupID: "999888777", Name: "foreign",
		Fact: "another chat's fact", CreatedAt: helperTimeBase,
	})
	helperSeedNode(scenario.env.store, "node-in", "Lin", "summary of Lin")
	helperSeedNode(scenario.env.store, "node-out", "Bob", "summary of Bob")
	helperSeedMention(scenario.env.store, "ep-in", "node-in")
	helperSeedMention(scenario.env.store, "ep-out", "node-out")

	contents, err := scenario.env.g.GetNodesAndEdgesByEpisodeUUIDs(
		t.Context(), "100200300", []string{"ep-in", "ep-out"})
	requireNoError(t, err)

	if len(contents.Nodes) != 1 || contents.Nodes[0].UUID != "node-in" {
		t.Fatalf("nodes = %+v, want only the requested group's entity", contents.Nodes)
	}
	if len(contents.Edges) != 1 || contents.Edges[0].UUID != "edge-in" {
		t.Fatalf("edges = %+v, want only the requested group's fact edge", contents.Edges)
	}
	if want := []string{"100200300"}; !slices.Equal(scenario.queriedKeys, want) {
		t.Fatalf("graph keys resolved = %v, want one resolution on the requested group's key only", scenario.queriedKeys)
	}
	if calls := scenario.rec.recordedCalls(); !reflect.DeepEqual(calls, [][]string{{"ep-in"}}) {
		t.Fatalf("mentionedNodes calls = %v, want exactly one call over the found in-group UUID only", calls)
	}
}

func TestGetNodesAndEdgesByEpisodeUUIDsOmitsMissingAndStale(t *testing.T) {
	t.Parallel()

	env := newScriptedEnv(t)
	rec := &recordingMentions{episodeHelpers: newFakeEpisodeHelpers(env.store)}
	env.g.queries = scopedQueries{fakeQueries: env.queries, episodeHelpers: rec}
	helperSeedEpisode(env.store, "ep-here", helperTimeBase, "edge-real", "edge-stale")
	helperSeedNode(env.store, "node-real", "Lin", "summary of Lin")
	helperSeedMention(env.store, "ep-here", "node-real")
	// A MENTIONS link whose entity node was never seeded: the traversal
	// must skip it instead of failing.
	helperSeedMention(env.store, "ep-here", "node-ghost")
	helperSeedEdge(env.store, models.EntityEdge{
		UUID: "edge-real", GroupID: testGroupID, Name: "knows",
		Fact: "Lin knows Tomas", CreatedAt: helperTimeBase,
	})

	contents, err := env.g.GetNodesAndEdgesByEpisodeUUIDs(
		t.Context(), testGroupID, []string{"ep-here", "ep-nobody"})
	requireNoError(t, err)

	if len(contents.Nodes) != 1 || contents.Nodes[0].UUID != "node-real" {
		t.Fatalf("nodes = %+v, want only the existing entity; the ghost mention must be omitted", contents.Nodes)
	}
	if len(contents.Edges) != 1 || contents.Edges[0].UUID != "edge-real" {
		t.Fatalf("edges = %+v, want only the stored edge; the stale reference must be omitted", contents.Edges)
	}
	if calls := rec.recordedCalls(); !reflect.DeepEqual(calls, [][]string{{"ep-here"}}) {
		t.Fatalf("mentionedNodes calls = %v, want the missing episode filtered out before the traversal", calls)
	}
}

func TestGetNodesAndEdgesByEpisodeUUIDsStorageFailureIsError(t *testing.T) {
	t.Parallel()

	seed := func(env *scriptedEnv) {
		helperSeedEpisode(env.store, "ep-here", helperTimeBase, "edge-real")
		helperSeedNode(env.store, "node-real", "Lin", "summary of Lin")
		helperSeedMention(env.store, "ep-here", "node-real")
		helperSeedEdge(env.store, models.EntityEdge{
			UUID: "edge-real", GroupID: testGroupID, Name: "knows",
			Fact: "Lin knows Tomas", CreatedAt: helperTimeBase,
		})
	}
	// wrapStores overrides the wired bundle behind one wrapping delegate.
	wrapStores := func(env *scriptedEnv, wrap func(repoBundle) repoBundle) {
		base := env.g.reposFor
		env.g.reposFor = func(view *driver.GraphView) repoBundle {
			return wrap(base(view))
		}
	}

	t.Run("episode read fails", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		seed(env)
		rec := &recordingMentions{episodeHelpers: newFakeEpisodeHelpers(env.store)}
		env.g.queries = scopedQueries{fakeQueries: env.queries, episodeHelpers: rec}
		sentinel := errors.New("scripted storage failure")
		wrapStores(env, func(b repoBundle) repoBundle {
			b.episodes = failingEpisodes{episodesStore: b.episodes, fail: func([]string) error {
				return grapherr.QueryError(opEpisodeContentsByUUIDs, sentinel)
			}}
			return b
		})

		contents, err := env.g.GetNodesAndEdgesByEpisodeUUIDs(t.Context(), testGroupID, []string{"ep-here"})
		if err == nil {
			t.Fatal("an episode-read failure must fail the whole call, got nil")
		}
		if !errors.Is(err, sentinel) {
			t.Fatalf("error = %v, want it to match the injected sentinel", err)
		}
		if !reflect.DeepEqual(contents, EpisodeContents{}) {
			t.Fatalf("result = %+v, want the zero EpisodeContents on failure", contents)
		}
		if calls := rec.recordedCalls(); len(calls) != 0 {
			t.Fatalf("mentionedNodes calls = %v, want none after an earlier leg failed", calls)
		}
	})

	t.Run("edge read fails", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		seed(env)
		rec := &recordingMentions{episodeHelpers: newFakeEpisodeHelpers(env.store)}
		env.g.queries = scopedQueries{fakeQueries: env.queries, episodeHelpers: rec}
		sentinel := errors.New("scripted storage failure")
		wrapStores(env, func(b repoBundle) repoBundle {
			b.edges = failingEntityEdges{edgesStore: b.edges, fail: func([]string) error {
				return grapherr.QueryError(opEpisodeContentsByUUIDs, sentinel)
			}}
			return b
		})

		contents, err := env.g.GetNodesAndEdgesByEpisodeUUIDs(t.Context(), testGroupID, []string{"ep-here"})
		if err == nil {
			t.Fatal("an edge-read failure must fail the whole call, got nil")
		}
		if !errors.Is(err, sentinel) {
			t.Fatalf("error = %v, want it to match the injected sentinel", err)
		}
		if !reflect.DeepEqual(contents, EpisodeContents{}) {
			t.Fatalf("result = %+v, want the zero EpisodeContents on failure", contents)
		}
		if calls := rec.recordedCalls(); len(calls) != 0 {
			t.Fatalf("mentionedNodes calls = %v, want none after an earlier leg failed", calls)
		}
	})

	t.Run("mentions traversal fails", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		seed(env)
		sentinel := errors.New("scripted storage failure")
		rec := &recordingMentions{
			episodeHelpers: newFakeEpisodeHelpers(env.store),
			failOn:         func([]string) error { return grapherr.QueryError(opEpisodeContentsByUUIDs, sentinel) },
		}
		env.g.queries = scopedQueries{fakeQueries: env.queries, episodeHelpers: rec}

		contents, err := env.g.GetNodesAndEdgesByEpisodeUUIDs(t.Context(), testGroupID, []string{"ep-here"})
		if err == nil {
			t.Fatal("a traversal failure must fail the whole call, got nil")
		}
		if !errors.Is(err, sentinel) {
			t.Fatalf("error = %v, want it to match the injected sentinel", err)
		}
		if !reflect.DeepEqual(contents, EpisodeContents{}) {
			t.Fatalf("result = %+v, want the zero EpisodeContents on failure", contents)
		}
		if calls := rec.recordedCalls(); len(calls) != 1 {
			t.Fatalf("mentionedNodes calls = %d, want the one failed dispatch recorded", len(calls))
		}
	})

	// Control: the same fixtures with no injected failure return their
	// records with a nil error, proving the injections above - not absent
	// data - produced those errors.
	t.Run("control without injected failure", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		seed(env)
		rec := &recordingMentions{episodeHelpers: newFakeEpisodeHelpers(env.store)}
		env.g.queries = scopedQueries{fakeQueries: env.queries, episodeHelpers: rec}

		contents, err := env.g.GetNodesAndEdgesByEpisodeUUIDs(t.Context(), testGroupID, []string{"ep-here"})
		requireNoError(t, err)
		if len(contents.Nodes) != 1 || len(contents.Edges) != 1 {
			t.Fatalf("records = %+v, want the fixture's node and edge back with a nil error", contents)
		}
	})
}

func TestGetNodesAndEdgesByEpisodeUUIDsEmptyInputNoDispatch(t *testing.T) {
	t.Parallel()

	scenario := newScopedEpisodeLookup(t)
	scenario.seedEpisode("100200300", "ep-in", "edge-in")
	scenario.seedEdge("100200300", models.EntityEdge{
		UUID: "edge-in", GroupID: "100200300", Name: "knows",
		Fact: "Lin knows Tomas", CreatedAt: helperTimeBase,
	})
	helperSeedNode(scenario.env.store, "node-in", "Lin", "summary of Lin")
	helperSeedMention(scenario.env.store, "ep-in", "node-in")

	contents, err := scenario.env.g.GetNodesAndEdgesByEpisodeUUIDs(t.Context(), "100200300", []string{})
	requireNoError(t, err)
	if !reflect.DeepEqual(contents, EpisodeContents{}) {
		t.Fatalf("result = %+v, want an empty result on an empty input", contents)
	}
	if scenario.episodeReads != 0 || scenario.edgeReads != 0 {
		t.Fatalf("dispatches = episodes %d / edges %d, want zero on an empty input",
			scenario.episodeReads, scenario.edgeReads)
	}
	if calls := scenario.rec.recordedCalls(); len(calls) != 0 {
		t.Fatalf("mentionedNodes calls = %v, want none on an empty input", calls)
	}
}

func TestGetNodesAndEdgesByEpisodeUUIDsInvalidGroupRejected(t *testing.T) {
	t.Parallel()

	scenario := newScopedEpisodeLookup(t)
	scenario.seedEpisode("100200300", "ep-in", "edge-in")

	contents, err := scenario.env.g.GetNodesAndEdgesByEpisodeUUIDs(t.Context(), "chat group!", []string{"ep-in"})
	if err == nil || !reflect.DeepEqual(contents, EpisodeContents{}) {
		t.Fatalf("an invalid group ID must fail with no records, got %+v / %v", contents, err)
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
	if calls := scenario.rec.recordedCalls(); len(calls) != 0 {
		t.Fatalf("a rejected group ID dispatches no traversal, mentionedNodes calls = %v", calls)
	}
}
