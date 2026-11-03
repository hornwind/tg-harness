package graphmemory

import (
	"context"
	"errors"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// The optional BeforePersist hook's contract: it fires exactly once,
// immediately before the first semantic write dispatch, its error blocks
// every semantic write, pre-write failures and reads never fire it, and the
// once-only outcome holds across the concurrent community fan-out. The
// recording hook stands in for the memory service's journal-committing
// callback; the durable marker commit is the service's business.

// errDispatchLost is the sentinel every injected store failure wraps: the
// scripted shape of a dispatch that may have committed remotely and then
// lost the response.
var errDispatchLost = errors.New("dispatch lost")

// recordingHook counts fires and can snapshot store state at fire time.
type recordingHook struct {
	mu     sync.Mutex
	calls  int
	err    error
	onFire func()
}

func (h *recordingHook) call(_ context.Context) error {
	h.mu.Lock()
	h.calls++
	onFire := h.onFire
	h.mu.Unlock()
	if onFire != nil {
		onFire()
	}
	return h.err
}

func (h *recordingHook) count() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.calls
}

// inject wraps the repos seam below the gate: the accessor resolves the
// seam first and wraps the result, so the gate fires before an injected
// failure, exactly as it would fire before a real dispatch.
func inject(env *scriptedEnv, wrap func(repoBundle) repoBundle) {
	base := env.g.reposFor
	env.g.reposFor = func(view *driver.GraphView) repoBundle {
		return wrap(base(view))
	}
}

// failingEdges fails one named write - "episode" (get-or-update),
// "mentions" or "relates" - without dispatching it.
type failingEdges struct {
	edgesStore
	failOn string
}

func (s failingEdges) SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	if s.failOn == "episode" {
		return models.EpisodicNode{}, grapherr.NewTransportError("episode-save", errDispatchLost)
	}
	return s.edgesStore.SaveEpisodeGetOrUpdate(ctx, episode)
}

func (s failingEdges) SaveMentionsBatch(ctx context.Context, edges []models.MentionsEdge) error {
	if s.failOn == "mentions" {
		return grapherr.NewTransportError("mentions-save", errDispatchLost)
	}
	return s.edgesStore.SaveMentionsBatch(ctx, edges)
}

func (s failingEdges) SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error {
	if s.failOn == "relates" {
		return grapherr.NewTransportError("relates-save", errDispatchLost)
	}
	return s.edgesStore.SaveEntityEdgeBatch(ctx, edges)
}

// failingEntities fails the entity-node batch without dispatching it.
type failingEntities struct {
	entitiesStore
}

func (s failingEntities) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	return grapherr.NewTransportError("entity-save", errDispatchLost)
}

// failingSagas fails the saga save without dispatching it.
type failingSagas struct {
	sagasStore
}

func (s failingSagas) Save(ctx context.Context, saga models.SagaNode) error {
	return grapherr.NewTransportError("saga-save", errDispatchLost)
}

// failingCommunities fails the community-node batch without dispatching it.
type failingCommunities struct {
	communityNodeStore
}

func (s failingCommunities) SaveBatch(ctx context.Context, nodes []models.CommunityNode) error {
	return grapherr.NewTransportError("community-save", errDispatchLost)
}

// commitThenFailEdges delegates the episode write (the store records it)
// and then returns a Transport-kind error, the scripted shape of a remote
// commit whose response was lost: the boundary crossing stays observable
// even though the outcome is uncertain.
type commitThenFailEdges struct {
	edgesStore
}

func (s commitThenFailEdges) SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	if _, err := s.edgesStore.SaveEpisodeGetOrUpdate(ctx, episode); err != nil {
		return models.EpisodicNode{}, err
	}
	return models.EpisodicNode{}, grapherr.NewTransportError("episode-save", errDispatchLost)
}

// blockingEdges blocks the episode write until the context is done and
// returns the cancellation, proving the fired boundary survives a caller
// that gave up.
type blockingEdges struct {
	edgesStore
}

func (s blockingEdges) SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	<-ctx.Done()
	return models.EpisodicNode{}, grapherr.NewCancelledError("episode-save", ctx.Err())
}

func TestAddEpisodeBeforePersist(t *testing.T) {
	t.Parallel()

	t.Run("absent_hook_is_compatible", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		res, err := env.add()
		requireNoError(t, err)
		if len(env.store.writeOrder()) == 0 {
			t.Fatal("the ungated pipeline must still persist")
		}
		_ = res
	})

	t.Run("fires_once_before_first_write", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		hook := &recordingHook{}
		var writesAtFire []string
		hook.onFire = func() { writesAtFire = env.store.writeOrder() }
		req := env.request()
		req.BeforePersist = hook.call
		_, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if hook.count() != 1 {
			t.Fatalf("hook calls = %d, want exactly 1", hook.count())
		}
		if len(writesAtFire) != 0 {
			t.Fatalf("write order at fire time = %v, want no semantic write before the hook", writesAtFire)
		}
		if order := env.store.writeOrder(); len(order) == 0 || order[0] != "episode" {
			t.Fatalf("write order = %v, want the episode write first after the hook", order)
		}
	})

	t.Run("hook_error_prevents_all_persistence", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		sentinel := errors.New("journal commit ambiguous")
		hook := &recordingHook{err: sentinel}
		req := env.request()
		req.BeforePersist = hook.call
		_, err := env.g.AddEpisode(t.Context(), req)
		if err == nil {
			t.Fatal("the hook error must surface")
		}
		if !errors.Is(err, sentinel) {
			t.Fatalf("error = %v, want the callback's own error relayed unchanged", err)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("write order = %v, want zero semantic writes", order)
		}
		if persisted := storedEpisodes(env.store); len(persisted) != 0 {
			t.Fatalf("persisted episodes = %d, want none", len(persisted))
		}
		if hook.count() != 1 {
			t.Fatalf("hook calls = %d, want 1", hook.count())
		}
	})

	t.Run("hook_error_kind_survives_relay", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		ambiguous := errors.New("journal commit status unknown")
		hook := &recordingHook{err: grapherr.NewTransportError("journal-commit", ambiguous)}
		req := env.request()
		req.BeforePersist = hook.call
		_, err := env.g.AddEpisode(t.Context(), req)
		if err == nil {
			t.Fatal("the hook error must surface")
		}
		gErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || gErr.Kind != grapherr.KindTransport {
			t.Fatalf("error = %+v, want the callback's own grapherr kind relayed verbatim", err)
		}
		if !errors.Is(err, ambiguous) {
			t.Fatalf("error = %v, want the callback's wrapped cause intact", err)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("write order = %v, want zero semantic writes", order)
		}
	})

	t.Run("pre_write_failure_never_fires", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.fail = func(call llmCall, _ int) error {
			if call.Schema == "ExtractedEntities" {
				return errors.New("extraction model unavailable")
			}
			return nil
		}
		hook := &recordingHook{}
		req := env.request()
		req.BeforePersist = hook.call
		// env.add() builds its own request and would silently drop the
		// hook; drive AddEpisode directly so the hook is installed.
		_, err := env.g.AddEpisode(t.Context(), req)
		if err == nil {
			t.Fatalf("llm fail setup: AddEpisode unexpectedly succeeded")
		}
		if hook.count() != 0 {
			t.Fatalf("hook calls = %d, want 0 before the first persistence point", hook.count())
		}
	})

	t.Run("reads_through_gated_bundles_never_fire", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		hook := &recordingHook{}
		gated := withPersistGate(t.Context(), &persistGate{hook: hook.call})
		bundle := env.g.repos(gated, groupView(env))
		if _, err := bundle.episodes.GetByUUID(t.Context(), "any-episode"); err == nil {
			t.Fatal("read setup: a missing episode must fail the lookup")
		}
		if _, err := bundle.episodes.GetByUUIDs(t.Context(), []string{"any-episode"}); err != nil {
			t.Fatalf("episode batch read: %v", err)
		}
		if _, err := bundle.entities.GetByUUIDs(t.Context(), []string{"any-node"}); err != nil {
			t.Fatalf("entity batch read: %v", err)
		}
		if _, err := bundle.edges.GetEntityEdgeByUUIDs(t.Context(), []string{"any-edge"}); err != nil {
			t.Fatalf("edge batch read: %v", err)
		}
		if hook.count() != 0 {
			t.Fatalf("hook calls = %d, want 0: reads promote through the wrappers untouched", hook.count())
		}
	})

	t.Run("failure_at_each_boundary_fires_once", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name        string
			wantPrefix  []string
			saga        bool
			communities bool
			wrap        func(repoBundle) repoBundle
		}{
			{
				name:       "episode",
				wantPrefix: nil,
				wrap: func(b repoBundle) repoBundle {
					b.edges = failingEdges{edgesStore: b.edges, failOn: "episode"}
					return b
				},
			},
			{
				name:       "entity",
				wantPrefix: []string{"episode"},
				wrap: func(b repoBundle) repoBundle {
					b.entities = failingEntities{entitiesStore: b.entities}
					return b
				},
			},
			{
				name:       "mentions",
				wantPrefix: []string{"episode", "entity"},
				wrap: func(b repoBundle) repoBundle {
					b.edges = failingEdges{edgesStore: b.edges, failOn: "mentions"}
					return b
				},
			},
			{
				name:       "relates",
				wantPrefix: []string{"episode", "entity", "mentions"},
				wrap: func(b repoBundle) repoBundle {
					b.edges = failingEdges{edgesStore: b.edges, failOn: "relates"}
					return b
				},
			},
			{
				name:       "saga",
				wantPrefix: []string{"episode", "entity", "mentions", "relates"},
				saga:       true,
				wrap: func(b repoBundle) repoBundle {
					b.sagas = failingSagas{sagasStore: b.sagas}
					return b
				},
			},
			{
				name:        "community",
				wantPrefix:  []string{"episode", "entity", "mentions", "relates"},
				communities: true,
				wrap: func(b repoBundle) repoBundle {
					b.communityNodes = failingCommunities{communityNodeStore: b.communityNodes}
					return b
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				env := newScriptedEnv(t)
				if tc.saga {
					env = newScriptedEnv(t, withConfig(func(c *Config) {
						c.Saga = &SagaInput{Name: "amsterdam-trip"}
					}))
				}
				var commStores *fakeCommunityStores
				if tc.communities {
					q := newFakeCommunityQueries()
					commStores = newFakeCommunityStores()
					installCommunityFakes(env, q, commStores)
					summaryResponseEnv(env)
					q.defaultMember = &models.CommunityNode{
						UUID: "comm-1", GroupID: testGroupID,
						Name: "old name", Summary: "old summary",
						CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
					}
				}
				hook := &recordingHook{}
				inject(env, tc.wrap)
				req := env.request()
				if tc.communities {
					on := true
					req.UpdateCommunities = &on
				}
				req.BeforePersist = hook.call
				_, err := env.g.AddEpisode(t.Context(), req)
				if err == nil {
					t.Fatal("the injected boundary failure must surface")
				}
				if !errors.Is(err, errDispatchLost) {
					t.Fatalf("error = %v, want the injected failure relayed", err)
				}
				gErr, ok := errors.AsType[*grapherr.Error](err)
				if !ok || gErr.Kind != grapherr.KindTransport {
					t.Fatalf("error = %+v, want the Transport kind from the injected failure", err)
				}
				if hook.count() != 1 {
					t.Fatalf("hook calls = %d, want exactly 1: a later write failure never refires the hook", hook.count())
				}
				order := env.store.writeOrder()
				if !slices.Equal(order, tc.wantPrefix) {
					t.Fatalf("write order = %v, want exactly the upstream writes %v and nothing after the boundary", order, tc.wantPrefix)
				}
				if len(tc.wantPrefix) > 0 {
					if persisted := storedEpisodes(env.store); len(persisted) != 1 {
						t.Fatalf("persisted episodes = %d, want the episode upstream of the boundary visible", len(persisted))
					}
				}
				if tc.communities && len(commStores.savedCommunities()) != 0 {
					t.Fatalf("saved communities = %d, want none past the failing boundary", len(commStores.savedCommunities()))
				}
			})
		}
	})

	t.Run("remote_commit_then_error_leaves_boundary_crossed", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		hook := &recordingHook{}
		inject(env, func(b repoBundle) repoBundle {
			b.edges = commitThenFailEdges{edgesStore: b.edges}
			return b
		})
		req := env.request()
		req.BeforePersist = hook.call
		_, err := env.g.AddEpisode(t.Context(), req)
		gErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || err == nil || gErr.Kind != grapherr.KindTransport {
			t.Fatalf("error = %v, want the Transport kind from the lost response", err)
		}
		if !errors.Is(err, errDispatchLost) {
			t.Fatalf("error = %v, want the lost-dispatch cause intact", err)
		}
		if hook.count() != 1 {
			t.Fatalf("hook calls = %d, want the boundary to have fired", hook.count())
		}
		// The remotely committed write stays visible: the caller can know
		// the boundary was crossed even though the outcome is uncertain.
		if persisted := storedEpisodes(env.store); len(persisted) != 1 {
			t.Fatalf("persisted episodes = %d, want the committed episode", len(persisted))
		}
	})

	t.Run("cancel_after_dispatch", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		hook := &recordingHook{}
		inject(env, func(b repoBundle) repoBundle {
			b.edges = blockingEdges{edgesStore: b.edges}
			return b
		})
		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		req := env.request()
		req.BeforePersist = hook.call
		_, err := env.g.AddEpisode(ctx, req)
		if err == nil || !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("error = %v, want the caller cancellation surfaced", err)
		}
		if hook.count() != 1 {
			t.Fatalf("hook calls = %d, want 1 before the blocked dispatch", hook.count())
		}
	})

	t.Run("community_fanout_fires_once_under_race", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		s := newFakeCommunityStores()
		installCommunityFakes(env, q, s)
		summaryResponseEnv(env)
		q.defaultMember = &models.CommunityNode{
			UUID: "comm-1", GroupID: testGroupID,
			Name: "old name", Summary: "old summary",
			CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		}
		hook := &recordingHook{}
		req := env.request()
		on := true
		req.UpdateCommunities = &on
		req.BeforePersist = hook.call
		_, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if hook.count() != 1 {
			t.Fatalf("hook calls = %d, want exactly 1 across the concurrent community writes", hook.count())
		}
		// The community path resolves its own bundle; the community writes
		// landing at all proves that bundle carried the same gate, and the
		// single count proves the gate fired once under the fan-out.
		if len(s.savedCommunities()) == 0 {
			t.Fatal("community writes never ran; the gated community path must still persist")
		}
	})
}
