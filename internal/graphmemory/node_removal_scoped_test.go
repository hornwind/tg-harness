package graphmemory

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

// nodeRemovalHelpers scripts the support reads and the detach over the shared
// recording store. A nil function field delegates to the inherited fake, so a
// case scripts only the leg it observes.
type nodeRemovalHelpers struct {
	*fakeEpisodeHelpers
	episodesByNode func(call int, nodeUUID string) ([]models.EpisodicNode, error)
	incident       func(call int, nodeUUIDs []string) ([]models.EntityEdge, error)
	deleteNodes    func(uuids []string) error
	episodeCalls   int
	incidentCalls  int
}

// The three overridden seams make the scripted fields live. A nil field
// delegates to the shared fake, so a case scripts only the leg it observes;
// the counters are what prove the immediate re-check ran.
func (h *nodeRemovalHelpers) EpisodesByNode(ctx context.Context, nodeUUID string) ([]models.EpisodicNode, error) {
	h.episodeCalls++
	if h.episodesByNode == nil {
		return h.fakeEpisodeHelpers.EpisodesByNode(ctx, nodeUUID)
	}
	return h.episodesByNode(h.episodeCalls, nodeUUID)
}

func (h *nodeRemovalHelpers) IncidentEntityEdges(ctx context.Context, nodeUUIDs []string) ([]models.EntityEdge, error) {
	h.incidentCalls++
	if h.incident == nil {
		return h.fakeEpisodeHelpers.IncidentEntityEdges(ctx, nodeUUIDs)
	}
	return h.incident(h.incidentCalls, nodeUUIDs)
}

func (h *nodeRemovalHelpers) DeleteEntityNodes(ctx context.Context, uuids []string) error {
	if h.deleteNodes == nil {
		return h.fakeEpisodeHelpers.DeleteEntityNodes(ctx, uuids)
	}
	return h.deleteNodes(uuids)
}

// markedRefusal mirrors the storage-side marker: no mutation happened, and the
// classification of the wrapped error is preserved.
type markedRefusal struct{ err error }

func (m *markedRefusal) Error() string         { return m.err.Error() }
func (m *markedRefusal) Unwrap() error         { return m.err }
func (m *markedRefusal) KnownNoMutation() bool { return true }

// groupFilterEntities resolves entity nodes the way the per-group repository
// does: a node stored under another group is absent.
type groupFilterEntities struct {
	base  storeEntities
	group string
}

func (e groupFilterEntities) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	return e.base.SaveBatch(ctx, nodes)
}

func (e groupFilterEntities) GetByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error) {
	found, err := e.base.GetByUUIDs(ctx, uuids)
	if err != nil {
		return nil, err
	}
	out := make([]models.EntityNode, 0, len(found))
	for _, node := range found {
		if node.GroupID == e.group {
			out = append(out, node)
		}
	}
	return out, nil
}

func newNodeRemovalEnv(t *testing.T) (*scriptedEnv, *nodeRemovalHelpers) {
	t.Helper()
	env := newScriptedEnv(t)
	helpers := &nodeRemovalHelpers{fakeEpisodeHelpers: newFakeEpisodeHelpers(env.store)}
	env.helpers = helpers
	env.wire(env.g)
	return env, helpers
}

// requireNodeRemovalValidation requires a validation-kind error carrying every
// fragment.
func requireNodeRemovalValidation(t *testing.T, err error, fragments ...string) {
	t.Helper()
	typed, ok := errors.AsType[*grapherr.Error](err)
	if !ok || typed.Kind != grapherr.KindValidation {
		t.Fatalf("want a validation-kind error, got %T: %v", err, err)
	}
	for _, fragment := range fragments {
		if !strings.Contains(err.Error(), fragment) {
			t.Fatalf("the refusal lacks %q: %v", fragment, err)
		}
	}
}

func TestDeleteEntityNodeBlankUUIDRejected(t *testing.T) {
	t.Parallel()
	for _, nodeUUID := range []string{"", "   "} {
		t.Run(fmt.Sprintf("%q", nodeUUID), func(t *testing.T) {
			t.Parallel()
			env, _ := newNodeRemovalEnv(t)

			res, err := env.g.DeleteEntityNode(t.Context(), nil, nodeUUID)
			if res.Deleted != 0 {
				t.Fatalf("a rejected UUID must carry no count, got %d", res.Deleted)
			}
			requireNodeRemovalValidation(t, err, "delete-entity-node", "blank")
			if order := env.store.writeOrder(); len(order) != 0 {
				t.Fatalf("a blank UUID must write nothing, saw %v", order)
			}
		})
	}
}

func TestDeleteEntityNodeMissingNodeReturnsZero(t *testing.T) {
	t.Parallel()
	env, _ := newNodeRemovalEnv(t)

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-absent")
	if err != nil {
		t.Fatalf("a missing node is a resolved miss, got error: %v", err)
	}
	if res.Deleted != 0 {
		t.Fatalf("a missing node must return zero, got %d", res.Deleted)
	}
	if order := env.store.writeOrder(); len(order) != 0 {
		t.Fatalf("a missing node must write nothing, saw %v", order)
	}
}

func TestDeleteEntityNodeCrossGroupReturnsZero(t *testing.T) {
	t.Parallel()
	env, _ := newNodeRemovalEnv(t)
	env.store.mu.Lock()
	env.store.entities["node-foreign"] = models.EntityNode{
		UUID: "node-foreign", GroupID: "anothergroup", Name: "Foreign", CreatedAt: helperTimeBase,
	}
	env.store.mu.Unlock()
	installRemovalRepos(env, nil, nil, groupFilterEntities{base: nodeRepoAdapter{env.store}, group: testGroupID})

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-foreign")
	if err != nil {
		t.Fatalf("a cross-group UUID is a resolved miss, got error: %v", err)
	}
	if res.Deleted != 0 {
		t.Fatalf("a cross-group UUID must return zero, got %d", res.Deleted)
	}
	if order := env.store.writeOrder(); len(order) != 0 {
		t.Fatalf("a cross-group UUID must write nothing, saw %v", order)
	}
}

func TestDeleteEntityNodeDeletesUnsupportedNode(t *testing.T) {
	t.Parallel()
	env, _ := newNodeRemovalEnv(t)
	helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
	helperSeedEpisode(env.store, "ep-1", helperTimeBase)
	helperSeedEdge(env.store, models.EntityEdge{
		UUID: "edge-1", GroupID: testGroupID,
		SourceNodeUUID: "node-x", TargetNodeUUID: "node-y",
		Name: "KNOWS", Fact: "node-x knows node-y",
	})

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
	if err != nil {
		t.Fatalf("a support-free node must be deleted, got error: %v", err)
	}
	if res.Deleted != 1 {
		t.Fatalf("a support-free node must report one deletion, got %d", res.Deleted)
	}
	if order := env.store.writeOrder(); !slices.Equal(order, []string{"node-delete"}) {
		t.Fatalf("want exactly one node-delete, write order %v", order)
	}
	env.store.mu.Lock()
	defer env.store.mu.Unlock()
	if _, ok := env.store.entities["node-a"]; ok {
		t.Fatal("the deleted node survives in the store")
	}
	if len(env.store.episodes) != 1 {
		t.Fatalf("the episode set changed: %d rows", len(env.store.episodes))
	}
	if len(env.store.edges) != 1 {
		t.Fatalf("the edge set changed: %d rows", len(env.store.edges))
	}
}

func TestDeleteEntityNodeRefusesEpisodeAttribution(t *testing.T) {
	t.Parallel()
	env, _ := newNodeRemovalEnv(t)
	helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
	helperSeedEpisode(env.store, "ep-1", helperTimeBase)
	helperSeedMention(env.store, "ep-1", "node-a")

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
	if res.Deleted != 0 {
		t.Fatalf("a refusal must carry no count, got %d", res.Deleted)
	}
	requireNodeRemovalValidation(t, err, "still mentions", "node-a", "delete the episodes that mention it first")
	if order := env.store.writeOrder(); len(order) != 0 {
		t.Fatalf("a refusal must write nothing, saw %v", order)
	}
	env.store.mu.Lock()
	defer env.store.mu.Unlock()
	if _, ok := env.store.entities["node-a"]; !ok {
		t.Fatal("the refused node was deleted")
	}
}

func TestDeleteEntityNodeRefusesFactSupport(t *testing.T) {
	t.Parallel()
	env, _ := newNodeRemovalEnv(t)
	helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
	helperSeedEdge(env.store, models.EntityEdge{
		UUID: "edge-1", GroupID: testGroupID,
		SourceNodeUUID: "node-a", TargetNodeUUID: "node-b",
		Name: "KNOWS", Fact: "node-a knows node-b",
	})

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
	if res.Deleted != 0 {
		t.Fatalf("a refusal must carry no count, got %d", res.Deleted)
	}
	requireNodeRemovalValidation(t, err, "RELATES_TO", "node-a", "delete those facts first")
	if order := env.store.writeOrder(); len(order) != 0 {
		t.Fatalf("a refusal must write nothing, saw %v", order)
	}
	env.store.mu.Lock()
	defer env.store.mu.Unlock()
	if _, ok := env.store.entities["node-a"]; !ok {
		t.Fatal("the refused node was deleted")
	}
	if _, ok := env.store.edges["edge-1"]; !ok {
		t.Fatal("the supporting fact edge was removed")
	}
}

func TestDeleteEntityNodeRecheckRefusesLateSupport(t *testing.T) {
	t.Parallel()
	t.Run("episode attribution", func(t *testing.T) {
		t.Parallel()
		env, helpers := newNodeRemovalEnv(t)
		helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
		helpers.episodesByNode = func(call int, _ string) ([]models.EpisodicNode, error) {
			if call == 1 {
				return nil, nil
			}
			return []models.EpisodicNode{{UUID: "ep-late", GroupID: testGroupID}}, nil
		}

		res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
		if res.Deleted != 0 {
			t.Fatalf("a refusal must carry no count, got %d", res.Deleted)
		}
		requireNodeRemovalValidation(t, err, "still mentions", "node-a")
		if helpers.episodeCalls != 2 {
			t.Fatalf("the support check must run twice before the detach, saw %d attribution reads", helpers.episodeCalls)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("the late refusal must dispatch nothing, saw %v", order)
		}
	})

	t.Run("fact support", func(t *testing.T) {
		t.Parallel()
		env, helpers := newNodeRemovalEnv(t)
		helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
		helpers.incident = func(call int, _ []string) ([]models.EntityEdge, error) {
			if call == 1 {
				return nil, nil
			}
			return []models.EntityEdge{{UUID: "edge-late", GroupID: testGroupID}}, nil
		}

		res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
		if res.Deleted != 0 {
			t.Fatalf("a refusal must carry no count, got %d", res.Deleted)
		}
		requireNodeRemovalValidation(t, err, "RELATES_TO", "node-a")
		if helpers.incidentCalls != 2 || helpers.episodeCalls != 2 {
			t.Fatalf("the support check must run twice before the detach, saw %d attribution and %d fact reads",
				helpers.episodeCalls, helpers.incidentCalls)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("the late refusal must dispatch nothing, saw %v", order)
		}
	})
}

func TestDeleteEntityNodeReadFailureIsPredispatch(t *testing.T) {
	t.Parallel()
	t.Run("attribution read", func(t *testing.T) {
		t.Parallel()
		env, helpers := newNodeRemovalEnv(t)
		helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
		helpers.episodesByNode = func(int, string) ([]models.EpisodicNode, error) {
			return nil, grapherr.QueryError("episodes-by-node", errors.New("scripted read failure"))
		}

		res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
		if res.Deleted != 0 {
			t.Fatalf("a failed read must carry no count, got %d", res.Deleted)
		}
		if _, partial := errors.AsType[*PartialOrUnknownError](err); partial {
			t.Fatalf("a predispatch read failure is not an unknown outcome: %v", err)
		}
		if typed, ok := errors.AsType[*grapherr.Error](err); !ok || typed.Kind != grapherr.KindQuery {
			t.Fatalf("want the plain classified read failure, got %T: %v", err, err)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("a failed read must dispatch nothing, saw %v", order)
		}
	})

	t.Run("fact read", func(t *testing.T) {
		t.Parallel()
		env, helpers := newNodeRemovalEnv(t)
		helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
		helpers.incident = func(int, []string) ([]models.EntityEdge, error) {
			return nil, grapherr.QueryError("incident-entity-edges", errors.New("scripted read failure"))
		}

		res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
		if res.Deleted != 0 {
			t.Fatalf("a failed read must carry no count, got %d", res.Deleted)
		}
		if _, partial := errors.AsType[*PartialOrUnknownError](err); partial {
			t.Fatalf("a predispatch read failure is not an unknown outcome: %v", err)
		}
		if typed, ok := errors.AsType[*grapherr.Error](err); !ok || typed.Kind != grapherr.KindQuery {
			t.Fatalf("want the plain classified read failure, got %T: %v", err, err)
		}
		if order := env.store.writeOrder(); len(order) != 0 {
			t.Fatalf("a failed read must dispatch nothing, saw %v", order)
		}
	})
}

func TestDeleteEntityNodeObservedSuccessAfterConcurrentDelete(t *testing.T) {
	t.Parallel()
	env, helpers := newNodeRemovalEnv(t)
	helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
	helpers.deleteNodes = func([]string) error { return nil }

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
	if err != nil {
		t.Fatalf("an acknowledged delete is a success, got error: %v", err)
	}
	if res.Deleted != 1 {
		t.Fatalf("an observed-present acknowledged delete reports one, got %d", res.Deleted)
	}
	env.store.mu.Lock()
	defer env.store.mu.Unlock()
	if _, ok := env.store.entities["node-a"]; !ok {
		t.Fatal("the scripted detach removed the node: the case does not model a concurrent delete")
	}
}

func TestDeleteEntityNodeMarkedRefusalIsNotUnknown(t *testing.T) {
	t.Parallel()
	env, helpers := newNodeRemovalEnv(t)
	helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
	refusal := &markedRefusal{err: grapherr.NewValidationError("delete-entity-nodes",
		"the guarded unit refuses the whole call and deleted nothing")}
	helpers.deleteNodes = func([]string) error { return refusal }

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
	if res.Deleted != 0 {
		t.Fatalf("a marked refusal must carry no count, got %d", res.Deleted)
	}
	if err != refusal {
		t.Fatalf("the marked refusal must be returned unchanged, got %T: %v", err, err)
	}
	if _, partial := errors.AsType[*PartialOrUnknownError](err); partial {
		t.Fatalf("a confirmed no-mutation refusal is not an unknown outcome: %v", err)
	}
	if !strings.Contains(err.Error(), "the guarded unit refuses the whole call and deleted nothing") {
		t.Fatalf("the storage refusal text was lost: %v", err)
	}
	env.store.mu.Lock()
	defer env.store.mu.Unlock()
	if _, ok := env.store.entities["node-a"]; !ok {
		t.Fatal("a confirmed no-mutation refusal changed the store")
	}
}

func TestDeleteEntityNodeUnmarkedValidationErrorIsUnknown(t *testing.T) {
	t.Parallel()
	env, helpers := newNodeRemovalEnv(t)
	helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
	helpers.deleteNodes = func([]string) error {
		return grapherr.NewValidationError("delete-entity-nodes",
			"the guarded unit refuses the whole call and deleted nothing")
	}

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
	if res.Deleted != 0 {
		t.Fatalf("an unknown outcome must carry no count, got %d", res.Deleted)
	}
	partial, ok := errors.AsType[*PartialOrUnknownError](err)
	if !ok {
		t.Fatalf("an unmarked post-dispatch failure is an unknown outcome, got %T: %v", err, err)
	}
	if partial.Op != "delete-entity-node" || partial.TargetUUID != "node-a" {
		t.Fatalf("the marker must name node deletion and the target, got op %q target %q", partial.Op, partial.TargetUUID)
	}
}

func TestDeleteEntityNodeTransportFailureIsUnknownOutcome(t *testing.T) {
	t.Parallel()
	env, helpers := newNodeRemovalEnv(t)
	helperSeedNode(env.store, "node-a", "Alice", "summary of Alice")
	helpers.deleteNodes = func([]string) error {
		return grapherr.NewTransportError("delete-entity-nodes", errors.New("scripted transport failure"))
	}

	res, err := env.g.DeleteEntityNode(t.Context(), nil, "node-a")
	if res.Deleted != 0 {
		t.Fatalf("an unknown outcome must carry no count, got %d", res.Deleted)
	}
	partial, ok := errors.AsType[*PartialOrUnknownError](err)
	if !ok {
		t.Fatalf("a transport failure after dispatch is an unknown outcome, got %T: %v", err, err)
	}
	if partial.Op != "delete-entity-node" || partial.TargetUUID != "node-a" {
		t.Fatalf("the marker must name node deletion and the target, got op %q target %q", partial.Op, partial.TargetUUID)
	}
	for _, fragment := range []string{"delete-entity-node", "node-a"} {
		if !strings.Contains(err.Error(), fragment) {
			t.Fatalf("the unknown-outcome text lacks %q: %v", fragment, err)
		}
	}
}
