package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// scopedEdges resolves edges the way the production per-view repository
// does: only edges whose group matches the view's group are visible. The
// shared recording store ignores groups, so this filter is what makes the
// resolve leg group-aware in tests. A scripted err stands in for a failed
// resolve read.
type scopedEdges struct {
	*recordingStores
	groupID string
	err     error
}

func (s scopedEdges) GetEntityEdgeByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error) {
	if s.err != nil {
		return nil, s.err
	}
	stored, err := s.recordingStores.GetEntityEdgeByUUIDs(ctx, uuids)
	if err != nil {
		return nil, err
	}
	visible := make([]models.EntityEdge, 0, len(stored))
	for _, edge := range stored {
		if edge.GroupID == s.groupID {
			visible = append(visible, edge)
		}
	}
	return visible, nil
}

// scriptedDeleteHelpers records the delete leg's dispatched view group and
// scripts the dispatch failure. The delegate runs first so a scripted
// failure still records the "relates-to-delete" marker and mutates the
// store: the dispatch happened and the remote outcome is unknown, which is
// the semantics under test. Embedding both pointer fakes keeps one value
// satisfying the combined queries-plus-helpers seam the production
// resolution picks up.
type scriptedDeleteHelpers struct {
	*fakeEpisodeHelpers
	*fakeQueries
	gotGroups []string
	err       error
}

func (h *scriptedDeleteHelpers) deleteRelatesToEdges(ctx context.Context, view *driver.GraphView, uuids []string) error {
	h.gotGroups = append(h.gotGroups, view.GroupID())
	if err := h.fakeEpisodeHelpers.deleteRelatesToEdges(ctx, view, uuids); err != nil {
		return err
	}
	return h.err
}

// edgeDeleteEnv carries the per-case scripted resolve failure next to the
// env so the repos closure reads it at dispatch time, after the table
// case has filled it in.
type edgeDeleteEnv struct {
	env        *scriptedEnv
	helpers    *scriptedDeleteHelpers
	resolveErr error
}

func newEdgeDeleteEnv(t *testing.T) *edgeDeleteEnv {
	t.Helper()
	env := newScriptedEnv(t)
	scenario := &edgeDeleteEnv{
		env: env,
		helpers: &scriptedDeleteHelpers{
			fakeEpisodeHelpers: newFakeEpisodeHelpers(env.store),
			fakeQueries:        env.queries,
		},
	}
	env.g.queries = scenario.helpers
	env.g.reposFor = func(view *driver.GraphView) repoBundle {
		return repoBundle{
			episodes:       env.store,
			entities:       nodeRepoAdapter{env.store},
			edges:          scopedEdges{recordingStores: env.store, groupID: view.GroupID(), err: scenario.resolveErr},
			sagas:          sagaRepoAdapter{env.store},
			communityNodes: env.commStores,
			memberships:    env.commStores,
		}
	}
	return scenario
}

// edgeDeleteUUID is the fixture UUID every case seeds; only its group
// varies, which is what the group-scoping assertions turn on.
const edgeDeleteUUID = "edge-1"

func seedScopedEdge(store *recordingStores, groupID string) {
	store.mu.Lock()
	defer store.mu.Unlock()
	store.edges[edgeDeleteUUID] = models.EntityEdge{
		UUID: edgeDeleteUUID, GroupID: groupID, Name: "RELATES_TO",
		Fact: fmt.Sprintf("fact of %s", edgeDeleteUUID), Episodes: []string{"ep-1"},
	}
}

// countEdgeDeletes counts the marker the kind-restricted delete leg
// produces.
func countEdgeDeletes(store *recordingStores) int {
	count := 0
	for _, entry := range store.writeOrder() {
		if entry == "relates-to-delete" {
			count++
		}
	}
	return count
}

func TestDeleteEntityEdge(t *testing.T) {
	t.Parallel()
	groupA := testGroupID
	groupB := "othergroup"
	invalidGroup := "bad group!"

	tests := []struct {
		name            string
		groupArg        *string // nil = configured default group
		edgeUUID        string
		seed            func(store *recordingStores)
		resolveErr      error // scripted resolve-read failure
		deleteErr       error // scripted delete-dispatch failure
		repeat          int   // calls with the same arguments, default 1
		wantDeleted     []int // expected Deleted per call
		wantErr         bool
		wantUnknown     bool          // error must be *DeleteEntityEdgeError
		wantKind        grapherr.Kind // classified kind of the returned error
		wantDispatches  int           // total delete dispatches ("relates-to-delete" markers)
		wantDeleteGroup string        // "" = no dispatch expected
		verify          func(t *testing.T, scenario *edgeDeleteEnv)
	}{
		{
			name:            "present in group deletes exactly once",
			groupArg:        nil, // nil resolves to the configured default group
			edgeUUID:        edgeDeleteUUID,
			seed:            func(store *recordingStores) { seedScopedEdge(store, groupA) },
			wantDeleted:     []int{1},
			wantDispatches:  1,
			wantDeleteGroup: groupA,
			verify: func(t *testing.T, scenario *edgeDeleteEnv) {
				if _, ok := helperStoredEdge(scenario.env.store, edgeDeleteUUID); ok {
					t.Fatal("the resolved edge must be hard-deleted from the group")
				}
			},
		},
		{
			name:           "missing uuid is idempotent no-op with no dispatch",
			groupArg:       nil,
			edgeUUID:       "edge-nobody",
			wantDeleted:    []int{0},
			wantDispatches: 0,
		},
		{
			name:     "cross-scope uuid resolves as missing and never dispatches",
			groupArg: &groupA,
			edgeUUID: edgeDeleteUUID,
			seed:     func(store *recordingStores) { seedScopedEdge(store, groupB) },
			// The stored edge lives only under group B, so the resolve leg
			// through group A's view finds nothing: identical to missing,
			// and group B's data is never mutated.
			wantDeleted:    []int{0},
			wantDispatches: 0,
			verify: func(t *testing.T, scenario *edgeDeleteEnv) {
				if _, ok := helperStoredEdge(scenario.env.store, edgeDeleteUUID); !ok {
					t.Fatal("the other group's edge must stay untouched")
				}
			},
		},
		{
			name:            "retry after success returns zero and dispatches nothing",
			groupArg:        nil,
			edgeUUID:        edgeDeleteUUID,
			seed:            func(store *recordingStores) { seedScopedEdge(store, groupA) },
			repeat:          2,
			wantDeleted:     []int{1, 0},
			wantDispatches:  1,
			wantDeleteGroup: groupA,
		},
		{
			name:           "blank uuid rejected before any dispatch",
			groupArg:       nil,
			edgeUUID:       "",
			wantDeleted:    []int{0},
			wantErr:        true,
			wantKind:       grapherr.KindValidation,
			wantDispatches: 0,
		},
		{
			name:           "whitespace uuid rejected before any dispatch",
			groupArg:       nil,
			edgeUUID:       "   ",
			wantDeleted:    []int{0},
			wantErr:        true,
			wantKind:       grapherr.KindValidation,
			wantDispatches: 0,
		},
		{
			name:     "invalid group rejected before any dispatch",
			groupArg: &invalidGroup,
			edgeUUID: edgeDeleteUUID,
			seed:     func(store *recordingStores) { seedScopedEdge(store, groupA) },
			// The validation fires inside scope resolution, before any
			// resolve read, so the seeded edge also survives untouched.
			wantDeleted:    []int{0},
			wantErr:        true,
			wantKind:       grapherr.KindValidation,
			wantDispatches: 0,
		},
		{
			name:        "resolve read failure is definite no-deletion",
			groupArg:    nil,
			edgeUUID:    edgeDeleteUUID,
			seed:        func(store *recordingStores) { seedScopedEdge(store, groupA) },
			resolveErr:  grapherr.NewTransportError("scripted-resolve", errors.New("connection reset")),
			wantDeleted: []int{0},
			wantErr:     true,
			wantKind:    grapherr.KindTransport,
			// A resolve failure dispatched no delete, so it must stay a
			// plain classified error, never the unknown-outcome marker.
			wantDispatches: 0,
		},
		{
			name:        "delete dispatch failure is unknown outcome (transport)",
			groupArg:    nil,
			edgeUUID:    edgeDeleteUUID,
			seed:        func(store *recordingStores) { seedScopedEdge(store, groupA) },
			deleteErr:   grapherr.NewTransportError("scripted-delete", errors.New("connection reset")),
			wantDeleted: []int{0},
			wantErr:     true,
			wantUnknown: true,
			wantKind:    grapherr.KindTransport,
			// The marker proves the dispatch; the taxonomy must stay
			// reachable through the unwrap chain, never flattened.
			wantDispatches:  1,
			wantDeleteGroup: groupA,
		},
		{
			name:            "delete dispatch failure is unknown outcome (query)",
			groupArg:        nil,
			edgeUUID:        edgeDeleteUUID,
			seed:            func(store *recordingStores) { seedScopedEdge(store, groupA) },
			deleteErr:       grapherr.QueryError("scripted-delete", errors.New("server error")),
			wantDeleted:     []int{0},
			wantErr:         true,
			wantUnknown:     true,
			wantKind:        grapherr.KindQuery,
			wantDispatches:  1,
			wantDeleteGroup: groupA,
		},
		{
			name:            "delete dispatch carries the resolved view",
			groupArg:        &groupB,
			edgeUUID:        edgeDeleteUUID,
			seed:            func(store *recordingStores) { seedScopedEdge(store, groupB) },
			wantDeleted:     []int{1},
			wantDispatches:  1,
			wantDeleteGroup: groupB,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			scenario := newEdgeDeleteEnv(t)
			if tc.seed != nil {
				tc.seed(scenario.env.store)
			}
			scenario.resolveErr = tc.resolveErr
			scenario.helpers.err = tc.deleteErr

			calls := max(tc.repeat, 1)
			if len(tc.wantDeleted) != calls {
				t.Fatalf("test bug: %d calls but %d expected results", calls, len(tc.wantDeleted))
			}
			for i := range calls {
				result, err := scenario.env.g.DeleteEntityEdge(t.Context(), tc.groupArg, tc.edgeUUID)
				if result.Deleted != tc.wantDeleted[i] {
					t.Fatalf("call %d Deleted = %d, want %d", i, result.Deleted, tc.wantDeleted[i])
				}
				if tc.wantErr {
					if err == nil {
						t.Fatalf("call %d expected an error", i)
					}
					if _, isUnknown := errors.AsType[*DeleteEntityEdgeError](err); isUnknown != tc.wantUnknown {
						t.Fatalf("unknown-outcome marker = %v, want %v (err %v)", isUnknown, tc.wantUnknown, err)
					}
					ge, ok := errors.AsType[*grapherr.Error](err)
					if !ok || ge.Kind != tc.wantKind {
						t.Fatalf("error kind = %v, want %v through the unwrap chain", err, tc.wantKind)
					}
				} else if err != nil {
					t.Fatalf("call %d unexpected error: %v", i, err)
				}
			}

			if got := countEdgeDeletes(scenario.env.store); got != tc.wantDispatches {
				t.Fatalf("delete dispatches = %d, want %d (order %v)", got, tc.wantDispatches, scenario.env.store.writeOrder())
			}
			var wantGroups []string
			if tc.wantDeleteGroup != "" {
				wantGroups = []string{tc.wantDeleteGroup}
			}
			if !slices.Equal(scenario.helpers.gotGroups, wantGroups) {
				t.Fatalf("dispatched view groups = %v, want %v", scenario.helpers.gotGroups, wantGroups)
			}
			if tc.verify != nil {
				tc.verify(t, scenario)
			}
		})
	}
}

func TestDeleteEntityEdgeAfterClose(t *testing.T) {
	t.Parallel()
	scenario := newEdgeDeleteEnv(t)
	seedScopedEdge(scenario.env.store, testGroupID)
	requireNoError(t, scenario.env.g.Close())

	result, err := scenario.env.g.DeleteEntityEdge(t.Context(), nil, edgeDeleteUUID)
	if err == nil {
		t.Fatal("a post-close call must fail")
	}
	if result.Deleted != 0 {
		t.Fatalf("a rejected call carries no count, got %d", result.Deleted)
	}
	// Admission precedes every dispatch, so the rejection is a definite
	// no-deletion, never an unknown-outcome error.
	if _, isUnknown := errors.AsType[*DeleteEntityEdgeError](err); isUnknown {
		t.Fatalf("post-close rejection must never be unknown-outcome: %v", err)
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindCancelled {
		t.Fatalf("post-close error = %v, want the shutdown rejection (Canceled kind wrapping ErrShutdown)", err)
	}
	if !errors.Is(err, grapherr.ErrShutdown) {
		t.Fatalf("post-close error must wrap the shutdown sentinel: %v", err)
	}
	if got := countEdgeDeletes(scenario.env.store); got != 0 {
		t.Fatalf("post-close call dispatches nothing, got %d deletes", got)
	}
}
