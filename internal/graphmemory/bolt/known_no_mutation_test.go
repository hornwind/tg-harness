package bolt

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func markedKnownNoMutation(err error) bool {
	var marked interface{ KnownNoMutation() bool }
	return errors.As(err, &marked) && marked.KnownNoMutation()
}

func TestEntityEdgeSavePreflightMarksKnownNoMutation(t *testing.T) {
	ctx := t.Context()

	t.Run("pure prevalidation retains kind without statements", func(t *testing.T) {
		h := newNodeHarness(t)
		bad := entityEdgeBuilder("r2", "s1", "t1")
		bad.FactEmbedding = []float32{1, 2, 3}

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{
			entityEdgeBuilder("r1", "s1", "t1"),
			bad,
		})
		if err == nil {
			t.Fatal("expected a prevalidation rejection")
		}
		if !markedKnownNoMutation(err) {
			t.Fatalf("prevalidation rejection must carry the no-mutation proof: %v", err)
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindValidation || ge.Op != opSaveEntityEdges {
			t.Fatalf("wrapped error lost its kind or operation: %T %v", err, err)
		}
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("prevalidation dispatched %d statements, want none", len(got))
		}
	})

	t.Run("prevalidation preserves the wrapped cause", func(t *testing.T) {
		h := newNodeHarness(t)
		bad := entityEdgeBuilder("r1", "s1", "t1")
		bad.GroupID = "invalid group!"

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{bad})
		if err == nil {
			t.Fatal("expected a partition validation rejection")
		}
		if !markedKnownNoMutation(err) {
			t.Fatalf("preflight rejection must carry the no-mutation proof: %v", err)
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindValidation || ge.Op != opSaveEntityEdges {
			t.Fatalf("wrapped error lost its kind or operation: %T %v", err, err)
		}
		cause, ok := errors.AsType[*grapherr.Error](ge.Cause)
		if !ok || cause.Op != "validate-group-id" {
			t.Fatalf("wrapped cause = %T %v, want validate-group-id", ge.Cause, ge.Cause)
		}
	})

	t.Run("endpoint rejection marks after reads only", func(t *testing.T) {
		state := newGraphState()
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "t1"})
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{entityEdgeBuilder("r1", "s1", "t1")})
		if err == nil {
			t.Fatal("expected a dangling endpoint rejection")
		}
		if !markedKnownNoMutation(err) {
			t.Fatalf("endpoint preflight rejection must carry the no-mutation proof: %v", err)
		}
		if got := h.fake.writes(); len(got) != 0 {
			t.Fatalf("endpoint rejection dispatched %d writes, want none", len(got))
		}
	})

	t.Run("cancellation before dispatch is marked", func(t *testing.T) {
		h := newNodeHarness(t)
		cancelled, cancel := context.WithCancel(t.Context())
		cancel()

		err := h.store.SaveEntityEdgeBatch(cancelled, []models.EntityEdge{entityEdgeBuilder("r1", "s1", "t1")})
		if err == nil {
			t.Fatal("expected a cancellation rejection")
		}
		if !markedKnownNoMutation(err) {
			t.Fatalf("pre-dispatch cancellation must carry the no-mutation proof: %v", err)
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindCancelled {
			t.Fatalf("cancellation lost its kind: %T %v", err, err)
		}
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("pre-dispatch cancellation dispatched %d statements, want none", len(got))
		}
	})
}

func TestEntityEdgeSaveDispatchFailureIsNotMarkedKnownNoMutation(t *testing.T) {
	for _, tc := range []struct {
		name string
		want *grapherr.Error
	}{
		{
			name: "validation-kind dispatch failure",
			want: grapherr.NewValidationError(opSaveEntityEdges, "storage rejected after dispatch"),
		},
		{
			name: "cancelled-kind dispatch failure",
			want: grapherr.NewCancelledError(opSaveEntityEdges, errors.New("cancelled after dispatch")),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			state := newGraphState()
			for _, uuid := range []string{"s1", "t1"} {
				state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: uuid})
			}
			h := newNodeHarness(t)
			h.fake.respond = func(query string, params map[string]any) ([]map[string]any, error) {
				if strings.Contains(query, "UNWIND $entity_edges") {
					return nil, tc.want
				}
				return state.respond(query, params)
			}

			err := h.store.SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{entityEdgeBuilder("r1", "s1", "t1")})
			if err == nil {
				t.Fatal("expected the scripted dispatch failure")
			}
			if markedKnownNoMutation(err) {
				t.Fatalf("a dispatch failure must not carry the no-mutation proof: %v", err)
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("dispatch failure lost its original error: %v", err)
			}
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != tc.want.Kind {
				t.Fatalf("dispatch failure lost its kind: %T %v", err, err)
			}
		})
	}
}
