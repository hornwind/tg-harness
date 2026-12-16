package driver

import (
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
	t.Run("prevalidation", func(t *testing.T) {
		exec := newRecordingExecutor()
		bad := validEdge("bad-e")
		bad.FactEmbedding = []float32{1, 2, 3}
		err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{
			validEdge("ok-e"),
			bad,
		})
		if err == nil {
			t.Fatal("expected a prevalidation rejection")
		}
		if !markedKnownNoMutation(err) {
			t.Fatalf("prevalidation rejection must carry the no-mutation proof: %v", err)
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindValidation || ge.Op != opEntityEdgeSave {
			t.Fatalf("wrapped error lost its kind or operation: %T %v", err, err)
		}
		if got := exec.statementCount(); got != 0 {
			t.Fatalf("prevalidation dispatched %d statements, want none", got)
		}
	})

	t.Run("existing row read", func(t *testing.T) {
		exec := newRecordingExecutor()
		exec.respond = func(stmt repoStatement) ([]map[string]any, error) {
			if strings.Contains(stmt.query, "RELATES_TO {uuid: $uuid}") {
				return nil, grapherr.NewCancelledError(opEntityEdgeGet, errors.New("read rejected before dispatch"))
			}
			return nil, nil
		}
		err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{validEdge("read-e")})
		if err == nil {
			t.Fatal("expected a read rejection")
		}
		if !markedKnownNoMutation(err) {
			t.Fatalf("pre-write read rejection must carry the no-mutation proof: %v", err)
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindCancelled || ge.Op != opEntityEdgeGet {
			t.Fatalf("wrapped read error lost its kind or operation: %T %v", err, err)
		}
		if got := exec.writes(); len(got) != 0 {
			t.Fatalf("read rejection dispatched %d writes, want none", len(got))
		}
	})

	t.Run("row composition", func(t *testing.T) {
		stored := validEdge("compose-e")
		stored.Attributes = models.Attributes{"tags": []string{"old"}}
		exec := newRecordingExecutor()
		exec.respond = func(stmt repoStatement) ([]map[string]any, error) {
			if strings.Contains(stmt.query, "RELATES_TO {uuid: $uuid}") {
				return []map[string]any{entityEdgeReadRow(stored)}, nil
			}
			return nil, nil
		}
		incoming := validEdge("compose-e")
		incoming.Attributes = models.Attributes{"tags": []int64{1}}
		err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{incoming})
		if err == nil {
			t.Fatal("expected a row composition rejection")
		}
		if !markedKnownNoMutation(err) {
			t.Fatalf("row composition rejection must carry the no-mutation proof: %v", err)
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindValidation {
			t.Fatalf("row composition error lost its kind: %T %v", err, err)
		}
		if got := exec.writes(); len(got) != 0 {
			t.Fatalf("row composition rejection dispatched %d writes, want none", len(got))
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
			want: grapherr.NewValidationError(opEntityEdgeSave, "storage rejected after dispatch"),
		},
		{
			name: "cancelled-kind dispatch failure",
			want: grapherr.NewCancelledError(opEntityEdgeSave, errors.New("cancelled after dispatch")),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exec := newRecordingExecutor()
			exec.respond = func(stmt repoStatement) ([]map[string]any, error) {
				if strings.Contains(stmt.query, "UNWIND $entity_edges") {
					return nil, tc.want
				}
				return nil, nil
			}
			err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{validEdge("dispatch-e")})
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
