package grapherr_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

func TestErrorKindClassification(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		err  error
		want grapherr.Kind
	}{
		{"validation", grapherr.NewValidationError("add-episode", "episode name must not be empty"), grapherr.KindValidation},
		{"readiness", grapherr.NewReadinessError("search", "vector index edges_embedding_idx missing", nil), grapherr.KindReadiness},
		{"readiness with cause", grapherr.NewReadinessError("build-indices", "index creation failed", errors.New("quota exceeded")), grapherr.KindReadiness},
		{"canceled", grapherr.NewCancelledError("add-episode", context.Canceled), grapherr.KindCancelled},
		{"transport", grapherr.NewTransportError("edge-save", errors.New("connection refused")), grapherr.KindTransport},
		{"query", grapherr.QueryError("node-get", errors.New("syntax error")), grapherr.KindQuery},
		{"zero value defaults to query", &grapherr.Error{Op: "op"}, grapherr.KindQuery},
	}
	for _, tc := range cases {
		ge, ok := errors.AsType[*grapherr.Error](tc.err)
		if !ok {
			t.Errorf("%s: %v is not a *grapherr.Error", tc.name, tc.err)
			continue
		}
		if ge.Kind != tc.want {
			t.Errorf("%s: kind %d, want %d", tc.name, ge.Kind, tc.want)
		}
	}
}

func TestErrorShutdownSentinel(t *testing.T) {
	t.Parallel()
	rejected := grapherr.NewCancelledError("add-episode", grapherr.ErrShutdown)
	if !errors.Is(rejected, grapherr.ErrShutdown) {
		t.Errorf("shutdown sentinel must be reachable through the Canceled error, got %v", rejected)
	}
	ge, ok := errors.AsType[*grapherr.Error](rejected)
	if !ok || ge.Kind != grapherr.KindCancelled {
		t.Errorf("close rejection must carry the Canceled kind, got %v", rejected)
	}
	plain := grapherr.NewCancelledError("add-episode", context.Canceled)
	if errors.Is(plain, grapherr.ErrShutdown) {
		t.Errorf("caller cancellation must not match the shutdown sentinel")
	}
}

func TestErrorMessageSelfContained(t *testing.T) {
	t.Parallel()
	cause := errors.New("connection refused by falkordb:6379")
	cases := []error{
		grapherr.NewValidationError("add-episode", "episode name must not be empty"),
		grapherr.NewReadinessError("search", "vector index edges_embedding_idx missing", nil),
		grapherr.NewCancelledError("add-episode", context.Canceled),
		grapherr.NewTransportError("edge-save", cause),
		grapherr.QueryError("node-get", cause),
	}
	for _, err := range cases {
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok {
			t.Fatalf("%v is not a *grapherr.Error", err)
		}
		msg := err.Error()
		if !strings.Contains(msg, ge.Op) {
			t.Errorf("message %q omits the operation %q", msg, ge.Op)
		}
		if ge.Detail != "" && !strings.Contains(msg, ge.Detail) {
			t.Errorf("message %q omits the detail %q", msg, ge.Detail)
		}
		if ge.Cause != nil {
			if !strings.Contains(msg, ge.Cause.Error()) {
				t.Errorf("message %q omits the cause %q", msg, ge.Cause)
			}
			if strings.HasSuffix(msg, ge.Cause.Error()) {
				t.Errorf("message %q ends with the bare wrapped cause; recovery guidance is missing", msg)
			}
		}
	}
}
