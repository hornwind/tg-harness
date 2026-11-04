package graphmemory

import (
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

func TestMutationOutcomeVocabulary(t *testing.T) {
	t.Parallel()
	vocabulary := []struct {
		outcome MutationOutcome
		want    string
	}{
		{OutcomePredispatchFailed, "predispatch-failed"},
		{OutcomeCompleted, "completed"},
		{OutcomeCompletedWithWarning, "completed-with-warning"},
		{OutcomePartialOrUnknown, "partial-or-unknown"},
	}
	for _, tc := range vocabulary {
		if string(tc.outcome) != tc.want {
			t.Errorf("outcome value = %q, want %q (the strings cross the service and tool boundary verbatim)", tc.outcome, tc.want)
		}
	}
}

func TestDispatchBoundaryZeroValue(t *testing.T) {
	t.Parallel()
	var b dispatchBoundary
	if b.Crossed() {
		t.Fatal("the zero-value boundary must not be crossed")
	}
	if got := b.FailureOutcome(); got != OutcomePredispatchFailed {
		t.Fatalf("zero-value failure outcome = %q, want %q", got, OutcomePredispatchFailed)
	}
}

func TestDispatchBoundaryCross(t *testing.T) {
	t.Parallel()
	var b dispatchBoundary
	b.Cross()
	if !b.Crossed() {
		t.Fatal("Cross must mark the boundary crossed")
	}
	if got := b.FailureOutcome(); got != OutcomePartialOrUnknown {
		t.Fatalf("failure outcome after Cross = %q, want %q", got, OutcomePartialOrUnknown)
	}
	// Crossing is idempotent: a later mutation cannot retroactively make
	// an earlier failure predispatch.
	b.Cross()
	if !b.Crossed() {
		t.Fatal("a second Cross must keep the boundary crossed")
	}
	if got := b.FailureOutcome(); got != OutcomePartialOrUnknown {
		t.Fatalf("failure outcome after a second Cross = %q, want %q", got, OutcomePartialOrUnknown)
	}
}

func TestDispatchBoundaryConcurrentCross(t *testing.T) {
	t.Parallel()
	var b dispatchBoundary
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			b.Cross()
			_ = b.Crossed()
		})
	}
	wg.Wait()
	if !b.Crossed() {
		t.Fatal("the boundary must be crossed after the concurrent fan-out")
	}
}

func TestDispatchBoundaryWrapFailure(t *testing.T) {
	t.Parallel()
	cause := grapherr.NewTransportError("scripted-op", errors.New("connection reset"))

	var before dispatchBoundary
	if got := before.wrapFailure("op-x", "uuid-1", cause); got != cause {
		t.Fatalf("an uncrossed boundary must pass the failure through unchanged, got %v", got)
	}
	if got := before.wrapFailure("op-x", "uuid-1", nil); got != nil {
		t.Fatalf("a nil failure must stay nil before the boundary, got %v", got)
	}

	var after dispatchBoundary
	after.Cross()
	wrapped := after.wrapFailure("op-x", "uuid-1", cause)
	marker, ok := errors.AsType[*PartialOrUnknownError](wrapped)
	if !ok {
		t.Fatalf("a crossed boundary must wrap the failure in the unknown-outcome marker, got %v", wrapped)
	}
	if marker.Op != "op-x" {
		t.Fatalf("marker Op = %q, want %q", marker.Op, "op-x")
	}
	if marker.TargetUUID != "uuid-1" {
		t.Fatalf("marker TargetUUID = %q, want %q", marker.TargetUUID, "uuid-1")
	}
	if !errors.Is(marker, cause) {
		t.Fatal("the marker must wrap the cause so errors.Is matches it")
	}
	ge, ok := errors.AsType[*grapherr.Error](marker)
	if !ok || ge.Kind != grapherr.KindTransport {
		t.Fatalf("the taxonomy must stay classifiable through the unwrap chain, got %v", marker)
	}
	if got := after.wrapFailure("op-x", "uuid-1", nil); got != nil {
		t.Fatalf("a nil failure must stay nil after the boundary, got %v", got)
	}
}

func TestPartialOrUnknownErrorMessage(t *testing.T) {
	t.Parallel()
	cause := grapherr.NewTransportError("scripted-op", errors.New("connection reset"))

	var b dispatchBoundary
	b.Cross()
	wrapped := b.wrapFailure("remove-episode-scoped", "ep-42", cause)
	marker, ok := errors.AsType[*PartialOrUnknownError](wrapped)
	if !ok {
		t.Fatalf("a crossed boundary must wrap the failure in the unknown-outcome marker, got %v", wrapped)
	}
	msg := marker.Error()
	for _, want := range []string{
		"remove-episode-scoped",
		"ep-42",
		"no completed count applies",
		"inspect the current graph state before retrying",
		cause.Error(),
	} {
		if !strings.Contains(msg, want) {
			t.Errorf("message %q must contain %q", msg, want)
		}
	}

	unknownTarget := b.wrapFailure("save-batch", "", cause)
	empty, ok := errors.AsType[*PartialOrUnknownError](unknownTarget)
	if !ok {
		t.Fatalf("a crossed boundary must wrap the failure regardless of the target, got %v", unknownTarget)
	}
	if empty.TargetUUID != "" {
		t.Fatalf("an unknown target must stay empty, got %q", empty.TargetUUID)
	}
	if strings.Contains(empty.Error(), "target") {
		t.Fatalf("an unknown target must omit the target wording: %q", empty.Error())
	}
}
