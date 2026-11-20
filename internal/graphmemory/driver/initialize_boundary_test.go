package driver

import (
	"context"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"
)

// Shutdown admission closing while the LAST DDL statement of an
// initialization attempt is in flight must stop the final verification
// introspection: it is one more read command leaving the package, and the
// promise is no further package command dispatch once admission closed. The
// first introspection reports an empty inventory so every planned statement
// dispatches, the last one parks, and Close lands between it and the
// verification read.
func TestInitializeShutdownAfterLastDDLStopsFinalIntrospect(t *testing.T) {
	baseline := runtime.NumGoroutine()
	h := newTestHarness(t)

	// The plan length is derived, not hardcoded, so the test tracks the
	// statement inventory instead of pinning a count.
	settings := VectorSettings{Dimension: h.root.cfg.VectorDimension, Metric: h.root.cfg.Metric}
	total := int32(len(indexPlan(settings)))
	var runs, introspects atomic.Int32
	lastDDLEntered := make(chan struct{}, 1)
	releaseLastDDL := make(chan struct{})
	h.root.initializer = &falkorIndexInitializer{
		root: h.root,
		run: func(context.Context, *falkordb.FalkorDB, string, string, *falkordb.QueryOptions) error {
			if runs.Add(1) == total {
				lastDDLEntered <- struct{}{}
				<-releaseLastDDL
			}
			return nil
		},
		introspect: func(context.Context, *falkordb.FalkorDB, string, *falkordb.QueryOptions) ([]indexRecord, error) {
			// Empty inventory: nothing is covered, so every statement runs
			// and only the pre-plan read happens before the gated one.
			introspects.Add(1)
			return nil, nil
		},
	}

	view := h.root.View(strPtr("chat-final-introspect"))
	initDone := make(chan error, 1)
	go func() { initDone <- view.EnsureReady(t.Context()) }()
	<-lastDDLEntered

	closeDone := make(chan error, 1)
	go func() { closeDone <- h.root.Close() }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close returned %v while the attempt still holds admission", err)
	case <-h.root.shutdownCtx.Done():
	}
	close(releaseLastDDL)

	assertShutdownSentinel(t, <-initDone)
	if got := runs.Load(); got != total {
		t.Fatalf("DDL statements dispatched = %d, want %d", got, total)
	}
	if got := introspects.Load(); got != 1 {
		t.Fatalf("introspections dispatched = %d, want 1: the final verification read must not leave the package after shutdown admission closed", got)
	}
	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Close did not finish after the attempt returned")
	}
	assertNoGoroutineLeak(t, baseline)
}
