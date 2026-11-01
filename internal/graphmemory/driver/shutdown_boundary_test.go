package driver

import (
	"context"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"
)

// Shutdown admission closing while a blocking server round trip is in
// flight must stop the NEXT dispatch: the DeleteGroup list below parks
// past every boundary check, Close stops admission, and the irreversible
// drop must never leave the package once the list returns. Close still
// drains the parked dispatch to completion before teardown.
func TestDeleteGroupShutdownDuringListNeverDrops(t *testing.T) {
	baseline := runtime.NumGoroutine()
	h := newTestHarness(t)
	h.ops.graphs = []string{"chat-d01-list"}

	// Park the listing round trip mid-dispatch; the fake seam keeps counting
	// lists and drops through the wrapped base functions.
	blockList := make(chan struct{})
	listEntered := make(chan struct{}, 1)
	base := h.ops.asServerOps()
	h.root.ops = serverOps{
		connect: base.connect,
		listGraphs: func(ctx context.Context, client *falkordb.FalkorDB) ([]string, error) {
			listEntered <- struct{}{}
			<-blockList
			return base.listGraphs(ctx, client)
		},
		dropGraph: base.dropGraph,
	}

	deleteDone := make(chan error, 1)
	go func() { deleteDone <- h.root.DeleteGroup(t.Context(), "chat-d01-list") }()
	<-listEntered

	closeDone := make(chan error, 1)
	go func() { closeDone <- h.root.Close() }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close returned %v while the delete still holds admission", err)
	case <-h.root.shutdownCtx.Done():
	}
	close(blockList)

	assertShutdownSentinel(t, <-deleteDone)
	if got := h.ops.dropEntered.Load(); got != 0 {
		t.Fatalf("drop entered %d times after shutdown admission closed, want 0", got)
	}
	if got := h.ops.drops.Load(); got != 0 {
		t.Fatalf("drops = %d after shutdown admission closed, want 0", got)
	}
	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Close did not finish after the delete returned")
	}
	assertNoGoroutineLeak(t, baseline)
}

// The administrative rebuild drops one index at a time; shutdown admission
// closing while the first DROP statement is in flight must stop every
// further DROP of the sequence, with the rebuild caller receiving the
// shutdown sentinel rather than a caller-cancellation error.
func TestBuildIndicesShutdownBetweenDropsStopsDispatch(t *testing.T) {
	baseline := runtime.NumGoroutine()
	h := newTestHarness(t)

	firstDropEntered := make(chan struct{}, 1)
	releaseFirstDrop := make(chan struct{})
	var drops atomic.Int32
	h.root.initializer = &falkorIndexInitializer{
		root: h.root,
		run: func(context.Context, *falkordb.FalkorDB, string, string, *falkordb.QueryOptions) error {
			if drops.Add(1) == 1 {
				firstDropEntered <- struct{}{}
				<-releaseFirstDrop
			}
			return nil
		},
		introspect: func(context.Context, *falkordb.FalkorDB, string, *falkordb.QueryOptions) ([]indexRecord, error) {
			return []indexRecord{
				{label: "Entity", entityType: entityTypeNode, types: map[string]any{"name": []any{kindNameRange}}},
				{label: "Community", entityType: entityTypeNode, types: map[string]any{"name": []any{kindNameRange}}},
			}, nil
		},
	}

	buildDone := make(chan error, 1)
	go func() {
		buildDone <- h.root.BuildIndicesAndConstraints(t.Context(), "chat-d01-ddl", true)
	}()
	<-firstDropEntered

	closeDone := make(chan error, 1)
	go func() { closeDone <- h.root.Close() }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close returned %v while the rebuild still holds admission", err)
	case <-h.root.shutdownCtx.Done():
	}
	close(releaseFirstDrop)

	assertShutdownSentinel(t, <-buildDone)
	if got := drops.Load(); got != 1 {
		t.Fatalf("DROP statements dispatched = %d, want the sequence stopped at 1 after shutdown admission closed", got)
	}
	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Close did not finish after the rebuild returned")
	}
	assertNoGoroutineLeak(t, baseline)
}
