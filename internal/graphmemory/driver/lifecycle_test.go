package driver

import (
	"context"
	"errors"
	"os"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"
	"github.com/redis/go-redis/v9"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// closeCountingConn counts pool closes by shadowing the embedded client
// interface; nothing but Close is ever called on it.
type closeCountingConn struct {
	redis.UniversalClient
	closes atomic.Int32
}

func (c *closeCountingConn) Close() error {
	c.closes.Add(1)
	return nil
}

// Close must drain tracked work whose caller already gave up: the parked
// initialization and the parked administrative drop below both run with
// canceled caller contexts, and Close still waits for the server-side work
// before teardown, because caller cancellation stops waiting, never
// untracks blocking work.
func TestCloseDrainsTrackedWorkAndBlocksLaterDispatch(t *testing.T) {
	baseline := runtime.NumGoroutine()
	h := newTestHarness(t)

	h.init.gate = make(chan struct{})
	h.init.started = make(chan struct{}, 1)
	initView := h.root.View(strPtr("chat-drain"))
	runnerCtx, cancelRunner := context.WithCancel(context.Background())
	initDone := make(chan error, 1)
	go func() { initDone <- initView.EnsureReady(runnerCtx) }()
	<-h.init.started
	cancelRunner()

	h.ops.graphs = []string{"chat-drain"}
	h.ops.blockDrop = make(chan struct{})
	dropCtx, cancelDrop := context.WithCancel(context.Background())
	dropDone := make(chan error, 1)
	go func() { dropDone <- h.root.DeleteGroup(dropCtx, "chat-drain") }()
	// Wait for the drop dispatch to have entered before canceling: the
	// caller-context boundary before the drop must observe a live context
	// here, because this dispatch is already past it.
	waitFor(t, func() bool { return h.ops.dropEntered.Load() == 1 })
	cancelDrop()

	closeDone := make(chan error, 1)
	go func() { closeDone <- h.root.Close() }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close returned %v while tracked work is still running", err)
	case <-time.After(250 * time.Millisecond):
	}

	close(h.init.gate)
	close(h.ops.blockDrop)
	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Close did not finish after tracked work completed")
	}

	// The drained initialization caller gets the shutdown rejection (its
	// outcome is discarded); the completed drop reports its own outcome.
	assertShutdownSentinel(t, <-initDone)
	if err := <-dropDone; err != nil {
		t.Fatalf("completed dispatch must report its own success: %v", err)
	}

	assertShutdownSentinel(t, initView.EnsureReady(t.Context()))
	assertNoGoroutineLeak(t, baseline)
}

func TestCloseIdempotent(t *testing.T) {
	baseline := runtime.NumGoroutine()

	// Close before any first use: the lazy client handle was never built
	// and teardown must succeed without one.
	h := newTestHarness(t)
	if err := h.root.Close(); err != nil {
		t.Fatalf("Close with no client built: %v", err)
	}
	if err := h.root.Close(); err != nil {
		t.Fatalf("second Close must be idempotent: %v", err)
	}
	if got := h.ops.connects.Load(); got != 0 {
		t.Fatalf("Close must not build a client, got %d connects", got)
	}

	// With a built client, the underlying pool close runs exactly once
	// no matter how often Close is called.
	h2 := newTestHarness(t)
	conn := &closeCountingConn{}
	h2.ops.client = &falkordb.FalkorDB{Conn: conn}
	if _, err := h2.root.control(t.Context()); err != nil {
		t.Fatalf("control: %v", err)
	}
	if err := h2.root.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := h2.root.Close(); err != nil {
		t.Fatalf("repeat Close: %v", err)
	}
	if got := conn.closes.Load(); got != 1 {
		t.Fatalf("pool closed %d times, want exactly 1", got)
	}
	assertNoGoroutineLeak(t, baseline)
}

func TestConcurrentCloseSingleTeardown(t *testing.T) {
	baseline := runtime.NumGoroutine()
	h := newTestHarness(t)
	conn := &closeCountingConn{}
	h.ops.client = &falkordb.FalkorDB{Conn: conn}
	if _, err := h.root.control(t.Context()); err != nil {
		t.Fatalf("control: %v", err)
	}

	const closers = 8
	errs := make([]error, closers)
	var wg sync.WaitGroup
	for i := range closers {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			errs[i] = h.root.Close()
		}(i)
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("concurrent Close %d returned %v, want nil", i, err)
		}
	}
	if got := conn.closes.Load(); got != 1 {
		t.Fatalf("teardown ran %d times, want exactly 1", got)
	}
	assertNoGoroutineLeak(t, baseline)
}

func TestCloseDuringInitializationDrains(t *testing.T) {
	baseline := runtime.NumGoroutine()
	h := newTestHarness(t)
	h.init.gate = make(chan struct{})
	h.init.started = make(chan struct{}, 1)
	view := h.root.View(strPtr("chat-close-init"))
	done := make(chan error, 1)
	go func() { done <- view.EnsureReady(t.Context()) }()
	<-h.init.started

	closeDone := make(chan error, 1)
	go func() { closeDone <- h.root.Close() }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close returned %v while initialization is in flight", err)
	case <-time.After(250 * time.Millisecond):
	}

	close(h.init.gate)
	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Close must drain the in-flight initialization")
	}
	// The drained attempt's outcome is discarded: its caller gets the
	// shutdown rejection instead of the initialization result.
	assertShutdownSentinel(t, <-done)
	assertShutdownSentinel(t, view.EnsureReady(t.Context()))
	assertNoGoroutineLeak(t, baseline)
}

func TestPostCloseCallsCarryShutdownSentinel(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	view := h.root.View(strPtr("chat-post"))
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	if err := h.root.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	assertShutdownSentinel(t, view.EnsureReady(t.Context()))
	assertShutdownSentinel(t, h.root.RetryInitialization(t.Context(), view.GraphKey()))
	assertShutdownSentinel(t, h.root.DeleteGroup(t.Context(), "chat-post"))
}

func TestDeleteGroupMissingGraphSucceeds(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	h.ops.graphs = []string{"unrelated"}
	view := h.root.View(strPtr("chat-absent"))
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}

	if err := h.root.DeleteGroup(t.Context(), "chat-absent"); err != nil {
		t.Fatalf("missing graph must succeed: %v", err)
	}
	if got := h.ops.drops.Load(); got != 0 {
		t.Fatalf("nothing must be dropped for a missing graph, got %d drops", got)
	}
	if state := h.root.Readiness("chat-absent").State; state != StateUninitialized {
		t.Fatalf("state = %s, want uninitialized", state)
	}
	// The next first use re-runs readiness.
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("re-initialization after delete: %v", err)
	}
	if got := h.init.attempts.Load(); got != 2 {
		t.Fatalf("attempts = %d, want 2", got)
	}
}

func TestDeleteGroupResetsReadiness(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	h.ops.graphs = []string{"chat-reset"}
	view := h.root.View(strPtr("chat-reset"))
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}

	if err := h.root.DeleteGroup(t.Context(), "chat-reset"); err != nil {
		t.Fatalf("DeleteGroup: %v", err)
	}
	if got := h.ops.drops.Load(); got != 1 {
		t.Fatalf("drops = %d, want 1", got)
	}
	if key := h.ops.lastDropped(); key != "chat-reset" {
		t.Fatalf("dropped key = %q, want chat-reset", key)
	}
	if state := h.root.Readiness("chat-reset").State; state != StateUninitialized {
		t.Fatalf("state = %s, want uninitialized", state)
	}
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("next first use must re-initialize: %v", err)
	}
	if got := h.init.attempts.Load(); got != 2 {
		t.Fatalf("attempts = %d, want 2", got)
	}
}

// The default key is administratively deletable like any other: the unset
// and underscore groups route to default_db and the explicit empty group
// routes to the empty key, with identical reset semantics.
func TestDeleteGroupOnDefaultKeyResets(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	cases := []struct {
		groupID string
		wantKey string
	}{
		{"_", "default_db"},
		{"", ""},
		{"chat-key", "chat-key"},
	}
	for _, tc := range cases {
		h.ops.graphs = []string{tc.wantKey}
		view := h.root.View(strPtr(tc.groupID))
		if err := view.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady(%q): %v", tc.groupID, err)
		}
		if err := h.root.DeleteGroup(t.Context(), tc.groupID); err != nil {
			t.Fatalf("DeleteGroup(%q): %v", tc.groupID, err)
		}
		if state := h.root.Readiness(tc.wantKey).State; state != StateUninitialized {
			t.Fatalf("group %q: key %q state = %s, want uninitialized", tc.groupID, tc.wantKey, state)
		}
		if key := h.ops.lastDropped(); key != tc.wantKey {
			t.Fatalf("group %q dropped key %q, want %q", tc.groupID, key, tc.wantKey)
		}
	}
}

func TestDeleteGroupInvalidGroupRejected(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	err := h.root.DeleteGroup(t.Context(), "bad group!")
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindValidation {
		t.Fatalf("invalid group ID must be a Validation rejection, got %v", err)
	}
	if got := h.ops.connects.Load(); got != 0 {
		t.Fatalf("rejected input must dispatch nothing, got %d connects", got)
	}
	if got := h.ops.drops.Load(); got != 0 {
		t.Fatalf("rejected input must drop nothing, got %d drops", got)
	}
}

// Environment guard for the live-server lifecycle smoke, following the
// shared convention: the address points at a locally started pinned-image
// container and the digest documents which image is running.
const (
	envTestAddr   = "GRAPHMEMORY_TEST_ADDR"
	envTestDigest = "GRAPHMEMORY_TEST_DIGEST"

	pinnedImageDigest = "sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195"
)

// TestIntegration_LifecycleDeleteGroupAndClose exercises the real dispatch
// path of the lifecycle operations against the pinned server: lazy client
// build, list/drop through the pinned client, reset semantics, the real
// pool close and the real post-close rejection. Server behavior evidence:
// features/graph-pkg/evidence/capability-gate.md.
func TestIntegration_LifecycleDeleteGroupAndClose(t *testing.T) {
	addr := os.Getenv(envTestAddr)
	digest := os.Getenv(envTestDigest)
	if addr == "" || digest == "" {
		t.Skipf("needs %s and %s pointing at a pinned-image server (see features/graph-pkg/evidence/capability-gate.md); got addr=%q digest=%q",
			envTestAddr, envTestDigest, addr, digest)
	}
	if digest != pinnedImageDigest {
		t.Skipf("server digest %q is not the pinned %s; refusing to run against an unpinned server", digest, pinnedImageDigest)
	}

	root, err := New(Config{
		Addr:            addr,
		VectorDimension: 8,
		Metric:          "cosine",
		ConnectTimeout:  2 * time.Second,
		ReadTimeout:     5 * time.Second,
		WriteTimeout:    5 * time.Second,
		QueryTimeout:    5 * time.Second,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	root.initializer = &scriptedInitializer{}

	const group = "lifecycle-011"
	view := root.View(strPtr(group))
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	client, err := root.control(t.Context())
	if err != nil {
		t.Fatalf("control: %v", err)
	}
	// The drop needs an existing graph; queries auto-create keys.
	if _, err := client.SelectGraph(group).Query("CREATE (n:LIFECYCLE {t: 1})", nil, nil); err != nil {
		t.Fatalf("seed node: %v", err)
	}

	if err := root.DeleteGroup(t.Context(), group); err != nil {
		t.Fatalf("DeleteGroup: %v", err)
	}
	graphs, err := client.ListGraphs()
	if err != nil {
		t.Fatalf("GRAPH.LIST: %v", err)
	}
	if slices.Contains(graphs, group) {
		t.Fatalf("graph %q still present after DeleteGroup: %v", group, graphs)
	}
	if err := root.DeleteGroup(t.Context(), group); err != nil {
		t.Fatalf("DeleteGroup of a missing graph must succeed: %v", err)
	}
	if state := root.Readiness(group).State; state != StateUninitialized {
		t.Fatalf("state = %s, want uninitialized", state)
	}

	if err := root.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	postClose := view.EnsureReady(t.Context())
	ge, ok := errors.AsType[*grapherr.Error](postClose)
	if !ok || ge.Kind != grapherr.KindCancelled || !errors.Is(postClose, grapherr.ErrShutdown) {
		t.Fatalf("post-close call must carry the shutdown sentinel, got %v", postClose)
	}
}
