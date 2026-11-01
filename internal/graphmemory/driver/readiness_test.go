package driver

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/graphlog"
)

// testHarness wires a root to scripted fakes so no test in this package
// needs a server: the initializer and the server seam are both observable
// and both parkable.
type testHarness struct {
	root *Root
	init *scriptedInitializer
	ops  *fakeOps
}

func newTestHarness(t *testing.T) *testHarness {
	t.Helper()
	root, err := New(Config{
		Addr:            "localhost:6379",
		VectorDimension: 8,
		Metric:          "cosine",
		ConnectTimeout:  200 * time.Millisecond,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })
	init := &scriptedInitializer{}
	root.initializer = init
	ops := &fakeOps{}
	root.ops = ops.asServerOps()
	return &testHarness{root: root, init: init, ops: ops}
}

// scriptedInitializer drives the readiness state machine: it counts
// attempts, fails attempts on demand, parks attempts behind a gate and runs
// a per-attempt hook that can probe the control path mid-initialization.
type scriptedInitializer struct {
	attempts  atomic.Int32
	fail      func(attempt int32) error
	gate      chan struct{}
	started   chan struct{}
	hook      func(ctx context.Context, key string)
	indexName string
}

func (f *scriptedInitializer) Initialize(ctx context.Context, key string) (map[string]IndexState, error) {
	n := f.attempts.Add(1)
	if f.started != nil {
		f.started <- struct{}{}
	}
	if f.hook != nil {
		f.hook(ctx, key)
	}
	if f.gate != nil {
		<-f.gate
	}
	if f.fail != nil {
		if err := f.fail(n); err != nil {
			name := cmp.Or(f.indexName, "entity_name_embedding")
			return map[string]IndexState{name: IndexFailed}, err
		}
	}
	return map[string]IndexState{
		"entity_name_embedding":    IndexReady,
		"community_name_embedding": IndexReady,
	}, nil
}

// fakeOps replaces the pinned-client seam and doubles as the network-call
// counter at the root boundary. listHook runs at the start of the listing
// round trip, so a test can cancel a context mid-list; dropEntered counts
// entry into the drop round trip before it blocks, giving tests a
// deterministic signal that the dispatch began.
type fakeOps struct {
	connects    atomic.Int32
	lists       atomic.Int32
	drops       atomic.Int32
	dropEntered atomic.Int32
	listHook    func()
	connectErr  error
	listErr     error
	dropErr     error
	graphs      []string
	blockDrop   chan struct{}
	client      *falkordb.FalkorDB
	droppedMu   sync.Mutex
	droppedKeys []string
}

func (f *fakeOps) connect(context.Context) (*falkordb.FalkorDB, error) {
	f.connects.Add(1)
	if f.connectErr != nil {
		return nil, f.connectErr
	}
	if f.client != nil {
		return f.client, nil
	}
	return &falkordb.FalkorDB{}, nil
}

func (f *fakeOps) listGraphs(context.Context, *falkordb.FalkorDB) ([]string, error) {
	if f.listHook != nil {
		f.listHook()
	}
	f.lists.Add(1)
	return f.graphs, f.listErr
}

func (f *fakeOps) dropGraph(_ context.Context, _ *falkordb.FalkorDB, key string) error {
	f.dropEntered.Add(1)
	if f.blockDrop != nil {
		<-f.blockDrop
	}
	f.drops.Add(1)
	f.droppedMu.Lock()
	f.droppedKeys = append(f.droppedKeys, key)
	f.droppedMu.Unlock()
	return f.dropErr
}

func (f *fakeOps) asServerOps() serverOps {
	return serverOps{connect: f.connect, listGraphs: f.listGraphs, dropGraph: f.dropGraph}
}

func (f *fakeOps) lastDropped() string {
	f.droppedMu.Lock()
	defer f.droppedMu.Unlock()
	if len(f.droppedKeys) == 0 {
		return ""
	}
	return f.droppedKeys[len(f.droppedKeys)-1]
}

// captureLogger records entries under its own lock; the state machine logs
// transitions from several goroutines.
type captureLogger struct {
	mu      sync.Mutex
	entries []capturedLog
}

type capturedLog struct {
	level  string
	msg    string
	fields []graphlog.Field
}

func (l *captureLogger) Info(msg string, fields ...graphlog.Field)  { l.add("info", msg, fields) }
func (l *captureLogger) Warn(msg string, fields ...graphlog.Field)  { l.add("warn", msg, fields) }
func (l *captureLogger) Error(msg string, fields ...graphlog.Field) { l.add("error", msg, fields) }

func (l *captureLogger) add(level, msg string, fields []graphlog.Field) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.entries = append(l.entries, capturedLog{level: level, msg: msg, fields: fields})
}

func (l *captureLogger) snapshot() []capturedLog {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.entries)
}

func fieldValue(fields []graphlog.Field, key string) (any, bool) {
	for _, f := range fields {
		if f.Key == key {
			return f.Value, true
		}
	}
	return nil, false
}

// assertShutdownSentinel checks the dual post-close contract: the error is
// a Canceled-kind graph error AND wraps the shutdown sentinel.
func assertShutdownSentinel(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		t.Fatal("post-close call must fail")
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindCancelled {
		t.Fatalf("post-close rejection must be Canceled-kind grapherr, got %v", err)
	}
	if !errors.Is(err, grapherr.ErrShutdown) {
		t.Fatalf("post-close rejection must wrap the shutdown sentinel, got %v", err)
	}
}

// assertNoGoroutineLeak waits for the goroutine count to settle back to a
// baseline captured before the test spawned its workers; a completed Close
// must leave nothing behind.
func assertNoGoroutineLeak(t *testing.T, baseline int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for runtime.NumGoroutine() > baseline {
		if time.Now().After(deadline) {
			t.Fatalf("goroutines did not settle back to baseline %d, now %d", baseline, runtime.NumGoroutine())
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("condition not reached in time")
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func strPtr(s string) *string { return &s }

func groupLabel(g *string) string {
	if g == nil {
		return "<nil>"
	}
	return *g
}

func TestConcurrentFirstCallersJoinOneInit(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	h.init.gate = make(chan struct{})
	h.init.started = make(chan struct{}, 16)

	view := h.root.View(strPtr("chat-join"))
	const callers = 10
	results := make([]error, callers)
	var wg sync.WaitGroup
	for i := range callers {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			results[i] = view.EnsureReady(t.Context())
		}(i)
	}
	<-h.init.started
	close(h.init.gate)
	wg.Wait()

	if got := h.init.attempts.Load(); got != 1 {
		t.Fatalf("concurrent first callers must join one attempt, got %d attempts", got)
	}
	for i, err := range results {
		if err != nil {
			t.Fatalf("caller %d received %v, want the shared success", i, err)
		}
	}
	if state := h.root.Readiness(view.GraphKey()).State; state != StateReady {
		t.Fatalf("key state = %s, want ready", state)
	}
}

// The initializer dispatches through the root's control path; if that path
// gated on readiness it would deadlock or reject while the key itself is
// still building. The probe pins that it does not.
func TestInitRecursionBypassControlPath(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	var sawState ReadinessState
	var controlClient *falkordb.FalkorDB
	var controlErr error
	h.init.hook = func(ctx context.Context, key string) {
		sawState = h.root.Readiness(key).State
		controlClient, controlErr = h.root.control(ctx)
	}
	view := h.root.View(strPtr("chat-ctrl"))
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	if sawState != StateBuilding {
		t.Fatalf("initializer saw state %s, want building", sawState)
	}
	if controlErr != nil {
		t.Fatalf("control path during initialization failed: %v", controlErr)
	}
	if controlClient == nil {
		t.Fatal("control path returned no client during initialization")
	}
	if got := h.ops.connects.Load(); got != 1 {
		t.Fatalf("lazy client builds = %d, want 1", got)
	}
	// A second control call reuses the built handle without redialing.
	if _, err := h.root.control(t.Context()); err != nil {
		t.Fatalf("second control call: %v", err)
	}
	if got := h.ops.connects.Load(); got != 1 {
		t.Fatalf("control path redialed: %d connects, want 1", got)
	}
	if state := h.root.Readiness(view.GraphKey()).State; state != StateReady {
		t.Fatalf("key state = %s, want ready", state)
	}
}

func TestFailedInitStickyUntilExplicitRetry(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	h.init.fail = func(int32) error {
		return errors.New("index DDL rejected by the server")
	}
	view := h.root.View(strPtr("chat-sticky"))
	key := view.GraphKey()

	first := view.EnsureReady(t.Context())
	if first == nil {
		t.Fatal("failed initialization must surface")
	}
	ge, ok := errors.AsType[*grapherr.Error](first)
	if !ok || ge.Kind != grapherr.KindReadiness {
		t.Fatalf("failure must be Readiness-kind, got %v", first)
	}
	if !strings.Contains(first.Error(), "entity_name_embedding=failed") {
		t.Fatalf("failure must carry per-index detail: %v", first)
	}

	second := view.EnsureReady(t.Context())
	if second != first {
		t.Fatalf("sticky failure must return the same recorded error: got %v, want %v", second, first)
	}
	if got := h.init.attempts.Load(); got != 1 {
		t.Fatalf("ordinary retries must not start attempts, got %d", got)
	}
	snap := h.root.Readiness(key)
	if snap.State != StateFailed {
		t.Fatalf("state = %s, want failed", snap.State)
	}
	if snap.Err != first {
		t.Fatalf("snapshot error must be the recorded failure, got %v", snap.Err)
	}

	// Clear the scripted failure only after stickiness is proven, so the
	// retry attempt can succeed.
	h.init.fail = nil
	if err := h.root.RetryInitialization(t.Context(), key); err != nil {
		t.Fatalf("RetryInitialization: %v", err)
	}
	if got := h.init.attempts.Load(); got != 2 {
		t.Fatalf("explicit retry must start a new attempt, got %d attempts", got)
	}
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady after successful retry: %v", err)
	}
}

// The state machine owns one invariant: readiness changes only through
// initialization attempts and a successful administrative drop. The
// negative side is pinned here with failing non-initialization operations;
// the repository query paths that route through the same gate add their own
// coverage when they land.
func TestQueryFailureDoesNotResetReadiness(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	view := h.root.View(strPtr("chat-q"))
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}

	// A failing dispatch through the control path (listing graphs for the
	// administrative drop) must leave the recorded state alone.
	h.ops.listErr = errors.New("server list failed")
	if err := h.root.DeleteGroup(t.Context(), "chat-q"); err == nil {
		t.Fatal("failing operation must surface its error")
	}
	h.ops.listErr = nil

	// A failed initialization of a different key must not touch this one.
	h.init.fail = func(int32) error { return errors.New("other key fails") }
	if err := h.root.View(strPtr("chat-other")).EnsureReady(t.Context()); err == nil {
		t.Fatal("other key must fail its initialization")
	}

	if state := h.root.Readiness("chat-q").State; state != StateReady {
		t.Fatalf("operation failures must not reset readiness, got %s", state)
	}
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("ready key must stay usable: %v", err)
	}
}

func TestGroupViewCreationNoDDL(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	for _, group := range []*string{nil, strPtr("_"), strPtr("chat-1"), strPtr("")} {
		view := h.root.View(group)
		if state := h.root.Readiness(view.GraphKey()).State; state != StateUninitialized {
			t.Fatalf("View(%q) must not initialize anything, got %s", groupLabel(group), state)
		}
	}
	if got := h.ops.connects.Load(); got != 0 {
		t.Fatalf("View creation dialed %d times, want 0", got)
	}
	if got := h.init.attempts.Load(); got != 0 {
		t.Fatalf("View creation ran %d initializations, want 0", got)
	}
}

func TestIntrospectionPerformsNoIO(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)

	// Park one attempt so introspection is exercised against a building
	// key, the state where triggering initialization would be most likely.
	h.init.gate = make(chan struct{})
	h.init.started = make(chan struct{}, 1)
	building := make(chan error, 1)
	go func() {
		building <- h.root.View(strPtr("chat-building")).EnsureReady(t.Context())
	}()
	<-h.init.started
	connectsWhileBuilding := h.ops.connects.Load()
	attemptsWhileBuilding := h.init.attempts.Load()
	if snap := h.root.Readiness("chat-building"); snap.State != StateBuilding {
		t.Fatalf("building key must report building, got %s", snap.State)
	}
	if h.ops.connects.Load() != connectsWhileBuilding || h.init.attempts.Load() != attemptsWhileBuilding {
		t.Fatal("Readiness on a building key touched the dispatch boundary")
	}
	close(h.init.gate)
	if err := <-building; err != nil {
		t.Fatalf("parked attempt: %v", err)
	}
	// Detach the one-shot probe channels: later attempts in this test
	// must not signal or park.
	h.init.gate = nil
	h.init.started = nil

	if err := h.root.View(strPtr("chat-intro")).EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	h.init.fail = func(int32) error { return errors.New("nope") }
	if err := h.root.View(strPtr("chat-failed")).EnsureReady(t.Context()); err == nil {
		t.Fatal("want a failed key for the snapshot coverage")
	}

	connectsBefore := h.ops.connects.Load()
	attemptsBefore := h.init.attempts.Load()
	for _, key := range []string{"chat-intro", "chat-failed", "chat-building", "never-touched"} {
		snap := h.root.Readiness(key)
		if snap.State == StateUninitialized && key != "never-touched" {
			t.Fatalf("key %q unexpectedly uninitialized", key)
		}
	}
	// The snapshot's index map is caller-owned: mutating it cannot reach
	// driver state.
	snap := h.root.Readiness("chat-intro")
	snap.Indexes["injected"] = IndexAbsent
	if _, ok := h.root.Readiness("chat-intro").Indexes["injected"]; ok {
		t.Fatal("snapshot index map must be a defensive copy")
	}
	if h.ops.connects.Load() != connectsBefore {
		t.Fatalf("Readiness dialed: %d -> %d", connectsBefore, h.ops.connects.Load())
	}
	if h.init.attempts.Load() != attemptsBefore {
		t.Fatalf("Readiness initialized: %d -> %d", attemptsBefore, h.init.attempts.Load())
	}
}

func TestTwoKeysInitializeIndependently(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	bothIn := make(chan struct{})
	var arrived atomic.Int32
	h.init.hook = func(context.Context, string) {
		if arrived.Add(1) == 2 {
			close(bothIn)
		}
	}
	// Every attempt parks until both keys are in flight: if first-use were
	// coordinated across keys, this would deadlock into the timeout.
	h.init.gate = bothIn

	var wg sync.WaitGroup
	for _, key := range []string{"chat-a", "chat-b"} {
		wg.Add(1)
		go func(key string) {
			defer wg.Done()
			if err := h.root.View(strPtr(key)).EnsureReady(t.Context()); err != nil {
				t.Errorf("key %q: %v", key, err)
			}
		}(key)
	}
	select {
	case <-bothIn:
	case <-time.After(3 * time.Second):
		close(bothIn) // release the parked attempt so cleanup can drain
		t.Fatal("distinct keys must initialize concurrently; the second attempt never started")
	}
	wg.Wait()

	if got := h.init.attempts.Load(); got != 2 {
		t.Fatalf("attempts = %d, want one per key (2)", got)
	}
	for _, key := range []string{"chat-a", "chat-b"} {
		if state := h.root.Readiness(key).State; state != StateReady {
			t.Fatalf("key %q state = %s, want ready", key, state)
		}
	}
}

func TestCallerCancelJoinDoesNotAbortAttempt(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	h.init.gate = make(chan struct{})
	h.init.started = make(chan struct{}, 1)
	view := h.root.View(strPtr("chat-join-cancel"))

	runnerDone := make(chan error, 1)
	go func() { runnerDone <- view.EnsureReady(t.Context()) }()
	<-h.init.started

	// A joiner whose context is already canceled returns Canceled at
	// once; the attempt itself keeps running.
	joinerCtx, cancel := context.WithCancel(context.Background())
	cancel()
	joinErr := view.EnsureReady(joinerCtx)
	ge, ok := errors.AsType[*grapherr.Error](joinErr)
	if !ok || ge.Kind != grapherr.KindCancelled {
		t.Fatalf("canceled joiner must get Canceled-kind, got %v", joinErr)
	}
	if !errors.Is(joinErr, context.Canceled) {
		t.Fatalf("canceled joiner error must wrap context.Canceled, got %v", joinErr)
	}

	close(h.init.gate)
	if err := <-runnerDone; err != nil {
		t.Fatalf("runner must finish on its own terms despite the canceled joiner: %v", err)
	}
	if got := h.init.attempts.Load(); got != 1 {
		t.Fatalf("canceled joiners must not start attempts, got %d", got)
	}
	if state := h.root.Readiness(view.GraphKey()).State; state != StateReady {
		t.Fatalf("state = %s, want ready", state)
	}
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady after the canceled join: %v", err)
	}
}

// The state machine owns the readiness transition logs: an injected
// capturing logger must see uninitialized -> building -> ready for a
// successful key and building -> failed (at error level, carrying the
// cause) for a failing one. Production defaults to the no-op logger.
func TestReadinessTransitionsLogged(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	logs := &captureLogger{}
	h.root.logger = logs

	if err := h.root.View(strPtr("chat-log")).EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	h.init.fail = func(int32) error { return errors.New("ddl exploded") }
	if err := h.root.View(strPtr("chat-log-fail")).EnsureReady(t.Context()); err == nil {
		t.Fatal("want a failing key")
	}

	entries := logs.snapshot()
	var got [][2]string
	for _, e := range entries {
		from, _ := fieldValue(e.fields, "from")
		to, _ := fieldValue(e.fields, "to")
		got = append(got, [2]string{fmt.Sprint(from), fmt.Sprint(to)})
	}
	want := [][2]string{
		{"uninitialized", "building"},
		{"building", "ready"},
		{"uninitialized", "building"},
		{"building", "failed"},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("transition log = %v, want %v", got, want)
	}
	last := entries[len(entries)-1]
	if last.level != "error" {
		t.Fatalf("failed transition logged at %s, want error", last.level)
	}
	if cause, ok := fieldValue(last.fields, "error"); !ok || !strings.Contains(fmt.Sprint(cause), "ddl exploded") {
		t.Fatalf("failed transition must carry the cause, got %+v", last.fields)
	}
}
