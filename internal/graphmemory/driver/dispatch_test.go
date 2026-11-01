package driver

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"
	"github.com/redis/go-redis/v9"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// recordingConn captures the command arguments the pinned client hands to
// the redis connection, so tests assert what actually reaches the wire
// without a server. Every query replies with a statistics-only empty
// result, which the client parses into an empty result set; a set err is
// returned to the caller instead. Only Do and Close are ever called on the
// embedded client from these paths.
type recordingConn struct {
	redis.UniversalClient
	mu    sync.Mutex
	calls [][]any
	err   error
}

func (c *recordingConn) Do(_ context.Context, args ...any) *redis.Cmd {
	c.mu.Lock()
	c.calls = append(c.calls, args)
	c.mu.Unlock()
	cmd := redis.NewCmd(context.Background())
	if c.err != nil {
		cmd.SetErr(c.err)
	} else {
		cmd.SetVal([]any{[]any{}})
	}
	return cmd
}

func (c *recordingConn) Close() error { return nil }

func (c *recordingConn) doCalls() [][]any {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([][]any(nil), c.calls...)
}

// assertEveryCallCarriesTimeout asserts every recorded wire call ends with
// the pinned client's timeout argument pair carrying the configured whole
// milliseconds.
func assertEveryCallCarriesTimeout(t *testing.T, calls [][]any, wantMS int) {
	t.Helper()
	for i, args := range calls {
		if len(args) < 6 || args[len(args)-2] != "timeout" || args[len(args)-1] != wantMS {
			t.Fatalf("wire call %d = %v, want it to end with timeout %d", i, args, wantMS)
		}
	}
}

// assertCallerCancelled checks the caller-cancellation contract: a
// Canceled-kind graph error wrapping the actual context cause and NOT the
// shutdown sentinel, so drain logic can tell the two apart.
func assertCallerCancelled(t *testing.T, err error, cause error) {
	t.Helper()
	if err == nil {
		t.Fatal("dead context must be rejected")
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindCancelled {
		t.Fatalf("dead context must be a Canceled-kind grapherr, got %v", err)
	}
	if !errors.Is(err, cause) {
		t.Fatalf("rejection must wrap %v, got %v", cause, err)
	}
	if errors.Is(err, grapherr.ErrShutdown) {
		t.Fatalf("caller cancellation must stay distinguishable from shutdown, got %v", err)
	}
}

// A context that is dead before entry must prevent every dispatch: no
// connect, no list, no drop, with the actual cause reported.
func TestDeleteGroupDeadContextRejectedBeforeDispatch(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name  string
		cause error
		ctx   func() context.Context
	}{
		{"canceled", context.Canceled, func() context.Context {
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			return ctx
		}},
		{"deadline exceeded", context.DeadlineExceeded, func() context.Context {
			ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
			t.Cleanup(cancel)
			return ctx
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := newTestHarness(t)
			h.ops.graphs = []string{"chat-dead"}
			err := h.root.DeleteGroup(tc.ctx(), "chat-dead")
			assertCallerCancelled(t, err, tc.cause)
			if got := h.ops.connects.Load(); got != 0 {
				t.Fatalf("dead context dispatched anyway, got %d connects", got)
			}
			if got := h.ops.lists.Load(); got != 0 {
				t.Fatalf("dead context dispatched anyway, got %d lists", got)
			}
			if got := h.ops.drops.Load(); got != 0 {
				t.Fatalf("dead context dispatched anyway, got %d drops", got)
			}
		})
	}
}

// Cancellation arriving during the listing round trip must stop the
// irreversible drop: the graph is located but never deleted.
func TestDeleteGroupCancelledDuringListNeverDrops(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	h.ops.graphs = []string{"chat-midlist"}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h.ops.listHook = cancel

	err := h.root.DeleteGroup(ctx, "chat-midlist")
	assertCallerCancelled(t, err, context.Canceled)
	if got := h.ops.lists.Load(); got != 1 {
		t.Fatalf("lists = %d, want 1", got)
	}
	if got := h.ops.dropEntered.Load(); got != 0 {
		t.Fatalf("drop was entered %d times after caller cancellation, want 0", got)
	}
	if got := h.ops.drops.Load(); got != 0 {
		t.Fatalf("drops = %d, want 0", got)
	}
}

// The exported raw dispatch seam rejects a dead caller context before any
// bytes are built or dispatched.
func TestExecuteDeadContextRejectedBeforeDispatch(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	conn := &recordingConn{}
	h.ops.client = &falkordb.FalkorDB{Conn: conn}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := h.root.Execute(ctx, "chat-exec", "RETURN 1", nil)
	assertCallerCancelled(t, err, context.Canceled)
	if got := h.ops.connects.Load(); got != 0 {
		t.Fatalf("dead context dispatched anyway, got %d connects", got)
	}
	if calls := conn.doCalls(); len(calls) != 0 {
		t.Fatalf("dead context dispatched anyway, got %d wire calls", len(calls))
	}
}

// The administrative rebuild's drop path honors the same boundary policy:
// a dead caller context rejects before the control connection is built.
func TestBuildIndicesDeadContextRejectedBeforeDispatch(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	h.root.initializer = newFalkorIndexInitializer(h.root)
	conn := &recordingConn{}
	h.ops.client = &falkordb.FalkorDB{Conn: conn}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := h.root.BuildIndicesAndConstraints(ctx, "chat-rebuild", true)
	assertCallerCancelled(t, err, context.Canceled)
	if got := h.ops.connects.Load(); got != 0 {
		t.Fatalf("dead context dispatched anyway, got %d connects", got)
	}
	if calls := conn.doCalls(); len(calls) != 0 {
		t.Fatalf("dead context dispatched anyway, got %d wire calls", len(calls))
	}
}

// newDispatchRoot builds a root with the recording connection installed and
// a caller-chosen query timeout, for wire-level assertions.
func newDispatchRoot(t *testing.T, queryTimeout time.Duration) (*Root, *recordingConn) {
	t.Helper()
	root, err := New(Config{
		Addr:            "localhost:6379",
		VectorDimension: 8,
		Metric:          "cosine",
		ConnectTimeout:  200 * time.Millisecond,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    queryTimeout,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })
	conn := &recordingConn{}
	root.ops = (&fakeOps{client: &falkordb.FalkorDB{Conn: conn}}).asServerOps()
	return root, conn
}

// The raw query path must carry the configured per-query timeout on the
// wire. A non-whole-millisecond duration truncates to whole milliseconds,
// which tightens rather than disables the bound.
func TestExecuteSendsConfiguredQueryTimeoutOnWire(t *testing.T) {
	t.Parallel()
	root, conn := newDispatchRoot(t, 1500500*time.Microsecond)

	rows, err := root.Execute(t.Context(), "chat-wire", "RETURN 1", nil)
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if len(rows) != 0 {
		t.Fatalf("rows = %v, want none from the statistics-only reply", rows)
	}
	calls := conn.doCalls()
	if len(calls) != 1 {
		t.Fatalf("wire calls = %d, want 1", len(calls))
	}
	assertEveryCallCarriesTimeout(t, calls, 1500)
	if calls[0][0] != "GRAPH.QUERY" {
		t.Fatalf("command = %v, want GRAPH.QUERY", calls[0][0])
	}
}

// Every Cypher dispatch of the index layer carries the configured timeout:
// the administrative rebuild's introspection, the initialization
// introspection, each DDL statement and the verification read. The empty
// statistics-only reply makes initialization report a missing required
// index, which is incidental: the assertion is about the wire arguments.
func TestIndexDispatchSendsConfiguredQueryTimeoutOnWire(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t) // QueryTimeout 1s
	conn := &recordingConn{}
	h.ops.client = &falkordb.FalkorDB{Conn: conn}
	h.root.initializer = newFalkorIndexInitializer(h.root)

	err := h.root.BuildIndicesAndConstraints(t.Context(), "chat-ddl", true)
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindReadiness {
		t.Fatalf("empty scripted inventory must end in a Readiness error, got %v", err)
	}

	calls := conn.doCalls()
	assertEveryCallCarriesTimeout(t, calls, 1000)
	introspections, ddl := 0, 0
	for _, args := range calls {
		query, _ := args[2].(string)
		switch {
		case strings.HasPrefix(query, introspectCypher):
			introspections++
		case strings.HasPrefix(query, "CREATE "):
			ddl++
		}
	}
	if introspections < 3 {
		t.Fatalf("introspection wire calls = %d, want the rebuild, pre-run and verification reads", introspections)
	}
	if ddl < len(indexPlan(VectorSettings{Dimension: 8, Metric: metricCosine})) {
		t.Fatalf("DDL wire calls = %d, want the full plan dispatched", ddl)
	}
}

// The pinned server's exact timeout reply classifies as Transport
// (retry-eligible, cause preserved); an unrelated server failure stays a
// Query error.
func TestServerTimeoutClassifiedTransport(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name      string
		serverErr string
		kind      grapherr.Kind
	}{
		{"pinned server timeout reply", serverQueryTimeoutText, grapherr.KindTransport},
		{"unrelated server failure", "FalkorDB rejected the statement", grapherr.KindQuery},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			root, conn := newDispatchRoot(t, time.Second)
			conn.err = errors.New(tc.serverErr)

			_, err := root.Execute(t.Context(), "chat-classify", "MATCH (n) RETURN n", nil)
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != tc.kind {
				t.Fatalf("kind mismatch: got %v, want kind %d", err, tc.kind)
			}
			if ge.Cause == nil || ge.Cause.Error() != tc.serverErr {
				t.Fatalf("wrapped cause must be preserved verbatim, got %v", ge.Cause)
			}
		})
	}
}
