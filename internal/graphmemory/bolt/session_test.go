package bolt

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// TestBoltSessionsNeverShared drives concurrent operations through the shared
// driver: every operation must open its own session, and no session handle may
// ever be used by two goroutines at once.
func TestBoltSessionsNeverShared(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, readyDialect())
	if err := h.root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	openedBefore := h.driver.sessionsOpened.Load()
	closedBefore := h.driver.sessionsClosed.Load()

	const operations = 8
	allIn := make(chan struct{})
	var entered sync.WaitGroup
	entered.Add(operations)

	errs := make([]error, operations)
	var wg sync.WaitGroup
	for i := range operations {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			errs[i] = h.root.withSession(t.Context(), "concurrent-op", func(ctx context.Context, s sessionHandle) error {
				entered.Done()
				<-allIn
				for range 3 {
					stmtCtx, stop, err := statementBound(ctx, h.root.cfg.QueryTimeout)
					if err != nil {
						return err
					}
					_, err = s.runStatement(stmtCtx, "RETURN 1", nil)
					stop()
					if err != nil {
						return err
					}
				}
				return nil
			})
		}(i)
	}
	entered.Wait()
	close(allIn)
	wg.Wait()

	for i, err := range errs {
		if err != nil {
			t.Fatalf("operation %d returned %v, want nil", i, err)
		}
	}
	if got := h.driver.violations.Load(); got != 0 {
		t.Fatalf("session violations = %d, want 0: a session was shared or reused after close", got)
	}
	if got := h.driver.sessionsOpened.Load() - openedBefore; got != operations {
		t.Fatalf("sessions opened = %d, want one per operation (%d)", got, operations)
	}
	if opened, closed := h.driver.sessionsOpened.Load(), h.driver.sessionsClosed.Load(); opened-closedBefore != closed-closedBefore {
		t.Fatalf("sessions opened = %d but closed = %d: a session leaked", opened-closedBefore, closed-closedBefore)
	}
}

// TestBoltSessionsClosedOnAllExits covers every way an operation can end: it
// must release the session each time.
func TestBoltSessionsClosedOnAllExits(t *testing.T) {
	t.Parallel()

	t.Run("success", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, readyDialect())
		if err := h.root.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		openedBefore, closedBefore := h.driver.sessionsOpened.Load(), h.driver.sessionsClosed.Load()
		err := h.root.withSession(t.Context(), "ok-op", func(ctx context.Context, s sessionHandle) error {
			_, err := s.runStatement(ctx, "RETURN 1", nil)
			return err
		})
		if err != nil {
			t.Fatalf("withSession: %v", err)
		}
		assertSessionsBalanced(t, h, openedBefore, closedBefore)
	})

	t.Run("statement error", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, readyDialect())
		if err := h.root.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		h.driver.script = func(context.Context, string) ([]map[string]any, error) {
			return nil, errors.New("statement rejected by the server")
		}
		openedBefore, closedBefore := h.driver.sessionsOpened.Load(), h.driver.sessionsClosed.Load()
		err := h.root.withSession(t.Context(), "failing-op", func(ctx context.Context, s sessionHandle) error {
			_, runErr := s.runStatement(ctx, "RETURN 1", nil)
			return runErr
		})
		if err == nil {
			t.Fatal("withSession succeeded, want the statement failure")
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok {
			t.Fatalf("error %v carries no classified kind", err)
		}
		if ge.Kind != grapherr.KindQuery {
			t.Fatalf("kind = %v, want an unclassified query failure", ge.Kind)
		}
		assertSessionsBalanced(t, h, openedBefore, closedBefore)
	})

	t.Run("caller cancellation", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, readyDialect())
		if err := h.root.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		entered := make(chan struct{})
		var once sync.Once
		h.driver.script = func(ctx context.Context, _ string) ([]map[string]any, error) {
			once.Do(func() { close(entered) })
			<-ctx.Done()
			return nil, ctx.Err()
		}
		openedBefore, closedBefore := h.driver.sessionsOpened.Load(), h.driver.sessionsClosed.Load()

		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() {
			done <- h.root.withSession(ctx, "canceled-op", func(ctx context.Context, s sessionHandle) error {
				_, err := s.runStatement(ctx, "RETURN 1", nil)
				return err
			})
		}()
		<-entered
		cancel()
		err := <-done
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindCancelled {
			t.Fatalf("error = %v, want a canceled-kind failure", err)
		}
		assertSessionsBalanced(t, h, openedBefore, closedBefore)
	})

	t.Run("shutdown", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, readyDialect())
		if err := h.root.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		release := make(chan struct{})
		entered := make(chan struct{})
		var once sync.Once
		h.driver.script = func(context.Context, string) ([]map[string]any, error) {
			once.Do(func() { close(entered) })
			<-release
			return nil, nil
		}
		openedBefore, closedBefore := h.driver.sessionsOpened.Load(), h.driver.sessionsClosed.Load()

		done := make(chan error, 1)
		go func() {
			done <- h.root.withSession(t.Context(), "draining-op", func(ctx context.Context, s sessionHandle) error {
				_, err := s.runStatement(ctx, "RETURN 1", nil)
				return err
			})
		}()
		<-entered

		closeDone := make(chan error, 1)
		go func() { closeDone <- h.root.Close() }()
		<-h.root.shutdownCtx.Done()
		close(release)
		if err := <-done; err != nil {
			t.Fatalf("the draining operation returned %v, want nil", err)
		}
		if err := <-closeDone; err != nil {
			t.Fatalf("Close: %v", err)
		}
		assertSessionsBalanced(t, h, openedBefore, closedBefore)
	})
}

// TestBoltCancellationStopsSubsequentStatements proves a cancellation that
// surfaces mid-statement stops the loop: the next statement is never
// dispatched.
func TestBoltCancellationStopsSubsequentStatements(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, readyDialect())
	if err := h.root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	dispatchedBefore := h.driver.dispatches.Load()

	entered := make(chan struct{})
	var once sync.Once
	h.driver.script = func(ctx context.Context, cypher string) ([]map[string]any, error) {
		if cypher != "first" {
			return nil, nil
		}
		once.Do(func() { close(entered) })
		<-ctx.Done()
		return nil, ctx.Err()
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		done <- h.root.withSession(ctx, "canceling-op", func(ctx context.Context, s sessionHandle) error {
			for _, cypher := range []string{"first", "second", "third"} {
				stmtCtx, stop, err := statementBound(ctx, h.root.cfg.QueryTimeout)
				if err != nil {
					return err
				}
				_, err = s.runStatement(stmtCtx, cypher, nil)
				stop()
				if err != nil {
					return err
				}
			}
			return nil
		})
	}()
	<-entered
	cancel()

	err := <-done
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindCancelled {
		t.Fatalf("error = %v, want a canceled-kind failure", err)
	}
	if got := h.driver.dispatches.Load() - dispatchedBefore; got != 1 {
		t.Fatalf("statements dispatched = %d, want 1: no statement may follow a cancellation", got)
	}
	if sessions := h.driver.sessionsOpened.Load() - h.driver.sessionsClosed.Load(); sessions != 0 {
		t.Fatalf("open sessions after the operation returned = %d, want 0", sessions)
	}
}

// assertSessionsBalanced checks that every session opened since before has
// been closed.
func assertSessionsBalanced(t *testing.T, h *testHarness, openedBefore, closedBefore int32) {
	t.Helper()
	opened := h.driver.sessionsOpened.Load() - openedBefore
	closed := h.driver.sessionsClosed.Load() - closedBefore
	if opened != closed {
		t.Fatalf("sessions opened = %d but closed = %d: a session leaked", opened, closed)
	}
	if got := h.driver.violations.Load(); got != 0 {
		t.Fatalf("session violations = %d, want 0", got)
	}
}
