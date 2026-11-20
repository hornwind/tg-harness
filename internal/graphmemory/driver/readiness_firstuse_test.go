package driver

import (
	"errors"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// The delayed-loser interleave of the first-use gate, driven deterministically:
// caller A observed the missing readiness record and was delayed before it
// could claim the run, caller B's attempt completed in the meantime, and A
// then resumes exactly at the step the gap left unprotected - the first-use
// run of the initializer. A must adopt B's outcome, never start a second
// attempt (duplicate DDL) and never overwrite a sticky failure.

func TestDelayedFirstUseAdoptsCompletedSuccess(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	view := h.root.View(strPtr("chat-late-ready"))
	key := view.GraphKey()

	// Caller B runs a whole first-use attempt through the public gate while
	// A is delayed past its own missing-state observation.
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	if got := h.init.attempts.Load(); got != 1 {
		t.Fatalf("attempts = %d, want 1", got)
	}

	if err := h.root.runInitialization(t.Context(), key, opEnsureReady, initModeFirstUse); err != nil {
		t.Fatalf("delayed first-use caller must adopt the completed success: %v", err)
	}
	if got := h.init.attempts.Load(); got != 1 {
		t.Fatalf("delayed first-use caller re-ran a completed initialization: attempts = %d, want 1", got)
	}
	if state := h.root.Readiness(key).State; state != StateReady {
		t.Fatalf("state = %s, want ready", state)
	}
}

func TestDelayedFirstUseAdoptsCompletedFailure(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	// Only B's attempt fails; a re-run by the delayed loser would succeed
	// and silently clear the failure an ordinary query must keep receiving.
	h.init.fail = func(attempt int32) error {
		if attempt == 1 {
			return errors.New("first attempt fails")
		}
		return nil
	}
	view := h.root.View(strPtr("chat-late-failed"))
	key := view.GraphKey()

	recorded := view.EnsureReady(t.Context())
	if recorded == nil {
		t.Fatal("want the failed attempt to surface")
	}
	ge, ok := errors.AsType[*grapherr.Error](recorded)
	if !ok || ge.Kind != grapherr.KindReadiness {
		t.Fatalf("failure must be Readiness-kind, got %v", recorded)
	}

	if err := h.root.runInitialization(t.Context(), key, opEnsureReady, initModeFirstUse); err != recorded {
		t.Fatalf("delayed first-use caller got %v, want the recorded sticky failure %v", err, recorded)
	}
	if got := h.init.attempts.Load(); got != 1 {
		t.Fatalf("delayed first-use caller re-ran a failed initialization: attempts = %d, want 1", got)
	}
	if state := h.root.Readiness(key).State; state != StateFailed {
		t.Fatalf("state = %s, want failed", state)
	}
	if err := view.EnsureReady(t.Context()); err != recorded {
		t.Fatalf("later ordinary caller got %v, want the same sticky failure", err)
	}
}

// The explicit retry entry is the only legitimate re-run: it must start a
// fresh attempt both from ready (a rebuild may have dropped indexes the
// recorded state still calls ready) and from failed (the recovery path).
func TestRetryInitializationForcesFreshFromReadyAndFailed(t *testing.T) {
	t.Run("ready", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)
		view := h.root.View(strPtr("chat-retry-ready"))
		if err := view.EnsureReady(t.Context()); err != nil {
			t.Fatalf("EnsureReady: %v", err)
		}
		if err := h.root.RetryInitialization(t.Context(), view.GraphKey()); err != nil {
			t.Fatalf("RetryInitialization from ready: %v", err)
		}
		if got := h.init.attempts.Load(); got != 2 {
			t.Fatalf("attempts = %d, want a forced fresh attempt after ready", got)
		}
		if state := h.root.Readiness(view.GraphKey()).State; state != StateReady {
			t.Fatalf("state = %s, want ready", state)
		}
	})
	t.Run("failed", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t)
		h.init.fail = func(int32) error { return errors.New("ddl rejected") }
		view := h.root.View(strPtr("chat-retry-failed"))
		if err := view.EnsureReady(t.Context()); err == nil {
			t.Fatal("want a failed key")
		}
		h.init.fail = nil
		if err := h.root.RetryInitialization(t.Context(), view.GraphKey()); err != nil {
			t.Fatalf("RetryInitialization from failed: %v", err)
		}
		if got := h.init.attempts.Load(); got != 2 {
			t.Fatalf("attempts = %d, want a forced fresh attempt after failed", got)
		}
		if state := h.root.Readiness(view.GraphKey()).State; state != StateReady {
			t.Fatalf("state = %s, want ready after the successful retry", state)
		}
	})
}

// Wiring guard for the adopt path: a burst of first-use callers around an
// immediate initializer mixes joiners with delayed losers, and every one of
// them must be served by exactly one initializer attempt.
func TestFirstUseBurstSingleAttempt(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t)
	view := h.root.View(strPtr("chat-burst"))

	const callers = 16
	errs := make([]error, callers)
	var wg sync.WaitGroup
	for i := range callers {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			errs[i] = view.EnsureReady(t.Context())
		}(i)
	}
	wg.Wait()

	if got := h.init.attempts.Load(); got != 1 {
		t.Fatalf("first-use burst ran %d attempts, want 1", got)
	}
	for i, err := range errs {
		if err != nil {
			t.Fatalf("caller %d received %v, want the shared success", i, err)
		}
	}
}
