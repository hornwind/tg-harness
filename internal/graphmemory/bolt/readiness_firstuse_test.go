package bolt

import (
	"context"
	"errors"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// TestBoltFirstUseBurstSingleAttempt proves concurrent first use runs exactly
// one schema installation and hands every caller the shared result.
func TestBoltFirstUseBurstSingleAttempt(t *testing.T) {
	t.Parallel()
	release := make(chan struct{})
	reached := make(chan struct{})
	var reachedOnce sync.Once
	dialect := readyDialect()
	dialect.onInstall = func(_ context.Context, install int) {
		if install != 1 {
			return
		}
		reachedOnce.Do(func() { close(reached) })
		<-release
	}
	h := newTestHarness(t, dialect)

	const callers = 16
	errs := make([]error, callers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := range callers {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			errs[i] = h.root.EnsureReady(t.Context())
		}(i)
	}
	close(start)
	<-reached
	close(release)
	wg.Wait()

	installs, maxActive := dialect.probe.snapshot()
	if installs != 1 {
		t.Fatalf("schema installations = %d, want exactly 1 for a first-use burst", installs)
	}
	if maxActive != 1 {
		t.Fatalf("overlapping installations = %d, want 1", maxActive)
	}
	for i, err := range errs {
		if err != nil {
			t.Fatalf("caller %d received %v, want the shared success", i, err)
		}
	}
	if state := recordedState(t, h.root); state != stateReady {
		t.Fatalf("readiness = %s, want ready", state)
	}
}

// TestBoltDelayedFirstUseAdoptsCompletedSuccess pins the first-use race loser
// that observes a missing record and is then delayed past another caller's
// completed attempt: it must adopt the outcome, not run a second install.
func TestBoltDelayedFirstUseAdoptsCompletedSuccess(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, readyDialect())
	if err := h.root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	if installs, _ := h.dialect.probe.snapshot(); installs != 1 {
		t.Fatalf("installations after the first use = %d, want 1", installs)
	}

	if err := h.root.runInitialization(t.Context(), opEnsureReady, initModeFirstUse); err != nil {
		t.Fatalf("the delayed first-use caller must adopt the completed success: %v", err)
	}
	if installs, _ := h.dialect.probe.snapshot(); installs != 1 {
		t.Fatalf("the delayed first-use caller re-ran a completed installation: installations = %d, want 1", installs)
	}
	if state := recordedState(t, h.root); state != stateReady {
		t.Fatalf("readiness = %s, want ready", state)
	}
}

// TestBoltDelayedFirstUseAdoptsCompletedFailure pins the same interleave over
// a failure: the delayed loser must receive the recorded sticky failure and
// never overwrite it with a successful re-run.
func TestBoltDelayedFirstUseAdoptsCompletedFailure(t *testing.T) {
	t.Parallel()
	dialect := readyDialect()
	dialect.capabilityErr = errors.New("required capability is missing")
	h := newTestHarness(t, dialect)

	recorded := h.root.EnsureReady(t.Context())
	ge, ok := errors.AsType[*grapherr.Error](recorded)
	if !ok || ge.Kind != grapherr.KindReadiness {
		t.Fatalf("first failure = %v, want a readiness-kind error", recorded)
	}

	if err := h.root.runInitialization(t.Context(), opEnsureReady, initModeFirstUse); err != recorded {
		t.Fatalf("the delayed first-use caller received %v, want the recorded sticky failure %v", err, recorded)
	}
	if installs, _ := h.dialect.probe.snapshot(); installs != 1 {
		t.Fatalf("the delayed first-use caller re-ran a failed installation: installations = %d, want 1", installs)
	}
	if state := recordedState(t, h.root); state != stateFailed {
		t.Fatalf("readiness = %s, want failed", state)
	}
	if err := h.root.EnsureReady(t.Context()); err != recorded {
		t.Fatalf("a later ordinary caller received %v, want the same sticky failure %v", err, recorded)
	}
}

// TestBoltRetryInitializationSerializes proves at most one installation runs
// at a time across mixed first-use and retry callers, and that a retry joins a
// building attempt instead of starting a second one.
func TestBoltRetryInitializationSerializes(t *testing.T) {
	t.Parallel()

	t.Run("retry joins a building attempt", func(t *testing.T) {
		t.Parallel()
		release := make(chan struct{})
		reached := make(chan struct{})
		var reachedOnce sync.Once
		dialect := readyDialect()
		dialect.onInstall = func(_ context.Context, install int) {
			if install != 1 {
				return
			}
			reachedOnce.Do(func() { close(reached) })
			<-release
		}
		h := newTestHarness(t, dialect)

		firstDone := make(chan error, 1)
		go func() { firstDone <- h.root.EnsureReady(t.Context()) }()
		<-reached

		const joiners = 4
		joinerErrs := make([]error, joiners)
		var retryErr error
		var wg sync.WaitGroup
		wg.Add(joiners + 1)
		for i := range joiners {
			go func(i int) {
				defer wg.Done()
				joinerErrs[i] = h.root.EnsureReady(t.Context())
			}(i)
		}
		go func() {
			defer wg.Done()
			retryErr = h.root.RetryInitialization(t.Context())
		}()

		close(release)
		wg.Wait()
		if err := <-firstDone; err != nil {
			t.Fatalf("the first-use attempt returned %v, want nil", err)
		}
		for i, err := range joinerErrs {
			if err != nil {
				t.Fatalf("joining caller %d received %v, want the shared success", i, err)
			}
		}
		if retryErr != nil {
			t.Fatalf("RetryInitialization returned %v, want nil", retryErr)
		}

		installs, maxActive := dialect.probe.snapshot()
		if maxActive != 1 {
			t.Fatalf("overlapping installations = %d, want 1: schema DDL is serialized", maxActive)
		}
		if installs != 2 {
			t.Fatalf("installations = %d, want 2: one first-use attempt plus one forced retry", installs)
		}
		if state := recordedState(t, h.root); state != stateReady {
			t.Fatalf("readiness = %s, want ready", state)
		}
	})

	t.Run("retry burst stays serialized", func(t *testing.T) {
		t.Parallel()
		release := make(chan struct{})
		reached := make(chan struct{})
		var reachedOnce sync.Once
		dialect := readyDialect()
		dialect.onInstall = func(_ context.Context, install int) {
			if install != 1 {
				return
			}
			reachedOnce.Do(func() { close(reached) })
			<-release
		}
		h := newTestHarness(t, dialect)

		firstDone := make(chan error, 1)
		go func() { firstDone <- h.root.EnsureReady(t.Context()) }()
		<-reached

		const callers = 8
		errs := make([]error, callers)
		var wg sync.WaitGroup
		wg.Add(callers)
		for i := range callers {
			go func(i int) {
				defer wg.Done()
				if i%2 == 0 {
					errs[i] = h.root.EnsureReady(t.Context())
					return
				}
				errs[i] = h.root.RetryInitialization(t.Context())
			}(i)
		}
		close(release)
		wg.Wait()
		if err := <-firstDone; err != nil {
			t.Fatalf("the first-use attempt returned %v, want nil", err)
		}
		for i, err := range errs {
			if err != nil {
				t.Fatalf("caller %d received %v, want the shared success", i, err)
			}
		}
		installs, maxActive := dialect.probe.snapshot()
		if maxActive != 1 {
			t.Fatalf("overlapping installations = %d, want 1 across a mixed retry burst", maxActive)
		}
		if installs < 2 {
			t.Fatalf("installations = %d, want at least the first-use attempt plus a retry", installs)
		}
		if state := recordedState(t, h.root); state != stateReady {
			t.Fatalf("readiness = %s, want ready", state)
		}
	})
}
