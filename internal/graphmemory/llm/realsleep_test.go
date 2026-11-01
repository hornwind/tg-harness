package llm

import (
	"context"
	"errors"
	"testing"
	"time"
)

// The test binary's main swaps the production wait for an instant fake,
// so no other test exercises the real wait body. This one drives the real
// implementation directly at a tiny duration: it returns nil after the
// duration elapsed, and a finished context wins the race regardless of
// the timer.
func TestSleepForRealClockTinyDuration(t *testing.T) {
	t.Parallel()
	const d = 2 * time.Millisecond
	start := time.Now()
	if err := sleepFor(t.Context(), d); err != nil {
		t.Fatalf("sleepFor on a live context = %v, want nil", err)
	}
	if elapsed := time.Since(start); elapsed < d {
		t.Fatalf("sleepFor returned after %v, want at least the requested %v", elapsed, d)
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	err := sleepFor(ctx, time.Hour)
	if err == nil {
		t.Fatal("sleepFor on a canceled context must return the context error, not wait out the hour")
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("sleepFor on a canceled context = %v, want the context error", err)
	}
}
