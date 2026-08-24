package orchestrator

import (
	"context"
	"regexp"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// newTestSession builds a minimal session for exercising map and
// semaphore mechanics.
func newTestSession(t *testing.T, chatID int64) *Session {
	t.Helper()
	_, cancel := context.WithCancel(t.Context())
	return &Session{
		Key:       newSessionKey(chatID),
		ChatID:    chatID,
		cancel:    cancel,
		StartedAt: time.Now(),
	}
}

// TestSemaphore_DeclineAndActiveKey: with a session holding chat X's
// semaphore, a second acquire fails and the active session's key is
// retrievable for the decline message.
func TestSemaphore_DeclineAndActiveKey(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	const chatID int64 = 42
	s := newTestSession(t, chatID)

	entry, ok := tool.tryAcquire(chatID)
	require.True(t, ok, "first acquire must succeed")
	tool.put(s)

	_, ok = tool.tryAcquire(chatID)
	assert.False(t, ok, "second acquire while a session is active must fail")

	active, found := tool.get(chatID)
	require.True(t, found)
	assert.Equal(t, s.Key, active.Key, "the active session key must be retrievable for the decline message")

	tool.release(chatID, entry)
	tool.remove(chatID)
}

// TestSemaphore_ReleaseThenReacquire: after release, an immediate
// re-acquire succeeds.
func TestSemaphore_ReleaseThenReacquire(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	const chatID int64 = 7
	entry, ok := tool.tryAcquire(chatID)
	require.True(t, ok)

	tool.release(chatID, entry)

	entry2, ok := tool.tryAcquire(chatID)
	require.True(t, ok, "re-acquire after release must succeed")
	assert.Same(t, entry, entry2, "the same chat reuses its semaphore entry")
	tool.release(chatID, entry2)
}

// TestSweeper_ReapIdleOld: an idle entry older than the cleanup age is
// reclaimed; a HELD entry of the same age is skipped (an active session
// holds its channel, so the sweeper's acquire test fails); a fresh idle
// entry is kept. Entries are backdated so the test never sleeps.
func TestSweeper_ReapIdleOld(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	const (
		oldIdle int64 = 101
		oldHeld int64 = 102
		fresh   int64 = 103
	)

	tool.getSemaphore(oldIdle)
	heldEntry := tool.getSemaphore(oldHeld)
	tool.getSemaphore(fresh)

	// Age two entries past the threshold.
	backdate := func(chatID int64) {
		if e, ok := tool.semaphores.Load(chatID); ok {
			e.(*semaphoreEntry).createdAt = time.Now().Add(-2 * time.Hour)
		}
	}
	backdate(oldIdle)
	backdate(oldHeld)

	// Hold the second entry like an active session would.
	heldEntry.ch <- struct{}{}

	tool.doCleanup()

	_, reaped := tool.semaphores.Load(oldIdle)
	assert.False(t, reaped, "old idle entry must be reaped")

	_, kept := tool.semaphores.Load(oldHeld)
	assert.True(t, kept, "old but HELD entry must be skipped")

	_, freshKept := tool.semaphores.Load(fresh)
	assert.True(t, freshKept, "fresh idle entry must be kept")

	// The held semaphore still carries exactly our one token: receivable
	// once, empty after. A sweeper that had (wrongly) acquired and released
	// it would leave the same single token but delete the map entry - the
	// kept assertion above rules that out.
	select {
	case <-heldEntry.ch:
	default:
		t.Fatal("the held token must still be present after the sweep")
	}
	select {
	case <-heldEntry.ch:
		t.Fatal("the channel must be empty after draining the single token")
	default:
	}
}

// TestNewSessionContext: no deadline, cancel works, and the synthetic
// request ID resolves back to the chat ID through requeststate.
func TestNewSessionContext(t *testing.T) {
	const chatID int64 = 4242

	ctx, cancel := newSessionContext(chatID)
	defer cancel()

	_, hasDeadline := ctx.Deadline()
	assert.False(t, hasDeadline, "session context must be deadline-free")

	got, ok := requeststate.GetChatIDFromContext(ctx)
	require.True(t, ok, "chat ID must resolve from the synthetic request ID")
	assert.Equal(t, chatID, got)

	requestID, ok := requeststate.GetRequestIDFromContext(ctx)
	require.True(t, ok)
	assert.NotEmpty(t, requestID)

	cancel()
	select {
	case <-ctx.Done():
	case <-time.After(time.Second):
		t.Fatal("cancel must close the session context")
	}
	assert.ErrorIs(t, ctx.Err(), context.Canceled)
}

// TestSessionKeyFormat: keys match orch_<chatID>_<unixNano> and stay unique
// across rapid successive builds.
func TestSessionKeyFormat(t *testing.T) {
	pattern := regexp.MustCompile(`^orch_\d+_\d+$`)

	const chatID int64 = 99
	seen := make(map[string]struct{}, 100)
	for range 100 {
		key := newSessionKey(chatID)
		assert.Regexp(t, pattern, key)
		_, dup := seen[key]
		assert.False(t, dup, "session keys must be unique across rapid builds: %s", key)
		seen[key] = struct{}{}
	}
}

// TestStop_CancelsInFlightAndStopsSweeper: Stop cancels every in-flight
// session (observed on the session contexts) and returns after the sweeper
// goroutine exits.
func TestStop_CancelsInFlightAndStopsSweeper(t *testing.T) {
	tool := NewTool(nil)

	// Register two in-flight sessions with real session contexts so cancel
	// is observable.
	const (
		chatA int64 = 1
		chatB int64 = 2
	)
	ctxA, cancelA := newSessionContext(chatA)
	ctxB, cancelB := newSessionContext(chatB)
	tool.put(&Session{Key: newSessionKey(chatA), ChatID: chatA, cancel: cancelA, StartedAt: time.Now()})
	tool.put(&Session{Key: newSessionKey(chatB), ChatID: chatB, cancel: cancelB, StartedAt: time.Now()})

	done := make(chan struct{})
	var once sync.Once
	observe := func(ctx context.Context) {
		select {
		case <-ctx.Done():
			once.Do(func() { close(done) })
		case <-time.After(2 * time.Second):
		}
	}
	go observe(ctxA)
	go observe(ctxB)

	tool.Stop()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Stop must cancel in-flight session contexts")
	}
	assert.ErrorIs(t, ctxA.Err(), context.Canceled)
	assert.ErrorIs(t, ctxB.Err(), context.Canceled)

	if _, still := tool.get(chatA); still {
		t.Fatal("in-flight map must be emptied by Stop")
	}
}
