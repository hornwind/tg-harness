package memory

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeBlocklist is a mutex-guarded map standing in for the scheduler's
// blocked-chat registry.
type fakeBlocklist struct {
	mu sync.Mutex
	m  map[int64]bool
}

func newFakeBlocklist() *fakeBlocklist {
	return &fakeBlocklist{m: make(map[int64]bool)}
}

func (f *fakeBlocklist) MutationsBlocked(chatID int64) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.m[chatID]
}

func (f *fakeBlocklist) set(chatID int64, blocked bool) {
	f.mu.Lock()
	f.m[chatID] = blocked
	f.mu.Unlock()
}

const (
	gateHammers = 8
	gateIters   = 25
)

// TestMutationGateSerializesWorkerAndDelete hammers one chat from
// separate goroutines alternating the worker role and the delete role; an
// in-critical-section counter must never exceed one and neither role may
// starve.
func TestMutationGateSerializesWorkerAndDelete(t *testing.T) {
	gate := newMutationGate(newFakeBlocklist())
	const chat = int64(42)
	var inSection, peak, workerDone, deleteDone atomic.Int64
	var wg sync.WaitGroup
	for i := range gateHammers {
		role := i % 2 // even goroutines play the worker role, odd the delete role
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range gateIters {
				claim, err := gate.Acquire(context.Background(), chat)
				if err != nil {
					t.Errorf("acquire failed: %v", err)
					return
				}
				cur := inSection.Add(1)
				for {
					old := peak.Load()
					if cur <= old || peak.CompareAndSwap(old, cur) {
						break
					}
				}
				inSection.Add(-1)
				claim.Release()
				if role == 0 {
					workerDone.Add(1)
				} else {
					deleteDone.Add(1)
				}
			}
		}()
	}
	wg.Wait()
	assert.Equal(t, int64(1), peak.Load(), "two mutations for one chat entered the critical section together")
	perRole := int64(gateHammers/2) * gateIters
	assert.Equal(t, perRole, workerDone.Load(), "worker-role acquisitions starved")
	assert.Equal(t, perRole, deleteDone.Load(), "delete-role acquisitions starved")
}

// TestMutationGateFIFOWaiters holds a claim, enqueues two waiters in
// order, and asserts admission order matches enqueue order (channel
// FIFO); a queued delete does not starve behind later arrivals.
func TestMutationGateFIFOWaiters(t *testing.T) {
	gate := newMutationGate(newFakeBlocklist())
	const chat = int64(7)
	first, err := gate.Acquire(context.Background(), chat)
	require.NoError(t, err)

	admitted := make(chan int, 2)
	started := make(chan struct{}, 2)
	for id := 1; id <= 2; id++ {
		go func(id int) {
			started <- struct{}{}
			claim, err := gate.Acquire(context.Background(), chat)
			if err != nil {
				t.Errorf("waiter %d acquire failed: %v", id, err)
				return
			}
			admitted <- id
			claim.Release()
		}(id)
		<-started
		// Real time only: give this waiter time to park on the token
		// channel before the next one enqueues, fixing the queue order.
		time.Sleep(50 * time.Millisecond)
	}
	first.Release()

	order := []int{<-admitted, <-admitted}
	assert.Equal(t, []int{1, 2}, order, "waiters were admitted out of enqueue order")
}

// TestMutationGateRejectsBlockedChat proves a blocked chat refuses
// Acquire while a free unblocked chat still acquires.
func TestMutationGateRejectsBlockedChat(t *testing.T) {
	blocked := newFakeBlocklist()
	const chat = int64(11)
	const other = int64(12)
	blocked.set(chat, true)
	gate := newMutationGate(blocked)

	_, err := gate.Acquire(context.Background(), chat)
	require.Error(t, err, "a blocked chat must refuse mutations")
	assert.Contains(t, err.Error(), fmt.Sprintf("chat %d", chat), "the refusal must name the chat")
	assert.Contains(t, err.Error(), "blocked by a needs-reconciliation or corrupt journal row")

	claim, err := gate.Acquire(context.Background(), other)
	require.NoError(t, err, "an unblocked free chat must still acquire")
	claim.Release()
}

// TestMutationGateClosedRefusesNewAcquires closes the gate and proves new
// acquisitions are refused while an already-held claim still Releases
// (the drain path depends on held claims releasing after Close).
func TestMutationGateClosedRefusesNewAcquires(t *testing.T) {
	gate := newMutationGate(newFakeBlocklist())
	const chat = int64(21)
	claim, err := gate.Acquire(context.Background(), chat)
	require.NoError(t, err)

	gate.Close()
	_, err = gate.Acquire(context.Background(), chat)
	require.Error(t, err, "a closed gate must refuse new acquisitions")
	assert.Contains(t, err.Error(), "shutting down")

	claim.Release()
	_, err = gate.Acquire(context.Background(), chat)
	require.Error(t, err, "release after gate Close must not reopen admissions")
	assert.Contains(t, err.Error(), "shutting down")
}

// TestMutationClaimReleaseWaitsForCallbackQuiescence holds a claim with a
// tracked callback that quiesces late; a second Acquire for the same chat
// must not proceed until the callback's done function fires. Real
// channels and timeouts only — no fake clock.
func TestMutationClaimReleaseWaitsForCallbackQuiescence(t *testing.T) {
	gate := newMutationGate(newFakeBlocklist())
	const chat = int64(31)
	claim, err := gate.Acquire(context.Background(), chat)
	require.NoError(t, err)

	done := claim.TrackCallback()
	unblock := make(chan struct{})
	go func() {
		// Simulates the tracked BeforePersist callback finishing only
		// when the engine call's aftermath completes.
		<-unblock
		done()
	}()

	proceeded := make(chan struct{})
	go func() {
		next, err := gate.Acquire(context.Background(), chat)
		if err != nil {
			t.Errorf("second acquire failed: %v", err)
			return
		}
		next.Release()
		close(proceeded)
	}()

	released := make(chan struct{})
	go func() {
		claim.Release()
		close(released)
	}()

	// The engine call has returned (Release was called) but the callback
	// is still tracked: neither Release nor the second acquire may finish.
	select {
	case <-proceeded:
		t.Fatal("second acquire proceeded before the tracked callback quiesced")
	case <-released:
		t.Fatal("release freed the chat before the tracked callback quiesced")
	case <-time.After(100 * time.Millisecond):
	}

	close(unblock)
	select {
	case <-released:
	case <-time.After(2 * time.Second):
		t.Fatal("release did not finish after the callback quiesced")
	}
	select {
	case <-proceeded:
	case <-time.After(2 * time.Second):
		t.Fatal("second acquire did not proceed after the callback quiesced")
	}
}

// TestMutationGateContextCancelWhileWaiting cancels a waiting acquirer's
// context and proves the plain-language wait error plus an intact token:
// the next acquirer is not starved by the canceled waiter.
func TestMutationGateContextCancelWhileWaiting(t *testing.T) {
	gate := newMutationGate(newFakeBlocklist())
	const chat = int64(41)
	first, err := gate.Acquire(context.Background(), chat)
	require.NoError(t, err)

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err = gate.Acquire(ctx, chat)
	require.Error(t, err, "a context deadline while waiting must fail the acquire")
	assert.Contains(t, err.Error(), fmt.Sprintf("gave up waiting for chat %d", chat))
	assert.ErrorIs(t, err, context.DeadlineExceeded)

	first.Release()
	next, err := gate.Acquire(context.Background(), chat)
	require.NoError(t, err, "the canceled waiter must not have consumed the token")
	next.Release()
}

// TestMutationClaimDoubleReleasePanics pins the programmer-error contract:
// releasing a claim twice panics with a message naming the chat.
func TestMutationClaimDoubleReleasePanics(t *testing.T) {
	gate := newMutationGate(newFakeBlocklist())
	const chat = int64(5)
	claim, err := gate.Acquire(context.Background(), chat)
	require.NoError(t, err)
	claim.Release()
	assert.PanicsWithValue(t,
		fmt.Sprintf("mutation gate: chat %d claim released twice; exactly one Release per Acquire", chat),
		func() { claim.Release() })
}

// TestGateNonRevocabilityContract documents that Release performs no
// cancellation: the caller's context stays live and a dispatched remote
// command still completes and is delivered after the gate is free.
func TestGateNonRevocabilityContract(t *testing.T) {
	gate := newMutationGate(newFakeBlocklist())
	const chat = int64(51)
	callerCtx, cancel := context.WithCancel(context.Background())
	defer cancel()
	claim, err := gate.Acquire(callerCtx, chat)
	require.NoError(t, err)

	remoteDone := make(chan struct{})
	go func() {
		// A dispatched graph command that commits on the server only
		// after the gate has been released.
		time.Sleep(25 * time.Millisecond)
		close(remoteDone)
	}()

	claim.Release()
	assert.NoError(t, callerCtx.Err(), "release must not cancel the caller's context")

	select {
	case <-remoteDone:
	case <-time.After(2 * time.Second):
		t.Fatal("the remote completion after release was lost")
	}
}

// acquireResult carries one asynchronous Acquire outcome back to the
// driving test goroutine.
type acquireResult struct {
	claim *chatClaim
	err   error
}

// pauseableBlocklist wraps the scheduler's registry and pauses inside the
// FIRST MutationsBlocked call made while paused, letting a test quarantine
// the chat between a waiter's admission check and its token acquisition.
type pauseableBlocklist struct {
	scheduler *scheduler
	pause     atomic.Bool
	once      sync.Once
	checked   chan struct{}
	resume    chan struct{}
}

func (b *pauseableBlocklist) MutationsBlocked(chatID int64) bool {
	blocked := b.scheduler.MutationsBlocked(chatID)
	if b.pause.Load() {
		b.once.Do(func() {
			close(b.checked)
			<-b.resume
		})
	}
	return blocked
}

// TestMutationGateWaiterRefusedAfterChatQuarantine proves a waiter whose
// admission check passed is still refused when the chat is quarantined
// while it waits for the token: it receives the refusal, holds no claim,
// and the chat stays blocked.
func TestMutationGateWaiterRefusedAfterChatQuarantine(t *testing.T) {
	const chatID = int64(991002)
	sched := newScheduler(nil, nil, fastCfg(1))
	defer sched.shutdownCancel()

	blocklist := &pauseableBlocklist{
		scheduler: sched,
		checked:   make(chan struct{}),
		resume:    make(chan struct{}),
	}
	gate := newMutationGate(blocklist)
	workerClaim, err := gate.Acquire(t.Context(), chatID)
	require.NoError(t, err)

	blocklist.pause.Store(true)
	waiterResult := make(chan acquireResult, 1)
	go func() {
		claim, err := gate.Acquire(t.Context(), chatID)
		waiterResult <- acquireResult{claim: claim, err: err}
	}()

	select {
	case <-blocklist.checked:
	case <-time.After(2 * time.Second):
		workerClaim.Release()
		t.Fatal("waiter did not reach its admission check while the worker claim was held")
	}

	// MutationsBlocked returned false inside the waiter's locked admission
	// check. Quarantine the chat before letting that already-admitted
	// waiter continue and before releasing the worker token.
	sched.blockChat(chatID)
	close(blocklist.resume)
	// Barrier: taking g.mu proves the waiter finished its admission
	// critical section and is parked on the token receive before the
	// handoff below.
	gate.mu.Lock()
	gate.mu.Unlock() //nolint:staticcheck // deliberate empty critical section: acquiring the mutex proves the waiter finished its admission before the token handoff

	workerClaim.Release()
	select {
	case result := <-waiterResult:
		require.Error(t, result.err, "a waiter whose chat was quarantined while it waited must be refused")
		require.Nil(t, result.claim, "the refused waiter must not hold the token")
		assert.Contains(t, result.err.Error(), "blocked by a needs-reconciliation or corrupt journal row")
	case <-time.After(2 * time.Second):
		t.Fatal("waiter did not finish after the worker released the token")
	}
	require.True(t, sched.MutationsBlocked(chatID), "the chat stays quarantined")
}

// TestMutationGateRefusalReturnsToken proves a post-acquire refusal hands
// the token back instead of losing it: after the refusal, a fresh acquire
// on the unblocked chat succeeds immediately.
func TestMutationGateRefusalReturnsToken(t *testing.T) {
	blocked := newFakeBlocklist()
	gate := newMutationGate(blocked)
	const chat = int64(61)

	claimA, err := gate.Acquire(t.Context(), chat)
	require.NoError(t, err)

	waiterResult := make(chan acquireResult, 1)
	go func() {
		claim, err := gate.Acquire(t.Context(), chat)
		waiterResult <- acquireResult{claim: claim, err: err}
	}()
	// Real time only: let the waiter park on the token channel before the
	// chat is blocked, so the refusal exercises the post-acquire recheck
	// rather than the admission check (the existing FIFO-test pattern).
	time.Sleep(50 * time.Millisecond)
	blocked.set(chat, true)
	claimA.Release()

	select {
	case result := <-waiterResult:
		require.Error(t, result.err, "the waiter must be refused when its chat is blocked while it waits")
		require.Nil(t, result.claim, "the refused waiter must not hold the token")
		assert.Contains(t, result.err.Error(), "blocked by a needs-reconciliation or corrupt journal row")
	case <-time.After(2 * time.Second):
		t.Fatal("waiter did not finish after the worker released the token")
	}

	blocked.set(chat, false)
	next, err := gate.Acquire(t.Context(), chat)
	require.NoError(t, err, "the refusal must return the token instead of starving later acquirers")
	next.Release()
}

// TestMutationGateCloseDuringWaitAdmittedWaiterDrains proves the
// post-acquire recheck refuses quarantine, not shutdown: a waiter that
// passed admission before the gate closed still acquires and drains.
func TestMutationGateCloseDuringWaitAdmittedWaiterDrains(t *testing.T) {
	gate := newMutationGate(newFakeBlocklist())
	const chat = int64(71)

	claimA, err := gate.Acquire(t.Context(), chat)
	require.NoError(t, err)

	waiterResult := make(chan acquireResult, 1)
	go func() {
		claim, err := gate.Acquire(t.Context(), chat)
		waiterResult <- acquireResult{claim: claim, err: err}
	}()
	// Real time only: let the waiter park on the token channel before the
	// gate closes, so the close lands between admission and acquisition.
	time.Sleep(50 * time.Millisecond)

	gate.Close()
	claimA.Release()

	select {
	case result := <-waiterResult:
		require.NoError(t, result.err, "an admitted waiter must drain across a gate close")
		require.NotNil(t, result.claim, "an admitted waiter must still receive the claim")
		result.claim.Release()
	case <-time.After(2 * time.Second):
		t.Fatal("admitted waiter did not acquire after the gate closed")
	}
}
