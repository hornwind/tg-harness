package worker

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alitto/pond/v2"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// All saturation tests run small pools (2 slots + 2 queue, or 1 + 1) with
// channel-gated turn bodies; every wait is deadline-bounded and the whole
// file runs under -race.

// seedReplyQueue registers a singleton chat queue holding one reply
// carriage, so a real actor built through runChatActor finds pending work.
func seedReplyQueue(t *testing.T, chatID int64) {
	t.Helper()
	q := queuepool.GetQueuePool().GetChatQueue(chatID)
	require.NoError(t, q.Inputs.Offer(&models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeReply,
		Msg:     models.NewMessage(false, 1, "u", "user", "pool turn", "", ""),
	}))
}

// P1: with more chats than slots, every chat completes its turns; each chat
// stays strictly serial.
func TestPool_MoreChatsThanSlots_AllComplete(t *testing.T) {
	const chats = 5
	const turnsPerChat = 3
	ctx := t.Context()
	pool := newExpensivePool(ctx, 2, 2)
	t.Cleanup(pool.StopAndWait)

	release := make(chan struct{})
	var wg sync.WaitGroup
	var violations atomic.Int64
	for i := range chats {
		a := newIdleTestActor(int64(-9500000001-i), nil)
		a.pool = pool
		var inflight atomic.Int64
		wg.Go(func() {
			for range turnsPerChat {
				err := a.dispatchTurn(ctx, func() error {
					if inflight.Add(1) > 1 {
						violations.Add(1)
					}
					<-release
					inflight.Add(-1)
					return nil
				})
				if err != nil {
					t.Errorf("turn failed for chat %d: %v", a.chatID, err)
					return
				}
			}
		})
	}
	// Let the submissions fill both slots, both queue places, and park the
	// rest inside the blocking submit.
	time.Sleep(100 * time.Millisecond)
	close(release)

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(8 * time.Second):
		t.Fatal("chats beyond pool slots never completed: permanent starvation")
	}
	assert.Zero(t, violations.Load(), "a chat ran concurrent turns")
}

// P2: an idle chat holds no actor and no pool slot - after its retirement,
// full pool capacity is available to other chats.
func TestPool_IdleChatHoldsNoSlot(t *testing.T) {
	withFakeHandler(t, &fakeHandler{})
	ctx := t.Context()
	pool := newExpensivePool(ctx, 2, 2)
	t.Cleanup(pool.StopAndWait)

	// One chat runs a real bookkeeping turn through its run loop and then
	// retires idle.
	const retireChat = int64(-9500000011)
	b := newIdleTestActor(retireChat, []*models.Carriage{{
		ChatID:  retireChat,
		MsgType: models.MsgTypeGroup,
		Msg:     models.NewMessage(false, 1, "u", "user", "payload", "", ""),
	}})
	b.pool = pool
	b.idleTimeout = 50 * time.Millisecond
	reports, cancel := runActor(t, b)
	select {
	case rep := <-reports:
		require.Equal(t, exitClean, rep.reason, "idle retirement expected")
	case <-time.After(5 * time.Second):
		t.Fatal("actor never retired")
	}
	cancel()

	// Both slots must be free after retirement: two probe turns from other
	// chats enter their bodies concurrently.
	entered := make(chan int64, 2)
	release := make(chan struct{})
	var wg sync.WaitGroup
	for i := range 2 {
		a := newIdleTestActor(int64(-9500000021-i), nil)
		a.pool = pool
		wg.Go(func() {
			if err := a.dispatchTurn(ctx, func() error {
				entered <- a.chatID
				<-release
				return nil
			}); err != nil {
				t.Errorf("probe turn failed: %v", err)
			}
		})
	}
	for range 2 {
		select {
		case <-entered:
		case <-time.After(3 * time.Second):
			t.Fatal("probe turn never started: capacity leaked by the retired actor")
		}
	}
	close(release)
	wg.Wait()
}

// P3: a burst beyond size+capacity parks submitters inside the blocking
// submit; freeing capacity lets every parked chat proceed, exactly once
// each, with no rejections.
func TestPool_ParkedChats_ProceedWhenCapacityFrees(t *testing.T) {
	ctx := t.Context()
	pool := newExpensivePool(ctx, 2, 2)
	t.Cleanup(pool.StopAndWait)

	const chats = 6
	completed := make(chan int64, chats)
	release := make(chan struct{})
	var wg sync.WaitGroup
	for i := range chats {
		chatID := int64(-9500000031 - i)
		a := newIdleTestActor(chatID, nil)
		a.pool = pool
		wg.Go(func() {
			if err := a.dispatchTurn(ctx, func() error {
				<-release
				completed <- chatID
				return nil
			}); err != nil {
				t.Errorf("turn failed for chat %d: %v", chatID, err)
			}
		})
	}
	// Capacity arithmetic: 2 slots + 2 queue places absorb four
	// submissions; at least two of the six park in the blocking submit.
	time.Sleep(100 * time.Millisecond)
	close(release)

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(8 * time.Second):
		t.Fatal("parked chats did not proceed after capacity freed")
	}
	seen := make(map[int64]int, chats)
	for range chats {
		select {
		case id := <-completed:
			seen[id]++
		case <-time.After(3 * time.Second):
			t.Fatalf("only %d completions arrived", len(seen))
		}
	}
	require.Len(t, seen, chats, "every chat must complete exactly once")
	for id, n := range seen {
		assert.Equal(t, 1, n, "chat %d completed %d times", id, n)
	}
}

// P4: admission errors are cancellation-class. A stopped pool classifies as
// context cancellation, and actors parked or queued at shutdown exit clean -
// no failure-history path is reachable from an admission error.
func TestPool_CancelWhileParked_ExitsClean_NoFailureHistory(t *testing.T) {
	t.Run("stopped pool classifies as cancellation", func(t *testing.T) {
		pool := newExpensivePool(t.Context(), 1, 1)
		pool.StopAndWait()
		a := newIdleTestActor(-9500000041, nil)
		a.pool = pool
		err := a.dispatchTurn(t.Context(), func() error { return nil })
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("parked and queued actors exit clean on shutdown", func(t *testing.T) {
		entered := make(chan int64, 4)
		withFakeHandler(t, &fakeHandler{replyFunc: func(ctx context.Context, chatID int64, _ *models.Carriage) (*models.Carriage, error) {
			entered <- chatID
			<-ctx.Done() // hold the slot until the supervisor context dies
			return nil, ctx.Err()
		}})
		supCtx, cancel := context.WithCancel(t.Context())
		pool := newExpensivePool(supCtx, 1, 1)
		t.Cleanup(pool.StopAndWait)

		// Pool of 1 slot + 1 queue place with four dispatching actors: the
		// first runs (gated on the context), the second queues, and two
		// park inside the blocking submit.
		const chats = 4
		reports := make(chan exitReport, chats)
		var wg sync.WaitGroup
		for i := range chats {
			chatID := int64(-9500000051 - i)
			seedReplyQueue(t, chatID)
			wg.Go(func() {
				reports <- runChatActor(supCtx, chatID, uint64(i+1), testIdleRetireTimeout, nil, pool)
			})
		}
		select {
		case <-entered:
		case <-time.After(3 * time.Second):
			t.Fatal("no turn ever started")
		}
		cancel()

		for range chats {
			select {
			case rep := <-reports:
				assert.Equal(t, exitClean, rep.reason, "shutdown-canceled actor must exit clean, never failure")
			case <-time.After(5 * time.Second):
				t.Fatal("actor did not exit after shutdown cancellation")
			}
		}
		wg.Wait()
	})
}

// P5: accounting lives outside pond closures. A queued closure is skipped
// when the pool context dies, so the in-flight flag must already be clear
// and the skipped closure must never run.
func TestPool_CancelWithQueuedTasks_NoStrandedAccounting(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	pool := newExpensivePool(ctx, 1, 1)
	t.Cleanup(pool.StopAndWait)

	// The first turn occupies the only slot and ignores its context.
	enteredA := make(chan struct{}, 1)
	releaseA := make(chan struct{})
	a := newIdleTestActor(-9500000061, nil)
	a.pool = pool
	doneA := make(chan error, 1)
	go func() {
		doneA <- a.dispatchTurn(ctx, func() error {
			enteredA <- struct{}{}
			<-releaseA
			return nil
		})
	}()
	select {
	case <-enteredA:
	case <-time.After(3 * time.Second):
		t.Fatal("slot-holding turn never started")
	}

	// The second turn queues behind it and records whether it ever runs.
	bRan := make(chan struct{}, 1)
	b := newIdleTestActor(-9500000062, nil)
	b.pool = pool
	doneB := make(chan error, 1)
	go func() {
		doneB <- b.dispatchTurn(ctx, func() error {
			bRan <- struct{}{}
			return nil
		})
	}()
	time.Sleep(100 * time.Millisecond)

	cancel()
	select {
	case err := <-doneB:
		assert.ErrorIs(t, err, context.Canceled)
	case <-time.After(3 * time.Second):
		t.Fatal("the queued-turn dispatch never returned")
	}
	assert.False(t, b.turnInFlight, "in-flight flag must clear outside the closure")
	select {
	case <-bRan:
		t.Fatal("queued closure must be skipped after cancellation")
	default:
	}

	close(releaseA)
	// The running turn returns cancellation as well: the actor died, and
	// the pond worker finishes the closure on its own.
	select {
	case err := <-doneA:
		assert.ErrorIs(t, err, context.Canceled)
	case <-time.After(3 * time.Second):
		t.Fatal("the running turn's dispatch never returned")
	}
	assert.False(t, a.turnInFlight, "the running turn's flag must also clear")
	assert.ErrorIs(t, b.inFlight.Wait(), context.Canceled) // joining the skipped task must not hang
}

// P6: a parked episode beyond the threshold is logged while admission is
// still unresolved - before any slot is released.
func TestPool_ParkedEpisodeLogged_WhileAdmissionUnresolved(t *testing.T) {
	var mu sync.Mutex
	var episodes []int64
	prev := logParkedEpisode
	logParkedEpisode = func(chatID int64, _ time.Duration) {
		mu.Lock()
		episodes = append(episodes, chatID)
		mu.Unlock()
	}
	t.Cleanup(func() { logParkedEpisode = prev })

	ctx := t.Context()
	pool := newExpensivePool(ctx, 1, 1)
	t.Cleanup(pool.StopAndWait)

	enteredA := make(chan struct{}, 1)
	hold := make(chan struct{})
	doneA := make(chan error, 1)
	a := newIdleTestActor(-9500000071, nil)
	a.pool = pool
	go func() {
		doneA <- a.dispatchTurn(ctx, func() error {
			enteredA <- struct{}{}
			<-hold
			return nil
		})
	}()
	select {
	case <-enteredA:
	case <-time.After(3 * time.Second):
		t.Fatal("slot-holding turn never started")
	}

	// One submit fills the single queue place; the next one parks.
	b := newIdleTestActor(-9500000072, nil)
	b.pool = pool
	go func() {
		_ = b.dispatchTurn(ctx, func() error { return nil })
	}()
	time.Sleep(50 * time.Millisecond)

	c := newIdleTestActor(-9500000073, nil)
	c.pool = pool
	doneC := make(chan error, 1)
	go func() {
		doneC <- c.dispatchTurn(ctx, func() error { return nil })
	}()

	// Beyond the threshold and with every slot still held, the parked
	// episode must already exist.
	time.Sleep(parkedAdmissionLogAfter + 300*time.Millisecond)
	mu.Lock()
	n := len(episodes)
	mu.Unlock()
	require.Greater(t, n, 0, "no parked episode was logged while admission was unresolved")

	close(hold)
	select {
	case err := <-doneA:
		assert.NoError(t, err)
	case <-time.After(3 * time.Second):
		t.Fatal("slot-holding turn never completed")
	}
	select {
	case err := <-doneC:
		assert.NoError(t, err)
	case <-time.After(3 * time.Second):
		t.Fatal("parked submit never proceeded after release")
	}
}

// P7: the classifier gates the deadline arm on the governing context. A
// deadline exceeded while the actor context lives is a turn failure (a
// provider stall past the HTTP client timeout); the same error under a
// dying context is shutdown-class, and canceled or pool-stopped errors are
// shutdown-class regardless of the context.
func TestPool_IsCancellationClass(t *testing.T) {
	canceledCtx, cancelCanceled := context.WithCancel(t.Context())
	cancelCanceled()
	expiredCtx, cancelExpired := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
	defer cancelExpired()

	tests := []struct {
		name string
		ctx  context.Context
		err  error
		want bool
	}{
		{"nil error", t.Context(), nil, false},
		{"deadline exceeded with live context", t.Context(), context.DeadlineExceeded, false},
		{"wrapped deadline exceeded with live context", t.Context(), fmt.Errorf("provider stalled: %w", context.DeadlineExceeded), false},
		{"deadline exceeded with canceled context", canceledCtx, context.DeadlineExceeded, true},
		{"deadline exceeded with expired context", expiredCtx, context.DeadlineExceeded, true},
		{"canceled with live context", t.Context(), context.Canceled, true},
		{"canceled with canceled context", canceledCtx, context.Canceled, true},
		{"pool stopped with live context", t.Context(), pond.ErrPoolStopped, true},
		{"unrelated error", t.Context(), assert.AnError, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, isCancellationClass(tc.ctx, tc.err))
		})
	}
}

// P8: dispatchTurn applies the same gate. A turn error wrapping
// context.DeadlineExceeded under a live actor context flows to the failure
// path (the error itself is returned, failure history stays reachable);
// genuine mid-turn cancellation stays shutdown-class and surfaces as
// context.Canceled.
func TestPool_DispatchTurn_DeadlineClassification(t *testing.T) {
	t.Run("turn deadline with live actor context is a turn failure", func(t *testing.T) {
		ctx := t.Context()
		pool := newExpensivePool(ctx, 1, 1)
		t.Cleanup(pool.StopAndWait)

		stallErr := fmt.Errorf("provider stalled past the HTTP client timeout: %w", context.DeadlineExceeded)
		a := newIdleTestActor(-9500000091, nil)
		a.pool = pool
		err := a.dispatchTurn(ctx, func() error { return stallErr })
		require.Error(t, err)
		assert.Equal(t, stallErr, err, "the turn's own error must flow to the failure path")
		assert.NotErrorIs(t, err, context.Canceled)
	})

	t.Run("genuine mid-turn cancellation stays shutdown-class", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		pool := newExpensivePool(ctx, 1, 1)
		t.Cleanup(pool.StopAndWait)

		entered := make(chan struct{}, 1)
		a := newIdleTestActor(-9500000092, nil)
		a.pool = pool
		done := make(chan error, 1)
		go func() {
			// The HTTP client timeout fires exactly as shutdown lands: the
			// turn error wraps DeadlineExceeded, but the actor context is
			// already dead when it surfaces. Whichever select branch wins,
			// the dispatch must report shutdown, never a turn failure.
			done <- a.dispatchTurn(ctx, func() error {
				entered <- struct{}{}
				<-ctx.Done()
				return fmt.Errorf("provider stalled: %w", context.DeadlineExceeded)
			})
		}()
		select {
		case <-entered:
		case <-time.After(3 * time.Second):
			t.Fatal("turn never started")
		}
		cancel()
		select {
		case err := <-done:
			assert.ErrorIs(t, err, context.Canceled)
		case <-time.After(3 * time.Second):
			t.Fatal("dispatch never returned after cancellation")
		}
	})
}

// Serialization preservation: an actor canceled mid-turn must not deliver
// its exit report - which would enable a replacement - while its finite
// task is still unwinding.
func TestPool_CanceledActor_ExitWaitsForTurnUnwind(t *testing.T) {
	entered := make(chan struct{}, 1)
	gate := make(chan struct{})
	release := sync.OnceFunc(func() { close(gate) })
	// Every exit path releases the gate so the pool cleanup cannot hang on
	// a turn that deliberately ignores its context.
	defer release()
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, c *models.Carriage) (*models.Carriage, error) {
		entered <- struct{}{}
		<-gate // deliberately ignores the context: the turn outlives the actor
		return c, nil
	}})
	pool := newExpensivePool(t.Context(), 1, 1)
	t.Cleanup(pool.StopAndWait)

	actorCtx, cancelActor := context.WithCancel(t.Context())
	const chatID = int64(-9500000081)
	seedReplyQueue(t, chatID)
	done := make(chan exitReport, 1)
	go func() {
		done <- runChatActor(actorCtx, chatID, 1, testIdleRetireTimeout, nil, pool)
	}()

	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		t.Fatal("turn never started")
	}
	cancelActor()

	select {
	case <-done:
		t.Fatal("exit report delivered while the turn was still unwinding")
	case <-time.After(300 * time.Millisecond):
	}

	release()
	select {
	case rep := <-done:
		require.Equal(t, exitClean, rep.reason)
	case <-time.After(3 * time.Second):
		t.Fatal("exit report never delivered after the turn unwound")
	}
}
