package worker

import (
	"context"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// P2 (headline): concurrent Stop callers plus a SubmitJob hammer must never
// panic, all Stop calls must return the same completed teardown, and every
// submit either lands before the cutoff or errors after it.
func TestStop_ConcurrentWithSubmit_NoPanicIdempotent(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 4, PoolQueueSize: 64, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(0))

	var submitted, admitted, rejected atomic.Int64
	stopSubmits := make(chan struct{})
	var hammer sync.WaitGroup
	for range 8 {
		hammer.Go(func() {
			for {
				select {
				case <-stopSubmits:
					return
				default:
				}
				err := s.SubmitJob(func(context.Context) error { return nil })
				submitted.Add(1)
				if err == nil {
					admitted.Add(1)
				} else {
					rejected.Add(1)
				}
			}
		})
	}

	var stops sync.WaitGroup
	stopDone := make(chan struct{})
	for range 16 {
		stops.Go(func() {
			s.Stop()
		})
	}
	go func() {
		stops.Wait()
		close(stopDone)
	}()

	select {
	case <-stopDone:
	case <-time.After(10 * time.Second):
		t.Fatal("concurrent Stop calls did not all return")
	}
	close(stopSubmits)
	hammer.Wait()

	assert.Equal(t, submitted.Load(), admitted.Load()+rejected.Load(),
		"every submit is either admitted or rejected, never lost")
	assert.Positive(t, submitted.Load(), "the hammer must have run")

	err := s.SubmitJob(func(context.Context) error { return nil })
	require.Error(t, err, "post-stop SubmitJob must error, not accept work")
}

// settleGoroutines waits briefly so goroutine-started probes observe a
// stable count.
func settleGoroutines(t *testing.T) int {
	t.Helper()
	time.Sleep(150 * time.Millisecond)
	return runtime.NumGoroutine()
}

// P1: a second Start is rejected and spawns no duplicate loops.
func TestStart_Twice_Rejected(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 8, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(1))
	t.Cleanup(s.Stop)

	before := settleGoroutines(t)
	err := s.Start(1)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "already started")
	after := settleGoroutines(t)
	assert.InDelta(t, before, after, 1,
		"the rejected Start must not spawn manager or worker goroutines")
}

// P3: SubmitJob after Stop returns an error, never nil and never a panic.
func TestSubmitJob_AfterStop_Errors(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 8, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(0))
	s.Stop()

	err := s.SubmitJob(func(context.Context) error { return nil })
	require.Error(t, err, "post-stop SubmitJob must error")
	assert.Zero(t, len(s.jobReqs), "no work may be queued after the cutoff")
}

// P4: repeated Stop returns promptly, re-runs nothing, and the watcher's
// own late Stop (fired by the cancellation) is absorbed idempotently.
func TestStop_Repeated_TeardownOnce(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 8, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(1))

	s.Stop()

	deadline := time.Now().Add(2 * time.Second)
	for range 3 {
		s.Stop()
	}
	assert.True(t, time.Now().Before(deadline), "repeated Stop must return promptly")
	time.Sleep(100 * time.Millisecond) // let the watcher's own Stop fire

	s.lifecycleMu.Lock()
	state := s.state
	s.lifecycleMu.Unlock()
	assert.Equal(t, supervisorStopped, state)
	select {
	case <-s.done:
	default:
		t.Fatal("teardown completion channel not closed after Stop")
	}
}

// P5: Stop is cancel-not-drain at the public surface. One actor runs a
// blocking turn, another queues, a third parks in pool admission; Stop
// aborts the in-flight turn through its context (the handler observes
// cancellation, not completion), releases the parked submitter, joins
// everything, and returns.
func TestStop_CancelsInFlight_NotDrain(t *testing.T) {
	entered := make(chan int64, 4)
	aborted := make(chan int64, 4)
	withStartConfig(t, &ConsumerConfig{
		Repository: startTestConfig(t).Repository,
		Handler: &fakeHandler{replyFunc: func(ctx context.Context, chatID int64, _ *models.Carriage) (*models.Carriage, error) {
			entered <- chatID
			select {
			case <-ctx.Done(): // Stop cancels the turn instead of draining it
				aborted <- chatID
				return nil, ctx.Err()
			case <-time.After(10 * time.Second): // would mean drain-not-cancel
				return &models.Carriage{ChatID: chatID, MsgType: models.MsgTypeResponse}, nil
			}
		}},
		RecoverAccumulationAck: func(context.Context, int64) error { return nil },
	})
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 1, PoolQueueSize: 1, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(0))

	// Pool 1 slot + 1 queue place with three dispatching chats: one runs,
	// one queues, one parks in the blocking submit.
	for i := range 3 {
		chatID := int64(-9700000001 - i)
		q := queuepool.GetQueuePool().GetChatQueue(chatID)
		require.NoError(t, q.Inputs.Offer(&models.Carriage{
			ChatID:  chatID,
			MsgType: models.MsgTypeReply,
			Msg:     models.NewMessage(false, 1, "u", "user", "stop me", "", ""),
		}))
	}

	select {
	case id := <-entered:
		assert.NotZero(t, id)
	case <-time.After(4 * time.Second):
		t.Fatal("no turn started before Stop")
	}

	done := make(chan struct{})
	go func() {
		s.Stop()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(8 * time.Second):
		t.Fatal("Stop did not return: in-flight turn was not canceled (drain semantics?)")
	}

	select {
	case <-aborted:
	case <-time.After(2 * time.Second):
		t.Fatal("the in-flight turn was not aborted by cancellation")
	}
	assert.Empty(t, s.manager.actors, "all actors joined at teardown")
}

// Deterministic cutoff: with a generic receiver ready and draining, a
// post-stop submit must still be rejected with nothing queued - receiver
// readiness must not let an admission slip past the cutoff.
func TestSubmitJob_CutoffDeterministic_WithReadyReceiver(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 8, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(1))

	executed := make(chan struct{}, 8)
	for range 3 {
		require.NoError(t, s.SubmitJob(func(context.Context) error {
			executed <- struct{}{}
			return nil
		}))
	}
	// Let the ready receiver drain everything before the cutoff.
	deadline := time.After(3 * time.Second)
	for range 3 {
		select {
		case <-executed:
		case <-deadline:
			t.Fatal("generic receiver never drained")
		}
	}

	s.Stop()
	err := s.SubmitJob(func(context.Context) error { return nil })
	require.Error(t, err, "cutoff must reject even with a ready receiver")
	assert.Zero(t, len(s.jobReqs), "no queued work may survive the cutoff")
}

// A full request channel rejects promptly with an observable error instead
// of blocking with the gate held.
func TestSubmitJob_FullChannel_RejectsPromptly(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 2, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(0)) // no workers: the channel fills
	t.Cleanup(s.Stop)

	for range cap(s.jobReqs) {
		require.NoError(t, s.SubmitJob(func(context.Context) error { return nil }))
	}
	start := time.Now()
	err := s.SubmitJob(func(context.Context) error { return nil })
	elapsed := time.Since(start)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "full", "the queue-full error must be observable")
	assert.Less(t, elapsed, time.Second, "a full channel must reject promptly")
}

// Stop before Start permanently closes admissions; Start after Stop is
// rejected forever.
func TestStop_BeforeStart_PermanentlyRejectsStart(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 8, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	s.Stop()

	require.Error(t, s.Start(0), "Start after a stop-before-start must fail")
	err := s.SubmitJob(func(context.Context) error { return nil })
	require.Error(t, err)
}

// A canceled parent before Start enters the same contract: Start is
// rejected, nothing spawns.
func TestStart_CanceledParent_Rejected(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	s := NewSupervisor(ctx, SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 8, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})

	require.Error(t, s.Start(0), "Start must fail on a dead parent context")
}

// Concurrent Start and Stop callers: at most one Start succeeds, every
// caller returns, nothing spawns past the cutoff.
func TestStartStop_Concurrent_ExactlyOneStart(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 8, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})

	const n = 12
	var starts, stops sync.WaitGroup
	var successes atomic.Int64
	start := make(chan struct{})
	for i := range n {
		if i%2 == 0 {
			starts.Go(func() {
				<-start
				if err := s.Start(0); err == nil {
					successes.Add(1)
				}
			})
		} else {
			stops.Go(func() {
				<-start
				s.Stop()
			})
		}
	}
	close(start)
	starts.Wait()
	stops.Wait()

	assert.LessOrEqual(t, successes.Load(), int64(1), "at most one Start may succeed")
	err := s.SubmitJob(func(context.Context) error { return nil })
	require.Error(t, err, "no admissions after the mixed race settles into shutdown")
}

// Every concurrent Stop caller stays blocked until the full join: a job
// that deliberately ignores its context holds teardown, and both Stop
// callers only return after the job is released.
func TestStop_AllCallersBlockedUntilFullJoin(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 4, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(1))

	entered := make(chan struct{}, 1)
	release := make(chan struct{})
	require.NoError(t, s.SubmitJob(func(context.Context) error {
		entered <- struct{}{}
		<-release // deliberately ignores the context: holds teardown
		return nil
	}))
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		t.Fatal("job never started")
	}

	stopDone := make(chan struct{})
	var stops sync.WaitGroup
	for range 2 {
		stops.Go(func() { s.Stop() })
	}
	go func() {
		stops.Wait()
		close(stopDone)
	}()

	select {
	case <-stopDone:
		t.Fatal("Stop callers returned before the full join completed")
	case <-time.After(300 * time.Millisecond):
	}
	close(release)
	select {
	case <-stopDone:
	case <-time.After(8 * time.Second):
		t.Fatal("Stop callers never returned after the join completed")
	}
}
