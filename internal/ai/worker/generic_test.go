package worker

import (
	"context"
	"errors"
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

// countRespawns wraps the manager's generic-respawn hook with a counter so
// tests observe replacements without touching production state.
func countRespawns(s *Supervisor) *atomic.Int64 {
	var n atomic.Int64
	prev := s.manager.respawnGeneric
	s.manager.respawnGeneric = func(id workerID) {
		n.Add(1)
		prev(id)
	}
	return &n
}

// startGenericSupervisor builds a started supervisor with one generic
// worker and a respawn counter.
func startGenericSupervisor(t *testing.T) (*Supervisor, *atomic.Int64) {
	t.Helper()
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 8, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	n := countRespawns(s)
	require.NoError(t, s.Start(1))
	t.Cleanup(s.Stop)
	return s, n
}

// P1: a generic job error is a job result, never a worker exit: the worker
// count stays stable, no chat queue appears for any identity, and the error
// reaches the submitting caller through the future.
func TestGenericJobError_WorkerStable_NoGhostQueue(t *testing.T) {
	s, respawns := startGenericSupervisor(t)
	before := len(queuepool.GetQueuePool().ChatQueues)

	jobErr := errors.New("job exploded")
	fut, err := s.SubmitJobWithResult(func(context.Context) error { return jobErr })
	require.NoError(t, err, "the submission itself was admitted")
	require.ErrorIs(t, fut.Wait(), jobErr, "the job error reaches the caller")

	// The same worker keeps serving: a follow-up success completes.
	done := make(chan error, 1)
	fut2, err := s.SubmitJobWithResult(func(context.Context) error { return nil })
	require.NoError(t, err)
	go func() { done <- fut2.Wait() }()
	select {
	case err := <-done:
		assert.NoError(t, err)
	case <-time.After(3 * time.Second):
		t.Fatal("worker stopped serving after a job error")
	}

	assert.Zero(t, respawns.Load(), "a job error must not replace the worker")
	assert.Equal(t, before, len(queuepool.GetQueuePool().ChatQueues),
		"no chat queue may be created for a job identity")
}

// P2: a real generic worker exit (its goroutine returns via the slot's own
// cancellation) replaces exactly that slot through the generic path: no
// dedicated actor keyed by the slot number, no chat record, no queue.
func TestGenericWorkerExit_ReplacedOnce(t *testing.T) {
	s, respawns := startGenericSupervisor(t)
	before := len(queuepool.GetQueuePool().ChatQueues)

	require.True(t, s.cancelGeneric(0), "the slot's worker must be cancellable")

	// Wait until the exit event produced exactly one replacement before
	// probing service; the event travels through the manager's queue.
	deadline := time.After(3 * time.Second)
	for respawns.Load() != 1 {
		select {
		case <-deadline:
			t.Fatalf("expected one replacement, saw %d", respawns.Load())
		case <-time.After(2 * time.Millisecond):
		}
	}

	// The replacement serves work; no further replacement happened. The
	// wait is bounded: a worker that respawns but never serves would
	// otherwise turn this probe into a package timeout.
	fut, err := s.SubmitJobWithResult(func(context.Context) error { return nil })
	require.NoError(t, err)
	select {
	case <-fut.Done():
		require.NoError(t, fut.Wait(), "the replacement worker must serve jobs")
	case <-time.After(5 * time.Second):
		t.Fatal("the replacement worker never served a job within the deadline")
	}
	assert.Equal(t, int64(1), respawns.Load(), "exactly one replacement per actual exit")

	assert.Empty(t, s.manager.records,
		"a generic exit must never create or touch a dedicated chat record")
	assert.Equal(t, before, len(queuepool.GetQueuePool().ChatQueues))
}

// P3: rejected submissions are observable at the caller. A stopped pool
// surfaces the dependency's sentinel through the admission acknowledgment;
// a post-Stop submission returns the gate error. Never a logs-only signal.
func TestGenericSubmit_Rejected_Observable(t *testing.T) {
	t.Run("stopped pool surfaces the pond sentinel", func(t *testing.T) {
		withStartConfig(t, startTestConfig(t))
		s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 1, PoolQueueSize: 4, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
		s.pool.StopAndWait()

		req := newJobRequest(func(context.Context) error { return nil })
		go s.runJobRequest(genericID(0), req)
		select {
		case <-req.ackDone:
			require.Error(t, req.ackErr)
			assert.ErrorIs(t, req.ackErr, pond.ErrPoolStopped)
			assert.ErrorIs(t, req.future.Wait(), pond.ErrPoolStopped,
				"the future resolves with the same rejection")
		case <-time.After(3 * time.Second):
			t.Fatal("no admission acknowledgment")
		}
	})

	t.Run("post-stop submit returns the gate error", func(t *testing.T) {
		s, _ := startGenericSupervisor(t)
		s.Stop()
		fut, err := s.SubmitJobWithResult(func(context.Context) error { return nil })
		require.Error(t, err, "post-stop submission must be rejected")
		assert.Nil(t, fut, "a rejected submission hands out no future")
	})
}

// P4: a negative Telegram chat ID and generic workers coexist without any
// cross-state: generic exits never touch the chat record, and dedicated
// exits never respawn generic slots.
func TestNegativeChatID_DisjointFromGenericWorkers(t *testing.T) {
	const negChat = int64(-4954912271)
	h := newLifecycleHarness(t, negChat)
	h.tick()
	require.Equal(t, chatRunning, h.rec(negChat).state)

	var genericEvents atomic.Int64
	h.m.respawnGeneric = func(id workerID) { genericEvents.Add(1) }

	// A generic-identity exit event with the SAME numeric value as the chat
	// must not touch the dedicated record.
	h.m.apply(h.ctx, managerEvent{kind: eventActorExit, id: genericID(negChat), err: errActorFailed})
	assert.Equal(t, chatRunning, h.rec(negChat).state,
		"a generic-identity event must never mutate the dedicated record")
	assert.Equal(t, int64(1), genericEvents.Load(),
		"the generic branch handled the generic event")

	// A dedicated exit goes through chat accounting, never the generic path.
	genericEvents.Store(0)
	h.exit(negChat, h.rec(negChat).generation, errActorFailed)
	assert.Equal(t, chatRestartWait, h.rec(negChat).state)
	assert.Zero(t, genericEvents.Load())
}

// P5: the manager ignores actor-exit-shaped events of the wrong kind, and
// job-result events have zero lifecycle effect on either path.
func TestManager_IgnoresCrossKindEvents(t *testing.T) {
	const chatID = int64(-4954912272)
	h := newLifecycleHarness(t, chatID)
	h.tick()
	require.Equal(t, chatRunning, h.rec(chatID).state)

	var genericEvents atomic.Int64
	h.m.respawnGeneric = func(id workerID) { genericEvents.Add(1) }

	// A job-result event for a dedicated identity is telemetry only: no
	// state change, no spawn, no record eviction.
	h.m.apply(h.ctx, managerEvent{kind: eventJobResult, id: dedicatedID(chatID), err: errors.New("job failed")})
	assert.Equal(t, chatRunning, h.rec(chatID).state)

	// A generic-identity job result never reaches chat accounting either.
	h.m.apply(h.ctx, managerEvent{kind: eventJobResult, id: genericID(7), err: errors.New("job failed")})
	assert.Equal(t, chatRunning, h.rec(chatID).state)
	assert.Zero(t, genericEvents.Load())
}

// The submitting caller observes the exact outcome: success, returned
// error, recovered panic, and cancellation all resolve the future once.
func TestSubmitJobWithResult_ExactOutcomes(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		s, _ := startGenericSupervisor(t)
		fut, err := s.SubmitJobWithResult(func(context.Context) error { return nil })
		require.NoError(t, err)
		assert.NoError(t, fut.Wait())
	})

	t.Run("job error", func(t *testing.T) {
		s, _ := startGenericSupervisor(t)
		sentinel := errors.New("sentinel job failure")
		fut, err := s.SubmitJobWithResult(func(context.Context) error { return sentinel })
		require.NoError(t, err)
		assert.ErrorIs(t, fut.Wait(), sentinel)
	})

	t.Run("job panic is a job outcome", func(t *testing.T) {
		s, _ := startGenericSupervisor(t)
		fut, err := s.SubmitJobWithResult(func(context.Context) error { panic("boom") })
		require.NoError(t, err, "a panicked job was still admitted")
		assert.ErrorIs(t, fut.Wait(), pond.ErrPanic)

		// The worker survived the panic and keeps serving.
		fut2, err := s.SubmitJobWithResult(func(context.Context) error { return nil })
		require.NoError(t, err)
		assert.NoError(t, fut2.Wait())
	})

	t.Run("cancellation resolves canceled", func(t *testing.T) {
		withStartConfig(t, startTestConfig(t))
		s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 4, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
		require.NoError(t, s.Start(1))
		fut, err := s.SubmitJobWithResult(func(ctx context.Context) error {
			<-ctx.Done()
			return ctx.Err()
		})
		require.NoError(t, err)
		s.Stop()
		assert.ErrorIs(t, fut.Wait(), context.Canceled)
	})
}

// A job queued on the pool when shutdown lands is skipped by the pool and
// its future resolves canceled exactly once; a request still queued in the
// request channel returns the admission error with no future.
func TestSubmitJobWithResult_QueuedCancellation_ResolvedOnce(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	// Pool 1 slot + 1 queue place, two worker loops: the first body holds
	// the slot, the second lands on the pool queue (its nil acknowledgment
	// is the deterministic signal), and both loops are then occupied.
	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 1, PoolQueueSize: 1, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(2))

	release := make(chan struct{})
	entered := make(chan struct{}, 1)
	running, err := s.SubmitJobWithResult(func(context.Context) error {
		entered <- struct{}{}
		<-release // deliberately ignores the context: holds the pool slot
		return nil
	})
	require.NoError(t, err)
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		t.Fatal("slot-holding job never started")
	}
	queued, err := s.SubmitJobWithResult(func(context.Context) error { return nil })
	require.NoError(t, err)

	// A third request sits in the request channel behind both busy loops.
	// Its insertion is confirmed in the channel before shutdown, so the
	// caller wakes through the shutdown path deterministically.
	thirdErrCh := make(chan error, 1)
	go func() {
		_, err := s.SubmitJobWithResult(func(context.Context) error { return nil })
		thirdErrCh <- err
	}()
	deadline := time.After(3 * time.Second)
	for len(s.jobReqs) != 1 {
		select {
		case <-deadline:
			t.Fatal("third request never queued")
		case <-time.After(2 * time.Millisecond):
		}
	}

	// Stop runs in its own goroutine: the slot-holding job ignores its
	// context, so the join only completes once the gate below opens.
	stopDone := make(chan struct{})
	go func() {
		s.Stop()
		close(stopDone)
	}()

	select {
	case err := <-thirdErrCh:
		assert.ErrorIs(t, err, context.Canceled,
			"a request queued in the channel at shutdown returns the admission error")
	case <-time.After(3 * time.Second):
		t.Fatal("queued request caller never returned")
	}

	// Releasing the holder lets the pool skip the queued body and the join
	// finish; the skipped body's future resolves canceled exactly once and
	// Wait stays stable.
	close(release)
	select {
	case <-stopDone:
	case <-time.After(5 * time.Second):
		t.Fatal("Stop never completed after the holder released")
	}
	err = queued.Wait()
	assert.ErrorIs(t, err, context.Canceled)
	assert.Equal(t, err, queued.Wait(), "the future resolves once and stays stable")
	// The slot holder ran to completion after its release, but its future
	// may legitimately read canceled: shutdown canceled the pool context
	// while the body still ran, and the future is first-write-wins -
	// accepted-before-cutoff work may resolve canceled.
	err = running.Wait()
	if err != nil {
		assert.ErrorIs(t, err, context.Canceled)
	}
}

// Discarded futures never block anything: plain SubmitJob fire-and-forget
// submissions keep flowing and the supervisor still stops cleanly.
func TestJobFuture_Discarded_NeverBlocksManager(t *testing.T) {
	s, _ := startGenericSupervisor(t)
	for range 8 {
		require.NoError(t, s.SubmitJob(func(context.Context) error { return nil }))
	}
	done := make(chan struct{})
	go func() {
		s.Stop()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("discarded futures blocked teardown")
	}
}

// Chat turns and generic jobs share one pool: under saturation both make
// progress as capacity frees.
func TestChatAndGeneric_SamePool_Coexistence(t *testing.T) {
	entered := make(chan string, 4)
	withStartConfig(t, &ConsumerConfig{
		Repository: startTestConfig(t).Repository,
		Handler: &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
			entered <- "chat"
			return &models.Carriage{ChatID: -9800000001, MsgType: models.MsgTypeResponse}, nil
		}},
		RecoverAccumulationAck: func(context.Context, int64) error { return nil },
	})
	sup := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 1, PoolQueueSize: 4, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, sup.Start(1))
	t.Cleanup(sup.Stop)

	// A gated generic job holds the only pool slot; the release is deferred
	// so no failure path can strand the pool worker.
	releaseCh := make(chan struct{})
	release := sync.OnceFunc(func() { close(releaseCh) })
	defer release()
	fut, err := sup.SubmitJobWithResult(func(context.Context) error {
		entered <- "job"
		<-releaseCh
		return nil
	})
	require.NoError(t, err)
	select {
	case <-entered: // job running, holding the slot
	case <-time.After(3 * time.Second):
		t.Fatal("job never started")
	}

	// A chat actor discovers, and its reply turn queues behind the job on
	// the shared pool; freeing the slot lets it run.
	seedReplyQueue(t, -9800000001)
	release()
	select {
	case kind := <-entered:
		require.Equal(t, "chat", kind, "the chat turn must run once capacity frees")
	case <-time.After(6 * time.Second):
		t.Fatal("chat turn never ran on the shared pool")
	}
	assert.NoError(t, fut.Wait())
}

// Startup (admission) rejection and job rejection are distinct: the former
// returns an error from the submit call itself; the latter returns a
// future carrying the job's error.
func TestGenericStartupRejection_DistinctFromJobRejection(t *testing.T) {
	s, _ := startGenericSupervisor(t)
	jobErr := errors.New("plain job failure")

	fut, err := s.SubmitJobWithResult(func(context.Context) error { return jobErr })
	require.NoError(t, err, "a job failure is not a startup rejection")
	require.ErrorIs(t, fut.Wait(), jobErr)

	s.Stop()
	_, err = s.SubmitJobWithResult(func(context.Context) error { return nil })
	require.Error(t, err, "startup rejection errors at the submit call")
	assert.NotErrorIs(t, err, jobErr, "the admission error is not the job's error")
}
