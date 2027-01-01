package aletheia

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type ownerRecorded struct {
	outcome jobOutcome
	gate    deliveryGate
}

type ownerTestKey struct{}

func ownerTestContext(t *testing.T, chatID int64) context.Context {
	t.Helper()
	return requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
}

// ownerTryDeliver probes a recorded gate with a one-shot offer and reports
// whether the gate accepted it, the offer error, and whether the offer ran.
func ownerTryDeliver(t *testing.T, gate deliveryGate) (delivered bool, offerErr error, offered bool) {
	t.Helper()
	require.NotNil(t, gate)
	delivered, offerErr = gate.TryDeliver(func() error {
		offered = true
		return nil
	})
	return delivered, offerErr, offered
}

func newOwnerHarnessWithDeliver(t *testing.T, timeout time.Duration, run jobRunner, deliver outcomeDeliverer) *jobOwner {
	t.Helper()
	owner, err := newJobOwner(jobOwnerOptions{
		Timeout: timeout,
		Run:     run,
		Deliver: deliver,
	})
	require.NoError(t, err)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = owner.shutdown(ctx)
	})
	return owner
}

func newOwnerHarness(t *testing.T, timeout time.Duration, run jobRunner) (*jobOwner, chan ownerRecorded) {
	t.Helper()
	delivered := make(chan ownerRecorded, 16)
	owner := newOwnerHarnessWithDeliver(t, timeout, run, func(outcome jobOutcome, gate deliveryGate) {
		delivered <- ownerRecorded{outcome: outcome, gate: gate}
	})
	return owner, delivered
}

// waitOwnerIdle waits for all currently admitted jobs to return from runJob.
// Callers must not admit new jobs while waiting.
func waitOwnerIdle(t *testing.T, owner *jobOwner) {
	t.Helper()
	done := make(chan struct{})
	go func() {
		owner.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("owner jobs did not finish")
	}
}

func ownerRequest(chatID int64) toolRequest {
	return toolRequest{ChatID: chatID, Problem: "probe", Mode: modeSolve}
}

func expectOutcome(t *testing.T, delivered <-chan ownerRecorded) ownerRecorded {
	t.Helper()
	select {
	case rec := <-delivered:
		return rec
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for job outcome")
		return ownerRecorded{}
	}
}

func TestOwnerAdmitOneJobPerChat(t *testing.T) {
	release := make(chan struct{})
	started := make(chan int64, 4)
	var runs atomic.Int32
	run := func(_ context.Context, req toolRequest) (solver.Result, error) {
		runs.Add(1)
		started <- req.ChatID
		<-release
		return solver.Result{Status: solver.Approved}, nil
	}
	owner, delivered := newOwnerHarness(t, time.Minute, run)

	require.NoError(t, owner.admit(ownerTestContext(t, 11), ownerRequest(11)))
	select {
	case chatID := <-started:
		assert.Equal(t, int64(11), chatID)
	case <-time.After(2 * time.Second):
		t.Fatal("first job did not start")
	}

	err := owner.admit(ownerTestContext(t, 11), ownerRequest(11))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "already solving")
	assert.Equal(t, int32(1), runs.Load())

	require.NoError(t, owner.admit(ownerTestContext(t, 12), ownerRequest(12)))
	select {
	case chatID := <-started:
		assert.Equal(t, int64(12), chatID)
	case <-time.After(2 * time.Second):
		t.Fatal("second chat job did not start")
	}
	assert.Equal(t, int32(2), runs.Load())

	close(release)
	first := expectOutcome(t, delivered)
	second := expectOutcome(t, delivered)
	assert.ElementsMatch(t, []int64{11, 12}, []int64{first.outcome.ChatID, second.outcome.ChatID})
	waitOwnerIdle(t, owner)

	require.NoError(t, owner.admit(ownerTestContext(t, 11), ownerRequest(11)))
	third := expectOutcome(t, delivered)
	assert.Equal(t, int64(11), third.outcome.ChatID)
	waitOwnerIdle(t, owner)
}

func TestOwnerRejectsAlreadyCanceledContext(t *testing.T) {
	var runs atomic.Int32
	owner, _ := newOwnerHarness(t, time.Minute, func(context.Context, toolRequest) (solver.Result, error) {
		runs.Add(1)
		return solver.Result{}, nil
	})

	canceled, cancel := context.WithCancel(ownerTestContext(t, 31))
	cancel()
	err := owner.admit(canceled, ownerRequest(31))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "canceled")

	var missing context.Context
	err = owner.admit(missing, ownerRequest(32))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "live context")

	assert.Zero(t, runs.Load())
	assert.Zero(t, owner.activeJobs())
}

type ownerDepthCall struct {
	dst      context.Context
	src      context.Context
	returned context.Context
}

type ownerPanickingState struct{}

func (ownerPanickingState) Cleanup() { panic("cleanup boom") }

func TestOwnerJobContextMetadata(t *testing.T) {
	const (
		chatID  int64 = 403
		timeout       = time.Minute
	)
	incomingID := "req_403_1"
	incoming := requeststate.SetRequestIDInContext(t.Context(), incomingID)
	incoming = context.WithValue(incoming, ownerTestKey{}, "incoming-value")
	incoming = requeststate.WithActor(incoming, "parent-agent")
	incoming = requeststate.WithToolScope(incoming, requeststate.ScopeMain)
	incoming = requeststate.WithGraphToolsGrant(incoming)
	incoming = contextstatus.Bind(incoming, contextstatus.New(100_000, contextstatus.InjectOff))

	jobCtxs := make(chan context.Context, 1)
	owner, delivered := newOwnerHarness(t, timeout, func(ctx context.Context, _ toolRequest) (solver.Result, error) {
		jobCtxs <- ctx
		return solver.Result{Status: solver.Approved}, nil
	})
	depthCalls := make(chan ownerDepthCall, 1)
	owner.inheritDepth = func(dst, src context.Context) context.Context {
		out := delegatetask.InheritDepth(dst, src)
		depthCalls <- ownerDepthCall{dst: dst, src: src, returned: out}
		return out
	}

	before := time.Now()
	require.NoError(t, owner.admit(incoming, ownerRequest(chatID)))
	after := time.Now()
	rec := expectOutcome(t, delivered)
	jobCtx := <-jobCtxs
	call := <-depthCalls

	jobID, ok := requeststate.GetRequestIDFromContext(jobCtx)
	require.True(t, ok)
	assert.NotEmpty(t, jobID)
	assert.NotEqual(t, incomingID, jobID)
	parsedChatID, ok := requeststate.GetChatIDFromRequestID(jobID)
	require.True(t, ok)
	assert.Equal(t, chatID, parsedChatID)
	assert.Equal(t, jobID, rec.outcome.RequestID)

	assert.Equal(t, "parent-agent", requeststate.ActorFromContext(jobCtx))

	scope, ok := requeststate.ToolScopeFromContext(jobCtx)
	require.True(t, ok)
	assert.Equal(t, requeststate.ScopeSubagentLeaf, scope)
	assert.False(t, requeststate.GraphToolsGrantFromContext(jobCtx))

	assert.Nil(t, jobCtx.Value(ownerTestKey{}))
	_, hasTracker := contextstatus.FromContext(jobCtx)
	assert.False(t, hasTracker)

	deadline, ok := jobCtx.Deadline()
	require.True(t, ok)
	assert.False(t, deadline.Before(before.Add(timeout)))
	assert.False(t, deadline.After(after.Add(timeout)))

	assert.Same(t, incoming, call.src)
	assert.Same(t, call.returned, jobCtx)
	dstID, ok := requeststate.GetRequestIDFromContext(call.dst)
	require.True(t, ok)
	assert.Equal(t, jobID, dstID)
	assert.Equal(t, "parent-agent", requeststate.ActorFromContext(call.dst))
	dstScope, ok := requeststate.ToolScopeFromContext(call.dst)
	require.True(t, ok)
	assert.Equal(t, requeststate.ScopeSubagentLeaf, dstScope)
	assert.False(t, requeststate.GraphToolsGrantFromContext(call.dst))
	assert.Empty(t, depthCalls)
}

func TestOwnerIncomingCancellationDoesNotCancelJob(t *testing.T) {
	ready := make(chan context.Context, 1)
	check := make(chan struct{})
	seenErr := make(chan error, 1)
	owner, delivered := newOwnerHarness(t, time.Minute, func(ctx context.Context, _ toolRequest) (solver.Result, error) {
		ready <- ctx
		<-check
		seenErr <- ctx.Err()
		return solver.Result{Status: solver.Approved}, nil
	})

	incoming, cancel := context.WithCancel(ownerTestContext(t, 41))
	require.NoError(t, owner.admit(incoming, ownerRequest(41)))
	jobCtx := <-ready

	cancel()
	assert.NoError(t, jobCtx.Err(), "incoming cancellation must not cancel the job context")
	close(check)
	require.NoError(t, <-seenErr)

	rec := expectOutcome(t, delivered)
	assert.NoError(t, rec.outcome.Err)
	assert.Equal(t, solver.Approved, rec.outcome.Result.Status)
	deliveredFlag, offerErr, offered := ownerTryDeliver(t, rec.gate)
	assert.True(t, deliveredFlag)
	assert.NoError(t, offerErr)
	assert.True(t, offered)
	waitOwnerIdle(t, owner)
}

func TestOwnerOutcomeMapping(t *testing.T) {
	domainErr := errors.New("backend unavailable")
	tests := []struct {
		name         string
		timeout      time.Duration
		run          jobRunner
		wantErr      error
		wantTimedOut bool
		wantStatus   solver.Status
	}{
		{
			name:    "success",
			timeout: time.Minute,
			run: func(context.Context, toolRequest) (solver.Result, error) {
				return solver.Result{
					Status:    solver.Approved,
					Candidate: &solver.Candidate{Content: "answer"},
					Steps:     3,
				}, nil
			},
			wantStatus: solver.Approved,
		},
		{
			name:    "runner error",
			timeout: time.Minute,
			run: func(context.Context, toolRequest) (solver.Result, error) {
				return solver.Result{}, domainErr
			},
			wantErr: domainErr,
		},
		{
			name:    "provider deadline while job context live",
			timeout: time.Minute,
			run: func(context.Context, toolRequest) (solver.Result, error) {
				return solver.Result{}, context.DeadlineExceeded
			},
			wantErr: context.DeadlineExceeded,
		},
		{
			name:    "job timeout",
			timeout: 20 * time.Millisecond,
			run: func(ctx context.Context, _ toolRequest) (solver.Result, error) {
				<-ctx.Done()
				return solver.Result{}, ctx.Err()
			},
			wantErr:      context.DeadlineExceeded,
			wantTimedOut: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			owner, delivered := newOwnerHarness(t, tc.timeout, tc.run)

			require.NoError(t, owner.admit(ownerTestContext(t, 88), ownerRequest(88)))
			rec := expectOutcome(t, delivered)
			outcome := rec.outcome

			assert.Equal(t, int64(88), outcome.ChatID)
			assert.Equal(t, modeSolve, outcome.Mode)
			assert.NotEmpty(t, outcome.RequestID)
			jobChatID, ok := requeststate.GetChatIDFromRequestID(outcome.RequestID)
			require.True(t, ok)
			assert.Equal(t, int64(88), jobChatID)
			assert.GreaterOrEqual(t, outcome.Duration, time.Duration(0))
			assert.Equal(t, tc.wantTimedOut, outcome.TimedOut)
			if tc.wantErr != nil {
				require.Error(t, outcome.Err)
				assert.ErrorIs(t, outcome.Err, tc.wantErr)
			} else {
				assert.NoError(t, outcome.Err)
			}
			assert.Equal(t, tc.wantStatus, outcome.Result.Status)
			if tc.name == "success" {
				require.NotNil(t, outcome.Result.Candidate)
				assert.Equal(t, "answer", outcome.Result.Candidate.Content)
				assert.Equal(t, 3, outcome.Result.Steps)
			}

			deliveredFlag, offerErr, offered := ownerTryDeliver(t, rec.gate)
			assert.True(t, deliveredFlag)
			assert.NoError(t, offerErr)
			assert.True(t, offered)
			waitOwnerIdle(t, owner)
		})
	}
}

func TestOwnerPanicAndDeliveryPanicRecovered(t *testing.T) {
	t.Run("runner panic", func(t *testing.T) {
		reqIDCh := make(chan string, 1)
		var calls atomic.Int32
		owner, delivered := newOwnerHarness(t, time.Minute, func(ctx context.Context, _ toolRequest) (solver.Result, error) {
			reqID, _ := requeststate.GetRequestIDFromContext(ctx)
			_ = requeststate.GetSharedManager().SetState(reqID, "probe", "state")
			reqIDCh <- reqID
			if calls.Add(1) == 1 {
				panic("boom: secret candidate payload")
			}
			return solver.Result{Status: solver.Approved}, nil
		})

		require.NoError(t, owner.admit(ownerTestContext(t, 77), ownerRequest(77)))
		rec := expectOutcome(t, delivered)
		reqID := <-reqIDCh
		require.NotEmpty(t, reqID)

		assert.ErrorIs(t, rec.outcome.Err, errJobPanicked)
		assert.NotContains(t, rec.outcome.Err.Error(), "secret candidate payload")
		assert.False(t, rec.outcome.TimedOut)
		assert.Equal(t, solver.Result{}, rec.outcome.Result)
		assert.Equal(t, reqID, rec.outcome.RequestID)

		deliveredFlag, offerErr, offered := ownerTryDeliver(t, rec.gate)
		assert.True(t, deliveredFlag)
		assert.NoError(t, offerErr)
		assert.True(t, offered)

		waitOwnerIdle(t, owner)
		_, ok := requeststate.GetSharedManager().GetState(reqID, "probe")
		assert.False(t, ok, "request state must be cleaned after a runner panic")
		assert.Zero(t, owner.activeJobs())

		require.NoError(t, owner.admit(ownerTestContext(t, 77), ownerRequest(77)))
		second := expectOutcome(t, delivered)
		assert.Equal(t, solver.Approved, second.outcome.Result.Status)
		waitOwnerIdle(t, owner)
	})

	t.Run("cleanup panic", func(t *testing.T) {
		reqIDCh := make(chan string, 2)
		owner, delivered := newOwnerHarness(t, time.Minute, func(ctx context.Context, _ toolRequest) (solver.Result, error) {
			reqID, _ := requeststate.GetRequestIDFromContext(ctx)
			reqIDCh <- reqID
			_ = requeststate.GetSharedManager().SetState(reqID, "panicking", ownerPanickingState{})
			return solver.Result{Status: solver.Approved}, nil
		})
		t.Cleanup(func() {
			for len(reqIDCh) > 0 {
				reqID := <-reqIDCh
				_ = requeststate.GetSharedManager().SetState(reqID, "panicking", "clean")
				_ = requeststate.GetSharedManager().CleanupRequest(reqID)
			}
		})

		require.NoError(t, owner.admit(ownerTestContext(t, 78), ownerRequest(78)))
		rec := expectOutcome(t, delivered)
		assert.NoError(t, rec.outcome.Err)
		assert.Equal(t, solver.Approved, rec.outcome.Result.Status)
		waitOwnerIdle(t, owner)
		assert.Zero(t, owner.activeJobs(), "slot removal must survive a cleanup panic")

		require.NoError(t, owner.admit(ownerTestContext(t, 79), ownerRequest(79)))
		second := expectOutcome(t, delivered)
		assert.Equal(t, int64(79), second.outcome.ChatID)
		assert.NoError(t, second.outcome.Err)
		waitOwnerIdle(t, owner)
		assert.Zero(t, owner.activeJobs())
	})

	t.Run("deliverer panic", func(t *testing.T) {
		panicked := make(chan struct{})
		var triggered atomic.Bool
		delivered := make(chan ownerRecorded, 4)
		owner := newOwnerHarnessWithDeliver(
			t,
			time.Minute,
			func(context.Context, toolRequest) (solver.Result, error) {
				return solver.Result{Status: solver.Approved}, nil
			},
			func(outcome jobOutcome, gate deliveryGate) {
				if outcome.ChatID == 21 && triggered.CompareAndSwap(false, true) {
					close(panicked)
					panic("deliverer boom")
				}
				delivered <- ownerRecorded{outcome: outcome, gate: gate}
			},
		)

		require.NoError(t, owner.admit(ownerTestContext(t, 21), ownerRequest(21)))
		select {
		case <-panicked:
		case <-time.After(2 * time.Second):
			t.Fatal("deliverer did not run")
		}
		waitOwnerIdle(t, owner)
		assert.Zero(t, owner.activeJobs())

		require.NoError(t, owner.admit(ownerTestContext(t, 22), ownerRequest(22)))
		rec := expectOutcome(t, delivered)
		assert.Equal(t, int64(22), rec.outcome.ChatID)
		assert.NoError(t, rec.outcome.Err)
		assert.Equal(t, solver.Approved, rec.outcome.Result.Status)
		waitOwnerIdle(t, owner)
		assert.Zero(t, owner.activeJobs())
	})
}

func TestOwnerRequestStateCleanupAndSlotRelease(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
	}{
		{name: "success"},
		{name: "error", err: errors.New("solver failed")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reqIDCh := make(chan string, 2)
			run := func(ctx context.Context, _ toolRequest) (solver.Result, error) {
				reqID, _ := requeststate.GetRequestIDFromContext(ctx)
				_ = requeststate.GetSharedManager().SetState(reqID, "probe", "state")
				reqIDCh <- reqID
				if tc.err != nil {
					return solver.Result{}, tc.err
				}
				return solver.Result{Status: solver.Approved}, nil
			}
			owner, delivered := newOwnerHarness(t, time.Minute, run)

			require.NoError(t, owner.admit(ownerTestContext(t, 55), ownerRequest(55)))
			rec := expectOutcome(t, delivered)
			reqID := <-reqIDCh
			require.NotEmpty(t, reqID)
			if tc.err != nil {
				assert.ErrorIs(t, rec.outcome.Err, tc.err)
			} else {
				assert.NoError(t, rec.outcome.Err)
			}

			waitOwnerIdle(t, owner)
			_, ok := requeststate.GetSharedManager().GetState(reqID, "probe")
			assert.False(t, ok, "shared request state must be cleaned after job completion")
			assert.Zero(t, owner.activeJobs())

			require.NoError(t, owner.admit(ownerTestContext(t, 55), ownerRequest(55)))
			_ = expectOutcome(t, delivered)
			waitOwnerIdle(t, owner)
		})
	}
}

func TestOwnerShutdownDrainsAndGates(t *testing.T) {
	canceled := make(chan struct{})
	owner, delivered := newOwnerHarness(t, time.Minute, func(ctx context.Context, _ toolRequest) (solver.Result, error) {
		<-ctx.Done()
		close(canceled)
		return solver.Result{}, ctx.Err()
	})
	require.NoError(t, owner.admit(ownerTestContext(t, 51), ownerRequest(51)))

	liveCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	shutdownErr := make(chan error, 2)
	go func() { shutdownErr <- owner.shutdown(liveCtx) }()
	go func() { shutdownErr <- owner.shutdown(liveCtx) }()

	select {
	case <-canceled:
	case <-time.After(2 * time.Second):
		t.Fatal("runner was not canceled by shutdown")
	}
	for range 2 {
		select {
		case err := <-shutdownErr:
			require.NoError(t, err)
		case <-time.After(2 * time.Second):
			t.Fatal("shutdown did not drain")
		}
	}

	rec := expectOutcome(t, delivered)
	assert.ErrorIs(t, rec.outcome.Err, context.Canceled)
	assert.False(t, rec.outcome.TimedOut)
	deliveredFlag, offerErr, offered := ownerTryDeliver(t, rec.gate)
	assert.False(t, deliveredFlag)
	assert.NoError(t, offerErr)
	assert.False(t, offered)
	select {
	case extra := <-delivered:
		t.Fatalf("unexpected second delivery: %+v", extra)
	default:
	}

	assert.NoError(t, owner.shutdown(liveCtx))
	err := owner.admit(ownerTestContext(t, 52), ownerRequest(52))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shutting down")
	assert.Zero(t, owner.activeJobs())
}

func TestOwnerShutdownSameChatCanceled(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	owner, delivered := newOwnerHarness(t, time.Minute, func(context.Context, toolRequest) (solver.Result, error) {
		close(started)
		<-release
		return solver.Result{Status: solver.Approved}, nil
	})
	require.NoError(t, owner.admit(ownerTestContext(t, 61), ownerRequest(61)))
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("job did not start")
	}

	canceledCtx, cancel := context.WithCancel(t.Context())
	cancel()
	err := owner.shutdown(canceledCtx)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "drain deadline expired")
	assert.Contains(t, err.Error(), "1 active job")
	assert.ErrorIs(t, err, context.Canceled)

	deliveredFlag, offerErr, offered := ownerTryDeliver(t, owner)
	assert.False(t, deliveredFlag)
	assert.NoError(t, offerErr)
	assert.False(t, offered)

	close(release)
	waitOwnerIdle(t, owner)
	rec := expectOutcome(t, delivered)
	assert.NoError(t, rec.outcome.Err)
	assert.False(t, rec.outcome.TimedOut)
	deliveredFlag, offerErr, offered = ownerTryDeliver(t, rec.gate)
	assert.False(t, deliveredFlag)
	assert.NoError(t, offerErr)
	assert.False(t, offered)

	assert.NoError(t, owner.shutdown(t.Context()))
}

func TestOwnerConcurrentCallsAndShutdown(t *testing.T) {
	firstStarted := make(chan struct{})
	var firstOnce sync.Once
	var runnerStarts atomic.Int32
	var deliveries atomic.Int32
	run := func(ctx context.Context, _ toolRequest) (solver.Result, error) {
		runnerStarts.Add(1)
		firstOnce.Do(func() { close(firstStarted) })
		<-ctx.Done()
		return solver.Result{}, ctx.Err()
	}
	owner := newOwnerHarnessWithDeliver(t, time.Minute, run, func(jobOutcome, deliveryGate) {
		deliveries.Add(1)
	})
	tool := newTool(owner)

	ack, err := tool.Call(ownerTestContext(t, 1), `{"problem":"concurrent probe"}`)
	require.NoError(t, err)
	require.Equal(t, acknowledgmentText, ack)
	select {
	case <-firstStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("first job did not start")
	}
	var admitted atomic.Int32
	admitted.Store(1)

	const workers = 12
	chats := []int64{1, 2, 3, 4}
	contexts := make([]context.Context, workers)
	for i := range workers {
		contexts[i] = ownerTestContext(t, chats[i%len(chats)])
	}

	var callWG sync.WaitGroup
	var rejected atomic.Int32
	var badAck atomic.Int32
	start := make(chan struct{})
	callWG.Add(workers)
	for i := range workers {
		go func() {
			defer callWG.Done()
			<-start
			out, callErr := tool.Call(contexts[i], `{"problem":"concurrent probe"}`)
			if callErr == nil {
				if out != acknowledgmentText {
					badAck.Add(1)
				}
				admitted.Add(1)
				return
			}
			rejected.Add(1)
			if out != "" {
				badAck.Add(1)
			}
		}()
	}
	shutdownErr := make(chan error, 1)
	go func() {
		<-start
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		shutdownErr <- owner.shutdown(ctx)
	}()

	close(start)
	callWG.Wait()
	select {
	case err := <-shutdownErr:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("shutdown did not return")
	}
	waitOwnerIdle(t, owner)

	assert.Zero(t, badAck.Load(), "acknowledgment must be returned exactly once for admitted calls only")
	assert.Equal(t, admitted.Load(), runnerStarts.Load())
	assert.Equal(t, admitted.Load(), deliveries.Load())
	assert.Equal(t, int32(workers+1), admitted.Load()+rejected.Load())
	assert.GreaterOrEqual(t, admitted.Load(), int32(1))
	assert.Zero(t, owner.activeJobs())
}

func TestToolCallAdmissionAcknowledgesOnce(t *testing.T) {
	started := make(chan int64, 4)
	owner, delivered := newOwnerHarness(t, time.Minute, func(ctx context.Context, req toolRequest) (solver.Result, error) {
		started <- req.ChatID
		<-ctx.Done()
		return solver.Result{}, ctx.Err()
	})
	tool := newTool(owner)

	out, err := tool.Call(ownerTestContext(t, 9), `{"problem":"solve it"}`)
	require.NoError(t, err)
	assert.Equal(t, acknowledgmentText, out)
	select {
	case chatID := <-started:
		assert.Equal(t, int64(9), chatID)
	case <-time.After(2 * time.Second):
		t.Fatal("first job did not start")
	}

	out, err = tool.Call(ownerTestContext(t, 9), `{"problem":"solve it"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "already solving")
	assert.Empty(t, out)

	out, err = tool.Call(ownerTestContext(t, 10), `{"problem":"check it","candidate":"answer","mode":"verify"}`)
	require.NoError(t, err)
	assert.Equal(t, acknowledgmentText, out)
	select {
	case chatID := <-started:
		assert.Equal(t, int64(10), chatID)
	case <-time.After(2 * time.Second):
		t.Fatal("second job did not start")
	}

	liveCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	require.NoError(t, owner.shutdown(liveCtx))

	first := expectOutcome(t, delivered)
	second := expectOutcome(t, delivered)
	byChat := map[int64]jobOutcome{
		first.outcome.ChatID:  first.outcome,
		second.outcome.ChatID: second.outcome,
	}
	require.Len(t, byChat, 2)
	assert.Equal(t, modeSolve, byChat[9].Mode)
	assert.Equal(t, modeVerify, byChat[10].Mode)
	assert.Zero(t, owner.activeJobs())
}

func TestToolShutdownUninitialized(t *testing.T) {
	var nilTool *Tool
	require.Error(t, nilTool.Shutdown(t.Context()))
	require.Error(t, newTool(nil).Shutdown(t.Context()))

	owner := newOwnerHarnessWithDeliver(
		t,
		time.Minute,
		func(context.Context, toolRequest) (solver.Result, error) { return solver.Result{}, nil },
		func(jobOutcome, deliveryGate) {},
	)
	tool := newTool(owner)
	require.NoError(t, tool.Shutdown(t.Context()))
	require.NoError(t, tool.Shutdown(t.Context()))
	err := owner.admit(ownerTestContext(t, 33), ownerRequest(33))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shutting down")
}

func TestNewJobOwnerValidation(t *testing.T) {
	noopRun := func(context.Context, toolRequest) (solver.Result, error) { return solver.Result{}, nil }
	noopDeliver := func(jobOutcome, deliveryGate) {}
	tests := []struct {
		name     string
		options  jobOwnerOptions
		wantPart string
	}{
		{name: "zero timeout", options: jobOwnerOptions{Run: noopRun, Deliver: noopDeliver}, wantPart: "timeout"},
		{name: "negative timeout", options: jobOwnerOptions{Timeout: -time.Second, Run: noopRun, Deliver: noopDeliver}, wantPart: "timeout"},
		{name: "nil runner", options: jobOwnerOptions{Timeout: time.Second, Deliver: noopDeliver}, wantPart: "runner"},
		{name: "nil deliverer", options: jobOwnerOptions{Timeout: time.Second, Run: noopRun}, wantPart: "deliverer"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			owner, err := newJobOwner(tc.options)
			require.Error(t, err)
			assert.Nil(t, owner)
			assert.Contains(t, err.Error(), tc.wantPart)
		})
	}
}

func TestOwnerTryDeliver(t *testing.T) {
	noopRun := func(context.Context, toolRequest) (solver.Result, error) { return solver.Result{}, nil }

	t.Run("open and closed gate", func(t *testing.T) {
		owner := newOwnerHarnessWithDeliver(t, time.Minute, noopRun, func(jobOutcome, deliveryGate) {})
		require.NotNil(t, owner.inheritDepth)

		sentinel := errors.New("offer failed")
		offers := 0
		delivered, offerErr := owner.TryDeliver(func() error {
			offers++
			return sentinel
		})
		assert.True(t, delivered)
		assert.ErrorIs(t, offerErr, sentinel)
		assert.Equal(t, 1, offers)

		delivered, offerErr = owner.TryDeliver(func() error {
			offers++
			return nil
		})
		assert.True(t, delivered)
		assert.NoError(t, offerErr)
		assert.Equal(t, 2, offers)

		require.NoError(t, owner.shutdown(t.Context()))

		delivered, offerErr, offered := ownerTryDeliver(t, owner)
		assert.False(t, delivered)
		assert.NoError(t, offerErr)
		assert.False(t, offered)
	})

	t.Run("shutdown waits for in-flight offer", func(t *testing.T) {
		owner := newOwnerHarnessWithDeliver(t, time.Minute, noopRun, func(jobOutcome, deliveryGate) {})
		offerStarted := make(chan struct{})
		releaseOffer := make(chan struct{})
		offerErrCh := make(chan error, 1)
		go func() {
			_, err := owner.TryDeliver(func() error {
				close(offerStarted)
				<-releaseOffer
				return nil
			})
			offerErrCh <- err
		}()
		select {
		case <-offerStarted:
		case <-time.After(2 * time.Second):
			t.Fatal("offer did not start")
		}

		shutdownDone := make(chan error, 1)
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			shutdownDone <- owner.shutdown(ctx)
		}()

		select {
		case err := <-shutdownDone:
			t.Fatalf("shutdown returned while an offer was in flight: %v", err)
		case <-time.After(100 * time.Millisecond):
		}

		close(releaseOffer)
		select {
		case err := <-offerErrCh:
			require.NoError(t, err)
		case <-time.After(2 * time.Second):
			t.Fatal("in-flight offer did not finish")
		}
		select {
		case err := <-shutdownDone:
			require.NoError(t, err)
		case <-time.After(2 * time.Second):
			t.Fatal("shutdown did not finish after the offer released")
		}

		delivered, offerErr, offered := ownerTryDeliver(t, owner)
		assert.False(t, delivered)
		assert.NoError(t, offerErr)
		assert.False(t, offered)
	})
}
