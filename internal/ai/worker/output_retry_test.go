package worker

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/cenkalti/backoff/v5"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/commands"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A mutating counting command, registered at init like the registry fixture
// in the dispatch tests: the registry is frozen after init.
type retryStubCommand struct {
	mu     sync.Mutex
	called int
}

const retryStubName = "retrytest"
const retryStubReply = "retry-stub reply"

func (s *retryStubCommand) Name() string        { return retryStubName }
func (s *retryStubCommand) Description() string { return "stub for output retry tests" }

func (s *retryStubCommand) Execute(_ context.Context, _ commands.Request) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.called++
	return retryStubReply, nil
}

func (s *retryStubCommand) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.called
}

var retryStub = &retryStubCommand{}

func init() { commands.Register(retryStub) }

// realQueueCapacity mirrors the queue pool's fixed per-chat queue capacity;
// the fill tests exercise the real bound, not an injected one.
const realQueueCapacity = 128

// withRetryIntervals shortens the retry cadence for the test and restores it
// on cleanup.
func withRetryIntervals(t *testing.T, initial, max time.Duration) {
	t.Helper()
	pi, pm := outputRetryInitialInterval, outputRetryMaxInterval
	outputRetryInitialInterval, outputRetryMaxInterval = initial, max
	t.Cleanup(func() {
		outputRetryInitialInterval, outputRetryMaxInterval = pi, pm
	})
}

// newRealQueueActor builds an actor over the singleton's real capacity-128
// queues for this chat, with the actor-owned output callback wired exactly
// as the spawn path wires it.
func newRealQueueActor(t *testing.T, chatID int64, inputs []*models.Carriage, idleTimeout time.Duration) (*actor, *queuepool.ChatQueue) {
	t.Helper()
	q := queuepool.GetQueuePool().GetChatQueue(chatID)
	for _, c := range inputs {
		require.NoError(t, q.Inputs.Offer(c))
	}
	lim := new(int64)
	*lim = maxWordAccumulation
	la := new(time.Time)
	*la = time.Now()
	bcf := backoff.NewExponentialBackOff()
	bcf.InitialInterval = time.Hour // inert check cadence for short tests
	mr := &MessageRuler{
		chatID:          chatID,
		triggerCh:       make(chan struct{}, 1),
		backoff:         bcf,
		queue:           q,
		accumulationLim: lim,
		lastAnswer:      la,
	}
	a := &actor{
		chatID:      chatID,
		generation:  1,
		queue:       q,
		mr:          mr,
		idleTimeout: idleTimeout,
	}
	mr.offer = a.offerWithRetry
	return a, q
}

// fillOutputs fills the chat's real output queue to its full capacity.
func fillOutputs(t *testing.T, q *queuepool.ChatQueue, chatID int64) {
	t.Helper()
	for i := range realQueueCapacity {
		require.NoError(t, q.Outputs.Offer(&models.Carriage{
			ChatID:  chatID,
			MsgType: models.MsgTypeResponse,
			Msg:     models.NewMessage(false, i, "", "user", "filler", "", ""),
		}), "filling output queue to capacity")
	}
	require.Equal(t, realQueueCapacity, q.Outputs.Size())
}

// P1: a full output queue retains the completed mutating turn's carriage
// and retries only the enqueue; the command executes exactly once; freeing
// one slot delivers exactly one carriage.
func TestOfferWithRetry_FullQueue_RetainsThenDeliversOnce(t *testing.T) {
	const chatID = int64(-9600000001)
	withRetryIntervals(t, 10*time.Millisecond, 40*time.Millisecond)
	withFakeHandler(t, &fakeHandler{})

	a, q := newRealQueueActor(t, chatID, []*models.Carriage{{
		ChatID:    chatID,
		MsgType:   models.MsgTypeCommand,
		Recipient: "rcpt-retry",
		Msg:       models.NewMessage(false, 1, "alice", "user", retryStubName, "", ""),
	}}, testIdleRetireTimeout)
	fillOutputs(t, q, chatID)

	done := make(chan error, 1)
	go func() {
		done <- a.dispatchTurn(t.Context(), func() error { return a.mr.msgRuler(t.Context()) })
	}()

	deadline := time.After(3 * time.Second)
	for retryStub.count() == 0 {
		select {
		case <-deadline:
			t.Fatal("command never executed")
		case <-time.After(5 * time.Millisecond):
		}
	}
	assert.Equal(t, realQueueCapacity, q.Outputs.Size(),
		"retained carriage must not be delivered while the queue is full")

	// Free exactly one slot; the retained carriage must land in it.
	_, err := q.Outputs.Get()
	require.NoError(t, err)

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(3 * time.Second):
		t.Fatal("retained carriage never delivered after a slot freed")
	}

	assert.Equal(t, 1, retryStub.count(), "command must execute exactly once")
	require.Equal(t, realQueueCapacity, q.Outputs.Size(), "exactly one delivery, no duplicates")
	delivered := 0
	for range realQueueCapacity {
		c, err := q.Outputs.Get()
		require.NoError(t, err)
		if c.Msg != nil && c.Msg.Text == retryStubReply {
			delivered++
		}
	}
	assert.Equal(t, 1, delivered, "the retained carriage must be delivered exactly once")
}

// P2: cancellation during the retry window drops the retained carriage and
// returns promptly; the queue is unchanged.
func TestOfferWithRetry_CancelDuringRetry_ExitsClean(t *testing.T) {
	const chatID = int64(-9600000002)
	withRetryIntervals(t, 10*time.Millisecond, 40*time.Millisecond)

	a, q := newRealQueueActor(t, chatID, nil, testIdleRetireTimeout)
	fillOutputs(t, q, chatID)

	stalls := make(chan struct{}, 64)
	prevStall := logOutputStall
	logOutputStall = func(int64, time.Duration) { stalls <- struct{}{} }
	t.Cleanup(func() { logOutputStall = prevStall })

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		done <- a.offerWithRetry(ctx, &models.Carriage{ChatID: chatID, MsgType: models.MsgTypeResponse})
	}()

	// Wait for at least two retry stalls before canceling.
	for range 2 {
		select {
		case <-stalls:
		case <-time.After(3 * time.Second):
			t.Fatal("retry stalls never happened")
		}
	}
	cancel()

	select {
	case err := <-done:
		assert.ErrorIs(t, err, context.Canceled)
	case <-time.After(3 * time.Second):
		t.Fatal("retry loop did not exit after cancellation")
	}
	assert.Equal(t, realQueueCapacity, q.Outputs.Size(), "dropped carriage must not appear in the queue")
}

// P3: retry intervals double up to the cap and never exceed it; the same
// carriage pointer is offered on every attempt - never rebuilt.
func TestOfferWithRetry_IntervalCapped(t *testing.T) {
	const chatID = int64(-9600000003)
	withRetryIntervals(t, 5*time.Millisecond, 40*time.Millisecond)

	fq := &retryFakeQueue{err: queue.ErrQueueIsFull}
	a := &actor{chatID: chatID, queue: &queuepool.ChatQueue{Outputs: fq}}

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	carriage := &models.Carriage{ChatID: chatID, MsgType: models.MsgTypeResponse}
	go func() { done <- a.offerWithRetry(ctx, carriage) }()

	deadline := time.After(3 * time.Second)
	for {
		fq.mu.Lock()
		n := len(fq.attempts)
		fq.mu.Unlock()
		if n >= 8 {
			break
		}
		select {
		case <-deadline:
			t.Fatal("not enough retry attempts observed")
		case <-time.After(2 * time.Millisecond):
		}
	}
	cancel()
	assert.ErrorIs(t, <-done, context.Canceled)

	fq.mu.Lock()
	defer fq.mu.Unlock()
	require.GreaterOrEqual(t, len(fq.attempts), 8)
	for _, item := range fq.items {
		assert.Same(t, carriage, item, "every attempt must offer the identical carriage")
	}
	for i := 2; i < len(fq.attempts); i++ {
		gap := fq.attempts[i].Sub(fq.attempts[i-1])
		assert.LessOrEqual(t, gap, 55*time.Millisecond,
			"retry interval %s exceeds the cap", gap)
	}
	// The doubling ladder reaches the cap: the last gaps sit at the capped
	// interval, not at the growing one.
	lastGap := fq.attempts[len(fq.attempts)-1].Sub(fq.attempts[len(fq.attempts)-2])
	assert.GreaterOrEqual(t, lastGap, 35*time.Millisecond, "capped interval expected at the ladder top")
}

// Completeness pins on the primitives: nil rejection, no offer on a
// pre-canceled context, success after transient fullness, byte-identical
// reuse, and no retry for non-capacity errors.
func TestOfferWithRetry_Primitives(t *testing.T) {
	t.Run("nil carriage rejected without an offer", func(t *testing.T) {
		fq := &retryFakeQueue{}
		err := offerOnce(&queuepool.ChatQueue{Outputs: fq}, nil)
		require.Error(t, err)
		assert.Zero(t, fq.offerCount())
	})

	t.Run("canceled before first offer never attempts", func(t *testing.T) {
		withRetryIntervals(t, 5*time.Millisecond, 20*time.Millisecond)
		fq := &retryFakeQueue{err: queue.ErrQueueIsFull}
		a := &actor{chatID: -9600000004, queue: &queuepool.ChatQueue{Outputs: fq}}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		err := a.offerWithRetry(ctx, &models.Carriage{ChatID: -9600000004})
		assert.ErrorIs(t, err, context.Canceled)
		assert.Zero(t, fq.offerCount())
	})

	t.Run("delivers after transient fullness with identical pointer", func(t *testing.T) {
		withRetryIntervals(t, 5*time.Millisecond, 20*time.Millisecond)
		fq := &retryFakeQueue{failFirst: 2} // full twice, then accepts
		a := &actor{chatID: -9600000005, queue: &queuepool.ChatQueue{Outputs: fq}}
		carriage := &models.Carriage{ChatID: -9600000005, MsgType: models.MsgTypeResponse}
		require.NoError(t, a.offerWithRetry(t.Context(), carriage))
		assert.Equal(t, 3, fq.offerCount())
		require.Len(t, fq.items, 1)
		assert.Same(t, carriage, fq.items[0])
	})

	t.Run("non-capacity error surfaces without retry", func(t *testing.T) {
		withRetryIntervals(t, 5*time.Millisecond, 20*time.Millisecond)
		boom := errors.New("outputs exploded")
		fq := &retryFakeQueue{err: boom}
		a := &actor{chatID: -9600000006, queue: &queuepool.ChatQueue{Outputs: fq}}
		err := a.offerWithRetry(t.Context(), &models.Carriage{ChatID: -9600000006})
		assert.ErrorIs(t, err, boom)
		assert.Equal(t, 1, fq.offerCount(), "a non-capacity error must not be retried")
	})
}

// P4: pending output blocks idle retirement both in the live loop and in
// the predicate itself - a blocking retry never services the idle select,
// so only the direct predicate pin detects clause removal.
func TestPendingOutput_BlocksIdleRetirement_EndToEnd(t *testing.T) {
	const chatID = int64(-9600000007)
	withRetryIntervals(t, 10*time.Millisecond, 40*time.Millisecond)
	withFakeHandler(t, &fakeHandler{})

	a, q := newRealQueueActor(t, chatID, []*models.Carriage{{
		ChatID:    chatID,
		MsgType:   models.MsgTypeCommand,
		Recipient: "rcpt-retry",
		Msg:       models.NewMessage(false, 1, "alice", "user", retryStubName, "", ""),
	}}, 100*time.Millisecond)
	fillOutputs(t, q, chatID)

	reports, cancel := runActor(t, a)

	deadline := time.After(3 * time.Second)
	for retryStub.count() == 0 {
		select {
		case <-deadline:
			t.Fatal("command never executed")
		case <-time.After(5 * time.Millisecond):
		}
	}
	// Idle timeout is 100ms; the retained output must hold the actor alive
	// well past it.
	select {
	case rep := <-reports:
		t.Fatalf("actor retired while output was retained: %+v", rep)
	case <-time.After(500 * time.Millisecond):
	}

	// Freeing a slot delivers the carriage; the actor then goes fully idle
	// and retires.
	_, err := q.Outputs.Get()
	require.NoError(t, err)
	select {
	case rep := <-reports:
		require.Equal(t, exitClean, rep.reason)
	case <-time.After(3 * time.Second):
		t.Fatal("actor never retired after the output was delivered")
	}
	cancel()

	// Direct predicate pin: the pendingOutput clause holds retirement even
	// with every other clause idle.
	pb, _ := newRealQueueActor(t, -9600000008, nil, testIdleRetireTimeout)
	pb.pendingOutput = true
	assert.False(t, pb.idle(), "pending output must block the idle predicate")
	pb.pendingOutput = false
	assert.True(t, pb.idle(), "the same actor is idle once the output clears")
}

// P5: the stall and drop log lines carry typed fields only (chat identity,
// interval, error) and never output content; the func-var hooks are the
// observation mechanism because the logging package has no observer.
func TestOfferRetry_Logs_CarryIdentityNotContent(t *testing.T) {
	const chatID = int64(-9600000009)
	withRetryIntervals(t, 5*time.Millisecond, 20*time.Millisecond)

	fq := &retryFakeQueue{err: queue.ErrQueueIsFull}
	a := &actor{chatID: chatID, queue: &queuepool.ChatQueue{Outputs: fq}}

	type stallRecord struct {
		chatID   int64
		interval time.Duration
	}
	type dropRecord struct {
		chatID int64
		err    error
	}
	var mu sync.Mutex
	stalls := []stallRecord{}
	drops := []dropRecord{}
	prevStall, prevDrop := logOutputStall, logOutputDrop
	logOutputStall = func(id int64, d time.Duration) {
		mu.Lock()
		stalls = append(stalls, stallRecord{id, d})
		mu.Unlock()
	}
	logOutputDrop = func(id int64, err error) {
		mu.Lock()
		drops = append(drops, dropRecord{id, err})
		mu.Unlock()
	}
	t.Cleanup(func() { logOutputStall, logOutputDrop = prevStall, prevDrop })

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		done <- a.offerWithRetry(ctx, &models.Carriage{ChatID: chatID, MsgType: models.MsgTypeResponse})
	}()
	deadline := time.After(3 * time.Second)
	for {
		mu.Lock()
		n := len(stalls)
		mu.Unlock()
		if n >= 2 {
			break
		}
		select {
		case <-deadline:
			t.Fatal("no stall episodes recorded")
		case <-time.After(2 * time.Millisecond):
		}
	}
	cancel()
	assert.ErrorIs(t, <-done, context.Canceled)

	mu.Lock()
	defer mu.Unlock()
	require.NotEmpty(t, stalls)
	assert.Equal(t, chatID, stalls[0].chatID)
	assert.Equal(t, 5*time.Millisecond, stalls[0].interval, "stall logs the pending interval")
	require.Len(t, drops, 1)
	assert.Equal(t, chatID, drops[0].chatID)
	assert.ErrorIs(t, drops[0].err, context.Canceled)
}

// A failed reply turn retains and retries the failure carriage but
// still returns the ORIGINAL handler error once delivery succeeds; success
// state is untouched.
func TestOfferWithRetry_FailedReply_PreservesHandlerError(t *testing.T) {
	const chatID = int64(-9600000010)
	withRetryIntervals(t, 10*time.Millisecond, 40*time.Millisecond)
	handlerErr := errors.New("reply handler exploded")
	handlerCalled := make(chan struct{}, 1)
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		handlerCalled <- struct{}{}
		return nil, handlerErr
	}})

	a, q := newRealQueueActor(t, chatID, []*models.Carriage{{
		ChatID:  chatID,
		MsgType: models.MsgTypeReply,
		Msg:     models.NewMessage(false, 1, "u", "user", "hello", "", ""),
	}}, testIdleRetireTimeout)
	fillOutputs(t, q, chatID)

	done := make(chan error, 1)
	go func() {
		done <- a.dispatchTurn(t.Context(), func() error { return a.mr.msgRuler(t.Context()) })
	}()

	deadline := time.After(3 * time.Second)
	select {
	case <-handlerCalled:
	case <-deadline:
		t.Fatal("reply handler never ran")
	}
	// The failure carriage is retained while the queue is full; only freeing
	// a slot lets it through.
	_, err := q.Outputs.Get()
	require.NoError(t, err)

	select {
	case err := <-done:
		require.Error(t, err)
		assert.ErrorIs(t, err, handlerErr, "the original handler error stays primary")
		assert.NotErrorIs(t, err, context.Canceled)
	case <-time.After(3 * time.Second):
		t.Fatal("reply turn never completed after delivery")
	}

	failure := 0
	for range realQueueCapacity {
		c, err := q.Outputs.Get()
		require.NoError(t, err)
		if c.Msg != nil && c.Msg.Text == fmt.Sprintf(failureReplyWithCauseFormat, handlerErr) {
			failure++
		}
	}
	assert.Equal(t, 1, failure, "exactly one failure reply delivered")
}

// The summary route (sendSummaryAnswer -> sendResponseToQueue -> deliver)
// must run the same retaining retry: a full output queue holds the summary
// carriage, not discarding it, and exactly one delivery lands once a slot
// frees.
func TestOfferWithRetry_SummaryRoute_RetainsThenDeliversOnce(t *testing.T) {
	const chatID = int64(-9600000011)
	const summaryText = "congested summary body"
	withRetryIntervals(t, 10*time.Millisecond, 40*time.Millisecond)
	withFakeHandler(t, &fakeHandler{})

	a, q := newRealQueueActor(t, chatID, nil, testIdleRetireTimeout)
	fillOutputs(t, q, chatID)

	stalls := make(chan struct{}, 64)
	prevStall := logOutputStall
	logOutputStall = func(int64, time.Duration) { stalls <- struct{}{} }
	t.Cleanup(func() { logOutputStall = prevStall })

	summary := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeResponse,
		Msg:     models.NewMessage(true, 0, "", "assistant", summaryText, "", ""),
	}
	done := make(chan error, 1)
	go func() {
		done <- a.mr.sendSummaryAnswer(t.Context(), summary)
	}()

	select {
	case <-stalls:
	case <-time.After(3 * time.Second):
		t.Fatal("summary carriage was not retained on the full queue")
	}
	assert.Equal(t, realQueueCapacity, q.Outputs.Size(),
		"retained summary must not be delivered while the queue is full")

	_, err := q.Outputs.Get()
	require.NoError(t, err)

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(3 * time.Second):
		t.Fatal("retained summary never delivered after a slot freed")
	}

	require.Equal(t, realQueueCapacity, q.Outputs.Size(), "exactly one delivery, no duplicates")
	delivered := 0
	for range realQueueCapacity {
		c, err := q.Outputs.Get()
		require.NoError(t, err)
		if c.Msg != nil && c.Msg.Text == summaryText {
			delivered++
		}
	}
	assert.Equal(t, 1, delivered, "the retained summary must be delivered exactly once")
}

// retryFakeQueue is a Queue stand-in whose Offer records every attempt;
// while err is non-nil it fails with that error, and failFirst counts
// leading full-queue failures before accepting.
type retryFakeQueue struct {
	mu        sync.Mutex
	items     []*models.Carriage
	attempts  []time.Time
	err       error
	failFirst int
}

func (f *retryFakeQueue) Offer(item *models.Carriage) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.attempts = append(f.attempts, time.Now())
	if f.err != nil {
		return f.err
	}
	if len(f.attempts) <= f.failFirst {
		return queue.ErrQueueIsFull
	}
	f.items = append(f.items, item)
	return nil
}

func (f *retryFakeQueue) offerCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.attempts)
}

// The remaining Queue[T] methods are unused here; they panic to surface
// accidental coupling.
func (f *retryFakeQueue) Get() (*models.Carriage, error)    { panic("unused") }
func (f *retryFakeQueue) Reset()                            { panic("unused") }
func (f *retryFakeQueue) Contains(*models.Carriage) bool    { panic("unused") }
func (f *retryFakeQueue) Peek() (*models.Carriage, error)   { panic("unused") }
func (f *retryFakeQueue) Size() int                         { return 0 }
func (f *retryFakeQueue) IsEmpty() bool                     { return true }
func (f *retryFakeQueue) Iterator() <-chan *models.Carriage { panic("unused") }
func (f *retryFakeQueue) Clear() []*models.Carriage         { panic("unused") }
