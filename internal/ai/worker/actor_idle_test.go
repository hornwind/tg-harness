package worker

import (
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/cenkalti/backoff/v5"
	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testIdleRetireTimeout mirrors the production default retirement window
// for direct runChatActor calls in tests.
const testIdleRetireTimeout = 10 * time.Minute

// Idle retirement: a fully idle actor exits cleanly after the timeout, every
// idle clause blocks retirement, activity re-arms the clock, and retirement
// feeds the manager a clean report that returns the chat to absent.

// newIdleTestActor builds an actor over a real queue with a millisecond-scale
// retirement timeout (set before run, never mutated afterwards).
func newIdleTestActor(chatID int64, inputs []*models.Carriage) *actor {
	q := &queuepool.ChatQueue{
		Inputs:  queue.NewBlocking(inputs, queue.WithCapacity(128)),
		Outputs: &fakeQueue{},
	}
	lim := new(int64)
	*lim = maxWordAccumulation
	la := new(time.Time)
	*la = time.Now()
	bcf := backoff.NewExponentialBackOff()
	// An inert accumulation-check cadence: no check dispatch may run (and
	// reset the in-flight bookkeeping) inside these short tests.
	bcf.InitialInterval = time.Hour
	mr := &MessageRuler{
		chatID:          chatID,
		triggerCh:       make(chan struct{}, 1),
		backoff:         bcf,
		queue:           q,
		accumulationLim: lim,
		lastAnswer:      la,
	}
	return &actor{
		chatID:      chatID,
		generation:  1,
		queue:       q,
		mr:          mr,
		idleTimeout: 60 * time.Millisecond,
	}
}

func runActor(t *testing.T, a *actor) (<-chan exitReport, context.CancelFunc) {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan exitReport, 1)
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		done <- a.run(ctx)
	}()
	// Join on cleanup so the actor goroutine is fully gone before the
	// test's config restore runs (cleanups are LIFO).
	t.Cleanup(func() {
		cancel()
		select {
		case <-finished:
		case <-time.After(5 * time.Second):
		}
	})
	return done, cancel
}

// awaitReport reads the actor's exit report with a deadline.
func awaitReport(t *testing.T, reports <-chan exitReport, d time.Duration) exitReport {
	t.Helper()
	select {
	case rep := <-reports:
		return rep
	case <-time.After(d):
		t.Fatal("actor did not exit within the deadline")
		return exitReport{}
	}
}

// P1: fully idle actor retires with a clean report.
func TestActor_IdleRetires_CleanExit(t *testing.T) {
	withNilConsumerConfig(t)

	a := newIdleTestActor(-9400000001, nil)
	reports, _ := runActor(t, a)

	rep := awaitReport(t, reports, 3*time.Second)
	assert.Equal(t, exitClean, rep.reason, "idle retirement is a clean exit")
	assert.Equal(t, a.chatID, rep.chatID)
}

// The retirement deadline must be reachable when it is LONGER than the poll
// interval. The quiet pass runs on every 500ms poll; re-arming on every
// pass would reset the deadline forever, so any production-shaped timeout
// (the default is minutes, not milliseconds) would never fire.
func TestActor_IdleTimeoutLongerThanPoll_Retires(t *testing.T) {
	withNilConsumerConfig(t)

	a := newIdleTestActor(-9400000006, nil)
	a.idleTimeout = 2 * time.Second
	reports, cancel := runActor(t, a)
	defer cancel()

	rep := awaitReport(t, reports, 6*time.Second)
	assert.Equal(t, exitClean, rep.reason, "a timeout above the poll cadence must still retire")
}

// P2: accumulation present -> not idle -> no retirement while the records
// exist; the actor still exits clean on cancellation.
func TestActor_AccumulationBlocksRetirement(t *testing.T) {
	chatID := int64(-9400000002)
	repo, err := bboltstor.OpenOrCreateRepository(
		filepath.Join(t.TempDir(), "idle_accum.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(repo.Close)

	bucketAny, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	require.NoError(t, bucketAny.StoreMessages("accumulation", []models.Message{
		{Role: "user", Username: "tester", Text: "buffered conversation"},
	}))

	withFakeHandler(t, &fakeHandler{})
	GetConsumerConfig().Repository = repo

	a := newIdleTestActor(chatID, nil)
	reports, cancel := runActor(t, a)

	// The window must span the first poll tick (500ms) plus the retirement
	// timeout: that is the earliest a wrongly-armed timer could fire.
	select {
	case rep := <-reports:
		t.Fatalf("actor retired despite accumulation (reason %v)", rep.reason)
	case <-time.After(1500 * time.Millisecond):
	}

	cancel()
	rep := awaitReport(t, reports, 3*time.Second)
	assert.Equal(t, exitClean, rep.reason)
}

// P3: each remaining idle clause blocks retirement at the field level.
func TestActor_IdleClausesBlockRetirement(t *testing.T) {
	cases := []struct {
		name string
		set  func(a *actor)
	}{
		{name: "pending output blocks", set: func(a *actor) { a.pendingOutput = true }},
		{name: "turn in flight blocks", set: func(a *actor) { a.turnInFlight = true }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			withNilConsumerConfig(t)

			a := newIdleTestActor(-9400000003, nil)
			tc.set(a)
			reports, cancel := runActor(t, a)

			select {
			case rep := <-reports:
				t.Fatalf("actor retired with the clause active (reason %v)", rep.reason)
			case <-time.After(1500 * time.Millisecond):
			}
			cancel()
		})
	}
}

// P4: activity re-arms the clock - a message arriving after arming is
// processed first; retirement happens only after a fresh full quiet period.
func TestActor_ActivityRearmsIdleTimer(t *testing.T) {
	withNilConsumerConfig(t)

	a := newIdleTestActor(-9400000004, nil)
	// 200ms window after the first poll tick (500ms): the arming happens at
	// ~500ms, the timer fires at ~700ms, and the message must land inside
	// that window (~600ms) so the fire-time re-check sees it.
	a.idleTimeout = 200 * time.Millisecond
	reports, _ := runActor(t, a)

	time.Sleep(600 * time.Millisecond)
	require.NoError(t, a.queue.Inputs.Offer(&models.Carriage{
		ChatID:  a.chatID,
		MsgType: models.MsgTypeGroup,
		Msg:     models.NewMessage(false, 1, "u", "user", "hello", "", ""),
	}))

	start := time.Now()
	rep := awaitReport(t, reports, 5*time.Second)
	elapsed := time.Since(start)

	assert.Equal(t, exitClean, rep.reason)
	assert.True(t, a.queue.Inputs.IsEmpty(),
		"the message must be consumed before retirement")
	assert.Greater(t, elapsed, 300*time.Millisecond,
		"retirement must follow the post-activity quiet period, not the original arming")
}

// P5: after idle retirement the chat holds no actor; repeated empty
// discovery does not respawn; the next input re-admits with a fresh
// generation within one tick.
func TestActor_ReadmissionOnNextMessage(t *testing.T) {
	const chatID = int64(-9400000005)
	withFakeHandler(t, &fakeHandler{})

	q := &queuepool.ChatQueue{
		Inputs:  queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(4)),
		Outputs: &fakeQueue{},
	}
	require.NoError(t, q.Inputs.Offer(&models.Carriage{
		ChatID: chatID, MsgType: models.MsgTypeGroup,
		Msg: models.NewMessage(false, 1, "u", "user", "first", "", ""),
	}))

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	// The spawned actors resolve their queue through the pool singleton, so
	// the queue must live there (the worker is not a producer).
	singleton := queuepool.GetQueuePool()
	if singleton.ChatQueues == nil {
		singleton.ChatQueues = make(map[int64]*queuepool.ChatQueue)
	}
	singleton.ChatQueues[chatID] = q
	t.Cleanup(func() { delete(singleton.ChatQueues, chatID) })

	m := newLifecycleManager()
	m.qPool = &fakeQPool{chats: map[int64]*queuepool.ChatQueue{chatID: q}}

	var mu sync.Mutex
	type spawnInfo struct {
		generation uint64
		exited     bool
	}
	spawns := []spawnInfo{}
	m.spawnActor = func(spawnCtx context.Context, id int64, generation uint64) *actorHandle {
		actorCtx, actorCancel := context.WithCancel(spawnCtx)
		done := make(chan struct{})
		mu.Lock()
		index := len(spawns)
		spawns = append(spawns, spawnInfo{generation: generation})
		mu.Unlock()
		go func() {
			defer close(done)
			rep := runChatActor(actorCtx, id, generation, 50*time.Millisecond, m, nil)
			mu.Lock()
			spawns[index].exited = rep.reason == exitClean
			mu.Unlock()
			err := rep.err
			if rep.reason == exitClean {
				err = nil
			}
			m.reportExit(spawnCtx, dedicatedID(id), generation, normalizeExitError(err))
		}()
		return &actorHandle{id: dedicatedID(id), generation: generation, done: done, cancel: actorCancel}
	}

	runDone := make(chan struct{})
	go func() {
		defer close(runDone)
		m.run(ctx)
	}()

	// cond functions take the spawn lock themselves.
	waitFor := func(desc string, cond func() bool) {
		t.Helper()
		deadline := time.After(6 * time.Second)
		for {
			if cond() {
				return
			}
			select {
			case <-deadline:
				t.Fatalf("timed out waiting for %s", desc)
			case <-time.After(10 * time.Millisecond):
			}
		}
	}

	// First admission consumes the message and retires.
	m.postEvent(ctx, managerEvent{kind: eventDiscoveryTick})
	waitFor("first spawn", func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(spawns) >= 1
	})
	firstGen := func() uint64 {
		mu.Lock()
		defer mu.Unlock()
		return spawns[0].generation
	}()
	waitFor("idle retirement", func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(spawns) == 1 && spawns[0].exited
	})

	// Repeated empty discovery must not respawn.
	for range 3 {
		m.postEvent(ctx, managerEvent{kind: eventDiscoveryTick})
	}
	mu.Lock()
	n := len(spawns)
	mu.Unlock()
	time.Sleep(200 * time.Millisecond)
	mu.Lock()
	nAfter := len(spawns)
	mu.Unlock()
	assert.Equal(t, n, nAfter, "empty discovery after retirement must not respawn")

	// The next input re-admits with a fresh generation.
	require.NoError(t, q.Inputs.Offer(&models.Carriage{
		ChatID: chatID, MsgType: models.MsgTypeGroup,
		Msg: models.NewMessage(false, 2, "u", "user", "second", "", ""),
	}))
	m.postEvent(ctx, managerEvent{kind: eventDiscoveryTick})
	waitFor("re-admission", func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(spawns) >= 2
	})
	mu.Lock()
	secondGen := spawns[1].generation
	mu.Unlock()
	assert.Greater(t, secondGen, firstGen, "re-admission carries a fresh generation")

	cancel()
	<-runDone
}

// testAckIntent mirrors the intent record's wire shape for seeding storage.
type testAckIntent struct {
	Identities []bboltstor.RecordIdentity `json:"identities"`
	Stage      string                     `json:"stage"`
}

// A committed intent recovers at actor startup without any new traffic or
// backend call - across a real repository close/reopen - and the actor then
// retires idle.
func TestActor_SpawnRecoversCommittedIntent_WithoutNewTraffic(t *testing.T) {
	chatID := int64(-9400000006)
	dbPath := filepath.Join(t.TempDir(), "recover.db")

	repo1, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	bucket1Any, err := repo1.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	bucket1, ok := bucket1Any.(*bboltstor.ContextBucket)
	require.True(t, ok)
	require.NoError(t, bucket1.StoreMessages("accumulation", []models.Message{
		{Role: "user", Username: "tester", Text: "consumed record"},
	}))
	keyed, err := bucket1.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, keyed, 1)
	intentData, err := json.Marshal(testAckIntent{
		Identities: []bboltstor.RecordIdentity{keyed[0].Identity},
		Stage:      "committed",
	})
	require.NoError(t, err)
	require.NoError(t, bucket1.Set(ctxbuild.KeyAccumulationAckIntent, intentData))
	repo1.Close()

	// Reopen from disk: intent and records both survived.
	repo2, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	t.Cleanup(repo2.Close)

	handlerCalls := 0
	withFakeHandler(t, &fakeHandler{accumulationFunc: func(context.Context, int64) (*models.Carriage, error) {
		handlerCalls++
		return nil, errors.New("no generation may run")
	}})
	GetConsumerConfig().Repository = repo2
	GetConsumerConfig().RecoverAccumulationAck = func(ctx context.Context, id int64) error {
		return msghandler.RecoverAccumulationAck(ctx, repo2, id)
	}

	a := newIdleTestActor(chatID, nil)
	a.idleTimeout = 60 * time.Millisecond
	reports, _ := runActor(t, a)
	rep := awaitReport(t, reports, 6*time.Second)

	assert.Equal(t, exitClean, rep.reason, "recovery then idle retirement is clean")
	assert.Equal(t, 0, handlerCalls, "recovery needs no backend call")

	bucket2Any, err := repo2.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	remaining, err := bucket2Any.GetCurrentContext("accumulation")
	require.NoError(t, err)
	assert.Empty(t, remaining, "the committed intent's record is acknowledged")
	intent, err := bucket2Any.Get(ctxbuild.KeyAccumulationAckIntent)
	require.NoError(t, err)
	assert.Empty(t, intent, "the completed intent is cleared")
}

// Transient recovery failures retry idempotently, then normal work proceeds.
func TestActor_RecoveryRetriesTransientFailures(t *testing.T) {
	chatID := int64(-9400000007)

	prev := recoveryRetryInterval
	recoveryRetryInterval = 5 * time.Millisecond
	t.Cleanup(func() { recoveryRetryInterval = prev })

	calls := 0
	withFakeHandler(t, &fakeHandler{})
	GetConsumerConfig().RecoverAccumulationAck = func(context.Context, int64) error {
		calls++
		if calls < 3 {
			return errors.New("transient storage failure")
		}
		return nil
	}

	a := newIdleTestActor(chatID, nil)
	reports, _ := runActor(t, a)

	rep := awaitReport(t, reports, 5*time.Second)
	assert.Equal(t, exitClean, rep.reason, "recovery succeeded after retries")
	assert.GreaterOrEqual(t, calls, 3)
}

// A hard recovery failure blocks normal work: failed exit, records retained.
func TestActor_RecoveryFailure_BlocksWorkAndFails(t *testing.T) {
	chatID := int64(-9400000008)

	prev := recoveryRetryInterval
	recoveryRetryInterval = 5 * time.Millisecond
	t.Cleanup(func() { recoveryRetryInterval = prev })

	calls := 0
	withFakeHandler(t, &fakeHandler{})
	GetConsumerConfig().RecoverAccumulationAck = func(context.Context, int64) error {
		calls++
		return errors.New("storage is down")
	}

	a := newIdleTestActor(chatID, nil)
	reports, _ := runActor(t, a)

	rep := awaitReport(t, reports, 5*time.Second)
	assert.Equal(t, exitFailed, rep.reason, "a hard recovery failure fails the actor")
	assert.Error(t, rep.err)
	assert.Equal(t, recoveryRetryLimit+1, calls, "retries are bounded")
}

// Canceled recovery exits clean; the next actor run owns the retry.
func TestActor_RecoveryCanceled_ExitsClean(t *testing.T) {
	chatID := int64(-9400000009)

	withFakeHandler(t, &fakeHandler{})
	GetConsumerConfig().RecoverAccumulationAck = func(ctx context.Context, _ int64) error {
		<-ctx.Done()
		return ctx.Err()
	}

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan exitReport, 1)
	a := newIdleTestActor(chatID, nil)
	go func() { done <- a.run(ctx) }()

	time.Sleep(50 * time.Millisecond)
	cancel()

	select {
	case rep := <-done:
		assert.Equal(t, exitClean, rep.reason, "canceled recovery is a clean exit")
	case <-time.After(3 * time.Second):
		t.Fatal("canceled recovery did not exit")
	}
}

// The successful-turn emission fires only for real handler dispatches.

type capturedTurn struct {
	chatID     int64
	generation uint64
}

// captureEvents records success emissions; used only from the test goroutine
// (dispatchTurn runs synchronously there), so no lock is needed.
type captureEvents struct {
	turns []capturedTurn
}

func (c *captureEvents) postSuccessTurn(_ context.Context, chatID int64, generation uint64) {
	c.turns = append(c.turns, capturedTurn{chatID: chatID, generation: generation})
}

// A reply turn through the seam emits one successful-turn event carrying the
// actor's identity; a plain accumulation turn emits none.
func TestActor_SuccessTurnEmission_DispatchedOnly(t *testing.T) {
	const chatID = int64(-9400000010)
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, c *models.Carriage) (*models.Carriage, error) {
		return c, nil
	}})

	newQueuedActor := func(msgType models.MsgType) *actor {
		a := newIdleTestActor(chatID, []*models.Carriage{{
			ChatID:  chatID,
			MsgType: msgType,
			Msg:     models.NewMessage(false, 1, "u", "user", "payload", "", ""),
		}})
		a.generation = 7
		a.events = &captureEvents{}
		return a
	}

	// Dispatched turn: success event with identity.
	reply := newQueuedActor(models.MsgTypeReply)
	require.NoError(t, reply.dispatchTurn(t.Context(), func() error {
		return reply.mr.msgRuler(t.Context())
	}))
	events := reply.events.(*captureEvents)
	require.Len(t, events.turns, 1, "a successful handler turn emits one event")
	assert.Equal(t, chatID, events.turns[0].chatID)
	assert.Equal(t, uint64(7), events.turns[0].generation)
	assert.False(t, reply.turnInFlight, "the in-flight flag clears")

	// Bookkeeping-only turn: no emission.
	group := newQueuedActor(models.MsgTypeGroup)
	require.NoError(t, group.dispatchTurn(t.Context(), func() error {
		return group.mr.msgRuler(t.Context())
	}))
	groupEvents := group.events.(*captureEvents)
	assert.Empty(t, groupEvents.turns, "a plain accumulation turn emits no success event")
}

// A dispatched turn's success flag must not leak into the next turn on the
// SAME actor: a reply dispatch (one emission) followed by a bookkeeping-only
// group turn still yields exactly one emission. The stale flag would end a
// cooldown probation on a turn that ran no handler work.
func TestActor_SequentialTurns_SingleEmission(t *testing.T) {
	const chatID = int64(-9400000012)
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, c *models.Carriage) (*models.Carriage, error) {
		return c, nil
	}})

	msg := func(msgType models.MsgType) *models.Carriage {
		return &models.Carriage{
			ChatID:  chatID,
			MsgType: msgType,
			Msg:     models.NewMessage(false, 1, "u", "user", "payload", "", ""),
		}
	}
	a := newIdleTestActor(chatID, []*models.Carriage{msg(models.MsgTypeReply), msg(models.MsgTypeGroup)})
	a.generation = 7
	a.events = &captureEvents{}

	require.NoError(t, a.dispatchTurn(t.Context(), func() error {
		return a.mr.msgRuler(t.Context())
	}))
	require.NoError(t, a.dispatchTurn(t.Context(), func() error {
		return a.mr.msgRuler(t.Context())
	}))

	events := a.events.(*captureEvents)
	require.Len(t, events.turns, 1, "the bookkeeping-only turn must not re-emit the stale flag")
	assert.Equal(t, chatID, events.turns[0].chatID)
	assert.Equal(t, uint64(7), events.turns[0].generation)
}

// End to end: the actor's real emission ends a cooldown probation through
// the manager.
func TestActor_SuccessTurnEndsProbation_ThroughManager(t *testing.T) {
	const chatID = int64(-9400000011)
	q := &queuepool.ChatQueue{
		Inputs:  queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(2)),
		Outputs: &fakeQueue{},
	}
	h := newLifecycleHarness(t, chatID)
	// After the harness: its nil-config registration must not overwrite the
	// handler config this test dispatches through.
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, c *models.Carriage) (*models.Carriage, error) {
		return c, nil
	}})

	// Drive the chat to suspension with simple recorded spawns.
	h.tick()
	for range 4 {
		h.failCycle(chatID)
	}
	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	require.Equal(t, chatSuspended, h.rec(chatID).state)

	// The cooldown attempt runs a REAL actor over the queue: it consumes the
	// reply message, emits the success event, and retires idle.
	lim := maxWordAccumulation
	la := time.Now()
	h.m.spawnActor = func(_ context.Context, id int64, generation uint64) *actorHandle {
		done := make(chan struct{})
		a := &actor{
			chatID: id, generation: generation, events: h.m,
			queue: q,
			mr: &MessageRuler{
				chatID: id, triggerCh: make(chan struct{}, 1),
				backoff: func() *backoff.ExponentialBackOff {
					b := backoff.NewExponentialBackOff()
					b.InitialInterval = time.Hour
					return b
				}(),
				queue:           q,
				accumulationLim: &lim, lastAnswer: &la,
			},
			idleTimeout: 40 * time.Millisecond,
		}
		go func() {
			defer close(done)
			rep := a.run(h.ctx)
			err := rep.err
			if rep.reason == exitClean {
				err = nil
			}
			h.m.reportExit(h.ctx, dedicatedID(id), generation, normalizeExitError(err))
		}()
		return &actorHandle{id: dedicatedID(id), generation: generation, done: done, cancel: func() {}}
	}

	// Queue the reply the probation actor will process.
	require.NoError(t, q.Inputs.Offer(&models.Carriage{
		ChatID: chatID, MsgType: models.MsgTypeReply,
		Msg: models.NewMessage(false, 1, "u", "user", "recovering", "", ""),
	}))

	h.fireCooldown(chatID)
	require.True(t, h.rec(chatID).probation)

	// Drain the actor's posted events in FIFO order: success first, then
	// the clean exit.
	deadline := time.After(8 * time.Second)
	for h.rec(chatID) != nil && h.rec(chatID).probation {
		select {
		case ev := <-h.m.events:
			h.m.apply(h.ctx, ev)
		default:
		}
		select {
		case <-deadline:
			t.Fatal("probation never ended")
		default:
			time.Sleep(2 * time.Millisecond)
		}
	}
	require.NotNil(t, h.rec(chatID), "the record lives until the clean exit applies")
	assert.False(t, h.rec(chatID).probation,
		"the actor's real successful turn ends probation")

	// The clean exit retires the record entirely.
	for {
		if h.rec(chatID) == nil {
			break
		}
		select {
		case ev := <-h.m.events:
			h.m.apply(h.ctx, ev)
		default:
			time.Sleep(2 * time.Millisecond)
		}
	}
	assert.NotContains(t, h.m.records, dedicatedID(chatID))
}
