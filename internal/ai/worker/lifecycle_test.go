package worker

import (
	"context"
	"errors"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Deterministic lifecycle harness: a fake spawnActor records every spawn and
// returns controllable handles; a fake pool serves discovery; the tests
// apply events synchronously (the test goroutine is the single writer), so
// interleavings are exact with no real timer waits.

type fakeQPool struct {
	chats map[int64]*queuepool.ChatQueue
}

func (f *fakeQPool) GetMap() map[int64]*queuepool.ChatQueue { return f.chats }

type spawnRecord struct {
	chatID     int64
	generation uint64
	done       chan struct{}
}

type lifecycleHarness struct {
	t      *testing.T
	ctx    context.Context
	cancel context.CancelFunc
	m      *lifecycleManager
	pool   *fakeQPool
	spawns []spawnRecord
}

func newLifecycleHarness(t *testing.T, chatIDs ...int64) *lifecycleHarness {
	t.Helper()
	// No repository configured: storage eligibility is deterministically
	// false, so admission happens only through pending input.
	withNilConsumerConfig(t)

	ctx, cancel := context.WithCancel(t.Context())
	h := &lifecycleHarness{t: t, ctx: ctx, cancel: cancel}
	h.pool = &fakeQPool{chats: make(map[int64]*queuepool.ChatQueue)}
	for _, chatID := range chatIDs {
		h.pool.chats[chatID] = eligibleQueue(chatID)
	}

	m := newLifecycleManager()
	m.qPool = h.pool
	m.spawnActor = func(_ context.Context, chatID int64, generation uint64) *actorHandle {
		done := make(chan struct{})
		h.spawns = append(h.spawns, spawnRecord{chatID: chatID, generation: generation, done: done})
		return &actorHandle{
			id: dedicatedID(chatID), generation: generation, done: done,
			cancel: func() { close(done) },
		}
	}
	h.m = m
	t.Cleanup(cancel)
	return h
}

// eligibleQueue builds a queue with one pending input carriage.
func eligibleQueue(chatID int64) *queuepool.ChatQueue {
	return &queuepool.ChatQueue{
		Inputs: queue.NewBlocking([]*models.Carriage{
			{ChatID: chatID, MsgType: models.MsgTypeGroup},
		}, queue.WithCapacity(1)),
	}
}

func (h *lifecycleHarness) tick() {
	h.m.apply(h.ctx, managerEvent{kind: eventDiscoveryTick})
}

func (h *lifecycleHarness) exit(chatID int64, generation uint64, err error) {
	h.m.apply(h.ctx, managerEvent{kind: eventActorExit, id: dedicatedID(chatID), generation: generation, err: err})
}

// rec returns the dedicated record for a chat ID.
func (h *lifecycleHarness) rec(chatID int64) *chatRecord {
	return h.m.records[dedicatedID(chatID)]
}

// fireRestart fires the record's CURRENT restart timer: the same identity a
// real armed timer would post.
func (h *lifecycleHarness) fireRestart(chatID int64) {
	rec := h.rec(chatID)
	require.NotNil(h.t, rec)
	h.m.apply(h.ctx, managerEvent{
		kind: eventRestartTimer, id: dedicatedID(chatID),
		generation: rec.generation, timerToken: rec.timerToken,
	})
}

func (h *lifecycleHarness) fireCooldown(chatID int64) {
	rec := h.rec(chatID)
	require.NotNil(h.t, rec)
	h.m.apply(h.ctx, managerEvent{
		kind: eventCooldownTimer, id: dedicatedID(chatID),
		generation: rec.generation, timerToken: rec.timerToken,
	})
}

func (h *lifecycleHarness) successfulTurn(chatID int64) {
	rec := h.rec(chatID)
	require.NotNil(h.t, rec)
	h.m.apply(h.ctx, managerEvent{
		kind: eventSuccessfulTurn, id: dedicatedID(chatID), generation: rec.generation,
	})
}

var errActorFailed = errors.New("actor failed")

// failCycle drives one failure and its restart: exit the current actor with
// a failure, then fire the armed backoff timer.
func (h *lifecycleHarness) failCycle(chatID int64) {
	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	h.fireRestart(chatID)
}

// P1: a discovery tick landing during restart-wait must not spawn;
// exactly one replacement comes, from the backoff timer.
func TestLifecycle_DiscoveryDuringRestartWait_SingleReplacement(t *testing.T) {
	const chatID = int64(-9300000001)
	h := newLifecycleHarness(t, chatID)

	h.tick()
	require.Len(t, h.spawns, 1, "initial discovery admits one actor")

	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	require.Equal(t, chatRestartWait, h.rec(chatID).state)

	// The interleaving that double-spawned in the old design: a discovery
	// tick during the backoff window.
	h.tick()
	h.tick()
	assert.Len(t, h.spawns, 1, "discovery during restart-wait must not spawn")

	h.fireRestart(chatID)
	assert.Len(t, h.spawns, 2, "exactly one replacement, from the timer")
	assert.Equal(t, chatRunning, h.rec(chatID).state)
	assert.Equal(t, uint64(2), h.rec(chatID).generation)
}

// P2: no respawn before the backoff timer event fires.
func TestLifecycle_NoRestartBeforeBackoffTimer(t *testing.T) {
	const chatID = int64(-9300000002)
	h := newLifecycleHarness(t, chatID)

	h.tick()
	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	require.Equal(t, chatRestartWait, h.rec(chatID).state)

	for range 5 {
		h.tick()
	}
	assert.Len(t, h.spawns, 1, "zero spawns while the backoff is pending")
}

// P3: the fifth failure inside the window suspends with no sixth spawn; each
// cooldown grants exactly one probation attempt; a renewed failure during
// probation suspends again immediately; an explicit successful turn ends
// probation and restores ordinary accounting.
func TestLifecycle_CapThenSuspendThenCooldownResume(t *testing.T) {
	const chatID = int64(-9300000003)
	h := newLifecycleHarness(t, chatID)

	h.tick()
	require.Len(t, h.spawns, 1)

	// Four failure cycles keep the chat in ordinary restart accounting.
	for range 4 {
		h.failCycle(chatID)
	}
	require.Len(t, h.spawns, 5)

	// The fifth failure hits the cap: suspend, no sixth spawn.
	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	assert.Equal(t, chatSuspended, h.rec(chatID).state)
	assert.Len(t, h.spawns, 5, "the cap suspends without a sixth spawn")

	// Cooldown one: a single probation attempt that fails -> immediate
	// re-suspension.
	h.fireCooldown(chatID)
	require.Len(t, h.spawns, 6)
	require.True(t, h.rec(chatID).probation)
	rec = h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	assert.Equal(t, chatSuspended, h.rec(chatID).state)
	assert.Len(t, h.spawns, 6, "a probation failure never buys a second attempt")

	// Cooldown two: one attempt, this time with an explicit successful turn
	// that ends probation and restores ordinary accounting.
	h.fireCooldown(chatID)
	require.Len(t, h.spawns, 7)
	h.successfulTurn(chatID)
	assert.False(t, h.rec(chatID).probation)
	rec = h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	assert.Equal(t, chatRestartWait, h.rec(chatID).state,
		"after probation ends, one failure is an ordinary restart, not a suspension")
	require.Len(t, h.rec(chatID).failures, 1)

	// Climb back to the cap: failures 2..5, then cooldown three grants
	// exactly one attempt again.
	h.fireRestart(chatID)
	for range 3 {
		h.failCycle(chatID)
	}
	rec = h.rec(chatID)
	require.Len(t, rec.failures, 4)
	h.exit(chatID, rec.generation, errActorFailed)
	require.Equal(t, chatSuspended, h.rec(chatID).state)

	h.fireCooldown(chatID)
	assert.Len(t, h.spawns, 12, "each cooldown grants exactly one attempt")
}

// P4: shutdown during the backoff window spawns no replacement,
// even with the restart-timer event already queued.
func TestLifecycle_CancelDuringBackoff_NoReplacement(t *testing.T) {
	const chatID = int64(-9300000004)
	h := newLifecycleHarness(t, chatID)

	h.tick()
	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	require.Equal(t, chatRestartWait, h.rec(chatID).state)

	h.m.apply(h.ctx, managerEvent{kind: eventShutdown})
	require.True(t, h.m.stopped)

	// The timer event arrives after the cutoff: rejected.
	h.fireRestart(chatID)
	assert.Len(t, h.spawns, 1, "no spawn after the shutdown cutoff")
}

// P5: exit delivery is reliable under a burst beyond the event
// buffer - every applied clean exit evicts its record; nothing stays
// phantom-running.
func TestLifecycle_ExitDelivery_ReliableUnderBurst(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	const numChats = 12
	const keeperChat = int64(-9300019999)
	m := newLifecycleManager()
	m.events = make(chan managerEvent, 4) // deliberately smaller than the burst

	pool := &fakeQPool{chats: make(map[int64]*queuepool.ChatQueue)}
	var mu sync.Mutex
	handles := make([]*actorHandle, 0, numChats+1)
	for i := range numChats {
		pool.chats[int64(-9300010000+i)] = eligibleQueue(int64(-9300010000 + i))
	}
	// The keeper chat never reports an exit: it stays running so shutdown's
	// join has an actor to cancel, which is the test's observable signal.
	pool.chats[keeperChat] = eligibleQueue(keeperChat)
	m.qPool = pool
	m.spawnActor = func(_ context.Context, chatID int64, generation uint64) *actorHandle {
		done := make(chan struct{})
		h := &actorHandle{
			id: dedicatedID(chatID), generation: generation, done: done,
			cancel: func() { close(done) },
		}
		mu.Lock()
		handles = append(handles, h)
		mu.Unlock()
		return h
	}

	runDone := make(chan struct{})
	go func() {
		defer close(runDone)
		m.run(ctx)
	}()

	// Admit every chat through one discovery event.
	m.postEvent(ctx, managerEvent{kind: eventDiscoveryTick})
	deadline := time.After(5 * time.Second)
	for {
		mu.Lock()
		n := len(handles)
		mu.Unlock()
		if n == numChats+1 {
			break
		}
		select {
		case <-deadline:
			t.Fatalf("expected %d admissions, saw %d", numChats+1, n)
		case <-time.After(5 * time.Millisecond):
		}
	}

	// Burst: more concurrent clean-exit reports than the buffer holds, each
	// carrying its actor's real generation.
	mu.Lock()
	byChat := make(map[int64]*actorHandle, len(handles))
	var keeper *actorHandle
	for _, h := range handles {
		if h.id.chat == keeperChat {
			keeper = h
			continue
		}
		byChat[h.id.chat] = h
	}
	mu.Unlock()
	require.Len(t, byChat, numChats)
	require.NotNil(t, keeper)

	var wg sync.WaitGroup
	for chatID, h := range byChat {
		wg.Add(1)
		go func(chatID int64, gen uint64) {
			defer wg.Done()
			m.reportExit(ctx, dedicatedID(chatID), gen, nil)
		}(chatID, h.generation)
	}
	wg.Wait()

	// FIFO guarantee: a shutdown event posted after the burst applies after
	// every exit. Its application cancels the actor handles, so the first
	// handle's done channel closing is the deterministic signal that all
	// earlier exits were applied.
	m.postEvent(ctx, managerEvent{kind: eventShutdown})
	select {
	case <-keeper.done:
	case <-time.After(5 * time.Second):
		t.Fatal("shutdown event was never applied")
	}

	cancel()
	<-runDone

	// Every burst chat's clean exit was applied (record evicted); only the
	// keeper's record remains, and no actor handle leaks.
	assert.Len(t, m.records, 1)
	assert.Contains(t, m.records, dedicatedID(keeperChat))
	assert.Empty(t, m.actors)
}

// P6 (spec step 3): clean retirement evicts the whole record, failure
// history included.
func TestLifecycle_CleanRetirement_EvictsFailureHistory(t *testing.T) {
	const chatID = int64(-9300000005)
	h := newLifecycleHarness(t, chatID)

	h.tick()
	h.failCycle(chatID)
	require.Len(t, h.rec(chatID).failures, 1)

	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, nil) // clean retirement
	assert.NotContains(t, h.m.records, dedicatedID(chatID), "the whole record is evicted")

	// Re-admission starts from scratch: the next failure is count 1.
	h.tick()
	require.Contains(t, h.m.records, dedicatedID(chatID))
	rec = h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	require.Len(t, h.rec(chatID).failures, 1,
		"failure history must not survive a clean retirement")
}

// P7 (spec step 7): an exit report from a replaced generation is ignored.
func TestLifecycle_StaleGenerationExit_Ignored(t *testing.T) {
	const chatID = int64(-9300000006)
	h := newLifecycleHarness(t, chatID)

	h.tick()
	rec := h.rec(chatID)
	staleGen := rec.generation
	h.failCycle(chatID) // replaces the actor with a new generation

	require.Equal(t, chatRunning, h.rec(chatID).state)
	h.exit(chatID, staleGen, errActorFailed)

	assert.Equal(t, chatRunning, h.rec(chatID).state,
		"a stale-generation exit must not mutate the successor's state")
	assert.Len(t, h.spawns, 2, "a stale exit triggers no spawn")
}

// P8 (structural): pkg/logging has no capture hook, so the mechanism is a
// source-level pin - every lifecycle transition routes through the single
// chained-field logging site, and that site is the only direct emit in the
// file.
func TestLifecycle_Transitions_RouteThroughSingleLogSite(t *testing.T) {
	raw, err := os.ReadFile("lifecycle.go")
	require.NoError(t, err)
	src := string(raw)

	transitionCalls := strings.Count(src, "m.logTransition(")
	assert.GreaterOrEqual(t, transitionCalls, 8,
		"every transition branch must log through logTransition")

	// The helper itself is the only direct Info call: admission, restart,
	// suspend, retirement, shutdown, and stale-event logs all share it.
	assert.Equal(t, 1, strings.Count(src, ".Info("))

	// The log fields carry the state names the logs promise.
	for _, want := range []string{"absent", "running", "restart-wait", "suspended"} {
		assert.Contains(t, src, want)
	}
}

// Stale restart timer after same-chat readmission: the identity carried by
// an old actor's timer (generation + token from before a clean retirement
// and re-admission) must be rejected even though the record's state is
// restart-wait - only the CURRENT identity may respawn.
func TestLifecycle_StaleRestartTimer_AfterReadmission_Ignored(t *testing.T) {
	const chatID = int64(-9300000007)
	h := newLifecycleHarness(t, chatID)

	h.tick()
	staleGen := h.rec(chatID).generation
	h.exit(chatID, staleGen, errActorFailed)
	staleToken := h.rec(chatID).timerToken
	h.fireRestart(chatID)

	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, nil) // clean retirement: record evicted
	require.NotContains(t, h.m.records, dedicatedID(chatID))

	h.tick() // re-admission with a fresh generation
	require.Contains(t, h.m.records, dedicatedID(chatID))
	rec = h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed)
	require.Equal(t, chatRestartWait, rec.state)
	spawnsBefore := len(h.spawns)

	h.m.apply(h.ctx, managerEvent{
		kind: eventRestartTimer, id: dedicatedID(chatID),
		generation: staleGen, timerToken: staleToken,
	})

	assert.Len(t, h.spawns, spawnsBefore, "a stale timer must not spawn")
	assert.Equal(t, chatRestartWait, rec.state, "state is unchanged")
	assert.Equal(t, rec.generation, h.rec(chatID).generation,
		"the record's identity is unchanged")
	assert.Equal(t, rec.timerToken, h.rec(chatID).timerToken)
}

// Stale cooldown timer after re-suspension: the same identity guard protects
// the suspended state - an earlier suspension's cooldown timer may not
// consume the current one's attempt.
func TestLifecycle_StaleCooldownTimer_AfterResuspension_Ignored(t *testing.T) {
	const chatID = int64(-9300000008)
	h := newLifecycleHarness(t, chatID)

	h.tick()
	for range 4 {
		h.failCycle(chatID)
	}
	rec := h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed) // cap reached: suspended
	require.Equal(t, chatSuspended, h.rec(chatID).state)
	staleGen := h.rec(chatID).generation
	staleToken := h.rec(chatID).timerToken

	h.fireCooldown(chatID) // probation attempt
	rec = h.rec(chatID)
	h.exit(chatID, rec.generation, errActorFailed) // re-suspended, new token
	require.Equal(t, chatSuspended, h.rec(chatID).state)
	liveToken := h.rec(chatID).timerToken
	spawnsBefore := len(h.spawns)

	h.m.apply(h.ctx, managerEvent{
		kind: eventCooldownTimer, id: dedicatedID(chatID),
		generation: staleGen, timerToken: staleToken,
	})

	assert.Len(t, h.spawns, spawnsBefore, "a stale cooldown timer must not spawn")
	assert.Equal(t, chatSuspended, h.rec(chatID).state)
	assert.Equal(t, liveToken, h.rec(chatID).timerToken,
		"the live cooldown identity is unchanged")
}
