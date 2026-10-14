package worker

import (
	"context"
	"errors"
	"strconv"
	"time"

	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
)

// Restart and suspend policy constants. The window, cap, and backoff ladder
// are the long-standing values; the suspend cooldown is constant here and
// becomes configurable later.
const (
	maxRestarts       = 5
	restartWindow     = 1 * time.Minute
	initialBackoff    = 200 * time.Millisecond
	maxBackoff        = 5 * time.Second
	discoveryInterval = 2 * time.Second
)

type chatState int

const (
	chatAbsent chatState = iota
	chatRunning
	chatRestartWait
	chatSuspended
)

func (s chatState) String() string {
	switch s {
	case chatAbsent:
		return "absent"
	case chatRunning:
		return "running"
	case chatRestartWait:
		return "restart-wait"
	case chatSuspended:
		return "suspended"
	}
	return "unknown"
}

// chatRecord is the per-chat lifecycle state. Only the manager goroutine
// reads or writes it - no locks.
type chatRecord struct {
	state      chatState
	generation uint64
	failures   []time.Time
	probation  bool
	timerToken uint64
}

// actorHandle tracks a live actor for shutdown joining.
type actorHandle struct {
	id         workerID
	generation uint64
	done       <-chan struct{}
	cancel     context.CancelFunc
}

type eventKind int

const (
	eventDiscoveryTick eventKind = iota
	eventActorExit
	eventRestartTimer
	eventCooldownTimer
	eventShutdown
	eventSuccessfulTurn
	// eventJobResult reports a generic job's outcome. It is telemetry and
	// future delivery only: it never mutates chat lifecycle state, replaces
	// a worker, or creates a chat queue.
	eventJobResult
)

// lifecycleManager is the single writer of per-chat lifecycle state. One
// event is fully applied before the next is received; the loop never sleeps
// (timers and exits post events instead).
type lifecycleManager struct {
	events         chan managerEvent
	records        map[workerID]*chatRecord
	nextGeneration uint64
	nextTimerToken uint64
	actors         map[workerID]*actorHandle
	stopped        bool
	// suspendCooldown is how long a suspended chat waits between single
	// retry attempts; the supervisor injects the configured value.
	suspendCooldown time.Duration

	// respawnGeneric replaces one generic slot after its worker's actual
	// exit; nil (test managers) logs and ignores. It must never spawn a
	// dedicated actor or look up a chat queue.
	respawnGeneric func(id workerID)

	qPool interface {
		GetMap() map[int64]*queuepool.ChatQueue
	}
	spawnActor func(ctx context.Context, chatID int64, generation uint64) *actorHandle
	// spawnGuard brackets goroutine starts with the supervisor's lifecycle
	// gate; nil (test managers) admits unconditionally.
	spawnGuard func() (bool, func())
}

type managerEvent struct {
	kind       eventKind
	id         workerID
	generation uint64
	timerToken uint64
	err        error // actor exit reports: nil = clean; job results: the job's outcome
}

func newLifecycleManager() *lifecycleManager {
	return &lifecycleManager{
		events:  make(chan managerEvent, 64),
		records: make(map[workerID]*chatRecord),
		actors:  make(map[workerID]*actorHandle),
		// Generation and token counters start at one: zero stays reserved
		// as the no-identity value (generic-worker exit reports carry it).
		nextGeneration: 1,
		nextTimerToken: 1,
		// Default cooldown when no supervisor injects a configured value
		// (standalone manager use in tests).
		suspendCooldown: time.Minute,
	}
}

// logTransition is the single logging site for lifecycle transitions; every
// branch of the event loop routes through it with the identity fields. The
// identity's kind decides which member is logged.
func (m *lifecycleManager) logTransition(id workerID, gen uint64, from, to chatState, detail string, err error) {
	key, val := id.logFields()
	l := log.WithString("workerKind", map[bool]string{true: "generic", false: "dedicated"}[id.kind == workerGeneric]).
		WithInt64(key, val).
		WithAny("generation", gen).
		WithString("from", from.String()).
		WithString("to", to.String()).
		WithString("detail", detail)
	if err != nil {
		l = l.WithError(err)
	}
	l.Info("chat lifecycle transition")
}

// reportExit delivers the actor's single exit report. The send blocks until
// the manager receives it or the supervisor context dies; a dropped report
// would strand the chat in a phantom running state forever.
func (m *lifecycleManager) reportExit(ctx context.Context, id workerID, generation uint64, err error) {
	select {
	case m.events <- managerEvent{kind: eventActorExit, id: id, generation: generation, err: err}:
	case <-ctx.Done():
	}
}

// postSuccessTurn delivers the actor's successful-turn report through the
// same single-writer event stream as every other lifecycle event.
func (m *lifecycleManager) postSuccessTurn(ctx context.Context, chatID int64, generation uint64) {
	m.postEvent(ctx, managerEvent{kind: eventSuccessfulTurn, id: dedicatedID(chatID), generation: generation})
}

// postEvent delivers an event, aborting quietly once the supervisor context
// is dead (timer and discovery helpers quiesce this way on shutdown).
func (m *lifecycleManager) postEvent(ctx context.Context, ev managerEvent) {
	select {
	case m.events <- ev:
	case <-ctx.Done():
	}
}

// armTimer fires one event after d. The identity (chatID + generation +
// token) lets the manager ignore a timer whose record moved on while the
// timer was pending.
func (m *lifecycleManager) armTimer(ctx context.Context, kind eventKind, id workerID, generation uint64, d time.Duration) uint64 {
	token := m.nextTimerToken
	m.nextTimerToken++
	time.AfterFunc(d, func() {
		m.postEvent(ctx, managerEvent{
			kind: kind, id: id, generation: generation, timerToken: token,
		})
	})
	return token
}

// run is the event loop: apply one event at a time until the supervisor
// context dies, then tear down. The discovery ticker is a helper that only
// posts events - the manager stays the single writer.
func (m *lifecycleManager) run(ctx context.Context) {
	ticker := time.NewTicker(discoveryInterval)
	defer ticker.Stop()
	go func() {
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				m.postEvent(ctx, managerEvent{kind: eventDiscoveryTick})
			}
		}
	}()

	for {
		select {
		case <-ctx.Done():
			m.shutdown()
			return
		case ev := <-m.events:
			m.apply(ctx, ev)
		}
	}
}

func (m *lifecycleManager) apply(ctx context.Context, ev managerEvent) {
	switch ev.kind {
	case eventDiscoveryTick:
		m.handleDiscovery(ctx)
	case eventActorExit:
		m.handleExit(ctx, ev)
	case eventRestartTimer:
		m.handleRestartTimer(ctx, ev)
	case eventCooldownTimer:
		m.handleCooldownTimer(ctx, ev)
	case eventSuccessfulTurn:
		m.handleSuccessfulTurn(ev)
	case eventJobResult:
		m.handleJobResult(ev)
	case eventShutdown:
		m.shutdown()
	}
}

// handleDiscovery admits absent chats with pending work. A chat that is
// running, waiting out a backoff, or suspended is left alone - discovery
// never spawns over an existing lifecycle state, which is what prevents
// double spawns during a backoff window.
func (m *lifecycleManager) handleDiscovery(ctx context.Context) {
	if m.stopped {
		return
	}
	for chatID, q := range m.qPool.GetMap() {
		id := dedicatedID(chatID)
		rec, exists := m.records[id]
		if exists && rec.state != chatAbsent {
			continue
		}
		if !m.eligible(q, chatID) {
			continue
		}
		m.admit(ctx, id, chatAbsent, "discovery")
	}
}

// eligible reports whether a chat has work an actor should pick up: pending
// input, accumulated records awaiting a turn, or a pending acknowledgment
// intent to recover. An empty idle queue stays absent.
func (m *lifecycleManager) eligible(q *queuepool.ChatQueue, chatID int64) bool {
	if q == nil {
		return false
	}
	if !q.Inputs.IsEmpty() {
		return true
	}
	return m.storageEligible(chatID)
}

// storageEligible checks accumulation and ack-intent state read-only. A
// storage read error is observable and cannot be treated as empty:
// conservatively admit an actor so the data is recovered or retried instead
// of silently dropped.
func (m *lifecycleManager) storageEligible(chatID int64) bool {
	cfg := GetConsumerConfig()
	if cfg == nil || cfg.Repository == nil {
		return false
	}
	ctxBkt, err := cfg.Repository.GetCtxBucket(strconv.FormatInt(chatID, 10))
	if err != nil {
		return true
	}
	accumulated, err := ctxBkt.GetCurrentContext("accumulation")
	if err != nil {
		return true
	}
	if len(accumulated) > 0 {
		return true
	}
	raw, err := ctxBkt.Get(ctxbuild.KeyAccumulationAckIntent)
	if err != nil {
		return true
	}
	return len(raw) > 0
}

// admit spawns an actor for a chat and records it as running with a fresh,
// manager-lifetime unique generation.
func (m *lifecycleManager) admit(ctx context.Context, id workerID, from chatState, reason string) {
	if m.stopped {
		key, val := id.logFields()
		log.WithString("workerKind", map[bool]string{true: "generic", false: "dedicated"}[id.kind == workerGeneric]).
			WithInt64(key, val).
			WithString("reason", reason).
			Warn("chat admission rejected: lifecycle manager is stopped")
		return
	}
	if id.kind != workerDedicated {
		return
	}
	gen := m.nextGeneration
	m.nextGeneration++
	ok, release := m.reserveSpawn()
	if !ok {
		return
	}
	h := m.spawnActor(ctx, id.chat, gen)
	release()
	m.records[id] = &chatRecord{state: chatRunning, generation: gen}
	m.actors[id] = h
	m.logTransition(id, gen, from, chatRunning, reason, nil)
}

// spawnForRecord respawns an existing record's chat with a new generation,
// keeping whatever history the record carries.
func (m *lifecycleManager) spawnForRecord(ctx context.Context, id workerID, rec *chatRecord, from chatState, reason string) {
	gen := m.nextGeneration
	m.nextGeneration++
	ok, release := m.reserveSpawn()
	if !ok {
		return
	}
	h := m.spawnActor(ctx, id.chat, gen)
	release()
	rec.generation = gen
	rec.timerToken = 0
	rec.state = chatRunning
	m.actors[id] = h
	m.logTransition(id, gen, from, chatRunning, reason, nil)
}

// reserveSpawn applies the spawn guard if wired: the reservation holds the
// supervisor's lifecycle gate across the goroutine start only, never across
// the actor's lifetime.
func (m *lifecycleManager) reserveSpawn() (bool, func()) {
	if m.spawnGuard == nil {
		return true, func() {}
	}
	return m.spawnGuard()
}

// handleExit applies an actor exit report. Unknown IDs (generic workers
// until they carry typed identities) and stale generations are logged and
// ignored; every applied exit carries identity, so a replaced actor's exit
// cannot mutate its successor's state.
func (m *lifecycleManager) handleExit(ctx context.Context, ev managerEvent) {
	if ev.id.kind == workerGeneric {
		// A generic worker's actual exit replaces exactly that slot through
		// the generic path - never a dedicated spawn, never a queue lookup.
		// The manager stopping means shutdown owns the exit: no replacement.
		if m.respawnGeneric == nil {
			log.WithString("workerKind", "generic").
				WithInt64("slot", ev.id.slot).
				Debug("generic worker exit without respawn hook ignored")
			return
		}
		if m.stopped {
			log.WithString("workerKind", "generic").
				WithInt64("slot", ev.id.slot).
				Warn("generic worker exit at shutdown: no replacement")
			return
		}
		m.respawnGeneric(ev.id)
		return
	}

	rec, ok := m.records[ev.id]
	if !ok {
		key, val := ev.id.logFields()
		log.WithString("workerKind", "dedicated").
			WithInt64(key, val).
			WithAny("generation", ev.generation).
			Debug("exit report for chat without lifecycle record ignored")
		return
	}
	if rec.generation != ev.generation {
		key, val := ev.id.logFields()
		log.WithString("workerKind", "dedicated").
			WithInt64(key, val).
			WithAny("generation", ev.generation).
			WithString("expectedState", rec.state.String()).
			Debug("stale-generation exit report ignored")
		return
	}
	delete(m.actors, ev.id)

	if ev.err == nil {
		// Clean retirement: the whole record goes, failure history included,
		// so record growth is bounded by cycling chats.
		delete(m.records, ev.id)
		m.logTransition(ev.id, ev.generation, chatRunning, chatAbsent, "clean retirement", nil)
		return
	}

	if rec.probation {
		// A failure during a cooldown's single probation attempt suspends
		// again immediately: at most one retry per cooldown, ever.
		rec.probation = false
		rec.failures = nil
		rec.state = chatSuspended
		rec.timerToken = m.armTimer(ctx, eventCooldownTimer, ev.id, rec.generation, m.suspendCooldown)
		m.logTransition(ev.id, ev.generation, chatRunning, chatSuspended, "probation failure", ev.err)
		return
	}

	now := time.Now()
	rec.failures = append(rec.failures, now)
	rec.failures = pruneFailures(rec.failures, now)

	if len(rec.failures) >= maxRestarts {
		rec.state = chatSuspended
		rec.timerToken = m.armTimer(ctx, eventCooldownTimer, ev.id, rec.generation, m.suspendCooldown)
		m.logTransition(ev.id, ev.generation, chatRunning, chatSuspended, "failure cap reached", ev.err)
		return
	}

	rec.state = chatRestartWait
	rec.timerToken = m.armTimer(ctx, eventRestartTimer, ev.id, rec.generation, backoffFor(len(rec.failures)))
	m.logTransition(ev.id, ev.generation, chatRunning, chatRestartWait, "actor failure", ev.err)
}

// handleRestartTimer respawns a chat whose backoff elapsed. The identity
// guard (state + generation + token) makes a stale timer harmless.
func (m *lifecycleManager) handleRestartTimer(ctx context.Context, ev managerEvent) {
	if m.stopped {
		key, val := ev.id.logFields()
		log.WithString("workerKind", "dedicated").
			WithInt64(key, val).
			WithString("kind", "restart timer").
			Warn("timer event rejected: lifecycle manager is stopped")
		return
	}
	rec, ok := m.records[ev.id]
	if !ok || rec.state != chatRestartWait || rec.generation != ev.generation || rec.timerToken != ev.timerToken {
		key, val := ev.id.logFields()
		log.WithString("workerKind", "dedicated").
			WithInt64(key, val).
			WithAny("generation", ev.generation).
			WithString("expectedState", chatRestartWait.String()).
			Debug("stale restart timer ignored")
		return
	}
	m.spawnForRecord(ctx, ev.id, rec, chatRestartWait, "restart timer")
}

// handleCooldownTimer gives a suspended chat exactly one probation attempt:
// the ordinary failure history resets, the probation marker arms, one actor
// spawns. A renewed failure during probation suspends again without
// touching the ordinary accounting.
func (m *lifecycleManager) handleCooldownTimer(ctx context.Context, ev managerEvent) {
	if m.stopped {
		key, val := ev.id.logFields()
		log.WithString("workerKind", "dedicated").
			WithInt64(key, val).
			WithString("kind", "cooldown timer").
			Warn("timer event rejected: lifecycle manager is stopped")
		return
	}
	rec, ok := m.records[ev.id]
	if !ok || rec.state != chatSuspended || rec.generation != ev.generation || rec.timerToken != ev.timerToken {
		key, val := ev.id.logFields()
		log.WithString("workerKind", "dedicated").
			WithInt64(key, val).
			WithAny("generation", ev.generation).
			WithString("expectedState", chatSuspended.String()).
			Debug("stale cooldown timer ignored")
		return
	}
	rec.failures = nil
	rec.probation = true
	m.spawnForRecord(ctx, ev.id, rec, chatSuspended, "cooldown resume")
}

// handleJobResult logs a generic job's outcome. It is the only effect a
// job result is allowed to have: no chat record, no worker replacement, no
// queue creation - a job error is data, never a lifecycle event.
func (m *lifecycleManager) handleJobResult(ev managerEvent) {
	log.WithString("workerKind", "generic").
		WithInt64("slot", ev.id.slot).
		WithError(ev.err).
		Debug("generic job completed")
}

// handleSuccessfulTurn ends probation: only an explicit successful-turn
// event from the actor does this - a successful spawn proves nothing about
// the actor's processing. Ordinary restart accounting is restored.
func (m *lifecycleManager) handleSuccessfulTurn(ev managerEvent) {
	rec, ok := m.records[ev.id]
	if !ok || rec.generation != ev.generation || !rec.probation {
		key, val := ev.id.logFields()
		log.WithString("workerKind", "dedicated").
			WithInt64(key, val).
			WithAny("generation", ev.generation).
			Debug("successful-turn report without active probation ignored")
		return
	}
	rec.probation = false
	rec.failures = nil
	m.logTransition(ev.id, ev.generation, chatRunning, chatRunning, "probation ended by successful turn", nil)
}

// shutdown is the admission cutoff and join: no spawn after this point even
// with a queued timer event; every actor handle is canceled and joined.
func (m *lifecycleManager) shutdown() {
	if m.stopped {
		return
	}
	m.stopped = true
	for _, h := range m.actors {
		h.cancel()
	}
	for id, h := range m.actors {
		<-h.done
		delete(m.actors, id)
		m.logTransition(id, h.generation, chatRunning, chatAbsent, "shutdown join", nil)
	}
}

// pruneFailures keeps only timestamps inside the restart window.
func pruneFailures(failures []time.Time, now time.Time) []time.Time {
	kept := failures[:0]
	for _, ts := range failures {
		if now.Sub(ts) <= restartWindow {
			kept = append(kept, ts)
		}
	}
	return kept
}

// backoffFor returns the exponential backoff for the nth failure, capped.
func backoffFor(count int) time.Duration {
	d := initialBackoff * (1 << (count - 1))
	if d > maxBackoff {
		return maxBackoff
	}
	return d
}

// normalizeExitError classifies an actor's return: cancellation (including
// shutdown) is a clean exit, never a failure.
func normalizeExitError(err error) error {
	if err == nil || errors.Is(err, context.Canceled) {
		return nil
	}
	return err
}
