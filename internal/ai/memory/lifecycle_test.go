package memory

import (
	"context"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.etcd.io/bbolt"
)

// orderRecorder captures the close sequence as named events; index proves
// strict ordering between stages.
type orderRecorder struct {
	mu     sync.Mutex
	events []string
}

func (r *orderRecorder) record(event string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.events = append(r.events, event)
}

func (r *orderRecorder) index(event string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i, ev := range r.events {
		if ev == event {
			return i
		}
	}
	return -1
}

func (r *orderRecorder) has(event string) bool { return r.index(event) >= 0 }

// fakeDrainer is the scripted scheduler seam: StopScheduling is recorded;
// WaitIdle returns immediately unless the test gates it on idle, in which
// case it blocks until the idle channel closes (simulating a worker that
// has not yet finished its post-attempt journal write).
type fakeDrainer struct {
	rec  *orderRecorder
	mu   sync.Mutex
	idle chan struct{}
}

func (d *fakeDrainer) StopScheduling() { d.rec.record("stop-scheduling") }

func (d *fakeDrainer) WaitIdle() {
	d.mu.Lock()
	ch := d.idle
	d.mu.Unlock()
	if ch != nil {
		<-ch
		d.rec.record("scheduler-idle")
	}
}

func (d *fakeDrainer) blockIdle() {
	d.mu.Lock()
	d.idle = make(chan struct{})
	d.mu.Unlock()
}

func (d *fakeDrainer) unblockIdle() {
	// Close without clearing: a closed channel releases every waiter and
	// stays visible, so a bridge goroutine that reaches WaitIdle late
	// still observes the gate and records scheduler-idle in order.
	d.mu.Lock()
	ch := d.idle
	d.mu.Unlock()
	if ch != nil {
		close(ch)
	}
}

// fakeCloser records the owned-engine close and counts it.
type fakeCloser struct {
	rec    *orderRecorder
	mu     sync.Mutex
	closes int
}

func (c *fakeCloser) Close() error {
	c.mu.Lock()
	c.closes++
	c.mu.Unlock()
	c.rec.record("engine-closed")
	return nil
}

func (c *fakeCloser) closeCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.closes
}

// lifeEnv bundles a lifecycle over scripted fakes. All waits run on real
// time with short timeouts; there is no fake clock.
type lifeEnv struct {
	life          *serviceLifecycle
	gate          *mutationGate
	drain         *fakeDrainer
	closer        *fakeCloser
	rec           *orderRecorder
	jobsCancelled atomic.Bool
}

func newLifeEnv(t *testing.T, grace time.Duration) *lifeEnv {
	t.Helper()
	rec := &orderRecorder{}
	env := &lifeEnv{
		gate:   newMutationGate(newFakeBlocklist()),
		drain:  &fakeDrainer{rec: rec},
		closer: &fakeCloser{rec: rec},
		rec:    rec,
	}
	env.life = newServiceLifecycle(grace, env.gate, env.drain, func() { env.jobsCancelled.Store(true) }, env.closer, func() { rec.record("owner-released") })
	return env
}

// closeAsync runs Close on its own goroutine; tests that gate the drain
// need it.
func (e *lifeEnv) closeAsync() <-chan error {
	done := make(chan error, 1)
	go func() { done <- e.life.Close() }()
	return done
}

func TestLifecycleCloseRejectsNewCalls(t *testing.T) {
	env := newLifeEnv(t, 100*time.Millisecond)
	require.NoError(t, env.life.Close())

	err := env.life.BeginCall()
	require.Error(t, err, "admission must fail after close")
	assert.Contains(t, err.Error(), "memory service is shutting down")

	_, err = env.gate.Acquire(context.Background(), 1)
	require.Error(t, err, "the mutation gate must refuse new claims after close")
	assert.Contains(t, err.Error(), "shutting down")
}

func TestLifecycleCloseDrainsActiveCallers(t *testing.T) {
	env := newLifeEnv(t, 250*time.Millisecond)
	require.NoError(t, env.life.BeginCall())

	release := make(chan struct{})
	go func() {
		<-release
		env.rec.record("caller-done")
		env.life.EndCall()
	}()

	closed := env.closeAsync()
	time.Sleep(75 * time.Millisecond)
	assert.NoError(t, env.life.OpContext().Err(), "a caller finishing inside the grace window must not be canceled")
	assert.False(t, env.rec.has("engine-closed"), "the engine must not close while the caller is active")

	close(release)
	require.NoError(t, <-closed)
	assert.NoError(t, env.life.OpContext().Err(), "a drain inside the grace window must cancel nothing")
	assert.False(t, env.jobsCancelled.Load(), "job contexts must stay live while the grace window is open")
	assert.Less(t, env.rec.index("caller-done"), env.rec.index("engine-closed"))
	assert.Less(t, env.rec.index("engine-closed"), env.rec.index("owner-released"))
}

func TestLifecycleCloseGraceExpiryCancels(t *testing.T) {
	env := newLifeEnv(t, 100*time.Millisecond)
	require.NoError(t, env.life.BeginCall())

	exited := make(chan struct{})
	go func() {
		// A stuck caller that leaves only on operation-context
		// cancellation.
		<-env.life.OpContext().Done()
		env.rec.record("caller-canceled")
		env.life.EndCall()
		close(exited)
	}()

	closed := env.closeAsync()
	select {
	case <-exited:
	case <-time.After(3 * time.Second):
		t.Fatal("the grace expiry never canceled the stuck caller")
	}
	require.NoError(t, <-closed)
	assert.True(t, env.jobsCancelled.Load(), "grace expiry must fire the wired job-context cancellation")
	assert.Less(t, env.rec.index("caller-canceled"), env.rec.index("engine-closed"),
		"cancellation must be observed before the owned engine closes")
}

func TestLifecycleCloseWaitsForSchedulerQuiescence(t *testing.T) {
	env := newLifeEnv(t, 250*time.Millisecond)
	env.drain.blockIdle()

	closed := env.closeAsync()
	time.Sleep(75 * time.Millisecond)
	assert.False(t, env.rec.has("engine-closed"), "the engine must not close while a worker is still finishing")

	// The worker completes its post-attempt journal transition (the
	// persist point) and only then does the scheduler go idle.
	env.rec.record("persist-write")
	env.drain.unblockIdle()

	require.NoError(t, <-closed)
	assert.Less(t, env.rec.index("persist-write"), env.rec.index("scheduler-idle"))
	assert.Less(t, env.rec.index("persist-write"), env.rec.index("engine-closed"),
		"journal writes observed during drain must precede the engine close")
	assert.Less(t, env.rec.index("engine-closed"), env.rec.index("owner-released"))
}

func TestLifecycleClosePersistThenEngineCloseOrdering(t *testing.T) {
	env := newLifeEnv(t, 250*time.Millisecond)
	require.NoError(t, env.life.BeginCall())

	release := make(chan struct{})
	go func() {
		<-release
		env.rec.record("caller-done")
		env.life.EndCall()
	}()
	env.drain.blockIdle()

	closed := env.closeAsync()
	// Admissions are refused as soon as the close starts; the recorded
	// stop-scheduling stage proves the closed flag has flipped.
	require.Eventually(t, func() bool { return env.rec.has("stop-scheduling") }, 2*time.Second, 5*time.Millisecond)
	require.Error(t, env.life.BeginCall(), "admission must fail once the close has started")

	close(release)
	// The caller-done event comes from the caller goroutine; observe it
	// before recording the persist point so the sequence stays strict.
	require.Eventually(t, func() bool { return env.rec.has("caller-done") }, 2*time.Second, 5*time.Millisecond)
	env.rec.record("persist-write")
	env.drain.unblockIdle()

	require.NoError(t, <-closed)
	for _, pair := range [][2]string{
		{"stop-scheduling", "caller-done"},
		{"caller-done", "persist-write"},
		{"persist-write", "scheduler-idle"},
		{"scheduler-idle", "engine-closed"},
		{"engine-closed", "owner-released"},
	} {
		assert.Less(t, env.rec.index(pair[0]), env.rec.index(pair[1]),
			"%s must precede %s in the close sequence", pair[0], pair[1])
	}
}

func TestLifecycleBboltWritableAfterClose(t *testing.T) {
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "life.db"), "")
	require.NoError(t, err)
	chatOf := make(map[string]int64)
	eng := newFakeEngine(repo, chatOf)
	svc, err := NewService(eng, repo, testLimits(), fastCfg(2), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.NoError(t, err)
	require.NoError(t, svc.Start(context.Background()))
	require.NoError(t, svc.Close())

	// The service never closes the borrowed repository: a direct write
	// must still succeed after Close returned.
	err = repo.DB.Update(func(tx *bbolt.Tx) error {
		b, err := tx.CreateBucketIfNotExists([]byte("close-probe"))
		if err != nil {
			return err
		}
		return b.Put([]byte("writable"), []byte("yes"))
	})
	require.NoError(t, err, "the borrowed bbolt repository must remain writable after service close")
	repo.Close()
}

func TestLifecycleCloseIdempotent(t *testing.T) {
	env := newLifeEnv(t, 50*time.Millisecond)

	first := env.life.Close()
	second := env.life.Close()
	assert.NoError(t, first)
	assert.Equal(t, first, second, "a second close must return the first result")
	assert.Equal(t, 1, env.closer.closeCount(), "close stages must run exactly once")
	assert.Equal(t, 1, env.rec.index("engine-closed"), "the engine-closed stage must be recorded once")
}

// TestNewServiceReleasesOwnershipOnSubmitterFailure proves a failed
// construction does not leak the ownership claim: the same repository is
// immediately constructible again once invalid submitter limits fail the
// build.
func TestNewServiceReleasesOwnershipOnSubmitterFailure(t *testing.T) {
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "svc.db"), "")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	eng := newFakeEngine(repo, make(map[string]int64))

	_, err = NewService(eng, repo, bboltstor.JournalAdmissionLimits{}, fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.Error(t, err, "zero submitter limits must fail construction")

	svc, err := NewService(eng, repo, testLimits(), fastCfg(1), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.NoError(t, err, "the failed construction must have released the ownership claim")
	require.NoError(t, svc.Close())
}

func TestReadsBypassMutationGate(t *testing.T) {
	env := newLifeEnv(t, 250*time.Millisecond)
	const chat = int64(61)
	claim, err := env.gate.Acquire(context.Background(), chat)
	require.NoError(t, err)
	defer claim.Release()

	readDone := make(chan struct{})
	go func() {
		// An admitted read: BeginCall/EndCall admission only, never the
		// mutation gate.
		if err := env.life.BeginCall(); err != nil {
			t.Errorf("read admission failed: %v", err)
			return
		}
		defer env.life.EndCall()
		close(readDone)
	}()

	select {
	case <-readDone:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("an admitted read blocked behind a held mutation claim")
	}
}

// Close must reach cancellation at the configured drain grace even while
// the dispatcher is parked acquiring the single worker slot: never wait
// for the job timeout to free the slot.
func TestCloseGraceNotGatedOnDispatcherSlotWait(t *testing.T) {
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "grace-slot.db"), "")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	chatOf := make(map[string]int64)
	eng := newFakeEngine(repo, chatOf)
	cfg := fastCfg(1) // WorkerConcurrency 1, JobTimeout 2s
	const grace = 120 * time.Millisecond
	svc, err := NewService(eng, repo, testLimits(), cfg, ServiceOptions{Repo: repo, DrainGrace: grace, Target: testTargetIdentity()})
	require.NoError(t, err)

	chatA, chatB := int64(118), int64(119)
	release := make(chan struct{}) // never closed: only cancellation ends the held call
	putPendingRow(t, repo, chatA, "ep-held", 1, nil)
	putPendingRow(t, repo, chatB, "ep-queued", 1, nil)
	chatOf["ep-held"] = chatA
	chatOf["ep-queued"] = chatB
	eng.scripts["ep-held"] = &fakeScript{outcome: fakeBlockThenCancelled, release: release}
	// Direct enqueue + start: deterministic order, independent of the
	// startup scan's iteration.
	svc.sched.enqueue(chatA, "ep-held", 1, time.Time{})
	svc.sched.enqueue(chatB, "ep-queued", 1, time.Time{})
	svc.sched.start()

	require.Eventually(t, func() bool { return eng.entryCount() == 1 }, 5*time.Second, 5*time.Millisecond)
	require.Eventually(t, func() bool {
		svc.sched.mu.Lock()
		defer svc.sched.mu.Unlock()
		cs := svc.sched.chats[chatB]
		return cs != nil && cs.inFlight
	}, 5*time.Second, 5*time.Millisecond)

	closed := make(chan error, 1)
	start := time.Now()
	go func() { closed <- svc.Close() }()
	select {
	case err := <-closed:
		require.NoError(t, err)
		elapsed := time.Since(start)
		assert.GreaterOrEqual(t, elapsed, grace,
			"cancellation must not fire before the configured grace")
		assert.Less(t, elapsed, time.Second,
			"Close must reach cancellation at the drain grace, not the 2s job timeout")
	case <-time.After(3 * time.Second):
		t.Fatal("Close never completed: the grace stayed gated behind the dispatcher's slot wait")
	}

	calls := eng.snapshotCalls()
	require.Len(t, calls, 1, "only the held call ever reached the engine")
	assert.Equal(t, "context canceled", calls[0].CtxErrAtExit,
		"the held call ended by grace-expiry cancellation, not the job deadline")
	heldRow, err := repo.GetJournalRow(chatA, "ep-held")
	require.NoError(t, err)
	assert.Equal(t, bboltstor.JournalStatePending, heldRow.State)
	assert.Equal(t, 0, heldRow.AttemptCount, "the interrupted attempt is not counted")
	assert.True(t, markerFalse(heldRow))
	queuedRow, err := repo.GetJournalRow(chatB, "ep-queued")
	require.NoError(t, err)
	assert.Equal(t, bboltstor.JournalStatePending, queuedRow.State)
	assert.Equal(t, 0, queuedRow.AttemptCount)
	assert.False(t, svc.MutationsBlocked(chatB))
}
