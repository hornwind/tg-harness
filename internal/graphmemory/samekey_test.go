package graphmemory

// The concurrent same-key reproducer: one entity name written by several
// callers at once must end as one stored entity. The candidate read and the
// entity batch save are separate store round trips, so without a critical
// section around them every writer observes absence and every writer
// creates.
//
// The candidate read is gated instead of the save: each writer's last
// pre-save snapshot is held until every writer has taken that snapshot, so
// the scenario cannot race the scheduler into a save that lands before a
// straggler's read. Gating the read is also what keeps the scenario
// deadlock-free once the fix serializes writers, because the pre-save reads
// happen outside the guard; the identity re-read inside the critical
// section passes through ungated.

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const (
	sameKeySourceName = "same key source"
	sameKeyTargetName = "same key target"
	sameKeyFact       = "the same key source holds the same key target"

	// sameKeyTimeout bounds every gate the scenario installs, so a write
	// path that stops matching the scenario fails with a message instead of
	// hanging the test.
	sameKeyTimeout = 10 * time.Second

	// lastPreSaveRead is the read index of a writer's final candidate
	// snapshot before the entity save: one read per resolved endpoint.
	// Later reads are the identity re-read inside the critical section and
	// must not join the gate.
	lastPreSaveRead = 2

	// sameKeySaveWindow is how long the entity save double holds the write
	// after the identity check. It widens the check-then-save gap so a
	// writer that skips the guard exposes its duplicate instead of racing
	// the scheduler; with the guard held it only lengthens the serialized
	// run.
	sameKeySaveWindow = 25 * time.Millisecond
)

// writerIdentityKey carries a writer's identity through the operation, the
// only per-call channel the pipeline preserves. The store-backed seam uses
// it to gate exactly one read per writer.
type writerIdentityKey struct{}

func contextWithWriter(ctx context.Context, writer int) context.Context {
	return context.WithValue(ctx, writerIdentityKey{}, writer)
}

func writerFromContext(ctx context.Context) (int, bool) {
	writer, ok := ctx.Value(writerIdentityKey{}).(int)
	return writer, ok
}

// storeBackedQueries serves the pipeline's candidate lookup from the
// recorder's in-memory graph, so a save already made by another writer is
// visible to a later read. The embedded fake supplies every other
// pipelineQueries method; only the name lookup changes.
type storeBackedQueries struct {
	*fakeQueries
	store   *recordingStores
	group   string
	barrier *readBarrier // nil disables the read gate
	mu      sync.Mutex
	reads   map[int]int // writer -> candidate reads seen
}

func (q *storeBackedQueries) NodesByNames(ctx context.Context, names []string) ([]models.EntityNode, error) {
	wanted := make(map[string]struct{}, len(names))
	for _, name := range names {
		wanted[normalizeNameExact(name)] = struct{}{}
	}
	q.store.mu.Lock()
	var out []models.EntityNode
	for _, node := range q.store.entities {
		if node.GroupID != q.group {
			continue
		}
		if _, ok := wanted[normalizeNameExact(node.Name)]; ok {
			out = append(out, node)
		}
	}
	q.store.mu.Unlock()
	// Candidate order must not depend on map iteration.
	slices.SortFunc(out, func(a, b models.EntityNode) int { return strings.Compare(a.UUID, b.UUID) })
	if err := q.holdSnapshot(ctx); err != nil {
		return nil, err
	}
	return out, nil
}

// holdSnapshot blocks a writer's last pre-save read until every writer has
// taken that snapshot, so no save can land before all of them.
func (q *storeBackedQueries) holdSnapshot(ctx context.Context) error {
	if q.barrier == nil {
		return nil
	}
	writer, ok := writerFromContext(ctx)
	if !ok {
		return nil
	}
	q.mu.Lock()
	q.reads[writer]++
	read := q.reads[writer]
	q.mu.Unlock()
	if read != lastPreSaveRead {
		return nil
	}
	return q.barrier.arriveAndWait(ctx, writer)
}

// readBarrier releases every gated writer only after all of them arrived.
type readBarrier struct {
	want int
	mu   sync.Mutex
	seen map[int]struct{}
	all  chan struct{}
}

func newReadBarrier(want int) *readBarrier {
	return &readBarrier{want: want, seen: make(map[int]struct{}), all: make(chan struct{})}
}

func (b *readBarrier) arriveAndWait(ctx context.Context, writer int) error {
	b.mu.Lock()
	b.seen[writer] = struct{}{}
	reached := len(b.seen) == b.want
	b.mu.Unlock()
	if reached {
		close(b.all)
	}
	timer := time.NewTimer(sameKeyTimeout)
	defer timer.Stop()
	select {
	case <-b.all:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		b.mu.Lock()
		seen := len(b.seen)
		b.mu.Unlock()
		return fmt.Errorf(
			"the candidate read waited %s for %d writers to take their last pre-save snapshot and saw %d",
			sameKeyTimeout, b.want, seen)
	}
}

// armed reports whether every expected writer was gated. A scenario whose
// write path stopped issuing the gated read would otherwise pass without
// exercising the window at all.
func (b *readBarrier) armed() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.seen) == b.want
}

// blockingEntityStore holds the entity batch save of one group and reports
// when it was entered, so a scenario can prove another group's write is not
// serialized behind it.
type blockingEntityStore struct {
	storeEntities
	entered chan<- struct{}
	release <-chan struct{}
}

func (s blockingEntityStore) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	select {
	case s.entered <- struct{}{}:
	default:
	}
	select {
	case <-s.release:
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(sameKeyTimeout):
		return fmt.Errorf("the held entity save waited %s for its release", sameKeyTimeout)
	}
	return s.storeEntities.SaveBatch(ctx, nodes)
}

// installStoreBackedCandidates replaces the candidate lookup of every scope
// bundle, leaving every other fake in place.
func installStoreBackedCandidates(env *scriptedEnv, barrier *readBarrier) {
	env.wrapOpsGrouped(func(groupID *string, bundle scopedStorage) scopedStorage {
		bundle.queries = &storeBackedQueries{
			fakeQueries: env.queries,
			store:       env.store,
			group:       resolveGroupScopeValue(groupID).GroupID,
			barrier:     barrier,
			reads:       make(map[int]int),
		}
		return bundle
	})
}

// delayedEntityStore holds each entity batch save for the configured window
// before delegating, modelling a save whose round trip outlives the
// scheduler's interleaving of another writer's identity check.
type delayedEntityStore struct {
	storeEntities
	window time.Duration
}

func (s delayedEntityStore) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	timer := time.NewTimer(s.window)
	defer timer.Stop()
	select {
	case <-timer.C:
	case <-ctx.Done():
		return ctx.Err()
	}
	return s.storeEntities.SaveBatch(ctx, nodes)
}

// installDelayedEntitySave widens the check-then-save window of every scope.
func installDelayedEntitySave(env *scriptedEnv, window time.Duration) {
	env.wrapOpsGrouped(func(_ *string, bundle scopedStorage) scopedStorage {
		bundle.entities = delayedEntityStore{storeEntities: bundle.entities, window: window}
		return bundle
	})
}

// installGroupSaveGate holds the entity batch save of one group.
func installGroupSaveGate(env *scriptedEnv, group string, entered chan<- struct{}, release <-chan struct{}) {
	env.wrapOpsGrouped(func(groupID *string, bundle scopedStorage) scopedStorage {
		if resolveGroupScopeValue(groupID).GroupID == group {
			bundle.entities = blockingEntityStore{storeEntities: bundle.entities, entered: entered, release: release}
		}
		return bundle
	})
}

// countEntitiesNamed counts the stored entities of one group whose
// normalized name matches.
func (r *recordingStores) countEntitiesNamed(group, name string) int {
	key := normalizeNameExact(name)
	r.mu.Lock()
	defer r.mu.Unlock()
	count := 0
	for _, node := range r.entities {
		if node.GroupID == group && normalizeNameExact(node.Name) == key {
			count++
		}
	}
	return count
}

// TestConcurrentSameKeyTripletStoresOneEntity proves the resolve-and-save
// window is one critical section: six writers released together, each
// having taken its last candidate snapshot before any save landed, still
// leave exactly one stored entity per name.
func TestConcurrentSameKeyTripletStoresOneEntity(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	const writers = 6
	barrier := newReadBarrier(writers)
	installStoreBackedCandidates(env, barrier)
	installDelayedEntitySave(env, sameKeySaveWindow)

	group := testGroupID
	start := make(chan struct{})
	errs := make([]error, writers)

	var wg sync.WaitGroup
	for i := range writers {
		wg.Go(func() {
			<-start
			ctx := contextWithWriter(t.Context(), i)
			_, errs[i] = env.g.AddTripletScoped(ctx, ScopedTripletInput{
				GroupID:    group,
				SourceName: sameKeySourceName,
				TargetName: sameKeyTargetName,
				EdgeName:   "SAME_KEY",
				Fact:       sameKeyFact,
			})
		})
	}
	close(start)
	wg.Wait()

	for i, err := range errs {
		if err != nil {
			t.Fatalf("concurrent writer %d failed: %v", i, err)
		}
	}
	if !barrier.armed() {
		t.Fatalf("the scenario gated fewer than %d writers at their last pre-save snapshot; the write path no longer issues the read this scenario gates on", writers)
	}
	if got := env.store.countEntitiesNamed(group, sameKeySourceName); got != 1 {
		t.Fatalf("concurrent same-key writes left %d copies of the source entity, want exactly 1", got)
	}
	if got := env.store.countEntitiesNamed(group, sameKeyTargetName); got != 1 {
		t.Fatalf("concurrent same-key writes left %d copies of the target entity, want exactly 1", got)
	}
}

// TestSameKeyDifferentGroupsDoNotSerialize is the guard-key pin: while one
// group's entity save is held, the same names in another group must still
// complete. A guard keyed by name alone would block the second group behind
// the first.
func TestSameKeyDifferentGroupsDoNotSerialize(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	const (
		alphaGroup   = "samekey-alpha"
		betaGroup    = "samekey-beta"
		sharedName   = "shared name"
		sharedTarget = "shared target"
	)
	installStoreBackedCandidates(env, nil)

	alphaEntered := make(chan struct{}, 1)
	alphaRelease := make(chan struct{})
	installGroupSaveGate(env, alphaGroup, alphaEntered, alphaRelease)

	alphaDone := make(chan error, 1)
	go func() {
		_, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID:    alphaGroup,
			SourceName: sharedName,
			TargetName: sharedTarget,
			EdgeName:   "SHARED",
			Fact:       "the shared name holds the shared target",
		})
		alphaDone <- err
	}()

	select {
	case <-alphaEntered:
	case err := <-alphaDone:
		t.Fatalf("the alpha writer finished before its entity save could be held: %v", err)
	case <-time.After(sameKeyTimeout):
		t.Fatal("the alpha writer never reached its entity save")
	}
	release := sync.OnceFunc(func() { close(alphaRelease) })
	defer release()

	betaDone := make(chan error, 1)
	go func() {
		_, err := env.g.AddTripletScoped(t.Context(), ScopedTripletInput{
			GroupID:    betaGroup,
			SourceName: sharedName,
			TargetName: sharedTarget,
			EdgeName:   "SHARED",
			Fact:       "the shared name holds the shared target",
		})
		betaDone <- err
	}()

	select {
	case err := <-betaDone:
		if err != nil {
			t.Fatalf("the beta writer failed while the alpha group held its entity save: %v", err)
		}
	case <-time.After(sameKeyTimeout):
		t.Fatal("the beta group's write of the same names did not complete while the alpha group held its entity save: the identity guard keys the names without their group")
	}

	release()
	if err := <-alphaDone; err != nil {
		t.Fatalf("the alpha writer failed after its entity save was released: %v", err)
	}
	for _, group := range []string{alphaGroup, betaGroup} {
		if got := env.store.countEntitiesNamed(group, sharedName); got != 1 {
			t.Fatalf("group %q holds %d copies of the shared name, want exactly 1", group, got)
		}
		if got := env.store.countEntitiesNamed(group, sharedTarget); got != 1 {
			t.Fatalf("group %q holds %d copies of the shared target, want exactly 1", group, got)
		}
	}
}
