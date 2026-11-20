package memory

import (
	"context"
	"errors"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// syncOpsMode selects one scripted behavior for a synchronous-operation
// seam of the fake engine.
type syncOpsMode int

const (
	// syncOpsSuccess returns the seam's success result.
	syncOpsSuccess syncOpsMode = iota
	// syncOpsPlain returns a kinded error without any semantic write: a
	// failure proven before dispatch.
	syncOpsPlain
	// syncOpsTyped returns the engine's unknown-outcome error: the first
	// semantic write was entered and completion is not established.
	syncOpsTyped
	// syncOpsBlockCrossed crosses the dispatch boundary, then waits for
	// release or the context: release succeeds, context cancellation
	// returns the typed unknown-outcome error (the boundary was crossed
	// before the wait started).
	syncOpsBlockCrossed
	// syncOpsBlockPlain waits for release or the context without crossing
	// the boundary: release succeeds, context cancellation returns a plain
	// cancellation error (nothing was dispatched).
	syncOpsBlockPlain
)

// syncOpsScript is one seam's script. release is never touched by the
// fake: the test closes it to let the call proceed, or leaves it open so
// only a context cancellation can end the call.
type syncOpsScript struct {
	mode    syncOpsMode
	release chan struct{}
}

// Call records, one per scripted seam.
type fakeScopedRemoveCall struct {
	GroupNil    bool
	Group       string
	EpisodeUUID string
}

type fakeScopedTripletCall struct {
	Input graphmemory.ScopedTripletInput
}

type fakeScopedReadCall struct {
	Group        string
	EpisodeUUIDs []string
}

type fakeScopedLookupCall struct {
	Group string
	UUIDs []string
}

// syncOpsFakeEngine scripts the three synchronous-operation seams plus the
// preflight lookup and the worker AddEpisode role. Per-group in-call
// counters with per-group and global peaks prove gate serialization and
// cross-chat parallelism; per-seam recorders prove admission and preflight
// ordering. Scripts and lookup tables are set before the calls launch and
// never mutated afterwards; only channel closes race with the engine. No
// LLM, no network, no dialed server.
type syncOpsFakeEngine struct {
	mu         sync.Mutex
	cur        map[string]int
	peak       map[string]int
	globalCur  int
	globalPeak int

	removes  []fakeScopedRemoveCall
	triplets []fakeScopedTripletCall
	reads    []fakeScopedReadCall
	lookups  []fakeScopedLookupCall
	adds     int

	removeScript  *syncOpsScript
	tripletScript *syncOpsScript
	readScript    *syncOpsScript
	lookupNodes   map[string]models.EntityNode
	lookupErr     error
	lookupBlock   chan struct{}
}

func newSyncOpsFakeEngine() *syncOpsFakeEngine {
	return &syncOpsFakeEngine{
		cur:         make(map[string]int),
		peak:        make(map[string]int),
		lookupNodes: make(map[string]models.EntityNode),
	}
}

var _ EnginePort = (*syncOpsFakeEngine)(nil)

func (f *syncOpsFakeEngine) enter(group string) {
	f.mu.Lock()
	f.cur[group]++
	f.peak[group] = max(f.peak[group], f.cur[group])
	f.globalCur++
	f.globalPeak = max(f.globalPeak, f.globalCur)
	f.mu.Unlock()
}

func (f *syncOpsFakeEngine) exit(group string) {
	f.mu.Lock()
	f.cur[group]--
	f.globalCur--
	f.mu.Unlock()
}

func (f *syncOpsFakeEngine) peakFor(group string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.peak[group]
}

func (f *syncOpsFakeEngine) globalPeakInCall() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.globalPeak
}

// inCall reports the current global in-call count; used with Eventually to
// observe overlap while blocked scripts hold calls open.
func (f *syncOpsFakeEngine) inCall() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.globalCur
}

func (f *syncOpsFakeEngine) removeCalls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.removes)
}

func (f *syncOpsFakeEngine) tripletCalls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.triplets)
}

func (f *syncOpsFakeEngine) readCalls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.reads)
}

func (f *syncOpsFakeEngine) lookupCalls() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.lookups)
}

func (f *syncOpsFakeEngine) addCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.adds
}

func (f *syncOpsFakeEngine) lookupSnapshot() []fakeScopedLookupCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.lookups)
}

// typedBoundaryFailure builds the engine's unknown-outcome error exactly as
// its dispatch boundary does after the first semantic write.
func typedBoundaryFailure(op, target, cause string) error {
	return &graphmemory.PartialOrUnknownError{
		Op:         op,
		TargetUUID: target,
		Err:        errors.New(cause),
	}
}

// scriptedRemovalSuccess carries nonzero counts so passthrough assertions
// can prove the service never drops or invents acknowledged counts.
func scriptedRemovalSuccess() graphmemory.ScopedEpisodeRemovalResult {
	return graphmemory.ScopedEpisodeRemovalResult{
		EpisodeDeleted:  1,
		FactsDeleted:    2,
		FactsUpdated:    3,
		EntitiesDeleted: 4,
		SummaryRefresh:  graphmemory.SummaryRefreshComplete,
	}
}

// scriptedTripletSuccess carries a whole outcome so passthrough assertions
// can prove the engine's typed result crosses verbatim.
func scriptedTripletSuccess() graphmemory.ScopedTripletResult {
	return graphmemory.ScopedTripletResult{
		Outcome:          graphmemory.OutcomeCompleted,
		ProposedEdgeUUID: "proposed-1",
		EdgeUUID:         "edge-1",
		SourceNodeUUID:   "ent-1",
		TargetNodeUUID:   "ent-2",
		NodesSaved:       2,
		EdgesSaved:       1,
	}
}

// scriptedEpisodeContents is the fixed read result; comparing against it
// proves the engine's EpisodeContents crosses the service verbatim.
func scriptedEpisodeContents() graphmemory.EpisodeContents {
	return graphmemory.EpisodeContents{
		Nodes: []models.EntityNode{
			{UUID: "ent-1", GroupID: "g", Name: "alpha"},
			{UUID: "ent-2", GroupID: "g", Name: "beta"},
		},
		Edges: []models.EntityEdge{
			{UUID: "edge-1", GroupID: "g", SourceNodeUUID: "ent-1", TargetNodeUUID: "ent-2", Name: "likes", Fact: "alpha likes beta"},
		},
	}
}

func (f *syncOpsFakeEngine) AddEpisode(ctx context.Context, req graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	group := ""
	if req.GroupID != nil {
		group = *req.GroupID
	}
	f.enter(group)
	defer f.exit(group)
	f.mu.Lock()
	f.adds++
	f.mu.Unlock()
	return &graphmemory.AddEpisodeResult{}, nil
}

func (f *syncOpsFakeEngine) Search(context.Context, search.SearchInput) (search.Results, error) {
	return search.Results{}, nil
}

func (f *syncOpsFakeEngine) RetrieveEpisodes(context.Context, graphmemory.EpisodeFilter) ([]models.EpisodicNode, error) {
	return nil, nil
}

func (f *syncOpsFakeEngine) DeleteEntityEdge(context.Context, *string, string) (graphmemory.DeleteEntityEdgeResult, error) {
	return graphmemory.DeleteEntityEdgeResult{}, nil
}

func (f *syncOpsFakeEngine) DeleteEntityNode(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
	return graphmemory.DeleteEntityNodeResult{}, nil
}

func (f *syncOpsFakeEngine) GetNodesByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error) {
	f.enter(groupID)
	defer f.exit(groupID)
	f.mu.Lock()
	f.lookups = append(f.lookups, fakeScopedLookupCall{Group: groupID, UUIDs: slices.Clone(uuids)})
	nodes := f.lookupNodes
	lookupErr := f.lookupErr
	block := f.lookupBlock
	f.mu.Unlock()
	if block != nil {
		select {
		case <-block:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	if lookupErr != nil {
		return nil, lookupErr
	}
	// The group-scoped Entity-only view: a UUID absent from the scripted
	// map simply does not resolve, exactly like a missing, wrong-kind, or
	// other-chat UUID in the real engine.
	out := make([]models.EntityNode, 0, len(uuids))
	for _, uuid := range uuids {
		if node, ok := nodes[uuid]; ok {
			out = append(out, node)
		}
	}
	return out, nil
}

func (f *syncOpsFakeEngine) GetEpisodeEntities(ctx context.Context, groupID string, episodeUUIDs []string) (graphmemory.EpisodeContents, error) {
	f.enter(groupID)
	defer f.exit(groupID)
	f.mu.Lock()
	f.reads = append(f.reads, fakeScopedReadCall{Group: groupID, EpisodeUUIDs: slices.Clone(episodeUUIDs)})
	script := f.readScript
	f.mu.Unlock()
	if script == nil || script.mode == syncOpsSuccess {
		return scriptedEpisodeContents(), nil
	}
	switch script.mode {
	case syncOpsPlain:
		return graphmemory.EpisodeContents{}, grapherr.QueryError("episode-entities", errors.New("scripted lookup failure"))
	case syncOpsBlockCrossed, syncOpsBlockPlain:
		select {
		case <-script.release:
			return scriptedEpisodeContents(), nil
		case <-ctx.Done():
			return graphmemory.EpisodeContents{}, ctx.Err()
		}
	case syncOpsTyped:
		return graphmemory.EpisodeContents{}, typedBoundaryFailure("episode-entities", "", "scripted failure after the boundary")
	}
	return scriptedEpisodeContents(), nil
}

func (f *syncOpsFakeEngine) DeleteEpisode(ctx context.Context, groupID *string, episodeUUID string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	group := ""
	if groupID != nil {
		group = *groupID
	}
	f.enter(group)
	defer f.exit(group)
	f.mu.Lock()
	f.removes = append(f.removes, fakeScopedRemoveCall{GroupNil: groupID == nil, Group: group, EpisodeUUID: episodeUUID})
	script := f.removeScript
	f.mu.Unlock()
	switch {
	case script == nil || script.mode == syncOpsSuccess:
		return scriptedRemovalSuccess(), nil
	case script.mode == syncOpsPlain:
		return graphmemory.ScopedEpisodeRemovalResult{}, grapherr.NewValidationError("delete-episode", "scripted predispatch failure")
	case script.mode == syncOpsTyped:
		return graphmemory.ScopedEpisodeRemovalResult{}, typedBoundaryFailure("delete-episode", episodeUUID, "scripted failure after the boundary")
	case script.mode == syncOpsBlockCrossed:
		select {
		case <-script.release:
			return scriptedRemovalSuccess(), nil
		case <-ctx.Done():
			return graphmemory.ScopedEpisodeRemovalResult{}, typedBoundaryFailure("delete-episode", episodeUUID, ctx.Err().Error())
		}
	case script.mode == syncOpsBlockPlain:
		select {
		case <-script.release:
			return scriptedRemovalSuccess(), nil
		case <-ctx.Done():
			return graphmemory.ScopedEpisodeRemovalResult{}, grapherr.NewCancelledError("delete-episode", ctx.Err())
		}
	}
	return scriptedRemovalSuccess(), nil
}

func (f *syncOpsFakeEngine) AddTriplet(ctx context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	f.enter(in.GroupID)
	defer f.exit(in.GroupID)
	f.mu.Lock()
	f.triplets = append(f.triplets, fakeScopedTripletCall{Input: in})
	script := f.tripletScript
	f.mu.Unlock()
	switch {
	case script == nil || script.mode == syncOpsSuccess:
		return scriptedTripletSuccess(), nil
	case script.mode == syncOpsPlain:
		return graphmemory.ScopedTripletResult{}, grapherr.NewValidationError("add-triplet", "scripted predispatch failure")
	case script.mode == syncOpsTyped:
		return graphmemory.ScopedTripletResult{}, typedBoundaryFailure("add-triplet", in.SourceNodeUUID, "scripted failure after the boundary")
	case script.mode == syncOpsBlockCrossed:
		select {
		case <-script.release:
			return scriptedTripletSuccess(), nil
		case <-ctx.Done():
			return graphmemory.ScopedTripletResult{}, typedBoundaryFailure("add-triplet", in.SourceNodeUUID, ctx.Err().Error())
		}
	case script.mode == syncOpsBlockPlain:
		select {
		case <-script.release:
			return scriptedTripletSuccess(), nil
		case <-ctx.Done():
			return graphmemory.ScopedTripletResult{}, grapherr.NewCancelledError("add-triplet", ctx.Err())
		}
	}
	return scriptedTripletSuccess(), nil
}

// syncOpsEnv bundles one temp bbolt repository, the scripted fake engine,
// and the service built over both with an injectable scheduler config and
// drain grace. The fake engine closer records the owned-engine close so
// shutdown ordering is observable. The scheduler is never started: the
// synchronous entry points and the gate are exercisable without dispatch.
type syncOpsEnv struct {
	repo   *bboltstor.Repository
	eng    *syncOpsFakeEngine
	svc    *Service
	closer *fakeCloser
	rec    *orderRecorder
}

func newSyncOpsEnv(t *testing.T, cfg SchedulerConfig, drainGrace time.Duration) *syncOpsEnv {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "syncops.db"), "")
	require.NoError(t, err)
	eng := newSyncOpsFakeEngine()
	rec := &orderRecorder{}
	closer := &fakeCloser{rec: rec}
	svc, err := NewService(eng, JournalStore(repo), testLimits(), cfg, ServiceOptions{Repo: repo, DrainGrace: drainGrace, EngineCloser: closer, Target: testTargetIdentity()})
	require.NoError(t, err)
	t.Cleanup(func() {
		require.NoError(t, svc.Close())
		repo.Close()
	})
	return &syncOpsEnv{repo: repo, eng: eng, svc: svc, closer: closer, rec: rec}
}

// requireNoSyncOpsJournalRows proves the chat holds no journal row: the
// synchronous operations write none for any outcome.
func requireNoSyncOpsJournalRows(t *testing.T, repo *bboltstor.Repository, chatID int64) {
	t.Helper()
	keys := make([]string, 0)
	require.NoError(t, repo.ForEachChatJournalRow(chatID, func(key string, _ []byte) error {
		keys = append(keys, key)
		return nil
	}))
	assert.Empty(t, keys, "the synchronous operations must not create or consume journal rows")
}

// TestServiceSyncOpsRefusedWhenClosing proves all three entry points refuse
// with zero engine work once Close has begun.
func TestServiceSyncOpsRefusedWhenClosing(t *testing.T) {
	env := newSyncOpsEnv(t, fastCfg(2), 100*time.Millisecond)
	require.NoError(t, env.svc.Close())

	_, err := env.svc.DeleteEpisode(t.Context(), 71, "44444444-4444-4444-4444-444444444444")
	require.Error(t, err, "a closing service must refuse the deletion")
	assert.Contains(t, err.Error(), "shutting down")
	assert.Contains(t, err.Error(), "before any deletion was attempted")
	assert.NotErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome)
	assert.Zero(t, env.eng.removeCalls())

	_, err = env.svc.AddTriplet(t.Context(), 72, TripletRequest{SourceNodeName: "a", EdgeName: "likes", Fact: "f", TargetNodeName: "b"})
	require.Error(t, err, "a closing service must refuse the triplet")
	assert.Contains(t, err.Error(), "shutting down")
	assert.Contains(t, err.Error(), "before any graph write was attempted")
	assert.NotErrorIs(t, err, ErrAddTripletUnknownOutcome)
	assert.Zero(t, env.eng.tripletCalls())
	assert.Zero(t, env.eng.lookupCalls(), "the refusal fires at admission, before the preflight lookup")

	_, err = env.svc.GetEpisodeEntities(t.Context(), 73, []string{"ep-1"})
	require.Error(t, err, "a closing service must refuse the read")
	assert.Contains(t, err.Error(), "shutting down")
	assert.Contains(t, err.Error(), "before any read was attempted")
	assert.Zero(t, env.eng.readCalls())
}

// TestServiceSyncOpsCancelAtGraceExpiry proves the drain-grace half of the
// dual-context derivation: an in-flight deletion blocked in the engine past
// its boundary is canceled when the grace expires (well before the job
// timeout), returns the unknown-outcome sentinel, and the owned engine
// closes strictly after the call returned.
func TestServiceSyncOpsCancelAtGraceExpiry(t *testing.T) {
	cfg := fastCfg(2)
	cfg.JobTimeout = 10 * time.Second
	env := newSyncOpsEnv(t, cfg, 100*time.Millisecond)
	const chat = int64(81)
	release := make(chan struct{}) // never closed: only grace-expiry cancellation ends the call
	env.eng.removeScript = &syncOpsScript{mode: syncOpsBlockCrossed, release: release}

	type callResult struct {
		res graphmemory.ScopedEpisodeRemovalResult
		err error
	}
	done := make(chan callResult, 1)
	go func() {
		res, err := env.svc.DeleteEpisode(context.Background(), chat, "55555555-5555-5555-5555-555555555555")
		env.rec.record("call-returned")
		done <- callResult{res: res, err: err}
	}()
	require.Eventually(t, func() bool { return env.eng.removeCalls() == 1 }, 2*time.Second, 5*time.Millisecond,
		"the deletion never reached the engine")

	closed := make(chan error, 1)
	go func() { closed <- env.svc.Close() }()
	select {
	case res := <-done:
		require.ErrorIs(t, res.err, ErrDeleteEpisodeUnknownOutcome,
			"grace-expiry cancellation of a boundary-crossed call must report the unknown outcome")
		assert.NotContains(t, res.err.Error(), "deleted 1", "an uncertain outcome never carries counts")
		assert.Equal(t, graphmemory.ScopedEpisodeRemovalResult{}, res.res)
	case <-time.After(3 * time.Second):
		t.Fatal("the grace expiry never canceled the stuck deletion")
	}
	require.NoError(t, <-closed)
	assert.Equal(t, 1, env.closer.closeCount(), "the owned engine must close exactly once")
	assert.Less(t, env.rec.index("call-returned"), env.rec.index("engine-closed"),
		"the engine closer must run strictly after the admitted call returned")
}

// TestServiceSyncOpsWaiterBecomingBlockedRefused drives the gate's
// post-acquisition recheck through the service entry point: a deletion
// already admitted and parked on the chat token is refused when the chat is
// quarantined before the token handoff, and the engine is never reached.
func TestServiceSyncOpsWaiterBecomingBlockedRefused(t *testing.T) {
	env := newSyncOpsEnv(t, fastCfg(2), 250*time.Millisecond)
	const chat = int64(91)
	ctx := t.Context()
	workerClaim, err := env.svc.gate.Acquire(ctx, chat)
	require.NoError(t, err)

	// Swap the gate's blocklist for the pausable wrapper so the waiter is
	// held inside its admission check until the quarantine lands.
	blocklist := &pauseableBlocklist{
		scheduler: env.svc.sched,
		checked:   make(chan struct{}),
		resume:    make(chan struct{}),
	}
	env.svc.gate.mu.Lock()
	env.svc.gate.blocked = blocklist
	env.svc.gate.mu.Unlock()
	blocklist.pause.Store(true)

	waiter := make(chan error, 1)
	go func() {
		_, err := env.svc.DeleteEpisode(ctx, chat, "66666666-6666-6666-6666-666666666666")
		waiter <- err
	}()
	select {
	case <-blocklist.checked:
	case <-time.After(2 * time.Second):
		workerClaim.Release()
		t.Fatal("the waiter never reached its admission check while the worker claim was held")
	}

	// The waiter's admission check read the chat as unblocked and is parked
	// inside it holding the gate mutex; quarantine the chat, then let the
	// waiter through and hand it the token.
	env.svc.sched.blockChat(chat)
	close(blocklist.resume)
	workerClaim.Release()

	select {
	case err := <-waiter:
		require.Error(t, err, "a waiter whose chat was quarantined while it waited must be refused")
		assert.Contains(t, err.Error(), "blocked by a needs-reconciliation or corrupt journal row")
		assert.Contains(t, err.Error(), "before any deletion was attempted")
		assert.NotErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome)
	case <-time.After(2 * time.Second):
		t.Fatal("the waiter never returned after the token handoff")
	}
	assert.Zero(t, env.eng.removeCalls(), "a refused waiter must never reach the engine")
	require.True(t, env.svc.MutationsBlocked(chat), "the chat stays blocked")
}

// TestServiceSyncOpsJobTimeoutBoundsCall proves the per-operation job
// timeout ends each seam on its own, with no caller deadline and no
// shutdown in progress: boundary-crossed mutations report their sentinels,
// the read returns the engine's deadline error.
func TestServiceSyncOpsJobTimeoutBoundsCall(t *testing.T) {
	cfg := fastCfg(2)
	cfg.JobTimeout = 80 * time.Millisecond
	env := newSyncOpsEnv(t, cfg, 250*time.Millisecond)
	const chat = int64(101)
	const uuid = "77777777-7777-7777-7777-777777777777"
	release := make(chan struct{}) // never closed: only the job timeout ends each call
	env.eng.removeScript = &syncOpsScript{mode: syncOpsBlockCrossed, release: release}
	env.eng.tripletScript = &syncOpsScript{mode: syncOpsBlockCrossed, release: release}
	env.eng.readScript = &syncOpsScript{mode: syncOpsBlockPlain, release: release}

	t.Run("delete reports the sentinel at the timeout", func(t *testing.T) {
		start := time.Now()
		_, err := env.svc.DeleteEpisode(t.Context(), chat, uuid)
		require.ErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome)
		assert.Less(t, time.Since(start), 2*time.Second,
			"the job timeout must bound the call even without a caller deadline or a shutdown")
	})
	t.Run("triplet reports the sentinel at the timeout", func(t *testing.T) {
		start := time.Now()
		_, err := env.svc.AddTriplet(t.Context(), chat, TripletRequest{SourceNodeName: "a", EdgeName: "likes", Fact: "f", TargetNodeName: "b"})
		require.ErrorIs(t, err, ErrAddTripletUnknownOutcome)
		assert.Less(t, time.Since(start), 2*time.Second)
	})
	t.Run("read returns the engine deadline error", func(t *testing.T) {
		start := time.Now()
		_, err := env.svc.GetEpisodeEntities(t.Context(), chat, []string{uuid})
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.NotErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome)
		assert.NotErrorIs(t, err, ErrAddTripletUnknownOutcome)
		assert.Less(t, time.Since(start), 2*time.Second)
	})
}
