package memory

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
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

// fakeDeleteCall records one DeleteEntityEdge invocation exactly as the
// engine observed it.
type fakeDeleteCall struct {
	GroupNil bool
	Group    string
	EdgeUUID string
}

// deleteEngineScript is one scripted DeleteEntityEdge behavior; group is
// the dereferenced groupID, empty when the pointer is nil.
type deleteEngineScript func(group, edgeUUID string) (graphmemory.DeleteEntityEdgeResult, error)

// deleteFakeEngine scripts the delete seam while AddEpisode optionally
// blocks; both entry paths share one per-group in-call counter so tests can
// prove the mutation gate serializes the worker and delete roles. No LLM,
// no network, no dialed server.
type deleteFakeEngine struct {
	mu       sync.Mutex
	cur      map[string]int
	peak     map[string]int
	deletes  []fakeDeleteCall
	adds     int
	script   deleteEngineScript
	addBlock chan struct{}
}

func newDeleteFakeEngine() *deleteFakeEngine {
	return &deleteFakeEngine{cur: make(map[string]int), peak: make(map[string]int)}
}

var _ EnginePort = (*deleteFakeEngine)(nil)

func (f *deleteFakeEngine) enter(group string) {
	f.mu.Lock()
	f.cur[group]++
	f.peak[group] = max(f.peak[group], f.cur[group])
	f.mu.Unlock()
}

func (f *deleteFakeEngine) exit(group string) {
	f.mu.Lock()
	f.cur[group]--
	f.mu.Unlock()
}

func (f *deleteFakeEngine) peakFor(group string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.peak[group]
}

func (f *deleteFakeEngine) addCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.adds
}

func (f *deleteFakeEngine) deleteSnapshot() []fakeDeleteCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]fakeDeleteCall, len(f.deletes))
	copy(out, f.deletes)
	return out
}

func (f *deleteFakeEngine) AddEpisode(ctx context.Context, req graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	group := ""
	if req.GroupID != nil {
		group = *req.GroupID
	}
	f.enter(group)
	defer f.exit(group)
	f.mu.Lock()
	f.adds++
	block := f.addBlock
	f.mu.Unlock()
	if block != nil {
		select {
		case <-block:
		case <-ctx.Done():
			return nil, grapherr.NewCancelledError("add-episode", ctx.Err())
		}
	}
	return &graphmemory.AddEpisodeResult{}, nil
}

func (f *deleteFakeEngine) DeleteEntityEdge(_ context.Context, groupID *string, edgeUUID string) (graphmemory.DeleteEntityEdgeResult, error) {
	group := ""
	if groupID != nil {
		group = *groupID
	}
	f.enter(group)
	defer f.exit(group)
	f.mu.Lock()
	f.deletes = append(f.deletes, fakeDeleteCall{GroupNil: groupID == nil, Group: group, EdgeUUID: edgeUUID})
	script := f.script
	f.mu.Unlock()
	if script == nil {
		return graphmemory.DeleteEntityEdgeResult{Deleted: 0}, nil
	}
	return script(group, edgeUUID)
}

func (f *deleteFakeEngine) Search(context.Context, search.SearchInput) (search.Results, error) {
	return search.Results{}, nil
}

func (f *deleteFakeEngine) RetrieveEpisodes(context.Context, graphmemory.EpisodeFilter) ([]models.EpisodicNode, error) {
	return nil, nil
}

func (f *deleteFakeEngine) GetNodesByUUIDs(context.Context, string, []string) ([]models.EntityNode, error) {
	return nil, nil
}

// The scoped-operation seams below are not scripted in this fake: it
// exists for gate serialization between AddEpisode and edge deletion,
// and the new mutation seams gain recording and enter/exit tracking only
// when a gate test needs them.
func (f *deleteFakeEngine) GetEpisodeEntities(context.Context, string, []string) (graphmemory.EpisodeContents, error) {
	return graphmemory.EpisodeContents{}, nil
}

// The SummaryRefresh field has no valid zero value, so the stub spells
// out the complete state instead of leaking the empty-string one.
func (f *deleteFakeEngine) DeleteEpisode(context.Context, *string, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	return graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete}, nil
}

func (f *deleteFakeEngine) AddTriplet(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	return graphmemory.ScopedTripletResult{}, nil
}

func (f *deleteFakeEngine) DeleteEntityNode(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
	return graphmemory.DeleteEntityNodeResult{}, nil
}

// deleteEnv bundles one temp bbolt repository, the scripted fake engine,
// and the service built over both. The scheduler is never started: the
// delete entry point and the gate are exercisable without dispatch.
type deleteEnv struct {
	repo *bboltstor.Repository
	eng  *deleteFakeEngine
	svc  *Service
}

func newDeleteEnv(t *testing.T) *deleteEnv {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "delete.db"), "")
	require.NoError(t, err)
	eng := newDeleteFakeEngine()
	svc, err := NewService(eng, JournalStore(repo), testLimits(), fastCfg(2), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.NoError(t, err)
	t.Cleanup(func() {
		require.NoError(t, svc.Close())
		repo.Close()
	})
	return &deleteEnv{repo: repo, eng: eng, svc: svc}
}

// workerRoleAddEpisode mirrors the worker wiring around one AddEpisode:
// acquire the shared per-chat gate, track the marker callback bracket, run
// the engine call, then release strictly last.
func workerRoleAddEpisode(ctx context.Context, svc *Service, chatID int64, group string) error {
	claim, err := svc.gate.Acquire(ctx, chatID)
	if err != nil {
		return err
	}
	done := claim.TrackCallback()
	_, err = svc.sched.engine.AddEpisode(ctx, graphmemory.AddEpisodeRequest{GroupID: &group})
	done()
	claim.Release()
	return err
}

// TestDeleteGateSerializesWithWorkerAddEpisode hammers one chat with the
// worker role and the delete entry point concurrently; the fake engine's
// shared in-call counter for the chat's group must never exceed one.
func TestDeleteGateSerializesWithWorkerAddEpisode(t *testing.T) {
	env := newDeleteEnv(t)
	const chat = int64(42)
	const group = "42"
	const iters = 30
	ctx := context.Background()

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for range iters {
			if err := workerRoleAddEpisode(ctx, env.svc, chat, group); err != nil {
				t.Errorf("worker-role AddEpisode failed: %v", err)
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		uuid := "11111111-1111-1111-1111-111111111111"
		for range iters {
			if _, err := env.svc.DeleteEntityEdge(ctx, chat, uuid); err != nil {
				t.Errorf("delete entry point failed: %v", err)
				return
			}
		}
	}()
	wg.Wait()

	assert.LessOrEqual(t, env.eng.peakFor(group), 1, "a worker AddEpisode and a delete overlapped on one chat")
	assert.Equal(t, iters, env.eng.addCount(), "worker-role iterations were lost")
	assert.Len(t, env.eng.deleteSnapshot(), iters, "delete iterations were lost")
}

// TestDeleteEntryPointRefusesBlockedChat drives the real service delete
// path with the scheduler's blocked registry reporting the chat blocked
// (the needs-reconciliation state): the gate refuses under its mutex, the
// refusal names the chat and the operator action, and the engine records
// zero delete calls while a second, unblocked chat still deletes normally.
func TestDeleteEntryPointRefusesBlockedChat(t *testing.T) {
	env := newDeleteEnv(t)
	const blocked = int64(51)
	const healthy = int64(52)
	env.svc.sched.blockChat(blocked)
	env.eng.script = func(group, _ string) (graphmemory.DeleteEntityEdgeResult, error) {
		if group == "52" {
			return graphmemory.DeleteEntityEdgeResult{Deleted: 1}, nil
		}
		return graphmemory.DeleteEntityEdgeResult{Deleted: 0}, nil
	}

	_, err := env.svc.DeleteEntityEdge(context.Background(), blocked, "22222222-2222-2222-2222-222222222222")
	require.Error(t, err, "a blocked chat must refuse the delete")
	assert.Contains(t, err.Error(), fmt.Sprintf("chat %d", blocked), "the refusal must name the chat")
	assert.Contains(t, err.Error(), "blocked by a needs-reconciliation or corrupt journal row")
	assert.Contains(t, err.Error(), "an operator reconciles the journal")
	assert.Contains(t, err.Error(), "before any deletion was attempted")
	assert.NotErrorIs(t, err, ErrDeleteUnknownOutcome, "a pre-gate refusal is definite, never unknown")

	deleted, err := env.svc.DeleteEntityEdge(context.Background(), healthy, "33333333-3333-3333-3333-333333333333")
	require.NoError(t, err)
	assert.Equal(t, 1, deleted)
	calls := env.eng.deleteSnapshot()
	require.Len(t, calls, 1, "the blocked chat must produce zero engine calls")
	assert.Equal(t, "52", calls[0].Group)
}

// TestDeleteEntryPointBlankUUIDRefused rejects a blank UUID before any
// admission or gate work.
func TestDeleteEntryPointBlankUUIDRefused(t *testing.T) {
	env := newDeleteEnv(t)
	_, err := env.svc.DeleteEntityEdge(context.Background(), 61, "   ")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "edge deletion")
	assert.Contains(t, err.Error(), "blank")
	assert.Empty(t, env.eng.deleteSnapshot(), "a blank UUID must never reach the engine")
}

// TestDeleteEntryPointRefusedWhenClosing closes the service first and
// proves the shutting-down refusal with zero engine calls.
func TestDeleteEntryPointRefusedWhenClosing(t *testing.T) {
	env := newDeleteEnv(t)
	require.NoError(t, env.svc.Close())

	_, err := env.svc.DeleteEntityEdge(context.Background(), 71, "44444444-4444-4444-4444-444444444444")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shutting down")
	assert.Contains(t, err.Error(), "before any deletion was attempted")
	assert.Empty(t, env.eng.deleteSnapshot(), "a closing service must never dispatch a delete")
}

// TestDeleteEntryPointOutcomeMapping pins the three-valued contract: a
// count only on definite outcomes, the sentinel only for an entered delete
// statement, plain classified errors only for pre-dispatch failures.
func TestDeleteEntryPointOutcomeMapping(t *testing.T) {
	tests := []struct {
		name        string
		script      deleteEngineScript
		wantDeleted int
		checkErr    func(*testing.T, error)
	}{
		{
			name: "edge deleted",
			script: func(string, string) (graphmemory.DeleteEntityEdgeResult, error) {
				return graphmemory.DeleteEntityEdgeResult{Deleted: 1}, nil
			},
			wantDeleted: 1,
		},
		{
			name: "miss returns zero without error",
			script: func(string, string) (graphmemory.DeleteEntityEdgeResult, error) {
				return graphmemory.DeleteEntityEdgeResult{Deleted: 0}, nil
			},
			wantDeleted: 0,
		},
		{
			name: "pre-dispatch validation failure stays plain",
			script: func(string, string) (graphmemory.DeleteEntityEdgeResult, error) {
				return graphmemory.DeleteEntityEdgeResult{}, grapherr.NewValidationError("delete-entity-edge", "scripted validation refusal")
			},
			checkErr: func(t *testing.T, err error) {
				require.Error(t, err)
				assert.NotErrorIs(t, err, ErrDeleteUnknownOutcome, "a proven no-dispatch failure must not claim an unknown outcome")
				ge, ok := errors.AsType[*grapherr.Error](err)
				require.True(t, ok, "the taxonomy must stay classifiable through the passthrough")
				assert.Equal(t, grapherr.KindValidation, ge.Kind)
			},
		},
		{
			name: "resolve-read query failure stays plain",
			script: func(string, string) (graphmemory.DeleteEntityEdgeResult, error) {
				return graphmemory.DeleteEntityEdgeResult{}, grapherr.QueryError("delete-entity-edge", errors.New("scripted resolve-read failure"))
			},
			checkErr: func(t *testing.T, err error) {
				require.Error(t, err)
				assert.NotErrorIs(t, err, ErrDeleteUnknownOutcome)
			},
		},
		{
			name: "entered delete statement maps to the sentinel",
			script: func(string, string) (graphmemory.DeleteEntityEdgeResult, error) {
				return graphmemory.DeleteEntityEdgeResult{}, &graphmemory.DeleteEntityEdgeError{
					Err: grapherr.NewTransportError("delete-entity-edge", errors.New("scripted transport failure after dispatch")),
				}
			},
			checkErr: func(t *testing.T, err error) {
				require.Error(t, err)
				assert.ErrorIs(t, err, ErrDeleteUnknownOutcome)
				assert.Contains(t, err.Error(), "scripted transport failure after dispatch", "the sanitized cause must ride along")
				assert.LessOrEqual(t, len(err.Error()), len(ErrDeleteUnknownOutcome.Error())+2+MaxLoggedErrorBytes,
					"the cause must be sanitized to the shared error-text cap")
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := newDeleteEnv(t)
			env.eng.script = tt.script
			deleted, err := env.svc.DeleteEntityEdge(context.Background(), 81, "55555555-5555-5555-5555-555555555555")
			if tt.checkErr == nil {
				require.NoError(t, err)
				assert.Equal(t, tt.wantDeleted, deleted)
				return
			}
			tt.checkErr(t, err)
			assert.Zero(t, deleted, "an error return must never carry a count")
		})
	}
}

// TestDeleteEntryPointDerivesCanonicalGroup proves the group is always the
// canonical base-10 chat ID, for negative chat IDs too, and is never nil.
func TestDeleteEntryPointDerivesCanonicalGroup(t *testing.T) {
	env := newDeleteEnv(t)
	for _, chatID := range []int64{42, -1001234567890} {
		_, err := env.svc.DeleteEntityEdge(context.Background(), chatID, "66666666-6666-6666-6666-666666666666")
		require.NoError(t, err)
	}
	calls := env.eng.deleteSnapshot()
	require.Len(t, calls, 2)
	assert.False(t, calls[0].GroupNil, "the group pointer must be non-nil")
	assert.Equal(t, "42", calls[0].Group)
	assert.False(t, calls[1].GroupNil)
	assert.Equal(t, "-1001234567890", calls[1].Group)
}

// TestDeleteEntryPointNoJournalRow proves the delete path writes no journal
// row for any outcome: after a success and an unknown-outcome delete, the
// chat's gmjournal bucket still holds only the seeded row.
func TestDeleteEntryPointNoJournalRow(t *testing.T) {
	env := newDeleteEnv(t)
	const chat = int64(91)
	seedUUID := "77777777-7777-7777-7777-777777777777"
	putPendingRow(t, env.repo, chat, seedUUID, 1, nil)

	env.eng.script = func(group, edgeUUID string) (graphmemory.DeleteEntityEdgeResult, error) {
		if edgeUUID == "88888888-8888-8888-8888-888888888888" {
			return graphmemory.DeleteEntityEdgeResult{Deleted: 1}, nil
		}
		return graphmemory.DeleteEntityEdgeResult{}, &graphmemory.DeleteEntityEdgeError{
			Err: grapherr.NewTransportError("delete-entity-edge", errors.New("scripted transport failure")),
		}
	}
	deleted, err := env.svc.DeleteEntityEdge(context.Background(), chat, "88888888-8888-8888-8888-888888888888")
	require.NoError(t, err)
	assert.Equal(t, 1, deleted)
	_, err = env.svc.DeleteEntityEdge(context.Background(), chat, "99999999-9999-9999-9999-999999999999")
	require.ErrorIs(t, err, ErrDeleteUnknownOutcome)

	keys := make([]string, 0, 1)
	require.NoError(t, env.repo.ForEachJournalRow(func(_ int64, key string, _ []byte) error {
		keys = append(keys, key)
		return nil
	}))
	assert.Equal(t, []string{seedUUID}, keys, "no delete outcome may create or consume a journal row")
}

// TestDeleteEntryPointReleasesGateAfterEngineReturn pins the release
// ordering: while the engine call is in flight the gate stays held, and the
// queued second acquisition proceeds only after the engine call returned.
func TestDeleteEntryPointReleasesGateAfterEngineReturn(t *testing.T) {
	env := newDeleteEnv(t)
	const chat = int64(101)
	ctx := context.Background()
	rec := &orderRecorder{}
	entered := make(chan struct{})
	unblock := make(chan struct{})
	env.eng.script = func(string, string) (graphmemory.DeleteEntityEdgeResult, error) {
		rec.record("engine-enter")
		close(entered)
		<-unblock
		rec.record("engine-exit")
		return graphmemory.DeleteEntityEdgeResult{Deleted: 1}, nil
	}

	type deleteResult struct {
		deleted int
		err     error
	}
	done := make(chan deleteResult, 1)
	go func() {
		deleted, err := env.svc.DeleteEntityEdge(ctx, chat, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
		done <- deleteResult{deleted: deleted, err: err}
	}()
	<-entered

	reacquired := make(chan struct{})
	go func() {
		claim, err := env.svc.gate.Acquire(ctx, chat)
		if err != nil {
			t.Errorf("second gate acquisition failed: %v", err)
			return
		}
		rec.record("gate-reacquired")
		claim.Release()
		close(reacquired)
	}()
	select {
	case <-reacquired:
		t.Fatal("the gate was released before the engine call returned")
	case <-time.After(100 * time.Millisecond):
	}

	close(unblock)
	select {
	case res := <-done:
		require.NoError(t, res.err)
		assert.Equal(t, 1, res.deleted)
	case <-time.After(2 * time.Second):
		t.Fatal("the delete entry point never returned after the engine call unblocked")
	}
	select {
	case <-reacquired:
	case <-time.After(2 * time.Second):
		t.Fatal("the second acquisition never proceeded after the release")
	}
	assert.Less(t, rec.index("engine-exit"), rec.index("gate-reacquired"),
		"the claim must be released strictly after the engine call returned")
}

// TestDeleteRemoteCompletionAfterRelease proves non-revocability honestly:
// the dispatched remote command completes only after the caller already
// holds the unknown-outcome error and the gate is free again, and the
// outcome never upgrades beyond that error.
func TestDeleteRemoteCompletionAfterRelease(t *testing.T) {
	env := newDeleteEnv(t)
	const chat = int64(111)
	ctx := context.Background()
	signal := make(chan struct{})
	remoteDone := make(chan struct{})
	env.eng.script = func(string, string) (graphmemory.DeleteEntityEdgeResult, error) {
		// The server commits the dispatched delete only when the test
		// signals, strictly after the client error and the gate release.
		go func() {
			<-signal
			close(remoteDone)
		}()
		return graphmemory.DeleteEntityEdgeResult{}, &graphmemory.DeleteEntityEdgeError{
			Err: grapherr.NewTransportError("delete-entity-edge", errors.New("scripted transport failure")),
		}
	}

	type deleteResult struct {
		deleted int
		err     error
	}
	done := make(chan deleteResult, 1)
	go func() {
		deleted, err := env.svc.DeleteEntityEdge(ctx, chat, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
		done <- deleteResult{deleted: deleted, err: err}
	}()
	var res deleteResult
	select {
	case res = <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("the delete entry point never returned")
	}
	require.ErrorIs(t, res.err, ErrDeleteUnknownOutcome)
	assert.Zero(t, res.deleted)

	// Prove the gate was released: the chat is immediately acquirable.
	claim, err := env.svc.gate.Acquire(ctx, chat)
	require.NoError(t, err)
	claim.Release()

	close(signal)
	select {
	case <-remoteDone:
	case <-time.After(2 * time.Second):
		t.Fatal("the scripted remote completion never fired")
	}
	// The remote commit changes nothing about the reported outcome: the
	// unknown-outcome error remains the only honest answer for that call.
	assert.ErrorIs(t, res.err, ErrDeleteUnknownOutcome)
	assert.NotContains(t, res.err.Error(), "deleted 1", "a remote completion after release must never upgrade the outcome")
}
