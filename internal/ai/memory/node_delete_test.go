package memory

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// nodeDeleteCall records one DeleteEntityNode invocation exactly as the
// engine observed it.
type nodeDeleteCall struct {
	Group    string
	NodeUUID string
}

// nodeDeleteScript is one scripted DeleteEntityNode behavior. It runs with
// the call context so a case can observe the cancellation the service
// installed.
type nodeDeleteScript func(ctx context.Context, group, nodeUUID string) (graphmemory.DeleteEntityNodeResult, error)

// nodeDeleteFake scripts the one seam this task exercises. It embeds the
// edge-delete fake for the per-group in-call counters both entry paths share
// and for the inert stubs of the other eight port methods.
type nodeDeleteFake struct {
	*deleteFakeEngine
	callMu sync.Mutex
	calls  []nodeDeleteCall
	script nodeDeleteScript
}

var _ EnginePort = (*nodeDeleteFake)(nil)

func newNodeDeleteFake() *nodeDeleteFake {
	return &nodeDeleteFake{deleteFakeEngine: newDeleteFakeEngine()}
}

func (f *nodeDeleteFake) DeleteEntityNode(ctx context.Context, groupID string, nodeUUID string) (graphmemory.DeleteEntityNodeResult, error) {
	f.enter(groupID)
	defer f.exit(groupID)
	f.callMu.Lock()
	f.calls = append(f.calls, nodeDeleteCall{Group: groupID, NodeUUID: nodeUUID})
	script := f.script
	f.callMu.Unlock()
	if script == nil {
		return graphmemory.DeleteEntityNodeResult{Deleted: 0}, nil
	}
	return script(ctx, groupID, nodeUUID)
}

func (f *nodeDeleteFake) snapshot() []nodeDeleteCall {
	f.callMu.Lock()
	defer f.callMu.Unlock()
	out := make([]nodeDeleteCall, len(f.calls))
	copy(out, f.calls)
	return out
}

type nodeDeleteEnv struct {
	eng *nodeDeleteFake
	svc *Service
}

// newNodeDeleteEnv builds one temp bbolt repository, the scripted fake, and
// the service. The scheduler is never started: the synchronous entry point
// and the gate are exercisable without dispatch. drainGrace is injectable
// because the production default is 30s and the grace-expiry case must not
// wait for it.
func newNodeDeleteEnv(t *testing.T, cfg SchedulerConfig, drainGrace time.Duration) *nodeDeleteEnv {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "node-delete.db"), "")
	require.NoError(t, err)
	eng := newNodeDeleteFake()
	svc, err := NewService(eng, JournalStore(repo), testLimits(), cfg, ServiceOptions{
		Repo: repo, DrainGrace: drainGrace, Target: testTargetIdentity(),
	})
	require.NoError(t, err)
	t.Cleanup(func() {
		require.NoError(t, svc.Close())
		repo.Close()
	})
	return &nodeDeleteEnv{eng: eng, svc: svc}
}

// TestNodeDeleteEntryPointBlankUUIDRefused rejects a blank UUID before any
// admission or gate work, then proves the gate stays free for a real call.
func TestNodeDeleteEntryPointBlankUUIDRefused(t *testing.T) {
	env := newNodeDeleteEnv(t, fastCfg(2), 0)
	for _, blank := range []string{"", "   "} {
		deleted, err := env.svc.DeleteEntityNode(context.Background(), 61, blank)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "node deletion")
		assert.Contains(t, err.Error(), "blank")
		assert.Contains(t, err.Error(), "retry", "the refusal must name the recovery")
		assert.NotErrorIs(t, err, ErrNodeDeleteUnknownOutcome, "a validation refusal is definite, never unknown")
		assert.Zero(t, deleted, "a refusal must never carry a count")
	}
	assert.Empty(t, env.eng.snapshot(), "a blank UUID must never reach the engine")

	env.eng.script = func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
		return graphmemory.DeleteEntityNodeResult{Deleted: 1}, nil
	}
	deleted, err := env.svc.DeleteEntityNode(context.Background(), 61, "12121212-1212-1212-1212-121212121212")
	require.NoError(t, err)
	assert.Equal(t, 1, deleted)
	assert.Len(t, env.eng.snapshot(), 1, "refused calls must not hold the chat's gate token")
}

// TestNodeDeleteEntryPointRefusedWhenClosing closes the service first and
// proves the shutting-down refusal with zero engine calls.
func TestNodeDeleteEntryPointRefusedWhenClosing(t *testing.T) {
	env := newNodeDeleteEnv(t, fastCfg(2), 0)
	require.NoError(t, env.svc.Close())

	deleted, err := env.svc.DeleteEntityNode(context.Background(), 71, "13131313-1313-1313-1313-131313131313")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shutting down")
	assert.Contains(t, err.Error(), "before any deletion was attempted")
	assert.NotErrorIs(t, err, ErrNodeDeleteUnknownOutcome)
	assert.Zero(t, deleted)
	assert.Empty(t, env.eng.snapshot(), "a closing service must never dispatch a deletion")
}

// TestNodeDeleteEntryPointRefusesBlockedChat drives the real service path with
// the scheduler's blocked registry reporting the chat blocked: the gate
// refuses under its mutex, the engine records zero calls for that chat, and a
// second unblocked chat still deletes normally.
func TestNodeDeleteEntryPointRefusesBlockedChat(t *testing.T) {
	env := newNodeDeleteEnv(t, fastCfg(2), 0)
	const blocked = int64(51)
	const healthy = int64(52)
	env.svc.sched.blockChat(blocked)
	env.eng.script = func(_ context.Context, group, _ string) (graphmemory.DeleteEntityNodeResult, error) {
		if group == "52" {
			return graphmemory.DeleteEntityNodeResult{Deleted: 1}, nil
		}
		return graphmemory.DeleteEntityNodeResult{Deleted: 0}, nil
	}

	_, err := env.svc.DeleteEntityNode(context.Background(), blocked, "14141414-1414-1414-1414-141414141414")
	require.Error(t, err, "a blocked chat must refuse the deletion")
	assert.Contains(t, err.Error(), fmt.Sprintf("chat %d", blocked), "the refusal must name the chat")
	assert.Contains(t, err.Error(), "blocked by a needs-reconciliation or corrupt journal row")
	assert.Contains(t, err.Error(), "an operator reconciles the journal")
	assert.Contains(t, err.Error(), "before any deletion was attempted")
	assert.NotErrorIs(t, err, ErrNodeDeleteUnknownOutcome, "a pre-gate refusal is definite, never unknown")

	deleted, err := env.svc.DeleteEntityNode(context.Background(), healthy, "15151515-1515-1515-1515-151515151515")
	require.NoError(t, err)
	assert.Equal(t, 1, deleted)
	calls := env.eng.snapshot()
	require.Len(t, calls, 1, "the blocked chat must produce zero engine calls")
	assert.Equal(t, "52", calls[0].Group)
}

// TestNodeDeleteEntryPointDerivesCanonicalGroup proves the group is always the
// canonical base-10 chat ID, for negative chat IDs too, and never the UUID.
func TestNodeDeleteEntryPointDerivesCanonicalGroup(t *testing.T) {
	env := newNodeDeleteEnv(t, fastCfg(2), 0)
	const uuid = "16161616-1616-1616-1616-161616161616"
	for _, chatID := range []int64{42, -1001234567890} {
		_, err := env.svc.DeleteEntityNode(context.Background(), chatID, uuid)
		require.NoError(t, err)
	}
	calls := env.eng.snapshot()
	require.Len(t, calls, 2)
	assert.Equal(t, "42", calls[0].Group)
	assert.Equal(t, "-1001234567890", calls[1].Group)
	for _, call := range calls {
		assert.NotEmpty(t, call.Group, "the port must never receive an empty group")
		assert.NotEqual(t, uuid, call.Group, "the group must never come from caller input")
	}
}

// TestNodeDeleteEntryPointOutcomeMapping pins the three-valued contract: a
// count only on definite outcomes, the sentinel only for a dispatched detach
// with an unestablished result, and the engine error unchanged for every
// proven no-mutation failure.
func TestNodeDeleteEntryPointOutcomeMapping(t *testing.T) {
	const uuid = "17171717-1717-1717-1717-171717171717"
	tests := []struct {
		name        string
		script      nodeDeleteScript
		wantDeleted int
		checkErr    func(*testing.T, error)
	}{
		{
			name: "node deleted",
			script: func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
				return graphmemory.DeleteEntityNodeResult{Deleted: 1}, nil
			},
			wantDeleted: 1,
		},
		{
			name: "miss returns zero without error",
			script: func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
				return graphmemory.DeleteEntityNodeResult{Deleted: 0}, nil
			},
			wantDeleted: 0,
		},
		{
			name: "engine refusal stays plain and classifiable",
			script: func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
				return graphmemory.DeleteEntityNodeResult{},
					grapherr.NewValidationError("delete-entity-node", "the node UUID is blank: pass a node UUID")
			},
			checkErr: func(t *testing.T, err error) {
				require.Error(t, err)
				assert.NotErrorIs(t, err, ErrNodeDeleteUnknownOutcome,
					"a proven no-dispatch failure must not claim an unknown outcome")
				ge, ok := errors.AsType[*grapherr.Error](err)
				require.True(t, ok, "the taxonomy must stay classifiable through the passthrough")
				assert.Equal(t, grapherr.KindValidation, ge.Kind)
			},
		},
		{
			name: "confirmed storage refusal passes through",
			script: func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
				return graphmemory.DeleteEntityNodeResult{}, errors.New(
					"the guarded node deletion deleted nothing: the node is still supported by a fact; delete the supporting edge first")
			},
			checkErr: func(t *testing.T, err error) {
				require.Error(t, err)
				assert.NotErrorIs(t, err, ErrNodeDeleteUnknownOutcome,
					"a storage-confirmed no-mutation refusal is definite, never unknown")
				assert.Contains(t, err.Error(), "the guarded node deletion deleted nothing",
					"the actionable storage cause must reach the caller unchanged")
			},
		},
		{
			name: "dispatched detach maps to the sentinel",
			script: func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
				return graphmemory.DeleteEntityNodeResult{}, &graphmemory.PartialOrUnknownError{
					Op:         "delete-entity-node",
					TargetUUID: uuid,
					Err:        grapherr.NewTransportError("delete-entity-node", errors.New("scripted transport failure after dispatch")),
				}
			},
			checkErr: func(t *testing.T, err error) {
				require.Error(t, err)
				assert.ErrorIs(t, err, ErrNodeDeleteUnknownOutcome)
				assert.Contains(t, err.Error(), "scripted transport failure after dispatch",
					"the sanitized cause must ride along")
				assert.LessOrEqual(t, len(err.Error()), len(ErrNodeDeleteUnknownOutcome.Error())+2+MaxLoggedErrorBytes,
					"the cause must be sanitized to the shared error-text cap")
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := newNodeDeleteEnv(t, fastCfg(2), 0)
			env.eng.script = tt.script
			deleted, err := env.svc.DeleteEntityNode(context.Background(), 81, uuid)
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

// TestNodeDeleteUnknownOutcomeNamesNodeDeletion pins the sentinel's wording to
// node deletion, so an operator never reads an edge-deletion story for a node.
func TestNodeDeleteUnknownOutcomeNamesNodeDeletion(t *testing.T) {
	const uuid = "18181818-1818-1818-1818-181818181818"
	env := newNodeDeleteEnv(t, fastCfg(2), 0)
	env.eng.script = func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
		return graphmemory.DeleteEntityNodeResult{}, &graphmemory.PartialOrUnknownError{
			Op:         "delete-entity-node",
			TargetUUID: uuid,
			Err:        grapherr.NewTransportError("delete-entity-node", errors.New("scripted transport failure after dispatch")),
		}
	}

	deleted, err := env.svc.DeleteEntityNode(context.Background(), 91, uuid)
	require.ErrorIs(t, err, ErrNodeDeleteUnknownOutcome)
	assert.Zero(t, deleted, "an unknown outcome must never carry a count")
	assert.Contains(t, ErrNodeDeleteUnknownOutcome.Error(), "node deletion outcome is unknown")
	assert.NotContains(t, ErrNodeDeleteUnknownOutcome.Error(), "edge", "the sentinel must describe node deletion only")
	assert.NotContains(t, err.Error(), "edge", "the wrapped error must not inherit edge-deletion wording")
	assert.LessOrEqual(t, len(err.Error()), len(ErrNodeDeleteUnknownOutcome.Error())+2+MaxLoggedErrorBytes)
}

// TestNodeDeleteGateSerializesWithWorkerAddEpisode hammers one chat with the
// worker role and the delete entry point concurrently; the fake engine's
// shared in-call counter for the chat's group must never exceed one.
func TestNodeDeleteGateSerializesWithWorkerAddEpisode(t *testing.T) {
	env := newNodeDeleteEnv(t, fastCfg(2), 0)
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
		uuid := "19191919-1919-1919-1919-191919191919"
		for range iters {
			if _, err := env.svc.DeleteEntityNode(ctx, chat, uuid); err != nil {
				t.Errorf("node delete entry point failed: %v", err)
				return
			}
		}
	}()
	wg.Wait()

	assert.LessOrEqual(t, env.eng.peakFor(group), 1, "a worker AddEpisode and a node deletion overlapped on one chat")
	assert.Equal(t, iters, env.eng.addCount(), "worker-role iterations were lost")
	assert.Len(t, env.eng.snapshot(), iters, "node delete iterations were lost")
}

// TestNodeDeleteOutcomeIsLogged pins the audit fields on both records: the
// chat, the derived group, the node UUID, and the outcome identify the target
// and the result without exposing conversation content.
func TestNodeDeleteOutcomeIsLogged(t *testing.T) {
	logs := captureSchedulerLogs(t) // before construction
	env := newNodeDeleteEnv(t, fastCfg(2), 0)
	const chat = int64(121)
	const deletedUUID = "20202020-2020-2020-2020-202020202020"
	const refusedUUID = "21212121-2121-2121-2121-212121212121"
	group := strconv.FormatInt(chat, 10)
	ctx := context.Background()

	env.eng.script = func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
		return graphmemory.DeleteEntityNodeResult{Deleted: 1}, nil
	}
	deleted, err := env.svc.DeleteEntityNode(ctx, chat, deletedUUID)
	require.NoError(t, err)
	assert.Equal(t, 1, deleted)

	info := logs.FilterMessage("node deletion outcome").All()
	require.Len(t, info, 1, "a definite deletion must log exactly one outcome record")
	assert.Equal(t, "info", info[0].Level.String())
	fields := info[0].ContextMap()
	assert.Equal(t, chat, fields["chat_id"])
	assert.Equal(t, group, fields["group"], "the record must carry the derived group, not only the chat ID")
	assert.Equal(t, deletedUUID, fields["uuid"])
	assert.Equal(t, "deleted_one", fields["outcome"])
	assert.Equal(t, []string{"chat_id", "component", "group", "outcome", "uuid"},
		slices.Sorted(maps.Keys(fields)), "the audit record must carry no conversation content")

	scripted := grapherr.NewTransportError("delete-entity-node",
		errors.New("scripted support-read failure before dispatch"))
	env.eng.script = func(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
		return graphmemory.DeleteEntityNodeResult{}, scripted
	}
	_, err = env.svc.DeleteEntityNode(ctx, chat, refusedUUID)
	require.Error(t, err)

	warn := logs.FilterMessage("node deletion refused or failed without deleting the node").All()
	require.Len(t, warn, 1, "a refusal must log exactly one warning record")
	assert.Equal(t, "warn", warn[0].Level.String())
	fields = warn[0].ContextMap()
	assert.Equal(t, chat, fields["chat_id"])
	assert.Equal(t, group, fields["group"])
	assert.Equal(t, refusedUUID, fields["uuid"])
	assert.Equal(t, "refused_or_failed", fields["outcome"])
	assert.Contains(t, fields["error"], "scripted support-read failure before dispatch")
	assert.Equal(t, []string{"chat_id", "component", "error", "group", "outcome", "uuid"},
		slices.Sorted(maps.Keys(fields)), "the refusal record must carry no conversation content")
}

// TestNodeDeleteCallerCancellationStopsEngineCall proves an abandoned tool
// call reaches the engine through the caller context and never fabricates the
// unknown-outcome sentinel on its own.
func TestNodeDeleteCallerCancellationStopsEngineCall(t *testing.T) {
	env := newNodeDeleteEnv(t, fastCfg(2), 0)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	entered := make(chan struct{})
	observed := make(chan error, 1)
	env.eng.script = func(callCtx context.Context, _, _ string) (graphmemory.DeleteEntityNodeResult, error) {
		close(entered)
		<-callCtx.Done()
		observed <- callCtx.Err()
		return graphmemory.DeleteEntityNodeResult{}, grapherr.NewCancelledError("delete-entity-node", callCtx.Err())
	}

	type deleteResult struct {
		deleted int
		err     error
	}
	done := make(chan deleteResult, 1)
	go func() {
		deleted, err := env.svc.DeleteEntityNode(ctx, 131, "22222222-2222-2222-2222-222222222222")
		done <- deleteResult{deleted: deleted, err: err}
	}()
	<-entered
	cancel()

	select {
	case res := <-done:
		require.Error(t, res.err)
		assert.NotErrorIs(t, res.err, ErrNodeDeleteUnknownOutcome,
			"the service must not invent the unknown-outcome sentinel")
		assert.Zero(t, res.deleted)
	case <-time.After(2 * time.Second):
		t.Fatal("canceling the caller context never ended the engine call")
	}
	select {
	case cerr := <-observed:
		assert.ErrorIs(t, cerr, context.Canceled, "the engine must observe the caller's cancellation")
	case <-time.After(time.Second):
		t.Fatal("the engine never observed its context done")
	}
}

// TestNodeDeleteCancelAtGraceExpiry proves the operation-context tie: a drain
// grace expiry cancels a stuck engine call well before any job timeout, and
// the close completes.
func TestNodeDeleteCancelAtGraceExpiry(t *testing.T) {
	cfg := fastCfg(2)
	env := newNodeDeleteEnv(t, cfg, 100*time.Millisecond)

	entered := make(chan struct{})
	env.eng.script = func(callCtx context.Context, _, _ string) (graphmemory.DeleteEntityNodeResult, error) {
		close(entered)
		<-callCtx.Done() // only the grace expiry can end this call
		return graphmemory.DeleteEntityNodeResult{}, grapherr.NewCancelledError("delete-entity-node", callCtx.Err())
	}

	type deleteResult struct {
		deleted int
		err     error
	}
	start := time.Now()
	done := make(chan deleteResult, 1)
	go func() {
		deleted, err := env.svc.DeleteEntityNode(context.Background(), 141, "23232323-2323-2323-2323-232323232323")
		done <- deleteResult{deleted: deleted, err: err}
	}()
	<-entered

	closed := make(chan error, 1)
	go func() { closed <- env.svc.Close() }()

	select {
	case res := <-done:
		require.Error(t, res.err)
		assert.NotErrorIs(t, res.err, ErrNodeDeleteUnknownOutcome,
			"this fake reports a plain cancellation; the service adds no sentinel")
		assert.Zero(t, res.deleted)
		assert.Less(t, time.Since(start), cfg.JobTimeout,
			"the drain grace, not the job timeout, must end this call")
	case <-time.After(3 * time.Second):
		t.Fatal("the grace expiry never canceled the stuck node deletion")
	}
	select {
	case err := <-closed:
		require.NoError(t, err)
	case <-time.After(3 * time.Second):
		t.Fatal("Close never completed after the grace-expiry cancellation")
	}
}
