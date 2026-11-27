package memory

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestServiceAddTripletPreflightUnderGate pins the endpoint preflight: a
// supplied UUID that does not resolve to an Entity in the chat's group
// refuses identically whether it is missing or belongs to another chat, the
// refusal fires before any mutation dispatch, the preflight holds the gate
// against the worker role, an empty UUID pair skips the lookup entirely,
// and equal endpoint UUIDs collapse to one lookup.
func TestServiceAddTripletPreflightUnderGate(t *testing.T) {
	const chat = int64(71)
	group := fmt.Sprintf("%d", chat)
	baseReq := TripletRequest{SourceNodeName: "alpha", EdgeName: "likes", Fact: "alpha likes beta", TargetNodeName: "beta"}

	t.Run("missing and cross-chat UUIDs refuse identically before dispatch", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		// The missing case: the sibling endpoint resolves, this one does not.
		env.eng.lookupNodes = map[string]models.EntityNode{
			"ent-other": {UUID: "ent-other", GroupID: group, Name: "gamma"},
		}
		missingReq := baseReq
		missingReq.SourceNodeUUID = "ent-gone"
		missingReq.TargetNodeUUID = "ent-other"
		_, errMissing := env.svc.AddTriplet(t.Context(), chat, missingReq)
		require.Error(t, errMissing, "a UUID missing from the chat's graph must refuse the write")
		require.NotErrorIs(t, errMissing, ErrAddTripletUnknownOutcome)

		// The cross-chat case: the group-scoped view resolves nothing.
		env.eng.lookupNodes = map[string]models.EntityNode{}
		crossReq := baseReq
		crossReq.SourceNodeUUID = "ent-gone"
		_, errCross := env.svc.AddTriplet(t.Context(), chat, crossReq)
		require.Error(t, errCross, "a UUID owned by another chat must refuse the write")

		assert.Equal(t, errMissing.Error(), errCross.Error(),
			"missing and cross-chat UUIDs must fail byte-identically: the refusal text is load-bearing downstream")
		assert.Contains(t, errMissing.Error(), "was refused before any graph write")
		assert.Contains(t, errMissing.Error(), "does not identify an entity in this chat's graph memory")
		assert.Zero(t, env.eng.tripletCalls(), "a refused preflight must never reach the mutation seam")
		assert.Equal(t, 2, env.eng.lookupCalls(), "each refused attempt runs exactly one preflight lookup")
	})

	t.Run("preflight holds the gate against the worker role", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		env.eng.lookupNodes = map[string]models.EntityNode{
			"ent-1": {UUID: "ent-1", GroupID: group, Name: "alpha"},
		}
		env.eng.lookupBlock = make(chan struct{})
		req := baseReq
		req.SourceNodeUUID = "ent-1"

		addErr := make(chan error, 1)
		go func() {
			_, err := env.svc.AddTriplet(t.Context(), chat, req)
			addErr <- err
		}()
		require.Eventually(t, func() bool { return env.eng.lookupCalls() == 1 }, 2*time.Second, 5*time.Millisecond,
			"the preflight lookup never started")

		workerErr := make(chan error, 1)
		go func() {
			workerErr <- workerRoleAddEpisode(t.Context(), env.svc, chat, group)
		}()
		time.Sleep(100 * time.Millisecond)
		assert.Zero(t, env.eng.addCount(), "a worker-role mutation entered the engine while the preflight held the gate")

		close(env.eng.lookupBlock)
		require.NoError(t, <-addErr)
		select {
		case err := <-workerErr:
			require.NoError(t, err)
		case <-time.After(2 * time.Second):
			t.Fatal("the worker role never proceeded after the gate was released")
		}
		assert.Equal(t, 1, env.eng.addCount())
		assert.Equal(t, 1, env.eng.tripletCalls())
		assert.Equal(t, 1, env.eng.peakFor(group), "the gate held throughout preflight and mutation")
	})

	t.Run("no supplied UUIDs skips the lookup entirely", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		res, err := env.svc.AddTriplet(t.Context(), chat, baseReq)
		require.NoError(t, err)
		assert.Equal(t, scriptedTripletSuccess(), res)
		assert.Zero(t, env.eng.lookupCalls(), "an empty UUID pair must skip the preflight lookup")
		assert.Equal(t, 1, env.eng.tripletCalls())
	})

	t.Run("equal endpoint UUIDs collapse to one lookup", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		env.eng.lookupNodes = map[string]models.EntityNode{
			"ent-1": {UUID: "ent-1", GroupID: group, Name: "alpha"},
		}
		req := baseReq
		req.SourceNodeUUID = "ent-1"
		req.TargetNodeUUID = "ent-1"
		res, err := env.svc.AddTriplet(t.Context(), chat, req)
		require.NoError(t, err, "a self-loop over an existing entity must proceed")
		assert.Equal(t, scriptedTripletSuccess(), res)
		assert.Equal(t, 1, env.eng.lookupCalls())
		lookups := env.eng.lookupSnapshot()
		require.Len(t, lookups, 1)
		assert.Equal(t, group, lookups[0].Group)
		assert.Equal(t, []string{"ent-1"}, lookups[0].UUIDs, "the self-loop must collapse to one UUID")
		assert.Equal(t, 1, env.eng.tripletCalls())
	})
}

// TestServiceSyncOpsOutsideBoundedWorkersNoDeadlock proves the synchronous
// operations share no bounded internal executor: with a single scheduler
// worker slot, four triplet mutations on four distinct chats are all in the
// engine at once and all complete after release. Routing any of them
// through a bounded pool would cap the in-call peak below four.
func TestServiceSyncOpsOutsideBoundedWorkersNoDeadlock(t *testing.T) {
	env := newSyncOpsEnv(t, fastCfg(1), 0)
	release := make(chan struct{})
	env.eng.tripletScript = &syncOpsScript{mode: syncOpsBlockCrossed, release: release}

	const chats = 4
	errs := make(chan error, chats)
	var wg sync.WaitGroup
	for i := range chats {
		chat := int64(200 + i)
		wg.Go(func() {
			req := TripletRequest{SourceNodeName: "alpha", EdgeName: "likes", Fact: "alpha likes beta", TargetNodeName: "beta"}
			_, err := env.svc.AddTriplet(t.Context(), chat, req)
			errs <- err
		})
	}
	require.Eventually(t, func() bool { return env.eng.inCall() == chats }, 2*time.Second, 5*time.Millisecond,
		"the four chats never ran concurrently: the operations share a bounded executor")

	close(release)
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
	assert.Equal(t, chats, env.eng.globalPeakInCall(), "every chat must hold its mutation simultaneously")
	for i := range chats {
		assert.Equal(t, 1, env.eng.peakFor(fmt.Sprintf("%d", 200+i)), "each chat held exactly one mutation")
	}
}

// TestAddTripletAcceptsNegativeChat pins the tenant sign: a supergroup's
// negative chat ID is a trusted identity, so the write reaches the engine
// with the canonical group string.
func TestAddTripletAcceptsNegativeChat(t *testing.T) {
	const negChat = int64(-1001234567890)
	env := newSyncOpsEnv(t, fastCfg(2), 0)
	req := TripletRequest{SourceNodeName: "alpha", EdgeName: "likes", Fact: "alpha likes beta", TargetNodeName: "beta"}

	res, err := env.svc.AddTriplet(t.Context(), negChat, req)
	require.NoError(t, err)
	assert.Equal(t, scriptedTripletSuccess(), res)
	require.Equal(t, 1, env.eng.tripletCalls())
	env.eng.mu.Lock()
	got := env.eng.triplets[0].Input.GroupID
	env.eng.mu.Unlock()
	assert.Equal(t, "-1001234567890", got, "the engine must receive the canonical negative group")
}

// TestAddTripletRefusesZeroChat keeps the zero identity refused while the
// negative chat ID is accepted.
func TestAddTripletRefusesZeroChat(t *testing.T) {
	env := newSyncOpsEnv(t, fastCfg(2), 0)
	req := TripletRequest{SourceNodeName: "alpha", EdgeName: "likes", Fact: "alpha likes beta", TargetNodeName: "beta"}

	_, err := env.svc.AddTriplet(t.Context(), 0, req)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "is not a trusted nonzero chat")
	assert.Zero(t, env.eng.tripletCalls(), "a refused chat identity must reach no engine seam")
}
