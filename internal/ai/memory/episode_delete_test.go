package memory

import (
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestServiceSyncOpsGateSerializesWithWorker hammers one chat with the
// worker role and both mutation entry points concurrently: the fake
// engine's shared in-call counter for the chat's group must never exceed
// one, and no iteration may be lost.
func TestServiceSyncOpsGateSerializesWithWorker(t *testing.T) {
	env := newSyncOpsEnv(t, fastCfg(2), 0)
	const chat = int64(42)
	group := fmt.Sprintf("%d", chat)
	const iters = 20
	ctx := t.Context()
	episodeUUID := "11111111-1111-1111-1111-111111111111"

	var wg sync.WaitGroup
	wg.Go(func() {
		for range iters {
			if err := workerRoleAddEpisode(ctx, env.svc, chat, group); err != nil {
				t.Errorf("worker-role AddEpisode failed: %v", err)
				return
			}
		}
	})
	wg.Go(func() {
		for range iters {
			if _, err := env.svc.DeleteEpisode(ctx, chat, episodeUUID); err != nil {
				t.Errorf("DeleteEpisode failed: %v", err)
				return
			}
		}
	})
	wg.Go(func() {
		for range iters {
			req := TripletRequest{SourceNodeName: "alpha", EdgeName: "likes", Fact: "alpha likes beta", TargetNodeName: "beta"}
			if _, err := env.svc.AddTriplet(ctx, chat, req); err != nil {
				t.Errorf("AddTriplet failed: %v", err)
				return
			}
		}
	})
	wg.Wait()

	assert.LessOrEqual(t, env.eng.peakFor(group), 1, "two same-chat mutations overlapped in the engine")
	assert.Equal(t, iters, env.eng.removeCalls(), "delete iterations were lost")
	assert.Equal(t, iters, env.eng.tripletCalls(), "triplet iterations were lost")
	assert.Equal(t, iters, env.eng.addCount(), "worker-role iterations were lost")
}

// TestServiceSyncOpsOtherChatIndependence proves the per-chat gate never
// bridges chats: two chats hold their mutations in the engine
// simultaneously, each chat's group peaks at one, and a chat blocked
// pending reconciliation leaves every other chat's mutations admissible.
func TestServiceSyncOpsOtherChatIndependence(t *testing.T) {
	t.Run("two chats overlap in the engine", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		chatA, chatB := int64(43), int64(44)
		release := make(chan struct{})
		env.eng.removeScript = &syncOpsScript{mode: syncOpsBlockCrossed, release: release}

		errs := make(chan error, 2)
		var wg sync.WaitGroup
		wg.Go(func() {
			_, err := env.svc.DeleteEpisode(t.Context(), chatA, "22222222-2222-2222-2222-222222222222")
			errs <- err
		})
		wg.Go(func() {
			_, err := env.svc.DeleteEpisode(t.Context(), chatB, "33333333-3333-3333-3333-333333333333")
			errs <- err
		})
		require.Eventually(t, func() bool { return env.eng.inCall() == 2 }, 2*time.Second, 5*time.Millisecond,
			"the two chats never held their mutations concurrently: the gate or a shared executor serialized them")

		close(release)
		wg.Wait()
		close(errs)
		for err := range errs {
			require.NoError(t, err)
		}
		assert.Equal(t, 1, env.eng.peakFor("43"), "one chat may hold at most one mutation")
		assert.Equal(t, 1, env.eng.peakFor("44"), "one chat may hold at most one mutation")
		assert.GreaterOrEqual(t, env.eng.globalPeakInCall(), 2, "distinct chats must run mutations in parallel")
	})

	t.Run("a blocked chat leaves other chats admissible", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		env.svc.sched.blockChat(45)
		req := TripletRequest{SourceNodeName: "alpha", EdgeName: "likes", Fact: "alpha likes beta", TargetNodeName: "beta"}
		_, err := env.svc.AddTriplet(t.Context(), 46, req)
		require.NoError(t, err, "a different chat's mutation must stay admissible")
		assert.Equal(t, 1, env.eng.tripletCalls())
	})
}

// TestServiceSyncOpsRefuseBlockedChat proves the mutation gate refuses both
// mutations for a chat blocked pending journal reconciliation before any
// engine access, while the read stays admissible on the very same chat.
func TestServiceSyncOpsRefuseBlockedChat(t *testing.T) {
	env := newSyncOpsEnv(t, fastCfg(2), 0)
	const blocked = int64(51)

	env.svc.sched.blockChat(blocked)

	_, err := env.svc.DeleteEpisode(t.Context(), blocked, "44444444-4444-4444-4444-444444444444")
	require.Error(t, err, "a blocked chat must refuse the deletion")
	assert.Contains(t, err.Error(), "blocked by a needs-reconciliation or corrupt journal row")
	assert.Contains(t, err.Error(), "before any deletion was attempted")
	assert.NotErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome, "a pre-gate refusal is definite, never unknown")
	assert.Zero(t, env.eng.removeCalls())

	req := TripletRequest{
		SourceNodeName: "alpha", EdgeName: "likes", Fact: "alpha likes beta", TargetNodeName: "beta",
		SourceNodeUUID: "ent-1",
	}
	_, err = env.svc.AddTriplet(t.Context(), blocked, req)
	require.Error(t, err, "a blocked chat must refuse the triplet")
	assert.Contains(t, err.Error(), "blocked by a needs-reconciliation or corrupt journal row")
	assert.Contains(t, err.Error(), "before any graph write was attempted")
	assert.NotErrorIs(t, err, ErrAddTripletUnknownOutcome)
	assert.Zero(t, env.eng.tripletCalls())
	assert.Zero(t, env.eng.lookupCalls(), "the refusal fires at the gate, before the preflight lookup")

	res, err := env.svc.GetEpisodeEntities(t.Context(), blocked, []string{"ep-1"})
	require.NoError(t, err, "a read must stay admissible on a blocked chat")
	assert.Equal(t, scriptedEpisodeContents(), res)
	assert.Equal(t, 1, env.eng.readCalls())
}

// TestServiceSyncOpsOutcomeRouting pins the outcome contract of both
// mutations: success carries the engine's counts verbatim, a plain engine
// error passes through raw as a predispatch failure, the typed
// unknown-outcome error wraps the operation's own sentinel with sanitized
// detail, and after every outcome the chat holds no journal row, is not
// blocked, and admits a later mutation — with exactly one engine attempt
// per call.
func TestServiceSyncOpsOutcomeRouting(t *testing.T) {
	const chat = int64(61)
	const episodeUUID = "55555555-5555-5555-5555-555555555555"
	baseReq := TripletRequest{SourceNodeName: "alpha", EdgeName: "likes", Fact: "alpha likes beta", TargetNodeName: "beta"}
	tests := []struct {
		name          string
		op            string // "delete" or "triplet"
		removeScript  *syncOpsScript
		tripletScript *syncOpsScript
		// sentinel nil means no unknown-outcome wrap: success or raw
		// passthrough.
		sentinel error
		success  bool
	}{
		{
			name:    "delete success passes counts and summary state through",
			op:      "delete",
			success: true,
		},
		{
			name:         "delete plain engine error passes through as predispatch",
			op:           "delete",
			removeScript: &syncOpsScript{mode: syncOpsPlain},
		},
		{
			name:         "delete typed boundary error wraps the unknown sentinel",
			op:           "delete",
			removeScript: &syncOpsScript{mode: syncOpsTyped},
			sentinel:     ErrDeleteEpisodeUnknownOutcome,
		},
		{
			name:    "triplet success passes the outcome through",
			op:      "triplet",
			success: true,
		},
		{
			name:          "triplet plain engine error passes through as predispatch",
			op:            "triplet",
			tripletScript: &syncOpsScript{mode: syncOpsPlain},
		},
		{
			name:          "triplet typed boundary error wraps the unknown sentinel",
			op:            "triplet",
			tripletScript: &syncOpsScript{mode: syncOpsTyped},
			sentinel:      ErrAddTripletUnknownOutcome,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := newSyncOpsEnv(t, fastCfg(2), 0)
			env.eng.removeScript = tt.removeScript
			env.eng.tripletScript = tt.tripletScript

			var err error
			if tt.op == "delete" {
				res, derr := env.svc.DeleteEpisode(t.Context(), chat, episodeUUID)
				err = derr
				if tt.success {
					require.NoError(t, err)
					assert.Equal(t, scriptedRemovalSuccess(), res, "the engine result must cross the service verbatim")
				} else {
					assert.Zero(t, res.EpisodeDeleted, "an error return must never carry counts")
				}
				require.Equal(t, 1, env.eng.removeCalls(), "exactly one engine attempt: no transparent retry")
			} else {
				res, terr := env.svc.AddTriplet(t.Context(), chat, baseReq)
				err = terr
				if tt.success {
					require.NoError(t, err)
					assert.Equal(t, scriptedTripletSuccess(), res, "the engine result must cross the service verbatim")
				} else {
					assert.Zero(t, res.NodesSaved, "an error return must never carry counts")
				}
				require.Equal(t, 1, env.eng.tripletCalls(), "exactly one engine attempt: no transparent retry")
			}

			switch {
			case tt.success:
				require.NoError(t, err)
			case tt.sentinel != nil:
				require.ErrorIs(t, err, tt.sentinel)
				assert.Contains(t, err.Error(), "scripted failure after the boundary", "the sanitized cause must ride along")
				assert.LessOrEqual(t, len(err.Error()), len(tt.sentinel.Error())+2+MaxLoggedErrorBytes,
					"the cause must be sanitized to the shared error-text cap")
				assert.NotContains(t, err.Error(), "deleted 1", "an uncertain outcome never carries counts")
				assert.NotErrorIs(t, err, ErrDeleteUnknownOutcome, "each operation wraps only its own sentinel")
			default:
				require.Error(t, err)
				assert.NotErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome, "a proven no-dispatch failure must not claim an unknown outcome")
				assert.NotErrorIs(t, err, ErrAddTripletUnknownOutcome, "a proven no-dispatch failure must not claim an unknown outcome")
				ge, ok := errors.AsType[*grapherr.Error](err)
				require.True(t, ok, "the taxonomy must stay classifiable through the passthrough")
				assert.Equal(t, grapherr.KindValidation, ge.Kind)
			}

			requireNoSyncOpsJournalRows(t, env.repo, chat)
			require.False(t, env.svc.MutationsBlocked(chat), "an uncertain synchronous outcome never blocks the chat")
			// The later mutation runs unscripted: admissibility, not its
			// outcome, is what is asserted.
			env.eng.removeScript = nil
			env.eng.tripletScript = nil
			later := TripletRequest{SourceNodeName: "gamma", EdgeName: "knows", Fact: "gamma knows delta", TargetNodeName: "delta"}
			_, err = env.svc.AddTriplet(t.Context(), chat, later)
			require.NoError(t, err, "a later same-chat mutation must stay admissible after any outcome")
		})
	}
}

// TestDeleteEpisodeAcceptsNegativeChat pins the tenant sign: a supergroup's
// negative chat ID is a trusted identity and reaches the removal seam as the
// canonical group.
func TestDeleteEpisodeAcceptsNegativeChat(t *testing.T) {
	const negChat = int64(-1001234567890)
	const episodeUUID = "99999999-9999-9999-9999-999999999999"
	env := newSyncOpsEnv(t, fastCfg(2), 0)

	res, err := env.svc.DeleteEpisode(t.Context(), negChat, episodeUUID)
	require.NoError(t, err)
	assert.Equal(t, scriptedRemovalSuccess(), res)
	require.Equal(t, 1, env.eng.removeCalls())
	env.eng.mu.Lock()
	got := env.eng.removes[0]
	env.eng.mu.Unlock()
	assert.False(t, got.GroupNil)
	assert.Equal(t, "-1001234567890", got.Group, "the engine must receive the canonical negative group")
	assert.Equal(t, episodeUUID, got.EpisodeUUID)
}

// TestDeleteEpisodeRefusesZeroChat keeps the zero identity refused while the
// negative chat ID is accepted.
func TestDeleteEpisodeRefusesZeroChat(t *testing.T) {
	env := newSyncOpsEnv(t, fastCfg(2), 0)

	_, err := env.svc.DeleteEpisode(t.Context(), 0, "99999999-9999-9999-9999-999999999999")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "is not a trusted nonzero chat")
	assert.Zero(t, env.eng.removeCalls(), "a refused chat identity must reach no engine seam")
}
