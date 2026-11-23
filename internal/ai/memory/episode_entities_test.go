package memory

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestServiceGetEpisodeEntitiesAdmittedInBlockedChat pins the read
// admission invariant: the read stays admissible on a chat blocked pending
// journal reconciliation, and it completes while a same-chat mutation holds
// the gate token, because the read never touches the gate.
func TestServiceGetEpisodeEntitiesAdmittedInBlockedChat(t *testing.T) {
	t.Run("read succeeds on a blocked chat", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		const blocked = int64(52)
		env.svc.sched.blockChat(blocked)

		res, err := env.svc.GetEpisodeEntities(t.Context(), blocked, []string{"ep-1", "ep-2"})
		require.NoError(t, err, "a blocked chat blocks mutations, never reads")
		assert.Equal(t, scriptedEpisodeContents(), res, "the engine result must cross the service verbatim")
		assert.Equal(t, 1, env.eng.readCalls())
	})

	t.Run("read completes while a same-chat mutation holds the gate", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		const chat = int64(53)
		ctx := t.Context()
		claim, err := env.svc.gate.Acquire(ctx, chat)
		require.NoError(t, err)
		defer claim.Release()

		release := make(chan struct{})
		env.eng.readScript = &syncOpsScript{mode: syncOpsBlockPlain, release: release}
		done := make(chan error, 1)
		go func() {
			_, err := env.svc.GetEpisodeEntities(ctx, chat, []string{"ep-1"})
			done <- err
		}()
		require.Eventually(t, func() bool { return env.eng.readCalls() == 1 }, 2*time.Second, 5*time.Millisecond,
			"the read never entered the engine while the gate was held: it does not wait on the token")

		close(release)
		select {
		case err := <-done:
			require.NoError(t, err)
		case <-time.After(2 * time.Second):
			t.Fatal("the read never completed after its release")
		}
		assert.Equal(t, 1, env.eng.readCalls())
	})
}

// TestServiceGetEpisodeEntitiesCallerCancellation proves the caller
// context is derived into every operation: canceling it mid-engine-call
// aborts the read with the engine's error, a boundary-crossed mutation
// reports its unknown-outcome sentinel, and a pre-boundary mutation
// passes its plain cancellation error through.
func TestServiceGetEpisodeEntitiesCallerCancellation(t *testing.T) {
	t.Run("read returns the engine error on caller cancellation", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		const chat = int64(62)
		release := make(chan struct{}) // never closed: only the caller cancellation ends the call
		env.eng.readScript = &syncOpsScript{mode: syncOpsBlockPlain, release: release}

		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() {
			_, err := env.svc.GetEpisodeEntities(ctx, chat, []string{"ep-1"})
			done <- err
		}()
		require.Eventually(t, func() bool { return env.eng.readCalls() == 1 }, 2*time.Second, 5*time.Millisecond,
			"the read never reached the engine")
		cancel()
		select {
		case err := <-done:
			require.ErrorIs(t, err, context.Canceled, "the engine error must pass through raw")
		case <-time.After(2 * time.Second):
			t.Fatal("the read never returned after the caller cancellation")
		}
		assert.Equal(t, 1, env.eng.readCalls())
	})

	t.Run("boundary-crossed deletion reports the sentinel on caller cancellation", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		const chat = int64(63)
		release := make(chan struct{}) // never closed: only the caller cancellation ends the call
		env.eng.removeScript = &syncOpsScript{mode: syncOpsBlockCrossed, release: release}

		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() {
			_, err := env.svc.DeleteEpisode(ctx, chat, "77777777-7777-7777-7777-777777777777")
			done <- err
		}()
		require.Eventually(t, func() bool { return env.eng.removeCalls() == 1 }, 2*time.Second, 5*time.Millisecond,
			"the deletion never reached the engine")
		cancel()
		select {
		case err := <-done:
			require.ErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome,
				"a cancellation after the first destructive statement must report the unknown outcome")
		case <-time.After(2 * time.Second):
			t.Fatal("the deletion never returned after the caller cancellation")
		}
	})

	t.Run("pre-boundary deletion passes the plain cancellation through", func(t *testing.T) {
		env := newSyncOpsEnv(t, fastCfg(2), 0)
		const chat = int64(64)
		release := make(chan struct{}) // never closed: only the caller cancellation ends the call
		env.eng.removeScript = &syncOpsScript{mode: syncOpsBlockPlain, release: release}

		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() {
			_, err := env.svc.DeleteEpisode(ctx, chat, "88888888-8888-8888-8888-888888888888")
			done <- err
		}()
		require.Eventually(t, func() bool { return env.eng.removeCalls() == 1 }, 2*time.Second, 5*time.Millisecond,
			"the deletion never reached the engine")
		cancel()
		select {
		case err := <-done:
			require.Error(t, err)
			assert.NotErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome,
				"a cancellation before any destructive statement is a definite predispatch failure")
			assert.ErrorIs(t, err, context.Canceled)
		case <-time.After(2 * time.Second):
			t.Fatal("the deletion never returned after the caller cancellation")
		}
	})
}

// TestGetEpisodeEntitiesAcceptsNegativeChat pins the tenant sign: a
// supergroup's negative chat ID is a trusted identity, and the engine result
// crosses the service verbatim.
func TestGetEpisodeEntitiesAcceptsNegativeChat(t *testing.T) {
	const negChat = int64(-1001234567890)
	env := newSyncOpsEnv(t, fastCfg(2), 0)

	res, err := env.svc.GetEpisodeEntities(t.Context(), negChat, []string{"ep-1", "ep-2"})
	require.NoError(t, err)
	assert.Equal(t, scriptedEpisodeContents(), res)
	require.Equal(t, 1, env.eng.readCalls())
	env.eng.mu.Lock()
	got := env.eng.reads[0]
	env.eng.mu.Unlock()
	assert.Equal(t, "-1001234567890", got.Group, "the engine must receive the canonical negative group")
	assert.Equal(t, []string{"ep-1", "ep-2"}, got.EpisodeUUIDs)
}

// TestGetEpisodeEntitiesRefusesZeroChat keeps the zero identity refused while
// the negative chat ID is accepted.
func TestGetEpisodeEntitiesRefusesZeroChat(t *testing.T) {
	env := newSyncOpsEnv(t, fastCfg(2), 0)

	_, err := env.svc.GetEpisodeEntities(t.Context(), 0, []string{"ep-1"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "is not a trusted nonzero chat")
	assert.Zero(t, env.eng.readCalls(), "a refused chat identity must reach no engine seam")
}
