package memory

import (
	"context"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"

	"github.com/stretchr/testify/require"
)

func TestServiceSubmitWaitsForCapacity(t *testing.T) {
	attempted := make(chan struct{}, 10)
	env := newSchedEnv(t, fastCfg(1), func(store JournalStore) JournalStore {
		return &observedAdmissionStore{JournalStore: store, attempted: attempted}
	})
	env.svc.submitter.limits.PerChatLimit = 1
	req := submitRequest()
	require.Equal(t, SubmitAccepted, env.svc.Submit(context.Background(), req).Outcome)
	<-attempted
	req.UUID = "waiting"
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan SubmitResult, 1)
	go func() { done <- env.svc.Submit(ctx, req) }()
	<-attempted
	select {
	case result := <-done:
		t.Fatalf("full journal must wait, got %+v", result)
	default:
	}
	_, err := env.store.GetJournalRow(req.ChatID, req.UUID)
	require.Error(t, err)
	require.Zero(t, env.eng.callCount())
	require.NoError(t, env.store.DeleteJournalRow(req.ChatID, "ep-1"))
	select {
	case result := <-done:
		require.Equal(t, SubmitAccepted, result.Outcome)
		require.Equal(t, req.UUID, result.UUID)
	case <-time.After(3 * time.Second):
		t.Fatal("submission did not resume after capacity was freed")
	}
}

func TestServiceSubmitCapacityWaitCancellation(t *testing.T) {
	for _, mode := range []string{"cancel", "deadline", "close"} {
		t.Run(mode, func(t *testing.T) {
			attempted := make(chan struct{}, 10)
			env := newSchedEnv(t, fastCfg(1), func(store JournalStore) JournalStore {
				return &observedAdmissionStore{JournalStore: store, attempted: attempted}
			})
			env.svc.submitter.limits.PerChatLimit = 1
			require.Equal(t, SubmitAccepted, env.svc.Submit(context.Background(), submitRequest()).Outcome)
			<-attempted
			req := submitRequest()
			req.UUID = "waiting"
			ctx, cancel := context.WithCancel(context.Background())
			if mode == "deadline" {
				ctx, cancel = context.WithTimeout(context.Background(), 100*time.Millisecond)
			}
			defer cancel()
			done := make(chan SubmitResult, 1)
			go func() { done <- env.svc.Submit(ctx, req) }()
			<-attempted
			switch mode {
			case "cancel":
				cancel()
			case "close":
				require.NoError(t, env.svc.Close())
			}
			select {
			case result := <-done:
				require.Equal(t, SubmitNotAccepted, result.Outcome)
				require.Error(t, result.Err)
			case <-time.After(time.Second):
				t.Fatal("capacity wait did not stop promptly")
			}
			_, err := env.store.GetJournalRow(req.ChatID, req.UUID)
			require.Error(t, err)
			require.Zero(t, env.eng.callCount())
		})
	}
}

type observedAdmissionStore struct {
	JournalStore
	attempted chan struct{}
}

func (s *observedAdmissionStore) AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error) {
	seq, err := s.JournalStore.AdmitJournalRow(chatID, adm, limits, now)
	s.attempted <- struct{}{}
	return seq, err
}

func TestServiceSubmitGlobalCapacityCompetingWaiters(t *testing.T) {
	attempted := make(chan struct{}, 20)
	env := newSchedEnv(t, fastCfg(1), func(store JournalStore) JournalStore {
		return &observedAdmissionStore{JournalStore: store, attempted: attempted}
	})
	env.svc.submitter.limits.GlobalLimit = 1
	require.Equal(t, SubmitAccepted, env.svc.Submit(context.Background(), submitRequest()).Outcome)
	<-attempted
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan SubmitResult, 2)
	for _, chat := range []int64{201, 202} {
		req := submitRequest()
		req.ChatID = chat
		go func() { done <- env.svc.Submit(ctx, req) }()
	}
	<-attempted
	<-attempted
	select {
	case result := <-done:
		t.Fatalf("global quota must wait, got %+v", result)
	default:
	}
	require.NoError(t, env.store.DeleteJournalRow(100, "ep-1"))
	select {
	case result := <-done:
		require.Equal(t, SubmitAccepted, result.Outcome)
	case <-time.After(3 * time.Second):
		t.Fatal("global capacity was not reused")
	}
	// The second waiter cannot claim the same freed slot.
	cancel()
	result := <-done
	require.Equal(t, SubmitNotAccepted, result.Outcome)
	require.Error(t, result.Err)
	require.Zero(t, env.eng.callCount())
}

func TestServiceSubmitPreservesCommitAfterCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	env := newSchedEnv(t, fastCfg(1), func(store JournalStore) JournalStore {
		return &cancelAfterAdmissionStore{JournalStore: store, cancel: cancel}
	})
	result := env.svc.Submit(ctx, submitRequest())
	require.Equal(t, SubmitAccepted, result.Outcome)
	require.NoError(t, result.Err)
	require.Error(t, ctx.Err())
	_, err := env.store.GetJournalRow(100, "ep-1")
	require.NoError(t, err)
}

type cancelAfterAdmissionStore struct {
	JournalStore
	cancel context.CancelFunc
}

func (s *cancelAfterAdmissionStore) AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error) {
	seq, err := s.JournalStore.AdmitJournalRow(chatID, adm, limits, now)
	s.cancel()
	return seq, err
}

func TestServiceSubmitCapacityWaitRechecksBlockedChat(t *testing.T) {
	attempted := make(chan struct{}, 10)
	env := newSchedEnv(t, fastCfg(1), func(store JournalStore) JournalStore {
		return &observedAdmissionStore{JournalStore: store, attempted: attempted}
	})
	env.svc.submitter.limits.PerChatLimit = 1
	require.Equal(t, SubmitAccepted, env.svc.Submit(context.Background(), submitRequest()).Outcome)
	<-attempted
	req := submitRequest()
	req.UUID = "waiting"
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	done := make(chan SubmitResult, 1)
	go func() { done <- env.svc.Submit(ctx, req) }()
	<-attempted
	env.sched.blockChat(req.ChatID)
	result := <-done
	require.Equal(t, SubmitNotAccepted, result.Outcome)
	require.ErrorContains(t, result.Err, "blocked")
	require.Empty(t, attempted, "blocked chat must not retry durable admission")
}
