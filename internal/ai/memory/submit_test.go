package memory

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type admitCall struct {
	chatID int64
	adm    bboltstor.JournalAdmission
	limits bboltstor.JournalAdmissionLimits
	now    time.Time
}

// fakeJournalStore implements JournalStore for service-mapping tests: the
// CRUD and scan methods are inert; AdmitJournalRow records its arguments
// and returns the configured pair. The storage target binding is held in
// memory so a test can script absent, bound, and failed reads.
type fakeJournalStore struct {
	admitCalls []admitCall
	admitSeq   uint64
	admitErr   error
	target     *bboltstor.JournalTargetRecord
	targetErr  error
	targetPuts []bboltstor.JournalTargetRecord
}

func (f *fakeJournalStore) InitJournalBucket(int64) error { return nil }

func (f *fakeJournalStore) GetJournalRow(int64, string) (bboltstor.JournalRow, error) {
	return bboltstor.JournalRow{}, nil
}

func (f *fakeJournalStore) PutJournalRow(int64, bboltstor.JournalRow) error { return nil }

func (f *fakeJournalStore) UpdateJournalRow(int64, string, func(*bboltstor.JournalRow) error) error {
	return nil
}

func (f *fakeJournalStore) DeleteJournalRow(int64, string) error { return nil }

func (f *fakeJournalStore) ForEachJournalRow(func(int64, string, []byte) error) error {
	return nil
}

func (f *fakeJournalStore) ForEachChatJournalRow(int64, func(string, []byte) error) error {
	return nil
}

func (f *fakeJournalStore) AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error) {
	f.admitCalls = append(f.admitCalls, admitCall{chatID: chatID, adm: adm, limits: limits, now: now})
	return f.admitSeq, f.admitErr
}

func (f *fakeJournalStore) GetJournalTarget() (bboltstor.JournalTargetRecord, error) {
	if f.targetErr != nil {
		return bboltstor.JournalTargetRecord{}, f.targetErr
	}
	if f.target == nil {
		return bboltstor.JournalTargetRecord{}, bboltstor.ErrJournalTargetNotBound
	}
	return *f.target, nil
}

func (f *fakeJournalStore) PutJournalTarget(rec bboltstor.JournalTargetRecord) error {
	f.targetPuts = append(f.targetPuts, rec)
	f.target = &rec
	return nil
}

type recordedAdmission struct {
	chatID   int64
	uuid     string
	sequence uint64
}

type recordingNotifier struct {
	calls []recordedAdmission
}

func (n *recordingNotifier) Admitted(chatID int64, uuid string, sequence uint64) {
	n.calls = append(n.calls, recordedAdmission{chatID: chatID, uuid: uuid, sequence: sequence})
}

func validSubmitLimits() bboltstor.JournalAdmissionLimits {
	return bboltstor.JournalAdmissionLimits{PerChatLimit: 128, GlobalLimit: 4096, MaxEntryBytes: 65536}
}

func submitRequest() SubmitRequest {
	return SubmitRequest{
		ChatID:            100,
		UUID:              "ep-1",
		Name:              "episode name",
		Content:           "episode content",
		SourceDescription: "test source",
		Actor:             bboltstor.JournalActor{Kind: "character", ID: "host-1"},
	}
}

func newTestSubmitter(t *testing.T, store JournalStore, notifier AdmissionNotifier) *Submitter {
	t.Helper()
	submitter, err := NewSubmitter(store, validSubmitLimits(), notifier)
	require.NoError(t, err)
	return submitter
}

func TestNewSubmitterValidatesLimits(t *testing.T) {
	cases := []struct {
		name   string
		limits bboltstor.JournalAdmissionLimits
	}{
		{"zero per-chat limit", bboltstor.JournalAdmissionLimits{PerChatLimit: 0, GlobalLimit: 4096, MaxEntryBytes: 65536}},
		{"negative per-chat limit", bboltstor.JournalAdmissionLimits{PerChatLimit: -1, GlobalLimit: 4096, MaxEntryBytes: 65536}},
		{"zero global limit", bboltstor.JournalAdmissionLimits{PerChatLimit: 128, GlobalLimit: 0, MaxEntryBytes: 65536}},
		{"negative global limit", bboltstor.JournalAdmissionLimits{PerChatLimit: 128, GlobalLimit: -1, MaxEntryBytes: 65536}},
		{"zero entry cap", bboltstor.JournalAdmissionLimits{PerChatLimit: 128, GlobalLimit: 4096, MaxEntryBytes: 0}},
		{"negative entry cap", bboltstor.JournalAdmissionLimits{PerChatLimit: 128, GlobalLimit: 4096, MaxEntryBytes: -1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := NewSubmitter(&fakeJournalStore{}, tc.limits, &recordingNotifier{})
			assert.Error(t, err)
		})
	}

	t.Run("valid limits with nil notifier become a no-op", func(t *testing.T) {
		store := &fakeJournalStore{admitSeq: 1}
		submitter, err := NewSubmitter(store, validSubmitLimits(), nil)
		require.NoError(t, err)

		result := submitter.Submit(t.Context(), submitRequest())

		assert.Equal(t, SubmitAccepted, result.Outcome)
		assert.Equal(t, uint64(1), result.Sequence)
		assert.Len(t, store.admitCalls, 1)
	})
}

func TestSubmitAccepted(t *testing.T) {
	t.Run("accepted maps uuid and sequence and notifies once", func(t *testing.T) {
		store := &fakeJournalStore{admitSeq: 7}
		notifier := &recordingNotifier{}
		submitter := newTestSubmitter(t, store, notifier)

		result := submitter.Submit(t.Context(), submitRequest())

		assert.Equal(t, SubmitAccepted, result.Outcome)
		assert.Equal(t, "ep-1", result.UUID)
		assert.Equal(t, uint64(7), result.Sequence)
		assert.NoError(t, result.Err)
		require.Len(t, notifier.calls, 1)
		assert.Equal(t, recordedAdmission{chatID: 100, uuid: "ep-1", sequence: 7}, notifier.calls[0])

		require.Len(t, store.admitCalls, 1)
		call := store.admitCalls[0]
		assert.Equal(t, int64(100), call.chatID)
		assert.Equal(t, "ep-1", call.adm.UUID)
		assert.Equal(t, "episode name", call.adm.Name)
		assert.Equal(t, "episode content", call.adm.Content)
		assert.Equal(t, "test source", call.adm.SourceDescription)
		assert.Equal(t, bboltstor.JournalActor{Kind: "character", ID: "host-1"}, call.adm.Actor)
		assert.Equal(t, validSubmitLimits(), call.limits)
		assert.False(t, call.now.IsZero())
		assert.Equal(t, time.UTC, call.now.Location(), "the reference time is stamped at Submit in UTC")
	})

	cases := []struct {
		name   string
		mutate func(*SubmitRequest)
	}{
		{"zero chat id", func(r *SubmitRequest) { r.ChatID = 0 }},
		{"empty uuid", func(r *SubmitRequest) { r.UUID = "" }},
		{"empty name", func(r *SubmitRequest) { r.Name = "" }},
		{"empty content", func(r *SubmitRequest) { r.Content = "" }},
		{"empty actor kind", func(r *SubmitRequest) { r.Actor.Kind = "" }},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("%s is refused before the store is called", tc.name), func(t *testing.T) {
			store := &fakeJournalStore{admitSeq: 7}
			notifier := &recordingNotifier{}
			submitter := newTestSubmitter(t, store, notifier)

			req := submitRequest()
			tc.mutate(&req)
			result := submitter.Submit(t.Context(), req)

			assert.Equal(t, SubmitNotAccepted, result.Outcome)
			assert.Error(t, result.Err)
			assert.NotEmpty(t, result.Err.Error(), "the message must be self-contained")
			assert.Empty(t, result.UUID)
			assert.Empty(t, store.admitCalls, "nothing may reach storage on a definite refusal")
			assert.Empty(t, notifier.calls)
		})
	}

	t.Run("canceled context is refused before the store is called", func(t *testing.T) {
		store := &fakeJournalStore{admitSeq: 7}
		notifier := &recordingNotifier{}
		submitter := newTestSubmitter(t, store, notifier)

		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		result := submitter.Submit(ctx, submitRequest())

		assert.Equal(t, SubmitNotAccepted, result.Outcome)
		assert.Error(t, result.Err)
		assert.Empty(t, store.admitCalls)
		assert.Empty(t, notifier.calls)
	})
}

// TestSubmitReferenceTimeAdmission pins the write-path clock split at the
// submit seam: a supplied reference crosses to the admission payload as
// the caller's event time, while the admission wall clock keeps feeding
// the lifecycle stamps; omission admits a nil reference untouched.
func TestSubmitReferenceTimeAdmission(t *testing.T) {
	backdated := time.Date(2024, 2, 3, 4, 5, 6, 789000, time.UTC)

	t.Run("supplied reference crosses to the admission payload", func(t *testing.T) {
		store := &fakeJournalStore{admitSeq: 3}
		submitter := newTestSubmitter(t, store, &recordingNotifier{})

		req := submitRequest()
		req.ReferenceTime = &backdated
		result := submitter.Submit(t.Context(), req)

		assert.Equal(t, SubmitAccepted, result.Outcome)
		require.Len(t, store.admitCalls, 1)
		call := store.admitCalls[0]
		require.NotNil(t, call.adm.ReferenceTime)
		assert.True(t, call.adm.ReferenceTime.Equal(backdated))
		require.False(t, call.now.IsZero())
		assert.False(t, call.now.Equal(backdated), "the admission wall clock stays independent of the reference")
	})

	t.Run("omission admits a nil reference", func(t *testing.T) {
		store := &fakeJournalStore{admitSeq: 3}
		submitter := newTestSubmitter(t, store, &recordingNotifier{})

		result := submitter.Submit(t.Context(), submitRequest())

		assert.Equal(t, SubmitAccepted, result.Outcome)
		require.Len(t, store.admitCalls, 1)
		call := store.admitCalls[0]
		assert.Nil(t, call.adm.ReferenceTime, "nil means admission stamps its own clock as the reference")
		assert.False(t, call.now.IsZero())
	})
}

func TestSubmitDefiniteRejection(t *testing.T) {
	cases := []struct {
		name string
		err  error
	}{
		{"per-chat quota full", &bboltstor.JournalQuotaFullError{ChatID: 100, PerChat: true, Retained: 128, Limit: 128}},
		{"global quota full", &bboltstor.JournalQuotaFullError{Retained: 4096, Limit: 4096}},
		{"chat blocked", &bboltstor.JournalChatBlockedError{ChatID: 100, Key: "nr-1", Cause: errors.New("row state is needs-reconciliation")}},
		{"entry too large", &bboltstor.JournalEntryTooLargeError{ChatID: 100, UUID: "ep-1", Size: 70000, Limit: 65536}},
		{"duplicate uuid", &bboltstor.JournalDuplicateUUIDError{ChatID: 100, UUID: "ep-1"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			store := &fakeJournalStore{admitErr: tc.err}
			notifier := &recordingNotifier{}
			submitter := newTestSubmitter(t, store, notifier)

			result := submitter.Submit(t.Context(), submitRequest())

			assert.Equal(t, SubmitNotAccepted, result.Outcome)
			assert.ErrorIs(t, result.Err, tc.err)
			assert.NotEmpty(t, result.Err.Error(), "the message must be self-contained")
			assert.Empty(t, result.UUID)
			assert.Empty(t, notifier.calls, "a refusal never signals scheduling")
		})
	}
}

func TestSubmitOutcomeUnknown(t *testing.T) {
	t.Run("unknown carries the uuid and never claims rejection or safe resubmission", func(t *testing.T) {
		store := &fakeJournalStore{admitSeq: 9, admitErr: &bboltstor.JournalCommitOutcomeUnknownError{ChatID: 100, Cause: errors.New("fsync failed after write")}}
		notifier := &recordingNotifier{}
		submitter := newTestSubmitter(t, store, notifier)

		result := submitter.Submit(t.Context(), submitRequest())

		assert.Equal(t, SubmitOutcomeUnknown, result.Outcome)
		assert.Equal(t, "ep-1", result.UUID)
		assert.Equal(t, uint64(9), result.Sequence, "the transaction allocated the sequence before the commit outcome turned unknown")
		require.Error(t, result.Err)
		assert.Contains(t, result.Err.Error(), "ep-1")
		assert.Contains(t, result.Err.Error(), "100")
		assert.Contains(t, result.Err.Error(), "fresh UUID")
		assert.NotContains(t, result.Err.Error(), "reject")
		assert.NotContains(t, result.Err.Error(), "safe to resubmit")
		assert.Empty(t, notifier.calls, "an unconfirmed commit never signals scheduling")
	})

	t.Run("cause text is bounded to 512 bytes with a truncation marker", func(t *testing.T) {
		longCause := errors.New(strings.Repeat("é", 300)) // 600 bytes
		store := &fakeJournalStore{admitErr: &bboltstor.JournalCommitOutcomeUnknownError{ChatID: 100, Cause: longCause}}
		submitter := newTestSubmitter(t, store, &recordingNotifier{})

		result := submitter.Submit(t.Context(), submitRequest())

		require.Error(t, result.Err)
		msg := result.Err.Error()
		assert.True(t, utf8.ValidString(msg))
		assert.Contains(t, msg, strings.Repeat("é", 249), "the content budget survives verbatim")
		assert.NotContains(t, msg, strings.Repeat("é", 250))
		assert.Contains(t, msg, "...[truncated]", "clipped cause text must end with the marker")
	})

	t.Run("truncation backs off to the enclosing rune", func(t *testing.T) {
		misaligned := fmt.Errorf("a%s", strings.Repeat("é", 300)) // 601 bytes
		store := &fakeJournalStore{admitErr: &bboltstor.JournalCommitOutcomeUnknownError{ChatID: 100, Cause: misaligned}}
		submitter := newTestSubmitter(t, store, &recordingNotifier{})

		result := submitter.Submit(t.Context(), submitRequest())

		require.Error(t, result.Err)
		msg := result.Err.Error()
		assert.True(t, utf8.ValidString(msg))
		assert.Contains(t, msg, fmt.Sprintf("a%s", strings.Repeat("é", 248)))
		assert.NotContains(t, msg, fmt.Sprintf("a%s", strings.Repeat("é", 249)))
	})
}

// unknownCommitStore injects the unknown-commit verdict over a real
// repository, for exactly the first admission; later admissions delegate
// unchanged so tests can submit ordinary follow-up work. durable=true
// delegates the admission so the row lands and the allocated sequence is
// real, then reports the commit outcome as unknown; durable=false writes
// nothing. onUnknown runs after the delegated admission lands, before the
// unknown verdict is returned (inside the unknown-commit window).
// failScan, when set, can fail or hold the per-chat journal scan the
// reconciliation reread uses, exercising the failing-reread and
// blocked-window paths.
type unknownCommitStore struct {
	JournalStore
	durable   bool
	injected  atomic.Bool
	onUnknown func(chatID int64, uuid string, seq uint64)
	failScan  func(chatID int64) error
}

func (u *unknownCommitStore) AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error) {
	if !u.injected.CompareAndSwap(false, true) {
		return u.JournalStore.AdmitJournalRow(chatID, adm, limits, now)
	}
	if !u.durable {
		return 0, &bboltstor.JournalCommitOutcomeUnknownError{ChatID: chatID, Cause: errors.New("injected: transaction never confirmed")}
	}
	seq, err := u.JournalStore.AdmitJournalRow(chatID, adm, limits, now)
	if err != nil {
		return seq, err
	}
	if u.onUnknown != nil {
		u.onUnknown(chatID, adm.UUID, seq)
	}
	return seq, &bboltstor.JournalCommitOutcomeUnknownError{ChatID: chatID, Cause: errors.New("injected: commit outcome unknown after write")}
}

func (u *unknownCommitStore) ForEachChatJournalRow(chatID int64, visit func(string, []byte) error) error {
	if u.failScan != nil {
		if err := u.failScan(chatID); err != nil {
			return err
		}
	}
	return u.JournalStore.ForEachChatJournalRow(chatID, visit)
}

// unknownCommitReq teaches the fake engine the episode's chat and builds
// one valid SubmitRequest for the service-level unknown-commit tests.
func unknownCommitReq(env *schedEnv, chatID int64, uuid string) SubmitRequest {
	env.chatOf[uuid] = chatID
	return SubmitRequest{
		ChatID:  chatID,
		UUID:    uuid,
		Name:    "episode name",
		Content: "episode content",
		Actor:   bboltstor.JournalActor{Kind: "character", ID: fmt.Sprintf("%d", chatID)},
	}
}

// newUnknownCommitEnv builds a started scheduler environment whose store
// injects the unknown-commit verdict.
func newUnknownCommitEnv(t *testing.T, store *unknownCommitStore) *schedEnv {
	t.Helper()
	env := newSchedEnv(t, fastCfg(2), func(inner JournalStore) JournalStore {
		store.JournalStore = inner
		return store
	})
	env.start()
	return env
}

func TestSubmitUnknownCommitAdoptsDurableRow(t *testing.T) {
	gate := make(chan struct{})
	store := &unknownCommitStore{
		durable:  true,
		failScan: func(int64) error { <-gate; return nil },
	}
	env := newUnknownCommitEnv(t, store)
	chat := int64(130)

	first := make(chan SubmitResult, 1)
	go func() { first <- env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-u")) }()

	// The barrier is installed before any durable read: while the reread
	// is held, the chat is blocked and a same-chat Submit is refused.
	env.await(func() bool { return env.sched.MutationsBlocked(chat) })
	refused := env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-u-2"))
	assert.Equal(t, SubmitNotAccepted, refused.Outcome)
	require.Error(t, refused.Err)
	assert.Contains(t, refused.Err.Error(), "blocked")

	close(gate)
	res := <-first
	assert.Equal(t, SubmitOutcomeUnknown, res.Outcome)
	assert.Equal(t, "ep-u", res.UUID)
	assert.Equal(t, uint64(1), res.Sequence)
	require.Error(t, res.Err)
	assert.NotContains(t, res.Err.Error(), "reject")
	assert.NotContains(t, res.Err.Error(), "safe to resubmit")
	assert.False(t, env.sched.MutationsBlocked(chat), "the conditional lift cleared the barrier after adoption")

	calls := env.settled(1)
	require.Len(t, calls, 1)
	assert.Equal(t, []string{"ep-u"}, env.eng.callUUIDs(), "the adopted row dispatches exactly once")
}

func TestSubmitUnknownCommitLaterSequencesWait(t *testing.T) {
	gate := make(chan struct{})
	store := &unknownCommitStore{
		durable:  true,
		failScan: func(int64) error { <-gate; return nil },
	}
	env := newUnknownCommitEnv(t, store)
	chat := int64(131)

	first := make(chan SubmitResult, 1)
	go func() { first <- env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-wait")) }()
	env.await(func() bool { return env.sched.MutationsBlocked(chat) })

	// While the reread is held the later same-chat sequence is refused.
	refused := env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-wait-2"))
	assert.Equal(t, SubmitNotAccepted, refused.Outcome)

	close(gate)
	res := <-first
	assert.Equal(t, SubmitOutcomeUnknown, res.Outcome)
	calls := env.settled(1)
	require.Len(t, calls, 1)
	assert.Equal(t, "ep-wait", calls[0].UUID, "the adopted row dispatches before any later sequence")

	// After the lift the chat accepts work again, and the later sequence
	// reaches the engine only behind the adopted row.
	accepted := env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-wait-2"))
	assert.Equal(t, SubmitAccepted, accepted.Outcome)
	calls = env.settled(2)
	require.Len(t, calls, 2)
	assert.Equal(t, []string{"ep-wait", "ep-wait-2"}, env.eng.callUUIDs())
}

func TestSubmitUnknownCommitDefiniteRejectionOnAbsentRow(t *testing.T) {
	store := &unknownCommitStore{durable: false}
	env := newUnknownCommitEnv(t, store)
	chat := int64(132)

	res := env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-absent"))

	assert.Equal(t, SubmitNotAccepted, res.Outcome)
	assert.Equal(t, "ep-absent", res.UUID)
	require.Error(t, res.Err)
	assert.Contains(t, res.Err.Error(), "no row was written")
	assert.Contains(t, res.Err.Error(), "cannot duplicate")
	assert.False(t, env.sched.MutationsBlocked(chat), "the confirmed-absent verdict lifts the step-one barrier")
	assert.Equal(t, 0, env.eng.callCount(), "an absent row never dispatches")
	_, err := env.store.GetJournalRow(chat, "ep-absent")
	assert.Error(t, err, "no row exists after the definite rejection")
}

func TestSubmitUnknownCommitFailedRereadRetainsBlock(t *testing.T) {
	store := &unknownCommitStore{
		durable:  true,
		failScan: func(int64) error { return errors.New("scripted reread failure") },
	}
	env := newUnknownCommitEnv(t, store)
	chat := int64(133)

	res := env.svc.Submit(t.Context(), unknownCommitReq(env, chat, "ep-fail"))

	assert.Equal(t, SubmitOutcomeUnknown, res.Outcome)
	assert.Equal(t, "ep-fail", res.UUID)
	require.Error(t, res.Err)
	assert.Contains(t, res.Err.Error(), "fresh UUID")
	assert.True(t, env.sched.MutationsBlocked(chat), "a failed reread keeps the chat blocked")
	time.Sleep(80 * time.Millisecond)
	assert.Equal(t, 0, env.eng.callCount(), "no adoption notify may dispatch while blocked")
	row := env.row(chat, "ep-fail")
	assert.Equal(t, bboltstor.JournalStatePending, row.State, "the durable row stays pending for the next startup scan")
}

func TestSubmitUnknownCommitCallerCancelCannotBlockAdoption(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	store := &unknownCommitStore{
		durable:   true,
		onUnknown: func(int64, string, uint64) { cancel() },
	}
	env := newUnknownCommitEnv(t, store)
	chat := int64(134)

	res := env.svc.Submit(ctx, unknownCommitReq(env, chat, "ep-cancel"))

	assert.Equal(t, SubmitOutcomeUnknown, res.Outcome)
	calls := env.settled(1)
	require.Len(t, calls, 1)
	assert.Equal(t, "ep-cancel", calls[0].UUID, "the reread runs under a service-owned context, so caller cancellation cannot prevent adoption")
}
