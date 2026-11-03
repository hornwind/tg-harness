package memory

import (
	"context"
	"errors"
	"fmt"
	"strings"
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
// and returns the configured pair.
type fakeJournalStore struct {
	admitCalls []admitCall
	admitSeq   uint64
	admitErr   error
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

func (f *fakeJournalStore) AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error) {
	f.admitCalls = append(f.admitCalls, admitCall{chatID: chatID, adm: adm, limits: limits, now: now})
	return f.admitSeq, f.admitErr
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
		store := &fakeJournalStore{admitErr: &bboltstor.JournalCommitOutcomeUnknownError{ChatID: 100, Cause: errors.New("fsync failed after write")}}
		notifier := &recordingNotifier{}
		submitter := newTestSubmitter(t, store, notifier)

		result := submitter.Submit(t.Context(), submitRequest())

		assert.Equal(t, SubmitOutcomeUnknown, result.Outcome)
		assert.Equal(t, "ep-1", result.UUID)
		assert.Equal(t, uint64(0), result.Sequence)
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
