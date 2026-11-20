package bboltstor

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
	bbolterrors "go.etcd.io/bbolt/errors"
)

func testAdmission(uuid string) JournalAdmission {
	return JournalAdmission{
		UUID:              uuid,
		Name:              "episode name",
		Content:           "episode content",
		SourceDescription: "test source",
		Actor:             JournalActor{Kind: "character", ID: "host-1"},
	}
}

func admissionLimits(perChat, global, maxEntry int) JournalAdmissionLimits {
	return JournalAdmissionLimits{PerChatLimit: perChat, GlobalLimit: global, MaxEntryBytes: maxEntry}
}

func plantedJournalRow(chatID int64, uuid, state string) JournalRow {
	stamp := time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC)
	return JournalRow{
		Version:           JournalEntryVersion,
		UUID:              uuid,
		Group:             fmt.Sprintf("%d", chatID),
		Sequence:          11,
		Name:              "planted episode",
		Content:           "planted content",
		SourceDescription: "",
		ReferenceTime:     stamp,
		Actor:             JournalActor{Kind: "character", ID: fmt.Sprintf("%d", chatID)},
		State:             state,
		MutationStarted:   new(false),
		AttemptCount:      0,
		NextAttemptAt:     time.Time{},
		CreatedAt:         stamp,
		UpdatedAt:         stamp,
	}
}

func plantRawJournalRow(t *testing.T, repo *Repository, chatID int64, key string, value []byte) {
	t.Helper()
	require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
		bucket, err := journalBucket(tx, chatID, true)
		if err != nil {
			return err
		}
		return bucket.Put([]byte(key), value)
	}))
}

func countJournalRows(t *testing.T, repo *Repository, chatID int64) int {
	t.Helper()
	count := 0
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
		if root == nil {
			return nil
		}
		journal := root.Bucket([]byte(JournalBucketName))
		if journal == nil {
			return nil
		}
		return journal.ForEach(func(_, v []byte) error {
			if v != nil {
				count++
			}
			return nil
		})
	}))
	return count
}

func TestAdmitJournalRowCommitsPendingRow(t *testing.T) {
	now := time.Date(2026, 7, 8, 9, 10, 11, 123456789, time.FixedZone("skew", 3*3600))
	limits := admissionLimits(128, 4096, 65536)

	for _, tc := range []struct {
		name   string
		chatID int64
	}{
		{"positive chat id", 100},
		{"negative chat id", -200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			repo := openJournalTestRepo(t)

			seq, err := repo.AdmitJournalRow(tc.chatID, testAdmission("ep-1"), limits, now)
			require.NoError(t, err)
			assert.Equal(t, uint64(1), seq)

			row, err := repo.GetJournalRow(tc.chatID, "ep-1")
			require.NoError(t, err)
			assert.Equal(t, JournalEntryVersion, row.Version)
			assert.Equal(t, fmt.Sprintf("%d", tc.chatID), row.Group)
			assert.Equal(t, JournalStatePending, row.State)
			require.NotNil(t, row.MutationStarted)
			assert.False(t, *row.MutationStarted)
			assert.Equal(t, uint64(1), row.Sequence)
			assert.Equal(t, 0, row.AttemptCount)
			assert.True(t, row.NextAttemptAt.IsZero())
			assert.True(t, row.ReferenceTime.Equal(now.UTC()))
			assert.True(t, row.CreatedAt.Equal(now.UTC()))
			assert.True(t, row.UpdatedAt.Equal(now.UTC()))
			assert.Equal(t, "episode name", row.Name)
			assert.Equal(t, "episode content", row.Content)
			assert.Equal(t, "test source", row.SourceDescription)
			assert.Equal(t, JournalActor{Kind: "character", ID: "host-1"}, row.Actor)

			// The admission created the chat root holding only gmjournal.
			require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
				root := tx.Bucket(fmt.Appendf(nil, "%d", tc.chatID))
				require.NotNil(t, root)
				c := root.Cursor()
				k, v := c.First()
				assert.Equal(t, JournalBucketName, string(k))
				assert.Nil(t, v, "gmjournal must be a nested bucket, not a value")
				k, v = c.Next()
				assert.Nil(t, k)
				assert.Nil(t, v)
				return nil
			}))
		})
	}
}

func TestAdmitJournalRowSequenceConsecutiveNoGap(t *testing.T) {
	repo := openJournalTestRepo(t)
	limits := admissionLimits(128, 4096, 65536)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)
	const chatID int64 = 100
	const workers = 16

	seqs := make(chan uint64, workers)
	failures := make(chan error, workers)
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			seq, err := repo.AdmitJournalRow(chatID, testAdmission(fmt.Sprintf("ep-%02d", i)), limits, now)
			if err != nil {
				failures <- err
				return
			}
			seqs <- seq
		}(i)
	}
	wg.Wait()
	close(seqs)
	close(failures)
	for err := range failures {
		t.Error(err)
	}

	got := make([]uint64, 0, workers)
	for seq := range seqs {
		got = append(got, seq)
	}
	assert.Len(t, got, workers)
	slices.Sort(got)
	want := make([]uint64, workers)
	for i := range want {
		want[i] = uint64(i + 1)
	}
	assert.Equal(t, want, got, "committed sequences must be consecutive with no gap or reuse")
	assert.Equal(t, workers, countJournalRows(t, repo, chatID))

	// A second chat allocates sequences independently of the first.
	seq, err := repo.AdmitJournalRow(400, testAdmission("ep-400"), limits, now)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), seq)
}

func TestAdmitJournalRowSequenceNotReusedAfterDelete(t *testing.T) {
	repo := openJournalTestRepo(t)
	limits := admissionLimits(128, 4096, 65536)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)

	for i := 1; i <= 3; i++ {
		_, err := repo.AdmitJournalRow(100, testAdmission(fmt.Sprintf("ep-%d", i)), limits, now)
		require.NoError(t, err)
	}
	for i := 1; i <= 3; i++ {
		require.NoError(t, repo.DeleteJournalRow(100, fmt.Sprintf("ep-%d", i)))
	}

	seq, err := repo.AdmitJournalRow(100, testAdmission("ep-4"), limits, now)
	require.NoError(t, err)
	assert.Equal(t, uint64(4), seq, "the bucket sequence must outlive deleted keys")
}

func TestAdmitJournalRowPerChatQuota(t *testing.T) {
	repo := openJournalTestRepo(t)
	limits := admissionLimits(4, 4096, 65536)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)

	for i := 1; i <= 4; i++ {
		seq, err := repo.AdmitJournalRow(100, testAdmission(fmt.Sprintf("ep-%d", i)), limits, now)
		require.NoError(t, err)
		assert.Equal(t, uint64(i), seq)
	}
	before := make(map[string][]byte)
	for i := 1; i <= 4; i++ {
		key := fmt.Sprintf("ep-%d", i)
		before[key] = readJournalRaw(t, repo, 100, key)
	}

	_, err := repo.AdmitJournalRow(100, testAdmission("ep-5"), limits, now)
	quotaErr := &JournalQuotaFullError{}
	require.ErrorAs(t, err, &quotaErr)
	assert.True(t, quotaErr.PerChat)
	assert.Equal(t, 4, quotaErr.Retained)
	assert.Equal(t, 4, quotaErr.Limit)
	assert.Equal(t, 4, countJournalRows(t, repo, 100), "no fifth row was written")
	for i := 1; i <= 4; i++ {
		key := fmt.Sprintf("ep-%d", i)
		assert.Equal(t, before[key], readJournalRaw(t, repo, 100, key), "retained rows must be untouched and nothing evicted")
	}
}

func TestAdmitJournalRowGlobalQuotaCountsCorrupt(t *testing.T) {
	repo := openJournalTestRepo(t)
	limits := admissionLimits(128, 4, 65536)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)

	for i := 1; i <= 3; i++ {
		_, err := repo.AdmitJournalRow(100, testAdmission(fmt.Sprintf("ep-%d", i)), limits, now)
		require.NoError(t, err)
	}
	plantRawJournalRow(t, repo, 400, "garbage", []byte("definitely not json"))
	garbageBefore := readJournalRaw(t, repo, 400, "garbage")

	_, err := repo.AdmitJournalRow(100, testAdmission("ep-4"), limits, now)
	quotaErr := &JournalQuotaFullError{}
	require.ErrorAs(t, err, &quotaErr)
	assert.False(t, quotaErr.PerChat)
	assert.Equal(t, 4, quotaErr.Retained, "the corrupt row in another chat counts toward the global limit")
	assert.Equal(t, 4, quotaErr.Limit)
	assert.Equal(t, 3, countJournalRows(t, repo, 100), "no fourth row was written in the clean chat")
	assert.Equal(t, 1, countJournalRows(t, repo, 400), "the corrupt row stays the only row of the other chat")
	assert.Equal(t, garbageBefore, readJournalRaw(t, repo, 400, "garbage"), "corrupt bytes are preserved")
}

func TestAdmitJournalRowBlockedChat(t *testing.T) {
	limits := admissionLimits(128, 4096, 65536)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)

	t.Run("corrupt row blocks its chat", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		plantRawJournalRow(t, repo, 100, "corrupt-key", []byte("{not json"))
		rawBefore := readJournalRaw(t, repo, 100, "corrupt-key")

		_, err := repo.AdmitJournalRow(100, testAdmission("ep-new"), limits, now)
		blocked := &JournalChatBlockedError{}
		require.ErrorAs(t, err, &blocked)
		assert.Equal(t, int64(100), blocked.ChatID)
		assert.Equal(t, "corrupt-key", blocked.Key)
		corrupt := &CorruptJournalRowError{}
		assert.ErrorAs(t, blocked.Cause, &corrupt)
		assert.Equal(t, 1, countJournalRows(t, repo, 100), "no row was written")
		assert.Equal(t, rawBefore, readJournalRaw(t, repo, 100, "corrupt-key"))
	})

	t.Run("unknown version row blocks its chat", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		plantRawJournalRow(t, repo, 100, "future-key", []byte(`{"version":99,"uuid":"future"}`))
		rawBefore := readJournalRaw(t, repo, 100, "future-key")

		_, err := repo.AdmitJournalRow(100, testAdmission("ep-new"), limits, now)
		blocked := &JournalChatBlockedError{}
		require.ErrorAs(t, err, &blocked)
		assert.Equal(t, "future-key", blocked.Key)
		unknown := &UnknownJournalRowVersionError{}
		assert.ErrorAs(t, blocked.Cause, &unknown)
		assert.Equal(t, 1, countJournalRows(t, repo, 100), "no row was written")
		assert.Equal(t, rawBefore, readJournalRaw(t, repo, 100, "future-key"))
	})

	t.Run("group mismatch row blocks its chat", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		encoded, err := EncodeJournalRow(plantedJournalRow(999, "misplaced", JournalStatePending))
		require.NoError(t, err)
		plantRawJournalRow(t, repo, 100, "misplaced", encoded)
		rawBefore := readJournalRaw(t, repo, 100, "misplaced")

		_, err = repo.AdmitJournalRow(100, testAdmission("ep-new"), limits, now)
		blocked := &JournalChatBlockedError{}
		require.ErrorAs(t, err, &blocked)
		assert.Equal(t, "misplaced", blocked.Key)
		assert.Contains(t, blocked.Cause.Error(), "999")
		assert.Equal(t, 1, countJournalRows(t, repo, 100), "no row was written")
		assert.Equal(t, rawBefore, readJournalRaw(t, repo, 100, "misplaced"))
	})

	t.Run("needs-reconciliation row blocks its chat", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		encoded, err := EncodeJournalRow(plantedJournalRow(100, "nr-1", JournalStateNeedsReconciliation))
		require.NoError(t, err)
		plantRawJournalRow(t, repo, 100, "nr-1", encoded)
		rawBefore := readJournalRaw(t, repo, 100, "nr-1")

		_, err = repo.AdmitJournalRow(100, testAdmission("ep-new"), limits, now)
		blocked := &JournalChatBlockedError{}
		require.ErrorAs(t, err, &blocked)
		assert.Equal(t, "nr-1", blocked.Key)
		assert.Contains(t, blocked.Cause.Error(), JournalStateNeedsReconciliation)
		assert.Equal(t, 1, countJournalRows(t, repo, 100), "no row was written")
		assert.Equal(t, rawBefore, readJournalRaw(t, repo, 100, "nr-1"))
	})

	t.Run("healthy states do not block", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		states := []string{JournalStatePending, JournalStateInFlight, JournalStateCompletedCleanup, JournalStateFailed}
		for i, state := range states {
			encoded, err := EncodeJournalRow(plantedJournalRow(100, fmt.Sprintf("healthy-%d", i), state))
			require.NoError(t, err)
			plantRawJournalRow(t, repo, 100, fmt.Sprintf("healthy-%d", i), encoded)
		}

		seq, err := repo.AdmitJournalRow(100, testAdmission("ep-new"), limits, now)
		require.NoError(t, err)
		assert.Equal(t, uint64(1), seq)
		assert.Equal(t, len(states)+1, countJournalRows(t, repo, 100))
	})

	t.Run("corrupt row in another chat does not block", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		plantRawJournalRow(t, repo, 400, "garbage", []byte("{not json"))

		seq, err := repo.AdmitJournalRow(100, testAdmission("ep-new"), limits, now)
		require.NoError(t, err)
		assert.Equal(t, uint64(1), seq, "other chats continue")
	})
}

func TestAdmitJournalRowEntryTooLarge(t *testing.T) {
	repo := openJournalTestRepo(t)
	limits := admissionLimits(128, 4096, 256)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)

	adm := testAdmission("ep-big")
	adm.Content = strings.Repeat("x", 512)

	// The cap measures the whole encoded row, sequence included, exactly
	// as it would be written.
	expected := JournalRow{
		Version:           JournalEntryVersion,
		UUID:              "ep-big",
		Group:             "100",
		Sequence:          1,
		Name:              adm.Name,
		Content:           adm.Content,
		SourceDescription: adm.SourceDescription,
		ReferenceTime:     now.UTC(),
		Actor:             adm.Actor,
		State:             JournalStatePending,
		MutationStarted:   new(false),
		AttemptCount:      0,
		NextAttemptAt:     time.Time{},
		CreatedAt:         now.UTC(),
		UpdatedAt:         now.UTC(),
	}
	encoded, err := EncodeJournalRow(expected)
	require.NoError(t, err)

	_, err = repo.AdmitJournalRow(100, adm, limits, now)
	tooLarge := &JournalEntryTooLargeError{}
	require.ErrorAs(t, err, &tooLarge)
	assert.Equal(t, len(encoded), tooLarge.Size)
	assert.Equal(t, 256, tooLarge.Limit)

	// The rollback removed even the bucket creation: nothing was written.
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		assert.Nil(t, tx.Bucket(fmt.Appendf(nil, "%d", int64(100))))
		return nil
	}))
}

func TestAdmitJournalRowDuplicateUUID(t *testing.T) {
	repo := openJournalTestRepo(t)
	limits := admissionLimits(128, 4096, 65536)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)

	seq, err := repo.AdmitJournalRow(100, testAdmission("ep-1"), limits, now)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), seq)
	original := readJournalRaw(t, repo, 100, "ep-1")

	second := testAdmission("ep-1")
	second.Content = "different content entirely"
	_, err = repo.AdmitJournalRow(100, second, limits, now)
	dup := &JournalDuplicateUUIDError{}
	require.ErrorAs(t, err, &dup)
	assert.Equal(t, int64(100), dup.ChatID)
	assert.Equal(t, "ep-1", dup.UUID)
	assert.Equal(t, original, readJournalRaw(t, repo, 100, "ep-1"), "the retained row must not be overwritten")
	assert.Equal(t, 1, countJournalRows(t, repo, 100))
}

// TestAdmitJournalRowSuppliedReference pins the four-clock split at the
// storage seam: a supplied reference becomes the row reference while the
// lifecycle stamps keep the admission clock, and the microsecond-aligned
// value round-trips through the codec unchanged.
func TestAdmitJournalRowSuppliedReference(t *testing.T) {
	repo := openJournalTestRepo(t)
	limits := admissionLimits(128, 4096, 65536)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)
	backdated := time.Date(2024, 12, 31, 23, 59, 58, 123456000, time.UTC)

	adm := testAdmission("ep-ref")
	adm.ReferenceTime = &backdated
	seq, err := repo.AdmitJournalRow(100, adm, limits, now)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), seq)

	row, err := repo.GetJournalRow(100, "ep-ref")
	require.NoError(t, err)
	assert.True(t, row.ReferenceTime.Equal(backdated), "the supplied reference survives distinctly from the lifecycle stamps")
	assert.True(t, row.CreatedAt.Equal(now), "CreatedAt keeps the admission wall clock")
	assert.True(t, row.UpdatedAt.Equal(now), "UpdatedAt keeps the admission wall clock")

	encoded, err := EncodeJournalRow(row)
	require.NoError(t, err)
	decoded, err := DecodeJournalRow("ep-ref", encoded)
	require.NoError(t, err)
	assert.True(t, decoded.ReferenceTime.Equal(backdated), "the reference round-trips through the codec")
	assert.Zero(t, decoded.ReferenceTime.Nanosecond()%int(time.Microsecond), "a microsecond-aligned value round-trips unchanged")
	assert.True(t, decoded.CreatedAt.Equal(now))
}

// TestAdmitJournalRowOmittedReferenceKeepsNow pins the omission contract:
// a nil admission reference keeps today's behavior — the row reference is
// the admission clock, byte-identical to the pre-change admission.
func TestAdmitJournalRowOmittedReferenceKeepsNow(t *testing.T) {
	repo := openJournalTestRepo(t)
	limits := admissionLimits(128, 4096, 65536)
	now := time.Date(2026, 7, 8, 9, 10, 11, 0, time.UTC)

	seq, err := repo.AdmitJournalRow(100, testAdmission("ep-now"), limits, now)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), seq)

	row, err := repo.GetJournalRow(100, "ep-now")
	require.NoError(t, err)
	assert.True(t, row.ReferenceTime.Equal(now), "omission preserves the admission-time reference")
	assert.True(t, row.CreatedAt.Equal(now))
	assert.True(t, row.UpdatedAt.Equal(now))
}

func TestClassifyAdmissionUpdate(t *testing.T) {
	fnErr := &JournalQuotaFullError{ChatID: 100, PerChat: true, Retained: 128, Limit: 128}

	cases := []struct {
		name      string
		fnErr     error
		updateErr error
		check     func(t *testing.T, err error)
	}{
		{"committed cleanly", nil, nil, func(t *testing.T, err error) {
			assert.NoError(t, err)
		}},
		{"function failure is returned verbatim", fnErr, fnErr, func(t *testing.T, err error) {
			assert.Same(t, fnErr, err)
		}},
		{"database not open is a definite did-not-start refusal", nil, bbolterrors.ErrDatabaseNotOpen, func(t *testing.T, err error) {
			assert.ErrorIs(t, err, bbolterrors.ErrDatabaseNotOpen)
			assert.Contains(t, err.Error(), "did not start")
			var unknown *JournalCommitOutcomeUnknownError
			assert.NotErrorAs(t, err, &unknown)
		}},
		{"read-only database is a definite did-not-start refusal", nil, bbolterrors.ErrDatabaseReadOnly, func(t *testing.T, err error) {
			assert.ErrorIs(t, err, bbolterrors.ErrDatabaseReadOnly)
			assert.Contains(t, err.Error(), "did not start")
			var unknown *JournalCommitOutcomeUnknownError
			assert.NotErrorAs(t, err, &unknown)
		}},
		{"commit-phase failure is outcome-unknown", nil, errors.New("fsync failed"), func(t *testing.T, err error) {
			unknown := &JournalCommitOutcomeUnknownError{}
			require.ErrorAs(t, err, &unknown)
			assert.Equal(t, int64(100), unknown.ChatID)
			assert.Equal(t, "fsync failed", unknown.Cause.Error())
			assert.ErrorIs(t, err, unknown.Cause)
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tc.check(t, classifyAdmissionUpdate(100, tc.fnErr, tc.updateErr))
		})
	}
}
