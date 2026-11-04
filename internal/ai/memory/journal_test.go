package memory

import (
	"errors"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

func scanTestRow(chatID int64, uuid string) bboltstor.JournalRow {
	return bboltstor.JournalRow{
		Version:           bboltstor.JournalEntryVersion,
		UUID:              uuid,
		Group:             fmt.Sprintf("%d", chatID),
		Sequence:          11,
		Name:              "episode name",
		Content:           "episode content",
		SourceDescription: "",
		ReferenceTime:     time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC),
		Actor:             bboltstor.JournalActor{Kind: "character", ID: fmt.Sprintf("%d", chatID)},
		State:             bboltstor.JournalStatePending,
		MutationStarted:   new(false),
		AttemptCount:      0,
		NextAttemptAt:     time.Time{},
		CreatedAt:         time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC),
		UpdatedAt:         time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC),
	}
}

func openScanTestRepo(t *testing.T) (*bboltstor.Repository, string) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "scan.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	return repo, dbPath
}

func readScanRaw(t *testing.T, repo *bboltstor.Repository, chatID int64, key string) []byte {
	t.Helper()
	var raw []byte
	require.NoError(t, repo.GetDB().View(func(tx *bbolt.Tx) error {
		root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
		if root == nil {
			return nil
		}
		journal := root.Bucket([]byte(bboltstor.JournalBucketName))
		if journal == nil {
			return nil
		}
		if v := journal.Get([]byte(key)); v != nil {
			raw = append([]byte(nil), v...)
		}
		return nil
	}))
	return raw
}

func TestScanJournalClassification(t *testing.T) {
	repo, dbPath := openScanTestRepo(t)

	// Two valid rows whose group matches their outer bucket, plus a second
	// valid chat so decoded classification is proven per chat.
	require.NoError(t, repo.InitJournalBucket(100))
	require.NoError(t, repo.PutJournalRow(100, scanTestRow(100, "ep-1")))
	row2 := scanTestRow(100, "ep-2")
	row2.Sequence = 12
	require.NoError(t, repo.PutJournalRow(100, row2))
	require.NoError(t, repo.InitJournalBucket(400))
	require.NoError(t, repo.PutJournalRow(400, scanTestRow(400, "ep-400")))

	// A decodable row stored under a bucket that does not match its group.
	require.NoError(t, repo.InitJournalBucket(200))
	require.NoError(t, repo.PutJournalRow(200, scanTestRow(100, "ep-misplaced")))

	// A garbage row planted directly into the journal bucket.
	require.NoError(t, repo.InitJournalBucket(300))
	garbage := []byte(`{"version":1,"uuid":`)
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		journal := tx.Bucket([]byte("300")).Bucket([]byte(bboltstor.JournalBucketName))
		return journal.Put([]byte("ep-garbage"), garbage)
	}))

	garbageBefore := readScanRaw(t, repo, 300, "ep-garbage")
	require.Equal(t, garbage, garbageBefore)

	var records []ScanRecord
	require.NoError(t, ScanJournal(repo, func(record ScanRecord) error {
		records = append(records, record)
		return nil
	}))
	require.Len(t, records, 5)

	byChat := map[int64][]ScanRecord{}
	for _, record := range records {
		byChat[record.ChatID] = append(byChat[record.ChatID], record)
	}

	decoded := byChat[100]
	require.Len(t, decoded, 2)
	for _, record := range decoded {
		assert.Equal(t, ScanDecoded, record.Kind)
		require.NotNil(t, record.Row)
		assert.Equal(t, "100", record.Row.Group)
		assert.NoError(t, record.Err)
		assert.Contains(t, []string{"ep-1", "ep-2"}, record.Key)
		assert.Contains(t, string(record.Raw), fmt.Sprintf("%q", record.Key))
	}

	decoded400 := byChat[400]
	require.Len(t, decoded400, 1)
	assert.Equal(t, ScanDecoded, decoded400[0].Kind)
	require.NotNil(t, decoded400[0].Row)
	assert.Equal(t, "400", decoded400[0].Row.Group)

	mismatch := byChat[200]
	require.Len(t, mismatch, 1)
	assert.Equal(t, ScanGroupMismatch, mismatch[0].Kind)
	assert.Equal(t, "ep-misplaced", mismatch[0].Key)
	require.NotNil(t, mismatch[0].Row, "mismatch records carry the decoded row")
	assert.Equal(t, "100", mismatch[0].Row.Group)
	require.Error(t, mismatch[0].Err)
	assert.Contains(t, mismatch[0].Err.Error(), "100")
	assert.Contains(t, mismatch[0].Err.Error(), "200")

	corrupt := byChat[300]
	require.Len(t, corrupt, 1)
	assert.Equal(t, ScanCorrupt, corrupt[0].Kind)
	assert.Equal(t, "ep-garbage", corrupt[0].Key)
	assert.Nil(t, corrupt[0].Row)
	corruptErr, ok := errors.AsType[*bboltstor.CorruptJournalRowError](corrupt[0].Err)
	require.True(t, ok, "expected *bboltstor.CorruptJournalRowError, got %T", corrupt[0].Err)
	assert.Equal(t, "ep-garbage", corruptErr.Key)

	// The scan never writes: garbage bytes are byte-identical afterwards.
	assert.Equal(t, garbageBefore, readScanRaw(t, repo, 300, "ep-garbage"))

	repo.Close()

	// Records stay valid after the database is closed: Raw is a copy of
	// the mmap bytes, not a view into them.
	assert.Equal(t, garbageBefore, corrupt[0].Raw)
	assert.Contains(t, string(decoded[0].Raw), "ep-1")

	// The stored bytes survived on disk untouched.
	reopened, err := bboltstor.OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	defer reopened.Close()
	assert.Equal(t, garbageBefore, readScanRaw(t, reopened, 300, "ep-garbage"))
}

func TestScanJournalStreamingContract(t *testing.T) {
	t.Run("visit error aborts scan unchanged", func(t *testing.T) {
		repo, _ := openScanTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(100))
		require.NoError(t, repo.PutJournalRow(100, scanTestRow(100, "ep-1")))
		require.NoError(t, repo.PutJournalRow(100, scanTestRow(100, "ep-2")))

		abortErr := errors.New("consumer stopped")
		visits := 0
		err := ScanJournal(repo, func(ScanRecord) error {
			visits++
			return abortErr
		})
		assert.ErrorIs(t, err, abortErr)
		assert.Equal(t, 1, visits, "scan must stop after the first visit error")
	})

	t.Run("collect all records then inspect after close", func(t *testing.T) {
		repo, _ := openScanTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(100))
		for _, uuid := range []string{"ep-1", "ep-2", "ep-3"} {
			require.NoError(t, repo.PutJournalRow(100, scanTestRow(100, uuid)))
		}

		// The scan is callback-based and returns no row slice: records are
		// retained by the consumer, proving the Raw copy is owned by the
		// record rather than by bbolt's mmap.
		var records []ScanRecord
		require.NoError(t, ScanJournal(repo, func(record ScanRecord) error {
			records = append(records, record)
			return nil
		}))
		require.Len(t, records, 3)

		repo.Close()

		for _, record := range records {
			assert.Equal(t, ScanDecoded, record.Kind)
			assert.NotNil(t, record.Row)
			assert.NotEmpty(t, record.Raw)
			assert.Contains(t, string(record.Raw), fmt.Sprintf("%q", record.Key))
		}
	})
}

// setJournalSequence parks the chat's admission sequence counter so the
// next admitted row allocates seq+1. Rows seeded through PutJournalRow
// never advance the counter themselves, so tests mixing seeded rows with
// real admissions must align it to keep every retained sequence unique.
func setJournalSequence(t *testing.T, repo *bboltstor.Repository, chatID int64, seq uint64) {
	t.Helper()
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
		if root == nil {
			return nil
		}
		journal := root.Bucket([]byte(bboltstor.JournalBucketName))
		if journal == nil {
			return nil
		}
		return journal.SetSequence(seq)
	}))
}

func TestJournalStoreForEachChatJournalRowScopedThroughInterface(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	require.NoError(t, repo.InitJournalBucket(100))
	require.NoError(t, repo.PutJournalRow(100, scanTestRow(100, "ep-1")))
	require.NoError(t, repo.PutJournalRow(100, scanTestRow(100, "ep-2")))
	require.NoError(t, repo.InitJournalBucket(400))
	require.NoError(t, repo.PutJournalRow(400, scanTestRow(400, "ep-400")))

	var store JournalStore = repo
	var keys []string
	require.NoError(t, store.ForEachChatJournalRow(100, func(key string, raw []byte) error {
		assert.NotNil(t, raw)
		keys = append(keys, key)
		return nil
	}))

	repo.Close()
	assert.Equal(t, []string{"ep-1", "ep-2"}, keys, "the interface-level scan is scoped to one chat and visits its rows in UUID byte order")
}
