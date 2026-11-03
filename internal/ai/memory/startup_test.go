package memory

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

const matrixChatID = int64(301)

// matrixSentinelContent rides in every matrix row's Content field: no
// decision reason may ever leak it.
const matrixSentinelContent = "MATRIX-EPISODE-CONTENT"

const sentinelEpisodeText = "SECRET-EPISODE-TEXT"

var (
	matrixMarkerFalse = new(false)
	matrixMarkerTrue  = new(true)
)

func matrixRow(state string, marker *bool) bboltstor.JournalRow {
	row := scanTestRow(matrixChatID, "ep-matrix")
	row.State = state
	row.MutationStarted = marker
	row.Content = matrixSentinelContent
	return row
}

func decodedRecord(state string, marker *bool) ScanRecord {
	row := matrixRow(state, marker)
	return ScanRecord{ChatID: matrixChatID, Key: row.UUID, Row: &row, Kind: ScanDecoded}
}

func corruptRecord(err error) ScanRecord {
	return ScanRecord{ChatID: matrixChatID, Key: "ep-corrupt", Kind: ScanCorrupt, Err: err}
}

// inflightFalseWithAttempts pins the interpretation that prior attempts
// alone never quarantine an in-flight false row: an attempt that crossed
// the mutation boundary would have left the marker true, and a true marker
// is never reset.
func inflightFalseWithAttempts(attempts int) ScanRecord {
	row := matrixRow(bboltstor.JournalStateInFlight, matrixMarkerFalse)
	row.AttemptCount = attempts
	return ScanRecord{ChatID: matrixChatID, Key: row.UUID, Row: &row, Kind: ScanDecoded}
}

func TestClassifyStartupMatrix(t *testing.T) {
	mismatch := matrixRow(bboltstor.JournalStatePending, matrixMarkerFalse)
	mismatch.Group = "456"
	cases := []struct {
		name           string
		rec            ScanRecord
		action         StartupAction
		reasonContains []string
	}{
		{"matrix/M01_pending_false", decodedRecord(bboltstor.JournalStatePending, matrixMarkerFalse), StartupActionPending, []string{"pending", "false"}},
		{"matrix/M02_pending_true", decodedRecord(bboltstor.JournalStatePending, matrixMarkerTrue), StartupActionCorruptBlocked, []string{"pending", "true"}},
		{"matrix/M03_pending_absent", decodedRecord(bboltstor.JournalStatePending, nil), StartupActionCorruptBlocked, []string{"pending", "absent"}},
		{"matrix/M04_failed_false", decodedRecord(bboltstor.JournalStateFailed, matrixMarkerFalse), StartupActionRetainFailed, []string{"failed", "false"}},
		{"matrix/M05_failed_true", decodedRecord(bboltstor.JournalStateFailed, matrixMarkerTrue), StartupActionCorruptBlocked, []string{"failed", "true"}},
		{"matrix/M06_failed_absent", decodedRecord(bboltstor.JournalStateFailed, nil), StartupActionCorruptBlocked, []string{"failed", "absent"}},
		{"matrix/M07_inflight_false_pending", decodedRecord(bboltstor.JournalStateInFlight, matrixMarkerFalse), StartupActionPending, []string{"in-flight", "false"}},
		{"matrix/M07_inflight_false_prior_attempts", inflightFalseWithAttempts(2), StartupActionPending, []string{"in-flight", "false"}},
		{"matrix/M08_inflight_true", decodedRecord(bboltstor.JournalStateInFlight, matrixMarkerTrue), StartupActionRetainReconciliation, []string{"in-flight", "true"}},
		{"matrix/M09_inflight_absent", decodedRecord(bboltstor.JournalStateInFlight, nil), StartupActionRetainReconciliation, []string{"in-flight", "absent"}},
		{"matrix/M10_completed_true", decodedRecord(bboltstor.JournalStateCompletedCleanup, matrixMarkerTrue), StartupActionDeleteCompletedCleanup, []string{"completed-cleanup", "true"}},
		{"matrix/M11_completed_false", decodedRecord(bboltstor.JournalStateCompletedCleanup, matrixMarkerFalse), StartupActionCorruptBlocked, []string{"completed-cleanup", "false"}},
		{"matrix/M12_completed_absent", decodedRecord(bboltstor.JournalStateCompletedCleanup, nil), StartupActionCorruptBlocked, []string{"completed-cleanup", "absent"}},
		{"matrix/M13_recon_false", decodedRecord(bboltstor.JournalStateNeedsReconciliation, matrixMarkerFalse), StartupActionRetainReconciliation, []string{"needs-reconciliation", "false"}},
		{"matrix/M14_recon_true", decodedRecord(bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue), StartupActionRetainReconciliation, []string{"needs-reconciliation", "true"}},
		{"matrix/M15_recon_absent", decodedRecord(bboltstor.JournalStateNeedsReconciliation, nil), StartupActionRetainReconciliation, []string{"needs-reconciliation", "absent"}},
		{"matrix/M16_corrupt_unknown_version", corruptRecord(&bboltstor.UnknownJournalRowVersionError{Key: "ep-corrupt", Version: 99}), StartupActionCorruptBlocked, []string{"99", "version"}},
		{"matrix/M17_corrupt_structural", corruptRecord(&bboltstor.CorruptJournalRowError{Key: "ep-corrupt", Version: new(1), Sequence: new(uint64(7)), Reason: "required field \"uuid\" is missing or empty"}), StartupActionCorruptBlocked, []string{"corrupt"}},
		{"matrix/M18_group_mismatch", ScanRecord{ChatID: matrixChatID, Key: mismatch.UUID, Row: &mismatch, Kind: ScanGroupMismatch, Err: fmt.Errorf("group mismatch")}, StartupActionGroupMismatchBlocked, []string{"456", "301"}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			decision := ClassifyStartupRecord(matrixChatID, tc.rec)
			assert.Equal(t, tc.action, decision.Action)
			assert.Equal(t, matrixChatID, decision.ChatID)
			for _, fragment := range tc.reasonContains {
				assert.Contains(t, decision.Reason, fragment)
			}
			assert.NotContains(t, decision.Reason, matrixSentinelContent, "reasons never carry episode content")
		})
	}
}

// putStartupRow stores one valid current-version row in the given state
// with an explicit marker under the chosen durable sequence.
func putStartupRow(t *testing.T, repo *bboltstor.Repository, chatID int64, uuid, state string, marker *bool, sequence uint64) {
	t.Helper()
	row := scanTestRow(chatID, uuid)
	row.State = state
	row.MutationStarted = marker
	row.Sequence = sequence
	require.NoError(t, repo.InitJournalBucket(chatID))
	require.NoError(t, repo.PutJournalRow(chatID, row))
}

func TestRunStartupScanBucketFilter(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	defer repo.Close()

	// No chatType keys exist anywhere: a chat bucket is scanned without
	// any marker dependency.
	putStartupRow(t, repo, 123, "ep-123", bboltstor.JournalStatePending, matrixMarkerFalse, 1)
	putStartupRow(t, repo, -1001234567890, "ep-neg", bboltstor.JournalStatePending, matrixMarkerFalse, 1)

	// Non-chat and noncanonical top-level buckets, each carrying a decoy
	// gmjournal row that must never be visited.
	decoys := []string{"0", "007", "+5", "abc", "tool_summaries"}
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		for _, name := range decoys {
			root, err := tx.CreateBucketIfNotExists([]byte(name))
			if err != nil {
				return err
			}
			journal, err := root.CreateBucketIfNotExists([]byte(bboltstor.JournalBucketName))
			if err != nil {
				return err
			}
			if err := journal.Put([]byte(fmt.Sprintf("ep-decoy-%s", name)), []byte(`{"version":1}`)); err != nil {
				return err
			}
		}
		return nil
	}))

	result, err := RunStartupScan(t.Context(), repo)
	require.NoError(t, err)
	require.Len(t, result.Chats, 2)
	assert.Contains(t, result.Chats, int64(123))
	assert.Contains(t, result.Chats, int64(-1001234567890))
}

func TestRunStartupScanPerChatAggregation(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	defer repo.Close()

	chatA, chatB, chatC := int64(501), int64(502), int64(503)
	putStartupRow(t, repo, chatA, "ep-a-failed", bboltstor.JournalStateFailed, matrixMarkerFalse, 1)
	putStartupRow(t, repo, chatA, "ep-a-pending", bboltstor.JournalStatePending, matrixMarkerFalse, 2)
	putStartupRow(t, repo, chatB, "ep-b-pending", bboltstor.JournalStatePending, matrixMarkerFalse, 1)
	putStartupRow(t, repo, chatB, "ep-b-recon", bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue, 2)
	// Planted in reverse UUID order relative to sequence.
	putStartupRow(t, repo, chatC, "ep-c-seq3", bboltstor.JournalStatePending, matrixMarkerFalse, 3)
	putStartupRow(t, repo, chatC, "ep-c-seq1", bboltstor.JournalStatePending, matrixMarkerFalse, 1)

	result, err := RunStartupScan(t.Context(), repo)
	require.NoError(t, err)

	a := result.Chats[chatA]
	require.NotNil(t, a)
	assert.False(t, a.Blocked, "a failed row does not block its chat")
	require.Len(t, a.PendingRows, 1)
	assert.Equal(t, uint64(2), a.PendingRows[0].Sequence)
	require.Len(t, a.Failed, 1)
	assert.Equal(t, "ep-a-failed", a.Failed[0].Key)

	b := result.Chats[chatB]
	require.NotNil(t, b)
	assert.True(t, b.Blocked, "a needs-reconciliation row blocks its chat")
	assert.Empty(t, b.PendingRows, "a blocked chat yields no scheduling input")
	require.Len(t, b.Quarantined, 1)
	assert.Equal(t, "ep-b-recon", b.Quarantined[0].Key)
	require.Len(t, b.BlockedReasons, 1)

	c := result.Chats[chatC]
	require.NotNil(t, c)
	require.Len(t, c.PendingRows, 2)
	assert.Equal(t, uint64(1), c.PendingRows[0].Sequence, "pending rows are sorted by durable sequence, not UUID order")
	assert.Equal(t, uint64(3), c.PendingRows[1].Sequence)

	assert.Equal(t, 2, a.RetainedCount)
	assert.Equal(t, 2, b.RetainedCount, "the blocked chat's suppressed pending row still exists and counts as retained")
	assert.Equal(t, 2, c.RetainedCount)
	assert.Equal(t, 6, result.GlobalRetainedCount)
	assert.Equal(t, []int64{chatB}, result.BlockedChatIDs)
}

// recordingStore delegates every JournalStore method and records its name;
// the startup scan may only stream and delete.
type recordingStore struct {
	JournalStore
	mu      sync.Mutex
	methods []string
}

func (r *recordingStore) record(method string) {
	r.mu.Lock()
	r.methods = append(r.methods, method)
	r.mu.Unlock()
}

func (r *recordingStore) InitJournalBucket(chatID int64) error {
	r.record("InitJournalBucket")
	return r.JournalStore.InitJournalBucket(chatID)
}

func (r *recordingStore) GetJournalRow(chatID int64, uuid string) (bboltstor.JournalRow, error) {
	r.record("GetJournalRow")
	return r.JournalStore.GetJournalRow(chatID, uuid)
}

func (r *recordingStore) PutJournalRow(chatID int64, row bboltstor.JournalRow) error {
	r.record("PutJournalRow")
	return r.JournalStore.PutJournalRow(chatID, row)
}

func (r *recordingStore) UpdateJournalRow(chatID int64, uuid string, mutate func(*bboltstor.JournalRow) error) error {
	r.record("UpdateJournalRow")
	return r.JournalStore.UpdateJournalRow(chatID, uuid, mutate)
}

func (r *recordingStore) DeleteJournalRow(chatID int64, uuid string) error {
	r.record("DeleteJournalRow")
	return r.JournalStore.DeleteJournalRow(chatID, uuid)
}

func (r *recordingStore) ForEachJournalRow(visit func(chatID int64, key string, raw []byte) error) error {
	r.record("ForEachJournalRow")
	return r.JournalStore.ForEachJournalRow(visit)
}

func (r *recordingStore) AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error) {
	r.record("AdmitJournalRow")
	return r.JournalStore.AdmitJournalRow(chatID, adm, limits, now)
}

func (r *recordingStore) calledMethods() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.methods)
}

func TestRunStartupScanCompletedCleanupDeleteOnly(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	defer repo.Close()

	chatA, chatB, chatC := int64(601), int64(602), int64(603)
	putStartupRow(t, repo, chatA, "ep-a-done", bboltstor.JournalStateCompletedCleanup, matrixMarkerTrue, 1)
	putStartupRow(t, repo, chatB, "ep-b-done", bboltstor.JournalStateCompletedCleanup, matrixMarkerTrue, 1)
	putStartupRow(t, repo, chatC, "ep-c-recon", bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue, 1)
	putStartupRow(t, repo, chatC, "ep-c-done", bboltstor.JournalStateCompletedCleanup, matrixMarkerTrue, 2)

	recorder := &recordingStore{JournalStore: repo}
	// The recorded engine port sits beside the scan in the harness only:
	// RunStartupScan receives no engine seam, so its call count must stay
	// zero, and the startup.go import list is the load-bearing proof.
	engine := newFakeEngine(repo, nil)

	result, err := RunStartupScan(t.Context(), recorder)
	require.NoError(t, err)

	assert.Equal(t, 3, result.DeletedCompletedCleanup)
	assert.Empty(t, result.CleanupFailures)
	for _, row := range []struct {
		chat int64
		uuid string
	}{{chatA, "ep-a-done"}, {chatB, "ep-b-done"}, {chatC, "ep-c-done"}} {
		_, getErr := repo.GetJournalRow(row.chat, row.uuid)
		assert.Error(t, getErr, "a completed-cleanup row is deleted even inside a blocked chat")
	}
	reconRow, getErr := repo.GetJournalRow(chatC, "ep-c-recon")
	require.NoError(t, getErr)
	assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, reconRow.State, "the blocking sibling row stays preserved")
	assert.Equal(t, []int64{chatC}, result.BlockedChatIDs)

	assert.Subset(t, []string{"ForEachJournalRow", "DeleteJournalRow"}, recorder.calledMethods(),
		"the scan may only stream and delete; no reread path exists")
	assert.Equal(t, 0, engine.callCount(), "the startup scan performs no engine calls")
}

func TestRunStartupScanCorruptPreserved(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	defer repo.Close()

	chat := int64(701)
	require.NoError(t, repo.InitJournalBucket(chat))
	// Valid JSON with a missing required field: version and sequence
	// survive the codec's best-effort partial read.
	garbage := []byte(`{"version":1,"sequence":42,"uuid":"ep-garbage"}`)
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		journal := tx.Bucket(fmt.Appendf(nil, "%d", chat)).Bucket([]byte(bboltstor.JournalBucketName))
		return journal.Put([]byte("ep-garbage"), garbage)
	}))
	rawBefore := readScanRaw(t, repo, chat, "ep-garbage")

	result, err := RunStartupScan(t.Context(), repo)
	require.NoError(t, err)

	assert.Equal(t, rawBefore, readScanRaw(t, repo, chat, "ep-garbage"), "corrupt bytes are preserved byte-identically")

	summary := result.Chats[chat]
	require.NotNil(t, summary)
	assert.True(t, summary.Blocked)
	require.Len(t, summary.Quarantined, 1)
	diag := summary.Quarantined[0]
	assert.Equal(t, "ep-garbage", diag.Key)
	require.NotNil(t, diag.Sequence, "sequence is readable from the partial decode")
	assert.Equal(t, uint64(42), *diag.Sequence)
	require.NotNil(t, diag.Version)
	assert.Equal(t, 1, *diag.Version)
	assert.NotEmpty(t, diag.Reason)
	assert.Equal(t, 1, summary.RetainedCount, "a corrupt row counts against its chat's headroom")
	assert.Equal(t, 1, result.GlobalRetainedCount, "a corrupt row counts against the global headroom")
	assert.Equal(t, []int64{chat}, result.BlockedChatIDs)
}

func TestRunStartupScanGroupMismatchBlocksOwnChat(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	defer repo.Close()

	mismatched, clean := int64(801), int64(-1001234567890)
	// A decodable row whose group points at another chat, stored in 801's
	// bucket.
	require.NoError(t, repo.InitJournalBucket(mismatched))
	require.NoError(t, repo.PutJournalRow(mismatched, scanTestRow(456, "ep-misplaced")))
	putStartupRow(t, repo, clean, "ep-clean", bboltstor.JournalStatePending, matrixMarkerFalse, 1)

	rawBefore := readScanRaw(t, repo, mismatched, "ep-misplaced")

	result, err := RunStartupScan(t.Context(), repo)
	require.NoError(t, err)

	assert.Equal(t, rawBefore, readScanRaw(t, repo, mismatched, "ep-misplaced"), "the misplaced row is preserved in place")
	assert.Equal(t, []int64{mismatched}, result.BlockedChatIDs)

	blocked := result.Chats[mismatched]
	require.NotNil(t, blocked)
	assert.True(t, blocked.Blocked)
	assert.Empty(t, blocked.PendingRows)
	require.Len(t, blocked.Quarantined, 1)
	assert.Equal(t, "ep-misplaced", blocked.Quarantined[0].Key)

	cleanSummary := result.Chats[clean]
	require.NotNil(t, cleanSummary)
	assert.False(t, cleanSummary.Blocked, "the mismatch blocks only its own chat")
	require.Len(t, cleanSummary.PendingRows, 1)
	assert.Equal(t, "ep-clean", cleanSummary.PendingRows[0].UUID)
}

// deleteScriptStore fails the first failFirst DeleteJournalRow calls per
// key (a huge value fails every attempt) and counts attempts per key.
type deleteScriptStore struct {
	JournalStore
	failFirst map[string]int
	mu        sync.Mutex
	attempts  map[string]int
}

func newDeleteScriptStore(inner JournalStore, failFirst map[string]int) *deleteScriptStore {
	return &deleteScriptStore{JournalStore: inner, failFirst: failFirst, attempts: make(map[string]int)}
}

func (d *deleteScriptStore) DeleteJournalRow(chatID int64, uuid string) error {
	d.mu.Lock()
	d.attempts[uuid]++
	n := d.attempts[uuid]
	d.mu.Unlock()
	if n <= d.failFirst[uuid] {
		return fmt.Errorf("scripted delete failure %d for uuid %q", n, uuid)
	}
	return d.JournalStore.DeleteJournalRow(chatID, uuid)
}

func (d *deleteScriptStore) attemptsFor(uuid string) int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.attempts[uuid]
}

func TestRunStartupScanCleanupRetryBounded(t *testing.T) {
	seed := func(t *testing.T) *bboltstor.Repository {
		repo, _ := openScanTestRepo(t)
		t.Cleanup(func() { repo.Close() })
		putStartupRow(t, repo, 901, "ep-done", bboltstor.JournalStateCompletedCleanup, matrixMarkerTrue, 1)
		return repo
	}

	t.Run("fails twice then succeeds on the third attempt", func(t *testing.T) {
		repo := seed(t)
		store := newDeleteScriptStore(repo, map[string]int{"ep-done": 2})

		result, err := RunStartupScan(t.Context(), store)
		require.NoError(t, err)

		assert.Equal(t, 1, result.DeletedCompletedCleanup)
		assert.Empty(t, result.CleanupFailures)
		assert.Equal(t, 3, store.attemptsFor("ep-done"), "the retry loop is bounded at exactly the configured attempts")
		_, getErr := repo.GetJournalRow(901, "ep-done")
		assert.Error(t, getErr, "the row was deleted on the final attempt")
		assert.Empty(t, result.BlockedChatIDs)
	})

	t.Run("permanent failure retains the row without blocking the chat", func(t *testing.T) {
		repo := seed(t)
		store := newDeleteScriptStore(repo, map[string]int{"ep-done": 1000})

		result, err := RunStartupScan(t.Context(), store)
		require.NoError(t, err)

		assert.Equal(t, 0, result.DeletedCompletedCleanup)
		require.Len(t, result.CleanupFailures, 1)
		assert.Equal(t, "ep-done", result.CleanupFailures[0].Key)
		assert.Empty(t, result.BlockedChatIDs, "a failed cleanup delete never blocks the chat")
		assert.Equal(t, 1, result.GlobalRetainedCount, "the undelivered row still counts against admission headroom")
		row, getErr := repo.GetJournalRow(901, "ep-done")
		require.NoError(t, getErr)
		assert.Equal(t, bboltstor.JournalStateCompletedCleanup, row.State, "cleanup retries never mutate the row")
		assert.Equal(t, 3, store.attemptsFor("ep-done"), "even a permanently failing delete stops at the bound")
	})

	t.Run("canceled context reports remaining deletions as failures", func(t *testing.T) {
		repo := seed(t)
		putStartupRow(t, repo, 901, "ep-done-2", bboltstor.JournalStateCompletedCleanup, matrixMarkerTrue, 2)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		result, err := RunStartupScan(ctx, repo)
		require.NoError(t, err, "cancellation never discards the classification result")

		assert.Equal(t, 0, result.DeletedCompletedCleanup)
		assert.Len(t, result.CleanupFailures, 2, "every undelivered completed-cleanup row is reported")
		for _, uuid := range []string{"ep-done", "ep-done-2"} {
			_, getErr := repo.GetJournalRow(901, uuid)
			assert.NoError(t, getErr, "canceled cleanup leaves the rows retained")
		}
	})
}

func TestRunStartupScanInFlightNotRewritten(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	defer repo.Close()

	chat, chatRecon := int64(1001), int64(1002)
	putStartupRow(t, repo, chat, "ep-inflight", bboltstor.JournalStateInFlight, matrixMarkerFalse, 1)
	putStartupRow(t, repo, chat, "ep-pending", bboltstor.JournalStatePending, matrixMarkerFalse, 2)
	putStartupRow(t, repo, chat, "ep-failed", bboltstor.JournalStateFailed, matrixMarkerFalse, 3)
	putStartupRow(t, repo, chatRecon, "ep-recon", bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue, 1)

	before := map[int64]map[string][]byte{chat: {}, chatRecon: {}}
	for _, uuid := range []string{"ep-inflight", "ep-pending", "ep-failed"} {
		before[chat][uuid] = readScanRaw(t, repo, chat, uuid)
	}
	before[chatRecon]["ep-recon"] = readScanRaw(t, repo, chatRecon, "ep-recon")

	result, err := RunStartupScan(t.Context(), repo)
	require.NoError(t, err)

	for chatID, rows := range before {
		for uuid, raw := range rows {
			assert.Equal(t, raw, readScanRaw(t, repo, chatID, uuid),
				fmt.Sprintf("row %s of chat %d must not be rewritten by the scan", uuid, chatID))
		}
	}

	summary := result.Chats[chat]
	require.NotNil(t, summary)
	assert.False(t, summary.Blocked)
	require.Len(t, summary.PendingRows, 2)
	assert.Equal(t, "ep-inflight", summary.PendingRows[0].UUID, "the in-flight false row is scheduling input")
	assert.Equal(t, bboltstor.JournalStateInFlight, summary.PendingRows[0].State,
		"the stored state stays in-flight; the runtime claim re-marks it when the worker picks it up")
	assert.Equal(t, "ep-pending", summary.PendingRows[1].UUID)
}

func TestRunStartupScanDiagnosticsBounded(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	defer repo.Close()

	chat := int64(1101)
	require.NoError(t, repo.InitJournalBucket(chat))
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		journal := tx.Bucket(fmt.Appendf(nil, "%d", chat)).Bucket([]byte(bboltstor.JournalBucketName))
		for i := range 30 {
			key := fmt.Sprintf("ep-corrupt-%02d", i)
			garbage := fmt.Appendf(nil, `{"version":1,"sequence":%d,"uuid":%q}`, i, key)
			if err := journal.Put([]byte(key), garbage); err != nil {
				return err
			}
		}
		return nil
	}))
	// A decoded row whose episode content must never reach any diagnostic.
	sentinel := scanTestRow(chat, "ep-sentinel")
	sentinel.State = bboltstor.JournalStateFailed
	sentinel.Content = sentinelEpisodeText
	require.NoError(t, repo.PutJournalRow(chat, sentinel))

	result, err := RunStartupScan(t.Context(), repo)
	require.NoError(t, err)

	summary := result.Chats[chat]
	require.NotNil(t, summary)
	require.Len(t, summary.Quarantined, 30)

	keys := make([]string, 0, 30)
	for _, diag := range summary.Quarantined {
		keys = append(keys, diag.Key)
	}
	capped := cappedUUIDList(keys, startupDiagnosticUUIDCap)
	assert.Len(t, capped, startupDiagnosticUUIDCap, "the summary list is capped")
	assert.Equal(t, keys[:startupDiagnosticUUIDCap], capped, "the cap keeps the first keys in order")

	allDiags := slices.Concat(summary.Failed, summary.Quarantined, summary.CompletedCleanup, result.CleanupFailures)
	for _, diag := range allDiags {
		for _, text := range []string{diag.Key, diag.State, diag.Reason} {
			assert.NotContains(t, text, sentinelEpisodeText, "diagnostics never carry episode content")
		}
	}
	assert.NotContains(t, joinCappedUUIDs(keys), sentinelEpisodeText)
	assert.Equal(t, 31, summary.RetainedCount, "30 corrupt rows plus the failed sentinel row are all retained")
}
