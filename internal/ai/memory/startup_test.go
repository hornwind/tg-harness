package memory

import (
	"context"
	"encoding/json"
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

func (r *recordingStore) GetJournalTarget() (bboltstor.JournalTargetRecord, error) {
	r.record("GetJournalTarget")
	return r.JournalStore.GetJournalTarget()
}

func (r *recordingStore) PutJournalTarget(rec bboltstor.JournalTargetRecord) error {
	r.record("PutJournalTarget")
	return r.JournalStore.PutJournalTarget(rec)
}

func (r *recordingStore) reset() {
	r.mu.Lock()
	r.methods = nil
	r.mu.Unlock()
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

// The scan persists the in-flight false row's disposition: after the scan
// the durable row decodes as pending with its claim-time attempt count
// retained, while every row already in a durable disposition keeps its
// stored bytes untouched.
func TestRunStartupScanPersistsInFlightDispositions(t *testing.T) {
	repo, _ := openScanTestRepo(t)
	defer repo.Close()

	chat, chatRecon := int64(1001), int64(1002)
	putStartupRow(t, repo, chat, "ep-inflight", bboltstor.JournalStateInFlight, matrixMarkerFalse, 1)
	putStartupRow(t, repo, chat, "ep-pending", bboltstor.JournalStatePending, matrixMarkerFalse, 2)
	putStartupRow(t, repo, chat, "ep-failed", bboltstor.JournalStateFailed, matrixMarkerFalse, 3)
	putStartupRow(t, repo, chatRecon, "ep-recon", bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue, 1)

	inflight, err := repo.GetJournalRow(chat, "ep-inflight")
	require.NoError(t, err)
	inflight.AttemptCount = 2
	require.NoError(t, repo.PutJournalRow(chat, inflight))

	preserved := map[int64]map[string][]byte{chat: {}, chatRecon: {}}
	for _, uuid := range []string{"ep-pending", "ep-failed"} {
		preserved[chat][uuid] = readScanRaw(t, repo, chat, uuid)
	}
	preserved[chatRecon]["ep-recon"] = readScanRaw(t, repo, chatRecon, "ep-recon")

	result, err := RunStartupScan(t.Context(), repo)
	require.NoError(t, err)

	recovered, err := repo.GetJournalRow(chat, "ep-inflight")
	require.NoError(t, err)
	assert.Equal(t, bboltstor.JournalStatePending, recovered.State, "the in-flight false row is recovered to pending")
	assert.Equal(t, 2, recovered.AttemptCount, "the claim-time attempt count is retained")
	require.NotNil(t, recovered.MutationStarted)
	assert.False(t, *recovered.MutationStarted)

	for chatID, rows := range preserved {
		for uuid, raw := range rows {
			assert.Equal(t, raw, readScanRaw(t, repo, chatID, uuid),
				fmt.Sprintf("row %s of chat %d already holds a durable disposition and must not be rewritten", uuid, chatID))
		}
	}

	summary := result.Chats[chat]
	require.NotNil(t, summary)
	assert.False(t, summary.Blocked)
	require.Len(t, summary.PendingRows, 2)
	assert.Equal(t, "ep-inflight", summary.PendingRows[0].UUID, "the recovered row is scheduling input at its durable sequence")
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

// newStartHarness opens a temp repo and builds a Service with the fake
// engine over it. An optional wrap replaces the store the service and the
// engine see (failure injection). Every dispatched UUID must be registered
// in the engine's uuid-to-chat map via seedRow, or the fake engine cannot
// read its row.
func newStartHarness(t *testing.T, wrap ...func(JournalStore) JournalStore) (*bboltstor.Repository, *fakeEngine, *Service) {
	t.Helper()
	repo, _ := openScanTestRepo(t)
	t.Cleanup(func() { repo.Close() })
	// The binding is pre-written so these fixtures exercise the startup
	// scan alone; store wrappers that fail global scans must not turn a
	// construction-time bind into the failure under test.
	bindTestTarget(t, repo)
	store := JournalStore(repo)
	if len(wrap) > 0 && wrap[0] != nil {
		store = wrap[0](store)
	}
	engine := newFakeEngine(store, map[string]int64{})
	svc, err := NewService(engine, store, testLimits(), fastCfg(2), ServiceOptions{Repo: repo, Target: testTargetIdentity()})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, svc.Close()) })
	return repo, engine, svc
}

// putMarkerlessRow stores a row whose encoded bytes carry no
// mutation_started field. The codec refuses to write such a row, but a
// durable row left marker-less by an older or foreign writer must still
// classify (ambiguously) at startup, so the bytes are planted directly.
func putMarkerlessRow(t *testing.T, repo *bboltstor.Repository, chatID int64, uuid, state string, sequence uint64) {
	t.Helper()
	putStartupRow(t, repo, chatID, uuid, state, matrixMarkerFalse, sequence)
	raw := readScanRaw(t, repo, chatID, uuid)
	var wire map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(raw, &wire))
	delete(wire, "mutation_started")
	stripped, err := json.Marshal(wire)
	require.NoError(t, err)
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		journal := tx.Bucket(fmt.Appendf(nil, "%d", chatID)).Bucket([]byte(bboltstor.JournalBucketName))
		return journal.Put([]byte(uuid), stripped)
	}))
}

// seedRow stores a row and teaches the fake engine its chat so a dispatch
// is observable. putStartupRow cannot set AttemptCount or NextAttemptAt,
// so seed those with a read-mutate-put after it when a cell needs them.
func seedRow(t *testing.T, repo *bboltstor.Repository, eng *fakeEngine, chatID int64, uuid, state string, marker *bool, sequence uint64, mut func(*bboltstor.JournalRow)) {
	t.Helper()
	putStartupRow(t, repo, chatID, uuid, state, marker, sequence)
	if mut != nil {
		row, err := repo.GetJournalRow(chatID, uuid)
		require.NoError(t, err)
		mut(&row)
		require.NoError(t, repo.PutJournalRow(chatID, row))
	}
	eng.chatOf[uuid] = chatID
}

// Dispatchable cells park their row at a shared future due time: the
// durable assertions right after Start are then race-free (the dispatcher
// cannot claim the row before its due time), and the eventual dispatch
// still proves the row entered the schedule.
const startMatrixDispatchDelay = 150 * time.Millisecond

func TestServiceStartDispositionMatrix(t *testing.T) {
	const chatID = int64(991100)
	due := time.Now().Add(startMatrixDispatchDelay)
	cases := []struct {
		name         string
		state        string
		marker       *bool
		mut          func(*bboltstor.JournalRow)
		wantDurable  string // expected durable state after Start; "" asserts deletion
		wantBlocked  bool
		wantDispatch bool
		wantRawKept  bool // the stored bytes must survive byte-identically
	}{
		{"pending_false", bboltstor.JournalStatePending, matrixMarkerFalse,
			func(r *bboltstor.JournalRow) { r.NextAttemptAt = due },
			bboltstor.JournalStatePending, false, true, true},
		{"inflight_false", bboltstor.JournalStateInFlight, matrixMarkerFalse,
			func(r *bboltstor.JournalRow) { r.AttemptCount = 2; r.NextAttemptAt = due },
			bboltstor.JournalStatePending, false, true, false},
		{"inflight_true", bboltstor.JournalStateInFlight, matrixMarkerTrue,
			nil, bboltstor.JournalStateNeedsReconciliation, true, false, false},
		{"inflight_absent", bboltstor.JournalStateInFlight, nil,
			nil, bboltstor.JournalStateNeedsReconciliation, true, false, false},
		{"completed_true", bboltstor.JournalStateCompletedCleanup, matrixMarkerTrue,
			nil, "", false, false, false},
		{"failed_false", bboltstor.JournalStateFailed, matrixMarkerFalse,
			nil, bboltstor.JournalStateFailed, false, false, true},
		{"needs_recon", bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue,
			nil, bboltstor.JournalStateNeedsReconciliation, true, false, true},
		{"pending_true_impossible", bboltstor.JournalStatePending, matrixMarkerTrue,
			nil, bboltstor.JournalStatePending, true, false, true},
		{"failed_absent_impossible", bboltstor.JournalStateFailed, nil,
			nil, bboltstor.JournalStateFailed, true, false, true},
		{"completed_false_impossible", bboltstor.JournalStateCompletedCleanup, matrixMarkerFalse,
			nil, bboltstor.JournalStateCompletedCleanup, true, false, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			repo, engine, svc := newStartHarness(t)
			if tc.marker == nil {
				putMarkerlessRow(t, repo, chatID, "ep-cell", tc.state, 1)
				engine.chatOf["ep-cell"] = chatID
			} else {
				seedRow(t, repo, engine, chatID, "ep-cell", tc.state, tc.marker, 1, tc.mut)
			}
			rawBefore := readScanRaw(t, repo, chatID, "ep-cell")

			require.NoError(t, svc.Start(t.Context()))

			assert.Equal(t, tc.wantBlocked, svc.MutationsBlocked(chatID))
			if tc.wantDurable == "" {
				_, err := repo.GetJournalRow(chatID, "ep-cell")
				assert.Error(t, err, "the row must be deleted locally")
			} else {
				row, err := repo.GetJournalRow(chatID, "ep-cell")
				require.NoError(t, err)
				assert.Equal(t, tc.wantDurable, row.State)
				if tc.wantRawKept {
					assert.Equal(t, rawBefore, readScanRaw(t, repo, chatID, "ep-cell"),
						"a row already holding its durable disposition keeps its stored bytes")
				}
				if tc.name == "inflight_false" {
					assert.Equal(t, 2, row.AttemptCount, "the claim-time attempt count is retained")
					require.NotNil(t, row.MutationStarted)
					assert.False(t, *row.MutationStarted)
					assert.Equal(t, uint64(1), row.Sequence)
					assert.True(t, row.NextAttemptAt.Equal(due), "the persisted backoff schedule is left unchanged")
				}
				if tc.name == "inflight_absent" {
					require.NotNil(t, row.MutationStarted, "the quarantine write materializes an explicit marker")
					assert.True(t, *row.MutationStarted, "the materialized value stays conservative: the boundary may have been crossed")
				}
			}
			if tc.wantDispatch {
				require.Eventually(t, func() bool { return engine.callCount() == 1 }, 3*time.Second, 5*time.Millisecond)
				if tc.name == "inflight_false" {
					calls := engine.snapshotCalls()
					require.Len(t, calls, 1)
					assert.Equal(t, 3, calls[0].EntryAttemptCount,
						"the dispatch claims the retained count of 2 plus the fresh attempt")
					assert.Equal(t, bboltstor.JournalStateInFlight, calls[0].EntryState,
						"the engine only observes the row after the durable claim marked it in-flight")
				}
			} else {
				time.Sleep(60 * time.Millisecond)
				assert.Zero(t, engine.callCount(), "no engine call may occur for this cell")
			}
		})
	}
}

// The inverted defect probe: a true-marker in-flight row must quarantine
// durably and block its chat, so a later same-chat pending row never
// reaches the engine.
func TestServiceStartBlocksLaterPendingBehindTrueInflight(t *testing.T) {
	const chatID = int64(991001)
	repo, engine, svc := newStartHarness(t)
	seedRow(t, repo, engine, chatID, "ep-stale-inflight", bboltstor.JournalStateInFlight, new(true), 1, nil)
	seedRow(t, repo, engine, chatID, "ep-later-pending", bboltstor.JournalStatePending, new(false), 2, nil)

	require.NoError(t, svc.Start(t.Context()))

	assert.True(t, svc.MutationsBlocked(chatID), "the unresolved in-flight row blocks the chat")
	time.Sleep(60 * time.Millisecond)
	assert.Zero(t, engine.callCount(), "the later same-chat row must never reach the engine")
	stale, err := repo.GetJournalRow(chatID, "ep-stale-inflight")
	require.NoError(t, err)
	assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, stale.State)
}

// A pending row parked at a future next_attempt_at stays undispatched
// before its durable due time and dispatches afterwards.
func TestServiceStartBackoffRowNotDispatchedBeforeDue(t *testing.T) {
	const chatID = int64(991200)
	repo, engine, svc := newStartHarness(t)
	due := time.Now().Add(150 * time.Millisecond)
	seedRow(t, repo, engine, chatID, "ep-backoff", bboltstor.JournalStatePending, matrixMarkerFalse, 1,
		func(r *bboltstor.JournalRow) { r.NextAttemptAt = due })

	require.NoError(t, svc.Start(t.Context()))

	row, err := repo.GetJournalRow(chatID, "ep-backoff")
	require.NoError(t, err)
	assert.True(t, row.NextAttemptAt.Equal(due))
	time.Sleep(60 * time.Millisecond)
	assert.Zero(t, engine.callCount(), "a backoff row must not dispatch before its durable due time")
	require.Eventually(t, func() bool { return engine.callCount() == 1 }, 3*time.Second, 5*time.Millisecond,
		"the row must dispatch once its due time passes")
}

// A terminally failed row is retained unchanged and does not block its
// chat: a later same-chat pending row still dispatches.
func TestServiceStartFailedRowDoesNotBlockLaterPending(t *testing.T) {
	const chatID = int64(991401)
	repo, engine, svc := newStartHarness(t)
	seedRow(t, repo, engine, chatID, "ep-failed", bboltstor.JournalStateFailed, matrixMarkerFalse, 1, nil)
	seedRow(t, repo, engine, chatID, "ep-later", bboltstor.JournalStatePending, matrixMarkerFalse, 2, nil)
	failedRaw := readScanRaw(t, repo, chatID, "ep-failed")

	require.NoError(t, svc.Start(t.Context()))

	assert.False(t, svc.MutationsBlocked(chatID))
	assert.Equal(t, failedRaw, readScanRaw(t, repo, chatID, "ep-failed"), "a failed row is retained unchanged")
	require.Eventually(t, func() bool { return engine.callCount() == 1 }, 3*time.Second, 5*time.Millisecond)
	calls := engine.snapshotCalls()
	require.Len(t, calls, 1)
	assert.Equal(t, "ep-later", calls[0].UUID)
}

// A needs-reconciliation row is never downgraded: it stays byte-identical,
// blocks its chat, and a later same-chat pending row is not dispatched.
func TestServiceStartNeedsReconciliationBlocksLaterPending(t *testing.T) {
	const chatID = int64(991402)
	repo, engine, svc := newStartHarness(t)
	seedRow(t, repo, engine, chatID, "ep-recon", bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue, 1, nil)
	seedRow(t, repo, engine, chatID, "ep-later", bboltstor.JournalStatePending, matrixMarkerFalse, 2, nil)
	reconRaw := readScanRaw(t, repo, chatID, "ep-recon")

	require.NoError(t, svc.Start(t.Context()))

	assert.True(t, svc.MutationsBlocked(chatID))
	assert.Equal(t, reconRaw, readScanRaw(t, repo, chatID, "ep-recon"), "a needs-reconciliation row is never downgraded")
	time.Sleep(60 * time.Millisecond)
	assert.Zero(t, engine.callCount(), "a blocked chat's later pending row must not dispatch")
}

// Corrupt and group-mismatched rows are preserved byte-identically, each
// blocks only its own chat, and another chat's pending row still
// dispatches.
func TestServiceStartCorruptAndMismatchBlockOwnChatOnly(t *testing.T) {
	corruptChat, mismatchChat, cleanChat := int64(991301), int64(991302), int64(991303)
	repo, engine, svc := newStartHarness(t)
	require.NoError(t, repo.InitJournalBucket(corruptChat))
	// Valid JSON with a missing required field: the codec's best-effort
	// partial read still recovers version and sequence.
	require.NoError(t, repo.GetDB().Update(func(tx *bbolt.Tx) error {
		journal := tx.Bucket(fmt.Appendf(nil, "%d", corruptChat)).Bucket([]byte(bboltstor.JournalBucketName))
		return journal.Put([]byte("ep-garbage"), []byte(`{"version":1,"sequence":42,"uuid":"ep-garbage"}`))
	}))
	require.NoError(t, repo.InitJournalBucket(mismatchChat))
	require.NoError(t, repo.PutJournalRow(mismatchChat, scanTestRow(456, "ep-misplaced")))
	seedRow(t, repo, engine, cleanChat, "ep-clean", bboltstor.JournalStatePending, matrixMarkerFalse, 1, nil)

	corruptRaw := readScanRaw(t, repo, corruptChat, "ep-garbage")
	mismatchRaw := readScanRaw(t, repo, mismatchChat, "ep-misplaced")

	require.NoError(t, svc.Start(t.Context()))

	assert.True(t, svc.MutationsBlocked(corruptChat))
	assert.True(t, svc.MutationsBlocked(mismatchChat))
	assert.False(t, svc.MutationsBlocked(cleanChat))
	assert.Equal(t, corruptRaw, readScanRaw(t, repo, corruptChat, "ep-garbage"),
		"corrupt bytes are preserved byte-identically; they are the evidence")
	assert.Equal(t, mismatchRaw, readScanRaw(t, repo, mismatchChat, "ep-misplaced"),
		"a group-mismatched row is preserved in place")
	require.Eventually(t, func() bool { return engine.callCount() == 1 }, 3*time.Second, 5*time.Millisecond)
	calls := engine.snapshotCalls()
	require.Len(t, calls, 1)
	assert.Equal(t, "ep-clean", calls[0].UUID)
}

// Over a journal holding only non-dispatchable rows, Start never reaches
// the engine, and the scan's store access stays inside the
// stream-update-delete allowlist.
func TestServiceStartScanStoreAllowlist(t *testing.T) {
	const chatID = int64(991501)
	var recorder *recordingStore
	repo, engine, svc := newStartHarness(t, func(inner JournalStore) JournalStore {
		recorder = &recordingStore{JournalStore: inner}
		return recorder
	})
	seedRow(t, repo, engine, chatID, "ep-recon", bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue, 1, nil)
	seedRow(t, repo, engine, chatID, "ep-failed", bboltstor.JournalStateFailed, matrixMarkerFalse, 2, nil)
	seedRow(t, repo, engine, chatID, "ep-inflight-true", bboltstor.JournalStateInFlight, matrixMarkerTrue, 3, nil)
	seedRow(t, repo, engine, chatID, "ep-done", bboltstor.JournalStateCompletedCleanup, matrixMarkerTrue, 4, nil)

	// Reset after construction so the allowlist covers the startup path
	// alone, not the construction-time binding read.
	recorder.reset()
	require.NoError(t, svc.Start(t.Context()))

	assert.Zero(t, engine.entryCount(), "no engine interaction of any kind may occur during the scan")
	allow := map[string]bool{"ForEachJournalRow": true, "UpdateJournalRow": true, "DeleteJournalRow": true, "GetJournalTarget": true}
	called := recorder.calledMethods()
	assert.Contains(t, called, "ForEachJournalRow")
	assert.Contains(t, called, "UpdateJournalRow", "the in-flight true row is quarantined through UpdateJournalRow")
	assert.Contains(t, called, "DeleteJournalRow", "the completed-cleanup row is deleted locally")
	for _, method := range called {
		assert.True(t, allow[method], "method %s is outside the startup scan allowlist", method)
	}
}

// updateScriptStore fails the first failFirst UpdateJournalRow calls per
// key and delegates afterwards, modeling a transient write failure a
// later start attempt no longer sees.
type updateScriptStore struct {
	JournalStore
	failFirst map[string]int
	mu        sync.Mutex
	attempts  map[string]int
}

func newUpdateScriptStore(inner JournalStore, failFirst map[string]int) *updateScriptStore {
	return &updateScriptStore{JournalStore: inner, failFirst: failFirst, attempts: make(map[string]int)}
}

func (u *updateScriptStore) UpdateJournalRow(chatID int64, uuid string, mutate func(*bboltstor.JournalRow) error) error {
	u.mu.Lock()
	u.attempts[uuid]++
	n := u.attempts[uuid]
	u.mu.Unlock()
	if n <= u.failFirst[uuid] {
		return fmt.Errorf("scripted update failure %d for uuid %q", n, uuid)
	}
	return u.JournalStore.UpdateJournalRow(chatID, uuid, mutate)
}

// A persistence failure mid-scan fails Start before the scheduler
// launches, resets the once-guard so a retry is not rejected as a double
// start, and the retry over the partially transitioned journal succeeds
// without double-applying either disposition.
func TestServiceStartScanFailureKeepsSchedulerDown(t *testing.T) {
	const chatID = int64(991600)
	repo, engine, svc := newStartHarness(t, func(inner JournalStore) JournalStore {
		return newUpdateScriptStore(inner, map[string]int{"ep-inflight": 1})
	})
	due := time.Now().Add(250 * time.Millisecond)
	seedRow(t, repo, engine, chatID, "ep-inflight", bboltstor.JournalStateInFlight, matrixMarkerFalse, 1,
		func(r *bboltstor.JournalRow) { r.AttemptCount = 2; r.NextAttemptAt = due })
	seedRow(t, repo, engine, chatID, "ep-recon", bboltstor.JournalStateNeedsReconciliation, matrixMarkerTrue, 2, nil)

	err := svc.Start(t.Context())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "the scheduler was not launched")
	assert.Contains(t, err.Error(), "ep-inflight", "the error names the failing write")
	assert.Zero(t, engine.entryCount(), "a failed scan never reaches the engine")

	stale, getErr := repo.GetJournalRow(chatID, "ep-inflight")
	require.NoError(t, getErr)
	assert.Equal(t, bboltstor.JournalStateInFlight, stale.State, "the scripted failure rolled the transition back")

	// The once-guard was reset, so the retry runs the scan again instead
	// of being rejected as a double start, and the exhausted script lets
	// the transition through.
	require.NoError(t, svc.Start(t.Context()))

	recovered, getErr := repo.GetJournalRow(chatID, "ep-inflight")
	require.NoError(t, getErr)
	assert.Equal(t, bboltstor.JournalStatePending, recovered.State)
	assert.Equal(t, 2, recovered.AttemptCount, "the retry does not touch the claim-time attempt count again")
	require.NotNil(t, recovered.MutationStarted)
	assert.False(t, *recovered.MutationStarted)
	assert.True(t, recovered.NextAttemptAt.Equal(due))

	recon, getErr := repo.GetJournalRow(chatID, "ep-recon")
	require.NoError(t, getErr)
	assert.Equal(t, bboltstor.JournalStateNeedsReconciliation, recon.State)

	assert.True(t, svc.MutationsBlocked(chatID), "the retained reconciliation row blocks the chat")
	time.Sleep(60 * time.Millisecond)
	assert.Zero(t, engine.callCount(), "the blocked chat's suppressed pending row never dispatches")
}

// A second Start on a started service is rejected with the once-per-
// lifetime error.
func TestServiceStartTwiceRejected(t *testing.T) {
	_, _, svc := newStartHarness(t)
	require.NoError(t, svc.Start(t.Context()))
	err := svc.Start(t.Context())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "was called twice")
}
