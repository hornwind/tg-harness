package worker

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/cenkalti/backoff/v5"
	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"

	"github.com/hornwind/tg-harness/pkg/ctxbuild"
)

// Expiry tests run the real storage and the injected seam fake: the clock
// is a pure function of stored timestamps, so every case stages records
// directly and drives checkAccumulation.

// newExpiryEnv builds a real repository (path returned for reopen tests),
// a fake handler, and a MessageRuler wired for direct checkAccumulation
// calls.
func newExpiryEnv(t *testing.T, chatID int64, lastAnswer time.Time) (*MessageRuler, *bboltstor.ContextBucket, *fakeHandler, string) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "expiry.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	ctxBktIf, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	ctxBkt, ok := ctxBktIf.(*bboltstor.ContextBucket)
	require.True(t, ok, "the expiry tests run the concrete bucket")

	fake := &fakeHandler{}
	var cleanups atomic.Int64
	// The default cleanup mirrors production semantics: clear the
	// accumulation bucket atomically. Tests override this to inject
	// failures.
	fake.cleanupFunc = func(_ context.Context, _ int64) error {
		cleanups.Add(1)
		return ctxBkt.StoreAndSwitchContext("accumulation", []*models.Message{})
	}
	prev := GetConsumerConfig()
	SetConsumerConfig(&ConsumerConfig{
		Repository:             repo,
		Handler:                fake,
		RecoverAccumulationAck: func(context.Context, int64) error { return nil },
	})
	t.Cleanup(func() { SetConsumerConfig(prev) })

	lim := new(int64)
	*lim = maxWordAccumulation
	la := new(time.Time)
	*la = lastAnswer
	bcf := backoff.NewExponentialBackOff()
	bcf.InitialInterval = time.Hour // inert check cadence: no timer path runs here
	mr := &MessageRuler{
		chatID:          chatID,
		triggerCh:       make(chan struct{}, 1),
		backoff:         bcf,
		queue:           &queuepool.ChatQueue{Inputs: queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(2)), Outputs: &fakeQueue{}},
		accumulationLim: lim,
		lastAnswer:      la,
	}
	t.Cleanup(func() { _ = cleanups.Load() })
	return mr, ctxBkt, fake, dbPath
}

// stagedMsg builds a record with an explicit timestamp; empty keeps the
// timestamp-less legacy shape.
func stagedMsg(text, timestamp string) models.Message {
	return models.Message{
		Role:      "user",
		Text:      text,
		Timestamp: timestamp,
	}
}

// stage stores records into the accumulation bucket.
func stage(t *testing.T, b *bboltstor.ContextBucket, msgs ...models.Message) {
	t.Helper()
	require.NoError(t, b.StoreMessages("accumulation", msgs))
}

// recordCount reads the stored record count through the plain durable read.
func recordCount(t *testing.T, b *bboltstor.ContextBucket) int {
	t.Helper()
	msgs, err := b.GetCurrentContext("accumulation")
	require.NoError(t, err)
	return len(msgs)
}

// P1: a fresh batch with a stale in-memory lastAnswer receives the full
// window - the stored timestamps govern, not the answer clock.
func TestExpiry_FreshBatch_FullWindow(t *testing.T) {
	const chatID = int64(-9910000001)
	mr, b, fake, _ := newExpiryEnv(t, chatID, time.Now().Add(-4*time.Hour))
	_ = fake
	now := time.Now().Format(time.RFC1123Z)
	stage(t, b, stagedMsg("short fresh one", now), stagedMsg("short fresh two", now))

	require.NoError(t, mr.checkAccumulation(t.Context()))
	assert.Equal(t, 2, recordCount(t, b), "a fresh batch must not be expired")
}

// P2: a batch whose OLDEST record exceeds the window is expired even with a
// recent lastAnswer.
func TestExpiry_OldestRecordAge_Governs(t *testing.T) {
	const chatID = int64(-9910000002)
	mr, b, _, _ := newExpiryEnv(t, chatID, time.Now())
	old := time.Now().Add(-accumulationFlushInterval - time.Hour).Format(time.RFC1123Z)
	stage(t, b, stagedMsg("old record", old), stagedMsg("new record", time.Now().Format(time.RFC1123Z)))

	require.NoError(t, mr.checkAccumulation(t.Context()))
	assert.Zero(t, recordCount(t, b), "an expired batch must be cleaned up")
}

// P3: the decision is a pure function of storage - a fresh ruler against
// the same bucket reaches the same verdicts, with no in-memory carry-over.
func TestExpiry_SurvivesActorRestart(t *testing.T) {
	const chatID = int64(-9910000003)
	stale := time.Now().Add(-4 * time.Hour)
	mr1, b, _, _ := newExpiryEnv(t, chatID, stale)

	recent := time.Now().Add(-time.Hour).Format(time.RFC1123Z)
	stage(t, b, stagedMsg("still inside window", recent))
	require.NoError(t, mr1.checkAccumulation(t.Context()))
	assert.Equal(t, 1, recordCount(t, b), "recent record survives a stale-memory ruler")

	// A fresh ruler (respawn: new in-memory state) sees the same storage;
	// the record is still inside the window regardless of the ruler's
	// memory.
	freshRuler := *mr1
	freshRuler.lastAnswer = new(time.Time)
	*freshRuler.lastAnswer = time.Now()
	require.NoError(t, freshRuler.checkAccumulation(t.Context()))
	assert.Equal(t, 1, recordCount(t, b))

	// Aging the stored record past the window flips the verdict for another
	// fresh ruler - storage alone decides.
	aged := time.Now().Add(-accumulationFlushInterval - time.Minute).Format(time.RFC1123Z)
	agedMsg := stagedMsg("aged", aged)
	require.NoError(t, b.StoreAndSwitchContext("accumulation", []*models.Message{&agedMsg}))
	require.NoError(t, freshRuler.checkAccumulation(t.Context()))
	assert.Zero(t, recordCount(t, b))
}

// P4: a failing cleanup surfaces as an error, leaves the records intact,
// and the next check retries.
func TestCleanupFailure_RecordsIntact_Retried(t *testing.T) {
	const chatID = int64(-9910000004)
	mr, b, fake, _ := newExpiryEnv(t, chatID, time.Now())
	old := time.Now().Add(-accumulationFlushInterval - time.Hour).Format(time.RFC1123Z)
	stage(t, b, stagedMsg("old record", old))

	cleanupErr := errors.New("injected cleanup failure")
	var calls atomic.Int64
	fake.cleanupFunc = func(_ context.Context, _ int64) error {
		calls.Add(1)
		return cleanupErr
	}

	err := mr.checkAccumulation(t.Context())
	require.ErrorIs(t, err, cleanupErr, "the cleanup failure must surface")
	assert.Equal(t, 1, recordCount(t, b), "records stay intact after a failed cleanup")

	// The next check retries and now succeeds (with the production-shape
	// clearing behavior).
	fake.cleanupFunc = func(_ context.Context, _ int64) error {
		calls.Add(1)
		return b.StoreAndSwitchContext("accumulation", []*models.Message{})
	}
	require.NoError(t, mr.checkAccumulation(t.Context()))
	assert.Equal(t, int64(2), calls.Load(), "the failed cleanup is retried on the next check")
	assert.Zero(t, recordCount(t, b))
}

// P5: a timestamp-less legacy record is normalized on the first
// identity-bearing read - assigned once, persisted at the same identity,
// stable across a second read and a repository reopen.
func TestLegacyRecord_NormalizedOnFirstRead(t *testing.T) {
	const chatID = int64(-9910000005)
	_, b, _, dbPath := newExpiryEnv(t, chatID, time.Now())
	stage(t, b, stagedMsg("legacy body", ""), stagedMsg("timestamped body", time.Now().Format(time.RFC1123Z)))

	before, err := b.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, before, 2)

	arrival := time.Now().Truncate(time.Second).Add(-time.Minute)
	keyed, err := b.GetCurrentContextWithNormalizedTimestamps("accumulation", arrival)
	require.NoError(t, err)
	require.Len(t, keyed, 2)
	for i, km := range keyed {
		assert.Equal(t, before[i].Identity, km.Identity, "normalization preserves record identity")
	}
	assert.Equal(t, arrival.Format(time.RFC1123Z), keyed[0].Msg.Timestamp,
		"the legacy record receives the arrival timestamp once")
	assert.NotEmpty(t, keyed[1].Msg.Timestamp, "existing timestamps stay authoritative")
	assert.Equal(t, "legacy body", keyed[0].Msg.Text, "text is untouched")

	// A second read at a different arrival time never rewrites the stamp.
	keyed2, err := b.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
	require.NoError(t, err)
	assert.Equal(t, keyed[0].Msg.Timestamp, keyed2[0].Msg.Timestamp)

	// The persisted normalization survives close and reopen. The original
	// handle must close first: the database file is flock-serialized.
	require.NoError(t, b.DB.Close())
	reopened, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer reopened.Close()
	rbIf, err := reopened.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	rb, ok := rbIf.(*bboltstor.ContextBucket)
	require.True(t, ok)
	after, err := rb.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
	require.NoError(t, err)
	assert.Equal(t, keyed[0].Msg.Timestamp, after[0].Msg.Timestamp)
	assert.Equal(t, "legacy body", after[0].Msg.Text)
}

// P6: ingestion stamps timestamp-less messages on the stored copy; the
// caller's carriage is never mutated and existing stamps survive.
func TestIngestion_NormalizesEmptyTimestamp(t *testing.T) {
	const chatID = int64(-9910000006)
	mr, b, _, _ := newExpiryEnv(t, chatID, time.Now())
	_ = mr

	carriage := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeGroup,
		Msg:     models.NewMessage(false, 1, "u", "user", "ingested body", "", ""),
	}
	require.NoError(t, accumulationMessage(chatID, carriage))
	assert.Empty(t, carriage.Msg.Timestamp, "the caller's message is never mutated")

	stored, err := b.GetCurrentContext("accumulation")
	require.NoError(t, err)
	require.Len(t, stored, 1)
	_, err = time.Parse(time.RFC1123Z, stored[0].Timestamp)
	assert.NoError(t, err, "the stored copy carries an RFC1123Z arrival timestamp")

	existing := time.Now().Add(-time.Hour).Format(time.RFC1123Z)
	require.NoError(t, accumulationMessage(chatID, &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeGroup,
		Msg:     &models.Message{Role: "user", Text: "already stamped", Timestamp: existing},
	}))
	stored, err = b.GetCurrentContext("accumulation")
	require.NoError(t, err)
	require.Len(t, stored, 2)
	assert.Equal(t, existing, stored[1].Timestamp, "an existing timestamp is never overwritten")
}

// An unparseable nonempty timestamp is observable damage: the check errors,
// records are retained, and cleanup never fires on a guess.
func TestExpiry_InvalidTimestamp_ErrorsAndRetains(t *testing.T) {
	const chatID = int64(-9910000007)
	mr, b, _, _ := newExpiryEnv(t, chatID, time.Now())
	stage(t, b, stagedMsg("corrupt clock", "not-a-timestamp"))

	err := mr.checkAccumulation(t.Context())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid accumulation expiry metadata")
	assert.Equal(t, 1, recordCount(t, b), "records with damaged metadata are retained")
}

// A mid-transaction normalization failure rolls the WHOLE transaction back:
// sibling records normalized earlier in the same iteration keep their empty
// timestamps.
func TestNormalization_RollsBackOnCorruptRecord(t *testing.T) {
	const chatID = int64(-9910000008)
	_, b, _, _ := newExpiryEnv(t, chatID, time.Now())
	stage(t, b, stagedMsg("legacy sibling", ""))

	// Corrupt a second record in place: a valid 8-byte record key holding
	// bytes that are not JSON. Records iterate in key order, so the legacy
	// sibling is seen - and normalized - before the corrupt one fails the
	// transaction.
	var corruptKey [8]byte
	binary.BigEndian.PutUint64(corruptKey[:], 9999)
	require.NoError(t, b.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(b.CtxBucketName))
		require.NotNil(t, contexts)
		ptr := contexts.Get([]byte("accumulation_current"))
		require.NotNil(t, ptr)
		nested := contexts.Bucket(ptr)
		require.NotNil(t, nested)
		return nested.Put(corruptKey[:], []byte("not json at all"))
	}))

	_, err := b.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
	require.Error(t, err, "the corrupt record must fail the read")

	// Rollback proof, read raw: the sibling's normalization was rolled back
	// with the failed transaction, so its stored bytes still carry an empty
	// timestamp. (The decoding reads cannot be used here - they fail on the
	// deliberately corrupt record too.)
	var siblingTimestamp string
	require.NoError(t, b.DB.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(b.CtxBucketName))
		require.NotNil(t, contexts)
		ptr := contexts.Get([]byte("accumulation_current"))
		require.NotNil(t, ptr)
		nested := contexts.Bucket(ptr)
		require.NotNil(t, nested)
		return nested.ForEach(func(k, v []byte) error {
			if len(k) != 8 {
				return nil
			}
			msg, err := messagestorage.Decode(v)
			if err != nil {
				return nil //nolint:nilerr // Skip the deliberately corrupt record while checking the intact sibling's rollback.
			}
			siblingTimestamp = msg.Timestamp
			return nil
		})
	}))
	assert.Empty(t, siblingTimestamp,
		"the earlier sibling's normalization rolled back with the transaction")
}

// A real-storage cleanup fault surfaces and rolls back: the active-context
// pointer is destroyed at cleanup time, so the production-shaped clear
// fails before touching any record bytes, and the error reaches the caller
// with the records still on disk.
func TestCleanupFault_RealStorage_RollsBack(t *testing.T) {
	const chatID = int64(-9910000009)
	mr, b, fake, _ := newExpiryEnv(t, chatID, time.Now())
	old := time.Now().Add(-accumulationFlushInterval - time.Hour).Format(time.RFC1123Z)
	stage(t, b, stagedMsg("old record", old))

	// Capture the active nested bucket's name for direct verification: the
	// fault deletes the pointer key, so the bucket is only reachable by
	// name afterwards.
	var nestedName []byte
	require.NoError(t, b.DB.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(b.CtxBucketName))
		require.NotNil(t, contexts)
		// Get's bytes are only valid inside this transaction: copy them.
		ptr := contexts.Get([]byte("accumulation_current"))
		require.NotNil(t, ptr)
		nestedName = append([]byte(nil), ptr...)
		return nil
	}))

	fake.cleanupFunc = func(_ context.Context, _ int64) error {
		// The real-storage fault: destroy the pointer key first, then run
		// the production-shaped clear, which fails before any mutation.
		if err := b.DB.Update(func(tx *bbolt.Tx) error {
			return tx.Bucket([]byte(b.CtxBucketName)).Delete([]byte("accumulation_current"))
		}); err != nil {
			return err
		}
		return b.StoreAndSwitchContext("accumulation", []*models.Message{})
	}

	err := mr.checkAccumulation(t.Context())
	require.Error(t, err, "the real-storage cleanup fault must surface")
	assert.Contains(t, err.Error(), "not found")

	// Rollback proof by raw bytes: the record survives untouched inside the
	// (now unreferenced) nested bucket.
	var body string
	require.NoError(t, b.DB.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(b.CtxBucketName))
		require.NotNil(t, contexts)
		nested := contexts.Bucket(nestedName)
		require.NotNil(t, nested)
		return nested.ForEach(func(k, v []byte) error {
			if len(k) != 8 {
				return nil
			}
			msg, err := messagestorage.Decode(v)
			if err != nil {
				return err
			}
			body = msg.Text
			return nil
		})
	}))
	assert.Equal(t, "old record", body, "record bytes intact after the failed cleanup")
}

// A committed acknowledgment intent survives normalization: identities read
// through the normalized read still consume exactly their records when the
// recovery runs afterwards.
func TestNormalization_PreservesCommittedIntentConsumption(t *testing.T) {
	const chatID = int64(-9910000010)
	dbPath := filepath.Join(t.TempDir(), "intent.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	bucketIf, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	b, ok := bucketIf.(*bboltstor.ContextBucket)
	require.True(t, ok)

	stage(t, b, stagedMsg("legacy body", ""), stagedMsg("stamped body", time.Now().Format(time.RFC1123Z)))

	// The normalized read assigns the legacy stamp AND returns identities;
	// those identities feed the committed intent envelope.
	keyed, err := b.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
	require.NoError(t, err)
	require.Len(t, keyed, 2)
	assert.NotEmpty(t, keyed[0].Msg.Timestamp, "legacy stamp normalized")

	identities := make([]bboltstor.RecordIdentity, 0, len(keyed))
	for _, km := range keyed {
		identities = append(identities, km.Identity)
	}
	envelope, err := json.Marshal(map[string]any{
		"identities": identities,
		"stage":      "committed",
	})
	require.NoError(t, err)
	require.NoError(t, b.Set(ctxbuild.KeyAccumulationAckIntent, envelope))

	// Recovery consumes exactly the intent's records, post-normalization.
	require.NoError(t, msghandler.RecoverAccumulationAck(t.Context(), repo, chatID))

	remaining, err := b.GetCurrentContext("accumulation")
	require.NoError(t, err)
	assert.Empty(t, remaining, "the committed intent consumed exactly its records")
	cleared, err := b.Get(ctxbuild.KeyAccumulationAckIntent)
	require.NoError(t, err)
	assert.Empty(t, cleared, "the satisfied intent is cleared")
}

// An all-legacy batch (every stamp empty) receives the full window: nothing
// expires on the first decision, and the assigned arrival stamps persist.
func TestExpiry_AllLegacyStamps_FullWindowPersisted(t *testing.T) {
	const chatID = int64(-9910000011)
	mr, b, _, _ := newExpiryEnv(t, chatID, time.Now().Add(-4*time.Hour))
	stage(t, b, stagedMsg("legacy one", ""), stagedMsg("legacy two", ""))

	require.NoError(t, mr.checkAccumulation(t.Context()))
	assert.Equal(t, 2, recordCount(t, b), "an all-legacy batch must never expire on first sight")

	stored, err := b.GetCurrentContext("accumulation")
	require.NoError(t, err)
	for _, msg := range stored {
		_, err := time.Parse(time.RFC1123Z, msg.Timestamp)
		assert.NoError(t, err, "arrival stamps persisted before the first decision")
	}
}

// An empty active bucket through the normalizing read: no records, no
// error - the early return precedes any clock work.
func TestNormalizedRead_EmptyBucket_EarlyReturn(t *testing.T) {
	const chatID = int64(-9910000012)
	_, b, _, _ := newExpiryEnv(t, chatID, time.Now())
	require.NoError(t, b.StoreAndSwitchContext("accumulation", []*models.Message{}))

	keyed, err := b.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
	require.NoError(t, err)
	assert.Empty(t, keyed, "an empty bucket reads back empty with no error")
}

// A record persisted with the legacy RFC3339 stamp is still judged by its
// actual timestamp: fresh records are retained and aged records are cleaned
// up, without the expiry check erroring on the legacy format.
func TestExpiry_LegacyRFC3339Timestamp_Accepted(t *testing.T) {
	const chatID = int64(-9910000013)
	mr, b, _, _ := newExpiryEnv(t, chatID, time.Now())

	fresh := time.Now().Format(time.RFC3339)
	stage(t, b, stagedMsg("legacy fresh", fresh))
	require.NoError(t, mr.checkAccumulation(t.Context()))
	assert.Equal(t, 1, recordCount(t, b), "a fresh legacy record must not be expired")

	aged := time.Now().Add(-accumulationFlushInterval - time.Hour).Format(time.RFC3339)
	agedMsg := stagedMsg("legacy aged", aged)
	require.NoError(t, b.StoreAndSwitchContext("accumulation", []*models.Message{&agedMsg}))
	require.NoError(t, mr.checkAccumulation(t.Context()))
	assert.Zero(t, recordCount(t, b), "an aged legacy record must be cleaned up")
}
