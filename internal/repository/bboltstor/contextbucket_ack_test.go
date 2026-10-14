package bboltstor

import (
	"encoding/json"

	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func openAckTestBucket(t *testing.T) (*Repository, *ContextBucket) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "ack_test.db")
	repo, err := OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	t.Cleanup(repo.Close)

	bucketAny, err := repo.GetCtxBucket("123456")
	require.NoError(t, err)
	bucket, ok := bucketAny.(*ContextBucket)
	require.True(t, ok)
	return repo, bucket
}

func seedAccumulation(t *testing.T, bucket *ContextBucket, texts ...string) {
	t.Helper()
	msgs := make([]models.Message, 0, len(texts))
	for i, text := range texts {
		msgs = append(msgs, models.Message{
			ID:       i + 1,
			Role:     "user",
			Username: "tester",
			Text:     text,
		})
	}
	require.NoError(t, bucket.StoreMessages("accumulation", msgs))
}

func activeAccumulationPointer(t *testing.T, bucket *ContextBucket) []byte {
	t.Helper()
	raw, err := bucket.Get("accumulation_current")
	require.NoError(t, err)
	require.NotEmpty(t, raw)
	// Copy: bbolt values reference the mmap and go stale across writes.
	out := make([]byte, len(raw))
	copy(out, raw)
	return out
}

// P1: the identity-bearing read returns one identity per stored record, in
// strictly increasing sequence order, with the message content intact and a
// single incarnation shared by all records of one nested-bucket instance.
func TestGetCurrentContextWithKeys_MatchesStoredRecords(t *testing.T) {
	_, bucket := openAckTestBucket(t)
	seedAccumulation(t, bucket, "first", "second", "third")

	keyed, err := bucket.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, keyed, 3)

	for i, km := range keyed {
		assert.Equal(t, uint64(i+1), km.Identity.Sequence,
			"sequences must be strictly increasing in stored order")
	}
	assert.Equal(t, "first", keyed[0].Msg.Text)
	assert.Equal(t, "second", keyed[1].Msg.Text)
	assert.Equal(t, "third", keyed[2].Msg.Text)

	incarnations := map[string]bool{}
	for _, km := range keyed {
		require.NotEmpty(t, km.Identity.Incarnation)
		incarnations[km.Identity.Incarnation] = true
	}
	assert.Len(t, incarnations, 1,
		"records of one nested-bucket instance share one incarnation")

	// The read does not mutate the bucket: a plain read still sees all
	// records and the pointer keeps naming the same nested bucket.
	msgs, err := bucket.GetCurrentContext("accumulation")
	require.NoError(t, err)
	assert.Len(t, msgs, 3)

	// A second identity read is stable: same identities, same incarnation.
	again, err := bucket.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, again, 3)
	for i := range keyed {
		assert.Equal(t, keyed[i].Identity, again[i].Identity)
	}
}

// P2: identity-based removal deletes exactly the listed records; records
// stored after the snapshot survive; the accumulation_current pointer bytes
// are identical before and after (acknowledgment never switches context).
func TestRemoveRecordsByIdentities_DeletesExactlyListedRecords(t *testing.T) {
	_, bucket := openAckTestBucket(t)
	seedAccumulation(t, bucket, "consume-1", "consume-2")

	keyed, err := bucket.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, keyed, 2)

	// A concurrent arrival lands after the snapshot.
	seedAccumulation(t, bucket, "arrived-late")

	ids := []RecordIdentity{keyed[0].Identity, keyed[1].Identity}
	pointerBefore := activeAccumulationPointer(t, bucket)

	require.NoError(t, bucket.RemoveRecordsByIdentities("accumulation", ids))

	remaining, err := bucket.GetCurrentContext("accumulation")
	require.NoError(t, err)
	require.Len(t, remaining, 1)
	assert.Equal(t, "arrived-late", remaining[0].Text,
		"only the snapshot's records are removed; late arrivals survive")

	assert.Equal(t, pointerBefore, activeAccumulationPointer(t, bucket),
		"acknowledgment must never switch the active context")
}

// P3: missing identities and duplicates are no-ops: no error, and every
// other record stays intact.
func TestRemoveRecordsByIdentities_MissingAndDuplicateAreNoOps(t *testing.T) {
	_, bucket := openAckTestBucket(t)
	seedAccumulation(t, bucket, "keep-1", "keep-2")

	keyed, err := bucket.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, keyed, 2)

	missing := RecordIdentity{Incarnation: keyed[0].Identity.Incarnation, Sequence: 99}
	ids := []RecordIdentity{missing, missing, keyed[0].Identity, keyed[0].Identity}

	require.NoError(t, bucket.RemoveRecordsByIdentities("accumulation", ids))

	remaining, err := bucket.GetCurrentContext("accumulation")
	require.NoError(t, err)
	require.Len(t, remaining, 1)
	assert.Equal(t, "keep-2", remaining[0].Text)
}

// The sequence alone is not an identity: after the A/B switch recreates a
// nested bucket, a fresh record can reuse a local sequence (here: A -> B ->
// A again with sequence 1). The old incarnation's identity must not delete
// the new record, while a matching identity still works.
func TestRemoveRecordsByIdentities_IncarnationGuardsKeyReuse(t *testing.T) {
	_, bucket := openAckTestBucket(t)
	seedAccumulation(t, bucket, "old-A-record")

	oldKeyed, err := bucket.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, oldKeyed, 1)
	oldID := oldKeyed[0].Identity

	// A -> B: recreates the next nested bucket and switches to it.
	require.NoError(t, bucket.StoreAndSwitchContext("accumulation", []*models.Message{}))
	seedAccumulation(t, bucket, "new-B-record")

	bKeyed, err := bucket.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, bKeyed, 1)
	assert.Equal(t, uint64(1), bKeyed[0].Identity.Sequence,
		"the recreated bucket restarts its local sequence")
	assert.NotEqual(t, oldID.Incarnation, bKeyed[0].Identity.Incarnation,
		"recreation rotates the incarnation")

	// The stale identity (old incarnation, sequence 1) must not delete the
	// new record (sequence 1 in the current incarnation).
	require.NoError(t, bucket.RemoveRecordsByIdentities("accumulation", []RecordIdentity{oldID}))
	survived, err := bucket.GetCurrentContext("accumulation")
	require.NoError(t, err)
	require.Len(t, survived, 1)
	assert.Equal(t, "new-B-record", survived[0].Text,
		"a stale identity must never delete a fresh record with a reused sequence")

	// A matching identity still removes its record.
	require.NoError(t, bucket.RemoveRecordsByIdentities("accumulation", []RecordIdentity{bKeyed[0].Identity}))
	after, err := bucket.GetCurrentContext("accumulation")
	require.NoError(t, err)
	assert.Empty(t, after)
}

// The intent record is a raw root-bucket key: Set writes it beside tasks and
// compacted_context; an empty value reads back empty (cleared).
func TestAckIntentKeyRoundTripViaSetGet(t *testing.T) {
	_, bucket := openAckTestBucket(t)

	intent := map[string]any{"identities": []RecordIdentity{{Incarnation: "i", Sequence: 1}}, "stage": "generating"}
	data, err := json.Marshal(intent)
	require.NoError(t, err)
	require.NoError(t, bucket.Set("accumulation_ack_intent", data))

	raw, err := bucket.Get("accumulation_ack_intent")
	require.NoError(t, err)
	require.Len(t, raw, len(data))

	require.NoError(t, bucket.Set("accumulation_ack_intent", nil))
	cleared, err := bucket.Get("accumulation_ack_intent")
	require.NoError(t, err)
	assert.Empty(t, cleared)
}
