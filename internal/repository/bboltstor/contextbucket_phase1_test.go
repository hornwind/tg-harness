package bboltstor

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

func openP1Bucket(t *testing.T) (*Repository, *ContextBucket, string) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "p1.db")
	repo, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })
	bucket, err := GetContextBucket(repo, "test_contexts")
	require.NoError(t, err)
	return repo, bucket, dbPath
}

func p1PutRawRows(t *testing.T, bucket *ContextBucket, prefix string, rows ...[]byte) {
	t.Helper()
	require.NoError(t, bucket.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(bucket.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("contexts bucket not found")
		}
		ptrKey := prepareKey(prefix, "current")
		ptr := contexts.Get([]byte(ptrKey))
		if ptr == nil {
			return fmt.Errorf("%s not found", ptrKey)
		}
		nested := contexts.Bucket(ptr)
		if nested == nil {
			return fmt.Errorf("nested bucket not found")
		}
		for _, row := range rows {
			key, err := nested.NextSequence()
			if err != nil {
				return err
			}
			if err := nested.Put(u64tob(key), row); err != nil {
				return err
			}
		}
		return nil
	}))
}

func p1RawRows(t *testing.T, bucket *ContextBucket, prefix string) [][]byte {
	t.Helper()
	var rows [][]byte
	require.NoError(t, bucket.DB.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(bucket.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("contexts bucket not found")
		}
		ptrKey := prepareKey(prefix, "current")
		ptr := contexts.Get([]byte(ptrKey))
		if ptr == nil {
			return fmt.Errorf("%s not found", ptrKey)
		}
		nested := contexts.Bucket(ptr)
		if nested == nil {
			return fmt.Errorf("nested bucket not found")
		}
		return nested.ForEach(func(k, v []byte) error {
			if len(k) != 8 {
				return nil
			}
			rows = append(rows, bytes.Clone(v))
			return nil
		})
	}))
	return rows
}

func p1Root(t *testing.T, bucket *ContextBucket, key string) []byte {
	t.Helper()
	value, err := bucket.Get(key)
	require.NoError(t, err)
	return value
}

func p1Pointer(t *testing.T, bucket *ContextBucket, prefix string) []byte {
	t.Helper()
	return p1Root(t, bucket, prepareKey(prefix, "current"))
}

func p1LocalRaw(t *testing.T, m models.Message) []byte {
	t.Helper()
	raw, err := messagestorage.Encode(m)
	require.NoError(t, err)
	return raw
}

func p1Generation(t *testing.T, native string) []byte {
	t.Helper()
	msg, err := messagestorage.NewGeneration(models.Message{}, messagestorage.Origin{
		API:     "openai_chat",
		Backend: "backend",
		Model:   "model",
	}, []json.RawMessage{json.RawMessage(native)}, nil)
	require.NoError(t, err)
	raw, err := messagestorage.Encode(msg)
	require.NoError(t, err)
	return raw
}

func p1ToolResult(t *testing.T, callID, text string) []byte {
	t.Helper()
	msg, err := messagestorage.NewToolResult(models.Message{}, callID, "f", text, nil)
	require.NoError(t, err)
	raw, err := messagestorage.Encode(msg)
	require.NoError(t, err)
	return raw
}

func TestContextBucket_StrictCodecRetainsRawRowsAndNormalizesTimestamp(t *testing.T) {
	repo, bucket, dbPath := openP1Bucket(t)

	legacy := []byte(`{"role":"user","username":"ann","text":"legacy","timestamp":"","unknown":{"n":9007199254740993}}`)
	v1Assistant := []byte(`{"v":1,"role":"assistant","data":{"origin":{"api":"openai_chat","backend":"b","model":"m"},"items":[{"role":"assistant","content":"done","unknown_native":{"k":"v"}}]},"telegram":{"message_id":7,"username":"bot","custom":false},"unknown_top":{"x":1}}`)
	p1PutRawRows(t, bucket, "", legacy, v1Assistant)

	history, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, history, 2)
	assert.Equal(t, "legacy", history[0].Text)
	assert.Equal(t, legacy, []byte(history[0].StorageRecord))
	assert.Equal(t, "done", history[1].Text)
	assert.Equal(t, v1Assistant, []byte(history[1].StorageRecord))

	byName, err := bucket.GetMessages("", "ctxA")
	require.NoError(t, err)
	require.Len(t, byName, 2)
	assert.Equal(t, legacy, []byte(byName[0].StorageRecord))

	last, err := bucket.GetLastMessage("")
	require.NoError(t, err)
	require.NotNil(t, last)
	assert.Equal(t, "done", last.Text)
	assert.Equal(t, v1Assistant, []byte(last.StorageRecord))

	keyed, err := bucket.GetCurrentContextWithKeys("")
	require.NoError(t, err)
	require.Len(t, keyed, 2)
	assert.Equal(t, legacy, []byte(keyed[0].Msg.StorageRecord))
	assert.Equal(t, v1Assistant, []byte(keyed[1].Msg.StorageRecord))

	arrival := time.Date(2026, time.December, 19, 12, 0, 0, 0, time.UTC)
	normalized, err := bucket.GetCurrentContextWithNormalizedTimestamps("", arrival)
	require.NoError(t, err)
	require.Len(t, normalized, 2)
	stamp := arrival.Format(time.RFC1123Z)
	for _, km := range normalized {
		assert.Equal(t, stamp, km.Msg.Timestamp)
	}

	stored := p1RawRows(t, bucket, "")
	require.Len(t, stored, 2)
	assert.Equal(t, []byte(normalized[0].Msg.StorageRecord), stored[0])
	assert.Equal(t, []byte(normalized[1].Msg.StorageRecord), stored[1])

	var legacyObject map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(stored[0], &legacyObject))
	assert.Equal(t, `{"n":9007199254740993}`, string(legacyObject["unknown"]))
	assert.Equal(t, `"ann"`, string(legacyObject["username"]))
	var legacyTimestamp string
	require.NoError(t, json.Unmarshal(legacyObject["timestamp"], &legacyTimestamp))
	assert.Equal(t, stamp, legacyTimestamp)

	var v1Object map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(stored[1], &v1Object))
	assert.Equal(t, `{"x":1}`, string(v1Object["unknown_top"]))
	var telegram map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(v1Object["telegram"], &telegram))
	assert.Equal(t, "false", string(telegram["custom"]))
	var v1Timestamp string
	require.NoError(t, json.Unmarshal(telegram["timestamp"], &v1Timestamp))
	assert.Equal(t, stamp, v1Timestamp)
	_, topLevelTimestamp := v1Object["timestamp"]
	assert.False(t, topLevelTimestamp, "v1 timestamp belongs under telegram")

	require.NoError(t, repo.DB.Close())
	reopened, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	defer reopened.Close()
	reopenedBucket, err := GetContextBucket(reopened, "test_contexts")
	require.NoError(t, err)
	reopenedRaw := p1RawRows(t, reopenedBucket, "")
	assert.Equal(t, stored, reopenedRaw)
	reopenedHistory, err := reopenedBucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, reopenedHistory, 2)
	assert.Equal(t, stamp, reopenedHistory[0].Timestamp)
	assert.Equal(t, stamp, reopenedHistory[1].Timestamp)
}

func TestContextBucket_UnknownVersionFailsClosedAndDiscardsOutput(t *testing.T) {
	valid := p1LocalRaw(t, models.Message{Role: "user", Text: "valid"})
	unknown := []byte(`{"v":2,"role":"user","data":{"parts":[{"type":"text","text":"future"}]}}`)

	newSeeded := func(t *testing.T) (*Repository, *ContextBucket) {
		t.Helper()
		repo, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", valid, unknown)
		return repo, bucket
	}

	t.Run("GetCurrentContext", func(t *testing.T) {
		_, bucket := newSeeded(t)
		msgs, err := bucket.GetCurrentContext("")
		require.ErrorIs(t, err, messagestorage.ErrInvalidRecord)
		assert.Nil(t, msgs)
	})

	t.Run("GetMessages", func(t *testing.T) {
		_, bucket := newSeeded(t)
		msgs, err := bucket.GetMessages("", "ctxA")
		require.ErrorIs(t, err, messagestorage.ErrInvalidRecord)
		assert.Nil(t, msgs)
	})

	t.Run("GetLastMessage", func(t *testing.T) {
		_, bucket := newSeeded(t)
		msg, err := bucket.GetLastMessage("")
		require.ErrorIs(t, err, messagestorage.ErrInvalidRecord)
		assert.Nil(t, msg)
	})

	t.Run("GetCurrentContextWithKeys", func(t *testing.T) {
		_, bucket := newSeeded(t)
		keyed, err := bucket.GetCurrentContextWithKeys("")
		require.ErrorIs(t, err, messagestorage.ErrInvalidRecord)
		assert.Nil(t, keyed)
		assert.Nil(t, p1Root(t, bucket, "incarnation"), "failed read must not persist incarnation")
	})

	t.Run("GetCurrentContextWithNormalizedTimestamps", func(t *testing.T) {
		_, bucket := newSeeded(t)
		_, err := bucket.GetCurrentContextWithNormalizedTimestamps("", time.Now())
		require.ErrorIs(t, err, messagestorage.ErrInvalidRecord)
		raw := p1RawRows(t, bucket, "")
		require.Len(t, raw, 2)
		assert.Equal(t, valid, raw[0], "earlier normalization must roll back")
		assert.Equal(t, unknown, raw[1])
		assert.Empty(t, p1Root(t, bucket, "incarnation"))
	})

	t.Run("ReadCompactionState", func(t *testing.T) {
		_, bucket := newSeeded(t)
		history, values, revision, err := bucket.ReadCompactionState([]string{"compacted_context"})
		require.ErrorIs(t, err, messagestorage.ErrInvalidRecord)
		assert.Nil(t, history)
		assert.Nil(t, values)
		assert.Empty(t, revision)
	})

	t.Run("ShrinkTo", func(t *testing.T) {
		_, bucket := newSeeded(t)
		beforeRows := p1RawRows(t, bucket, "")
		beforePointer := p1Pointer(t, bucket, "")
		err := bucket.ShrinkTo("", 1)
		require.ErrorIs(t, err, messagestorage.ErrInvalidRecord)
		assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
		assert.Equal(t, beforePointer, p1Pointer(t, bucket, ""))
		assert.Empty(t, p1Root(t, bucket, "incarnation"))
	})
}

func TestContextBucket_ForeignActiveStorageInspectionAndBlockedUse(t *testing.T) {
	_, bucket, _ := openP1Bucket(t)

	legacy := []byte(`{"role":"user","username":"ann","text":"hello"}`)
	v1Local := p1LocalRaw(t, models.Message{Role: "assistant", Text: "local reply"})
	foreign := []byte(`{"v":1,"role":"assistant","data":{"origin":{"api":"anthropic_messages","backend":"anthropic","model":"m"},"items":[{"type":"thinking","thinking":"Need weather","signature":"opaque-signature"},{"type":"text","text":"Checking."}]},"unknown":"keep"}`)
	p1PutRawRows(t, bucket, "", legacy, v1Local, foreign)

	history, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, history, 3)
	assert.Equal(t, legacy, []byte(history[0].StorageRecord))
	assert.Equal(t, "local reply", history[1].Text)
	assert.Equal(t, v1Local, []byte(history[1].StorageRecord))
	assert.Equal(t, foreign, []byte(history[2].StorageRecord))

	beforeRows := p1RawRows(t, bucket, "")
	beforePointer := p1Pointer(t, bucket, "")

	_, _, _, err = bucket.ReadCompactionState(nil)
	require.ErrorIs(t, err, messagestorage.ErrUnsupportedProjection)
	assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
	assert.Equal(t, beforePointer, p1Pointer(t, bucket, ""))

	err = bucket.ShrinkTo("", 1)
	require.ErrorIs(t, err, messagestorage.ErrUnsupportedProjection)
	assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
	assert.Equal(t, beforePointer, p1Pointer(t, bucket, ""))
	assert.Empty(t, p1Root(t, bucket, "incarnation"))
}

func TestContextBucket_ShrinkToAdvancesCutsThroughToolGroups(t *testing.T) {
	gen := p1Generation(t, `{"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"f","arguments":"{}"}}]}`)
	resA := p1ToolResult(t, "a", "a")
	resB := p1ToolResult(t, "b", "b")
	user := []byte(`{"role":"user","username":"ann","text":"go","unknown":1}`)
	final := p1LocalRaw(t, models.Message{Role: "assistant", Text: "done"})
	all := [][]byte{user, gen, resA, resB, final}

	cases := []struct {
		name string
		keep int
		from int
	}{
		{name: "cut through B", keep: 1, from: 4},
		{name: "cut before B", keep: 2, from: 4},
		{name: "cut before A", keep: 3, from: 4},
		{name: "cut after generation", keep: 4, from: 1},
		{name: "cut at zero", keep: 5, from: 0},
		{name: "keep more than exist", keep: 6, from: 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, bucket, _ := openP1Bucket(t)
			p1PutRawRows(t, bucket, "", all...)

			require.NoError(t, bucket.ShrinkTo("", tc.keep))
			assert.Equal(t, all[tc.from:], p1RawRows(t, bucket, ""))
		})
	}

	t.Run("keep last message", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", all...)
		require.NoError(t, bucket.ShrinkTo("", 1))
		assert.Equal(t, all[4:], p1RawRows(t, bucket, ""))
	})

	t.Run("group covering entire history drops all", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		group := [][]byte{gen, resA, resB}
		p1PutRawRows(t, bucket, "", group...)
		require.NoError(t, bucket.ShrinkTo("", 1))
		assert.Empty(t, p1RawRows(t, bucket, ""))
	})

	t.Run("accumulation localized records", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{
			{Role: "user", Text: "one"},
			{Role: "user", Text: "two"},
		}))
		before := p1RawRows(t, bucket, "accumulation")
		require.Len(t, before, 2)
		require.NoError(t, bucket.ShrinkTo("accumulation", 1))
		assert.Equal(t, before[1:], p1RawRows(t, bucket, "accumulation"))
	})
}

func TestContextBucket_ReadCompactionStateIsNonMutatingAndCopiesValues(t *testing.T) {
	_, bucket, _ := openP1Bucket(t)

	legacy := []byte(`{"role":"user","username":"ann","text":"legacy","timestamp":"Mon, 01 Jan 2024 00:00:00 +0000"}`)
	v1 := p1LocalRaw(t, models.Message{Role: "assistant", Text: "reply", Timestamp: "Mon, 01 Jan 2024 00:01:00 +0000"})
	p1PutRawRows(t, bucket, "", legacy, v1)
	require.NoError(t, bucket.Set("compacted_context", []byte("old summary")))

	beforeRows := p1RawRows(t, bucket, "")
	beforePointer := p1Pointer(t, bucket, "")

	history, values, revision, err := bucket.ReadCompactionState([]string{"compacted_context", "pinned_memory"})
	require.NoError(t, err)
	require.Len(t, history, 2)
	assert.Equal(t, legacy, []byte(history[0].StorageRecord))
	assert.Equal(t, v1, []byte(history[1].StorageRecord))
	assert.Equal(t, []byte("old summary"), values["compacted_context"])
	assert.Contains(t, values, "pinned_memory")
	assert.Nil(t, values["pinned_memory"])
	assert.NotEmpty(t, revision)

	values["compacted_context"][0] = 'X'
	assert.Equal(t, []byte("old summary"), p1Root(t, bucket, "compacted_context"),
		"returned root values must be defensive copies")

	assert.Nil(t, p1Root(t, bucket, "incarnation"),
		"legacy read must not assign an incarnation token")
	assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
	assert.Equal(t, beforePointer, p1Pointer(t, bucket, ""))

	t.Run("corrupt rows do not mutate", func(t *testing.T) {
		_, corruptBucket, _ := openP1Bucket(t)
		p1PutRawRows(t, corruptBucket, "", legacy, []byte("not json"))
		history, values, revision, err := corruptBucket.ReadCompactionState([]string{"compacted_context"})
		require.Error(t, err)
		assert.Nil(t, history)
		assert.Nil(t, values)
		assert.Empty(t, revision)
		assert.Nil(t, p1Root(t, corruptBucket, "incarnation"))
		assert.Equal(t, [][]byte{legacy, []byte("not json")}, p1RawRows(t, corruptBucket, ""))
	})
}

func TestContextBucket_CommitCompactionStateAtomic(t *testing.T) {
	t.Run("retains raw rows and writes updates atomically across reopen", func(t *testing.T) {
		repo, bucket, dbPath := openP1Bucket(t)
		legacy := []byte(`{"role":"user","username":"ann","text":"go","unknown":{"n":9007199254740993}}`)
		gen := p1Generation(t, `{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"city\":\"Paris\"}"}}]}`)
		result := p1ToolResult(t, "c1", "18 C")
		historyRaw := [][]byte{legacy, gen, result}
		p1PutRawRows(t, bucket, "", historyRaw...)
		require.NoError(t, bucket.Set("compacted_context", []byte("old")))

		expected, values, revision, err := bucket.ReadCompactionState([]string{"compacted_context", "pinned_memory", "merkle_tree"})
		require.NoError(t, err)
		oldIncarnation := p1Root(t, bucket, "incarnation")
		oldPointer := p1Pointer(t, bucket, "")

		updates := map[string][]byte{
			"compacted_context": []byte("new summary"),
			"merkle_tree":       []byte("baseline"),
			"pinned_memory":     []byte("pinned update"),
		}
		require.NoError(t, bucket.CommitCompactionState(expected, values, revision, expected, updates))

		assert.Equal(t, historyRaw, p1RawRows(t, bucket, ""))
		assert.Equal(t, []byte("new summary"), p1Root(t, bucket, "compacted_context"))
		assert.Equal(t, []byte("baseline"), p1Root(t, bucket, "merkle_tree"))
		assert.Equal(t, []byte("pinned update"), p1Root(t, bucket, "pinned_memory"))
		assert.NotEqual(t, oldPointer, p1Pointer(t, bucket, ""))
		assert.NotEqual(t, oldIncarnation, p1Root(t, bucket, "incarnation"))

		require.NoError(t, repo.DB.Close())
		reopened, err := OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer reopened.Close()
		reopenedBucket, err := GetContextBucket(reopened, "test_contexts")
		require.NoError(t, err)
		assert.Equal(t, historyRaw, p1RawRows(t, reopenedBucket, ""))
		assert.Equal(t, []byte("new summary"), p1Root(t, reopenedBucket, "compacted_context"))
	})

	t.Run("stale after same-bucket append", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", p1LocalRaw(t, models.Message{Role: "user", Text: "one"}))
		expected, values, revision, err := bucket.ReadCompactionState([]string{"compacted_context"})
		require.NoError(t, err)
		p1PutRawRows(t, bucket, "", p1LocalRaw(t, models.Message{Role: "assistant", Text: "late"}))
		beforeRows := p1RawRows(t, bucket, "")

		err = bucket.CommitCompactionState(expected, values, revision, expected, map[string][]byte{
			"compacted_context": []byte("new"),
		})
		require.Error(t, err)
		assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
		assert.Nil(t, p1Root(t, bucket, "compacted_context"))
	})

	t.Run("stale after root key update", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", p1LocalRaw(t, models.Message{Role: "user", Text: "one"}))
		require.NoError(t, bucket.Set("compacted_context", []byte("old")))
		expected, values, revision, err := bucket.ReadCompactionState([]string{"compacted_context"})
		require.NoError(t, err)
		require.NoError(t, bucket.Set("compacted_context", []byte("changed elsewhere")))
		beforeRows := p1RawRows(t, bucket, "")

		err = bucket.CommitCompactionState(expected, values, revision, expected, map[string][]byte{
			"compacted_context": []byte("new"),
		})
		require.Error(t, err)
		assert.Equal(t, []byte("changed elsewhere"), p1Root(t, bucket, "compacted_context"))
		assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
	})

	t.Run("stale after switch and bucket reuse", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		msg := p1LocalRaw(t, models.Message{Role: "user", Text: "one"})
		p1PutRawRows(t, bucket, "", msg)
		oldPointer := p1Pointer(t, bucket, "")
		expected, values, revision, err := bucket.ReadCompactionState(nil)
		require.NoError(t, err)

		require.NoError(t, bucket.StoreAndSwitchContext("", []*models.Message{}))
		require.NoError(t, bucket.StoreAndSwitchContext("", expected))
		assert.Equal(t, oldPointer, p1Pointer(t, bucket, ""), "pointer name is reused")
		assert.Equal(t, [][]byte{msg}, p1RawRows(t, bucket, ""), "raw rows match the old snapshot")

		err = bucket.CommitCompactionState(expected, values, revision, expected, map[string][]byte{
			"compacted_context": []byte("new"),
		})
		require.Error(t, err, "revision must detect switch and bucket reuse")
		assert.Nil(t, p1Root(t, bucket, "compacted_context"))
	})

	t.Run("invalid tail group and failed write roll back", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", p1LocalRaw(t, models.Message{Role: "user", Text: "one"}))
		require.NoError(t, bucket.Set("compacted_context", []byte("old")))
		expected, values, revision, err := bucket.ReadCompactionState([]string{"compacted_context"})
		require.NoError(t, err)
		oldRows := p1RawRows(t, bucket, "")
		oldPointer := p1Pointer(t, bucket, "")
		oldIncarnation := p1Root(t, bucket, "incarnation")

		orphan, err := messagestorage.Decode(p1ToolResult(t, "c1", "orphan"))
		require.NoError(t, err)
		tail := []*models.Message{&orphan}
		err = bucket.CommitCompactionState(expected, values, revision, tail, map[string][]byte{
			"compacted_context": []byte("new"),
		})
		require.Error(t, err)
		assert.Equal(t, oldRows, p1RawRows(t, bucket, ""))
		assert.Equal(t, []byte("old"), p1Root(t, bucket, "compacted_context"))
		assert.Equal(t, oldPointer, p1Pointer(t, bucket, ""))
		assert.Equal(t, oldIncarnation, p1Root(t, bucket, "incarnation"))

		err = bucket.CommitCompactionState(expected, values, revision, expected, map[string][]byte{
			"compacted_context": []byte("new"),
			"":                  []byte("invalid key"),
		})
		require.Error(t, err)
		assert.Equal(t, oldRows, p1RawRows(t, bucket, ""))
		assert.Equal(t, []byte("old"), p1Root(t, bucket, "compacted_context"))
		assert.Equal(t, oldPointer, p1Pointer(t, bucket, ""))
		assert.Equal(t, oldIncarnation, p1Root(t, bucket, "incarnation"))
	})

	t.Run("foreign tail is rejected without mutation", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", p1LocalRaw(t, models.Message{Role: "user", Text: "one"}))
		expected, values, revision, err := bucket.ReadCompactionState([]string{"compacted_context"})
		require.NoError(t, err)
		oldRows := p1RawRows(t, bucket, "")
		oldPointer := p1Pointer(t, bucket, "")

		foreignRaw := []byte(`{"v":1,"role":"assistant","data":{"origin":{"api":"openai_responses","backend":"r","model":"m"},"items":[{"id":"rs_1","type":"reasoning","summary":[],"encrypted_content":"opaque"}]}}`)
		foreign, err := messagestorage.Decode(foreignRaw)
		require.NoError(t, err)
		tail := []*models.Message{&foreign}
		err = bucket.CommitCompactionState(expected, values, revision, tail, map[string][]byte{
			"compacted_context": []byte("new"),
		})
		require.ErrorIs(t, err, messagestorage.ErrUnsupportedProjection)
		assert.Equal(t, oldRows, p1RawRows(t, bucket, ""))
		assert.Equal(t, oldPointer, p1Pointer(t, bucket, ""))
		assert.Nil(t, p1Root(t, bucket, "compacted_context"))
	})

	t.Run("empty tail clears active history", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", p1LocalRaw(t, models.Message{Role: "user", Text: "one"}))
		expected, values, revision, err := bucket.ReadCompactionState([]string{"compacted_context"})
		require.NoError(t, err)
		require.NoError(t, bucket.CommitCompactionState(expected, values, revision, nil, map[string][]byte{
			"compacted_context": []byte("all done"),
		}))
		assert.Empty(t, p1RawRows(t, bucket, ""))
		assert.Equal(t, []byte("all done"), p1Root(t, bucket, "compacted_context"))
	})
}

func TestContextBucket_CommitAccumulationTurnAtomic(t *testing.T) {
	const key = "accumulation_ack_intent"
	expected := []byte(`{"identities":[],"stage":"generating"}`)
	committed := []byte(`{"identities":[],"stage":"committed"}`)

	t.Run("appends main rows and advances intent in one transaction", func(t *testing.T) {
		repo, bucket, dbPath := openP1Bucket(t)
		existing := []byte(`{"role":"user","username":"ann","text":"existing","unknown":3}`)
		p1PutRawRows(t, bucket, "", existing)
		require.NoError(t, bucket.Set(key, expected))

		legacyReplacement, err := messagestorage.Decode([]byte(`{"role":"assistant","username":"bot","text":"kept raw","timestamp":"Mon, 01 Jan 2024 00:00:00 +0000","unknown":4}`))
		require.NoError(t, err)
		messages := []models.Message{
			{Role: "user", Text: "replacement"},
			legacyReplacement,
		}
		require.NoError(t, bucket.CommitAccumulationTurn(messages, key, expected, committed))

		rows := p1RawRows(t, bucket, "")
		require.Len(t, rows, 3)
		assert.Equal(t, existing, rows[0])
		assert.NotEmpty(t, rows[1])
		assert.Equal(t, []byte(legacyReplacement.StorageRecord), rows[2])
		assert.Equal(t, committed, p1Root(t, bucket, key))

		decoded, err := bucket.GetCurrentContext("")
		require.NoError(t, err)
		require.Len(t, decoded, 3)
		assert.Equal(t, "replacement", decoded[1].Text)
		assert.Equal(t, "kept raw", decoded[2].Text)

		require.NoError(t, repo.DB.Close())
		reopened, err := OpenOrCreateRepository(dbPath, "")
		require.NoError(t, err)
		defer reopened.Close()
		reopenedBucket, err := GetContextBucket(reopened, "test_contexts")
		require.NoError(t, err)
		assert.Equal(t, committed, p1Root(t, reopenedBucket, key))
		assert.Equal(t, rows, p1RawRows(t, reopenedBucket, ""))
	})

	t.Run("mismatched or missing intent leaves state unchanged", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", p1LocalRaw(t, models.Message{Role: "user", Text: "existing"}))
		require.NoError(t, bucket.Set(key, []byte(`{"identities":[],"stage":"other"}`)))
		beforeRows := p1RawRows(t, bucket, "")
		beforeIntent := p1Root(t, bucket, key)

		err := bucket.CommitAccumulationTurn([]models.Message{{Role: "user", Text: "new"}}, key, expected, committed)
		require.Error(t, err)
		assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
		assert.Equal(t, beforeIntent, p1Root(t, bucket, key))

		require.NoError(t, bucket.Set(key, nil))
		err = bucket.CommitAccumulationTurn([]models.Message{{Role: "user", Text: "new"}}, key, expected, committed)
		require.Error(t, err)
		assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
		assert.Empty(t, p1Root(t, bucket, key))
	})

	t.Run("invalid input leaves state unchanged", func(t *testing.T) {
		_, bucket, _ := openP1Bucket(t)
		p1PutRawRows(t, bucket, "", p1LocalRaw(t, models.Message{Role: "user", Text: "existing"}))
		require.NoError(t, bucket.Set(key, expected))
		beforeRows := p1RawRows(t, bucket, "")

		err := bucket.CommitAccumulationTurn([]models.Message{{Role: "tool", Text: "no capture"}}, key, expected, committed)
		require.Error(t, err)
		assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
		assert.Equal(t, expected, p1Root(t, bucket, key))

		err = bucket.CommitAccumulationTurn([]models.Message{{Role: "user", Text: "new"}}, key, nil, committed)
		require.Error(t, err)
		assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
		assert.Equal(t, expected, p1Root(t, bucket, key))

		err = bucket.CommitAccumulationTurn([]models.Message{{Role: "user", Text: "new"}}, "", expected, committed)
		require.Error(t, err)
		assert.Equal(t, beforeRows, p1RawRows(t, bucket, ""))
		assert.Equal(t, expected, p1Root(t, bucket, key))
	})
}

func TestContextBucket_LocalWritersAndToolHelpersStoreValidatedV1(t *testing.T) {
	_, bucket, _ := openP1Bucket(t)

	local := []models.Message{
		{Role: "user", Text: "hello", Username: "ann", Timestamp: "Mon, 01 Jan 2024 00:00:00 +0000", ReplyContext: "summary", Instructions: "explicit"},
		{Role: "assistant", Text: "local notice"},
		{Role: "system", Text: "rule"},
	}
	genMsg, err := messagestorage.NewGeneration(models.Message{Timestamp: "Mon, 01 Jan 2024 00:01:00 +0000"}, messagestorage.Origin{
		API: "openai_chat", Backend: "backend", Model: "model",
	}, []json.RawMessage{json.RawMessage(`{"role":"assistant","content":"answer"}`)}, nil)
	require.NoError(t, err)
	toolMsg, err := messagestorage.NewToolResult(models.Message{Timestamp: "Mon, 01 Jan 2024 00:02:00 +0000"}, "c1", "f", "result", nil)
	require.NoError(t, err)
	msgs := append(append([]models.Message{}, local...), genMsg, toolMsg)
	require.NoError(t, bucket.StoreMessages("", msgs))

	raw := p1RawRows(t, bucket, "")
	require.Len(t, raw, len(msgs))
	for i, row := range raw {
		var object map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(row, &object))
		assert.Equal(t, "1", string(object["v"]), "row %d must be v1", i)
		_, err := messagestorage.Decode(row)
		require.NoError(t, err, "row %d must decode", i)
	}
	assert.Equal(t, []byte(genMsg.StorageRecord), raw[3])
	assert.Equal(t, []byte(toolMsg.StorageRecord), raw[4])

	history, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, history, len(msgs))
	assert.Equal(t, "summary", history[0].ReplyContext)
	assert.Equal(t, "explicit", history[0].Instructions)
	for i := range history {
		assert.Equal(t, raw[i], []byte(history[i].StorageRecord))
	}
}

func TestContextBucket_RetainedRawRowsSurviveStoreAndSwitchReopen(t *testing.T) {
	repo, bucket, dbPath := openP1Bucket(t)
	legacy := []byte(`{"role":"user","username":"ann","text":"legacy","unknown":{"v":9007199254740993}}`)
	v1 := []byte(`{"v":1,"role":"assistant","data":{"parts":[{"type":"text","text":"v1"}],"unknown_data":true},"unknown_top":"keep"}`)
	p1PutRawRows(t, bucket, "", legacy, v1)

	decoded, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, decoded, 2)
	require.NoError(t, bucket.StoreAndSwitchContext("", decoded))

	raw := p1RawRows(t, bucket, "")
	require.Len(t, raw, 2)
	assert.Equal(t, legacy, raw[0])
	assert.Equal(t, v1, raw[1])

	require.NoError(t, repo.DB.Close())
	reopened, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	defer reopened.Close()
	reopenedBucket, err := GetContextBucket(reopened, "test_contexts")
	require.NoError(t, err)
	assert.Equal(t, [][]byte{legacy, v1}, p1RawRows(t, reopenedBucket, ""))
}
