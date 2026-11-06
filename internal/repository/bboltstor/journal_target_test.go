package bboltstor

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

func newTargetTestRepo(t *testing.T) *Repository {
	t.Helper()
	repo, err := OpenOrCreateRepository(filepath.Join(t.TempDir(), "target.db"), "")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })
	return repo
}

func testTargetRecord() JournalTargetRecord {
	return JournalTargetRecord{
		Version:   JournalTargetEntryVersion,
		Provider:  "falkordb",
		Endpoint:  "127.0.0.1:6379",
		Database:  "graph-keys",
		Routing:   "falkordb-graph-keys.v1",
		CreatedAt: time.Date(2026, 3, 4, 5, 6, 7, 8, time.UTC),
		UpdatedAt: time.Date(2026, 3, 4, 5, 6, 7, 8, time.UTC),
	}
}

// putRawTarget writes arbitrary bytes under the binding key, bypassing
// the codec, to seed records this build cannot produce.
func putRawTarget(t *testing.T, repo *Repository, raw []byte) {
	t.Helper()
	err := repo.DB.Update(func(tx *bbolt.Tx) error {
		bucket, err := tx.CreateBucketIfNotExists([]byte(JournalTargetBucketName))
		if err != nil {
			return err
		}
		return bucket.Put([]byte(journalTargetKey), raw)
	})
	require.NoError(t, err)
}

func TestJournalTargetRoundTrip(t *testing.T) {
	want := testTargetRecord()
	encoded, err := EncodeJournalTarget(want)
	require.NoError(t, err)

	got, err := DecodeJournalTarget(encoded)
	require.NoError(t, err)
	assert.Equal(t, want.Version, got.Version)
	assert.Equal(t, want.Provider, got.Provider)
	assert.Equal(t, want.Endpoint, got.Endpoint)
	assert.Equal(t, want.Database, got.Database)
	assert.Equal(t, want.Routing, got.Routing)
	assert.True(t, want.CreatedAt.Equal(got.CreatedAt), "created_at survives the round trip")
	assert.True(t, want.UpdatedAt.Equal(got.UpdatedAt), "updated_at survives the round trip")

	repo := newTargetTestRepo(t)
	require.NoError(t, repo.PutJournalTarget(want))
	stored, err := repo.GetJournalTarget()
	require.NoError(t, err)
	assert.Equal(t, want.Provider, stored.Provider)
	assert.True(t, want.CreatedAt.Equal(stored.CreatedAt))

	// Storage is policy-blind: a second put overwrites unconditionally.
	replacement := want
	replacement.Provider = "neo4j"
	replacement.Endpoint = "bolt://127.0.0.1:7687"
	replacement.Routing = "bolt-group-partitions.v1"
	replacement.UpdatedAt = want.UpdatedAt.Add(time.Minute)
	require.NoError(t, repo.PutJournalTarget(replacement))
	stored, err = repo.GetJournalTarget()
	require.NoError(t, err)
	assert.Equal(t, "neo4j", stored.Provider)
	assert.True(t, replacement.UpdatedAt.Equal(stored.UpdatedAt))
}

func TestJournalTargetEncodeValidation(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*JournalTargetRecord)
		field  string
	}{
		{name: "empty provider", mutate: func(r *JournalTargetRecord) { r.Provider = "" }, field: `"provider"`},
		{name: "empty endpoint", mutate: func(r *JournalTargetRecord) { r.Endpoint = "" }, field: `"endpoint"`},
		{name: "endpoint with userinfo", mutate: func(r *JournalTargetRecord) { r.Endpoint = "bolt://user:secret@127.0.0.1:7687" }, field: `"endpoint"`},
		{name: "empty database", mutate: func(r *JournalTargetRecord) { r.Database = "" }, field: `"database"`},
		{name: "empty routing", mutate: func(r *JournalTargetRecord) { r.Routing = "" }, field: `"routing"`},
		{name: "wrong version", mutate: func(r *JournalTargetRecord) { r.Version = JournalTargetEntryVersion + 1 }, field: `"version"`},
		{name: "zero created at", mutate: func(r *JournalTargetRecord) { r.CreatedAt = time.Time{} }, field: `"created_at"`},
		{name: "zero updated at", mutate: func(r *JournalTargetRecord) { r.UpdatedAt = time.Time{} }, field: `"updated_at"`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rec := testTargetRecord()
			tc.mutate(&rec)
			_, err := EncodeJournalTarget(rec)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.field, "the error names the offending field")
		})
	}

	t.Run("userinfo is never encodable", func(t *testing.T) {
		rec := testTargetRecord()
		rec.Endpoint = "user:secret@host:7687"
		_, err := EncodeJournalTarget(rec)
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "secret", "the refusal never echoes the credential")
	})
}

func TestJournalTargetDecodeCorruption(t *testing.T) {
	t.Run("unknown version", func(t *testing.T) {
		raw, err := json.Marshal(map[string]any{
			"version": 99, "provider": "falkordb", "endpoint": "h:1",
			"database": "db", "routing": "r",
			"created_at": "2026-03-04T05:06:07Z", "updated_at": "2026-03-04T05:06:07Z",
		})
		require.NoError(t, err)
		_, err = DecodeJournalTarget(raw)
		typed, ok := errors.AsType[*UnknownJournalTargetVersionError](err)
		require.True(t, ok, "an unknown version surfaces its typed error, got %v", err)
		assert.Equal(t, 99, typed.Version)
	})

	t.Run("invalid json", func(t *testing.T) {
		_, err := DecodeJournalTarget([]byte("not json at all"))
		_, ok := errors.AsType[*CorruptJournalTargetError](err)
		assert.True(t, ok, "garbage surfaces the corrupt error, got %v", err)
	})

	t.Run("missing and empty fields", func(t *testing.T) {
		for _, raw := range []string{
			`{"provider":"falkordb","endpoint":"h:1","database":"db","routing":"r","created_at":"2026-03-04T05:06:07Z","updated_at":"2026-03-04T05:06:07Z"}`,
			`{"version":1,"endpoint":"h:1","database":"db","routing":"r","created_at":"2026-03-04T05:06:07Z","updated_at":"2026-03-04T05:06:07Z"}`,
			`{"version":1,"provider":"falkordb","database":"db","routing":"r","created_at":"2026-03-04T05:06:07Z","updated_at":"2026-03-04T05:06:07Z"}`,
			`{"version":1,"provider":"falkordb","endpoint":"h:1","routing":"r","created_at":"2026-03-04T05:06:07Z","updated_at":"2026-03-04T05:06:07Z"}`,
			`{"version":1,"provider":"falkordb","endpoint":"h:1","database":"db","created_at":"2026-03-04T05:06:07Z","updated_at":"2026-03-04T05:06:07Z"}`,
			`{"version":1,"provider":"falkordb","endpoint":"h:1","database":"db","routing":"r","updated_at":"2026-03-04T05:06:07Z"}`,
			`{"version":1,"provider":"falkordb","endpoint":"h:1","database":"db","routing":"r","created_at":"2026-03-04T05:06:07Z"}`,
			`{"version":1,"provider":"falkordb","endpoint":"u:p@h:1","database":"db","routing":"r","created_at":"2026-03-04T05:06:07Z","updated_at":"2026-03-04T05:06:07Z"}`,
			`{"version":1,"provider":"falkordb","endpoint":"h:1","database":"db","routing":"r","created_at":"yesterday","updated_at":"2026-03-04T05:06:07Z"}`,
		} {
			_, err := DecodeJournalTarget([]byte(raw))
			_, ok := errors.AsType[*CorruptJournalTargetError](err)
			assert.True(t, ok, "record %s must surface the corrupt error, got %v", raw, err)
		}
	})

	t.Run("version gate wins over other breakage", func(t *testing.T) {
		_, err := DecodeJournalTarget([]byte(`{"version":7,"provider":42}`))
		typed, ok := errors.AsType[*UnknownJournalTargetVersionError](err)
		require.True(t, ok, "the version gate runs before every other check, got %v", err)
		assert.Equal(t, 7, typed.Version)
	})
}

func TestJournalTargetAbsentNotBound(t *testing.T) {
	repo := newTargetTestRepo(t)
	_, err := repo.GetJournalTarget()
	require.Error(t, err)
	assert.True(t, errors.Is(err, ErrJournalTargetNotBound), "an absent binding is the not-bound sentinel, got %v", err)

	// A bucket without the binding key is equally absent.
	require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
		_, err := tx.CreateBucketIfNotExists([]byte(JournalTargetBucketName))
		return err
	}))
	_, err = repo.GetJournalTarget()
	assert.True(t, errors.Is(err, ErrJournalTargetNotBound))
}

func TestJournalTargetBucketReserved(t *testing.T) {
	assert.True(t, IsReservedApplicationRoot(JournalTargetBucketName),
		"the binding bucket is an application root, never a chat bucket")
	assert.False(t, IsReservedApplicationRoot("123456789"))

	repo := newTargetTestRepo(t)
	require.NoError(t, repo.PutJournalTarget(testTargetRecord()))

	// One real chat row beside the binding record proves the scan still
	// visits rows while remaining blind to the reserved root.
	const chatID = int64(4242)
	putChatRow(t, repo, chatID, "ep-visible")

	var visited int
	var visitedChat int64
	require.NoError(t, repo.ForEachJournalRow(func(id int64, _ string, _ []byte) error {
		visited++
		visitedChat = id
		return nil
	}))
	assert.Equal(t, 1, visited, "the binding record is invisible to the global journal scan")
	assert.Equal(t, chatID, visitedChat)

	// The reserved root never resolves as a chat bucket, so a per-chat
	// scan cannot reach it.
	require.NoError(t, repo.ForEachChatJournalRow(chatID, func(string, []byte) error { return nil }))
	_, ok := ParseCanonicalChatID(JournalTargetBucketName)
	assert.False(t, ok, "the reserved root is not a canonical chat ID")
	tgBuckets, err := repo.GetTgBuckets()
	require.NoError(t, err)
	assert.NotContains(t, tgBuckets, JournalTargetBucketName)

	// The binding bucket holds exactly one key and no nested buckets.
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(JournalTargetBucketName))
		require.NotNil(t, bucket)
		keys := 0
		err := bucket.ForEach(func(k, v []byte) error {
			keys++
			assert.Equal(t, journalTargetKey, string(k), "only the single fixed binding key exists")
			assert.NotNil(t, v)
			return nil
		})
		require.NoError(t, err)
		assert.Equal(t, 1, keys)
		return nil
	}))
}

// putChatRow stores one decodable pending row for chatID directly.
func putChatRow(t *testing.T, r *Repository, chatID int64, uuid string) {
	t.Helper()
	now := time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC)
	require.NoError(t, r.InitJournalBucket(chatID))
	require.NoError(t, r.PutJournalRow(chatID, JournalRow{
		Version:         JournalEntryVersion,
		UUID:            uuid,
		Group:           fmt.Sprintf("%d", chatID),
		Sequence:        1,
		Name:            "name",
		Content:         "content",
		ReferenceTime:   now,
		Actor:           JournalActor{Kind: "character", ID: "1"},
		State:           JournalStatePending,
		MutationStarted: new(false),
		CreatedAt:       now,
		UpdatedAt:       now,
	}))
}
