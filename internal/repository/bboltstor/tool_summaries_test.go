package bboltstor

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"go.etcd.io/bbolt"
)

func newSummaryTestRepo(t *testing.T) *Repository {
	t.Helper()
	repo, err := OpenOrCreateRepository(filepath.Join(t.TempDir(), "test.db"), "")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })
	return repo
}

// putRaw writes arbitrary bytes straight into the tool_summaries bucket,
// bypassing the store, to seed corrupt or foreign-version records.
func putRaw(t *testing.T, repo *Repository, name string, value []byte) {
	t.Helper()
	err := repo.DB.Update(func(tx *bbolt.Tx) error {
		bucket, err := tx.CreateBucketIfNotExists([]byte(toolsearch.ToolSummariesBucket))
		if err != nil {
			return err
		}
		return bucket.Put([]byte(name), value)
	})
	require.NoError(t, err)
}

func TestToolSummaryStorePutGetRoundTrip(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewToolSummaryStore(repo)

	want := toolsearch.SummaryRecord{
		Summary:    "Searches the filesystem for matching paths.",
		SourceHash: "abc123",
	}
	require.NoError(t, store.Put("mcp_fs_search", want))

	got, found, err := store.Get("mcp_fs_search")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, want, got)

	// A second record under a different key, plus a miss for a third.
	other := toolsearch.SummaryRecord{Summary: "Runs a git status check.", SourceHash: "def456"}
	require.NoError(t, store.Put("mcp_git_status", other))
	got, found, err = store.Get("mcp_git_status")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, other, got)

	got, found, err = store.Get("mcp_unknown")
	require.NoError(t, err)
	assert.False(t, found)
	assert.Equal(t, toolsearch.SummaryRecord{}, got)
}

func TestToolSummaryStoreGetReturnsOwnedCopy(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewToolSummaryStore(repo)

	first := toolsearch.SummaryRecord{Summary: "first summary", SourceHash: "hash-one"}
	require.NoError(t, store.Put("shared_name", first))

	rec, found, err := store.Get("shared_name")
	require.NoError(t, err)
	require.True(t, found)

	second := toolsearch.SummaryRecord{Summary: "second summary", SourceHash: "hash-two"}
	require.NoError(t, store.Put("shared_name", second))

	// The record returned by the first Get must not alias
	// transaction-lifetime storage bytes: overwriting the key cannot
	// retroactively change it.
	assert.Equal(t, "first summary", rec.Summary)
	assert.Equal(t, "hash-one", rec.SourceHash)

	again, found, err := store.Get("shared_name")
	require.NoError(t, err)
	require.True(t, found)
	assert.Equal(t, second, again)
}

func TestToolSummaryStoreCorruptRecordTreatedAsMissing(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewToolSummaryStore(repo)

	putRaw(t, repo, "garbage", []byte("this is not json {{{"))
	putRaw(t, repo, "wrong_shape", []byte(`"just a string, valid JSON but not an envelope"`))

	for _, name := range []string{"garbage", "wrong_shape"} {
		rec, found, err := store.Get(name)
		require.NoError(t, err, name)
		assert.False(t, found, name)
		assert.Equal(t, toolsearch.SummaryRecord{}, rec, name)
	}
}

func TestToolSummaryStoreUnknownVersionTreatedAsMissing(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewToolSummaryStore(repo)

	putRaw(t, repo, "future_version", []byte(`{"v":99,"summary":"s","source_hash":"h"}`))
	putRaw(t, repo, "zero_version", []byte(`{"v":0,"summary":"s","source_hash":"h"}`))

	for _, name := range []string{"future_version", "zero_version"} {
		rec, found, err := store.Get(name)
		require.NoError(t, err, name)
		assert.False(t, found, name)
		assert.Equal(t, toolsearch.SummaryRecord{}, rec, name)
	}
}

func TestToolSummaryStoreGetMissingBucketNoCreate(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewToolSummaryStore(repo)

	rec, found, err := store.Get("mcp_fs_search")
	require.NoError(t, err)
	assert.False(t, found)
	assert.Equal(t, toolsearch.SummaryRecord{}, rec)

	// Reading must not create the bucket.
	err = repo.DB.View(func(tx *bbolt.Tx) error {
		assert.Nil(t, tx.Bucket([]byte(toolsearch.ToolSummariesBucket)))
		return nil
	})
	require.NoError(t, err)
}

func TestToolSummaryStorePutEmptyNameRejected(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewToolSummaryStore(repo)

	err := store.Put("", toolsearch.SummaryRecord{Summary: "s", SourceHash: "h"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tool name")

	// The rejected write must not create the bucket or any record.
	err = repo.DB.View(func(tx *bbolt.Tx) error {
		assert.Nil(t, tx.Bucket([]byte(toolsearch.ToolSummariesBucket)))
		return nil
	})
	require.NoError(t, err)
}

func TestToolSummaryStoreAtomicSingleRecordCommit(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)

	store := NewToolSummaryStore(repo)
	recordA := toolsearch.SummaryRecord{Summary: "summary a", SourceHash: "hash a"}
	recordB := toolsearch.SummaryRecord{Summary: "summary b", SourceHash: "hash b"}
	require.NoError(t, store.Put("tool_a", recordA))
	require.NoError(t, store.Put("tool_b", recordB))

	// A write rejected before the transaction must leave committed
	// records intact.
	require.Error(t, store.Put("", toolsearch.SummaryRecord{Summary: "bad", SourceHash: "bad"}))

	// A write failing at the storage level (closed database) must leave
	// committed records intact and commit nothing.
	require.NoError(t, repo.DB.Close())
	require.Error(t, store.Put("tool_c", toolsearch.SummaryRecord{Summary: "c", SourceHash: "c"}))

	repo, err = OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })
	store = NewToolSummaryStore(repo)

	gotA, found, err := store.Get("tool_a")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, recordA, gotA)

	gotB, found, err := store.Get("tool_b")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, recordB, gotB)

	_, found, err = store.Get("tool_c")
	require.NoError(t, err)
	assert.False(t, found)
}

func TestToolSummaryStoreBucketIsTopLevelPlain(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewToolSummaryStore(repo)
	require.NoError(t, store.Put("mcp_x_y", toolsearch.SummaryRecord{Summary: "s", SourceHash: "h"}))

	err := repo.DB.View(func(tx *bbolt.Tx) error {
		b := tx.Bucket([]byte(toolsearch.ToolSummariesBucket))
		require.NotNil(t, b)
		// A plain top-level bucket: none of the reserved context-bucket
		// children or marker keys may exist inside it.
		for _, child := range []string{"ctxA", "ctxB", "accumulation_ctxA", "accumulation_ctxB", "runs"} {
			assert.Nil(t, b.Bucket([]byte(child)), child)
		}
		assert.Nil(t, b.Get([]byte("current")))
		assert.Nil(t, b.Get([]byte("accumulation_current")))
		// The record itself is a plain key/value pair, not a nested bucket.
		assert.NotNil(t, b.Get([]byte("mcp_x_y")))
		assert.Nil(t, b.Bucket([]byte("mcp_x_y")))
		return nil
	})
	require.NoError(t, err)
}
