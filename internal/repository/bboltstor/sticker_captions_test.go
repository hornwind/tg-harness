package bboltstor

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
	bbolterrors "go.etcd.io/bbolt/errors"
)

func TestStickerCaptionStoreSharedAndPersistent(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "stickers.db")
	repo, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })
	firstChat := NewStickerCaptionStore(repo)
	secondChat := NewStickerCaptionStore(NewRepository(repo.DB))

	caption, found, err := firstChat.Get("sticker-1")
	require.NoError(t, err)
	assert.False(t, found)
	assert.Empty(t, caption)
	buckets, err := repo.GetBuckets()
	require.NoError(t, err)
	assert.Empty(t, buckets, "reading the cache must not create its root")

	require.NoError(t, firstChat.Put("sticker-1", "  A fox waving.\n"))
	caption, found, err = secondChat.Get("sticker-1")
	require.NoError(t, err)
	require.True(t, found)
	assert.Equal(t, "A fox waving.", caption)

	require.NoError(t, secondChat.Put("sticker-1", "A fox smiling."))
	assert.Equal(t, "A fox waving.", caption, "returned text must not alias transaction storage")
	_, err = repo.GetCtxBucket("-100123")
	require.NoError(t, err)
	buckets, err = repo.GetBuckets()
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{"-100123", stickerCaptionsBucket}, buckets,
		"GetBuckets must continue returning application roots alongside chats")
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(stickerCaptionsBucket))
		require.NotNil(t, bucket)
		assert.Equal(t, 1, bucket.Stats().KeyN, "cache must contain only the caption record")
		assert.Nil(t, bucket.Bucket([]byte("ctxA")))
		return nil
	}))

	require.NoError(t, repo.DB.Close())
	_, _, err = firstChat.Get("sticker-1")
	assert.ErrorIs(t, err, bbolterrors.ErrDatabaseNotOpen)
	assert.ErrorIs(t, firstChat.Put("sticker-2", "A cat."), bbolterrors.ErrDatabaseNotOpen)

	repo, err = OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	caption, found, err = NewStickerCaptionStore(repo).Get("sticker-1")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, "A fox smiling.", caption)
	_, found, err = NewStickerCaptionStore(repo).Get("sticker-2")
	require.NoError(t, err)
	assert.False(t, found, "failed writes must not commit a caption")
}

func TestStickerCaptionStoreRejectsInvalidWrites(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewStickerCaptionStore(repo)
	for _, tc := range []struct {
		name    string
		id      string
		caption string
	}{
		{name: "empty ID", caption: "A fox."},
		{name: "blank ID", id: " \t", caption: "A fox."},
		{name: "empty caption", id: "sticker-1"},
		{name: "blank caption", id: "sticker-1", caption: " \n\t"},
		{name: "invalid UTF-8", id: "sticker-1", caption: string([]byte{0xff})},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Error(t, store.Put(tc.id, tc.caption))
		})
	}
	buckets, err := repo.GetBuckets()
	require.NoError(t, err)
	assert.Empty(t, buckets, "invalid writes must not create the cache root")
}

func TestStickerCaptionStoreInvalidRecordsAreMisses(t *testing.T) {
	repo := newSummaryTestRepo(t)
	store := NewStickerCaptionStore(repo)
	require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
		bucket, err := tx.CreateBucketIfNotExists([]byte(stickerCaptionsBucket))
		if err != nil {
			return err
		}
		for key, value := range map[string][]byte{
			"blank": []byte(" \n\t"),
			"bad":   {0xff},
		} {
			if err := bucket.Put([]byte(key), value); err != nil {
				return err
			}
		}
		return nil
	}))
	for _, id := range []string{"blank", "bad", "missing"} {
		caption, found, err := store.Get(id)
		require.NoError(t, err)
		assert.False(t, found, id)
		assert.Empty(t, caption, id)
	}
	require.NoError(t, store.Put("bad", "Regenerated caption."))
	caption, found, err := store.Get("bad")
	require.NoError(t, err)
	assert.True(t, found)
	assert.Equal(t, "Regenerated caption.", caption)
}
