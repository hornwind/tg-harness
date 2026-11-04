package bboltstor

import (
	"errors"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

func openJournalTestRepo(t *testing.T) *Repository {
	t.Helper()
	repo, err := OpenOrCreateRepository(filepath.Join(t.TempDir(), "test.db"), "")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	return repo
}

func journalBucketExists(t *testing.T, repo *Repository, chatID int64) bool {
	t.Helper()
	exists := false
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
		if root == nil {
			return nil
		}
		exists = root.Bucket([]byte(JournalBucketName)) != nil
		return nil
	}))
	return exists
}

func TestInitJournalBucket(t *testing.T) {
	t.Run("creates only nested journal bucket for positive id", func(t *testing.T) {
		repo := openJournalTestRepo(t)

		buckets, err := repo.GetBuckets()
		require.NoError(t, err)
		assert.Empty(t, buckets, "fresh database must have no buckets")

		require.NoError(t, repo.InitJournalBucket(123))
		assert.True(t, journalBucketExists(t, repo, 123))

		require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
			root := tx.Bucket([]byte("123"))
			require.NotNil(t, root)
			for _, sibling := range []string{"ctxA", "ctxB", "accumulation_ctxA", "accumulation_ctxB", "runs"} {
				assert.Nil(t, root.Bucket([]byte(sibling)), "sibling bucket %s must not be created", sibling)
			}
			assert.Nil(t, root.Get([]byte("current")), "current key must not be seeded")
			assert.Nil(t, root.Get([]byte("accumulation_current")), "accumulation_current key must not be seeded")
			return nil
		}))
	})

	t.Run("negative id nests under exact decimal name", func(t *testing.T) {
		repo := openJournalTestRepo(t)

		require.NoError(t, repo.InitJournalBucket(-1001234567890))

		require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
			root := tx.Bucket([]byte("-1001234567890"))
			require.NotNil(t, root, "chat root must use the exact signed decimal name")
			assert.NotNil(t, root.Bucket([]byte(JournalBucketName)))
			return nil
		}))
	})

	t.Run("idempotent double call", func(t *testing.T) {
		repo := openJournalTestRepo(t)

		require.NoError(t, repo.InitJournalBucket(123))
		require.NoError(t, repo.InitJournalBucket(123))
		assert.True(t, journalBucketExists(t, repo, 123))

		buckets, err := repo.GetBuckets()
		require.NoError(t, err)
		assert.Equal(t, []string{"123"}, buckets, "no extra top-level buckets may appear")
	})

	t.Run("read paths create nothing", func(t *testing.T) {
		repo := openJournalTestRepo(t)

		_, err := repo.GetJournalRow(123, "ep-1")
		assert.Error(t, err)
		assert.NoError(t, repo.DeleteJournalRow(123, "ep-1"))
		assert.NoError(t, repo.ForEachJournalRow(func(int64, string, []byte) error { return nil }))

		buckets, err := repo.GetBuckets()
		require.NoError(t, err)
		assert.Empty(t, buckets, "CRUD read paths must not create buckets")
	})

	t.Run("existing context siblings untouched", func(t *testing.T) {
		repo := openJournalTestRepo(t)

		require.NoError(t, repo.InitContextBucket("123"))
		require.NoError(t, repo.InitJournalBucket(123))

		require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
			root := tx.Bucket([]byte("123"))
			require.NotNil(t, root)
			for _, sibling := range []string{"ctxA", "ctxB", "accumulation_ctxA", "accumulation_ctxB", "runs"} {
				assert.NotNil(t, root.Bucket([]byte(sibling)), "sibling bucket %s must survive", sibling)
			}
			assert.Equal(t, []byte("ctxA"), root.Get([]byte("current")))
			assert.Equal(t, []byte("accumulation_ctxA"), root.Get([]byte("accumulation_current")))
			assert.NotNil(t, root.Bucket([]byte(JournalBucketName)))
			return nil
		}))
	})
}

func TestJournalRowCRUD(t *testing.T) {
	const chatID int64 = 42

	t.Run("put get update round trip", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(chatID))

		row := testRow("ep-1")
		row.Group = fmt.Sprintf("%d", chatID)
		row.Actor = JournalActor{Kind: "character", ID: fmt.Sprintf("%d", chatID)}
		require.NoError(t, repo.PutJournalRow(chatID, row))

		got, err := repo.GetJournalRow(chatID, "ep-1")
		require.NoError(t, err)
		assertRowsEqual(t, row, got)

		require.NoError(t, repo.UpdateJournalRow(chatID, "ep-1", func(r *JournalRow) error {
			r.State = JournalStateInFlight
			r.MutationStarted = new(true)
			return nil
		}))

		updated, err := repo.GetJournalRow(chatID, "ep-1")
		require.NoError(t, err)
		assert.Equal(t, JournalStateInFlight, updated.State)
		require.NotNil(t, updated.MutationStarted)
		assert.True(t, *updated.MutationStarted)
	})

	t.Run("mutate error rolls back fully", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(chatID))

		row := testRow("ep-1")
		row.Group = fmt.Sprintf("%d", chatID)
		require.NoError(t, repo.PutJournalRow(chatID, row))

		rawBefore := readJournalRaw(t, repo, chatID, "ep-1")

		mutateErr := errors.New("mutate refused")
		err := repo.UpdateJournalRow(chatID, "ep-1", func(r *JournalRow) error {
			r.State = JournalStateFailed
			return mutateErr
		})
		assert.ErrorIs(t, err, mutateErr)

		assert.Equal(t, rawBefore, readJournalRaw(t, repo, chatID, "ep-1"), "stored bytes must be unchanged after rollback")

		after, err := repo.GetJournalRow(chatID, "ep-1")
		require.NoError(t, err)
		assert.Equal(t, JournalStatePending, after.State)
	})

	t.Run("missing uuid errors are self-contained", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(chatID))

		_, err := repo.GetJournalRow(chatID, "no-such-uuid")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no-such-uuid")
		assert.Contains(t, err.Error(), "42")

		err = repo.UpdateJournalRow(chatID, "no-such-uuid", func(*JournalRow) error { return nil })
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no-such-uuid")
	})

	t.Run("put without journal bucket refuses instead of creating", func(t *testing.T) {
		repo := openJournalTestRepo(t)

		row := testRow("ep-1")
		row.Group = fmt.Sprintf("%d", chatID)
		err := repo.PutJournalRow(chatID, row)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "InitJournalBucket")

		buckets, err := repo.GetBuckets()
		require.NoError(t, err)
		assert.Empty(t, buckets, "failed put must not create the chat root")
	})

	t.Run("delete is idempotent", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(chatID))

		row := testRow("ep-1")
		row.Group = fmt.Sprintf("%d", chatID)
		require.NoError(t, repo.PutJournalRow(chatID, row))

		require.NoError(t, repo.DeleteJournalRow(chatID, "ep-1"))
		assert.NoError(t, repo.DeleteJournalRow(chatID, "ep-1"), "deleting an absent uuid is success")

		_, err := repo.GetJournalRow(chatID, "ep-1")
		assert.Error(t, err)
	})

	t.Run("delete on chat without journal bucket succeeds", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		assert.NoError(t, repo.DeleteJournalRow(chatID, "ep-1"))
	})

	t.Run("negative chat id round trip", func(t *testing.T) {
		const negChatID int64 = -1001234567890
		repo := openJournalTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(negChatID))

		row := testRow("ep-neg")
		row.Group = fmt.Sprintf("%d", negChatID)
		row.Actor = JournalActor{Kind: "character", ID: fmt.Sprintf("%d", negChatID)}
		require.NoError(t, repo.PutJournalRow(negChatID, row))

		got, err := repo.GetJournalRow(negChatID, "ep-neg")
		require.NoError(t, err)
		assertRowsEqual(t, row, got)

		require.NoError(t, repo.UpdateJournalRow(negChatID, "ep-neg", func(r *JournalRow) error {
			r.MutationStarted = new(true)
			return nil
		}))
		rawAfterUpdate := readJournalRaw(t, repo, negChatID, "ep-neg")
		assert.Contains(t, string(rawAfterUpdate), `"mutation_started":true`)

		require.NoError(t, repo.DeleteJournalRow(negChatID, "ep-neg"))
		_, err = repo.GetJournalRow(negChatID, "ep-neg")
		assert.Error(t, err)
	})

	t.Run("update on corrupt row refuses and preserves bytes", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(chatID))

		garbage := []byte(`{"version":1,"uuid":`)
		require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
			root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
			journal := root.Bucket([]byte(JournalBucketName))
			return journal.Put([]byte("corrupt-1"), garbage)
		}))

		err := repo.UpdateJournalRow(chatID, "corrupt-1", func(r *JournalRow) error {
			return errors.New("must never run on a corrupt row")
		})
		corruptErr, ok := errors.AsType[*CorruptJournalRowError](err)
		require.True(t, ok, "expected *CorruptJournalRowError, got %T", err)
		assert.Equal(t, "corrupt-1", corruptErr.Key)

		assert.Equal(t, garbage, readJournalRaw(t, repo, chatID, "corrupt-1"), "corrupt bytes must be preserved")
	})

	t.Run("get on unknown version row returns typed error", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		require.NoError(t, repo.InitJournalBucket(chatID))

		// Plant a future-version row directly; the current encoder refuses
		// to produce foreign versions.
		future := validWireMap()
		future["version"] = 9
		future["group"] = fmt.Sprintf("%d", chatID)
		require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
			root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
			journal := root.Bucket([]byte(JournalBucketName))
			return journal.Put([]byte("future-1"), marshalWire(t, future))
		}))

		_, err := repo.GetJournalRow(chatID, "future-1")
		versionErr, ok := errors.AsType[*UnknownJournalRowVersionError](err)
		require.True(t, ok, "expected *UnknownJournalRowVersionError, got %T", err)
		assert.Equal(t, 9, versionErr.Version)

		assert.Equal(t, marshalWire(t, future), readJournalRaw(t, repo, chatID, "future-1"), "unknown-version bytes must be preserved")
	})
}

func readJournalRaw(t *testing.T, repo *Repository, chatID int64, uuid string) []byte {
	t.Helper()
	var raw []byte
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
		if root == nil {
			return nil
		}
		journal := root.Bucket([]byte(JournalBucketName))
		if journal == nil {
			return nil
		}
		if v := journal.Get([]byte(uuid)); v != nil {
			raw = append([]byte(nil), v...)
		}
		return nil
	}))
	return raw
}

func TestForEachJournalRowBuckets(t *testing.T) {
	plantScanFixture := func(t *testing.T, repo *Repository) {
		t.Helper()
		decoy := []byte(`{"version":1,"uuid":"decoy"}`)
		require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
			for _, name := range []string{"123", "-1001234567890", "0", "007", "+5", "abc", "tool_summaries", "555"} {
				root, err := tx.CreateBucketIfNotExists([]byte(name))
				if err != nil {
					return err
				}
				if name == "555" {
					continue // canonical chat without a journal bucket
				}
				journal, err := root.CreateBucketIfNotExists([]byte(JournalBucketName))
				if err != nil {
					return err
				}
				if name == "123" || name == "-1001234567890" {
					continue // canonical chats carry real rows, planted below
				}
				if err := journal.Put([]byte("decoy"), decoy); err != nil {
					return err
				}
			}

			// Real rows live only under the two canonical buckets; chat-root
			// keys and a sibling nested bucket must never be visited.
			root := tx.Bucket([]byte("123"))
			if err := root.Put([]byte("current"), []byte("ctxA")); err != nil {
				return err
			}
			if err := root.Put([]byte("chatType"), []byte("group")); err != nil {
				return err
			}
			ctxA, err := root.CreateBucketIfNotExists([]byte("ctxA"))
			if err != nil {
				return err
			}
			if err := ctxA.Put([]byte("rootkey"), decoy); err != nil {
				return err
			}
			journal := root.Bucket([]byte(JournalBucketName))
			for _, uuid := range []string{"ep-a", "ep-b"} {
				row := testRow(uuid)
				encoded, err := EncodeJournalRow(row)
				if err != nil {
					return err
				}
				if err := journal.Put([]byte(uuid), encoded); err != nil {
					return err
				}
			}

			negRoot := tx.Bucket([]byte("-1001234567890"))
			negJournal := negRoot.Bucket([]byte(JournalBucketName))
			negRow := testRow("ep-neg")
			negRow.Group = "-1001234567890"
			encoded, err := EncodeJournalRow(negRow)
			if err != nil {
				return err
			}
			return negJournal.Put([]byte("ep-neg"), encoded)
		}))
	}

	t.Run("visits canonical chat buckets only", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		plantScanFixture(t, repo)

		type visit struct {
			chatID int64
			key    string
		}
		var visits []visit
		require.NoError(t, repo.ForEachJournalRow(func(chatID int64, key string, raw []byte) error {
			assert.NotNil(t, raw)
			visits = append(visits, visit{chatID: chatID, key: key})
			return nil
		}))

		assert.ElementsMatch(t, []visit{
			{chatID: 123, key: "ep-a"},
			{chatID: 123, key: "ep-b"},
			{chatID: -1001234567890, key: "ep-neg"},
		}, visits)
	})

	t.Run("visit error aborts and reaches caller unchanged", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		plantScanFixture(t, repo)

		abortErr := errors.New("stop scan")
		calls := 0
		err := repo.ForEachJournalRow(func(chatID int64, key string, raw []byte) error {
			calls++
			return abortErr
		})
		assert.ErrorIs(t, err, abortErr)
		assert.Equal(t, 1, calls, "scan must stop after the first visit error")
	})

	t.Run("empty database yields zero visits", func(t *testing.T) {
		repo := openJournalTestRepo(t)

		visits := 0
		require.NoError(t, repo.ForEachJournalRow(func(int64, string, []byte) error {
			visits++
			return nil
		}))
		assert.Equal(t, 0, visits)
	})

	t.Run("gmjournal as plain value is skipped", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
			root, err := tx.CreateBucketIfNotExists([]byte("777"))
			if err != nil {
				return err
			}
			return root.Put([]byte(JournalBucketName), []byte("not a bucket"))
		}))

		visits := 0
		require.NoError(t, repo.ForEachJournalRow(func(int64, string, []byte) error {
			visits++
			return nil
		}))
		assert.Equal(t, 0, visits)
	})
}

func TestForEachChatJournalRow(t *testing.T) {
	putChatRow := func(t *testing.T, repo *Repository, chatID int64, uuid string) {
		t.Helper()
		require.NoError(t, repo.InitJournalBucket(chatID))
		row := testRow(uuid)
		row.Group = fmt.Sprintf("%d", chatID)
		row.Actor = JournalActor{Kind: "character", ID: fmt.Sprintf("%d", chatID)}
		require.NoError(t, repo.PutJournalRow(chatID, row))
	}

	t.Run("visits only the target chat in UUID byte order", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		for _, uuid := range []string{"ep-b", "ep-a", "ep-c"} {
			putChatRow(t, repo, 7, uuid)
		}
		putChatRow(t, repo, -8, "ep-neg")

		// A nested bucket inside gmjournal is not a row and must be skipped.
		require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
			journal := tx.Bucket([]byte("7")).Bucket([]byte(JournalBucketName))
			nested, err := journal.CreateBucketIfNotExists([]byte("nested"))
			if err != nil {
				return err
			}
			return nested.Put([]byte("decoy"), []byte("not a row"))
		}))

		var keys []string
		require.NoError(t, repo.ForEachChatJournalRow(7, func(key string, raw []byte) error {
			assert.NotNil(t, raw)
			keys = append(keys, key)
			return nil
		}))
		assert.Equal(t, []string{"ep-a", "ep-b", "ep-c"}, keys, "rows arrive sorted by raw UUID key bytes and other chats are excluded")

		var negKeys []string
		require.NoError(t, repo.ForEachChatJournalRow(-8, func(key string, raw []byte) error {
			negKeys = append(negKeys, key)
			return nil
		}))
		assert.Equal(t, []string{"ep-neg"}, negKeys, "a negative chat id resolves by its exact decimal bucket name")
	})

	t.Run("missing chat root and missing journal bucket are empty scans", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		visits := 0
		require.NoError(t, repo.ForEachChatJournalRow(7, func(string, []byte) error {
			visits++
			return nil
		}))
		assert.Equal(t, 0, visits, "a chat without a root bucket is an empty scan, not an error")

		require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
			_, err := tx.CreateBucketIfNotExists([]byte("7"))
			return err
		}))
		visits = 0
		require.NoError(t, repo.ForEachChatJournalRow(7, func(string, []byte) error {
			visits++
			return nil
		}))
		assert.Equal(t, 0, visits, "a chat root without a journal bucket is an empty scan")

		buckets, err := repo.GetBuckets()
		require.NoError(t, err)
		assert.Equal(t, []string{"7"}, buckets, "the scan must not create buckets")
	})

	t.Run("visit error aborts and is returned unchanged", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		for _, uuid := range []string{"ep-a", "ep-b"} {
			putChatRow(t, repo, 7, uuid)
		}

		abortErr := errors.New("stop scan")
		visits := 0
		err := repo.ForEachChatJournalRow(7, func(string, []byte) error {
			visits++
			return abortErr
		})
		assert.ErrorIs(t, err, abortErr)
		assert.Equal(t, 1, visits, "scan must stop after the first visit error")
	})

	t.Run("writes nothing", func(t *testing.T) {
		repo := openJournalTestRepo(t)
		for _, uuid := range []string{"ep-a", "ep-b"} {
			putChatRow(t, repo, 7, uuid)
		}
		putChatRow(t, repo, -8, "ep-neg")
		before := map[string][]byte{
			"7/ep-a":    readJournalRaw(t, repo, 7, "ep-a"),
			"7/ep-b":    readJournalRaw(t, repo, 7, "ep-b"),
			"-8/ep-neg": readJournalRaw(t, repo, -8, "ep-neg"),
		}

		require.NoError(t, repo.ForEachChatJournalRow(7, func(string, []byte) error { return nil }))
		require.NoError(t, repo.ForEachChatJournalRow(-8, func(string, []byte) error { return nil }))

		assert.Equal(t, before["7/ep-a"], readJournalRaw(t, repo, 7, "ep-a"))
		assert.Equal(t, before["7/ep-b"], readJournalRaw(t, repo, 7, "ep-b"))
		assert.Equal(t, before["-8/ep-neg"], readJournalRaw(t, repo, -8, "ep-neg"))
	})
}
