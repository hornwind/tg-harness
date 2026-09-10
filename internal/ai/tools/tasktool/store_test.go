package tasktool

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/sync/errgroup"
)

const testChatID int64 = 123456789

// newTestStore opens a temp bbolt repository and returns a Store over it.
func newTestStore(t *testing.T) (*Store, *bboltstor.Repository) {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "test.db"), "test")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	return NewStore(repo), repo
}

// rawEnvelope reads the stored tasks key bytes.
func rawEnvelope(t *testing.T, repo *bboltstor.Repository, chatID int64) []byte {
	t.Helper()
	bucket, err := repo.GetCtxBucket(fmt.Sprintf("%d", chatID))
	require.NoError(t, err)
	raw, err := bucket.Get(ctxbuild.KeyTasks)
	require.NoError(t, err)
	return raw
}

// seedTasks creates n tasks returning nothing; IDs run "1".."n".
func seedTasks(t *testing.T, s *Store, n int) {
	t.Helper()
	for range n {
		_, err := s.Create(testChatID, "main", "Subject", "Description", nil)
		require.NoError(t, err)
	}
}

func TestStore_CreateGetListRoundtrip(t *testing.T) {
	s, repo := newTestStore(t)

	first, err := s.Create(testChatID, "main", "First subject", "First description", nil)
	require.NoError(t, err)
	second, err := s.Create(testChatID, "main", "Second subject", "Second description", map[string]string{"k": "v"})
	require.NoError(t, err)
	assert.Equal(t, "1", first.ID)
	assert.Equal(t, "2", second.ID)
	assert.Equal(t, statusPending, first.Status)
	assert.Empty(t, first.Owner)

	got, err := s.Get(testChatID, "main", "1")
	require.NoError(t, err)
	assert.Equal(t, "First subject", got.Subject)

	list, err := s.List(testChatID, "main")
	require.NoError(t, err)
	require.Len(t, list, 2)

	var env tasksEnvelope
	require.NoError(t, json.Unmarshal(rawEnvelope(t, repo, testChatID), &env))
	assert.Equal(t, 1, env.V)
	assert.Equal(t, int64(3), env.NextID)
	require.Len(t, env.Tasks, 2)
	assert.Equal(t, "First subject", env.Tasks[0].Subject)
	assert.Equal(t, map[string]string{"k": "v"}, env.Tasks[1].Metadata)
}

func TestList_NumericOrdering(t *testing.T) {
	s, _ := newTestStore(t)
	seedTasks(t, s, 10)

	// keep only ids "9" and "10"
	for _, id := range []string{"1", "2", "3", "4", "5", "6", "7", "8"} {
		_, err := s.Update(testChatID, "main", id, UpdateInput{Status: new(statusDeleted)})
		require.NoError(t, err)
	}
	list, err := s.List(testChatID, "main")
	require.NoError(t, err)
	require.Len(t, list, 2)
	assert.Equal(t, "9", list[0].ID)
	assert.Equal(t, "10", list[1].ID)
}

func TestUpdate_PartialAndNullMetadata(t *testing.T) {
	s, _ := newTestStore(t)
	created, err := s.Create(testChatID, "main", "Original", "Original description", map[string]string{"a": "keep", "b": "drop"})
	require.NoError(t, err)

	// subject-only update leaves every other field untouched
	_, err = s.Update(testChatID, "main", created.ID, UpdateInput{Subject: new("Renamed")})
	require.NoError(t, err)
	got, err := s.Get(testChatID, "main", created.ID)
	require.NoError(t, err)
	assert.Equal(t, "Renamed", got.Subject)
	assert.Equal(t, "Original description", got.Description)
	assert.Equal(t, statusPending, got.Status)
	assert.Empty(t, got.Owner)
	assert.Equal(t, map[string]string{"a": "keep", "b": "drop"}, got.Metadata)

	_, err = s.Update(testChatID, "main", created.ID, UpdateInput{Owner: new("worker")})
	require.NoError(t, err)
	got, err = s.Get(testChatID, "main", created.ID)
	require.NoError(t, err)
	assert.Equal(t, "worker", got.Owner)

	// null metadata entry deletes the key, string entry sets it
	_, err = s.Update(testChatID, "main", created.ID, UpdateInput{Metadata: map[string]*string{"b": nil, "c": new("set")}})
	require.NoError(t, err)
	got, err = s.Get(testChatID, "main", created.ID)
	require.NoError(t, err)
	assert.Equal(t, map[string]string{"a": "keep", "c": "set"}, got.Metadata)

	// explicit empty string sets empty
	_, err = s.Update(testChatID, "main", created.ID, UpdateInput{Subject: new("")})
	require.NoError(t, err)
	got, err = s.Get(testChatID, "main", created.ID)
	require.NoError(t, err)
	assert.Empty(t, got.Subject)
	assert.Equal(t, "Original description", got.Description)
}

func TestUpdate_InvalidStatusRejected(t *testing.T) {
	s, repo := newTestStore(t)
	seedTasks(t, s, 1)
	before := rawEnvelope(t, repo, testChatID)

	_, err := s.Update(testChatID, "main", "1", UpdateInput{Status: new("done")})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a valid task status")
	assert.Equal(t, before, rawEnvelope(t, repo, testChatID))
}

func TestStore_PersistedBeforeReturn(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "test")
	require.NoError(t, err)
	s := NewStore(repo)
	_, err = s.Create(testChatID, "main", "Durable", "Must survive restart", nil)
	require.NoError(t, err)
	repo.Close()

	repo2, err := bboltstor.OpenOrCreateRepository(dbPath, "test")
	require.NoError(t, err)
	t.Cleanup(repo2.Close)
	s2 := NewStore(repo2)
	got, err := s2.Get(testChatID, "main", "1")
	require.NoError(t, err)
	assert.Equal(t, "Durable", got.Subject)
}

func TestStore_ConcurrentUpdates(t *testing.T) {
	s, _ := newTestStore(t)
	created, err := s.Create(testChatID, "main", "Concurrent", "Two writers, disjoint keys", nil)
	require.NoError(t, err)

	const batches = 2
	const perBatch = 20
	g, _ := errgroup.WithContext(t.Context())
	for worker := range batches {
		g.Go(func() error {
			for i := range perBatch {
				key := fmt.Sprintf("w%d_k%d", worker, i)
				_, err := s.Update(testChatID, "main", created.ID, UpdateInput{Metadata: map[string]*string{key: new("v")}})
				if err != nil {
					return err
				}
			}
			return nil
		})
	}
	require.NoError(t, g.Wait())

	got, err := s.Get(testChatID, "main", created.ID)
	require.NoError(t, err)
	assert.Len(t, got.Metadata, batches*perBatch)
}

func TestStore_ChatIsolation(t *testing.T) {
	s, _ := newTestStore(t)
	const chatA, chatB = int64(111), int64(222)

	_, err := s.Create(chatA, "main", "A only", "Description", nil)
	require.NoError(t, err)
	firstB, err := s.Create(chatB, "main", "B only", "Description", nil)
	require.NoError(t, err)
	assert.Equal(t, "1", firstB.ID)

	listA, err := s.List(chatA, "main")
	require.NoError(t, err)
	require.Len(t, listA, 1)
	assert.Equal(t, "A only", listA[0].Subject)

	listB, err := s.List(chatB, "main")
	require.NoError(t, err)
	require.Len(t, listB, 1)
	assert.Equal(t, "B only", listB[0].Subject)
}

func TestUpdate_DependencyValidation(t *testing.T) {
	t.Run("unknown id", func(t *testing.T) {
		s, repo := newTestStore(t)
		seedTasks(t, s, 1)
		before := rawEnvelope(t, repo, testChatID)

		_, err := s.Update(testChatID, "main", "1", UpdateInput{AddBlockedBy: []string{"99"}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), `"99"`)
		assert.Contains(t, err.Error(), "TaskList")
		assert.Equal(t, before, rawEnvelope(t, repo, testChatID))
	})

	t.Run("self reference", func(t *testing.T) {
		s, repo := newTestStore(t)
		seedTasks(t, s, 1)
		before := rawEnvelope(t, repo, testChatID)

		_, err := s.Update(testChatID, "main", "1", UpdateInput{AddBlockedBy: []string{"1"}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "cannot block itself")
		assert.Equal(t, before, rawEnvelope(t, repo, testChatID))

		_, err = s.Update(testChatID, "main", "1", UpdateInput{AddBlocks: []string{"1"}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "cannot block itself")
		assert.Equal(t, before, rawEnvelope(t, repo, testChatID))
	})

	t.Run("cycle across three tasks", func(t *testing.T) {
		s, repo := newTestStore(t)
		seedTasks(t, s, 3)
		_, err := s.Update(testChatID, "main", "1", UpdateInput{AddBlockedBy: []string{"2"}})
		require.NoError(t, err)
		_, err = s.Update(testChatID, "main", "2", UpdateInput{AddBlockedBy: []string{"3"}})
		require.NoError(t, err)
		before := rawEnvelope(t, repo, testChatID)

		_, err = s.Update(testChatID, "main", "3", UpdateInput{AddBlockedBy: []string{"1"}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "cycle")
		assert.Contains(t, err.Error(), `"2"`)
		assert.Contains(t, err.Error(), `"3"`)
		assert.Equal(t, before, rawEnvelope(t, repo, testChatID))
	})
}

func TestCreate_CapEnforced(t *testing.T) {
	s, _ := newTestStore(t)
	seedTasks(t, s, maxTasksPerChat)

	_, err := s.Create(testChatID, "main", "Over cap", "Description", nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "maximum")
	assert.Contains(t, err.Error(), `"deleted"`)

	_, err = s.Update(testChatID, "main", "7", UpdateInput{Status: new(statusDeleted)})
	require.NoError(t, err)
	created, err := s.Create(testChatID, "main", "Freed slot", "Description", nil)
	require.NoError(t, err)
	assert.Equal(t, "101", created.ID)
}

func TestUpdate_DuplicateEdgesDeduped(t *testing.T) {
	s, _ := newTestStore(t)
	seedTasks(t, s, 2)

	_, err := s.Update(testChatID, "main", "2", UpdateInput{AddBlockedBy: []string{"1", "1"}})
	require.NoError(t, err)
	got, err := s.Get(testChatID, "main", "2")
	require.NoError(t, err)
	assert.Equal(t, []string{"1"}, got.BlockedBy)
}

func TestUpdate_DeleteCascades(t *testing.T) {
	s, _ := newTestStore(t)
	seedTasks(t, s, 2)
	_, err := s.Update(testChatID, "main", "2", UpdateInput{AddBlockedBy: []string{"1"}})
	require.NoError(t, err)

	result, err := s.Update(testChatID, "main", "1", UpdateInput{Status: new(statusDeleted)})
	require.NoError(t, err)
	assert.Nil(t, result)

	got, err := s.Get(testChatID, "main", "2")
	require.NoError(t, err)
	assert.Empty(t, got.BlockedBy)

	_, err = s.Get(testChatID, "main", "1")
	require.Error(t, err)

	next, err := s.Create(testChatID, "main", "Third", "Description", nil)
	require.NoError(t, err)
	assert.Equal(t, "3", next.ID)
}

func TestList_OpenBlockedByFilter(t *testing.T) {
	s, repo := newTestStore(t)
	seedTasks(t, s, 2)
	_, err := s.Update(testChatID, "main", "2", UpdateInput{AddBlockedBy: []string{"1"}})
	require.NoError(t, err)
	_, err = s.Update(testChatID, "main", "1", UpdateInput{Status: new(statusCompleted)})
	require.NoError(t, err)

	list, err := s.List(testChatID, "main")
	require.NoError(t, err)
	require.Len(t, list, 2)
	assert.Empty(t, list[1].BlockedBy)

	var env tasksEnvelope
	require.NoError(t, json.Unmarshal(rawEnvelope(t, repo, testChatID), &env))
	assert.Equal(t, []string{"1"}, env.Tasks[1].BlockedBy)
}

func TestEnvelope_FailClosed(t *testing.T) {
	t.Run("unsupported version", func(t *testing.T) {
		s, repo := newTestStore(t)
		bucket, err := repo.GetCtxBucket(fmt.Sprintf("%d", testChatID))
		require.NoError(t, err)
		bad := []byte(`{"v":2,"next_id":5,"tasks":[]}`)
		require.NoError(t, bucket.Set(ctxbuild.KeyTasks, bad))

		_, err = s.Create(testChatID, "main", "Subject", "Description", nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unsupported version")
		assert.Contains(t, err.Error(), "removed manually")
		assert.Equal(t, bad, rawEnvelope(t, repo, testChatID))
	})

	t.Run("corrupt json", func(t *testing.T) {
		s, repo := newTestStore(t)
		bucket, err := repo.GetCtxBucket(fmt.Sprintf("%d", testChatID))
		require.NoError(t, err)
		bad := []byte(`{"v":1,"next_id":`)
		require.NoError(t, bucket.Set(ctxbuild.KeyTasks, bad))

		_, err = s.Get(testChatID, "main", "1")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not valid JSON")
		assert.Equal(t, bad, rawEnvelope(t, repo, testChatID))
	})
}

func TestOutputCasing_PersistedEnvelope(t *testing.T) {
	s, repo := newTestStore(t)
	_, err := s.Create(testChatID, "main", "Subject", "Description", map[string]string{"k": "v"})
	require.NoError(t, err)
	_, err = s.Create(testChatID, "main", "Blocked", "Description", nil)
	require.NoError(t, err)
	_, err = s.Update(testChatID, "main", "2", UpdateInput{AddBlockedBy: []string{"1"}, Owner: new("worker")})
	require.NoError(t, err)

	raw := string(rawEnvelope(t, repo, testChatID))
	assert.Contains(t, raw, `"v":1`)
	assert.Contains(t, raw, `"next_id":3`)
	assert.Contains(t, raw, `"blockedBy":["1"]`)
	assert.Contains(t, raw, `"owner":"worker"`)
	assert.Contains(t, raw, `"metadata":{"k":"v"}`)
	assert.NotContains(t, raw, `"blocks"`)

	// task 2's blockedBy is task 1, so task 1's derived blocks contain task 2
	got, err := s.Get(testChatID, "main", "1")
	require.NoError(t, err)
	assert.Equal(t, []string{"2"}, got.Blocks)
}
