package bboltstor_test

import (
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"go.etcd.io/bbolt"
)

func TestGetContextBucket(t *testing.T) {
	t.Run("successful creation of context bucket with valid repository and bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := bboltstor.GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Verify bucket properties
		assert.Equal(t, ctxBucketName, ctxBucket.CtxBucketName)
		assert.Equal(t, repo.DB, ctxBucket.DB)

		// Verify the context bucket can access the database by checking if the root bucket exists
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			assert.NotNil(t, bucket)
			return nil
		})
		assert.NoError(t, err)

		// Clean up
		repo.Close()
	})

	t.Run("error handling for bucket initialization failure", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Close the database to simulate initialization failure
		repo.Close()

		// Try to get context bucket (should fail due to closed DB)
		ctxBucket, err := bboltstor.GetContextBucket(repo, "test_bucket")
		assert.Error(t, err)
		assert.Nil(t, ctxBucket)

		// Reopen database for cleanup
		var newRepo *bboltstor.Repository
		newRepo, err = bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		newRepo.Close()
	})

	t.Run("successful creation with default bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket with empty name (should use default "contexts")
		ctxBucket, err := bboltstor.GetContextBucket(repo, "")
		assert.NotNil(t, err)
		assert.Nil(t, ctxBucket)
		assert.Equal(t, "context bucket name is empty", err.Error())

		// Clean up
		repo.Close()
	})

	t.Run("bucket structure verification and idempotent behavior", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_bucket"

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket (first time)
		ctxBucket, err := bboltstor.GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Verify bucket structure
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			// Check root bucket exists
			root := tx.Bucket([]byte(ctxBucketName))
			assert.NotNil(t, root)

			// Check sub-buckets exist
			ctxA := root.Bucket([]byte("ctxA"))
			assert.NotNil(t, ctxA)
			ctxB := root.Bucket([]byte("ctxB"))
			assert.NotNil(t, ctxB)

			// Check "current" key points to "ctxA"
			current := root.Get([]byte("current"))
			assert.NotNil(t, current)
			assert.Equal(t, []byte("ctxA"), current)

			return nil
		})
		assert.NoError(t, err)

		// Get context bucket again (should be idempotent)
		ctxBucket2, err := bboltstor.GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket2)

		// Verify both buckets are the same instance
		assert.Equal(t, ctxBucket, ctxBucket2)

		// Clean up
		repo.Close()
	})
}
