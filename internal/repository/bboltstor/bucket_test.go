package bboltstor_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"go.etcd.io/bbolt"
)

func TestOpenOrCreateRepository(t *testing.T) {
	t.Run("successful repository creation with default context bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Call the function
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")

		// Verify the result
		assert.NoError(t, err)
		assert.NotNil(t, repo)
		assert.NotNil(t, repo.GetDB())

		// Verify that the database file was created
		_, err = os.Stat(dbPath)
		assert.NoError(t, err)

		// Clean up
		repo.Close()
	})

	t.Run("successful repository creation with custom context bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "custom_contexts"

		// Call the function
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, ctxBucketName)

		// Verify the result
		assert.NoError(t, err)
		assert.NotNil(t, repo)
		assert.NotNil(t, repo.GetDB())

		// Verify that the database file was created
		_, err = os.Stat(dbPath)
		assert.NoError(t, err)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when database path is invalid", func(t *testing.T) {
		// Use an invalid path (directory that doesn't exist and can't be created)
		invalidPath := "/invalid/path/that/doesnt/exist/test.db"

		// Call the function
		repo, err := bboltstor.OpenOrCreateRepository(invalidPath, "")

		// Verify the result
		assert.Error(t, err)
		assert.Nil(t, repo)

		// No need to close repo since it should be nil
	})

	t.Run("error handling when database permissions are invalid", func(t *testing.T) {
		// Create a temporary directory with restricted permissions
		tempDir := t.TempDir()
		err := os.Chmod(tempDir, 0000)
		assert.NoError(t, err)

		// Try to create a database in the restricted directory
		dbPath := filepath.Join(tempDir, "test.db")
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")

		// Verify the result
		assert.Error(t, err)
		assert.Nil(t, repo)

		// Restore permissions for cleanup
		err = os.Chmod(tempDir, 0700)
		assert.NoError(t, err)

		// No need to close repo since it should be nil
	})

	t.Run("repository initialization with context bucket", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Call the function
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, ctxBucketName)

		// Verify the result
		assert.NoError(t, err)
		assert.NotNil(t, repo)
		assert.NotNil(t, repo.GetDB())

		// Verify that the database file was created
		_, err = os.Stat(dbPath)
		assert.NoError(t, err)

		// Try to get the context bucket to verify initialization
		ctxBucket, err := repo.GetCtxBucket(ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Clean up
		repo.Close()
	})
}

func TestCreateBucket(t *testing.T) {
	t.Run("create bucket", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a bucket
		bucketName := "test_bucket"
		err = repo.CreateBucket(bucketName)
		assert.NoError(t, err)

		// Verify bucket was created
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(bucketName))
			assert.NotNil(t, bucket)
			return nil
		})
		assert.NoError(t, err)

		// Try to create the same bucket again (should be idempotent)
		err = repo.CreateBucket(bucketName)
		assert.NoError(t, err)

		// Verify bucket exists
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(bucketName))
			assert.NotNil(t, bucket)
			return nil
		})
		assert.NoError(t, err)

		// Clean up
		repo.Close()
	})
}

func TestInitContextBucket(t *testing.T) {
	t.Run("error handling for empty bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Try to initialize context bucket with empty name (should fail)
		err = repo.InitContextBucket("")
		assert.Error(t, err)
		assert.Equal(t, "context bucket name is empty", err.Error())

		// Clean up
		repo.Close()
	})

	t.Run("initialize context bucket with custom name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		customName := "custom_contexts"

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize context bucket with custom name
		err = repo.InitContextBucket(customName)
		assert.NoError(t, err)

		// Verify bucket structure
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			// Check root bucket exists with custom name
			root := tx.Bucket([]byte(customName))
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

		// Clean up
		repo.Close()
	})

	t.Run("idempotent behavior - multiple initializations", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize context bucket multiple times
		for i := 0; i < 3; i++ {
			err = repo.InitContextBucket("test_bucket")
			assert.NoError(t, err)
		}

		// Verify bucket structure remains consistent
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			// Check root bucket exists
			root := tx.Bucket([]byte("test_bucket"))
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

		// Clean up
		repo.Close()
	})

	t.Run("error handling for database operations", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Close the database to simulate error condition
		repo.Close()

		// Try to initialize context bucket (should fail)
		err = repo.InitContextBucket("test_bucket")
		assert.Error(t, err)

		// Reopen database for cleanup
		var newRepo *bboltstor.Repository
		newRepo, err = bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		newRepo.Close()
	})
}

func TestGetCtxBucket(t *testing.T) {
	t.Run("successful retrieval of context bucket with valid name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Get context bucket
		ctxBucket, err := repo.GetCtxBucket(ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Verify bucket properties
		assert.Equal(t, ctxBucketName, ctxBucket.(*bboltstor.ContextBucket).CtxBucketName)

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

	t.Run("error handling for empty bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Try to get context bucket with empty name (should fail)
		ctxBucket, err := repo.GetCtxBucket("")
		assert.Error(t, err)
		assert.Nil(t, ctxBucket)
		assert.Equal(t, "bucket name is empty", err.Error())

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
		ctxBucket, err := repo.GetCtxBucket("test_bucket")
		assert.Error(t, err)
		assert.Nil(t, ctxBucket)

		// Reopen database for cleanup
		var newRepo *bboltstor.Repository
		newRepo, err = bboltstor.OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		newRepo.Close()
	})
}
