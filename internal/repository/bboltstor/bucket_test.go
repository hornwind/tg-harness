package bboltstor

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"go.etcd.io/bbolt"
)

func TestGetTgBuckets(t *testing.T) {
	t.Run("successful retrieval of TG buckets", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create some test buckets
		bucketNames := []string{"bucket1", "bucket2", "test_bucket"}
		for _, name := range bucketNames {
			err = repo.CreateBucket(name)
			assert.NoError(t, err)
		}

		// Set chatType for some buckets to valid TG chat types
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket1 := tx.Bucket([]byte("bucket1"))
			if bucket1 == nil {
				return fmt.Errorf("bucket1 not found")
			}
			if err := bucket1.Put([]byte("chatType"), []byte("group")); err != nil {
				return err
			}

			bucket2 := tx.Bucket([]byte("bucket2"))
			if bucket2 == nil {
				return fmt.Errorf("bucket2 not found")
			}
			if err := bucket2.Put([]byte("chatType"), []byte("private")); err != nil {
				return err
			}

			return nil
		})
		assert.NoError(t, err)

		// Get TG buckets
		tgBuckets, err := repo.GetTgBuckets()
		assert.NoError(t, err)
		assert.Len(t, tgBuckets, 2) // Should have 2 TG buckets (bucket1 and bucket2)

		// Verify correct buckets are returned
		assert.Contains(t, tgBuckets, "bucket1")
		assert.Contains(t, tgBuckets, "bucket2")
		assert.NotContains(t, tgBuckets, "test_bucket")

		// Clean up
		repo.Close()
	})

	t.Run("no TG buckets when none exist", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create some test buckets without chatType
		bucketNames := []string{"bucket1", "bucket2"}
		for _, name := range bucketNames {
			err = repo.CreateBucket(name)
			assert.NoError(t, err)
		}

		// Get TG buckets (should be empty)
		tgBuckets, err := repo.GetTgBuckets()
		assert.NoError(t, err)
		assert.Empty(t, tgBuckets)

		// Clean up
		repo.Close()
	})

	t.Run("TG buckets with invalid chat types are not returned", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a test bucket with invalid chat type
		bucketName := "test_bucket"
		err = repo.CreateBucket(bucketName)
		assert.NoError(t, err)

		// Set chatType to an invalid value
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(bucketName))
			if bucket == nil {
				return fmt.Errorf("bucket not found")
			}
			return bucket.Put([]byte("chatType"), []byte("invalid_type"))
		})
		assert.NoError(t, err)

		// Get TG buckets (should be empty since chatType is invalid)
		tgBuckets, err := repo.GetTgBuckets()
		assert.NoError(t, err)
		assert.Empty(t, tgBuckets)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when database is closed", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Close the database
		repo.Close()

		// Try to get TG buckets (should return error)
		_, err = repo.GetTgBuckets()
		assert.Error(t, err)

		// Clean up by reopening and closing
		var newRepo *Repository
		newRepo, err = OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		newRepo.Close()
	})
}

func TestGetBuckets(t *testing.T) {
	t.Run("successful retrieval of existing buckets", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create some test buckets
		bucketNames := []string{"bucket1", "bucket2", "test_bucket"}
		for _, name := range bucketNames {
			err = repo.CreateBucket(name)
			assert.NoError(t, err)
		}

		// Get all buckets
		buckets, err := repo.GetBuckets()
		assert.NoError(t, err)
		assert.Len(t, buckets, 3) // Should have 3 buckets

		// Verify all buckets are returned
		for _, name := range bucketNames {
			assert.Contains(t, buckets, name)
		}

		// Clean up
		repo.Close()
	})

	t.Run("empty bucket list when no buckets exist", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get buckets when none exist
		buckets, err := repo.GetBuckets()
		assert.NoError(t, err)
		assert.Empty(t, buckets)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when database is closed", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Close the database
		repo.Close()

		// Try to get buckets (should return error)
		_, err = repo.GetBuckets()
		assert.Error(t, err)

		// Clean up by reopening and closing
		var newRepo *Repository
		newRepo, err = OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		newRepo.Close()
	})

	t.Run("large number of buckets", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create 100 test buckets
		const numBuckets = 100
		bucketNames := make([]string, numBuckets)
		for i := 0; i < numBuckets; i++ {
			name := fmt.Sprintf("bucket%d", i)
			bucketNames[i] = name
			err = repo.CreateBucket(name)
			assert.NoError(t, err)
		}

		// Get all buckets
		buckets, err := repo.GetBuckets()
		assert.NoError(t, err)
		assert.Len(t, buckets, numBuckets)

		// Verify all buckets are returned
		for _, name := range bucketNames {
			assert.Contains(t, buckets, name)
		}

		// Clean up
		repo.Close()
	})
}

func TestDeleteMessage(t *testing.T) {
	t.Run("successful deletion of a message", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a bucket
		bucketName := "test_bucket"
		err = repo.CreateBucket(bucketName)
		assert.NoError(t, err)

		// Store a test message
		messageID := 1
		testValue := []byte("test_message")
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(bucketName))
			return bucket.Put([]byte(itob(messageID)), testValue)
		})
		assert.NoError(t, err)

		// Verify message was stored
		var storedValue []byte
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(bucketName))
			storedValue = bucket.Get([]byte(itob(messageID)))
			return nil
		})
		assert.NoError(t, err)
		assert.Equal(t, testValue, storedValue)

		// Delete the message
		err = repo.DeleteMessage(bucketName, messageID)
		assert.NoError(t, err)

		// Verify message was deleted
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(bucketName))
			value := bucket.Get([]byte(itob(messageID)))
			assert.Nil(t, value)
			return nil
		})
		assert.NoError(t, err)

		// Clean up
		repo.Close()
	})

	t.Run("attempting to delete from non-existent bucket", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Try to delete from a non-existent bucket (should return error)
		err = repo.DeleteMessage("non_existent_bucket", 1)
		assert.Error(t, err)
		assert.Equal(t, "bucket \"non_existent_bucket\" not found", err.Error())

		// Clean up
		repo.Close()
	})

	t.Run("attempting to delete with empty bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Try to delete with empty bucket name (should return error)
		err = repo.DeleteMessage("", 1)
		assert.Error(t, err)
		assert.Equal(t, "bucket name is empty", err.Error())

		// Clean up
		repo.Close()
	})

	t.Run("attempting to delete non-existent message", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a bucket
		bucketName := "test_bucket"
		err = repo.CreateBucket(bucketName)
		assert.NoError(t, err)

		// Try to delete a non-existent message (should succeed and return nil)
		err = repo.DeleteMessage(bucketName, 999)
		assert.NoError(t, err)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when database is closed", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Close the database
		repo.Close()

		// Try to delete a message (should return error)
		err = repo.DeleteMessage("test_bucket", 1)
		assert.Error(t, err)

		// Clean up by reopening and closing
		var newRepo *Repository
		newRepo, err = OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		newRepo.Close()
	})
}

func TestOpenOrCreateRepository(t *testing.T) {
	t.Run("successful repository creation with default context bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Call the function
		repo, err := OpenOrCreateRepository(dbPath, "")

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
		repo, err := OpenOrCreateRepository(dbPath, ctxBucketName)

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
		repo, err := OpenOrCreateRepository(invalidPath, "")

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
		repo, err := OpenOrCreateRepository(dbPath, "")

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
		repo, err := OpenOrCreateRepository(dbPath, ctxBucketName)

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
		repo, err := OpenOrCreateRepository(dbPath, "")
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
		repo, err := OpenOrCreateRepository(dbPath, "")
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
		repo, err := OpenOrCreateRepository(dbPath, "")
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
		repo, err := OpenOrCreateRepository(dbPath, "")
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
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Close the database to simulate error condition
		repo.Close()

		// Try to initialize context bucket (should fail)
		err = repo.InitContextBucket("test_bucket")
		assert.Error(t, err)

		// Reopen database for cleanup
		var newRepo *Repository
		newRepo, err = OpenOrCreateRepository(dbPath, "")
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
		repo, err := OpenOrCreateRepository(dbPath, "")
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
		assert.Equal(t, ctxBucketName, ctxBucket.(*ContextBucket).CtxBucketName)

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
		repo, err := OpenOrCreateRepository(dbPath, "")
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
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Close the database to simulate initialization failure
		repo.Close()

		// Try to get context bucket (should fail due to closed DB)
		ctxBucket, err := repo.GetCtxBucket("test_bucket")
		assert.Error(t, err)
		assert.Nil(t, ctxBucket)

		// Reopen database for cleanup
		var newRepo *Repository
		newRepo, err = OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		newRepo.Close()
	})
}
