package bboltstor_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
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
