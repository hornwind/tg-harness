package bboltstor

import (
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

func TestSet(t *testing.T) {
	t.Run("successful setting of value in bucket", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Set a test value in the bucket
		testKey := "test_key"
		testValue := []byte("test_value")
		err = ctxBucket.Set(testKey, testValue)
		assert.NoError(t, err)

		// Retrieve the value to verify it was set correctly
		retrievedValue, err := ctxBucket.Get(testKey)
		assert.NoError(t, err)
		assert.Equal(t, testValue, retrievedValue)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when bucket does not exist", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Try to set a value in a non-existent bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: "non_existent_bucket",
			DB:            repo.DB,
		}

		err = ctxBucket.Set("any_key", []byte("test_value"))
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "bucket non_existent_bucket not found")

		// Clean up
		repo.Close()
	})

	t.Run("error handling when key is empty", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Try to set a value with an empty key
		err = ctxBucket.Set("", []byte("test_value"))
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "bucket key cannot be empty")

		// Clean up
		repo.Close()
	})
}

func TestGet(t *testing.T) {
	t.Run("successful retrieval of value from bucket", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Store a test value in the bucket
		testKey := "test_key"
		testValue := []byte("test_value")
		err = ctxBucket.Set(testKey, testValue)
		assert.NoError(t, err)

		// Retrieve the value
		retrievedValue, err := ctxBucket.Get(testKey)
		assert.NoError(t, err)
		assert.Equal(t, testValue, retrievedValue)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when bucket does not exist", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Try to get a value from a non-existent bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: "non_existent_bucket",
			DB:            repo.DB,
		}

		_, err = ctxBucket.Get("any_key")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "bucket non_existent_bucket not found")

		// Clean up
		repo.Close()
	})

	t.Run("error handling when key does not exist", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Try to get a non-existent key
		value, err := ctxBucket.Get("non_existent_key")
		assert.NoError(t, err)
		assert.Nil(t, value)

		// Clean up
		repo.Close()
	})
}

func TestShrinkTo(t *testing.T) {
	t.Run("successful shrinking with different message counts", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Create test messages
		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Message 1", "", ""),
			*models.NewMessage(false, 0, "user2", "user", "Message 2", "", ""),
			*models.NewMessage(false, 0, "bot", "assistant", "Message 3", "", ""),
			*models.NewMessage(false, 0, "user3", "user", "Message 4", "", ""),
			*models.NewMessage(false, 0, "bot", "assistant", "Message 5", "", ""),
		}

		// Store messages in the current context
		err = ctxBucket.StoreMessages("", messages)
		assert.NoError(t, err)

		// Test shrinking to 3 messages
		err = ctxBucket.ShrinkTo("", 3)
		assert.NoError(t, err)

		// Verify that only the last 3 messages remain
		currentContextMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, currentContextMessages, 3)

		// Verify the correct messages are kept (last 3)
		assert.Equal(t, "Message 3", currentContextMessages[0].Text)
		assert.Equal(t, "Message 4", currentContextMessages[1].Text)
		assert.Equal(t, "Message 5", currentContextMessages[2].Text)

		// Test shrinking to 1 message
		err = ctxBucket.ShrinkTo("", 1)
		assert.NoError(t, err)

		// Verify that only the last message remains
		currentContextMessages, err = ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, currentContextMessages, 1)
		assert.Equal(t, "Message 5", currentContextMessages[0].Text)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when root bucket is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Try to shrink in a non-existent root bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: "non_existent_root_bucket",
			DB:            repo.DB,
		}

		err = ctxBucket.ShrinkTo("", 2)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "bucket non_existent_root_bucket not found")

		// Clean up
		repo.Close()
	})

	t.Run("error handling when current context is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually delete the "current" key to simulate missing current context
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				return bucket.Delete([]byte("current"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to shrink with missing current context
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		err = ctxBucket.ShrinkTo("", 2)
		assert.Error(t, err)
		assert.Equal(t, "current context not found", err.Error())

		// Clean up
		repo.Close()
	})

	t.Run("error handling when current context bucket is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually change the "current" key to point to a non-existent bucket
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				return bucket.Put([]byte("current"), []byte("non_existent"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to shrink with non-existent current context bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		err = ctxBucket.ShrinkTo("", 2)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "current context bucket not found")

		// Clean up
		repo.Close()
	})

	t.Run("edge case: keeping 0 messages", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Create test messages
		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Message 1", "", ""),
			*models.NewMessage(false, 0, "user2", "user", "Message 2", "", ""),
		}

		// Store messages in the current context
		err = ctxBucket.StoreMessages("", messages)
		assert.NoError(t, err)

		// Try to shrink to 0 messages (should return error)
		err = ctxBucket.ShrinkTo("", 0)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "no messages found, 0 msgs collected from current context")

		// Verify no messages were removed
		currentContextMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, currentContextMessages, 2)

		// Clean up
		repo.Close()
	})

	t.Run("edge case: keeping more messages than exist", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Create test messages
		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Message 1", "", ""),
			*models.NewMessage(false, 0, "user2", "user", "Message 2", "", ""),
		}

		// Store messages in the current context
		err = ctxBucket.StoreMessages("", messages)
		assert.NoError(t, err)

		// Try to shrink to more messages than exist (should keep all)
		err = ctxBucket.ShrinkTo("", 5)
		assert.NoError(t, err)

		// Verify all messages are kept
		currentContextMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, currentContextMessages, 2)

		// Clean up
		repo.Close()
	})

	t.Run("successful shrinking with empty context", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Verify current context is empty initially
		currentContextMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, currentContextMessages, 0)

		// Try to shrink empty context (should return error)
		err = ctxBucket.ShrinkTo("", 2)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "no messages found, 0 msgs collected from current context")

		// Clean up
		repo.Close()
	})
}

func TestStoreAndSwitchContext(t *testing.T) {
	t.Run("successful context switching and message storage", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Create test messages
		messages := []*models.Message{
			models.NewMessage(false, 0, "user1", "user", "Hello world!", "", ""),
			models.NewMessage(false, 0, "user2", "user", "How are you?", "", ""),
			models.NewMessage(false, 0, "bot", "assistant", "I'm fine, thanks!", "", ""),
		}

		// Store some initial messages in the current context
		err = ctxBucket.StoreMessages("", []models.Message{
			*models.NewMessage(false, 0, "initial", "user", "Initial message", "", ""),
		})
		assert.NoError(t, err)

		// Verify initial context has the message
		currentContextMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, currentContextMessages, 1)
		assert.Equal(t, "Initial message", currentContextMessages[0].Text)

		// Store and switch context with new messages
		err = ctxBucket.StoreAndSwitchContext("", messages)
		assert.NoError(t, err)

		// Verify the context switched by checking current context
		newCurrentContextMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, newCurrentContextMessages, 3)

		// Verify the new messages are in the current context
		for i, msg := range messages {
			assert.Equal(t, msg.Username, newCurrentContextMessages[i].Username)
			assert.Equal(t, msg.Role, newCurrentContextMessages[i].Role)
			assert.Equal(t, msg.Text, newCurrentContextMessages[i].Text)
		}

		// Verify the old context still exists and has the initial message
		var oldContextName string
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			contexts := tx.Bucket([]byte(ctxBucketName))
			if contexts == nil {
				return fmt.Errorf("bucket %s not found", ctxBucketName)
			}
			currentContext := contexts.Get([]byte("current"))
			if currentContext == nil {
				return fmt.Errorf("current context not found")
			}
			if string(currentContext) == "ctxA" {
				oldContextName = "ctxB"
			} else {
				oldContextName = "ctxA"
			}
			return nil
		})
		assert.NoError(t, err)

		oldContextMessages, err := ctxBucket.GetMessages("", oldContextName)
		assert.NoError(t, err)
		assert.Len(t, oldContextMessages, 1)
		assert.Equal(t, "Initial message", oldContextMessages[0].Text)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when root bucket is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a context bucket with a different name
		err = repo.InitContextBucket("different_bucket")
		assert.NoError(t, err)

		// Try to store and switch context in a non-existent root bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: "non_existent_root_bucket",
			DB:            repo.DB,
		}

		messages := []*models.Message{
			models.NewMessage(false, 0, "user1", "user", "Test message", "", ""),
		}

		err = ctxBucket.StoreAndSwitchContext("", messages)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "bucket non_existent_root_bucket not found")

		// Clean up
		repo.Close()
	})

	t.Run("error handling when current context is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually delete the "current" key to simulate missing current context
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				return bucket.Delete([]byte("current"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to store and switch context with missing current context
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		messages := []*models.Message{
			models.NewMessage(false, 0, "user1", "user", "Test message", "", ""),
		}

		err = ctxBucket.StoreAndSwitchContext("", messages)
		assert.Error(t, err)
		assert.Equal(t, "current context not found", err.Error())

		// Clean up
		repo.Close()
	})

	t.Run("error handling when next context cannot be created", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually delete both ctxA and ctxB buckets to force error when trying to delete non-existent bucket
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				if ctxA := bucket.Bucket([]byte("ctxA")); ctxA != nil {
					if err := bucket.DeleteBucket([]byte("ctxA")); err != nil {
						return err
					}
				}
				if ctxB := bucket.Bucket([]byte("ctxB")); ctxB != nil {
					if err := bucket.DeleteBucket([]byte("ctxB")); err != nil {
						return err
					}
				}
				// Set current to ctxA which no longer exists
				return bucket.Put([]byte("current"), []byte("ctxA"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to store and switch context - this should fail when trying to delete the non-existent next context
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		messages := []*models.Message{
			models.NewMessage(false, 0, "user1", "user", "Test message", "", ""),
		}

		err = ctxBucket.StoreAndSwitchContext("", messages)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "bucket not found")

		// Clean up
		repo.Close()
	})

	t.Run("successful context switching with empty message slice", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Store some initial messages in the current context
		err = ctxBucket.StoreMessages("", []models.Message{
			*models.NewMessage(false, 0, "initial", "user", "Initial message", "", ""),
		})
		assert.NoError(t, err)

		// Store and switch context with empty message slice
		err = ctxBucket.StoreAndSwitchContext("", []*models.Message{})
		assert.NoError(t, err)

		// Verify the context switched by checking current context is empty
		currentContextMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, currentContextMessages, 0)

		// Verify the old context still exists and has the initial message
		var oldContextName string
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			contexts := tx.Bucket([]byte(ctxBucketName))
			if contexts == nil {
				return fmt.Errorf("bucket %s not found", ctxBucketName)
			}
			currentContext := contexts.Get([]byte("current"))
			if currentContext == nil {
				return fmt.Errorf("current context not found")
			}
			if string(currentContext) == "ctxA" {
				oldContextName = "ctxB"
			} else {
				oldContextName = "ctxA"
			}
			return nil
		})
		assert.NoError(t, err)

		oldContextMessages, err := ctxBucket.GetMessages("", oldContextName)
		assert.NoError(t, err)
		assert.Len(t, oldContextMessages, 1)
		assert.Equal(t, "Initial message", oldContextMessages[0].Text)

		// Clean up
		repo.Close()
	})
}

func TestGetCurrentContext(t *testing.T) {
	t.Run("successful retrieval of messages from current context", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Create test messages
		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Hello world!", "", ""),
			*models.NewMessage(false, 0, "user2", "user", "How are you?", "", ""),
			*models.NewMessage(false, 0, "bot", "assistant", "I'm fine, thanks!", "", ""),
		}

		// Store messages in the current context
		err = ctxBucket.StoreMessages("", messages)
		assert.NoError(t, err)

		// Get current context messages
		currentContextMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, currentContextMessages, 3)

		// Verify each message content
		for i, msg := range messages {
			assert.Equal(t, msg.Username, currentContextMessages[i].Username)
			assert.Equal(t, msg.Role, currentContextMessages[i].Role)
			assert.Equal(t, msg.Text, currentContextMessages[i].Text)
		}

		// Clean up
		repo.Close()
	})

	t.Run("error handling when root bucket is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a context bucket with a different name
		err = repo.InitContextBucket("different_bucket")
		assert.NoError(t, err)

		// Try to get current context from a non-existent root bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: "non_existent_root_bucket",
			DB:            repo.DB,
		}

		_, err = ctxBucket.GetCurrentContext("")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "bucket \"non_existent_root_bucket\" not found")

		// Clean up
		repo.Close()
	})

	t.Run("error handling when current context is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually delete the "current" key to simulate missing current context
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				return bucket.Delete([]byte("current"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to get current context with missing current context
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		_, err = ctxBucket.GetCurrentContext("")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "context test_contexts not found in bucket \"current\"")

		// Clean up
		repo.Close()
	})

	t.Run("error handling when current context bucket is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually change the "current" key to point to a non-existent bucket
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				return bucket.Put([]byte("current"), []byte("non_existent"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to get current context with non-existent current context bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		_, err = ctxBucket.GetCurrentContext("")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "non_existent context bucket not found in bucket \"current\"")

		// Clean up
		repo.Close()
	})
}

func TestGetLastMessage(t *testing.T) {
	t.Run("successful retrieval of last message from current context", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Create test messages
		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Hello world!", "", ""),
			*models.NewMessage(false, 0, "user2", "user", "How are you?", "", ""),
			*models.NewMessage(false, 0, "bot", "assistant", "I'm fine, thanks!", "", ""),
		}

		// Store messages in the current context
		err = ctxBucket.StoreMessages("", messages)
		assert.NoError(t, err)

		// Get the last message
		lastMsg, err := ctxBucket.GetLastMessage("")
		assert.NoError(t, err)
		assert.NotNil(t, lastMsg)

		// Verify it's the last message we stored
		assert.Equal(t, messages[2].Username, lastMsg.Username)
		assert.Equal(t, messages[2].Role, lastMsg.Role)
		assert.Equal(t, messages[2].Text, lastMsg.Text)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when no messages exist in current context", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Try to get last message when no messages exist
		lastMsg, err := ctxBucket.GetLastMessage("")
		assert.NoError(t, err)
		assert.Nil(t, lastMsg)

		// Clean up
		repo.Close()
	})

	t.Run("error handling when current context bucket is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually change the "current" key to point to a non-existent bucket
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				return bucket.Put([]byte("current"), []byte("non_existent"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to get last message with non-existent current context bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		lastMsg, err := ctxBucket.GetLastMessage("")
		assert.Error(t, err)
		assert.Nil(t, lastMsg)
		assert.Contains(t, err.Error(), "current context bucket not found")

		// Clean up
		repo.Close()
	})

	t.Run("error handling when root bucket is not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a context bucket with a different name
		err = repo.InitContextBucket("different_bucket")
		assert.NoError(t, err)

		// Try to get last message from a non-existent root bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: "non_existent_root_bucket",
			DB:            repo.DB,
		}

		lastMsg, err := ctxBucket.GetLastMessage("")
		assert.Error(t, err)
		assert.Nil(t, lastMsg)
		assert.Contains(t, err.Error(), "bucket \"non_existent_root_bucket\" not found")

		// Clean up
		repo.Close()
	})
}

func TestGetMessages(t *testing.T) {
	t.Run("successful retrieval of messages from existing bucket", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Create test messages
		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Hello world!", "", ""),
			*models.NewMessage(false, 0, "user2", "user", "How are you?", "", ""),
			*models.NewMessage(false, 0, "bot", "assistant", "I'm fine, thanks!", "", ""),
		}

		// Store messages in the current context
		err = ctxBucket.StoreMessages("", messages)
		assert.NoError(t, err)

		// Get the current context name
		var currentContext string
		err = repo.DB.View(func(tx *bbolt.Tx) error {
			contexts := tx.Bucket([]byte(ctxBucketName))
			if contexts == nil {
				return fmt.Errorf("bucket %s not found", ctxBucketName)
			}
			currentContext = string(contexts.Get([]byte("current")))
			return nil
		})
		assert.NoError(t, err)

		// Get messages from the current context bucket
		retrievedMessages, err := ctxBucket.GetMessages("", currentContext)
		assert.NoError(t, err)
		assert.Len(t, retrievedMessages, 3)

		// Verify each message content
		assert.Equal(t, messages[0].Username, retrievedMessages[0].Username)
		assert.Equal(t, messages[0].Role, retrievedMessages[0].Role)
		assert.Equal(t, messages[0].Text, retrievedMessages[0].Text)

		assert.Equal(t, messages[1].Username, retrievedMessages[1].Username)
		assert.Equal(t, messages[1].Role, retrievedMessages[1].Role)
		assert.Equal(t, messages[1].Text, retrievedMessages[1].Text)

		assert.Equal(t, messages[2].Username, retrievedMessages[2].Username)
		assert.Equal(t, messages[2].Role, retrievedMessages[2].Role)
		assert.Equal(t, messages[2].Text, retrievedMessages[2].Text)

		// Clean up
		repo.Close()
	})

	t.Run("error handling for non-existent bucket", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Try to get messages from a non-existent bucket
		_, err = ctxBucket.GetMessages("", "non_existent_bucket")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "bucket not found")

		// Clean up
		repo.Close()
	})

	t.Run("error handling for non-existent root bucket", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a context bucket with a different name
		err = repo.InitContextBucket("different_bucket")
		assert.NoError(t, err)

		// Try to get messages from a non-existent root bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: "non_existent_root_bucket",
			DB:            repo.DB,
		}

		_, err = ctxBucket.GetMessages("", "any_bucket")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "root bucket not found")

		// Clean up
		repo.Close()
	})
}

func TestStoreMessages(t *testing.T) {
	t.Run("successful storage of messages in current context", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Create test messages
		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Hello world!", "", ""),
			*models.NewMessage(false, 0, "user2", "user", "How are you?", "", ""),
			*models.NewMessage(false, 0, "bot", "assistant", "I'm fine, thanks!", "", ""),
		}

		// Store messages
		err = ctxBucket.StoreMessages("", messages)
		assert.NoError(t, err)

		// Verify messages were stored by retrieving them from current context
		storedMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, storedMessages, 3)

		// Verify each message content
		assert.Equal(t, messages[0].Username, storedMessages[0].Username)
		assert.Equal(t, messages[0].Role, storedMessages[0].Role)
		assert.Equal(t, messages[0].Text, storedMessages[0].Text)

		assert.Equal(t, messages[1].Username, storedMessages[1].Username)
		assert.Equal(t, messages[1].Role, storedMessages[1].Role)
		assert.Equal(t, messages[1].Text, storedMessages[1].Text)

		assert.Equal(t, messages[2].Username, storedMessages[2].Username)
		assert.Equal(t, messages[2].Role, storedMessages[2].Role)
		assert.Equal(t, messages[2].Text, storedMessages[2].Text)

		// Clean up
		repo.Close()
	})

	t.Run("error handling for empty messages slice", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket)

		// Store empty messages slice (should succeed but store nothing)
		err = ctxBucket.StoreMessages("", []models.Message{})
		assert.NoError(t, err)

		// Verify no messages were stored
		storedMessages, err := ctxBucket.GetCurrentContext("")
		assert.NoError(t, err)
		assert.Len(t, storedMessages, 0)

		// Clean up
		repo.Close()
	})

	t.Run("error handling for bucket not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Create a context bucket with a different name than what we'll try to use
		err = repo.InitContextBucket("different_bucket")
		assert.NoError(t, err)

		// Try to store messages in a non-existent bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: "non_existent_bucket",
			DB:            repo.DB,
		}

		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Hello world!", "", ""),
		}

		err = ctxBucket.StoreMessages("", messages)
		assert.Error(t, err)
		assert.Equal(t, "bucket non_existent_bucket not found", err.Error())

		// Clean up
		repo.Close()
	})

	t.Run("error handling for current context not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually delete the "current" key to simulate missing current context
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				return bucket.Delete([]byte("current"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to store messages with missing current context
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Hello world!", "", ""),
		}

		err = ctxBucket.StoreMessages("", messages)
		assert.Error(t, err)
		assert.Equal(t, "current current not found", err.Error())

		// Clean up
		repo.Close()
	})

	t.Run("error handling for current context bucket not found", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Initialize the context bucket
		err = repo.InitContextBucket(ctxBucketName)
		assert.NoError(t, err)

		// Manually change the "current" key to point to a non-existent bucket
		err = repo.DB.Update(func(tx *bbolt.Tx) error {
			bucket := tx.Bucket([]byte(ctxBucketName))
			if bucket != nil {
				return bucket.Put([]byte("current"), []byte("non_existent"))
			}
			return nil
		})
		assert.NoError(t, err)

		// Try to store messages with non-existent current context bucket
		ctxBucket := &ContextBucket{
			CtxBucketName: ctxBucketName,
			DB:            repo.DB,
		}

		messages := []models.Message{
			*models.NewMessage(false, 0, "user1", "user", "Hello world!", "", ""),
		}

		err = ctxBucket.StoreMessages("", messages)
		assert.Error(t, err)
		assert.Equal(t, "current current bucket not found", err.Error())

		// Clean up
		repo.Close()
	})
}

func TestGetContextBucket(t *testing.T) {
	t.Run("successful creation of context bucket with valid repository and bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")
		ctxBucketName := "test_contexts"

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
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
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Close the database to simulate initialization failure
		repo.Close()

		// Try to get context bucket (should fail due to closed DB)
		ctxBucket, err := GetContextBucket(repo, "test_bucket")
		assert.Error(t, err)
		assert.Nil(t, ctxBucket)

		// Reopen database for cleanup
		var newRepo *Repository
		newRepo, err = OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		newRepo.Close()
	})

	t.Run("successful creation with default bucket name", func(t *testing.T) {
		// Create a temporary directory for the test
		tempDir := t.TempDir()
		dbPath := filepath.Join(tempDir, "test.db")

		// Open repository
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket with empty name (should use default "contexts")
		ctxBucket, err := GetContextBucket(repo, "")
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
		repo, err := OpenOrCreateRepository(dbPath, "")
		assert.NoError(t, err)
		assert.NotNil(t, repo)

		// Get context bucket (first time)
		ctxBucket, err := GetContextBucket(repo, ctxBucketName)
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
		ctxBucket2, err := GetContextBucket(repo, ctxBucketName)
		assert.NoError(t, err)
		assert.NotNil(t, ctxBucket2)

		// Verify both buckets are the same instance
		assert.Equal(t, ctxBucket, ctxBucket2)

		// Clean up
		repo.Close()
	})
}

func TestToolCallMessageStorageRoundTrip(t *testing.T) {
	tempDir := t.TempDir()
	dbPath := filepath.Join(tempDir, "test.db")
	ctxBucketName := "test_contexts"

	repo, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	defer repo.Close()

	ctxBucket, err := GetContextBucket(repo, ctxBucketName)
	require.NoError(t, err)

	native := json.RawMessage(`{"role":"assistant","content":null,"reasoning_content":"I need to search","tool_calls":[{"id":"call_123","type":"function","function":{"name":"web_search","arguments":"{\"query\":\"test\"}"}}]}`)
	originalMsg, err := messagestorage.NewGeneration(
		models.Message{Username: "bot", Timestamp: time.Now().Format(time.RFC1123Z)},
		messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"},
		[]json.RawMessage{native},
		nil,
	)
	require.NoError(t, err)
	toolMsg, err := messagestorage.NewToolResult(
		models.Message{Username: "bot", Timestamp: time.Now().Format(time.RFC1123Z)},
		"call_123", "web_search", `{"hits":1}`, nil,
	)
	require.NoError(t, err)

	err = ctxBucket.StoreMessages("", []models.Message{originalMsg, toolMsg})
	require.NoError(t, err)

	retrieved, err := ctxBucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, retrieved, 2)

	assert.Equal(t, originalMsg.Role, retrieved[0].Role)
	assert.Equal(t, originalMsg.Username, retrieved[0].Username)
	assert.Equal(t, originalMsg.ReasoningContent, retrieved[0].ReasoningContent)
	assert.Equal(t, []byte(originalMsg.StorageRecord), []byte(retrieved[0].StorageRecord))
	assert.NotEmpty(t, retrieved[0].ToolCalls)
	assert.Equal(t, toolMsg.Role, retrieved[1].Role)
	assert.Equal(t, []byte(toolMsg.StorageRecord), []byte(retrieved[1].StorageRecord))
}

func TestGet_ReturnedValueSurvivesWritesAndReopen(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	defer repo.Close()

	ctxBucket, err := GetContextBucket(repo, "test_contexts")
	require.NoError(t, err)

	original := make([]byte, 4096)
	for i := range original {
		original[i] = 'A'
	}
	require.NoError(t, ctxBucket.Set("retained", original))

	retained, err := ctxBucket.Get("retained")
	require.NoError(t, err)
	require.Equal(t, original, retained)

	replacement := make([]byte, 4096)
	for i := range replacement {
		replacement[i] = 'B'
	}
	for i := range 64 {
		require.NoError(t, ctxBucket.Set("retained", replacement))
		require.NoError(t, ctxBucket.Set(fmt.Sprintf("churn-%d", i), replacement))
	}
	assert.Equal(t, original, retained, "retained value must not track later writes")

	require.NoError(t, repo.DB.Close())
	reopened, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	defer reopened.Close()

	reopenedBucket, err := GetContextBucket(reopened, "test_contexts")
	require.NoError(t, err)
	require.NoError(t, reopenedBucket.Set("retained", []byte("C")))
	assert.Equal(t, original, retained, "retained value must remain valid after reopen")
}

func openBucketWithCorruptMiddleAccumulationRow(t *testing.T) (*Repository, *ContextBucket) {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := OpenOrCreateRepository(dbPath, "")
	require.NoError(t, err)
	t.Cleanup(repo.Close)

	bucket, err := GetContextBucket(repo, "test_contexts")
	require.NoError(t, err)

	require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{
		{Role: "user", Username: "u", Text: "first"},
		{Role: "user", Username: "u", Text: "middle", Timestamp: "Mon, 01 Jan 2024 00:00:00 +0000"},
		{Role: "user", Username: "u", Text: "last", Timestamp: "Mon, 01 Jan 2024 00:00:00 +0000"},
	}))
	require.NoError(t, repo.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(bucket.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("contexts bucket not found")
		}
		current := contexts.Get([]byte("accumulation_current"))
		if current == nil {
			return fmt.Errorf("accumulation current not found")
		}
		nested := contexts.Bucket(current)
		if nested == nil {
			return fmt.Errorf("accumulation nested bucket not found")
		}
		return nested.Put(u64tob(2), []byte("not json at all"))
	}))
	return repo, bucket
}

func TestContextReads_DiscardPartialResultsOnCorruptMiddleRow(t *testing.T) {
	t.Run("GetCurrentContext", func(t *testing.T) {
		_, bucket := openBucketWithCorruptMiddleAccumulationRow(t)
		msgs, err := bucket.GetCurrentContext("accumulation")
		require.Error(t, err)
		assert.Nil(t, msgs, "partial results must be discarded on decode failure")
	})

	t.Run("GetMessages", func(t *testing.T) {
		_, bucket := openBucketWithCorruptMiddleAccumulationRow(t)
		msgs, err := bucket.GetMessages("accumulation", "ctxA")
		require.Error(t, err)
		assert.Nil(t, msgs, "partial results must be discarded on decode failure")
	})

	t.Run("GetCurrentContextWithKeys", func(t *testing.T) {
		_, bucket := openBucketWithCorruptMiddleAccumulationRow(t)
		keyed, err := bucket.GetCurrentContextWithKeys("accumulation")
		require.Error(t, err)
		assert.Nil(t, keyed, "partial keyed results must be discarded on decode failure")
	})

	t.Run("GetCurrentContextWithNormalizedTimestamps", func(t *testing.T) {
		repo, bucket := openBucketWithCorruptMiddleAccumulationRow(t)
		arrival := time.Date(2024, time.January, 2, 3, 4, 5, 0, time.UTC)

		keyed, err := bucket.GetCurrentContextWithNormalizedTimestamps("accumulation", arrival)
		require.Error(t, err)
		assert.Nil(t, keyed, "partial normalization results must be discarded on decode failure")

		var firstTimestamp string
		require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
			contexts := tx.Bucket([]byte(bucket.CtxBucketName))
			if contexts == nil {
				return fmt.Errorf("contexts bucket not found")
			}
			current := contexts.Get([]byte("accumulation_current"))
			if current == nil {
				return fmt.Errorf("accumulation current not found")
			}
			nested := contexts.Bucket(current)
			if nested == nil {
				return fmt.Errorf("accumulation nested bucket not found")
			}
			raw := nested.Get(u64tob(1))
			if raw == nil {
				return fmt.Errorf("first record not found")
			}
			msg, err := decodeStoredMessage(raw)
			if err != nil {
				return err
			}
			firstTimestamp = msg.Timestamp
			return nil
		}))
		assert.Empty(t, firstTimestamp,
			"earlier normalization must roll back with the failed transaction")
	})
}
