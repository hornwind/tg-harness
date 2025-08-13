package tgrouter

import (
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"go.etcd.io/bbolt"
)

func TestRouterOptions_Initialization(t *testing.T) {
	// Create a temporary directory for testing
	tempDir := t.TempDir()

	// Test that we can initialize the repository
	path := filepath.Join(tempDir, "data.db")
	db, err := bboltstor.OpenOrCreateRepository(path, "contexts")
	assert.NoError(t, err)
	assert.NotNil(t, db)
	defer db.Close()

	// Test that we can initialize the context bucket
	contextBucket, err := db.GetCtxBucket("contexts")
	assert.NoError(t, err)
	assert.NotNil(t, contextBucket)

	// Verify the bucket structure
	err = db.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte("contexts"))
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

	// Test that we can store and retrieve messages
	testMessage := models.NewMessage("testuser", "user", "test message", "", "")
	err = contextBucket.StoreMessages([]models.Message{*testMessage})
	assert.NoError(t, err)

	// Get the current context
	messages, err := contextBucket.GetCurrentContext()
	assert.NoError(t, err)
	assert.Len(t, messages, 1)
	assert.Equal(t, "test message", messages[0].Text)

	// Test context rotation functionality
	err = contextBucket.ShrinkTo(1)
	assert.NoError(t, err)

	// Verify the context was shrunk
	messages, err = contextBucket.GetCurrentContext()
	assert.NoError(t, err)
	assert.Len(t, messages, 1)
}

func TestRouterOptions_NewRouterOptions(t *testing.T) {
	router := NewRouterOptions()
	assert.NotNil(t, router)
	assert.Equal(t, 100, router.messageLimit)
}
