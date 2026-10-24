package msghandler

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

// Fresh chat, no history: the gate must return a no-op before any plan
// preparation or write fires.
func TestForceCompaction_EmptyHistory_NoOp(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	mh := &MessageHandler{storage: repo}
	chatID := int64(314159)

	compacted, err := mh.ForceCompaction(t.Context(), chatID)
	require.NoError(t, err)
	assert.False(t, compacted)

	ctxBkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	compactedKey, err := ctxBkt.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, err)
	assert.Empty(t, compactedKey)
	lengthKey, err := ctxBkt.Get(contextLengthKey)
	require.NoError(t, err)
	assert.Empty(t, lengthKey)
}

// One seeded message: 1*75/100 = 0, so the 75% split yields an empty Head.
// The automatic path commits anyway (TestContextCompaction_EmptyHeadPostState
// proves context_length gets the 8-byte reset); ForceCompaction must refuse
// the commit entirely.
func TestForceCompaction_TinyHistory_EmptyHead_NoCommit(t *testing.T) {
	origCfg := config.GetConfig()
	defer config.SetConfig(origCfg)
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
	})

	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	chatID := int64(789012)
	ctxBkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)

	require.NoError(t, ctxBkt.StoreMessages("", []models.Message{
		{Role: "user", Text: "hello", Username: "tester"},
	}))

	mh := &MessageHandler{storage: repo}
	compacted, err := mh.ForceCompaction(t.Context(), chatID)
	require.NoError(t, err)
	assert.False(t, compacted)

	lengthBytes, err := ctxBkt.Get(contextLengthKey)
	require.NoError(t, err)
	assert.Empty(t, lengthBytes)

	compactedBytes, err := ctxBkt.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, err)
	assert.Empty(t, compactedBytes)

	// Storage untouched: the seeded message is still the live history.
	liveMsgs, err := ctxBkt.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, liveMsgs, 1)
	assert.Equal(t, "hello", liveMsgs[0].Text)
}

// Two seeded messages: 2*75/100 = 1, so the split yields a non-empty Head
// and the shared tail runs with a fake summarization LLM (httptest). No
// pinned_memory side effects.
func TestForceCompaction_DelegatesAndCommits(t *testing.T) {
	origCfg := config.GetConfig()
	defer config.SetConfig(origCfg)
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
	})

	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	chatID := int64(222333444)
	ctxBkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)

	require.NoError(t, ctxBkt.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))

	// Pre-existing pinned memory must survive ForceCompaction untouched.
	// Re-read after the run instead of holding the pre-run slice: bbolt
	// values reference the mmap and go stale across later writes.
	require.NoError(t, ctxBkt.Set(pinnedMemoryKey, []byte("keep me")))

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, `{
			"id": "chatcmpl-test",
			"object": "chat.completion",
			"created": 1700000000,
			"model": "test-model",
			"choices": [
				{
					"index": 0,
					"message": {"role": "assistant", "content": "This is a summary."},
					"finish_reason": "stop"
				}
			],
			"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
		}`)
	}))
	defer server.Close()

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)

	backendName := "test-force-compaction-backend"
	registry := core.GetBackendRegistry()
	modelCfg := config.ModelConfig{
		Name:   "test-model",
		Model:  "test-model",
		Url:    server.URL,
		ApiKey: "test-key",
	}
	require.NoError(t, registry.RegisterBackend(backendName, modelCfg, true, models.ModelPurposeSummarization, fakeLLM))
	t.Cleanup(func() { assert.NoError(t, registry.RemoveBackend(backendName)) })

	mh := &MessageHandler{storage: repo}
	compacted, err := mh.ForceCompaction(t.Context(), chatID)
	require.NoError(t, err)
	assert.True(t, compacted)

	summaryBytes, err := ctxBkt.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, err)
	assert.Equal(t, "This is a summary.", string(summaryBytes))

	pinnedAfter, err := ctxBkt.Get(pinnedMemoryKey)
	require.NoError(t, err)
	assert.Equal(t, "keep me", string(pinnedAfter))
}

// Non-empty Head but no summarization backend registered: the shared tail
// fails before any LLM call, and the returned error must be human-facing.
func TestForceCompaction_ErrorRewrappedForUser(t *testing.T) {
	origCfg := config.GetConfig()
	defer config.SetConfig(origCfg)
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
	})

	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	chatID := int64(415141)
	ctxBkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)

	require.NoError(t, ctxBkt.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))

	mh := &MessageHandler{storage: repo}
	compacted, err := mh.ForceCompaction(t.Context(), chatID)
	require.Error(t, err)
	assert.False(t, compacted)

	msg := err.Error()
	assert.Contains(t, msg, strconv.FormatInt(chatID, 10))
	assert.Contains(t, msg, "retry")
	assert.NotContains(t, msg, "tool call")

	// The tail failed before its writes: the context is unchanged.
	lengthBytes, err := ctxBkt.Get(contextLengthKey)
	require.NoError(t, err)
	assert.Empty(t, lengthBytes)
}

// Fresh chat, no history: the full split has nothing to summarize either,
// so the gate must return a no-op before any plan preparation or write
// fires.
func TestForceFullCompaction_EmptyHistory_NoOp(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	mh := &MessageHandler{storage: repo}
	chatID := int64(161803)

	compacted, err := mh.ForceFullCompaction(t.Context(), chatID)
	require.NoError(t, err)
	assert.False(t, compacted)

	ctxBkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	compactedKey, err := ctxBkt.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, err)
	assert.Empty(t, compactedKey)
	lengthKey, err := ctxBkt.Get(contextLengthKey)
	require.NoError(t, err)
	assert.Empty(t, lengthKey)
}

// Two seeded messages: the 100% split moves everything into the Head, so
// the whole history is summarized into compacted_context and the live tail
// is empty after the commit. No pinned_memory side effects.
func TestForceFullCompaction_FullSplit_Commits(t *testing.T) {
	origCfg := config.GetConfig()
	defer config.SetConfig(origCfg)
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
	})

	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	chatID := int64(999888777)
	ctxBkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)

	require.NoError(t, ctxBkt.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))

	// Pre-existing pinned memory must survive untouched. Re-read after the
	// run instead of holding the pre-run slice: bbolt values reference the
	// mmap and go stale across later writes.
	require.NoError(t, ctxBkt.Set(pinnedMemoryKey, []byte("keep me")))

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, `{
			"id": "chatcmpl-test",
			"object": "chat.completion",
			"created": 1700000000,
			"model": "test-model",
			"choices": [
				{
					"index": 0,
					"message": {"role": "assistant", "content": "This is a summary."},
					"finish_reason": "stop"
				}
			],
			"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
		}`)
	}))
	defer server.Close()

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)

	backendName := "test-force-full-compaction-backend"
	registry := core.GetBackendRegistry()
	modelCfg := config.ModelConfig{
		Name:   "test-model",
		Model:  "test-model",
		Url:    server.URL,
		ApiKey: "test-key",
	}
	require.NoError(t, registry.RegisterBackend(backendName, modelCfg, true, models.ModelPurposeSummarization, fakeLLM))
	t.Cleanup(func() { assert.NoError(t, registry.RemoveBackend(backendName)) })

	mh := &MessageHandler{storage: repo}
	compacted, err := mh.ForceFullCompaction(t.Context(), chatID)
	require.NoError(t, err)
	assert.True(t, compacted)

	summaryBytes, err := ctxBkt.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, err)
	assert.Equal(t, "This is a summary.", string(summaryBytes))

	// The full split leaves no live tail: the whole history was archived.
	liveMsgs, err := ctxBkt.GetCurrentContext("")
	require.NoError(t, err)
	assert.Empty(t, liveMsgs)

	pinnedAfter, err := ctxBkt.Get(pinnedMemoryKey)
	require.NoError(t, err)
	assert.Equal(t, "keep me", string(pinnedAfter))
}
