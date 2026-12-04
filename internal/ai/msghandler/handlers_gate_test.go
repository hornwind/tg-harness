package msghandler

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A context build that fails must fail the whole turn closed: the surfaced
// error is the build error, the incoming message is never mutated, and no
// answer is persisted. The builder's own model-based compaction attempt
// before failing is expected and not asserted against.

// Rule-load failure, end to-end: an unreadable rule file makes the build
// fail, and no backend is registered at all - so the build error must
// surface before any backend lookup could produce a different one.
func TestHandleImmediateResponse_CtxBuildFailure_FailsClosed(t *testing.T) {
	// The rules dir resolves relative to the process working directory, so
	// chdir into a temp root holding an unreadable ./rules/broken.md.
	t.Chdir(t.TempDir())
	require.NoError(t, os.Mkdir("rules", 0o755))
	require.NoError(t, os.WriteFile("rules/broken.md", []byte("rule text"), 0o644))
	require.NoError(t, os.Chmod("rules/broken.md", 0o000))

	// Valid system prompt so the build proceeds past it and fails on the rule
	// file, not on the prompt.
	sysPromptFile := filepath.Join(t.TempDir(), "system_prompt.txt")
	require.NoError(t, os.WriteFile(sysPromptFile, []byte("test system prompt"), 0o644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: sysPromptFile,
		CharacterName:            "TestBot",
		ReplyAnswerPrompt:        "ANSWER-PROMPT-MARKER",
	})
	defer config.SetConfig(origCfg)

	mh := &MessageHandler{storage: NewMockRepository()}
	chatID := int64(515001)
	carriage := &models.Carriage{
		MsgType:   models.MsgTypePrivate,
		ChatID:    chatID,
		Recipient: "rcpt",
		Msg:       &models.Message{Role: "user", Username: "u", Text: "hi", Instructions: "BASE"},
	}

	result, err := mh.HandleImmediateResponse(t.Context(), chatID, carriage)
	require.Nil(t, result)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "context build failed",
		"the build error must surface, not a downstream one")
	assert.Equal(t, "BASE", carriage.Msg.Instructions,
		"a failed build must not mutate the incoming message")

	ctxBkt, bktErr := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, bktErr)
	stored, getErr := ctxBkt.GetCurrentContext("")
	require.NoError(t, getErr)
	assert.Empty(t, stored, "a failed build must persist nothing")
}

// Compaction failure, end to end: a stale static-context envelope demands a
// compaction whose summarization LLM errors on every call. The build fails,
// the gate returns before any generation, and the seeded history is intact.
func TestHandleImmediateResponse_CompactionFailure_FailsClosed(t *testing.T) {
	sysPromptFile := filepath.Join(t.TempDir(), "system_prompt.txt")
	require.NoError(t, os.WriteFile(sysPromptFile, []byte("test system prompt"), 0o644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: sysPromptFile,
		CharacterName:            "TestBot",
		ContextCompactionPrompt:  "Summarize the conversation",
		EnableMerkleCompaction:   true,
	})
	defer config.SetConfig(origCfg)

	repo := NewMockRepository()
	chatID := int64(515002)
	bucketName := strconv.FormatInt(chatID, 10)
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	// Two messages make the compaction split non-empty; the stale envelope
	// forces the change detection to demand a compaction.
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))
	require.NoError(t, bucket.Set(ctxbuild.KeyMerkleTree, staleMerkleEnvelope()))

	// The summarization backend exists but its LLM errors on every call, so
	// the builder's compaction attempt fails before any commit.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "upstream unavailable", http.StatusInternalServerError)
	}))
	defer server.Close()

	fakeLLM, llmErr := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, llmErr)

	backendName := "gate-test-summarization-backend"
	registry := core.GetBackendRegistry()
	modelCfg := config.ModelConfig{
		Name:   "test-model",
		Model:  "test-model",
		URL:    server.URL,
		APIKey: "test-key",
	}
	require.NoError(t, registry.RegisterBackend(backendName, modelCfg, true, models.ModelPurposeSummarization, fakeLLM))
	t.Cleanup(func() { assert.NoError(t, registry.RemoveBackend(backendName)) })

	mh := &MessageHandler{storage: repo}
	carriage := &models.Carriage{
		MsgType:   models.MsgTypePrivate,
		ChatID:    chatID,
		Recipient: "rcpt",
		Msg:       &models.Message{Role: "user", Username: "u", Text: "hi", Instructions: "BASE"},
	}

	result, err := mh.HandleImmediateResponse(t.Context(), chatID, carriage)
	require.Nil(t, result)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "context build failed",
		"the compaction failure must surface through the gate")
	assert.Equal(t, "BASE", carriage.Msg.Instructions,
		"a failed build must not mutate the incoming message")

	live, getErr := bucket.GetCurrentContext("")
	require.NoError(t, getErr)
	require.Len(t, live, 2, "no answer may be persisted after a failed build")
}
