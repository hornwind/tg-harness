package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// TestPrepareSystemPromptMsg_WithAgents tests that the system prompt includes
// the available_agents block when agents metadata is provided.
func TestPrepareSystemPromptMsg_WithAgents(t *testing.T) {
	testCases := []struct {
		name             string
		systemPrompt     string
		context          string
		memory           string
		availableAgents  string
		expectedContains []string
		notContains      []string
	}{
		{
			name:            "all fields populated",
			systemPrompt:    "You are a helpful AI assistant.",
			context:         "Previous conversation context",
			memory:          "Important facts to remember",
			availableAgents: "- agent1: A specialized agent\n- agent2: Another agent\n",
			expectedContains: []string{
				"You are a helpful AI assistant.",
				"<context_summary>",
				"Previous conversation context",
				"</context_summary>",
				"<pinned_memory>",
				"Important facts to remember",
				"</pinned_memory>",
				"<available_agents>",
				"- agent1: A specialized agent",
				"</available_agents>",
			},
			notContains: []string{},
		},
		{
			name:            "only agents populated",
			systemPrompt:    "System prompt",
			context:         "",
			memory:          "",
			availableAgents: "- researcher: Research agent\n",
			expectedContains: []string{
				"System prompt",
				"<available_agents>",
				"- researcher: Research agent",
				"</available_agents>",
			},
			notContains: []string{
				"<context_summary>",
				"<pinned_memory>",
				"<available_skills>",
			},
		},
		{
			name:            "agents but no context or memory",
			systemPrompt:    "Base prompt",
			context:         "",
			memory:          "",
			availableAgents: "- agent1: Description\n",
			expectedContains: []string{
				"Base prompt",
				"<available_agents>",
				"- agent1: Description",
				"</available_agents>",
			},
			notContains: []string{
				"<context_summary>",
				"<pinned_memory>",
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			msg, err := PrepareSystemPromptMsg(
				tc.systemPrompt,
				tc.context,
				tc.memory,
				"",
				tc.availableAgents,
				"",
			)

			require.NoError(t, err)
			require.NotNil(t, msg)
			assert.Equal(t, "system", msg.Role)

			// Check all expected content is present
			for _, expected := range tc.expectedContains {
				assert.Contains(t, msg.Text, expected, "expected system prompt to contain %q", expected)
			}

			// Check content that should NOT be present
			for _, notExpected := range tc.notContains {
				assert.NotContains(t, msg.Text, notExpected, "expected system prompt NOT to contain %q", notExpected)
			}
		})
	}
}

// TestPrepareSystemPromptMsg_NoAgents tests that the system prompt excludes
// the available_agents block when agents metadata is empty.
func TestPrepareSystemPromptMsg_NoAgents(t *testing.T) {
	testCases := []struct {
		name             string
		systemPrompt     string
		context          string
		memory           string
		availableAgents  string
		expectedContains []string
		notContains      []string
	}{
		{
			name:            "empty agents string",
			systemPrompt:    "Test prompt",
			context:         "",
			memory:          "",
			availableAgents: "",
			expectedContains: []string{
				"Test prompt",
			},
			notContains: []string{
				"<available_agents>",
				"<available_skills>",
				"<context_summary>",
				"<pinned_memory>",
			},
		},
		{
			name:            "context and memory but no agents",
			systemPrompt:    "Base",
			context:         "Some context",
			memory:          "Some memory",
			availableAgents: "",
			expectedContains: []string{
				"Base",
				"<context_summary>",
				"Some context",
				"</context_summary>",
				"<pinned_memory>",
				"Some memory",
				"</pinned_memory>",
			},
			notContains: []string{
				"<available_agents>",
				"<available_skills>",
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			msg, err := PrepareSystemPromptMsg(
				tc.systemPrompt,
				tc.context,
				tc.memory,
				"",
				tc.availableAgents,
				"",
			)

			require.NoError(t, err)
			require.NotNil(t, msg)
			assert.Equal(t, "system", msg.Role)

			// Check all expected content is present
			for _, expected := range tc.expectedContains {
				assert.Contains(t, msg.Text, expected, "expected system prompt to contain %q", expected)
			}

			// Check content that should NOT be present
			for _, notExpected := range tc.notContains {
				assert.NotContains(t, msg.Text, notExpected, "expected system prompt NOT to contain %q", notExpected)
			}
		})
	}
}

// TestPrepareSystemPromptMsg_EmptySystemPrompt tests error handling for empty system prompt.
func TestBuildContext_EmptySystemPrompt(t *testing.T) {
	promptPath := filepath.Join(t.TempDir(), "prompt.txt")
	require.NoError(t, os.WriteFile(promptPath, nil, 0o644))
	previous := config.GetConfig()
	config.SetConfig(&config.Config{MainSystemPromptFilePath: promptPath})
	t.Cleanup(func() { config.SetConfig(previous) })
	mh := &MessageHandler{storage: NewMockRepository()}

	messages, err := mh.buildContext(12345, nil)
	require.ErrorContains(t, err, "system prompt is empty")
	assert.Nil(t, messages)
}

func TestPrepareSystemPromptMsg_EmptySystemPrompt(t *testing.T) {
	msg, err := PrepareSystemPromptMsg("", "", "", "", "", "")

	require.Error(t, err)
	assert.Contains(t, err.Error(), "system prompt is empty")
	assert.Nil(t, msg)
}

// TestPrepareSystemPromptMsg_BlockOrder tests that blocks appear in correct order:
// system prompt -> context -> memory -> agents
func TestPrepareSystemPromptMsg_BlockOrder(t *testing.T) {
	msg, err := PrepareSystemPromptMsg(
		"SYSTEM_PROMPT_TEXT",
		"CONTEXT_TEXT",
		"MEMORY_TEXT",
		"",
		"AGENTS_TEXT",
		"",
	)

	require.NoError(t, err)
	require.NotNil(t, msg)

	// Find positions of each block
	systemIdx := strings.Index(msg.Text, "SYSTEM_PROMPT_TEXT")
	contextIdx := strings.Index(msg.Text, "CONTEXT_TEXT")
	memoryIdx := strings.Index(msg.Text, "MEMORY_TEXT")
	agentsIdx := strings.Index(msg.Text, "AGENTS_TEXT")

	// Verify order: system < context < memory < agents
	assert.Less(t, systemIdx, contextIdx, "system prompt should come before context")
	assert.Less(t, contextIdx, memoryIdx, "context should come before memory")
	assert.Less(t, memoryIdx, agentsIdx, "memory should come before agents")
	// No wiki_index block when wikiIndex is empty
}

// TestPrepareSystemPromptMsg_BlockOrderWithWiki tests wiki_index block positioning.

// TestWikiIndexOmittedWhenEmpty verifies no <wiki_index> block when wikiIndex is empty.

// TestWikiIndexRenderedWithContent verifies <wiki_index> block contains the provided content.

// TestWikiIndexTemplateInjectionSafety verifies that Go template syntax in wikiIndex
// is rendered literally, not interpolated.

func TestAppendWikiIndexToContext(t *testing.T) {
	t.Run("stores wiki index as system_reminder message", func(t *testing.T) {
		tmpDir := t.TempDir()
		chatID := int64(123456)

		// Create wiki index file
		chatWikiDir := filepath.Join(tmpDir, fmt.Sprintf("%d", chatID))
		require.NoError(t, os.MkdirAll(chatWikiDir, 0o755))
		indexContent := "# Wiki Index\n\n| Article |\n|\n| foo |\n"
		require.NoError(t, os.WriteFile(
			filepath.Join(chatWikiDir, "index.md"),
			[]byte(indexContent),
			0o644,
		))

		// Set config with wiki dir and index prompt
		origCfg := config.GetConfig()
		defer config.SetConfig(origCfg)
		config.SetConfig(&config.Config{
			CharacterName: "TestBot",
			ChatWiki: config.ChatWikiConfig{
				WikiDir:     tmpDir,
				IndexPrompt: "Below is the wiki index.",
			},
		})

		// Set up mock repo
		repo := NewMockRepository()
		require.NoError(t, repo.CreateBucket(fmt.Sprintf("%d", chatID)))

		appendWikiIndexToContext(repo, chatID)

		// Verify the message was stored
		bucket, err := repo.GetCtxBucket(fmt.Sprintf("%d", chatID))
		require.NoError(t, err)
		mockBucket := bucket.(*MockContextBucket)
		msgs, err := mockBucket.GetCurrentContext("")
		require.NoError(t, err)
		require.Len(t, msgs, 1)

		assert.Equal(t, "system", msgs[0].Role)
		assert.Equal(t, "system_reminder", msgs[0].Username)
		expectedPath := filepath.Join(tmpDir, fmt.Sprintf("%d", chatID))
		assert.Contains(t, msgs[0].Text, "Below is the wiki index.")
		assert.Contains(t, msgs[0].Text, "## Wiki Index: "+expectedPath)
		assert.Contains(t, msgs[0].Text, indexContent)
	})

	t.Run("skips when index.md does not exist", func(t *testing.T) {
		tmpDir := t.TempDir()
		chatID := int64(999999)

		origCfg := config.GetConfig()
		defer config.SetConfig(origCfg)
		config.SetConfig(&config.Config{
			CharacterName: "TestBot",
			ChatWiki: config.ChatWikiConfig{
				WikiDir:     tmpDir,
				IndexPrompt: "prompt",
			},
		})

		repo := NewMockRepository()
		require.NoError(t, repo.CreateBucket(fmt.Sprintf("%d", chatID)))

		// Should not panic or store anything
		appendWikiIndexToContext(repo, chatID)

		bucket, err := repo.GetCtxBucket(fmt.Sprintf("%d", chatID))
		require.NoError(t, err)
		mockBucket := bucket.(*MockContextBucket)
		msgs, err := mockBucket.GetCurrentContext("")
		require.NoError(t, err)
		assert.Empty(t, msgs)
	})

	t.Run("skips when config is nil", func(t *testing.T) {
		origCfg := config.GetConfig()
		defer config.SetConfig(origCfg)
		config.SetConfig(nil)

		repo := NewMockRepository()
		// Should not panic
		appendWikiIndexToContext(repo, 123456)
	})

	t.Run("skips when wiki dir is empty", func(t *testing.T) {
		origCfg := config.GetConfig()
		defer config.SetConfig(origCfg)
		config.SetConfig(&config.Config{
			CharacterName: "TestBot",
			ChatWiki: config.ChatWikiConfig{
				WikiDir: "",
			},
		})

		repo := NewMockRepository()
		// Should not panic or store anything
		appendWikiIndexToContext(repo, 123456)
	})

	t.Run("skips when GetCtxBucket fails", func(t *testing.T) {
		tmpDir := t.TempDir()
		chatID := int64(555555)

		chatWikiDir := filepath.Join(tmpDir, fmt.Sprintf("%d", chatID))
		require.NoError(t, os.MkdirAll(chatWikiDir, 0o755))
		require.NoError(t, os.WriteFile(
			filepath.Join(chatWikiDir, "index.md"),
			[]byte("content"),
			0o644,
		))

		origCfg := config.GetConfig()
		defer config.SetConfig(origCfg)
		config.SetConfig(&config.Config{
			CharacterName: "TestBot",
			ChatWiki: config.ChatWikiConfig{
				WikiDir:     tmpDir,
				IndexPrompt: "prompt",
			},
		})

		repo := NewMockRepository()
		repo.errorOnGet = true

		// Should not panic
		appendWikiIndexToContext(repo, chatID)
	})
}

// setupCtxBuildTest creates a temp system prompt file, sets config, and returns
// a cleanup function. Shared by ctxBuild tests.
func setupCtxBuildTest(t *testing.T) (*config.Config, func()) {
	t.Helper()
	tempDir := t.TempDir()
	sysPromptFile := filepath.Join(tempDir, "system_prompt.txt")
	require.NoError(t, os.WriteFile(sysPromptFile, []byte("test system prompt"), 0644))

	origCfg := config.GetConfig()
	testCfg := &config.Config{
		MainSystemPromptFilePath: sysPromptFile,
		CharacterName:            "TestBot",
		ContextCompactionPrompt:  "Summarize the conversation",
		EnableMerkleCompaction:   true,
	}
	config.SetConfig(testCfg)
	return testCfg, func() { config.SetConfig(origCfg) }
}

// staleMerkleEnvelope returns a fixed v2 merkle envelope whose root is
// guaranteed to differ from any real static-context root, forcing
// detectContextChange to report a change and Build to return
// PendingCompaction. The leaf and root values are valid 64-char hex strings so
// decodeMerkleEnvelope accepts them, but they do not correspond to any real
// SHA-256 output. The all-zero leaves cannot match a computed leaf, so the
// root mismatch is guaranteed for any static context.
func staleMerkleEnvelope() []byte {
	return []byte(`{"v":2,"root":"0000000000000000000000000000000000000000000000000000000000000000","leaves":{"system_prompt":"0000000000000000000000000000000000000000000000000000000000000000","agent_reminder":"0000000000000000000000000000000000000000000000000000000000000000","skills_reminder":"0000000000000000000000000000000000000000000000000000000000000000","rules":"0000000000000000000000000000000000000000000000000000000000000000","tool_catalog":"0000000000000000000000000000000000000000000000000000000000000000"}}`)
}

// legacyMerkleEnvelope returns a hand-crafted version-1 envelope (four
// leaves). The seeding helpers emit v2 envelopes, so any migration test must
// build its legacy fixture by hand: decode short-circuits on the version
// field, so the payload beyond "v":1 is never interpreted.
func legacyMerkleEnvelope() []byte {
	return []byte(`{"v":1,"root":"0000000000000000000000000000000000000000000000000000000000000000","leaves":{"system_prompt":"0000000000000000000000000000000000000000000000000000000000000000","agent_reminder":"0000000000000000000000000000000000000000000000000000000000000000","skills_reminder":"0000000000000000000000000000000000000000000000000000000000000000","rules":"0000000000000000000000000000000000000000000000000000000000000000"}}`)
}

// TestCtxBuild_PendingCompaction_EmptyHead_CommitMechanics verifies that when
// Build returns PendingCompaction with an empty Head (1 message at 75% split =
// count 0), ctxBuild calls summarizeAndCommit (which skips the LLM call),
// re-Builds, and returns non-nil messages. No LLM backend is needed because
// the empty Head means summarizeMessages returns ("", nil) immediately.
func TestCtxBuild_PendingCompaction_EmptyHead_CommitMechanics(t *testing.T) {
	_, cfgCleanup := setupCtxBuildTest(t)
	defer cfgCleanup()

	chatID := int64(111222333)
	bucketName := strconv.FormatInt(chatID, 10)
	repo := NewMockRepository()
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	// Seed exactly 1 history message. splitForCompaction computes
	// count = 1*75/100 = 0, yielding an empty Head.
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "tester", Text: "hello"},
	}))

	// Seed a stale merkle envelope so the merkle gate returns PendingCompaction.
	require.NoError(t, bucket.Set(ctxbuild.KeyMerkleTree, staleMerkleEnvelope()))

	mh := &MessageHandler{storage: repo}
	msgs, _, err := mh.ctxBuild(context.Background(), chatID, nil)

	require.NoError(t, err)
	assert.NotNil(t, msgs)
	assert.NotEmpty(t, msgs)

	// CommitCompaction ran: compacted_context was written (empty summary
	// because Head was empty). The bucket Get cannot distinguish a written
	// empty value from a missing key (missing keys read back as empty), so
	// prove the write happened through the mock's data map directly: a
	// not-changed detection (e.g. a migration re-baseline) never writes this
	// key.
	mockBkt := bucket.(*MockContextBucket)
	require.Contains(t, mockBkt.data, ctxbuild.KeyCompactedContext,
		"CommitCompaction must write compacted_context even for an empty Head")
	compacted, getErr := bucket.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, getErr)
	assert.Equal(t, "", string(compacted))

	// The stale merkle envelope was overwritten by CommitCompaction with the
	// freshly computed envelope.
	envelope, getErr := bucket.Get(ctxbuild.KeyMerkleTree)
	require.NoError(t, getErr)
	assert.NotEqual(t, string(staleMerkleEnvelope()), string(envelope))
}

// TestCtxBuild_PendingCompaction_FullPath verifies the full compaction path
// with a non-empty Head: summarizeAndCommit calls the LLM via the global
// backend registry, commits the compaction, and ctxBuild re-Builds.
func TestCtxBuild_PendingCompaction_FullPath(t *testing.T) {
	_, cfgCleanup := setupCtxBuildTest(t)
	defer cfgCleanup()
	examples := []models.Message{
		{Role: "user", Text: "example question"},
		{Role: "assistant", Text: "example answer"},
	}

	chatID := int64(222333444)
	bucketName := strconv.FormatInt(chatID, 10)
	repo := NewMockRepository()
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	// Seed 2 history messages. splitForCompaction computes
	// count = 2*75/100 = 1, yielding a non-empty Head of 1 message.
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))

	// Stale merkle envelope to trigger PendingCompaction.
	require.NoError(t, bucket.Set(ctxbuild.KeyMerkleTree, staleMerkleEnvelope()))
	require.NoError(t, bucket.Set(ctxbuild.KeyPinnedMemory, []byte("pinned memory")))

	// Register a fake summarization LLM backed by httptest.
	var llmHitCount atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		llmHitCount.Add(1)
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

	backendName := "test-summarization-backend"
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
	msgs, composition, err := mh.ctxBuild(context.Background(), chatID, nil, ctxbuild.WithExampleDialogue(examples))

	require.NoError(t, err)
	assert.NotNil(t, msgs)
	assert.NotEmpty(t, msgs)
	require.Equal(t, ctxbuild.Composition{
		ProtectedStatic:       len(msgs) - 5,
		ProtectedPinnedMemory: 1,
		EligiblePriorSummary:  1,
		ProtectedExamples:     2,
		EligibleInherited:     1,
	}, composition)
	require.Positive(t, composition.ProtectedStatic)

	// The fake LLM was hit during summarization.
	assert.Greater(t, llmHitCount.Load(), int64(0), "fake LLM should have been called for summarization")

	// CommitCompaction ran: compacted_context was written with the summary.
	compacted, getErr := bucket.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, getErr)
	assert.Equal(t, "This is a summary.", string(compacted))
}

// TestCtxBuild_Ready_DoesNotCallSummarizeAndCommit verifies that when Build
// returns Ready (no stale SHA, seed case), ctxBuild returns messages directly
// without calling summarizeAndCommit.
func TestCtxBuild_Ready_DoesNotCallSummarizeAndCommit(t *testing.T) {
	_, cfgCleanup := setupCtxBuildTest(t)
	defer cfgCleanup()

	chatID := int64(333444555)
	bucketName := strconv.FormatInt(chatID, 10)
	repo := NewMockRepository()
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	// Seed 1 history message but do NOT seed a stale SHA.
	// Build's seed case (no stored SHA) writes the SHA and proceeds to assembly.
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "tester", Text: "hello"},
	}))

	mh := &MessageHandler{storage: repo}
	msgs, _, err := mh.ctxBuild(context.Background(), chatID, nil)

	require.NoError(t, err)
	assert.NotNil(t, msgs)
	assert.NotEmpty(t, msgs)

	// summarizeAndCommit was NOT called: compacted_context must not exist.
	compacted, getErr := bucket.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, getErr)
	assert.Empty(t, compacted, "compacted_context should not exist when summarizeAndCommit was not called")
}

// TestCtxBuild_SummarizeAndCommitError_Propagates verifies that when
// summarizeAndCommit fails (CommitCompaction hits a Set error), ctxBuild
// propagates the wrapped error instead of returning nil messages.
func TestCtxBuild_SummarizeAndCommitError_Propagates(t *testing.T) {
	_, cfgCleanup := setupCtxBuildTest(t)
	defer cfgCleanup()

	chatID := int64(444555666)
	bucketName := strconv.FormatInt(chatID, 10)
	repo := NewMockRepository()
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	// Seed 1 history message + stale merkle envelope BEFORE enabling errorOnSet.
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "tester", Text: "hello"},
	}))
	require.NoError(t, bucket.Set(ctxbuild.KeyMerkleTree, staleMerkleEnvelope()))

	// Enable Set errors AFTER seeding. The first Build does not call Set on
	// the PendingCompaction path, so it succeeds. CommitCompaction's first Set
	// (KeyCompactedContext) fails, causing summarizeAndCommit to return error.
	mockBucket := bucket.(*MockContextBucket)
	mockBucket.errorOnSet = true

	mh := &MessageHandler{storage: repo}
	msgs, _, err := mh.ctxBuild(context.Background(), chatID, nil)

	// Error must be propagated.
	require.Error(t, err)
	assert.Nil(t, msgs)
	assert.Contains(t, err.Error(), "static-context compaction")
}

// TestCtxBuild_StaticContextChange_FullPipeline verifies the complete
// end-to-end flow through the real ctxBuild method: a stale merkle envelope
// triggers Build to return PendingCompaction, ctxBuild calls summarizeAndCommit
// with the fully-optioned manager (which summarizes Head via the mock LLM and
// commits), CommitCompaction writes the fresh envelope, and re-Build returns
// Ready with non-nil messages.
//
// Manager-identity proof is behavioral: ctxBuild returns an error if re-Build
// returns PendingCompaction again (which would happen if an under-optioned
// manager had computed the envelope root, producing a mismatch on re-Build).
// So non-nil messages prove the fully-optioned manager was used.
func TestCtxBuild_StaticContextChange_FullPipeline(t *testing.T) {
	_, cfgCleanup := setupCtxBuildTest(t)
	defer cfgCleanup()

	chatID := int64(555666777)
	bucketName := strconv.FormatInt(chatID, 10)
	repo := NewMockRepository()
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	// Seed 2 history messages so splitForCompaction yields a non-empty Head
	// (count = 2*75/100 = 1).
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))

	// Stale merkle envelope forces Build's merkle gate to detect a root
	// mismatch and return PendingCompaction.
	staleEnvelope := staleMerkleEnvelope()
	require.NoError(t, bucket.Set(ctxbuild.KeyMerkleTree, staleEnvelope))

	// Register a fake summarization LLM backed by httptest.
	var llmHitCount atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		llmHitCount.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, `{
			"id": "chatcmpl-e2e",
			"object": "chat.completion",
			"created": 1700000000,
			"model": "test-model",
			"choices": [
				{
					"index": 0,
					"message": {"role": "assistant", "content": "E2E summary."},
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

	backendName := "e2e-full-pipeline-backend"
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
	msgs, _, err := mh.ctxBuild(context.Background(), chatID, nil)

	// Non-nil messages prove PendingCompaction -> commit -> re-Build -> Ready
	// completed. ctxBuild returns an error if re-Build is still
	// PendingCompaction, so reaching this point with no error proves the
	// fully-optioned manager was used for the commit.
	require.NoError(t, err)
	require.NotNil(t, msgs)
	assert.NotEmpty(t, msgs)

	// The fake summarization LLM was hit during Head summarization.
	assert.Greater(t, llmHitCount.Load(), int64(0),
		"fake LLM should have been called for summarization")

	// The stale envelope was overwritten by CommitCompaction with the freshly
	// computed envelope from the fully-optioned manager.
	freshEnvelope, getErr := bucket.Get(ctxbuild.KeyMerkleTree)
	require.NoError(t, getErr)
	assert.NotEqual(t, string(staleEnvelope), string(freshEnvelope),
		"KeyMerkleTree must change from stale seed to fresh value after compaction")

	// The compacted_context was written with the summary from the LLM.
	compacted, getErr := bucket.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, getErr)
	assert.Equal(t, "E2E summary.", string(compacted))
}

// TestCtxBuild_StatusReady_NoCompaction verifies that when Build returns Ready
// (no static-context change -- seed case with no stored envelope), ctxBuild
// returns messages directly without invoking summarizeAndCommit. No
// compacted_context key is written, proving no compaction occurred. The seed
// Build writes the baseline merkle envelope, but that is NOT a compaction
// write (compacted_context is the compaction marker and it is absent).
func TestCtxBuild_StatusReady_NoCompaction(t *testing.T) {
	_, cfgCleanup := setupCtxBuildTest(t)
	defer cfgCleanup()

	chatID := int64(666777888)
	bucketName := strconv.FormatInt(chatID, 10)
	repo := NewMockRepository()
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	// Seed 1 history message. Do NOT seed a merkle envelope: Build's seed
	// case writes the baseline envelope and returns Ready without compaction.
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "tester", Text: "hello"},
	}))

	mh := &MessageHandler{storage: repo}
	msgs, _, err := mh.ctxBuild(context.Background(), chatID, nil)

	require.NoError(t, err)
	require.NotNil(t, msgs)
	assert.NotEmpty(t, msgs)

	// summarizeAndCommit was NOT called: compacted_context must not exist
	// (it is only written by CommitCompaction).
	compacted, getErr := bucket.Get(ctxbuild.KeyCompactedContext)
	require.NoError(t, getErr)
	assert.Empty(t, compacted,
		"compacted_context must not exist when summarizeAndCommit was not called")

	// The seed Build wrote the baseline merkle envelope (this is NOT a
	// compaction write -- it is the initial seed path in Build).
	seedEnvelope, getErr := bucket.Get(ctxbuild.KeyMerkleTree)
	require.NoError(t, getErr, "seed Build should have written the baseline merkle envelope")
	assert.NotEmpty(t, seedEnvelope, "baseline merkle envelope must be non-empty")
}

// TestCtxBuild_LegacyV1Envelope_MigratesWithoutCompaction verifies the caller
// view of the v1-to-v2 envelope migration: a stored legacy (version 1)
// envelope with non-empty history must NOT trigger compaction. Build takes
// the migration branch inside detectContextChange, re-baselines the stored
// envelope to v2 through the seed guard, and returns Ready, so the request
// succeeds without any LLM call. The v1 fixture is a hand-crafted literal
// (legacyMerkleEnvelope) because the seeding helpers emit v2.
//
// Discriminators against pre-migration semantics (a v1 envelope compared as a
// normal envelope): its mismatching root would return PendingCompaction and,
// with no summarization backend registered, ctxBuild would fail the request
// with a summarize error; additionally CommitCompaction would write
// compacted_context. The NoError and key-absence assertions below both fail
// under those semantics.
func TestCtxBuild_LegacyV1Envelope_MigratesWithoutCompaction(t *testing.T) {
	_, cfgCleanup := setupCtxBuildTest(t)
	defer cfgCleanup()

	chatID := int64(888999000)
	bucketName := strconv.FormatInt(chatID, 10)
	repo := NewMockRepository()
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)

	// Two messages: history is non-empty and the compaction split would yield
	// a non-empty Head, so compare-and-compact semantics would call the
	// (unregistered) summarization backend.
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))
	require.NoError(t, bucket.Set(ctxbuild.KeyMerkleTree, legacyMerkleEnvelope()))

	mh := &MessageHandler{storage: repo}
	msgs, _, err := mh.ctxBuild(t.Context(), chatID, nil)

	// Migration is silent from the caller's perspective: the request succeeds.
	require.NoError(t, err)
	require.NotNil(t, msgs)
	assert.NotEmpty(t, msgs)

	// No compaction ran: compacted_context must be absent. The bucket Get
	// reads missing keys back as empty, so prove absence through the mock's
	// data map.
	mockBkt := bucket.(*MockContextBucket)
	assert.NotContains(t, mockBkt.data, ctxbuild.KeyCompactedContext,
		"migration must not run summarizeAndCommit")

	// The stored envelope was re-baselined to v2 with the tool_catalog leaf.
	migrated, getErr := bucket.Get(ctxbuild.KeyMerkleTree)
	require.NoError(t, getErr)
	assert.NotEqual(t, string(legacyMerkleEnvelope()), string(migrated),
		"the legacy envelope must be replaced by the migration write")
	var envelope struct {
		V      int               `json:"v"`
		Leaves map[string]string `json:"leaves"`
	}
	require.NoError(t, json.Unmarshal(migrated, &envelope))
	assert.Equal(t, 2, envelope.V, "stored envelope must be migrated to version 2")
	assert.Contains(t, envelope.Leaves, "tool_catalog",
		"migrated envelope must carry the tool_catalog leaf")
}

// messageText concatenates the text parts of a MessageContent.
func messageText(mc llms.MessageContent) string {
	var sb strings.Builder
	for _, part := range mc.Parts {
		if tp, ok := part.(llms.TextContent); ok {
			sb.WriteString(tp.Text)
		}
	}
	return sb.String()
}

// TestCtxBuild_UsesCtxwiringParity verifies that ctxBuild, now wired through
// ctxwiring.NewManager, produces output identical to the pre-refactor inline
// wiring EXCEPT for the one deliberate behavior change: the persisted
// <loaded_skill name="improved-thinking"> message now actually appears (the
// old inline wiring shadowed the persisted-skills list with an empty map, so
// it never did). The pre-refactor option set is reconstructed inline here.
func TestCtxBuild_UsesCtxwiringParity(t *testing.T) {
	testCfg, cfgCleanup := setupCtxBuildTest(t)
	defer cfgCleanup()
	// Injection is config-driven now: name the seeded skill on the installed
	// config or no loaded_skill message is emitted.
	testCfg.AlwaysLoadedSkills = []string{"improved-thinking"}

	// Seed the skills singleton with the persisted skill.
	skillsDir := t.TempDir()
	skillDir := filepath.Join(skillsDir, "improved-thinking")
	require.NoError(t, os.MkdirAll(skillDir, 0755))
	require.NoError(t, os.WriteFile(filepath.Join(skillDir, "SKILL.md"),
		[]byte("---\nname: improved-thinking\ndescription: persisted test skill\n---\n\nPERSISTED-CONTENT-MARKER\n"), 0644))
	skillsLoader := skills.GetLoader()
	prevSkillsDir := skillsLoader.SkillsDir
	skillsLoader.SkillsDir = skillsDir
	require.NoError(t, skillsLoader.Scan())
	defer func() {
		skillsLoader.SkillsDir = prevSkillsDir
		_ = skillsLoader.Scan()
	}()

	chatID := int64(777888999)
	bucketName := strconv.FormatInt(chatID, 10)
	repo := NewMockRepository()
	bucket, err := repo.GetCtxBucket(bucketName)
	require.NoError(t, err)
	require.NoError(t, bucket.Set(ctxbuild.KeyPinnedMemory, []byte("PINNED-MARKER")))
	require.NoError(t, bucket.Set(ctxbuild.KeyCompactedContext, []byte("COMPACTED-MARKER")))
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Username: "tester", Text: "HISTORY-MARKER"},
	}))

	// Reconstruct the pre-refactor inline option set: identical to what
	// ctxBuild wired before, with the persisted-skills map empty (the
	// shadowing bug made the loading loop dead code).
	agentMeta := agents.GetLoader().GetMeta()
	availableAgents := agents.FormatAgentsMetadata(agentMeta)
	skillMeta := skills.GetLoader().GetMeta()
	skillsList := skills.FormatSkillsMetadata(skillMeta)
	skillReminderMsg, err := skills.RenderSkillsReminder(skills.GetLoader().SkillsDir, skillsList)
	require.NoError(t, err)

	oldManager := ctxbuild.New(
		repo,
		ctxbuild.WithArchiveDir("./archive"),
		ctxbuild.WithSystemPromptPath(config.GetConfig().MainSystemPromptFilePath),
		ctxbuild.WithCharacterName(config.GetConfig().CharacterName),
		ctxbuild.WithRulesDir("./rules"),
		ctxbuild.WithAvailableAgents(availableAgents),
		ctxbuild.WithSkillsReminder(skillReminderMsg),
		ctxbuild.WithPersistedSkillsContent(map[string]string{}),
		ctxbuild.WithEnableMerkleCompaction(config.GetConfig().EnableMerkleCompaction),
	)

	// Build with the old wiring first: persisted skills are not a merkle
	// leaf, so the baseline envelope this seeds matches the ctxwiring static
	// context and ctxBuild below takes the Ready path.
	oldRes, err := oldManager.Build(context.Background(), chatID)
	require.NoError(t, err)
	require.Equal(t, ctxbuild.BuildStatusReady, oldRes.Status)

	mh := &MessageHandler{storage: repo}
	newMsgs, _, err := mh.ctxBuild(context.Background(), chatID, nil)
	require.NoError(t, err)
	require.NotEmpty(t, newMsgs)

	// Strip the one tolerated difference and require exact identity with the
	// pre-refactor output.
	const loadedSkillPrefix = "<loaded_skill name=\"improved-thinking\">"
	loadedSkillCount := 0
	stripped := make([]llms.MessageContent, 0, len(newMsgs))
	for _, mc := range newMsgs {
		if strings.HasPrefix(messageText(mc), loadedSkillPrefix) {
			loadedSkillCount++
			continue
		}
		stripped = append(stripped, mc)
	}
	assert.Equal(t, 1, loadedSkillCount,
		"ctxBuild must emit exactly one persisted loaded_skill message")
	require.Equal(t, len(oldRes.Messages), len(stripped),
		"message count must match pre-refactor output after stripping loaded_skill")
	for i := range stripped {
		assert.Equal(t, oldRes.Messages[i].Role, stripped[i].Role, "message %d role", i)
		assert.Equal(t, messageText(oldRes.Messages[i]), messageText(stripped[i]), "message %d text", i)
	}

	// Assembly order: system prompt -> skills reminder -> persisted loaded
	// skills -> pinned memory -> context summary -> live history (rules,
	// agents metadata, and the deferred-tool catalog are absent in this test
	// setup, so those sections are skipped).
	var flat strings.Builder
	for _, mc := range newMsgs {
		flat.WriteString(messageText(mc))
		flat.WriteString("\n---\n")
	}
	flatStr := flat.String()
	orderedMarkers := []string{
		"test system prompt",
		"<system-reminder>",
		"PERSISTED-CONTENT-MARKER",
		"PINNED-MARKER",
		"COMPACTED-MARKER",
		"HISTORY-MARKER",
	}
	prevIdx := -1
	for _, marker := range orderedMarkers {
		idx := strings.Index(flatStr, marker)
		require.GreaterOrEqual(t, idx, 0, "marker %q missing from output:\n%s", marker, flatStr)
		assert.Greater(t, idx, prevIdx, "marker %q out of order", marker)
		prevIdx = idx
	}
}

// --- category 4: context gauge tests ---

// TestCheckContextLength_GaugeSet_ObservationIncremented verifies that
// checkContextLength mirrors TotalTokens into the ContextLengthTokens gauge
// and increments ContextObservationsTotal. The metrics are recorded inside an
// IIFE-recover before the backend lookup, so the assertions hold regardless of
// whether a chat backend is registered.
func TestCheckContextLength_GaugeSet_ObservationIncremented(t *testing.T) {
	chatID := int64(2220001)
	chatIDStr := strconv.FormatInt(chatID, 10)

	beforeGauge := testutil.ToFloat64(metrics.ContextLengthTokens.WithLabelValues(chatIDStr))
	beforeObs := testutil.ToFloat64(metrics.ContextObservationsTotal.WithLabelValues(chatIDStr))

	mh := &MessageHandler{storage: NewMockRepository()}
	genInfo := map[string]any{"TotalTokens": int(5000)}
	_ = mh.checkContextLength(t.Context(), chatID, genInfo)

	afterGauge := testutil.ToFloat64(metrics.ContextLengthTokens.WithLabelValues(chatIDStr))
	afterObs := testutil.ToFloat64(metrics.ContextObservationsTotal.WithLabelValues(chatIDStr))

	assert.InDelta(t, 5000.0, afterGauge-beforeGauge, 1e-9,
		"gauge must reflect the TotalTokens value from GenerationInfo")
	assert.InDelta(t, 1.0, afterObs-beforeObs, 1e-9,
		"observation counter must increment exactly once")
}

// TestCheckContextLength_EmptyGenerationInfo_NoPanic verifies that an empty
// GenerationInfo (TotalTokens absent -> parsed as 0) still records the gauge
// (Set to 0) and increments the observation counter, without panicking.
func TestCheckContextLength_EmptyGenerationInfo_NoPanic(t *testing.T) {
	chatID := int64(2220002)
	chatIDStr := strconv.FormatInt(chatID, 10)

	// Pre-set the gauge to a sentinel value so we can prove the Set(0)
	// actually executed rather than observing a default zero.
	metrics.ContextLengthTokens.WithLabelValues(chatIDStr).Set(9999.0)
	beforeGauge := testutil.ToFloat64(metrics.ContextLengthTokens.WithLabelValues(chatIDStr))
	beforeObs := testutil.ToFloat64(metrics.ContextObservationsTotal.WithLabelValues(chatIDStr))

	mh := &MessageHandler{storage: NewMockRepository()}
	require.NotPanics(t, func() {
		_ = mh.checkContextLength(t.Context(), chatID, map[string]any{})
	})

	afterGauge := testutil.ToFloat64(metrics.ContextLengthTokens.WithLabelValues(chatIDStr))
	afterObs := testutil.ToFloat64(metrics.ContextObservationsTotal.WithLabelValues(chatIDStr))

	assert.InDelta(t, -9999.0, afterGauge-beforeGauge, 1e-9,
		"gauge must be reset to 0 when TotalTokens is absent")
	assert.InDelta(t, 1.0, afterObs-beforeObs, 1e-9,
		"observation counter must still increment for empty GenerationInfo")
}

// TestCheckContextLength_ThinkingContentNotLogged pins the "Generation info"
// debug dump: numeric token-counter keys are still logged, but the
// "ThinkingContent" key -- the only text-valued entry of GenerationInfo,
// holding the model's full reasoning text -- must never reach the logs.
// The shared logging singleton is re-cored with a zap observer for the
// duration of the test (no real LLM involved).
func TestCheckContextLength_ThinkingContentNotLogged(t *testing.T) {
	const sentinel = "SENTINEL-REASONING-TEXT-MUST-NOT-BE-LOGGED"

	obsCore, logs := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	orig := logger.SugaredLogger
	logger.SugaredLogger = zap.New(obsCore).Sugar()
	t.Cleanup(func() { logger.SugaredLogger = orig })

	chatID := int64(2220003)
	mh := &MessageHandler{storage: NewMockRepository()}
	genInfo := map[string]any{
		"TotalTokens":     int(5000),
		"ThinkingContent": sentinel,
	}
	_ = mh.checkContextLength(t.Context(), chatID, genInfo)

	entries := logs.FilterMessage("Generation info").All()
	require.NotEmpty(t, entries, "numeric GenerationInfo keys must still be logged")

	var keys []string
	for _, e := range entries {
		fields := e.ContextMap()
		if k, ok := fields["key"].(string); ok {
			keys = append(keys, k)
		}
		assert.NotEqual(t, sentinel, fields["value"],
			"model reasoning text must not appear in log output")
	}
	assert.NotContains(t, keys, "ThinkingContent",
		"the reasoning text key must be excluded from the Generation info dump")
	assert.Contains(t, keys, "TotalTokens",
		"numeric token-counter keys must still be logged")
}
