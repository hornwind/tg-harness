package msghandler

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestPrepareSystemPromptMsg_WithAgents tests that the system prompt includes
// the available_agents block when agents metadata is provided (FR-10).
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
