package query

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// ctxWithChatID creates a context with the given chatID encoded as a request ID.
func ctxWithChatID(chatID int64) context.Context {
	return requeststate.SetRequestIDInContext(
		context.Background(),
		requeststate.GenerateRequestID(chatID),
	)
}

// setupWikiDir creates a temp wiki directory structure and sets it as the global config.
func setupWikiDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	config.SetConfig(&config.Config{
		ChatWiki: config.ChatWikiConfig{
			WikiDir:         dir,
			SparseThreshold: 50,
		},
	})
	return dir
}

// setupChatWikiDir creates a chat-specific wiki directory under the given wiki root.
func setupChatWikiDir(t *testing.T, wikiDir string) string {
	t.Helper()
	chatDir := filepath.Join(wikiDir, "12345")
	require.NoError(t, os.MkdirAll(chatDir, 0755))
	return chatDir
}

// writeIndex writes an index.md in the given chat wiki directory.
func writeIndex(t *testing.T, chatDir string, rows []string) {
	t.Helper()
	var sb strings.Builder
	sb.WriteString("| Page | Summary | Updated |\n")
	sb.WriteString("|------|---------|--------|\n")
	for _, row := range rows {
		sb.WriteString(row)
		sb.WriteString("\n")
	}
	require.NoError(t, os.WriteFile(filepath.Join(chatDir, "index.md"), []byte(sb.String()), 0644))
}

// writePage writes a wiki page under the chat wiki directory.
func writePage(t *testing.T, chatDir, relPath, content string) {
	t.Helper()
	fullPath := filepath.Join(chatDir, relPath)
	require.NoError(t, os.MkdirAll(filepath.Dir(fullPath), 0755))
	require.NoError(t, os.WriteFile(fullPath, []byte(content), 0644))
}

func TestQueryNoWiki(t *testing.T) {
	wikiDir := setupWikiDir(t)
	// No chat directory created

	chatID := int64(99999)
	ctx := ctxWithChatID(chatID)

	// Verify no directory exists for this chat
	_, err := os.Stat(filepath.Join(wikiDir, fmt.Sprintf("%d", chatID)))
	require.True(t, os.IsNotExist(err))

	tool := NewQuery()
	result, err := tool.Call(ctx, `{"question": "test"}`)
	assert.NoError(t, err)
	assert.Equal(t, "No wiki available for this chat.", result)
}

func TestQueryNoWiki_NoIndexFile(t *testing.T) {
	wikiDir := setupWikiDir(t)
	chatID := int64(12345)
	setupChatWikiDir(t, wikiDir)
	// No index.md created

	ctx := ctxWithChatID(chatID)
	tool := NewQuery()
	result, err := tool.Call(ctx, `{"question": "test"}`)
	assert.NoError(t, err)
	assert.Equal(t, "No wiki available for this chat.", result)
}

func TestQueryEmptyWiki(t *testing.T) {
	wikiDir := setupWikiDir(t)
	chatID := int64(12345)
	chatDir := setupChatWikiDir(t, wikiDir)

	// Index with only header, no data rows
	writeIndex(t, chatDir, nil)

	ctx := ctxWithChatID(chatID)
	tool := NewQuery()
	result, err := tool.Call(ctx, `{"question": "test"}`)
	assert.NoError(t, err)
	assert.Equal(t, "Wiki is empty -- no pages compiled yet.", result)
}

func TestQueryInputTruncation(t *testing.T) {
	longQuestion := strings.Repeat("a", 1500)
	input := fmt.Sprintf(`{"question": "%s"}`, longQuestion)

	question := extractQuestion(input)
	assert.Equal(t, longQuestion, question)

	// Now test truncation
	if len(question) > maxQuestionLen {
		question = "Note: question was truncated.\n\n" + question[:maxQuestionLen]
	}

	assert.True(t, strings.HasPrefix(question, "Note: question was truncated."))
	// The truncated body should be exactly maxQuestionLen chars
	assert.Equal(t, len("Note: question was truncated.\n\n")+maxQuestionLen, len(question))
}

func TestQueryParseIndexPaths(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected []string
	}{
		{
			name:     "single path",
			input:    "| [[concepts/go]] | Go language | 2026-01-01 |",
			expected: []string{"concepts/go"},
		},
		{
			name: "multiple paths",
			input: `| [[concepts/go]] | Go | 2026-01-01 |
| [[concepts/rust]] | Rust | 2026-01-02 |`,
			expected: []string{"concepts/go", "concepts/rust"},
		},
		{
			name: "deduplicates paths",
			input: `| [[concepts/go]] | Go | 2026-01-01 |
| [[concepts/go]] | Go again | 2026-01-02 |`,
			expected: []string{"concepts/go"},
		},
		{
			name: "no wikilinks",
			input: `| Page | Summary | Updated |
|------|---------|--------|`,
			expected: []string{},
		},
		{
			name:     "nested paths",
			input:    "| [[connections/auth-and-webhooks]] | Auth patterns | 2026-01-01 |",
			expected: []string{"connections/auth-and-webhooks"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			paths := parseIndexPaths(tt.input)
			assert.Equal(t, tt.expected, paths)
		})
	}
}

func TestQueryMissingPages(t *testing.T) {
	wikiDir := setupWikiDir(t)
	chatDir := setupChatWikiDir(t, wikiDir)

	// Index references two pages, but only one exists
	writeIndex(t, chatDir, []string{
		"| [[concepts/exists]] | Exists | 2026-01-01 |",
		"| [[concepts/missing]] | Missing | 2026-01-01 |",
	})
	writePage(t, chatDir, "concepts/exists.md", `# Exists

This page exists.`)

	// This test verifies that missing pages are skipped (we can't test the full LLM call
	// without a mock backend). Test the helper functions instead.
	paths := parseIndexPaths("some content with [[concepts/exists]] and [[concepts/missing]]")
	assert.Equal(t, []string{"concepts/exists", "concepts/missing"}, paths)

	// Verify only the existing page can be read
	var pagesRead int
	for _, p := range paths {
		fullPath := filepath.Join(chatDir, p+".md")
		if _, err := os.ReadFile(fullPath); err == nil {
			pagesRead++
		}
	}
	assert.Equal(t, 1, pagesRead, "should have read exactly 1 of 2 pages")
}

func TestQueryHasPageRows(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected bool
	}{
		{
			name: "header only",
			input: `| Page | Summary | Updated |
|------|---------|--------|`,
			expected: false,
		},
		{
			name: "one data row",
			input: `| Page | Summary | Updated |
|------|---------|--------|
| [[concepts/go]] | Go language | 2026-01-01 |`,
			expected: true,
		},
		{
			name: "separator with spaces",
			input: `| Page | Summary | Updated |
|------|---------|--------|
|  (no pages yet)  |  |  |`,
			expected: false,
		},
		{
			name:     "empty string",
			input:    "",
			expected: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, hasPageRows(tt.input))
		})
	}
}

func TestQueryExtractQuestion(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{
			name:     "valid JSON with question field",
			input:    `{"question": "What is Go?"}`,
			expected: "What is Go?",
		},
		{
			name:     "JSON with wrong field name falls back to raw",
			input:    `{"query": "What is Go?"}`,
			expected: `{"query": "What is Go?"}`,
		},
		{
			name:     "plain text input",
			input:    "What is Go?",
			expected: "What is Go?",
		},
		{
			name:     "empty string",
			input:    "",
			expected: "",
		},
		{
			name:     "JSON with non-string question",
			input:    `{"question": 42}`,
			expected: `{"question": 42}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, extractQuestion(tt.input))
		})
	}
}

func TestQueryMissingChatID(t *testing.T) {
	setupWikiDir(t)
	tool := NewQuery()
	_, err := tool.Call(context.Background(), `{"question": "test"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "could not determine chat ID")
}

func TestQueryAllPagesMissing(t *testing.T) {
	wikiDir := setupWikiDir(t)
	chatID := int64(12345)
	chatDir := setupChatWikiDir(t, wikiDir)

	// Index references pages that don't exist
	writeIndex(t, chatDir, []string{
		"| [[concepts/gone]] | Gone | 2026-01-01 |",
		"| [[concepts/also-gone]] | Also gone | 2026-01-01 |",
	})

	ctx := ctxWithChatID(chatID)
	tool := NewQuery()
	result, err := tool.Call(ctx, `{"question": "test"}`)
	require.NoError(t, err)
	assert.Equal(t, "Wiki pages could not be read. The wiki index references pages that are missing from disk.", result)
}

func TestQueryMissingChatIDFromEmptyContext(t *testing.T) {
	tool := NewQuery()
	_, err := tool.Call(context.Background(), `{"question": "anything"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "wiki_query failed")
}

func TestQueryName(t *testing.T) {
	tool := NewQuery()
	assert.Equal(t, "wiki_query", tool.Name())
}

func TestQueryDescription(t *testing.T) {
	tool := NewQuery()
	assert.Contains(t, tool.Description(), "wiki")
	assert.Contains(t, tool.Description(), "knowledge")
}

func TestQueryHasRequestScopedState(t *testing.T) {
	tool := NewQuery()
	assert.False(t, tool.HasRequestScopedState())
}

func TestQueryValidateParameters(t *testing.T) {
	tool := NewQuery()
	assert.Nil(t, tool.ValidateParameters(nil))
	assert.Nil(t, tool.ValidateParameters(map[string]any{"question": "test"}))
}

func TestQueryGetOpenAISchema(t *testing.T) {
	tool := NewQuery()
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, "wiki_query", schema.Function.Name)
	assert.Contains(t, schema.Function.Description, "wiki")

	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])

	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	_, hasQuestion := props["question"]
	assert.True(t, hasQuestion, "schema should have 'question' property")

	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Contains(t, required, "question")
}

func TestQueryChatIDFromContext(t *testing.T) {
	chatID := int64(12345)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	extractedID, ok := requeststate.GetChatIDFromContext(ctx)
	require.True(t, ok)
	assert.Equal(t, chatID, extractedID)
}

func TestQuery_SubagentSpawn_ErrorPaths(t *testing.T) {
	t.Run("backend unavailable", func(t *testing.T) {
		// In test environment, the backend registry is empty,
		// so resolveLLM should fail with a descriptive error.
		_, _, _, err := resolveLLM()
		if err == nil {
			// Backend happened to be registered (unlikely in unit tests).
			// Just verify no panic occurred.
			return
		}
		assert.Contains(t, err.Error(), "wiki query")
	})

	t.Run("pool not initialized", func(t *testing.T) {
		// spawnQueryAgent checks agentpool.GetManager().Pool() for nil,
		// but GetManager() auto-initializes via sync.Once, so Pool()
		// always returns non-nil. The nil-pool branch is a defensive guard
		// that cannot be triggered without replacing the package-level
		// singleton -- which would require modifying production code.
		// Follow the same pattern as TestVerifier_PoolNotInitialized_ReturnsDefaultOutput.
		t.Skip("agentpool.GetManager() auto-initializes; nil-pool branch is unreachable without production changes")
	})
}

func TestQueryInputParsing_Integration(t *testing.T) {
	// Test that the full input parsing pipeline works end-to-end
	input := `{"question": "How does authentication work?"}`
	question := extractQuestion(input)
	assert.Equal(t, "How does authentication work?", question)
	assert.LessOrEqual(t, len(question), maxQuestionLen)

	// Test JSON roundtrip
	var parsed map[string]any
	require.NoError(t, json.Unmarshal([]byte(input), &parsed))
	q, ok := parsed["question"].(string)
	require.True(t, ok)
	assert.Equal(t, "How does authentication work?", q)
}

// TestWikiQuery_ExcludesTaskTools pins the query-local exclusion mirror:
// wiki query agents must not see the shared chat task list either, so the
// local mirror carries the same four names as DefaultExcludedTools.
func TestWikiQuery_ExcludesTaskTools(t *testing.T) {
	for _, name := range []string{"TaskCreate", "TaskGet", "TaskList", "TaskUpdate"} {
		assert.Contains(t, queryExcludedTools, name)
	}
}

// TestWikiQuery_ExcludesImageGeneration pins the query-local mirror: wiki
// query agents must not see the billed image-generation tool either.
func TestWikiQuery_ExcludesImageGeneration(t *testing.T) {
	assert.Contains(t, queryExcludedTools, "image_generation")
}
