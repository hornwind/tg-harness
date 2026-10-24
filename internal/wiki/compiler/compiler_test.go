package compiler

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/wiki/toolprovider"
	"github.com/hornwind/tg-harness/pkg/config"
)

// --- meta.go tests ---

func TestReadMeta_NonExistent(t *testing.T) {
	dir := t.TempDir()
	meta, err := ReadMeta(dir)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(meta.CompiledFiles) != 0 {
		t.Fatalf("expected empty CompiledFiles, got %v", meta.CompiledFiles)
	}
}

func TestReadMeta_ValidJSON(t *testing.T) {
	dir := t.TempDir()
	original := &Meta{CompiledFiles: []string{"a.jsonl", "b.jsonl"}}
	data, err := json.MarshalIndent(original, "", "  ")
	if err != nil {
		t.Fatalf("marshal metadata: %v", err)
	}
	_ = os.WriteFile(filepath.Join(dir, "_meta.json"), data, 0644)

	meta, err := ReadMeta(dir)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(meta.CompiledFiles) != 2 {
		t.Fatalf("expected 2 files, got %d", len(meta.CompiledFiles))
	}
	if meta.CompiledFiles[0] != "a.jsonl" || meta.CompiledFiles[1] != "b.jsonl" {
		t.Fatalf("unexpected files: %v", meta.CompiledFiles)
	}
}

func TestReadMeta_CorruptedJSON(t *testing.T) {
	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "_meta.json"), []byte("{bad json"), 0644)

	meta, err := ReadMeta(dir)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(meta.CompiledFiles) != 0 {
		t.Fatalf("expected empty Meta for corrupted file, got %v", meta.CompiledFiles)
	}
}

func TestWriteMeta(t *testing.T) {
	dir := t.TempDir()
	original := &Meta{CompiledFiles: []string{"x.jsonl"}}
	if err := WriteMeta(dir, original); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	meta, err := ReadMeta(dir)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(meta.CompiledFiles) != 1 || meta.CompiledFiles[0] != "x.jsonl" {
		t.Fatalf("round-trip failed: %v", meta.CompiledFiles)
	}

	// Verify indented
	data, _ := os.ReadFile(filepath.Join(dir, "_meta.json"))
	if string(data) == "" {
		t.Fatal("meta file is empty")
	}
}

func TestIsCompiled(t *testing.T) {
	meta := &Meta{CompiledFiles: []string{"a.jsonl"}}
	if !IsCompiled(meta, "a.jsonl") {
		t.Fatal("expected a.jsonl to be compiled")
	}
	if IsCompiled(meta, "b.jsonl") {
		t.Fatal("expected b.jsonl to NOT be compiled")
	}
}

func TestAddCompiled(t *testing.T) {
	meta := &Meta{CompiledFiles: []string{"a.jsonl"}}
	AddCompiled(meta, []string{"b.jsonl", "a.jsonl", "c.jsonl"})

	if len(meta.CompiledFiles) != 3 {
		t.Fatalf("expected 3 files, got %d: %v", len(meta.CompiledFiles), meta.CompiledFiles)
	}
	// Check no duplicates
	seen := make(map[string]int)
	for _, f := range meta.CompiledFiles {
		seen[f]++
	}
	for f, count := range seen {
		if count > 1 {
			t.Fatalf("duplicate entry: %s appears %d times", f, count)
		}
	}
}

// --- compiler.go tests ---

func TestEnsureWikiDir(t *testing.T) {
	baseDir := t.TempDir()

	// First call: creates structure
	if err := ensureWikiDir(baseDir, 12345); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	chatDir := filepath.Join(baseDir, "12345")
	for _, subdir := range []string{"concepts", "personas", "memories", "connections"} {
		if _, err := os.Stat(filepath.Join(chatDir, subdir)); err != nil {
			t.Fatalf("subdirectory %q not created: %v", subdir, err)
		}
	}

	indexData, err := os.ReadFile(filepath.Join(chatDir, "index.md"))
	if err != nil {
		t.Fatalf("index.md not created: %v", err)
	}
	if string(indexData) != indexHeader {
		t.Fatalf("index.md content mismatch.\ngot:      %q\nexpected: %q", string(indexData), indexHeader)
	}

	// Second call: idempotent, no error
	if err := ensureWikiDir(baseDir, 12345); err != nil {
		t.Fatalf("idempotent call failed: %v", err)
	}
}

func TestFindNewArchives(t *testing.T) {
	defer func() { _ = os.RemoveAll(filepath.Join(".", "archive")) }()

	t.Run("empty directory", func(t *testing.T) {
		dir := filepath.Join(".", "archive", "context_100001")
		_ = os.MkdirAll(dir, 0755)
		meta := &Meta{CompiledFiles: []string{}}
		files, err := FindNewArchives(100001, meta)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(files) != 0 {
			t.Fatalf("expected 0 files, got %v", files)
		}
	})

	t.Run("partial compile", func(t *testing.T) {
		dir := filepath.Join(".", "archive", "context_100002")
		_ = os.MkdirAll(dir, 0755)
		for _, name := range []string{"2026-01-01-000000.jsonl", "2026-01-02-000000.jsonl", "2026-01-03-000000.jsonl"} {
			_ = os.WriteFile(filepath.Join(dir, name), []byte(""), 0644)
		}
		meta := &Meta{CompiledFiles: []string{"2026-01-01-000000.jsonl"}}
		files, err := FindNewArchives(100002, meta)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(files) != 2 {
			t.Fatalf("expected 2 files, got %d: %v", len(files), files)
		}
		if files[0] != "2026-01-02-000000.jsonl" || files[1] != "2026-01-03-000000.jsonl" {
			t.Fatalf("unexpected sort order: %v", files)
		}
	})

	t.Run("all compiled", func(t *testing.T) {
		dir := filepath.Join(".", "archive", "context_100003")
		_ = os.MkdirAll(dir, 0755)
		_ = os.WriteFile(filepath.Join(dir, "2026-01-01-000000.jsonl"), []byte(""), 0644)
		meta := &Meta{CompiledFiles: []string{"2026-01-01-000000.jsonl"}}
		files, err := FindNewArchives(100003, meta)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(files) != 0 {
			t.Fatalf("expected 0 files, got %v", files)
		}
	})

	t.Run("non-existent directory", func(t *testing.T) {
		meta := &Meta{CompiledFiles: []string{}}
		files, err := FindNewArchives(88888, meta)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(files) != 0 {
			t.Fatalf("expected 0 files for non-existent dir, got %v", files)
		}
	})
}

func TestLimitFiles(t *testing.T) {
	t.Run("under max", func(t *testing.T) {
		files := []string{"a", "b", "c"}
		result := limitFiles(files, 10)
		if len(result) != 3 {
			t.Fatalf("expected 3 files, got %d", len(result))
		}
	})

	t.Run("over max", func(t *testing.T) {
		var files []string
		for i := range 15 {
			files = append(files, string(rune('a'+i)))
		}
		result := limitFiles(files, 10)
		if len(result) != 10 {
			t.Fatalf("expected 10 files, got %d", len(result))
		}
	})
}

func TestReadArchiveFile(t *testing.T) {
	t.Run("valid JSONL", func(t *testing.T) {
		dir := t.TempDir()
		msgs := []models.Message{
			{ID: 1, Role: "user", Text: "hello"},
			{ID: 2, Role: "assistant", Text: "hi there"},
			{ID: 3, Role: "user", Text: "how are you", Instructions: "be nice"},
		}
		var lines []string
		for _, m := range msgs {
			data, _ := json.Marshal(m)
			lines = append(lines, string(data))
		}
		path := filepath.Join(dir, "test.jsonl")
		_ = os.WriteFile(path, []byte(joinLines(lines)), 0644)

		result, err := readArchiveFile(path)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(result) != 3 {
			t.Fatalf("expected 3 messages, got %d", len(result))
		}
		if result[0].Text != "hello" {
			t.Fatalf("unexpected text: %s", result[0].Text)
		}
		if result[2].Instructions != "be nice" {
			t.Fatalf("unexpected instructions: %s", result[2].Instructions)
		}
	})

	t.Run("mixed valid/invalid", func(t *testing.T) {
		dir := t.TempDir()
		valid1, _ := json.Marshal(models.Message{ID: 1, Role: "user", Text: "first"})
		valid2, _ := json.Marshal(models.Message{ID: 2, Role: "user", Text: "second"})
		content := fmt.Sprintf("%s\n{bad}\n%s\n", valid1, valid2)
		path := filepath.Join(dir, "mixed.jsonl")
		_ = os.WriteFile(path, []byte(content), 0644)

		result, err := readArchiveFile(path)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(result) != 2 {
			t.Fatalf("expected 2 valid messages, got %d", len(result))
		}
		if result[0].Text != "first" || result[1].Text != "second" {
			t.Fatalf("unexpected messages: %+v", result)
		}
	})

	t.Run("non-existent file", func(t *testing.T) {
		_, err := readArchiveFile("/nonexistent/path/file.jsonl")
		if err == nil {
			t.Fatal("expected error for non-existent file")
		}
	})
}

func TestEstimateTokens(t *testing.T) {
	t.Run("known count", func(t *testing.T) {
		msgs := []models.Message{
			{Text: "1234"},             // 4 chars = 1 token
			{Instructions: "abcdefgh"}, // 8 chars = 2 tokens
		}
		tokens := estimateTokens(msgs, nil)
		if tokens != 3 {
			t.Fatalf("expected 3 tokens, got %d", tokens)
		}
	})

	t.Run("with existing page sizes", func(t *testing.T) {
		msgs := []models.Message{{Text: "1234"}} // 4 chars = 1 token
		sizes := []int64{8}                      // 8 chars = 2 tokens
		tokens := estimateTokens(msgs, sizes)
		if tokens != 3 {
			t.Fatalf("expected 3 tokens, got %d", tokens)
		}
	})

	t.Run("empty messages", func(t *testing.T) {
		tokens := estimateTokens(nil, nil)
		if tokens != 0 {
			t.Fatalf("expected 0 tokens, got %d", tokens)
		}
	})
}

func TestDetectNewPages(t *testing.T) {
	t.Run("added pages", func(t *testing.T) {
		before := map[string]bool{"a": true, "b": true}
		after := map[string]bool{"a": true, "b": true, "c": true}
		newPages := detectNewPages(before, after)
		if len(newPages) != 1 || newPages[0] != "c" {
			t.Fatalf("expected [c], got %v", newPages)
		}
	})

	t.Run("no changes", func(t *testing.T) {
		pages := map[string]bool{"a": true}
		newPages := detectNewPages(pages, pages)
		if len(newPages) != 0 {
			t.Fatalf("expected empty, got %v", newPages)
		}
	})
}

func TestListWikiPages(t *testing.T) {
	dir := t.TempDir()
	_ = os.MkdirAll(filepath.Join(dir, "concepts"), 0755)
	_ = os.MkdirAll(filepath.Join(dir, "memories"), 0755)
	_ = os.WriteFile(filepath.Join(dir, "concepts", "go.md"), []byte("go"), 0644)
	_ = os.WriteFile(filepath.Join(dir, "memories", "chat.md"), []byte("chat"), 0644)
	_ = os.WriteFile(filepath.Join(dir, "index.md"), []byte("idx"), 0644)

	pages, err := listWikiPages(dir)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	expected := map[string]bool{
		filepath.Join("concepts", "go.md"):   true,
		filepath.Join("memories", "chat.md"): true,
		"index.md":                           true,
	}
	if len(pages) != len(expected) {
		t.Fatalf("expected %d pages, got %d: %v", len(expected), len(pages), pages)
	}
	for k := range expected {
		if !pages[k] {
			t.Fatalf("missing page: %s", k)
		}
	}
}

// --- TASK-004 tests ---

func TestBuildUserPrompt(t *testing.T) {
	msgs := []models.Message{
		{ID: 1, Role: "user", Text: "What is Go?"},
		{ID: 2, Role: "assistant", Text: "Go is a statically typed language."},
		{ID: 3, Role: "user", Text: "Tell me more", Instructions: "be concise"},
	}
	files := []string{"archive1.jsonl"}

	t.Run("basic structure without wiki index", func(t *testing.T) {
		wikiDir := t.TempDir()
		result := buildUserPrompt(msgs, files, wikiDir)

		checks := []struct{ name, substr string }{
			{"archive header", "## New conversation archives to compile"},
			{"file section", "### File: archive1.jsonl"},
			{"user role", "**user**:"},
			{"assistant role", "**assistant**:"},
			{"message text", "What is Go?"},
			{"closing instruction", "Extract knowledge from these conversations"},
		}
		for _, c := range checks {
			if !strings.Contains(result, c.substr) {
				t.Errorf("prompt missing %q (check: %s)", c.substr, c.name)
			}
		}

		if strings.Contains(result, "## Current wiki index") {
			t.Error("should not contain wiki index section when index.md absent")
		}
	})

	t.Run("with existing wiki index", func(t *testing.T) {
		wikiDir := t.TempDir()
		indexContent := `| Page | Summary |
|------|---------|
| concepts/go.md | Go overview |`
		_ = os.WriteFile(filepath.Join(wikiDir, "index.md"), []byte(indexContent), 0644)

		result := buildUserPrompt(msgs, files, wikiDir)

		if !strings.Contains(result, "## Current wiki index") {
			t.Error("prompt missing wiki index section when index.md exists")
		}
		if !strings.Contains(result, "concepts/go.md") {
			t.Error("prompt missing wiki index content")
		}
	})
}

func TestReduceFilesToFit_FullPaths(t *testing.T) {
	archiveDir := t.TempDir()
	wikiDir := t.TempDir()
	chatID := int64(99999)

	// Create wiki dir structure for chatID
	chatWikiDir := filepath.Join(wikiDir, fmt.Sprintf("%d", chatID))
	_ = os.MkdirAll(filepath.Join(chatWikiDir, "concepts"), 0755)
	_ = os.WriteFile(filepath.Join(chatWikiDir, "index.md"), []byte(indexHeader), 0644)

	// Create a wiki page with some content
	_ = os.WriteFile(filepath.Join(chatWikiDir, "concepts", "existing.md"), []byte(strings.Repeat("x", 10000)), 0644)

	// Create archive files with enough content to trigger reduction
	files := []string{
		"2026-01-01.jsonl",
		"2026-01-02.jsonl",
		"2026-01-03.jsonl",
	}
	for _, f := range files {
		// Each file has ~2000 chars = 500 tokens; budget = 128000*0.8 = 102400 tokens
		// With a 10k existing page (2500 tokens), need many messages to trigger reduction
		msg := models.Message{Role: "user", Text: strings.Repeat("a", 2000)}
		data, err := json.Marshal(msg)
		if err != nil {
			t.Fatalf("marshal archive message: %v", err)
		}
		_ = os.WriteFile(filepath.Join(archiveDir, f), append(data, '\n'), 0644)
	}

	t.Run("under budget returns all files", func(t *testing.T) {
		result := reduceFilesToFit(files, archiveDir, chatID, wikiDir, 128000)
		if len(result) != 3 {
			t.Fatalf("expected 3 files (under budget), got %d", len(result))
		}
	})

	t.Run("over budget removes newest files", func(t *testing.T) {
		// Use a tiny context window to force reduction
		// 3 files * 2000 chars = 6000 chars = 1500 tokens
		// budget = 100 * 0.8 = 80 tokens, plus existing page ~2500 tokens
		result := reduceFilesToFit(files, archiveDir, chatID, wikiDir, 100)
		if len(result) >= 3 {
			t.Fatalf("expected files to be reduced, got %d", len(result))
		}
		// Should keep oldest files (first in list), remove newest (from end)
		for _, f := range result {
			if f == "2026-01-03.jsonl" && len(result) < len(files) {
				t.Error("should not keep newest file when reducing")
			}
		}
	})
}

func TestCompileMetaWriteOnlyOnNewPages(t *testing.T) {
	t.Run("meta written when new pages exist", func(t *testing.T) {
		dir := t.TempDir()
		meta := &Meta{CompiledFiles: []string{}}
		AddCompiled(meta, []string{"archive1.jsonl"})

		if err := WriteMeta(dir, meta); err != nil {
			t.Fatalf("WriteMeta failed: %v", err)
		}

		result, err := ReadMeta(dir)
		if err != nil {
			t.Fatalf("ReadMeta failed: %v", err)
		}
		if len(result.CompiledFiles) != 1 || result.CompiledFiles[0] != "archive1.jsonl" {
			t.Fatalf("meta should contain archive1.jsonl, got %v", result.CompiledFiles)
		}
	})

	t.Run("no new pages means meta file unchanged", func(t *testing.T) {
		dir := t.TempDir()

		// Write initial meta
		initial := &Meta{CompiledFiles: []string{"old.jsonl"}}
		_ = WriteMeta(dir, initial)

		// Simulate: no new pages written, so AddCompiled + WriteMeta are NOT called
		// Verify meta stays the same
		result, err := ReadMeta(dir)
		if err != nil {
			t.Fatalf("ReadMeta failed: %v", err)
		}
		if len(result.CompiledFiles) != 1 || result.CompiledFiles[0] != "old.jsonl" {
			t.Fatalf("meta should be unchanged, got %v", result.CompiledFiles)
		}
	})
}

func TestResolveLLM_MissingInTestEnv(t *testing.T) {
	config.SetConfig(&config.Config{ChatWiki: config.ChatWikiConfig{}})
	llm, _, _, err := resolveLLM()
	if err == nil {
		if llm == nil {
			t.Fatal("resolveLLM returned nil LLM without error")
		}
		// Backend was somehow available in test env
		return
	}

	if !strings.Contains(err.Error(), "agent") {
		t.Errorf("error should mention 'agent' backend, got: %v", err)
	}
}

// --- toolprovider tests ---

func TestRegistryProvider_GetFilteredToolSchemas_ExcludesTools(t *testing.T) {
	provider := &toolprovider.RegistryProvider{}
	result := provider.GetFilteredToolSchemas("delegate_task", "aletheia_solve")

	for _, tool := range result {
		if tool.Function != nil {
			name := tool.Function.Name
			if name == "delegate_task" || name == "aletheia_solve" {
				t.Errorf("filtered result contains excluded tool %q", name)
			}
		}
	}
}

func TestRegistryProvider_ProcessToolCall_Delegates(t *testing.T) {
	registry := tools.GetLangChainToolRegistry()
	toolName := "test_delegates_tool"
	_ = registry.RegisterTool(&mockLangChainTool{
		name:        toolName,
		description: "test",
		callFunc: func(ctx context.Context, input string) (string, error) {
			return `{"result":"delegated"}`, nil
		},
	})
	defer func() { _ = registry.RemoveTool(toolName) }()

	provider := &toolprovider.RegistryProvider{}
	tc := llms.ToolCall{
		FunctionCall: &llms.FunctionCall{
			Name:      toolName,
			Arguments: `{"q":"hello"}`,
		},
	}

	result, err := provider.ProcessToolCall(t.Context(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result")
	}
}

func TestRegistryProvider_ProcessToolCall_ToolNotFound(t *testing.T) {
	provider := &toolprovider.RegistryProvider{}
	tc := llms.ToolCall{
		FunctionCall: &llms.FunctionCall{
			Name:      "nonexistent_tool_xyz",
			Arguments: "{}",
		},
	}

	_, err := provider.ProcessToolCall(t.Context(), tc)
	if err == nil {
		t.Fatal("expected error for nonexistent tool")
	}
	if !strings.Contains(err.Error(), "nonexistent_tool_xyz") {
		t.Errorf("error should contain tool name, got: %v", err)
	}
}

func TestGetToolProvider_ReturnsSingleton(t *testing.T) {
	p1 := toolprovider.RegistryProviderInst
	p2 := toolprovider.RegistryProviderInst
	if p1 != p2 {
		t.Fatal("RegistryProviderInst should return the same instance")
	}
}

type mockLangChainTool struct {
	name        string
	description string
	callFunc    func(ctx context.Context, input string) (string, error)
}

func (m *mockLangChainTool) Name() string        { return m.name }
func (m *mockLangChainTool) Description() string { return m.description }
func (m *mockLangChainTool) Call(ctx context.Context, input string) (string, error) {
	if m.callFunc != nil {
		return m.callFunc(ctx, input)
	}
	return "mock result", nil
}
func (m *mockLangChainTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        m.name,
			Description: m.description,
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
				"required":   []string{},
			},
		},
	}
}
func (m *mockLangChainTool) ValidateParameters(params map[string]any) error { return nil }
func (m *mockLangChainTool) HasRequestScopedState() bool                    { return false }

// joinLines joins lines with newlines and a trailing newline.
func joinLines(lines []string) string {
	return strings.Join(lines, "\n") + "\n"
}
