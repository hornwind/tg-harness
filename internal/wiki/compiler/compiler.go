package compiler

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/tmc/langchaingo/llms"
	toolstmc "github.com/tmc/langchaingo/tools"

	"github.com/hornwind/tg-harness/internal/ai/agents/aletheia"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

var indexHeader = `| Page | Summary | Updated |
|------|---------|---------|`

// requiredToolNames lists the MCP filesystem tools the compiler agent needs.
var requiredToolNames = []string{
	"mcp_rust-mcp-filesystem_read_file",
	"mcp_rust-mcp-filesystem_write_file",
	"mcp_rust-mcp-filesystem_edit_file",
	"mcp_rust-mcp-filesystem_list_directory",
	"mcp_rust-mcp-filesystem_create_directory",
	"mcp_rust-mcp-filesystem_get_file_info",
	"mcp_rust-mcp-filesystem_search_files",
}

// DefaultSubdirs holds the bootstrap list of wiki subdirectories.
// These are created by ensureWikiDir and form the priority prefix in DiscoverSubdirs.
var DefaultSubdirs = []string{"concepts", "personas", "memories", "connections"}

// DiscoverSubdirs returns the list of wiki subdirectories under wikiDir.
// It prepends DefaultSubdirs first (for priority ordering), then appends any
// additional discovered subdirs not already in the defaults, deduplicated.
// On any os.ReadDir error (not-exist, permission denied, I/O error): logs a
// warning and returns DefaultSubdirs.
func DiscoverSubdirs(wikiDir string) []string {
	entries, err := os.ReadDir(wikiDir)
	if err != nil {
		logging.GetLogger().
			WithError(err).
			WithString("wikiDir", wikiDir).
			Warn("DiscoverSubdirs: failed to read wiki directory, using defaults")
		return DefaultSubdirs
	}

	seen := make(map[string]bool, len(DefaultSubdirs))
	for _, d := range DefaultSubdirs {
		seen[d] = true
	}

	result := slices.Clone(DefaultSubdirs)

	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		if len(name) > 0 && (name[0] == '_' || name[0] == '.') {
			continue
		}
		if !seen[name] {
			seen[name] = true
			result = append(result, name)
		}
	}

	return result
}

// Compile is the main entry point for wiki compilation.
// It discovers new archive files, reads them, spawns a lightweight agent
// to extract knowledge and write wiki pages, then updates _meta.json.
func Compile(ctx context.Context, chatID int64) error {
	// Step 1: Resolve wiki directory path
	wikiDir := config.GetConfig().ChatWiki.WikiDir
	chatWikiDir := filepath.Join(wikiDir, fmt.Sprintf("%d", chatID))

	// Step 2: Ensure directory structure exists
	if err := ensureWikiDir(wikiDir, chatID); err != nil {
		return fmt.Errorf("wiki directory initialization failed: %w", err)
	}

	// Step 3: Read compilation state
	meta, err := ReadMeta(chatWikiDir)
	if err != nil {
		return fmt.Errorf("failed to read wiki metadata: %w", err)
	}

	// Step 4: Find new archive files
	newFiles, err := findNewArchives(chatID, meta)
	if err != nil {
		return fmt.Errorf("failed to find archive files: %w", err)
	}

	// Step 5: Early return if no new files
	if len(newFiles) == 0 {
		return nil
	}

	// Step 6: Limit to maxFilesPerRun
	maxFiles := config.GetConfig().ChatWiki.MaxFilesPerRun
	files := limitFiles(newFiles, maxFiles)

	// Step 7: Read archive contents
	var allMessages []models.Message
	var submittedFiles []string
	archiveDir := filepath.Join(".", "archive", fmt.Sprintf("context_%d", chatID))
	for _, file := range files {
		msgs, err := readArchiveFile(filepath.Join(archiveDir, file))
		if err != nil {
			logging.GetLogger().WithError(err).WithString("file", file).Warn("Failed to read archive file, skipping")
			continue
		}
		submittedFiles = append(submittedFiles, file)
		allMessages = append(allMessages, msgs...)
	}

	if len(allMessages) == 0 {
		logging.GetLogger().WithString("chatID", fmt.Sprintf("%d", chatID)).Warn("No readable messages in archive files")
		return nil
	}

	// Step 8: Snapshot wiki pages before agent run
	beforePages, _ := listWikiPages(chatWikiDir)

	// Step 9: Resolve LLM backend
	llm, err := resolveLLM()
	if err != nil {
		return fmt.Errorf("wiki compilation failed: %w", err)
	}

	// Step 10: Get MCP filesystem tools
	fsTools, err := getMCPFilesystemTools()
	if err != nil {
		return fmt.Errorf("wiki compilation failed: %w", err)
	}

	// Step 11: Estimate token budget and reduce files if needed
	contextWindow := config.GetConfig().ChatWiki.ContextWindow
	logging.GetLogger().WithInt("context_window", contextWindow).Debug("Using context window for token budget")
	reducedFiles := reduceFilesToFit(submittedFiles, archiveDir, chatID, chatWikiDir, contextWindow)
	// Re-read messages if files were reduced
	if len(reducedFiles) < len(submittedFiles) {
		allMessages = nil
		for _, file := range reducedFiles {
			msgs, err := readArchiveFile(filepath.Join(archiveDir, file))
			if err != nil {
				continue
			}
			allMessages = append(allMessages, msgs...)
		}
		submittedFiles = reducedFiles
	}

	// Step 12: Build prompts
	userPrompt := buildUserPrompt(allMessages, submittedFiles, chatWikiDir)

	// Step 13: Spawn agent
	result, err := spawnCompilerAgent(ctx, llm, fsTools, chatID, compilerSystemPrompt, userPrompt)
	if err != nil {
		logging.GetLogger().WithError(err).WithString("chatID", fmt.Sprintf("%d", chatID)).Error("Wiki compilation agent failed")
		return fmt.Errorf("wiki compilation agent failed: %w", err)
	}
	if result != nil && len(result.Choices) > 0 {
		logging.GetLogger().WithString("chatID", fmt.Sprintf("%d", chatID)).Debug("Wiki compilation agent completed")
	}

	// Step 14: Verify writes
	afterPages, _ := listWikiPages(chatWikiDir)
	newPages := detectNewPages(beforePages, afterPages)

	// Step 15: Write _meta.json only if the agent actually wrote new pages.
	// If zero pages were written, do NOT update _meta.json so files are retried next run.
	if len(newPages) > 0 {
		AddCompiled(meta, submittedFiles)
		if err := WriteMeta(chatWikiDir, meta); err != nil {
			logging.GetLogger().WithError(err).Warn("Failed to write wiki metadata after compilation")
		}
	} else {
		logging.GetLogger().
			WithString("chatID", fmt.Sprintf("%d", chatID)).
			WithInt("submitted_files", len(submittedFiles)).
			Warn("Wiki compilation: agent completed but wrote no pages, skipping _meta.json update so files are retried next run")
	}

	return nil
}

// resolveLLM gets the configured backend LLM from the backend registry.
func resolveLLM() (llms.Model, error) {
	backendName := config.GetConfig().ChatWiki.BackendName
	backend, err := core.GetBackendRegistry().GetBackend(backendName)
	if err != nil {
		return nil, fmt.Errorf("wiki compiler requires '%s' backend: %w", backendName, err)
	}
	llm := backend.GetLLM()
	if llm == nil {
		return nil, fmt.Errorf("wiki compiler: '%s' backend returned nil LLM", backendName)
	}
	return llm, nil
}

// getMCPFilesystemTools looks up the required MCP filesystem tools from the global registry.
// Returns an error listing missing tools if any are unavailable.
func getMCPFilesystemTools() ([]tools.LangChainTool, error) {
	registry := tools.GetLangChainToolRegistry()

	var found []tools.LangChainTool
	var missing []string

	for _, name := range requiredToolNames {
		tool, err := registry.GetTool(name)
		if err != nil {
			missing = append(missing, name)
			continue
		}
		found = append(found, tool)
	}

	if len(missing) > 0 {
		return nil, fmt.Errorf(
			"wiki compiler: %d/%d MCP filesystem tools unavailable (missing: %s). "+
				"Ensure MCP servers are configured and connected",
			len(missing), len(requiredToolNames), strings.Join(missing, ", "),
		)
	}

	return found, nil
}

// buildUserPrompt constructs the user prompt from archive messages and current wiki state.
func buildUserPrompt(archiveMessages []models.Message, files []string, wikiDir string) string {
	var b strings.Builder

	b.WriteString("## New conversation archives to compile\n\n")

	for _, file := range files {
		fmt.Fprintf(&b, "### File: %s\n\n", file)
	}

	fmt.Fprintf(&b, "## Conversation content\n\n")
	for _, msg := range archiveMessages {
		role := msg.Role
		if role == "" {
			role = "unknown"
		}
		fmt.Fprintf(&b, "**%s**: ", role)
		if msg.Text != "" {
			b.WriteString(msg.Text)
		}
		// if msg.Instructions != "" {
		// 	fmt.Fprintf(&b, "\n[Instructions: %s]", msg.Instructions)
		// }
		b.WriteString("\n\n")
	}

	// Include current wiki index if it exists
	indexPath := filepath.Join(wikiDir, "index.md")
	if data, err := os.ReadFile(indexPath); err == nil {
		b.WriteString("## Current wiki index\n\n")
		b.WriteString(string(data))
		b.WriteString("\n\n")
	}

	b.WriteString("Extract knowledge from these conversations. Update existing pages or create new ones. Update index.md with any changes.")

	return b.String()
}

// langChainToolAsTMC wraps a tools.LangChainTool to satisfy toolstmc.Tool.
// tools.LangChainTool has Name/Description/Call plus extras; this wrapper
// narrows the interface for the ToolExecutorAdapter.
type langChainToolAsTMC struct {
	tools.LangChainTool
}

// spawnCompilerAgent follows the Aletheia 7-step pattern to create and run a lightweight agent.
func spawnCompilerAgent(
	ctx context.Context,
	llm llms.Model,
	compilerTools []tools.LangChainTool,
	chatID int64,
	systemPrompt string,
	userPrompt string,
) (*llms.ContentResponse, error) {
	// Step 2: Wrap tools.LangChainTool -> toolstmc.Tool for the adapter
	adaptedTools := make([]toolstmc.Tool, len(compilerTools))
	for i, t := range compilerTools {
		adaptedTools[i] = langChainToolAsTMC{LangChainTool: t}
	}
	executor := aletheia.NewToolExecutorAdapter(adaptedTools)

	// Step 3: Create lightweight agent with logger adapter
	logger := logging.GetLogger()
	agent := lightweight.New(llm, executor,
		lightweight.WithLogger(aletheia.NewLoggerAdapter(logger)),
	)

	// Step 4: Build history with system prompt + user prompt
	history := lightweight.BuildHistory(systemPrompt, userPrompt, nil)

	// Step 5: Convert tools to LLM tools (tools.LangChainTool has GetOpenAISchema)
	llmTools := make([]llms.Tool, len(compilerTools))
	for i, t := range compilerTools {
		llmTools[i] = t.GetOpenAISchema()
	}

	// Step 6: Build LLM options
	llmOpts := []llms.CallOption{
		llms.WithThinkingBudget(16384),
		llms.WithTools(llmTools),
		llms.WithReturnThinking(true),
	}

	// Step 7: Submit via agentpool
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		return nil, fmt.Errorf("agent pool not initialized")
	}

	task := &agentpool.AgentTask{
		ID:         fmt.Sprintf("wiki-compile-%d-%d", chatID, time.Now().Unix()),
		Agent:      agent,
		History:    &history,
		LLMOptions: llmOpts,
	}

	poolResult, err := pool.SubmitSync(ctx, task)
	if err != nil {
		return nil, fmt.Errorf("pool submission failed: %w", err)
	}
	if poolResult.Error != nil {
		return nil, fmt.Errorf("agent execution failed: %w", poolResult.Error)
	}

	return poolResult.Response, nil
}

// ensureWikiDir creates the wiki directory structure for a chat.
// Idempotent: no error if the directory already exists.
func ensureWikiDir(wikiDir string, chatID int64) error {
	chatDir := filepath.Join(wikiDir, fmt.Sprintf("%d", chatID))

	// Check if already initialized
	indexFile := filepath.Join(chatDir, "index.md")
	if _, err := os.Stat(indexFile); err == nil {
		return nil
	}

	subdirs := DefaultSubdirs
	for _, dir := range subdirs {
		if err := os.MkdirAll(filepath.Join(chatDir, dir), 0755); err != nil {
			return fmt.Errorf("failed to create wiki subdirectory %q: %w", dir, err)
		}
	}

	if err := os.WriteFile(indexFile, []byte(indexHeader), 0644); err != nil {
		return fmt.Errorf("failed to create wiki index: %w", err)
	}

	return nil
}

// findNewArchives lists .jsonl files in the archive directory that haven't been compiled yet.
// Returns files sorted alphabetically (oldest first, since filenames contain timestamps).
func findNewArchives(chatID int64, meta *Meta) ([]string, error) {
	archiveDir := filepath.Join(".", "archive", fmt.Sprintf("context_%d", chatID))

	entries, err := os.ReadDir(archiveDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("failed to read archive directory %q: %w", archiveDir, err)
	}

	var newFiles []string
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".jsonl") {
			continue
		}
		if !IsCompiled(meta, entry.Name()) {
			newFiles = append(newFiles, entry.Name())
		}
	}

	slices.Sort(newFiles)
	return newFiles, nil
}

// limitFiles returns at most max files from the input slice.
// Logs a warning if files are deferred.
func limitFiles(files []string, max int) []string {
	if len(files) <= max {
		return files
	}
	logging.GetLogger().
		WithInt("selected", max).
		WithInt("deferred", len(files)-max).
		Info("Limiting archive files per run")
	return files[:max]
}

// readArchiveFile reads a JSONL file and parses each line into a models.Message.
// Malformed lines are skipped with a warning. Returns all successfully parsed messages.
func readArchiveFile(path string) ([]models.Message, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read archive file %q: %w", path, err)
	}

	var messages []models.Message
	lineNum := 0
	for line := range strings.SplitSeq(string(data), "\n") {
		lineNum++
		if line == "" {
			continue
		}
		var msg models.Message
		if err := json.Unmarshal([]byte(line), &msg); err != nil {
			logging.GetLogger().
				WithError(err).
				WithString("file", path).
				WithInt("line", lineNum).
				Warn("Skipping malformed JSONL line")
			continue
		}
		messages = append(messages, msg)
	}

	return messages, nil
}

// estimateTokens estimates token count using char-count heuristic.
// Counts Text + Instructions fields only, divides by 4.
func estimateTokens(messages []models.Message, existingPageSizes []int64) int {
	var chars int
	for _, msg := range messages {
		chars += len(msg.Text)
		chars += len(msg.Instructions)
	}
	for _, size := range existingPageSizes {
		chars += int(size)
	}
	return chars / 4
}

// reduceFilesToFit removes newest files until estimated tokens fit within 80% of contextWindow.
func reduceFilesToFit(files []string, archiveDir string, chatID int64, wikiDir string, contextWindow int) []string {
	budget := int(float64(contextWindow) * 0.75)

	var messages []models.Message
	var sizes []int64

	for _, file := range files {
		msgs, err := readArchiveFile(filepath.Join(archiveDir, file))
		if err != nil {
			continue
		}
		messages = append(messages, msgs...)
	}

	chatWikiDir := filepath.Join(wikiDir, fmt.Sprintf("%d", chatID))
	pages, _ := listWikiPages(chatWikiDir)
	for path := range pages {
		fullPath := filepath.Join(chatWikiDir, path)
		if info, err := os.Stat(fullPath); err == nil {
			sizes = append(sizes, info.Size())
		}
	}

	estimated := estimateTokens(messages, sizes)
	if estimated <= budget {
		return files
	}

	// Remove newest files (from end) until under budget
	result := slices.Clone(files)
	for len(result) > 0 {
		result = result[:len(result)-1]
		messages = nil
		for _, file := range result {
			msgs, err := readArchiveFile(filepath.Join(archiveDir, file))
			if err != nil {
				continue
			}
			messages = append(messages, msgs...)
		}
		if estimateTokens(messages, sizes) <= budget {
			break
		}
	}

	logging.GetLogger().
		WithInt("original", len(files)).
		WithInt("adjusted", len(result)).
		Info("Reduced archive files to fit context window")

	return result
}

// listWikiPages returns a set of all .md files in the wiki directory and its subdirectories.
func listWikiPages(wikiDir string) (map[string]bool, error) {
	pages := make(map[string]bool)
	subdirs := DiscoverSubdirs(wikiDir)

	for _, subdir := range subdirs {
		dir := filepath.Join(wikiDir, subdir)
		entries, err := os.ReadDir(dir)
		if err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return nil, fmt.Errorf("failed to list wiki directory %q: %w", dir, err)
		}
		for _, entry := range entries {
			if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".md") {
				pages[filepath.Join(subdir, entry.Name())] = true
			}
		}
	}

	// Also check root level for index.md
	if entries, err := os.ReadDir(wikiDir); err == nil {
		for _, entry := range entries {
			if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".md") {
				pages[entry.Name()] = true
			}
		}
	}

	return pages, nil
}

// detectNewPages returns pages present in after but not in before.
func detectNewPages(before, after map[string]bool) []string {
	var added []string
	for page := range after {
		if !before[page] {
			added = append(added, page)
		}
	}
	slices.Sort(added)
	return added
}
