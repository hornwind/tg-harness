// Package query implements the wiki_query LangChainTool for LLM-assisted knowledge retrieval.
// It reads the wiki index and all referenced pages, then uses a lightweight agent with
// filtered tools to synthesize an answer.
package query

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const maxQuestionLen = 1000

var (
	wikilinkRe = regexp.MustCompile(`\[\[([^\]]+)\]\]`)
	log        = logging.GetLogger()

	providerMu sync.RWMutex
	provider   toolProvider
)

// SetToolProvider injects the tool provider from the tools package at init time.
// This breaks the import cycle: the tools package (which imports query) calls this
// with its ToolExecutor during tool registration.
func SetToolProvider(p toolProvider) {
	providerMu.Lock()
	defer providerMu.Unlock()
	provider = p
}

func getProvider() toolProvider {
	providerMu.RLock()
	defer providerMu.RUnlock()
	return provider
}

// Query implements the LangChainTool interface for wiki knowledge retrieval.
type Query struct{}

// NewQuery creates a new Query tool instance.
func NewQuery() *Query {
	return &Query{}
}

// Name returns the tool name.
func (q *Query) Name() string { return "wiki_query" }

// Description returns the tool description for AI understanding.
func (q *Query) Description() string {
	return `Your main access to this chat's long-term memory, stored as compiled wiki knowledge.
Use it to recall saved facts about people you talk with: names and identities, preferences, interests, and relevant personal context.
Also recall saved conversations, your shared experiences, prior topics, and decisions.
Query whenever remembered context would help your reply, even without an explicit request to search.
Ask a natural language question (max 1000 characters); include a known name or handle and topic or time clues when useful.
Returns a synthesized answer with citations to relevant wiki pages; covers compiled knowledge, not a complete chat transcript.
`
}

// HasRequestScopedState returns false -- this tool is stateless.
func (q *Query) HasRequestScopedState() bool { return false }

// ValidateParameters accepts all parameters. The tool extracts the question from JSON input in Call.
func (q *Query) ValidateParameters(_ map[string]any) error { return nil }

// GetOpenAISchema returns the OpenAI function calling schema.
func (q *Query) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        q.Name(),
			Description: q.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"question": map[string]any{
						"type":        "string",
						"description": "The natural language question to answer using wiki knowledge.",
					},
				},
				"required": []string{"question"},
			},
		},
	}
}

// Call executes the wiki query tool. It reads the wiki index and pages for the chat,
// then uses a lightweight agent with filtered tools to synthesize an answer.
func (q *Query) Call(ctx context.Context, input string) (string, error) {
	// 1. Resolve chatID from context
	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		return "", fmt.Errorf(
			"wiki_query failed: could not determine chat ID from request context. This tool requires a chat-specific request",
		)
	}

	// 2. Extract question from JSON input, fallback to raw input
	question := extractQuestion(input)

	// 3. Truncate if exceeds limit
	if len(question) > maxQuestionLen {
		question = fmt.Sprintf("Note: question was truncated.\n\n%s", question[:maxQuestionLen])
	}

	// 4. Build wiki directory path
	wikiDir := config.GetConfig().ChatWiki.WikiDir
	chatWikiDir := filepath.Join(wikiDir, fmt.Sprintf("%d", chatID))

	// 5. Check directory exists
	if _, err := os.Stat(chatWikiDir); os.IsNotExist(err) {
		return "No wiki available for this chat.", nil
	}

	// 6. Read index.md
	indexPath := filepath.Join(chatWikiDir, "index.md")
	indexBytes, err := os.ReadFile(indexPath)
	if err != nil {
		//nolint:nilerr // an unreadable index is surfaced to the user as a missing wiki, matching the Stat branch above
		return "No wiki available for this chat.", nil
	}

	indexContent := string(indexBytes)

	// 7. Check if index has any page rows
	if !hasPageRows(indexContent) {
		return "Wiki is empty -- no pages compiled yet.", nil
	}

	// 8. Parse page paths and read all referenced pages
	pagePaths := parseIndexPaths(indexContent)
	var pagesContent strings.Builder
	for _, pagePath := range pagePaths {
		if strings.Contains(pagePath, "..") {
			continue
		}
		fullPath := filepath.Join(chatWikiDir, fmt.Sprintf("%s.md", pagePath))
		content, err := os.ReadFile(fullPath)
		if err != nil {
			log.WithError(err).WithString("page", pagePath).Warn("Failed to read wiki page, skipping")
			continue
		}
		fmt.Fprintf(&pagesContent, "### %s\n\n%s\n\n---\n\n", pagePath, string(content))
	}

	if pagesContent.Len() == 0 {
		return "Wiki pages could not be read. The wiki index references pages that are missing from disk.", nil
	}

	// 9. Resolve LLM backend
	llm, mode, capacity, err := resolveLLM()
	if err != nil {
		return "", fmt.Errorf(
			"wiki_query failed: AI backend unavailable. %s. Try again later",
			err.Error(),
		)
	}

	// 10. Get tool provider
	p := getProvider()
	if p == nil {
		return "", fmt.Errorf(
			"wiki_query failed: tool provider not initialized. Ensure the tool registry is set up before running queries",
		)
	}

	// 11. Build prompts and spawn query agent
	userPrompt := fmt.Sprintf("## Question\n\n%s\n\n## Wiki Pages\n\n%s", question, pagesContent.String())
	result, err := spawnQueryAgent(ctx, llm, mode, capacity, p, chatID, querySystemPrompt, userPrompt)
	if err != nil {
		return "", fmt.Errorf(
			"wiki_query failed: could not generate answer from the LLM. %s. Try again later",
			err.Error(),
		)
	}

	// 12. Extract response text
	if result == nil || len(result.Choices) == 0 || result.Choices[0].Content == "" {
		log.Warn("wiki_query: agent returned empty response")
		return "Could not generate an answer from the wiki pages.", nil
	}

	return result.Choices[0].Content, nil
}

// extractQuestion parses the input string. If it's valid JSON with a "question" field,
// that value is used. Otherwise the raw input is returned as-is.
func extractQuestion(input string) string {
	var parsed map[string]any
	if err := json.Unmarshal([]byte(input), &parsed); err == nil {
		if q, ok := parsed["question"].(string); ok {
			return q
		}
	}
	return input
}

// hasPageRows checks if the index markdown contains table data rows beyond the header.
// It looks for lines starting with "|" that contain wikilinks "[[...]]".
func hasPageRows(indexContent string) bool {
	for line := range strings.SplitSeq(indexContent, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		// Skip header row, separator row
		if strings.HasPrefix(trimmed, "| Page") || strings.HasPrefix(trimmed, "|--") || strings.HasPrefix(trimmed, "|  ") {
			continue
		}
		if strings.HasPrefix(trimmed, "|") && strings.Contains(trimmed, "[[") {
			return true
		}
	}
	return false
}

// parseIndexPaths extracts deduplicated page paths from wikilinks in the index content.
// Given "[[concepts/my-topic]]", it returns "concepts/my-topic".
func parseIndexPaths(indexContent string) []string {
	matches := wikilinkRe.FindAllStringSubmatch(indexContent, -1)
	seen := make(map[string]bool)
	paths := make([]string, 0, len(matches))
	for _, m := range matches {
		path := m[1]
		if !seen[path] {
			seen[path] = true
			paths = append(paths, path)
		}
	}
	return paths
}

// resolveLLM gets the configured backend LLM, its thinking mode, and its
// context capacity from the backend registry. The single purpose lookup per
// query happens here; the option site consumes the delivered values only.
func resolveLLM() (llms.Model, llms.ThinkingMode, int64, error) {
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeAgent)
	if err != nil {
		return nil, "", 0, fmt.Errorf("wiki query requires 'agent' backend: %w", err)
	}
	llm := backend.GetLLM()
	if llm == nil {
		return nil, "", 0, fmt.Errorf("wiki query: 'agent' backend returned nil LLM")
	}
	return llm, backend.GetThinkingMode(), int64(backend.GetContextLength()), nil
}

// toolProvider mirrors toolprovider.Provider (see internal/wiki/toolprovider/toolprovider.go
// for the canonical definition). Kept local to avoid import cycle:
// toolprovider -> tools -> query (so query cannot import toolprovider).
type toolProvider interface {
	GetFilteredToolSchemas(excludeTools ...string) []llms.Tool
	lightweight.ToolExecutor
}

// queryExcludedTools mirrors toolprovider.DefaultExcludedTools; kept local
// (not imported) because the tools package imports query.
var queryExcludedTools = []string{
	"send_message",
	"send_sticker",
	"delegate_task",
	"agent",
	"orchestrator_status",
	"orchestrator_stop",
	"aletheia_solve",
	// Image generation is main/fork-only; wiki agents must not start billed
	// provider work.
	"image_generation",
	// Graph memory tools are main-conversation-only; wiki agents never see
	// their schemas and their scope guard would reject any call anyway.
	"add_memory",
	"search_nodes",
	"search_memory_facts",
	"get_episodes",
	"delete_entity_edge",
	"get_episode_entities",
	"delete_episode",
	"add_triplet",
	"delete_entity_node",
	"mcp_rust-mcp-filesystem_search_files",
	"mcp_rust-mcp-filesystem_zip_files",
	"mcp_shell_execute_command",
	"mcp_shell_list_allowed_commands",
	"mcp_shell_list_recent_commands",
	"mcp_lightpanda_goto",
	"mcp_lightpanda_navigate",
	"mcp_lightpanda_markdown",
	"mcp_lightpanda_links",
	"mcp_lightpanda_evaluate",
	"mcp_lightpanda_eval",
	"mcp_lightpanda_semantic_tree",
	"mcp_lightpanda_nodeDetails",
	"mcp_lightpanda_interactiveElements",
	"mcp_lightpanda_structuredData",
	"mcp_lightpanda_detectForms",
	"mcp_lightpanda_click",
	"mcp_lightpanda_fill",
	"mcp_lightpanda_scroll",
	"mcp_lightpanda_waitForSelector",
	"mcp_lightpanda_hover",
	"mcp_lightpanda_press",
	"mcp_lightpanda_selectOption",
	"mcp_lightpanda_setChecked",
	"mcp_lightpanda_findElement",
	"TaskCreate",
	"TaskGet",
	"TaskList",
	"TaskUpdate",
	// The deferred-tool discovery pair: wiki agents have no deferred-tool
	// surface, so the pair never appears in wiki tool declarations.
	"search_tools",
	"call_tool",
}

// spawnQueryAgent creates and runs a lightweight agent for wiki query answering.
// It follows the same pattern as the compiler's spawnCompilerAgent.
func spawnQueryAgent(
	ctx context.Context,
	llm llms.Model,
	mode llms.ThinkingMode,
	capacity int64,
	prov toolProvider,
	chatID int64,
	systemPrompt string,
	userPrompt string,
) (*llms.ContentResponse, error) {
	// Excluded tools list mirrors toolprovider.DefaultExcludedTools.
	// Kept local because query cannot import toolprovider (import cycle: tools -> query).
	filteredTools := prov.GetFilteredToolSchemas(queryExcludedTools...)

	// Create lightweight agent
	logger := logging.GetLogger()
	agent := lightweight.New(llm, prov,
		lightweight.WithLogger(logger),
		// The query's own resolved backend capacity, so the query agent
		// reports its own utilization.
		lightweight.WithContextCapacity(capacity),
	)

	// Build history
	history := lightweight.BuildHistory(systemPrompt, userPrompt, nil)

	// Build LLM options
	llmOpts := []llms.CallOption{
		llms.WithThinkingBudget(16384),
		llms.WithTools(filteredTools),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(mode),
	}

	// Submit via agentpool
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		return nil, fmt.Errorf("wiki query agent: agent pool not initialized. Ensure the agent pool is configured before running queries")
	}

	task := &agentpool.AgentTask{
		ID:         fmt.Sprintf("wiki-query-%d-%d", chatID, time.Now().Unix()),
		Agent:      agent,
		History:    &history,
		LLMOptions: llmOpts,
	}

	// Generate request ID for tool state isolation
	requestID := requeststate.GenerateRequestID(chatID)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)
	// Wiki agent runs are their own execution surface: every dispatch inside
	// the child sees the wiki scope, overwriting whatever scope the caller
	// carried, so surface-excluded tools cannot be reached from here.
	ctx = requeststate.WithToolScope(ctx, requeststate.ScopeWiki)

	poolResult, err := pool.SubmitSync(ctx, task)
	if err != nil {
		return nil, fmt.Errorf("wiki query agent: pool submission failed: %w", err)
	}
	if poolResult.Error != nil {
		return nil, fmt.Errorf("wiki query agent: execution failed: %w", poolResult.Error)
	}

	return poolResult.Response, nil
}
