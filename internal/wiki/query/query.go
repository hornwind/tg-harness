// Package query implements the wiki_query LangChainTool for LLM-assisted knowledge retrieval.
// It reads the wiki index and all referenced pages, then makes a single direct LLM call
// to synthesize an answer. No agent loop or tool loop is involved.
package query

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/tmc/langchaingo/llms"
)

const maxQuestionLen = 1000

var (
	wikilinkRe = regexp.MustCompile(`\[\[([^\]]+)\]\]`)
	log        = logging.GetLogger()
)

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
	return `Search the wiki knowledge base to answer questions using compiled knowledge.
Returns a synthesized answer with citations to relevant wiki pages.
Input should be a natural language question (max 1000 characters).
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
			Name:        "wiki_query",
			Description: "Search the wiki knowledge base to answer questions using compiled knowledge. Returns a synthesized answer with citations to relevant wiki pages. Input should be a natural language question (max 1000 characters).",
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
// then makes a single direct LLM call to synthesize an answer.
func (q *Query) Call(ctx context.Context, input string) (string, error) {
	// 1. Resolve chatID from context
	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		return "", fmt.Errorf(
			"wiki_query failed: could not determine chat ID from request context. " +
				"This tool requires a chat-specific request.",
		)
	}

	// 2. Extract question from JSON input, fallback to raw input
	question := extractQuestion(input)

	// 3. Truncate if exceeds limit
	if len(question) > maxQuestionLen {
		question = "Note: question was truncated.\n\n" + question[:maxQuestionLen]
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
		fullPath := filepath.Join(chatWikiDir, pagePath+".md")
		content, err := os.ReadFile(fullPath)
		if err != nil {
			log.WithError(err).WithString("page", pagePath).Warn("Failed to read wiki page, skipping")
			continue
		}
		pagesContent.WriteString(fmt.Sprintf("### %s\n\n%s\n\n---\n\n", pagePath, string(content)))
	}

	if pagesContent.Len() == 0 {
		return "Wiki pages could not be read. The wiki index references pages that are missing from disk.", nil
	}

	// 9. Resolve LLM backend ("agent" backend for query synthesis)
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeAgent)
	if err != nil {
		return "", fmt.Errorf(
			"wiki_query failed: AI backend unavailable. The 'agent' backend is not registered. Try again later.",
		)
	}

	llm := backend.GetLLM()

	// 10. Build messages for direct LLM call
	systemPrompt := `Answer the question using only the provided wiki pages. Include [[wikilinks]] to cited pages in your answer. If the wiki pages do not contain relevant information, say so.`
	userMessage := fmt.Sprintf("## Question\n\n%s\n\n## Wiki Pages\n\n%s", question, pagesContent.String())

	messages := []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{Text: systemPrompt}},
		},
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: []llms.ContentPart{llms.TextContent{Text: userMessage}},
		},
	}

	// 11. Direct LLM call -- no tools, no agent loop
	resp, err := llm.GenerateContent(ctx, messages)
	if err != nil {
		return "", fmt.Errorf(
			"wiki_query failed: could not generate answer from the LLM. Try again later.",
		)
	}

	// 12. Extract response text
	if len(resp.Choices) == 0 || resp.Choices[0].Content == "" {
		return "Could not generate an answer from the wiki pages.", nil
	}

	return resp.Choices[0].Content, nil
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
