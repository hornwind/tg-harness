package websearch

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// WebSearchTool implements the LangChainTool interface for web search.
// It uses a Searcher (DDGClient) to perform searches via DuckDuckGo.
type WebSearchTool struct {
	client Searcher
	log    *logging.Logger
}

// NewWebSearchTool creates a new web search tool with the default DDGClient.
func NewWebSearchTool() *WebSearchTool {
	return &WebSearchTool{
		client: NewDDGClient(),
		log:    logging.GetLogger().WithString("component", "websearch"),
	}
}

// websearch result vocabulary for metrics.ToolCallsTotal. The universal
// error value comes from metrics; the two success values distinguish a
// query that returned results from one that returned none.
const (
	resultResults   metrics.ToolResult = "results"
	resultNoResults metrics.ToolResult = "no_results"
)

// Name returns the tool name for LangChain integration.
func (t *WebSearchTool) Name() string {
	return "websearch"
}

// Description returns the tool description for AI understanding.
func (t *WebSearchTool) Description() string {
	return "Search the web using DuckDuckGo. Returns a list of search results with titles, descriptions, and URLs. Use this tool when you need to look up current information, facts, or any content that may not be in your training data."
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *WebSearchTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query": map[string]interface{}{
						"type":        "string",
						"description": "The search query text",
					},
					"max_results": map[string]interface{}{
						"type":        "integer",
						"description": "Maximum number of results to return (default: 5, max: 20)",
						"minimum":     1,
						"maximum":     20,
					},
				},
				"required": []string{"query"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the tool.
func (t *WebSearchTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}

	queryVal, exists := params["query"]
	if !exists {
		return fmt.Errorf("missing required parameter: query")
	}
	query, ok := queryVal.(string)
	if !ok {
		return fmt.Errorf("query parameter must be a string")
	}
	if query == "" {
		return fmt.Errorf("query parameter cannot be empty")
	}

	if mrVal, exists := params["max_results"]; exists {
		switch v := mrVal.(type) {
		case int:
			// ok
		case float64:
			if v != float64(int(v)) {
				return fmt.Errorf("max_results must be an integer, got float")
			}
		default:
			return fmt.Errorf("max_results parameter must be a number")
		}
	}

	return nil
}

// Call executes the web search tool with the given JSON input.
// It parses the input, validates parameters, executes the search,
// and returns formatted results.
func (t *WebSearchTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf("failed to parse input: %w", err)
	}

	if err := t.ValidateParameters(params); err != nil {
		return "", fmt.Errorf("invalid parameters: %w", err)
	}

	query, ok := params["query"].(string)
	if !ok {
		return "", fmt.Errorf("query parameter must be a string")
	}

	maxResults := defaultMaxResults
	if mrVal, exists := params["max_results"]; exists {
		switch v := mrVal.(type) {
		case int:
			maxResults = v
		case float64:
			maxResults = int(v)
		}
	}
	maxResults = max(1, min(maxResults, maxAllowedResults))

	results, err := t.client.Search(ctx, query, maxResults)
	if err != nil {
		t.log.WithString("query", query).WithError(err).Warn("web search failed")
		return "", err
	}

	if len(results) == 0 {
		callResult = resultNoResults
		return fmt.Sprintf("No results found for query: %s", query), nil
	}

	var sb strings.Builder
	for _, r := range results {
		sb.WriteString(fmt.Sprintf("Title: %s\nDescription: %s\nURL: %s\n\n", r.Title, r.Description, r.URL))
	}

	t.log.WithString("query", query).
		WithInt("results", len(results)).
		Info("web search completed")

	callResult = resultResults
	return sb.String(), nil
}

// HasRequestScopedState indicates whether this tool maintains request-scoped state.
func (t *WebSearchTool) HasRequestScopedState() bool {
	return false
}
