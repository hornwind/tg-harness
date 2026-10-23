// Package contextcompaction provides a stateless tool for triggering conversation context compaction.
// This tool calls the ContextCompactor to clear accumulated messages from conversations.
package contextcompaction

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

var (
	log = logging.GetLogger()

	// ToolName is the name of the context compaction tool.
	toolName        = "context_compaction"
	toolDescription = `
**Purpose:**
Compresses the oldest 90% of the current context into a compact summary while keeping the most recent 10% verbatim. This reduces token load and prevents perplexity.

**Required parameter:**
- memoryBlock (string, Markdown): A block for your internal thoughts, ongoing plans, and explicitly memorized facts. DO NOT write conversation summaries here!

**What EXACTLY to include in memoryBlock:**
1. **Your Own Thoughts:** Strategic considerations, step-by-step reasoning, or active plans that you need to retain across context compactions.
2. **Explicit User Requests & Facts:** Things the user explicitly asked you to remember (e.g., "call me Alex", "always use Python 3", specific project constraints).
3. ONLY the most critical facts that must survive multiple context compaction runs.

**What NOT to include:**
- DO NOT summarize the conversation history. The conversation is summarized automatically during compaction.
- DO NOT duplicate information already present in the system prompt or automatically generated summaries.

**When to call (proactively):**
- Context is getting long.
- Many parallel threads or dense technical details
- Lots of entities or ambiguity
- Topic shifts
- You form a complex plan or chain of thought that must not be forgotten.
- The user provides you with an explicit fact to remember permanently.
- Your active plan changed.

**Key points to remember:**
- New context = automatically compressed old parts + your memoryBlock + unchanged recent 10%.
- You will see the new compacted context with the next user message turn.
- memoryBlock is overwritten entirely on each call. To retain information from a previous memoryBlock, you must include it explicitly in the new one.
`
)

// context_compaction result vocabulary for metrics.ToolCallsTotal. The
// universal error value comes from metrics. The compactor returns nil for
// empty history by design, so nothing-to-compact and a real compaction
// share the single success value.
const (
	resultCompacted metrics.ToolResult = "compacted"
)

// contextCompactionTool implements a tool for triggering conversation context compaction.
// It uses dependency injection to break the import cycle with msghandler.
type contextCompactionTool struct {
	compactor ContextCompactor
}

// NewContextCompactionTool creates a new context compaction tool instance with dependency injection.
func NewContextCompactionTool(compactor ContextCompactor) *contextCompactionTool {
	return &contextCompactionTool{
		compactor: compactor,
	}
}

// Name returns the tool name for LangChain integration.
func (t *contextCompactionTool) Name() string {
	return toolName
}

// Description returns the tool description for AI understanding.
func (t *contextCompactionTool) Description() string {
	return toolDescription
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
// https://community.openai.com/t/on-the-function-calling-what-about-if-i-have-no-parameter-to-call/516876/4
func (t *contextCompactionTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"memoryBlock": map[string]any{
						"type":        "string",
						"description": "A block for your explicitly memorized facts. DO NOT write conversation summaries here! (string, Markdown). To retain information from a previous memoryBlock, you must include it explicitly in the new one.",
					},
				},
				"required": []string{"memoryBlock"},
			},
			Strict: true,
		},
	}
}

// ValidateParameters validates the parameters for this tool.
func (t *contextCompactionTool) ValidateParameters(params map[string]any) error {
	// All parameters are optional, so validation is minimal
	// If "memoryBlock" is present, it must be a string
	if memory, ok := params["memoryBlock"]; ok {
		if _, ok := memory.(string); !ok {
			return fmt.Errorf("memoryBlock must be a string")
		}
	}
	return nil
}

// Call executes the tool with input string and returns result.
// This is the LangChain tool interface method that parses JSON input.
func (t *contextCompactionTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	// 1. Unmarshal JSON input
	var params map[string]any
	if input != "" && input != "{}" {
		if err := json.Unmarshal([]byte(input), &params); err != nil {
			return "", fmt.Errorf("failed to parse input: %w", err)
		}
	}

	// 2. Validate parameters
	if err := t.ValidateParameters(params); err != nil {
		return "", fmt.Errorf("%w: %v", ErrInvalidParameters, err)
	}

	// Extract memoryBlock safely - use empty string if not provided
	memblock := ""
	if mb, ok := params["memoryBlock"].(string); ok {
		memblock = mb
	}

	// 3. Execute core logic
	// Check for context cancellation
	if ctx.Err() != nil {
		log.WithString("tool", t.Name()).
			WithError(ctx.Err()).
			Warn("context canceled before execution")
		return "", &ToolExecutionError{
			ToolName: t.Name(),
			Err:      ctx.Err(),
		}
	}

	// Extract chatID from context using requeststate package
	chatID, exists := requeststate.GetChatIDFromContext(ctx)
	if !exists {
		log.WithString("tool", t.Name()).
			Error("chat ID not found in context")
		return "", &ToolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("chat ID not found in context"),
		}
	}

	// Validate that compactor is initialized
	if t.compactor == nil {
		log.WithString("tool", t.Name()).
			Error("compactor not initialized")
		return "", &ToolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("compactor not initialized"),
		}
	}

	// Call compaction via injected ContextCompactor interface
	err := t.compactor.CompactContextWithPinnedMemory(ctx, chatID, memblock)
	if err != nil {
		log.WithString("tool", t.Name()).
			WithInt64("chatID", chatID).
			WithError(err).
			Error("context compaction failed")
		return "", &ToolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("context compaction failed: %w", err),
		}
	}

	log.WithString("tool", t.Name()).
		WithInt64("chatID", chatID).
		WithString("memory", memblock).
		Info("context compaction executed successfully")

	// 4. Marshal result to JSON
	// result := map[string]interface{}{
	// 	"success": true,
	// 	"chatID":  chatID,
	// 	"message": fmt.Sprintf("Context compacted successfully for chat %d", chatID),
	// }
	// resultJSON, err := json.Marshal(result)
	// if err != nil {
	// 	return "", fmt.Errorf("failed to marshal result: %w", err)
	// }

	callResult = resultCompacted
	return "You will see compacted context with the next user message turn.", nil
}

// HasRequestScopedState indicates whether this tool maintains request-scoped state.
func (t *contextCompactionTool) HasRequestScopedState() bool {
	// This tool has request-scoped state (chatID from context)
	return true
}
