package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/tmc/langchaingo/llms"
)

// parallelToolSubstrings lists substrings that mark a tool call as safe for
// parallel execution. A tool call whose lowercased name contains any of these
// (lowercased) substrings runs concurrently; all other tool calls run inline
// in original order. Responses are always appended to history in tool-call
// order.
var parallelToolSubstrings = []string{
	"Agent",
	"vision_analyze",
	"websearch",
	"wiki_query",
	"read_text_file",
	"directory_tree",
	"get_file_info",
	"list_allowed_directories",
	"list_directory",
	"read_multiple_text_files",
	"search_files_content",
	"list_directory_with_sizes",
	"head_file",
	"tail_file",
	"read_file_lines",
	"find_empty_directories",
	"calculate_directory_size",
	"find_duplicate_files",
	"lightpanda_search",
	"lightpanda_markdown",
	"lightpanda_html",
	"lightpanda_links",
	"lightpanda_evaluate",
	"lightpanda_extract",
	"lightpanda_tree",
	"lightpanda_nodeDetails",
	"lightpanda_structuredData",
	"lightpanda_getUrl",
	"lightpanda_getCookies",
}

// isParallelTool reports whether the tool with the given name may run in
// parallel. Matching is a case-insensitive substring check against
// parallelToolSubstrings.
func isParallelTool(name string) bool {
	lowered := strings.ToLower(name)
	for _, substr := range parallelToolSubstrings {
		if strings.Contains(lowered, strings.ToLower(substr)) {
			return true
		}
	}
	return false
}

// toolCallProcessor is the subset of *tools.ToolExecutor needed to execute
// tool calls. It mirrors the ToolExecutor interface in pkg/lightweight-agent
// and exists so tests can inject a mock without a real tool registry.
type toolCallProcessor interface {
	ProcessToolCall(ctx context.Context, toolCall llms.ToolCall) (interface{}, error)
}

// executeSingleToolCall runs one tool call through the processor and returns
// the ToolCallResponse message to append to history. Per-call errors never
// propagate: they become error ToolCallResponses for the LLM, exactly as in
// the previous sequential implementation.
func executeSingleToolCall(ctx context.Context, processor toolCallProcessor, toolCall llms.ToolCall) llms.MessageContent {
	log.WithString("toolName", toolCall.FunctionCall.Name).
		WithString("toolCallID", toolCall.ID).
		Debug("Executing tool call")

	// Execute the tool - ProcessToolCall now returns different types
	result, err := processor.ProcessToolCall(ctx, toolCall)
	if err != nil {
		log.WithError(err).
			WithString("toolName", toolCall.FunctionCall.Name).
			Error("Tool execution failed")

		// Error response for the LLM
		return llms.MessageContent{
			Role: llms.ChatMessageTypeTool,
			// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{
					ToolCallID: toolCall.ID,
					Name:       toolCall.FunctionCall.Name,
					Content:    err.Error(),
				},
			},
		}
	}

	// Handle different result types from ProcessToolCall
	// Result may be: string (already JSON), []byte (already JSON), or interface{} (needs marshaling)
	var resultJSON []byte
	switch v := result.(type) {
	case string:
		// String result - use directly as JSON
		resultJSON = []byte(v)
	case []byte:
		// []byte result - use directly as JSON
		resultJSON = v
	case nil:
		// Nil result - use empty JSON object
		resultJSON = []byte("{}")
	default:
		// interface{} result - marshal to JSON
		resultJSON, err = json.Marshal(result)
		if err != nil {
			log.WithError(err).
				WithString("toolName", toolCall.FunctionCall.Name).
				Error("Failed to marshal tool result")

			// Error response for the LLM
			return llms.MessageContent{
				Role: llms.ChatMessageTypeTool,
				// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: toolCall.ID,
						Name:       toolCall.FunctionCall.Name,
						Content:    fmt.Sprintf("Failed to marshal tool result: %s", err.Error()),
					},
				},
			}
		}
	}

	log.WithString("toolName", toolCall.FunctionCall.Name).
		WithInt("resultLength", len(string(resultJSON))).
		Debug("Tool executed successfully, result added to history")

	// ToolCallResponse message with JSON string content
	return llms.MessageContent{
		Role: llms.ChatMessageTypeTool,
		// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
		Parts: []llms.ContentPart{
			llms.ToolCallResponse{
				ToolCallID: toolCall.ID,
				Name:       toolCall.FunctionCall.Name,
				Content:    string(resultJSON), // Tool result as JSON string
			},
		},
	}
}

// executeToolCallsWith executes tool calls and appends their responses to
// history in tool-call order. Calls whose name matches isParallelTool run
// concurrently via sync.WaitGroup.Go; every other call runs inline in
// original order. Results are collected into preallocated indexed slots
// (each goroutine writes only its own slot, so no locking is needed) and
// appended in one batch after wg.Wait(), preserving the response order
// required by the tool-calls-history rule.
func executeToolCallsWith(ctx context.Context, processor toolCallProcessor, toolCalls []llms.ToolCall, history *[]llms.MessageContent) error {
	log.WithInt("toolCallCount", len(toolCalls)).Debug("Executing tool calls")

	responses := make([]llms.MessageContent, len(toolCalls))

	var wg sync.WaitGroup
	for i, toolCall := range toolCalls {
		if isParallelTool(toolCall.FunctionCall.Name) {
			slot := i
			call := toolCall
			// Each goroutine writes only its own slot of responses. The
			// recover below is required because Go cannot recover a panic
			// across goroutines: without it, a panicking tool would crash
			// the whole process instead of being converted into an error
			// response. The sequential inline path intentionally keeps
			// propagating panics so the caller's deferred recovery still
			// handles them as before.
			wg.Go(func() {
				defer func() {
					if r := recover(); r != nil {
						log.WithString("toolName", call.FunctionCall.Name).
							WithString("toolCallID", call.ID).
							WithAny("panic", r).
							Error("Tool panicked during parallel execution")
						responses[slot] = llms.MessageContent{
							Role: llms.ChatMessageTypeTool,
							Parts: []llms.ContentPart{
								llms.ToolCallResponse{
									ToolCallID: call.ID,
									Name:       call.FunctionCall.Name,
									Content: fmt.Sprintf(
										"tool %q panicked during execution: %v. The tool call failed; retry the call or try a different approach",
										call.FunctionCall.Name, r,
									),
								},
							},
						}
					}
				}()
				responses[slot] = executeSingleToolCall(ctx, processor, call)
			})
			continue
		}
		// Sequential tool: run inline, in original order.
		responses[i] = executeSingleToolCall(ctx, processor, toolCall)
	}
	wg.Wait()

	// Append all responses in original call order.
	*history = append(*history, responses...)
	return nil
}
