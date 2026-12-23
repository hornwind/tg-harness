package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// BuildHistory creates a message history from system prompt and user request.
// Memory is prepended between system and user message.
func BuildHistory(systemPrompt, userRequest string, memory []llms.MessageContent) []llms.MessageContent {
	history := make([]llms.MessageContent, 0, len(memory)+2)

	// System message
	if systemPrompt != "" {
		history = append(history, llms.TextParts(llms.ChatMessageTypeSystem, systemPrompt))
	}

	// Prepend memory (past conversation)
	history = append(history, memory...)

	// User message
	history = append(history, llms.TextParts(llms.ChatMessageTypeHuman, userRequest))

	return history
}

// BuildHistoryWithParts creates a message history with structured user content parts.
// Memory is prepended between system and user message.
func BuildHistoryWithParts(systemPrompt string, userParts []llms.ContentPart, memory []llms.MessageContent) []llms.MessageContent {
	history := make([]llms.MessageContent, 0, len(memory)+2)

	// System message
	if systemPrompt != "" {
		history = append(history, llms.TextParts(llms.ChatMessageTypeSystem, systemPrompt))
	}

	// Prepend memory (past conversation)
	history = append(history, memory...)

	// User message with parts
	history = append(history, llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: userParts,
	})

	return history
}

func appendAssistantMessage(messageHistory *[]llms.MessageContent, resp *llms.ContentResponse, logger *logging.Logger) {
	if messageHistory == nil {
		return
	}
	respchoice := resp.Choices[0]
	parts := make([]string, 0, 1)
	if respchoice.Content != "" {
		parts = append(parts, respchoice.Content)
	}

	assistantResponse := llms.TextParts(llms.ChatMessageTypeAI, parts...)
	for _, tc := range respchoice.ToolCalls {
		assistantResponse.Parts = append(assistantResponse.Parts, tc)
	}
	if respchoice.ReasoningContent != "" {
		assistantResponse.ReasoningContent = respchoice.ReasoningContent
	}

	*messageHistory = append(*messageHistory, assistantResponse)
	if logger != nil {
		logger.WithInt("length", len(*messageHistory)).Debug("appended assistant message to history")
	}
}

// ToolExecutor executes tool calls and returns results.
// Matches the interface from internal/ai/tools.
type ToolExecutor interface {
	ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error)
}

// matchesParallel reports whether the named tool may run concurrently with
// other matching calls of the same round. Matching is a case-insensitive
// substring check against the configured substrings.
func matchesParallel(name string, substrings []string) bool {
	lowered := strings.ToLower(name)
	for _, substr := range substrings {
		if strings.Contains(lowered, strings.ToLower(substr)) {
			return true
		}
	}
	return false
}

// executeSingleToolCall runs one tool call and returns the ToolCallResponse
// message to append to history. Per-call errors never propagate: they become
// error tool responses for the LLM.
func (a *Agent) executeSingleToolCall(ctx context.Context, executor ToolExecutor, tc llms.ToolCall, logger *logging.Logger) llms.MessageContent {
	if logger != nil {
		logger.WithString("tool", tc.FunctionCall.Name).WithString("id", tc.ID).Debug("Executing tool")
	}

	result, err := executor.ProcessToolCall(ctx, tc)
	content := marshalToolResult(result, err)

	if err != nil && logger != nil {
		logger.WithString("tool", tc.FunctionCall.Name).
			WithString("error_category", SafeErrorCategory(err)).
			Error("Tool execution failed")
	}

	return llms.MessageContent{
		Role: llms.ChatMessageTypeTool,
		Parts: []llms.ContentPart{
			llms.ToolCallResponse{
				ToolCallID: tc.ID,
				Name:       tc.FunctionCall.Name,
				Content:    content,
			},
		},
	}
}

// executeToolCalls executes all tool calls and appends results to history.
// Errors from tool execution are added as tool responses, not returned.
func (a *Agent) executeToolCalls(ctx context.Context, executor ToolExecutor, toolCalls []llms.ToolCall, history *[]llms.MessageContent, logger *logging.Logger) {
	if executor == nil || history == nil || len(toolCalls) == 0 {
		if logger != nil {
			logger.Debug("No history or tool calls to execute. executeToolCalls in lightweight agent exiting.")
		}
		return
	}

	if len(a.options.ParallelToolSubstrings) == 0 {
		for _, tc := range toolCalls {
			if logger != nil {
				logger.WithString("tool", tc.FunctionCall.Name).WithString("id", tc.ID).Debug("Executing tool")
			}

			result, err := executor.ProcessToolCall(ctx, tc)
			content := marshalToolResult(result, err)

			if err != nil && logger != nil {
				logger.WithString("tool", tc.FunctionCall.Name).
					WithString("error_category", SafeErrorCategory(err)).
					Error("Tool execution failed")
			}

			// Append tool response to history
			toolResponse := llms.MessageContent{
				Role: llms.ChatMessageTypeTool,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: tc.ID,
						Name:       tc.FunctionCall.Name,
						Content:    content,
					},
				},
			}
			a.mu.Lock()
			*history = append(*history, toolResponse)
			a.mu.Unlock()
		}

		return
	}

	// Parallel dispatch: matching calls run concurrently, each goroutine
	// writing only its own slot of the preallocated responses slice; the
	// other calls run inline in original order. All responses are appended
	// in tool-call order under a single mutex take after every call
	// finished, preserving the one-response-per-call history protocol.
	responses := make([]llms.MessageContent, len(toolCalls))

	var wg sync.WaitGroup
	for i, toolCall := range toolCalls {
		if !matchesParallel(toolCall.FunctionCall.Name, a.options.ParallelToolSubstrings) {
			// Sequential tool: run inline, in original order. Panics keep
			// propagating here so the caller's deferred recovery still
			// handles them as before.
			responses[i] = a.executeSingleToolCall(ctx, executor, toolCall, logger)
			continue
		}
		slot := i
		call := toolCall
		// The recover below is required because Go cannot recover a panic
		// across goroutines: without it, a panicking tool would crash the
		// whole process instead of being converted into an error response.
		// It only covers this loop's own goroutines; a panic inside a leaf
		// agent running on an agentpool worker goroutine cannot be caught
		// here - in that case the pool's completion callback never fires
		// and the submitter only returns once the leaf's deadline expires.
		wg.Go(func() {
			defer func() {
				if r := recover(); r != nil {
					if logger != nil {
						logger.WithString("toolName", call.FunctionCall.Name).
							WithString("toolCallID", call.ID).
							WithString("panic_type", fmt.Sprintf("%T", r)).
							Error("Tool panicked during parallel execution")
					}
					responses[slot] = llms.MessageContent{
						Role: llms.ChatMessageTypeTool,
						Parts: []llms.ContentPart{
							llms.ToolCallResponse{
								ToolCallID: call.ID,
								Name:       call.FunctionCall.Name,
								Content: fmt.Sprintf(
									"tool %q panicked during execution. The tool call failed; retry the call or try a different approach",
									call.FunctionCall.Name,
								),
							},
						},
					}
				}
			}()
			responses[slot] = a.executeSingleToolCall(ctx, executor, call, logger)
		})
	}
	wg.Wait()

	a.mu.Lock()
	*history = append(*history, responses...)
	a.mu.Unlock()
}

// marshalToolResult converts tool result to JSON string.
// nil/empty result returns "". On error, returns the error message as content.
func marshalToolResult(result interface{}, err error) string {
	if err != nil {
		return err.Error()
	}

	if result == nil || result == "" {
		return ""
	}

	// Handle []byte directly as already-serialized content.
	if v, ok := result.([]byte); ok {
		return string(v)
	}

	bytes, jsonErr := json.Marshal(result)
	if jsonErr != nil {
		return fmt.Sprintf("Failed to marshal tool result: %s", jsonErr.Error())
	}
	return string(bytes)
}
