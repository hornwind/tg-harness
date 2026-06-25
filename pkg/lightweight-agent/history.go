package agent

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/tmc/langchaingo/llms"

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

// executeToolCalls executes all tool calls and appends results to history.
// Errors from tool execution are added as tool responses, not returned.
func (a *Agent) executeToolCalls(ctx context.Context, executor ToolExecutor, toolCalls []llms.ToolCall, history *[]llms.MessageContent, logger *logging.Logger) error {
	if executor == nil || history == nil || len(toolCalls) == 0 {
		if logger != nil {
			logger.Debug("No history or tool calls to execute. executeToolCalls in lightweight agent exiting.")
		}
		return nil
	}

	for _, tc := range toolCalls {
		if logger != nil {
			logger.WithString("tool", tc.FunctionCall.Name).WithString("id", tc.ID).Debug("Executing tool")
		}

		result, err := executor.ProcessToolCall(ctx, tc)
		content := marshalToolResult(result, err)

		if err != nil && logger != nil {
			logger.WithString("tool", tc.FunctionCall.Name).WithError(err).Error("Tool execution failed")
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

	return nil
}

// marshalToolResult converts tool result to JSON string.
// On error, returns the error message as content (including JSON marshaling errors).
func marshalToolResult(result interface{}, err error) string {
	if err != nil {
		return err.Error()
	}

	if result == nil {
		return "{}"
	}

	// Handle different result types (matching handlers.go behavior)
	switch v := result.(type) {
	case string:
		return v
	case []byte:
		return string(v)
	default:
		// interface{} result - marshal to JSON
		bytes, jsonErr := json.Marshal(result)
		if jsonErr != nil {
			// Return error to LLM so it can handle it
			return fmt.Sprintf("Failed to marshal tool result: %s", jsonErr.Error())
		}
		return string(bytes)
	}
}
