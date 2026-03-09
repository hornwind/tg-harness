// Package aletheia provides an iterative AI agent with self-verification capabilities.
// This file provides tool adapters for LangChainGo integration.
package aletheia

import (
	"context"
	"fmt"

	"github.com/tmc/langchaingo/llms"
	toolstmc "github.com/tmc/langchaingo/tools"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// langchainToolCore defines the core methods shared by our LangChainTool interface.
// This local definition avoids an import cycle with internal/ai/tools.
// Any tool implementing these three methods can be adapted for LangChainGo agents.
type langchainToolCore interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
}

// langchainToolWithSchema extends langchainToolCore with schema support.
// Tools that implement this interface can provide their OpenAI schema
// for proper function calling parameter definitions.
type langchainToolWithSchema interface {
	langchainToolCore
	GetOpenAISchema() llms.Tool
}

// LangchaingoToolAdapter wraps a LangChainTool to implement langchaingo's
// tools.Tool interface. This adapter enables our existing tools to be used
// with LangChainGo agents.
//
// The adapter delegates the three core methods (Name, Description, Call)
// directly to the wrapped tool.
type LangchaingoToolAdapter struct {
	Tool langchainToolCore
}

// Name returns the name of the wrapped tool.
func (a *LangchaingoToolAdapter) Name() string {
	return a.Tool.Name()
}

// Description returns the description of the wrapped tool.
func (a *LangchaingoToolAdapter) Description() string {
	return a.Tool.Description()
}

// Call executes the tool with the given input string.
func (a *LangchaingoToolAdapter) Call(ctx context.Context, input string) (string, error) {
	return a.Tool.Call(ctx, input)
}

// GetOpenAISchema returns the OpenAI function calling schema for the wrapped tool.
// If the wrapped tool implements langchainToolWithSchema, its schema is returned.
// Otherwise, returns a default schema with a simple string input parameter.
func (a *LangchaingoToolAdapter) GetOpenAISchema() llms.Tool {
	if sp, ok := a.Tool.(langchainToolWithSchema); ok {
		return sp.GetOpenAISchema()
	}
	// Fallback: simple string input schema
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        a.Tool.Name(),
			Description: a.Tool.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"input": map[string]any{
						"type":        "string",
						"description": "Tool input",
					},
				},
				"required": []string{"input"},
			},
		},
	}
}

// AdaptTools converts a slice of tools implementing langchainToolCore
// to []toolstmc.Tool. Each tool is wrapped in a LangchaingoToolAdapter.
func AdaptTools(tools []langchainToolCore) []toolstmc.Tool {
	result := make([]toolstmc.Tool, len(tools))
	for i, t := range tools {
		result[i] = &LangchaingoToolAdapter{Tool: t}
	}
	return result
}

// WrapContext creates a context with request ID for tool state isolation.
// The request ID is generated from the chat ID and current timestamp,
// then embedded in the context for downstream tool usage.
func WrapContext(ctx context.Context, chatID int64) (context.Context, string) {
	requestID := requeststate.GenerateRequestID(chatID)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)
	return ctx, requestID
}

// ToolProvider is a function type that returns tools for LangChainGo agents.
// This indirection allows the tools package to provide tools without creating
// an import cycle (tools → aletheia for aletheia tool, aletheia → tools for registry).
type ToolProvider func() []toolstmc.Tool

// defaultToolProvider returns an empty slice as a safe default.
var defaultToolProvider ToolProvider = func() []toolstmc.Tool {
	return []toolstmc.Tool{}
}

// currentToolProvider holds the active tool provider function.
var currentToolProvider ToolProvider = defaultToolProvider

// SetToolProvider sets the function that provides tools for LangChainGo agents.
// This should be called during application initialization by the tools package
// to register its tool provider. Example:
//
//		func init() {
//			aletheia.SetToolProvider(func() []toolstmc.Tool {
//				// Return tools from registry, adapted for langchaingo
//			})
//		}
func SetToolProvider(provider ToolProvider) {
	if provider != nil {
		currentToolProvider = provider
	}
}

// resetToolProvider resets to default (internal use for testing)
func resetToolProvider() {
	currentToolProvider = defaultToolProvider
}

// GetAllTools retrieves all registered tools via the configured tool provider.
// Returns an empty slice if no provider is configured (graceful degradation).
//
// This function is called by agents that need tool access (generator, verifier, etc.)
func GetAllTools() []toolstmc.Tool {
	return currentToolProvider()
}

// ToolExecutorAdapter adapts LangChainGo tools to lightweight-agent's ToolExecutor interface.
// This enables the lightweight-agent to process tool calls using LangChainGo tools.
type ToolExecutorAdapter struct {
	tools []toolstmc.Tool
}

// NewToolExecutorAdapter creates a new adapter from LangChainGo tools.
func NewToolExecutorAdapter(tools []toolstmc.Tool) *ToolExecutorAdapter {
	return &ToolExecutorAdapter{tools: tools}
}

// ProcessToolCall implements lightweight.ToolExecutor interface.
// It finds the tool matching the tool call name and executes it with the provided arguments.
func (a *ToolExecutorAdapter) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	for _, tool := range a.tools {
		if tool.Name() == tc.FunctionCall.Name {
			return tool.Call(ctx, tc.FunctionCall.Arguments)
		}
	}
	return nil, fmt.Errorf("tool %q not found", tc.FunctionCall.Name)
}

// Compile-time assertion that ToolExecutorAdapter implements lightweight.ToolExecutor
var _ lightweight.ToolExecutor = (*ToolExecutorAdapter)(nil)

// ToolsToLLMTools converts LangChainGo tools to []llms.Tool format.
// Only tools that implement langchainToolWithSchema are included in the result.
func ToolsToLLMTools(tools []toolstmc.Tool) []llms.Tool {
	result := make([]llms.Tool, 0, len(tools))
	for _, tool := range tools {
		if sp, ok := tool.(langchainToolWithSchema); ok {
			result = append(result, sp.GetOpenAISchema())
		}
	}
	return result
}

// LoggerAdapter adapts pkg/logging.Logger to lightweight-agent's Logger interface.
// This adapter passes through logging calls to the underlying logger.
type LoggerAdapter struct {
	log DebugLogger
}

// DebugLogger is an interface matching the Debug method from pkg/logging.Logger
type DebugLogger interface {
	Debug(args ...interface{})
	Debugf(template string, args ...interface{})
	Error(args ...interface{})
	Errorf(template string, args ...interface{})
}

// NewLoggerAdapter creates a new LoggerAdapter from a DebugLogger.
func NewLoggerAdapter(l DebugLogger) *LoggerAdapter {
	return &LoggerAdapter{log: l}
}

// Debug implements lightweight.Logger interface.
func (a *LoggerAdapter) Debug(args ...interface{}) {
	a.log.Debug(args...)
}

// Error implements lightweight.Logger interface.
func (a *LoggerAdapter) Error(args ...interface{}) {
	a.log.Error(args...)
}

// Compile-time assertion that LoggerAdapter implements lightweight.Logger
var _ lightweight.Logger = (*LoggerAdapter)(nil)
