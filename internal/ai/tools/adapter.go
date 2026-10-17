// Package tools provides LangChain tool integration and adapter for third-party tools.
package tools

import (
	"context"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/tools"
)

// LangChainToolAdapter wraps third-party LangChain tools to implement our extended
// LangChainTool interface. This adapter enables tools from the LangChain ecosystem
// (or any tool implementing the standard tools.Tool interface) to work seamlessly
// with our tool registry and OpenAI function calling system.
//
// The adapter provides default implementations for extended methods while delegating
// core functionality (Name, Description, Call) to the wrapped tool.
//
// # Example Usage
//
//	Wrap a third-party LangChain tool:
//
//	// Assume we have a third-party tool
//	var thirdPartyTool tools.Tool = someThirdPartyTool()
//
//	// Create OpenAI schema for the tool
//	openAISchema := llms.Tool{
//		Type: "function",
//		Function: &llms.FunctionDefinition{
//			Name:        thirdPartyTool.Name(),
//			Description: thirdPartyTool.Description(),
//			Parameters: map[string]interface{}{
//				"type": "object",
//				"properties": map[string]interface{}{
//					"input": map[string]interface{}{
//						"type":        "string",
//						"description": "Tool input",
//					},
//				},
//				"required": []string{"input"},
//			},
//		},
//	}
//
//	// Wrap the tool with our adapter
//	adapter := NewLangChainToolAdapter(thirdPartyTool, openAISchema)
//
//	// Register with our registry
//	registry := tools.GetLangChainToolRegistry()
//	if err := registry.RegisterTool(adapter); err != nil {
//		log.Fatalf("Failed to register tool: %v", err)
//	}
type LangChainToolAdapter struct {
	tool   tools.Tool // The wrapped third-party LangChain tool
	schema llms.Tool  // OpenAI function calling schema for the tool
}

// NewLangChainToolAdapter creates a new adapter that wraps a third-party LangChain tool.
//
// Parameters:
//   - tool: The third-party LangChain tool to wrap (must implement tools.Tool)
//   - schema: The OpenAI function calling schema for this tool
//
// Returns:
//   - A LangChainToolAdapter that implements LangChainTool interface
//
// The adapter enables third-party tools to work with our extended tool registry
// by providing default implementations for extended methods.
func NewLangChainToolAdapter(tool tools.Tool, schema llms.Tool) *LangChainToolAdapter {
	return &LangChainToolAdapter{
		tool:   tool,
		schema: schema,
	}
}

// Name returns the name of the wrapped tool.
// This method delegates directly to the wrapped third-party tool.
func (a *LangChainToolAdapter) Name() string {
	return a.tool.Name()
}

// Description returns the description of the wrapped tool.
// This method delegates directly to the wrapped third-party tool.
func (a *LangChainToolAdapter) Description() string {
	return a.tool.Description()
}

// Call executes the tool with the given input string.
//
// The input is expected to be a JSON string containing the tool parameters.
// This method delegates directly to the wrapped third-party tool.
//
// Parameters:
//   - ctx: Context for cancellation and timeout
//   - input: JSON string containing tool input parameters
//
// Returns:
//   - string: JSON string containing the tool execution result
//   - error: Any error that occurred during tool execution
func (a *LangChainToolAdapter) Call(ctx context.Context, input string) (string, error) {
	return a.tool.Call(ctx, input)
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
// This returns the schema provided when the adapter was created.
func (a *LangChainToolAdapter) GetOpenAISchema() llms.Tool {
	return a.schema
}

// ValidateParameters validates tool parameters before execution.
//
// This is a default implementation that returns nil (accepts all parameters).
// Third-party tools are expected to handle their own validation during Call().
//
// If stricter validation is needed, consider creating a custom tool implementation
// instead of using the adapter.
func (a *LangChainToolAdapter) ValidateParameters(params map[string]interface{}) error {
	// Default implementation: accept all parameters
	// Third-party tools handle their own validation during Call()
	return nil
}

// HasRequestScopedState returns false for adapter-wrapped tools.
//
// Adapter-wrapped third-party tools do not have request-scoped state.
// Only custom tool implementations that manage per-request state should return true.
func (a *LangChainToolAdapter) HasRequestScopedState() bool {
	return false
}
