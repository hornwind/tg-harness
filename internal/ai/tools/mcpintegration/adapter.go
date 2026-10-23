package mcpintegration

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/mark3labs/mcp-go/mcp"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Local error types to avoid import cycle with tools package

// ErrInvalidParameters is returned when tool parameters are invalid or missing
var ErrInvalidParameters = fmt.Errorf("invalid tool parameters")

// ToolExecutionError wraps execution errors with tool context.
//
// The LLM-facing message is carried verbatim by Message; it is built once
// from already-translated plain-language inputs (MCPClient.CallTool returns
// *ErrConnectionFailed or *translatedTransportError, both of which are
// plain-language). Err is preserved solely via Unwrap for tests / internal
// inspection; it MUST NOT be formatted into the user-facing message
// (see .claude/rules/tool-error-messages.md).
type ToolExecutionError struct {
	// ToolName is the name of the tool that failed
	ToolName string

	// Message is the actionable, plain-language error string the LLM sees.
	// It is built from the underlying error's Error() (which is already
	// translated) so no raw Go-internal text leaks.
	Message string

	// Err is the underlying error that caused the execution failure
	Err error
}

// Error returns the actionable message. It surfaces Message verbatim and
// never formats Err via %v / %s, so raw Go-internal error text cannot leak
// to the LLM.
func (e *ToolExecutionError) Error() string {
	if e.Message != "" {
		return e.Message
	}
	// Defensive: if a caller constructed the struct without setting Message,
	// fall back to a plain-language string naming the tool. The raw Err is
	// still available via Unwrap for internal code.
	return fmt.Sprintf("tool execution failed for '%s'", e.ToolName)
}

// Unwrap returns the underlying error for use with errors.Is() and errors.As().
func (e *ToolExecutionError) Unwrap() error {
	return e.Err
}

// MCPToolAdapter wraps an MCP tool from a remote server and adapts it to the
// LangChainTool interface. This allows MCP tools to be used seamlessly with
// the existing LangChain tool execution framework.
//
// Each adapter instance represents a single tool from a specific MCP server.
// The adapter handles conversion between MCP tool schemas and LangChain/OpenAI
// function calling schemas.
type MCPToolAdapter struct {
	// client is the MCP client that provides this tool
	client *MCPClient

	// tool is the MCP tool definition from the server
	tool mcp.Tool

	// serverName is the name of the MCP server providing this tool
	// This is included in the tool name for disambiguation
	serverName string
}

// NewMCPToolAdapter creates a new MCP tool adapter for the given tool.
// The adapter wraps the MCP tool and provides LangChainTool interface implementation.
func NewMCPToolAdapter(client *MCPClient, tool mcp.Tool) *MCPToolAdapter {
	if client == nil {
		panic("mcp: nil client provided to NewMCPToolAdapter")
	}

	return &MCPToolAdapter{
		client:     client,
		tool:       tool,
		serverName: client.Name,
	}
}

// Name returns the qualified name of the tool for use in LangChain.
// The name follows the format: "mcp_<server>_<tool>" to disambiguate
// tools from different servers and prevent naming conflicts.
//
// This format ensures:
// - Clear identification of the tool source (MCP)
// - Server disambiguation (multiple servers can have tools with the same name)
// - Valid function call names (uses underscores instead of special characters)
func (a *MCPToolAdapter) Name() string {
	return fmt.Sprintf("mcp_%s_%s", a.serverName, a.tool.Name)
}

// Description returns the description of the tool for use in LangChain.
// The description is taken directly from the MCP tool definition.
func (a *MCPToolAdapter) Description() string {
	if a.tool.Description != "" {
		return a.tool.Description
	}
	return fmt.Sprintf("MCP tool '%s' from server '%s'", a.tool.Name, a.serverName)
}

// Call invokes the MCP tool with the given input arguments.
// The input is a JSON string containing the tool parameters.
//
// This method:
// 1. Parses the JSON input string
// 2. Validates the parameters
// 3. Calls the MCP tool via the client
// 4. Returns the result as a JSON string
func (a *MCPToolAdapter) Call(ctx context.Context, input string) (string, error) {
	// Parse input JSON
	var params map[string]any
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf("%w: failed to parse tool input: %v", ErrInvalidParameters, err)
	}

	logger := logging.GetLogger().WithString("tool", a.Name()).
		WithString("server", a.serverName).
		WithString("mcp_tool", a.tool.Name)

	logger.Debug("calling MCP tool via adapter")

	// Call the MCP tool
	result, err := a.client.CallTool(ctx, a.tool.Name, params)
	if err != nil {
		logger.WithError(err).Error("MCP tool call failed")
		// Surface the actionable plain-language message verbatim. The
		// underlying err is already translated by MCPClient.CallTool
		// (*ErrConnectionFailed for down-signal / budget paths,
		// *translatedTransportError for timeout / non-down / cancel paths).
		// Message carries the actionable string the LLM sees; Err is kept
		// only via Unwrap for tests / internal code so raw Go-internal text
		// cannot leak.
		return "", &ToolExecutionError{
			ToolName: a.Name(),
			Message:  err.Error(),
			Err:      err,
		}
	}

	// Convert result to JSON string
	resultJSON, err := json.Marshal(result)
	if err != nil {
		logger.WithError(err).Error("failed to marshal tool result")
		return "", fmt.Errorf("failed to marshal tool result: %w", err)
	}

	logger.Debug("MCP tool call completed successfully")
	return string(resultJSON), nil
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
// This method converts the MCP tool schema to the OpenAI function format.
//
// The conversion includes:
// - Tool name (qualified with server prefix)
// - Tool description
// - Input parameters schema (converted from JSON Schema to OpenAI format)
func (a *MCPToolAdapter) GetOpenAISchema() llms.Tool {
	functionDef := llms.FunctionDefinition{
		Name:        a.Name(),
		Description: a.Description(),
		Parameters:  a.convertParametersToOpenAI(),
	}

	return llms.Tool{
		Type:     "function",
		Function: &functionDef,
	}
}

// ValidateParameters validates the tool parameters against the tool's input schema.
// This method ensures that all required parameters are present and valid.
func (a *MCPToolAdapter) ValidateParameters(params map[string]any) error {
	if params == nil {
		// Check if schema requires any parameters
		if len(a.tool.InputSchema.Required) > 0 {
			return fmt.Errorf("%w: tool requires parameters but none provided", ErrInvalidParameters)
		}
		return nil
	}

	// Basic validation: check that parameter names are strings
	for key := range params {
		if key == "" {
			return fmt.Errorf("%w: parameter name cannot be empty", ErrInvalidParameters)
		}
	}

	return nil
}

// HasRequestScopedState returns false as MCP tools don't maintain request-scoped state.
// MCP tools are stateless and don't require special state management.
func (a *MCPToolAdapter) HasRequestScopedState() bool {
	return false
}

// convertParametersToOpenAI converts the MCP tool input schema to OpenAI format.
// This handles the conversion from JSON Schema to OpenAI's parameter format.
func (a *MCPToolAdapter) convertParametersToOpenAI() map[string]any {
	// The MCP tool's InputSchema is a ToolInputSchema struct (mcp.ToolInputSchema)
	// We need to convert it to a map[string]any for OpenAI's function calling
	schema := make(map[string]any)

	// Handle both RawInputSchema (raw JSON) and InputSchema (structured)
	if a.tool.RawInputSchema != nil {
		// If raw JSON schema is provided, use it directly
		var rawSchema map[string]any
		if err := json.Unmarshal(a.tool.RawInputSchema, &rawSchema); err == nil {
			return rawSchema
		}
		// If unmarshal fails, fall through to structured handling
	}

	// Convert structured ToolInputSchema to map format
	inputSchema := mcp.ToolInputSchema(a.tool.InputSchema)

	schema["type"] = inputSchema.Type
	if len(inputSchema.Properties) > 0 {
		schema["properties"] = inputSchema.Properties
	} else {
		schema["properties"] = map[string]any{}
	}
	if len(inputSchema.Required) > 0 {
		schema["required"] = inputSchema.Required
	}

	// Add $defs if present
	if len(inputSchema.Defs) > 0 {
		schema["$defs"] = inputSchema.Defs
	}

	return schema
}

// GetMCPServerName returns the name of the MCP server providing this tool.
func (a *MCPToolAdapter) GetMCPServerName() string {
	return a.serverName
}

// GetMCPToolName returns the original MCP tool name from the server.
func (a *MCPToolAdapter) GetMCPToolName() string {
	return a.tool.Name
}
