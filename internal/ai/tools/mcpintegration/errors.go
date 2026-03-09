package mcpintegration

import (
	"fmt"
)

// MCP-specific error types with formatting support.

// ErrServerNotFound is returned when a requested MCP server is not registered.
var ErrServerNotFound = fmt.Errorf("MCP server not found")

// ErrInvalidConfig is returned when MCP server configuration is invalid.
type ErrInvalidConfig struct {
	Message string
}

func (e *ErrInvalidConfig) Error() string {
	return fmt.Sprintf("invalid MCP configuration: %s", e.Message)
}

// newInvalidConfigError creates a new ErrInvalidConfig with a formatted message.
func newInvalidConfigError(format string, args ...any) *ErrInvalidConfig {
	return &ErrInvalidConfig{
		Message: fmt.Sprintf(format, args...),
	}
}

// ErrConnectionFailed is returned when connection to MCP server fails.
type ErrConnectionFailed struct {
	Server string
	Err    error
}

func (e *ErrConnectionFailed) Error() string {
	return fmt.Sprintf("failed to connect to MCP server '%s': %v", e.Server, e.Err)
}

func (e *ErrConnectionFailed) Unwrap() error {
	return e.Err
}

// ErrToolCallFailed is returned when a tool call to MCP server fails.
type ErrToolCallFailed struct {
	Server string
	Tool   string
	Err    error
}

func (e *ErrToolCallFailed) Error() string {
	return fmt.Sprintf("tool call failed for '%s' on MCP server '%s': %v", e.Tool, e.Server, e.Err)
}

func (e *ErrToolCallFailed) Unwrap() error {
	return e.Err
}
