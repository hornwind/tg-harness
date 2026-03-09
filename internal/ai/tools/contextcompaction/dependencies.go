// Package contextcompaction provides dependency injection interfaces for breaking import cycles.
package contextcompaction

import (
	"context"
	"fmt"
)

// ContextCompactor defines the interface for compacting conversation context.
//
// This interface enables the contextcompaction tool to trigger context compaction without
// creating import cycles. Context compaction reduces conversation history size by summarizing
// accumulated messages while preserving essential information.
//
// The tool uses this interface to request context compaction for a specific chat, optionally
// providing a memory message to preserve during compaction (e.g., "keep recent messages",
// "preserve technical details", "focus on action items").
//
// NOTE: This interface matches the signature of tools.ContextCompactor to ensure compatibility.
// The tools package will use this interface to register the context compaction tool.
type ContextCompactor interface {
	// CompactContextWithPinnedMemory compacts the conversation context for the specified chat.
	//
	// This method should summarize the accumulated messages, reducing context size while
	// preserving essential information according to the provided memory message.
	//
	// Parameters:
	//   - ctx: Context for cancellation, timeouts, and request-scoped values
	//   - chatID: The Telegram chat ID (int64 to match Telegram API convention)
	//   - memory: Optional memory message to preserve during context compaction
	//
	// Returns:
	//   - error: Error if compaction fails, nil if successful or no context exists
	CompactContextWithPinnedMemory(ctx context.Context, chatID int64, memory string) error
}

// ToolExecutionError wraps execution errors with tool context.
// This local definition breaks import cycles with the parent tools package.
type ToolExecutionError struct {
	ToolName string
	Err      error
}

// Error returns a formatted error message including tool name and error details.
func (e *ToolExecutionError) Error() string {
	return fmt.Sprintf("tool execution failed for '%s': %v", e.ToolName, e.Err)
}

// Unwrap returns the underlying error for use with errors.Is() and errors.As().
func (e *ToolExecutionError) Unwrap() error {
	return e.Err
}

// ErrInvalidParameters is returned when tool parameters are invalid.
var ErrInvalidParameters = fmt.Errorf("invalid tool parameters")
