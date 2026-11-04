package graphtools

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Result vocabulary for metrics.ToolCallsTotal. The universal error value
// comes from the metrics package; these refine the nil-error exits only.
// The search tools share the results/no_results pair; deletion mirrors its
// own JSON envelope values instead of implying an existence oracle.
const (
	resultAccepted    metrics.ToolResult = "accepted"
	resultResults     metrics.ToolResult = "results"
	resultNoResults   metrics.ToolResult = "no_results"
	resultDeleted     metrics.ToolResult = "deleted"
	resultDeletedZero metrics.ToolResult = "deleted_zero"
)

// sanitizedErr bounds an error for a log field. Returned tool errors
// sanitize their detail inline at the tool boundary; operation name and
// guidance stay outside the sanitized span.
func sanitizedErr(err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("%s", memory.SanitizeErrorText(err.Error()))
}

// logToolFailure is the one failure event shared by every error exit of
// all five Call paths: tool name, chat scope, and bounded error text only.
// Raw arguments and payload fields never reach it.
func logToolFailure(ctx context.Context, toolName string, err error) {
	chatID, exists := requeststate.GetChatIDFromContext(ctx)
	if !exists {
		chatID = 0
	}
	logging.GetLogger().
		WithString("component", "graphtools").
		WithString("tool", toolName).
		WithInt64("chat_id", chatID).
		WithError(sanitizedErr(err)).
		Warn("graph tool call failed")
}
