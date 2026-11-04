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
// The search tools and the episode-association read share the
// results/no_results pair; the deletion tools mirror their own JSON
// envelope values instead of implying an existence oracle, and the triplet
// write reports the engine completion outcome it already returns.
const (
	resultAccepted           metrics.ToolResult = "accepted"
	resultResults            metrics.ToolResult = "results"
	resultNoResults          metrics.ToolResult = "no_results"
	resultDeleted            metrics.ToolResult = "deleted"
	resultDeletedZero        metrics.ToolResult = "deleted_zero"
	resultDeletedWithWarning metrics.ToolResult = "deleted_with_warning"
	resultCompleted          metrics.ToolResult = "completed"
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
// every graph tool Call path: tool name, chat scope, and bounded error text only.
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
