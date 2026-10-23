// Package scheduler provides a stateless tool for scheduling reminders via the cron system.
package scheduler

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/cron"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

var (
	log = logging.GetLogger()

	toolName        = "schedule_reminder"
	toolDescription = `Schedule a reminder to be sent later. Use this when the user asks to be reminded about something.

Parameters:
- delay: Go duration string (e.g., "30m", "2h", "1d") until reminder. Supports "s", "m", "h" and "d" (days) suffixes.
- message: The reminder message or prompt to send when the reminder triggers.
- run_as_subagent: If true, the reminder will run with access to tools; if false (default), sends prompt directly.

Examples:
- "Remind me in 30 minutes to take a break" → delay="30m"
- "Remind me tomorrow morning to check the weather" → delay="24h"
- "Remind me in 2 hours to call John" → delay="2h"
- "Remind me in 3 days to review the report" → delay="3d"`

	maxDuration = 8760 * time.Hour // 1 year maximum
)

// schedule_reminder result vocabulary for metrics.ToolCallsTotal. The
// universal error value comes from metrics; the single success value marks
// a reminder run persisted and the controller notified.
const (
	resultScheduled metrics.ToolResult = "scheduled"
)

// scheduleReminderTool implements a tool for scheduling one-shot reminders.
type scheduleReminderTool struct {
	repo      Repository
	triggerCh chan<- struct{}
}

// NewTool creates a new schedule_reminder tool instance with dependency injection.
func NewTool(repo Repository, triggerCh chan<- struct{}) *scheduleReminderTool {
	return &scheduleReminderTool{
		repo:      repo,
		triggerCh: triggerCh,
	}
}

// Name returns the tool name for LangChain integration.
func (t *scheduleReminderTool) Name() string {
	return toolName
}

// Description returns the tool description for AI understanding.
func (t *scheduleReminderTool) Description() string {
	return toolDescription
}

// HasRequestScopedState indicates whether this tool maintains request-scoped state.
// This tool is stateless - it only uses context values.
func (t *scheduleReminderTool) HasRequestScopedState() bool {
	return false
}

// ValidateParameters validates the input parameters for the schedule_reminder tool.
func (t *scheduleReminderTool) ValidateParameters(params map[string]any) error {
	delay, ok := params["delay"].(string)
	if !ok || delay == "" {
		return ErrEmptyDelay
	}

	message, ok := params["message"].(string)
	if !ok || message == "" {
		return ErrEmptyMessage
	}

	return nil
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *scheduleReminderTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"delay": map[string]any{
						"type":        "string",
						"description": `Go duration string (e.g., "30m", "2h", "1d") until reminder. Supports standard Go durations and "d" suffix for days.`,
					},
					"message": map[string]any{
						"type":        "string",
						"description": "The reminder message or prompt to send when the reminder triggers.",
					},
					"run_as_subagent": map[string]any{
						"type":        "boolean",
						"description": "If true, runs as subagent with tools; if false (default), sends prompt directly to LLM.",
					},
				},
				"required": []string{"delay", "message"},
			},
			Strict: true,
		},
	}
}

// parseDuration parses a duration string, supporting both standard Go durations
// and a "d" suffix for days (integer days only, no decimals).
func parseDuration(s string) (time.Duration, error) {
	s = strings.TrimSpace(s)

	// First try standard Go duration parsing
	if d, err := time.ParseDuration(s); err == nil {
		return d, nil
	}

	// Check for day suffix
	if strings.HasSuffix(s, "d") {
		daysStr := strings.TrimSuffix(s, "d")
		daysStr = strings.TrimSpace(daysStr)

		// Check for decimal point (not allowed)
		if strings.Contains(daysStr, ".") {
			return 0, fmt.Errorf("%w: '%s' - decimal days not supported, use hours instead (e.g., '36h')", ErrInvalidDuration, s)
		}

		// Parse as integer (no decimals allowed)
		days, err := strconv.Atoi(daysStr)
		if err != nil {
			return 0, fmt.Errorf("%w: '%s' is not a valid day specification", ErrInvalidDuration, s)
		}

		return time.Duration(days) * 24 * time.Hour, nil
	}

	return 0, fmt.Errorf("%w: '%s'", ErrInvalidDuration, s)
}

// validateDuration checks that the duration is within acceptable bounds.
func validateDuration(d time.Duration) error {
	if d <= 0 {
		return ErrNegativeDuration
	}
	if d > maxDuration {
		return ErrDurationTooLarge
	}
	return nil
}

// Call executes the tool with input string and returns result.
// This is the LangChain tool interface method that parses JSON input.
func (t *scheduleReminderTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	// 1. Unmarshal JSON input
	var params map[string]any
	if input != "" && input != "{}" {
		if err := json.Unmarshal([]byte(input), &params); err != nil {
			return "", fmt.Errorf("failed to parse input: %w", err)
		}
	}

	// 2. Validate required parameters
	delayRaw, hasDelay := params["delay"]
	if !hasDelay {
		return "", &ToolExecutionError{ToolName: t.Name(), Err: ErrEmptyDelay}
	}
	delayStr, ok := delayRaw.(string)
	if !ok || delayStr == "" {
		return "", &ToolExecutionError{ToolName: t.Name(), Err: ErrEmptyDelay}
	}

	messageRaw, hasMessage := params["message"]
	if !hasMessage {
		return "", &ToolExecutionError{ToolName: t.Name(), Err: ErrEmptyMessage}
	}
	message, ok := messageRaw.(string)
	if !ok || message == "" {
		return "", &ToolExecutionError{ToolName: t.Name(), Err: ErrEmptyMessage}
	}

	// 3. Check for context cancellation
	if ctx.Err() != nil {
		log.WithString("tool", t.Name()).
			WithError(ctx.Err()).
			Warn("context canceled before execution")
		return "", &ToolExecutionError{ToolName: t.Name(), Err: ctx.Err()}
	}

	// 4. Extract ChatID from context
	chatID, exists := requeststate.GetChatIDFromContext(ctx)
	if !exists {
		log.WithString("tool", t.Name()).
			Error("chat ID not found in context")
		return "", &ToolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("chat ID not found in context"),
		}
	}

	// 5. Parse and validate delay
	duration, err := parseDuration(delayStr)
	if err != nil {
		log.WithString("tool", t.Name()).
			WithString("delay", delayStr).
			WithError(err).
			Warn("failed to parse delay")
		return "", &ToolExecutionError{ToolName: t.Name(), Err: err}
	}

	if err := validateDuration(duration); err != nil {
		log.WithString("tool", t.Name()).
			WithInt64("duration_hours", int64(duration.Hours())).
			WithError(err).
			Warn("duration validation failed")
		return "", &ToolExecutionError{ToolName: t.Name(), Err: err}
	}

	// 6. Extract run_as_subagent (default: false)
	runAsSubagent := false
	if raw, ok := params["run_as_subagent"]; ok {
		if v, ok := raw.(bool); ok {
			runAsSubagent = v
		}
	}

	// 7. Calculate ScheduledFor
	now := time.Now()
	scheduledFor := now.Add(duration)

	// 8. Create Run record
	run := &cron.Run{
		JobName:       "one-shot",
		ChatID:        chatID,
		Prompt:        message,
		ScheduledFor:  scheduledFor,
		Status:        cron.StatusPending,
		RunAsSubagent: runAsSubagent,
		CreatedAt:     now,
	}

	// 9. Get ContextBucket and persist
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBucket, err := t.repo.GetCtxBucket(bucketName)
	if err != nil {
		log.WithString("tool", t.Name()).
			WithInt64("chatID", chatID).
			WithError(err).
			Error("failed to get context bucket")
		return "", &ToolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("failed to get context bucket: %w", err),
		}
	}

	if err := ctxBucket.CreateRun(run); err != nil {
		log.WithString("tool", t.Name()).
			WithInt64("chatID", chatID).
			WithError(err).
			Error("failed to create run")
		return "", &ToolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("failed to create run: %w", err),
		}
	}

	// 10. Non-blocking notify controller
	if t.triggerCh != nil {
		select {
		case t.triggerCh <- struct{}{}:
			// Notification sent
		default:
			// Channel already has pending notification, skip
		}
	}

	log.WithString("tool", t.Name()).
		WithInt64("chatID", chatID).
		WithString("runID", run.ID).
		WithString("scheduledFor", scheduledFor.Format(time.RFC3339)).
		WithBool("runAsSubagent", runAsSubagent).
		Info("reminder scheduled successfully")

	// 11. Return success message
	callResult = resultScheduled
	return fmt.Sprintf(
		"Reminder scheduled for %s (run ID: %s)",
		scheduledFor.Format("2006-01-02 15:04:05 MST"),
		run.ID,
	), nil
}
