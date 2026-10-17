package orchestrator

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
)

// noSessionText is the non-error outcome when the chat has no active
// orchestration: the model relays it, it must not read as a failure.
const noSessionText = "no orchestration is currently running for this chat"

// chatIDFromRequest resolves the chat the control tool acts on. The chat ID
// comes exclusively from request state - no tool parameter can redirect
// delivery or address another chat's session. Its absence is an environment
// defect (every chat flow carries one), so the error says so.
func chatIDFromRequest(ctx context.Context, toolName string) (int64, error) {
	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		return 0, fmt.Errorf(
			"%s: no chat ID in the request state. The orchestration control tools can only run inside a chat request; this indicates a wiring defect in the calling environment, not a mistake in the tool arguments",
			toolName,
		)
	}
	return chatID, nil
}

// emptyPropertiesSchema is the OpenAI function schema shared by both control
// tools: they take no input - the chat is resolved server-side.
func emptyPropertiesSchema(name, description string) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: description,
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}

// statusTool reports read-only visibility into the chat's in-flight
// orchestration. It performs no LLM calls and holds no backend reference.
type statusTool struct {
	orch *Tool
}

// NewStatusTool returns the orchestrator_status tool bound to the shared
// orchestrator state.
func NewStatusTool(orch *Tool) *statusTool {
	return &statusTool{orch: orch}
}

func (s *statusTool) Name() string { return "orchestrator_status" }

func (s *statusTool) Description() string {
	return `Report the status of the chat's active orchestration session: session key, elapsed time, dispatch counts by state, and the prompts currently in flight. Read-only, no side effects. Use it whenever the user asks what the background orchestration is doing.`
}

func (s *statusTool) GetOpenAISchema() llms.Tool {
	return emptyPropertiesSchema(s.Name(), s.Description())
}

// ValidateParameters always succeeds: the tool takes no parameters.
func (s *statusTool) ValidateParameters(_ map[string]any) error { return nil }

func (s *statusTool) HasRequestScopedState() bool { return false }

func (s *statusTool) Call(ctx context.Context, _ string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, s.Name(), callResult)
	}()

	chatID, err := chatIDFromRequest(ctx, s.Name())
	if err != nil {
		return "", err
	}

	session, found := s.orch.get(chatID)
	if !found {
		callResult = resultNoSession
		return noSessionText, nil
	}

	snap := session.dispatches.snapshot(session.Key, session.StartedAt)
	s.orch.log.WithInt64("chat_id", chatID).
		WithString("session_id", session.Key).
		WithString("tool", s.Name()).
		Info("status reported")

	callResult = resultRunning
	return formatStatus(snap), nil
}

// phaseLabel derives the session phase from the snapshot: no dispatches
// yet, dispatches in flight, or everything collected and the final answer
// being synthesized.
func phaseLabel(snap DispatchSnapshot) string {
	switch {
	case len(snap.Entries) == 0:
		return "no dispatches yet"
	case snap.Pending > 0:
		return fmt.Sprintf("%d in flight, %d done", snap.Pending, snap.Done)
	default:
		return "all collected - synthesizing"
	}
}

// formatStatus renders the snapshot as plain text for the main model to
// relay: one header block, per-state counts, and one line per in-flight
// dispatch.
func formatStatus(snap DispatchSnapshot) string {
	elapsed := time.Since(snap.SessionStartAt).Round(time.Second)

	var sb strings.Builder
	fmt.Fprintf(&sb, "session %s (running %s)\n", snap.SessionKey, elapsed)
	fmt.Fprintf(&sb, "phase: %s\n", phaseLabel(snap))
	fmt.Fprintf(&sb, "dispatches: done=%d, in flight=%d", snap.Done, snap.Pending)
	if snap.Failed > 0 {
		fmt.Fprintf(&sb, ", failed=%d", snap.Failed)
	}
	sb.WriteString("\n")
	if snap.Pending > 0 {
		sb.WriteString("in flight:\n")
		for _, e := range snap.Entries {
			if e.Status != statusPending {
				continue
			}
			fmt.Fprintf(&sb, "- [%s] (%s) %s\n", e.ToolCallID, e.SubagentType, e.PromptSummary)
		}
	}
	return sb.String()
}

// stopTool cancels the chat's active orchestration session. It never
// delivers messages itself: the session goroutine observes the
// cancellation and delivers the stopped-confirmation envelope.
type stopTool struct {
	orch *Tool
}

// NewStopTool returns the orchestrator_stop tool bound to the shared
// orchestrator state.
func NewStopTool(orch *Tool) *stopTool {
	return &stopTool{orch: orch}
}

func (s *stopTool) Name() string { return "orchestrator_stop" }

func (s *stopTool) Description() string {
	return `Stop the chat's active orchestration session. The session is cancelled and a stopped confirmation is delivered when it terminates. Use it when the user asks to cancel or abort the running orchestration.`
}

func (s *stopTool) GetOpenAISchema() llms.Tool {
	return emptyPropertiesSchema(s.Name(), s.Description())
}

// ValidateParameters always succeeds: the tool takes no parameters.
func (s *stopTool) ValidateParameters(_ map[string]any) error { return nil }

func (s *stopTool) HasRequestScopedState() bool { return false }

func (s *stopTool) Call(ctx context.Context, _ string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, s.Name(), callResult)
	}()

	chatID, err := chatIDFromRequest(ctx, s.Name())
	if err != nil {
		return "", err
	}

	session, found := s.orch.get(chatID)
	if !found {
		callResult = resultNoSession
		return noSessionText, nil
	}

	// Cancel and ack immediately; the confirmation envelope is the
	// session's to deliver once it unwinds. Cancelling propagates through
	// the whole session context tree: the in-flight LLM call, running
	// delegate_task calls, and their pool task contexts.
	session.cancel()

	s.orch.log.WithInt64("chat_id", chatID).
		WithString("session_id", session.Key).
		WithString("tool", s.Name()).
		Info("stop requested")

	callResult = resultRequested
	return fmt.Sprintf("stop requested for session %s; the stopped confirmation will be delivered when the session terminates", session.Key), nil
}
