package msghandler

import (
	"encoding/json"

	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

type toolCallViolation struct {
	severity        string
	msg             string
	msgIndex        int
	role            string
	toolCallID      string
	argumentsLength int
}

// inspectToolCallHistory is a pure detection function: no logging, no mutation.
// It returns every tool-call protocol violation found in msgs.
func inspectToolCallHistory(msgs []llms.MessageContent) []toolCallViolation {
	var violations []toolCallViolation

	// unanswered maps tool_call ID -> index of the message where it appeared.
	unanswered := make(map[string]int)

	for i, msg := range msgs {
		switch msg.Role {
		case llms.ChatMessageTypeAI:
			hasToolCall := false
			for _, part := range msg.Parts {
				tc, ok := part.(llms.ToolCall)
				if !ok {
					continue
				}
				hasToolCall = true

				if tc.FunctionCall == nil {
					violations = append(violations, toolCallViolation{
						severity:   "error",
						msg:        "tool_call has nil FunctionCall: reconstructed from storage without a function block; API rejects as 'invalid tool call arguments'",
						msgIndex:   i,
						role:       "assistant",
						toolCallID: tc.ID,
					})
					if tc.ID != "" {
						unanswered[tc.ID] = i
					}
					continue
				}

				if tc.FunctionCall.Name == "" {
					violations = append(violations, toolCallViolation{
						severity:   "error",
						msg:        "tool_call has empty function name: function block reconstructed as zero-value",
						msgIndex:   i,
						role:       "assistant",
						toolCallID: tc.ID,
					})
				}

				if tc.FunctionCall.Arguments == "" {
					violations = append(violations, toolCallViolation{
						severity:        "error",
						msg:             "tool_call has empty arguments string: model emitted no arguments (empty/interrupted stream); API rejects as 'invalid tool call arguments'",
						msgIndex:        i,
						role:            "assistant",
						toolCallID:      tc.ID,
						argumentsLength: 0,
					})
				} else if !json.Valid([]byte(tc.FunctionCall.Arguments)) {
					violations = append(violations, toolCallViolation{
						severity:        "error",
						msg:             "tool_call arguments are not valid JSON: malformed arguments stored verbatim from a prior model response; API rejects as 'invalid tool call arguments'",
						msgIndex:        i,
						role:            "assistant",
						toolCallID:      tc.ID,
						argumentsLength: len(tc.FunctionCall.Arguments),
					})
				}

				if tc.ID != "" {
					unanswered[tc.ID] = i
				}
			}

			if hasToolCall && msg.ReasoningContent == "" {
				violations = append(violations, toolCallViolation{
					severity: "warn",
					msg:      "assistant message with tool_calls has empty ReasoningContent: DeepSeek Reasoner requires reasoning_content in tool-calling assistant messages",
					msgIndex: i,
					role:     "assistant",
				})
			}

		case llms.ChatMessageTypeTool:
			for _, part := range msg.Parts {
				tcr, ok := part.(llms.ToolCallResponse)
				if !ok {
					continue
				}

				if tcr.ToolCallID == "" {
					violations = append(violations, toolCallViolation{
						severity: "error",
						msg:      "tool response has empty ToolCallID: cannot be paired with any tool_call",
						msgIndex: i,
						role:     "tool",
					})
					continue
				}

				_, found := unanswered[tcr.ToolCallID]
				if !found {
					violations = append(violations, toolCallViolation{
						severity:   "error",
						msg:        "tool response has no preceding unmatched tool_call with this ID: orphan tool response (broken pairing or text-only fallback during reconstruction)",
						msgIndex:   i,
						role:       "tool",
						toolCallID: tcr.ToolCallID,
					})
					continue
				}

				delete(unanswered, tcr.ToolCallID)
			}
		}
	}

	for id, idx := range unanswered {
		violations = append(violations, toolCallViolation{
			severity:   "error",
			msg:        "tool_call has no following tool response: orphan tool_call; API rejects as 'insufficient tool messages following tool_calls'",
			msgIndex:   idx,
			role:       "assistant",
			toolCallID: id,
		})
	}

	return violations
}

// sanitizeToolCallHistory returns a copy of msgs in which any assistant
// tool_call whose arguments are non-empty but not valid JSON has its
// arguments replaced with "{}". This prevents the LLM API from rejecting
// the replayed history with "invalid tool call arguments". Pure: does not
// mutate the input slice.
func sanitizeToolCallHistory(msgs []llms.MessageContent) []llms.MessageContent {
	if len(msgs) == 0 {
		return msgs
	}

	out := make([]llms.MessageContent, len(msgs))

	for i, msg := range msgs {
		out[i] = msg

		if msg.Role != llms.ChatMessageTypeAI || len(msg.Parts) == 0 {
			continue
		}

		var partsChanged bool
		parts := make([]llms.ContentPart, len(msg.Parts))

		for j, part := range msg.Parts {
			parts[j] = part

			tc, ok := part.(llms.ToolCall)
			if !ok {
				continue
			}
			if tc.FunctionCall == nil {
				continue
			}
			if tc.FunctionCall.Arguments == "" {
				continue
			}
			if json.Valid([]byte(tc.FunctionCall.Arguments)) {
				continue
			}

			// Invalid JSON arguments: copy the FunctionCall (pointer!)
			// and the ToolCall before mutating.
			fc := *tc.FunctionCall
			fc.Arguments = "{}"
			tc.FunctionCall = &fc
			parts[j] = tc
			partsChanged = true
		}

		if partsChanged {
			out[i].Parts = parts
		}
	}

	return out
}

// validateToolCallHistory inspects msgs and logs each violation with the
// package logger. Called right after ChatMessagesToMessageContents to detect
// tool-call protocol violations before the slice is sent to the LLM API.
func validateToolCallHistory(msgs []llms.MessageContent) {
	violations := inspectToolCallHistory(msgs)
	if len(violations) == 0 {
		return
	}

	logger := logging.GetLogger().
		WithString("component", "msghandler").
		WithString("validation", "tool_call_history")

	for _, v := range violations {
		entry := logger.WithInt("msg_index", v.msgIndex).WithString("role", v.role)
		if v.toolCallID != "" {
			entry = entry.WithString("tool_call_id", v.toolCallID)
		}
		if v.argumentsLength > 0 {
			entry = entry.WithInt("arguments_length", v.argumentsLength)
		}

		switch v.severity {
		case "error":
			entry.Error(v.msg)
		case "warn":
			entry.Warn(v.msg)
		}
	}

	logger.WithInt("violation_count", len(violations)).
		Warn("tool-call history validation found one or more violations")
}
