package msghandler

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func aiMsgWithToolCall(id string, fc *llms.FunctionCall, reasoning string) llms.MessageContent {
	return llms.MessageContent{
		Role: llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{
			llms.ToolCall{
				ID:           id,
				Type:         "function",
				FunctionCall: fc,
			},
		},
		ReasoningContent: reasoning,
	}
}

func toolMsg(id string) llms.MessageContent {
	return llms.MessageContent{
		Role: llms.ChatMessageTypeTool,
		Parts: []llms.ContentPart{
			llms.ToolCallResponse{
				ToolCallID: id,
				Name:       "some_tool",
				Content:    "result",
			},
		},
	}
}

func fc(name, args string) *llms.FunctionCall {
	return &llms.FunctionCall{Name: name, Arguments: args}
}

func findViolations(violations []toolCallViolation, severity string) []toolCallViolation {
	var result []toolCallViolation
	for _, v := range violations {
		if v.severity == severity {
			result = append(result, v)
		}
	}
	return result
}

func TestInspectToolCallHistory_NilFunctionCall(t *testing.T) {
	msgs := []llms.MessageContent{
		aiMsgWithToolCall("call_1", nil, "reasoning"),
	}

	violations := inspectToolCallHistory(msgs)
	errors := findViolations(violations, "error")
	// Two errors: nil FunctionCall + orphan tool_call (no following response)
	require.Len(t, errors, 2)
	var foundNilFC, foundOrphan bool
	for _, e := range errors {
		if strings.Contains(e.msg, "nil FunctionCall") {
			foundNilFC = true
		}
		if strings.Contains(e.msg, "no following tool response") {
			foundOrphan = true
		}
	}
	assert.True(t, foundNilFC, "should detect nil FunctionCall")
	assert.True(t, foundOrphan, "should also detect orphan tool_call")
}

func TestInspectToolCallHistory_EmptyName(t *testing.T) {
	msgs := []llms.MessageContent{
		aiMsgWithToolCall("call_1", fc("", `{"x":1}`), "reasoning"),
		toolMsg("call_1"),
	}

	violations := inspectToolCallHistory(msgs)
	errors := findViolations(violations, "error")
	require.Len(t, errors, 1)
	assert.Contains(t, errors[0].msg, "empty function name")
}

func TestInspectToolCallHistory_EmptyArguments(t *testing.T) {
	msgs := []llms.MessageContent{
		aiMsgWithToolCall("call_1", fc("search", ""), "reasoning"),
		toolMsg("call_1"),
	}

	violations := inspectToolCallHistory(msgs)
	errors := findViolations(violations, "error")
	require.Len(t, errors, 1)
	assert.Contains(t, errors[0].msg, "empty arguments")
	assert.Equal(t, 0, errors[0].argumentsLength)
}

func TestInspectToolCallHistory_InvalidJSONArguments(t *testing.T) {
	msgs := []llms.MessageContent{
		aiMsgWithToolCall("call_1", fc("search", "{not json"), "reasoning"),
		toolMsg("call_1"),
	}

	violations := inspectToolCallHistory(msgs)
	errors := findViolations(violations, "error")
	require.Len(t, errors, 1)
	assert.Contains(t, errors[0].msg, "not valid JSON")
	assert.Equal(t, len("{not json"), errors[0].argumentsLength)
}

func TestInspectToolCallHistory_ValidArguments_NoViolation(t *testing.T) {
	validArgs := []string{`{}`, `{"x":1}`}
	for _, args := range validArgs {
		t.Run(args, func(t *testing.T) {
			msgs := []llms.MessageContent{
				aiMsgWithToolCall("call_1", fc("search", args), "reasoning"),
				toolMsg("call_1"),
			}

			violations := inspectToolCallHistory(msgs)
			for _, v := range violations {
				assert.NotContains(t, v.msg, "arguments",
					"no arguments-related violation for valid JSON: %s", v.msg)
			}
		})
	}
}

func TestInspectToolCallHistory_OrphanToolCall(t *testing.T) {
	msgs := []llms.MessageContent{
		aiMsgWithToolCall("call_orphan", fc("search", `{}`), "reasoning"),
	}

	violations := inspectToolCallHistory(msgs)
	errors := findViolations(violations, "error")
	require.Len(t, errors, 1)
	assert.Contains(t, errors[0].msg, "no following tool response")
	assert.Equal(t, "call_orphan", errors[0].toolCallID)
}

func TestInspectToolCallHistory_OrphanToolResponse(t *testing.T) {
	msgs := []llms.MessageContent{
		toolMsg("call_unmatched"),
	}

	violations := inspectToolCallHistory(msgs)
	errors := findViolations(violations, "error")
	require.Len(t, errors, 1)
	assert.Contains(t, errors[0].msg, "no preceding unmatched tool_call")
	assert.Equal(t, "call_unmatched", errors[0].toolCallID)
}

func TestInspectToolCallHistory_EmptyToolCallIDInResponse(t *testing.T) {
	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{
					ToolCallID: "",
					Name:       "some_tool",
					Content:    "result",
				},
			},
		},
	}

	violations := inspectToolCallHistory(msgs)
	errors := findViolations(violations, "error")
	require.Len(t, errors, 1)
	assert.Contains(t, errors[0].msg, "empty ToolCallID")
}

func TestInspectToolCallHistory_EmptyReasoningContent_Warn(t *testing.T) {
	msgs := []llms.MessageContent{
		aiMsgWithToolCall("call_1", fc("search", `{}`), ""),
		toolMsg("call_1"),
	}

	violations := inspectToolCallHistory(msgs)
	warnings := findViolations(violations, "warn")
	require.Len(t, warnings, 1)
	assert.Contains(t, warnings[0].msg, "empty ReasoningContent")

	// No errors when args are valid and response is present
	errors := findViolations(violations, "error")
	assert.Empty(t, errors)
}

func TestInspectToolCallHistory_FullyValidSequence(t *testing.T) {
	msgs := []llms.MessageContent{
		aiMsgWithToolCall("call_1", fc("search", `{"query":"test"}`), "I should search"),
		toolMsg("call_1"),
	}

	violations := inspectToolCallHistory(msgs)
	assert.Empty(t, violations)
}

func TestInspectToolCallHistory_MultipleToolCallsValid(t *testing.T) {
	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{ID: "call_a", Type: "function", FunctionCall: fc("search", `{"q":"a"}`)},
				llms.ToolCall{ID: "call_b", Type: "function", FunctionCall: fc("read", `{"f":"x"}`)},
			},
			ReasoningContent: "need two tools",
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "call_a", Name: "search", Content: "result a"},
			},
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "call_b", Name: "read", Content: "file content"},
			},
		},
	}

	violations := inspectToolCallHistory(msgs)
	assert.Empty(t, violations)
}

func TestInspectToolCallHistory_NilInput(t *testing.T) {
	violations := inspectToolCallHistory(nil)
	assert.Empty(t, violations)
}

func TestInspectToolCallHistory_ViolationRolesAndFields(t *testing.T) {
	msgs := []llms.MessageContent{
		aiMsgWithToolCall("", fc("search", `{not json`), ""),
	}

	violations := inspectToolCallHistory(msgs)
	require.NotEmpty(t, violations)

	for _, v := range violations {
		assert.NotEmpty(t, v.severity)
		assert.NotEmpty(t, v.msg)
		assert.True(t, strings.Contains(v.severity, "error") || strings.Contains(v.severity, "warn"))
	}
}
