package msghandler

import (
	"encoding/json"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/tmc/langchaingo/llms"
)

func TestFilterToolCallMessages(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})

	messages := []*models.Message{
		{Role: "user", Text: "hello"},
		{Role: "assistant", Text: "searching...", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "results are here"},
		{Role: "user", Text: "thanks"},
	}

	filtered := filterToolCallMessages(messages)
	assert.Len(t, filtered, 3)
	assert.Equal(t, "user", filtered[0].Role)
	assert.Equal(t, "assistant", filtered[1].Role)
	assert.Equal(t, "user", filtered[2].Role)
}

func TestFilterToolCallMessages_AllToolCalls(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})
	messages := []*models.Message{
		{Role: "assistant", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
	}

	filtered := filterToolCallMessages(messages)
	assert.Empty(t, filtered)
}

func TestFilterToolCallMessages_PreservesTail(t *testing.T) {
	partsJSON, _ := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})

	allMessages := []*models.Message{
		{Role: "user", Text: "question"},
		{Role: "assistant", Text: "using tool", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "tool result summary"},
		{Role: "user", Text: "follow-up"},
		{Role: "assistant", Text: "another tool call", ToolCalls: json.RawMessage(partsJSON)},
		{Role: "tool", ToolCalls: json.RawMessage(`[{"type":"tool_response"}]`)},
		{Role: "assistant", Text: "final answer"},
	}

	compactionContext := allMessages[:4]
	contextTail := allMessages[4:]

	filteredHead := filterToolCallMessages(compactionContext)

	assert.Len(t, filteredHead, 2)
	assert.Equal(t, "user", filteredHead[0].Role)
	assert.Equal(t, "assistant", filteredHead[1].Role)
	assert.Empty(t, filteredHead[1].ToolCalls)

	assert.Len(t, contextTail, 4)
	assert.Equal(t, "user", contextTail[0].Role)
	assert.NotEmpty(t, contextTail[1].ToolCalls)
	assert.Equal(t, "tool", contextTail[2].Role)
	assert.Equal(t, "assistant", contextTail[3].Role)
}

func TestTrimLeadingToolResponses(t *testing.T) {
	tests := []struct {
		name     string
		input    []*models.Message
		wantLen  int
		wantRole string // first element's role, empty means expect empty slice
	}{
		{
			name:    "nil input returns empty slice",
			input:   nil,
			wantLen: 0,
		},
		{
			name:    "empty slice returns empty slice",
			input:   []*models.Message{},
			wantLen: 0,
		},
		{
			name: "no tool messages returns full slice",
			input: []*models.Message{
				{Role: "user", Text: "hello"},
				{Role: "assistant", Text: "hi"},
				{Role: "user", Text: "bye"},
			},
			wantLen:  3,
			wantRole: "user",
		},
		{
			name: "all tool messages returns empty slice",
			input: []*models.Message{
				{Role: "tool", Text: "result1"},
				{Role: "tool", Text: "result2"},
				{Role: "tool", Text: "result3"},
			},
			wantLen: 0,
		},
		{
			name: "leading tool messages trimmed",
			input: []*models.Message{
				{Role: "tool", Text: "orphan1"},
				{Role: "tool", Text: "orphan2"},
				{Role: "assistant", Text: "response"},
				{Role: "user", Text: "follow-up"},
			},
			wantLen:  2,
			wantRole: "assistant",
		},
		{
			name: "compaction split scenario",
			input: []*models.Message{
				{Role: "tool", Text: ""},
				{Role: "tool", Text: ""},
				{Role: "assistant", Text: "result"},
				{Role: "user", Text: "follow-up"},
			},
			wantLen:  2,
			wantRole: "assistant",
		},
		{
			name:    "single tool message returns empty slice",
			input:   []*models.Message{{Role: "tool", Text: "result"}},
			wantLen: 0,
		},
		{
			name:     "single non-tool message returns it",
			input:    []*models.Message{{Role: "user", Text: "hello"}},
			wantLen:  1,
			wantRole: "user",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := trimLeadingToolResponses(tt.input)

			assert.Len(t, result, tt.wantLen)
			if tt.wantLen > 0 {
				assert.Equal(t, tt.wantRole, result[0].Role)
			} else {
				assert.Empty(t, result)
				assert.NotNil(t, result)
			}
		})
	}
}
