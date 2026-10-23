package bboltstor

import (
	"encoding/json"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func init() {
	// Ensure config is available for ModelToLangchain which calls
	// utils.MessageToStringWithMeta -> config.GetConfig().CharacterName
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
	})
}

func TestMessageContentToModel_ToolCalls(t *testing.T) {
	tests := []struct {
		name                string
		mc                  llms.MessageContent
		expectRole          string
		expectText          string
		expectToolCalls     bool
		expectReasoning     string
	}{
		{
			name: "assistant with single tool call and reasoning",
			mc: llms.MessageContent{
				Role: llms.ChatMessageTypeAI,
				Parts: []llms.ContentPart{
					llms.TextPart("searching..."),
					llms.ToolCall{
						ID:   "call_abc",
						Type: "function",
						FunctionCall: &llms.FunctionCall{
							Name:      "web_search",
							Arguments: `{"query":"test"}`,
						},
					},
				},
				ReasoningContent: "I should search for this",
			},
			expectRole:      "assistant",
			expectText:      "searching...",
			expectToolCalls: true,
			expectReasoning: "I should search for this",
		},
		{
			name: "assistant with multiple tool calls",
			mc: llms.MessageContent{
				Role: llms.ChatMessageTypeAI,
				Parts: []llms.ContentPart{
					llms.ToolCall{
						ID:   "call_1",
						Type: "function",
						FunctionCall: &llms.FunctionCall{Name: "search", Arguments: `{}`},
					},
					llms.ToolCall{
						ID:   "call_2",
						Type: "function",
						FunctionCall: &llms.FunctionCall{Name: "read_file", Arguments: `{"path":"/tmp/x"}`},
					},
				},
			},
			expectRole:      "assistant",
			expectText:      "",
			expectToolCalls: true,
		},
		{
			name: "tool response preserves ToolCallResponse in ToolCalls JSON",
			mc: llms.MessageContent{
				Role: llms.ChatMessageTypeTool,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: "call_abc",
						Name:       "web_search",
						Content:    "search results here",
					},
				},
			},
			expectRole:      "tool",
			expectText:      "",
			expectToolCalls: true,
		},
		{
			name: "text-only user message has no ToolCalls",
			mc: llms.MessageContent{
				Role:  llms.ChatMessageTypeHuman,
				Parts: []llms.ContentPart{llms.TextPart("hello")},
			},
			expectRole:      "user",
			expectText:      "hello",
			expectToolCalls: false,
		},
		{
			name: "assistant text-only with reasoning",
			mc: llms.MessageContent{
				Role:             llms.ChatMessageTypeAI,
				Parts:            []llms.ContentPart{llms.TextPart("response")},
				ReasoningContent: "thinking deeply",
			},
			expectRole:      "assistant",
			expectText:      "response",
			expectToolCalls: false,
			expectReasoning: "thinking deeply",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			modelMsg := MessageContentToModel(tt.mc, "testuser")
			require.NotNil(t, modelMsg)

			assert.Equal(t, tt.expectRole, modelMsg.Role)
			assert.Equal(t, tt.expectText, modelMsg.Text)
			assert.Equal(t, tt.expectReasoning, modelMsg.ReasoningContent)

			if tt.expectToolCalls {
				assert.NotEmpty(t, modelMsg.ToolCalls, "expected ToolCalls JSON to be non-empty")
			} else {
				assert.Nil(t, modelMsg.ToolCalls)
			}
		})
	}
}

func TestModelToLangchain_ToolCalls(t *testing.T) {
	t.Run("assistant with tool calls returns AIChatMessage with ToolCalls", func(t *testing.T) {
		partsJSON, err := json.Marshal([]llms.ContentPart{
			llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "search", Arguments: `{}`}},
			llms.ToolCall{ID: "call_2", Type: "function", FunctionCall: &llms.FunctionCall{Name: "read", Arguments: `{}`}},
		})
		require.NoError(t, err)

		msg := &models.Message{
			Role:             "assistant",
			Text:             "using tools",
			ToolCalls:        json.RawMessage(partsJSON),
			ReasoningContent: "reasoning here",
		}

		result := ModelToLangchain(msg)
		require.NotNil(t, result)

		aiMsg, ok := result.(llms.AIChatMessage)
		require.True(t, ok)
		assert.Len(t, aiMsg.ToolCalls, 2)
		assert.Equal(t, "call_1", aiMsg.ToolCalls[0].ID)
		assert.Equal(t, "search", aiMsg.ToolCalls[0].FunctionCall.Name)
		assert.Equal(t, "call_2", aiMsg.ToolCalls[1].ID)
		assert.Equal(t, "read", aiMsg.ToolCalls[1].FunctionCall.Name)
		assert.Equal(t, "reasoning here", aiMsg.ReasoningContent)
	})

	t.Run("tool response returns ToolChatMessage with ID and Content", func(t *testing.T) {
		partsJSON, err := json.Marshal([]llms.ContentPart{
			llms.ToolCallResponse{ToolCallID: "call_abc", Name: "search", Content: "results"},
		})
		require.NoError(t, err)

		msg := &models.Message{
			Role:      "tool",
			ToolCalls: json.RawMessage(partsJSON),
		}

		result := ModelToLangchain(msg)
		require.NotNil(t, result)

		toolMsg, ok := result.(llms.ToolChatMessage)
		require.True(t, ok)
		assert.Equal(t, "call_abc", toolMsg.ID)
		assert.Equal(t, "results", toolMsg.Content)
	})

	t.Run("text-only assistant returns AIChatMessage without ToolCalls", func(t *testing.T) {
		msg := &models.Message{
			Role:             "assistant",
			Text:             "just a response",
			ReasoningContent: "some reasoning",
		}

		result := ModelToLangchain(msg)
		require.NotNil(t, result)

		aiMsg, ok := result.(llms.AIChatMessage)
		require.True(t, ok)
		assert.Empty(t, aiMsg.ToolCalls)
		assert.Equal(t, "some reasoning", aiMsg.ReasoningContent)
	})
}

func TestBackwardCompatibility(t *testing.T) {
	oldJSON := `{"id":1,"username":"user","role":"user","text":"hello","instructions":"","related_message":"","timestamp":"Mon, 02 Jan 2006 15:04:05 -0700"}`

	var msg models.Message
	err := json.Unmarshal([]byte(oldJSON), &msg)
	require.NoError(t, err)

	assert.Equal(t, "user", msg.Role)
	assert.Equal(t, "hello", msg.Text)
	assert.Nil(t, msg.ToolCalls)
	assert.Empty(t, msg.ReasoningContent)

	chatMsg := ModelToLangchain(&msg)
	assert.NotNil(t, chatMsg)
	assert.Equal(t, llms.ChatMessageTypeGeneric, chatMsg.GetType())
}

func TestModelToLangchain_CorruptToolCalls(t *testing.T) {
	msg := &models.Message{
		Role:             "assistant",
		Text:             "I was trying to search",
		ToolCalls:        json.RawMessage(`{invalid json}`),
		ReasoningContent: "some reasoning",
	}

	result := ModelToLangchain(msg)
	require.NotNil(t, result)

	aiMsg, ok := result.(llms.AIChatMessage)
	require.True(t, ok, "corrupt ToolCalls should fall back to text-only AIChatMessage")
	assert.Empty(t, aiMsg.ToolCalls)
	assert.Contains(t, aiMsg.Content, "I was trying to search")
	assert.Equal(t, "some reasoning", aiMsg.ReasoningContent)
}

func TestDeepToolCallChain_StorageRetrieval(t *testing.T) {
	chain := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{ID: "r1_call", Type: "function", FunctionCall: &llms.FunctionCall{Name: "search", Arguments: `{"q":"a"}`}},
			},
			ReasoningContent: "round 1 reasoning",
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "r1_call", Name: "search", Content: "result 1"},
			},
		},
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{ID: "r2_call", Type: "function", FunctionCall: &llms.FunctionCall{Name: "read", Arguments: `{"f":"x"}`}},
			},
			ReasoningContent: "round 2 reasoning",
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "r2_call", Name: "read", Content: "file contents"},
			},
		},
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.ToolCall{ID: "r3_call", Type: "function", FunctionCall: &llms.FunctionCall{Name: "calc", Arguments: `{}`}},
			},
			ReasoningContent: "round 3 reasoning",
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{ToolCallID: "r3_call", Name: "calc", Content: "42"},
			},
		},
	}

	// Step 1: Convert MessageContent -> Model (storage layer)
	var modelMsgs []models.Message
	for _, mc := range chain {
		modelMsgs = append(modelMsgs, *MessageContentToModel(mc, "bot"))
	}

	// Verify storage: role, ToolCalls JSON, ReasoningContent
	for i := 0; i < len(chain); i += 2 {
		idx := i
		assert.Equal(t, "assistant", modelMsgs[idx].Role)
		assert.NotEmpty(t, modelMsgs[idx].ToolCalls, "assistant at index %d must have ToolCalls", idx)
		assert.NotEmpty(t, modelMsgs[idx].ReasoningContent, "assistant at index %d must have ReasoningContent", idx)

		// Verify the tool call ID is in the stored ToolCalls JSON
		parts, err := unmarshalToolCalls(modelMsgs[idx].ToolCalls)
		require.NoError(t, err)
		require.NotEmpty(t, parts)
		tc, ok := parts[0].(llms.ToolCall)
		require.True(t, ok)
		assert.Equal(t, chain[idx].Parts[0].(llms.ToolCall).ID, tc.ID)

		// Verify tool response message
		toolIdx := i + 1
		assert.Equal(t, "tool", modelMsgs[toolIdx].Role)
		assert.NotEmpty(t, modelMsgs[toolIdx].ToolCalls, "tool at index %d must have ToolCalls", toolIdx)
	}

	// Step 2: Convert Model -> ChatMessage (retrieval layer)
	chatMsgs := make([]llms.ChatMessage, len(modelMsgs))
	for i := range modelMsgs {
		chatMsgs[i] = ModelToLangchain(&modelMsgs[i])
	}

	// Verify retrieval: correct types and IDs
	for i := 0; i < len(chain); i += 2 {
		aiMsg, ok := chatMsgs[i].(llms.AIChatMessage)
		require.True(t, ok, "expected AIChatMessage at index %d", i)
		assert.NotEmpty(t, aiMsg.ToolCalls)
		assert.Equal(t, chain[i].Parts[0].(llms.ToolCall).ID, aiMsg.ToolCalls[0].ID)
		assert.Equal(t, chain[i].ReasoningContent, aiMsg.ReasoningContent)

		toolMsg, ok := chatMsgs[i+1].(llms.ToolChatMessage)
		require.True(t, ok, "expected ToolChatMessage at index %d", i+1)
		assert.Equal(t, chain[i+1].Parts[0].(llms.ToolCallResponse).ToolCallID, toolMsg.ID)
	}
}
