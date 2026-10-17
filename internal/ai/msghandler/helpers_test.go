package msghandler

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// TestExtractReasoningContent tests the extractReasoningContent helper function
func TestExtractReasoningContent(t *testing.T) {
	testCases := []struct {
		name     string
		resp     *llms.ContentResponse
		expected string
	}{
		{
			name:     "nil response returns empty string",
			resp:     nil,
			expected: "",
		},
		{
			name: "empty Choices slice returns empty string",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{},
			},
			expected: "",
		},
		{
			name: "empty ReasoningContent returns empty string",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "Some content",
						ReasoningContent: "",
					},
				},
			},
			expected: "",
		},
		{
			name: "valid ReasoningContent returns reasoning text",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "Some content",
						ReasoningContent: "This is my reasoning process",
					},
				},
			},
			expected: "This is my reasoning process",
		},
		{
			name: "multiple Choices only checks first choice",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "First choice content",
						ReasoningContent: "First reasoning",
					},
					{
						Content:          "Second choice content",
						ReasoningContent: "Second reasoning",
					},
				},
			},
			expected: "First reasoning",
		},
		{
			name: "ReasoningContent with special characters",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "Content",
						ReasoningContent: "Reasoning: 1. Step one\n2. Step two\n3. <special> chars!",
					},
				},
			},
			expected: "Reasoning: 1. Step one\n2. Step two\n3. <special> chars!",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result := extractReasoningContent(tc.resp)
			assert.Equal(t, tc.expected, result, "extractReasoningContent(%+v) should return %q", tc.resp, tc.expected)
		})
	}
}

// TestExtractReasoningContent_Safety tests that extractReasoningContent handles edge cases safely
func TestExtractReasoningContent_Safety(t *testing.T) {
	t.Run("nil response does not panic", func(t *testing.T) {
		// This should not panic
		result := extractReasoningContent(nil)
		assert.Equal(t, "", result)
	})

	t.Run("nil Choices slice does not panic", func(t *testing.T) {
		resp := &llms.ContentResponse{
			Choices: nil,
		}
		// This should not panic
		result := extractReasoningContent(resp)
		assert.Equal(t, "", result)
	})

	t.Run("nil first choice panics (documented behavior)", func(t *testing.T) {
		resp := &llms.ContentResponse{
			Choices: []*llms.ContentChoice{nil},
		}
		// This documents that nil first choice will panic
		// Real-world LLM responses should not contain nil choices
		assert.Panics(t, func() {
			_ = extractReasoningContent(resp)
		})
	})
}

func TestToolCallRoundTrip(t *testing.T) {
	config.SetConfig(&config.Config{CharacterName: "TestBot"})

	tests := []struct {
		name string
		mc   llms.MessageContent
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
		},
		{
			name: "assistant with multiple tool calls",
			mc: llms.MessageContent{
				Role: llms.ChatMessageTypeAI,
				Parts: []llms.ContentPart{
					llms.ToolCall{
						ID:           "call_1",
						Type:         "function",
						FunctionCall: &llms.FunctionCall{Name: "search", Arguments: `{}`},
					},
					llms.ToolCall{
						ID:           "call_2",
						Type:         "function",
						FunctionCall: &llms.FunctionCall{Name: "read_file", Arguments: `{"path":"/tmp/x"}`},
					},
				},
			},
		},
		{
			name: "tool response",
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
		},
		{
			name: "text-only assistant with reasoning",
			mc: llms.MessageContent{
				Role:             llms.ChatMessageTypeAI,
				Parts:            []llms.ContentPart{llms.TextPart("response")},
				ReasoningContent: "thinking deeply",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Step 1: MessageContent -> Message (storage via bboltstor)
			modelMsg := bboltstor.MessageContentToModel(tt.mc, "testuser")

			// Step 2: Message -> ChatMessage (retrieval via bboltstor)
			chatMsg := bboltstor.ModelToLangchain(modelMsg)

			// Step 3: ChatMessage -> MessageContent (API call prep via msghandler)
			resultContents := ChatMessagesToMessageContents([]llms.ChatMessage{chatMsg})
			require.Len(t, resultContents, 1)
			resultMC := resultContents[0]

			// Verify role preserved (exact match for AI and tool roles)
			assert.Equal(t, tt.mc.Role, resultMC.Role)

			// Verify text content is present (enriched with metadata, so check contains)
			var originalText string
			for _, p := range tt.mc.Parts {
				if tc, ok := p.(llms.TextContent); ok {
					originalText += tc.Text
				}
			}
			if originalText != "" {
				var resultText string
				for _, p := range resultMC.Parts {
					if tc, ok := p.(llms.TextContent); ok {
						resultText += tc.Text
					}
				}
				assert.Contains(t, resultText, strings.TrimSpace(originalText),
					"original text must be present in result (may be enriched with metadata)")
			}

			// Verify ReasoningContent preserved for assistant messages
			if tt.mc.Role == llms.ChatMessageTypeAI {
				assert.Equal(t, tt.mc.ReasoningContent, resultMC.ReasoningContent,
					"ReasoningContent must survive full round-trip")
			}

			// Verify tool calls preserved
			var originalToolCalls []llms.ToolCall
			for _, p := range tt.mc.Parts {
				if tc, ok := p.(llms.ToolCall); ok {
					originalToolCalls = append(originalToolCalls, tc)
				}
			}
			var resultToolCalls []llms.ToolCall
			for _, p := range resultMC.Parts {
				if tc, ok := p.(llms.ToolCall); ok {
					resultToolCalls = append(resultToolCalls, tc)
				}
			}
			assert.Len(t, resultToolCalls, len(originalToolCalls))
			for i, tc := range originalToolCalls {
				assert.Equal(t, tc.ID, resultToolCalls[i].ID)
				assert.Equal(t, tc.FunctionCall.Name, resultToolCalls[i].FunctionCall.Name)
			}

			// Verify tool responses preserved (only ToolCallID and Content, NOT Name)
			var originalResponses []llms.ToolCallResponse
			for _, p := range tt.mc.Parts {
				if tcr, ok := p.(llms.ToolCallResponse); ok {
					originalResponses = append(originalResponses, tcr)
				}
			}
			var resultResponses []llms.ToolCallResponse
			for _, p := range resultMC.Parts {
				if tcr, ok := p.(llms.ToolCallResponse); ok {
					resultResponses = append(resultResponses, tcr)
				}
			}
			assert.Len(t, resultResponses, len(originalResponses))
			for i, tcr := range originalResponses {
				assert.Equal(t, tcr.ToolCallID, resultResponses[i].ToolCallID)
				assert.Equal(t, tcr.Content, resultResponses[i].Content)
				// Name is NOT asserted: ToolChatMessage has no Name field
			}
		})
	}
}

func TestDeepToolCallChainRoundTrip(t *testing.T) {
	config.SetConfig(&config.Config{CharacterName: "TestBot"})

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

	// Full round-trip: MessageContent -> Model -> ChatMessage -> MessageContent
	var modelMsgs []models.Message
	for _, mc := range chain {
		modelMsgs = append(modelMsgs, *bboltstor.MessageContentToModel(mc, "bot"))
	}

	chatMsgs := make([]llms.ChatMessage, len(modelMsgs))
	for i := range modelMsgs {
		chatMsgs[i] = bboltstor.ModelToLangchain(&modelMsgs[i])
	}
	resultContents := ChatMessagesToMessageContents(chatMsgs)

	require.Len(t, resultContents, len(chain))

	for i := 0; i < len(chain); i += 2 {
		assistantMC := resultContents[i]
		assert.Equal(t, llms.ChatMessageTypeAI, assistantMC.Role)

		var toolCallID string
		for _, p := range assistantMC.Parts {
			if tc, ok := p.(llms.ToolCall); ok {
				toolCallID = tc.ID
			}
		}
		require.NotEmpty(t, toolCallID)

		toolMC := resultContents[i+1]
		assert.Equal(t, llms.ChatMessageTypeTool, toolMC.Role)
		for _, p := range toolMC.Parts {
			if tcr, ok := p.(llms.ToolCallResponse); ok {
				assert.Equal(t, toolCallID, tcr.ToolCallID)
			}
		}

		assert.NotEmpty(t, assistantMC.ReasoningContent,
			"ReasoningContent must survive for every assistant message in chain, index %d", i)
	}
}

func TestPipelineConsistency_FullPipeline(t *testing.T) {
	config.SetConfig(&config.Config{CharacterName: "TestBot"})

	partsJSON, err := json.Marshal([]llms.ContentPart{
		llms.ToolCall{ID: "call_1", Type: "function", FunctionCall: &llms.FunctionCall{Name: "test", Arguments: `{}`}},
	})
	require.NoError(t, err)

	msg := &models.Message{
		Role:             "assistant",
		Text:             "text",
		ToolCalls:        json.RawMessage(partsJSON),
		ReasoningContent: "reasoning",
	}

	chatMsg := bboltstor.ModelToLangchain(msg)
	mc := ChatMessagesToMessageContents([]llms.ChatMessage{chatMsg})

	require.Len(t, mc, 1)
	assert.Equal(t, llms.ChatMessageTypeAI, mc[0].Role)
	assert.Equal(t, "reasoning", mc[0].ReasoningContent)

	countToolCalls := func(mc llms.MessageContent) int {
		count := 0
		for _, p := range mc.Parts {
			if _, ok := p.(llms.ToolCall); ok {
				count++
			}
		}
		return count
	}
	assert.Equal(t, 1, countToolCalls(mc[0]))
}
