package aletheia

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	toolstmc "github.com/hornwind/tg-harness/pkg/langchaingo/tools"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// mockTool implements langchainToolCore for testing
type mockTool struct {
	name        string
	description string
	callResult  string
	callError   error
}

func (m *mockTool) Name() string {
	return m.name
}

func (m *mockTool) Description() string {
	return m.description
}

func (m *mockTool) Call(ctx context.Context, input string) (string, error) {
	return m.callResult, m.callError
}

// mockToolWithSchema implements langchainToolWithSchema for testing
type mockToolWithSchema struct {
	mockTool
	schema llms.Tool
}

func (m *mockToolWithSchema) GetOpenAISchema() llms.Tool {
	return m.schema
}

func TestLangchaingoToolAdapter(t *testing.T) {
	tests := []struct {
		name        string
		tool        *mockTool
		input       string
		wantName    string
		wantDesc    string
		wantResult  string
	}{
		{
			name:        "basic adaptation",
			tool:        &mockTool{name: "test_tool", description: "A test tool", callResult: "success"},
			input:       `{"query": "test"}`,
			wantName:    "test_tool",
			wantDesc:    "A test tool",
			wantResult:  "success",
		},
		{
			name:        "empty input",
			tool:        &mockTool{name: "empty_tool", description: "Handles empty input", callResult: "ok"},
			input:       "",
			wantName:    "empty_tool",
			wantDesc:    "Handles empty input",
			wantResult:  "ok",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			adapter := &LangchaingoToolAdapter{Tool: tt.tool}

			// Test Name()
			if got := adapter.Name(); got != tt.wantName {
				t.Errorf("Name() = %q, want %q", got, tt.wantName)
			}

			// Test Description()
			if got := adapter.Description(); got != tt.wantDesc {
				t.Errorf("Description() = %q, want %q", got, tt.wantDesc)
			}

			// Test Call()
			got, err := adapter.Call(context.Background(), tt.input)
			if err != nil {
				t.Errorf("Call() error = %v", err)
			}
			if got != tt.wantResult {
				t.Errorf("Call() = %q, want %q", got, tt.wantResult)
			}

			// Verify it implements toolstmc.Tool interface
			var _ toolstmc.Tool = adapter
		})
	}
}

func TestAdaptTools(t *testing.T) {
	tools := []langchainToolCore{
		&mockTool{name: "tool1", description: "First tool", callResult: "result1"},
		&mockTool{name: "tool2", description: "Second tool", callResult: "result2"},
	}

	adapted := AdaptTools(tools)

	if len(adapted) != len(tools) {
		t.Errorf("AdaptTools() length = %d, want %d", len(adapted), len(tools))
	}

	for i, tool := range adapted {
		if tool.Name() != tools[i].(*mockTool).name {
			t.Errorf("AdaptTools()[%d].Name() = %q, want %q", i, tool.Name(), tools[i].(*mockTool).name)
		}
	}
}

func TestLangchaingoToolAdapter_GetOpenAISchema(t *testing.T) {
	t.Run("returns custom schema when tool implements langchainToolWithSchema", func(t *testing.T) {
		customSchema := llms.Tool{
			Type: "function",
			Function: &llms.FunctionDefinition{
				Name:        "custom_tool",
				Description: "A tool with custom schema",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"thought": map[string]any{
							"type":        "string",
							"description": "A thought parameter",
						},
						"count": map[string]any{
							"type":        "integer",
							"description": "A count parameter",
						},
					},
					"required": []string{"thought"},
				},
			},
		}

		tool := &mockToolWithSchema{
			mockTool: mockTool{name: "custom_tool", description: "A tool with custom schema"},
			schema:   customSchema,
		}

		adapter := &LangchaingoToolAdapter{Tool: tool}
		schema := adapter.GetOpenAISchema()

		assert.Equal(t, "function", schema.Type)
		assert.Equal(t, "custom_tool", schema.Function.Name)

		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok, "Parameters should be map[string]any")
		require.Contains(t, params, "required")
		require.Contains(t, params, "properties")

		required, ok := params["required"].([]string)
		require.True(t, ok, "required should be []string")
		assert.Contains(t, required, "thought")

		props, ok := params["properties"].(map[string]any)
		require.True(t, ok, "properties should be map[string]any")
		assert.Contains(t, props, "thought")
		assert.Contains(t, props, "count")
	})

	t.Run("returns fallback schema when tool does not implement langchainToolWithSchema", func(t *testing.T) {
		tool := &mockTool{name: "simple_tool", description: "A simple tool"}
		adapter := &LangchaingoToolAdapter{Tool: tool}
		schema := adapter.GetOpenAISchema()

		assert.Equal(t, "function", schema.Type)
		assert.Equal(t, "simple_tool", schema.Function.Name)
		assert.Equal(t, "A simple tool", schema.Function.Description)

		// Check fallback schema has "input" parameter
		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok, "Parameters should be map[string]any")
		require.Contains(t, params, "properties")
		require.Contains(t, params, "required")

		props, ok := params["properties"].(map[string]any)
		require.True(t, ok, "properties should be map[string]any")
		assert.Contains(t, props, "input")

		required, ok := params["required"].([]string)
		require.True(t, ok, "required should be []string")
		assert.Contains(t, required, "input")
	})
}

func TestWrapContext(t *testing.T) {
	ctx := context.Background()
	chatID := int64(12345)

	newCtx, requestID := WrapContext(ctx, chatID)

	if requestID == "" {
		t.Error("WrapContext() requestID is empty")
	}

	// Verify the request ID can be extracted from the context
	extractedID, ok := requeststate.GetRequestIDFromContext(newCtx)
	if !ok {
		t.Error("WrapContext() request ID not found in context")
	}
	if extractedID != requestID {
		t.Errorf("WrapContext() context requestID = %q, want %q", extractedID, requestID)
	}
}

// TestGetAllTools verifies tool provider registration and retrieval
func TestGetAllTools(t *testing.T) {
	// Save original provider for cleanup
	originalProvider := currentToolProvider
	defer func() {
		currentToolProvider = originalProvider
	}()

	t.Run("default returns empty slice", func(t *testing.T) {
		resetToolProvider()
		tools := GetAllTools()
		assert.NotNil(t, tools, "GetAllTools should never return nil")
		assert.Empty(t, tools, "Default provider should return empty slice")
	})

	t.Run("custom provider returns expected tools", func(t *testing.T) {
		expectedTools := []toolstmc.Tool{
			&LangchaingoToolAdapter{Tool: &mockTool{name: "custom_tool_1", description: "First custom tool"}},
			&LangchaingoToolAdapter{Tool: &mockTool{name: "custom_tool_2", description: "Second custom tool"}},
		}

		SetToolProvider(func() []toolstmc.Tool {
			return expectedTools
		})

		tools := GetAllTools()
		require.Len(t, tools, 2, "Should return exactly 2 tools")
		assert.Equal(t, "custom_tool_1", tools[0].Name())
		assert.Equal(t, "custom_tool_2", tools[1].Name())
	})

	t.Run("nil provider does not change current provider", func(t *testing.T) {
		// Set a custom provider first
		customProvider := func() []toolstmc.Tool {
			return []toolstmc.Tool{
				&LangchaingoToolAdapter{Tool: &mockTool{name: "existing_tool"}},
			}
		}
		SetToolProvider(customProvider)

		// Try to set nil - should not change current provider
		SetToolProvider(nil)

		tools := GetAllTools()
		require.Len(t, tools, 1, "Nil provider should not change existing provider")
		assert.Equal(t, "existing_tool", tools[0].Name())
	})
}

// TestRequestIDFormat verifies request ID format pattern
func TestRequestIDFormat(t *testing.T) {
	t.Run("format has correct prefix and structure", func(t *testing.T) {
		chatID := int64(9876543210)
		requestID := requeststate.GenerateRequestID(chatID)

		// Verify prefix
		assert.True(t, strings.HasPrefix(requestID, "req_"), "Request ID should start with 'req_'")

		// Verify chatID is included
		assert.Contains(t, requestID, "_", "Request ID should contain underscore separators")
	})

	t.Run("round-trip extraction via GetChatIDFromRequestID", func(t *testing.T) {
		testCases := []struct {
			name   string
			chatID int64
		}{
			{"positive chatID", 1234567890},
			{"negative chatID", -987654321},
			{"zero chatID", 0},
			{"large chatID", 9223372036854775807}, // max int64
		}

		for _, tc := range testCases {
			t.Run(tc.name, func(t *testing.T) {
				requestID := requeststate.GenerateRequestID(tc.chatID)

				// Extract chatID from request ID
				extractedChatID, ok := requeststate.GetChatIDFromRequestID(requestID)

				require.True(t, ok, "GetChatIDFromRequestID should succeed for valid request ID")
				assert.Equal(t, tc.chatID, extractedChatID, "Extracted chatID should match original")
			})
		}
	})

	t.Run("malformed request IDs return false", func(t *testing.T) {
		testCases := []struct {
			name      string
			requestID string
		}{
			{"empty string", ""},
			{"missing prefix", "1234567890_1706918400000000000"},
			{"wrong prefix", "user_1234567890_1706918400000000000"},
			{"missing timestamp", "req_1234567890"},
			{"non-numeric chatID", "req_abc_1706918400000000000"},
			{"only prefix", "req_"},
		}

		for _, tc := range testCases {
			t.Run(tc.name, func(t *testing.T) {
				_, ok := requeststate.GetChatIDFromRequestID(tc.requestID)
				assert.False(t, ok, "GetChatIDFromRequestID should return false for malformed request ID: %s", tc.requestID)
			})
		}
	})
}
