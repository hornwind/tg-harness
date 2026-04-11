package agenttool

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

// mockSchemaProvider implements toolSchemaProvider for testing
type mockSchemaProvider struct {
	tools      []llms.Tool
	callResult interface{}
	callError  error
	repo       models.Repository
}

func (m *mockSchemaProvider) GetRepository() models.Repository { return m.repo }

func (m *mockSchemaProvider) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	if m.tools == nil {
		return []llms.Tool{}
	}
	// Simple filter: exclude tools by name
	excludeMap := make(map[string]bool)
	for _, name := range excludeTools {
		excludeMap[name] = true
	}
	var result []llms.Tool
	for _, tool := range m.tools {
		if !excludeMap[tool.Function.Name] {
			result = append(result, tool)
		}
	}
	return result
}

func (m *mockSchemaProvider) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	return m.callResult, m.callError
}

func TestNewAgentTool(t *testing.T) {
	t.Run("creates tool with executor", func(t *testing.T) {
		mock := &mockSchemaProvider{}
		tool := NewAgentTool(mock)

		assert.NotNil(t, tool)
		assert.Equal(t, mock, tool.executor)
	})
}

func TestAgentTool_Name(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})
	assert.Equal(t, "Agent", tool.Name())
}

func TestAgentTool_Description(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})
	desc := tool.Description()

	assert.NotEmpty(t, desc)
	assert.Contains(t, desc, "sub-agent")
	assert.Contains(t, desc, "complex")
}

func TestAgentTool_GetOpenAISchema(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	assert.NotNil(t, schema.Function)
	assert.Equal(t, "Agent", schema.Function.Name)
	assert.NotEmpty(t, schema.Function.Description)

	// Verify parameters structure
	params, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])

	properties, ok := params["properties"].(map[string]interface{})
	require.True(t, ok)

	// Check required parameter: prompt
	_, hasPrompt := properties["prompt"]
	assert.True(t, hasPrompt, "schema should have 'prompt' property")

	// Check optional parameter: subagent_type
	_, hasSubagentType := properties["subagent_type"]
	assert.True(t, hasSubagentType, "schema should have 'subagent_type' property")

	// Check that tools and timeout are NOT in schema (moved to package-level vars)
	_, hasTools := properties["tools"]
	assert.False(t, hasTools, "schema should NOT have 'tools' property (moved to package vars)")

	_, hasTimeout := properties["timeout"]
	assert.False(t, hasTimeout, "schema should NOT have 'timeout' property (moved to package vars)")

	// Check required fields
	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Contains(t, required, "prompt")
}

func TestAgentTool_ValidateParameters(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})

	tests := []struct {
		name    string
		params  map[string]interface{}
		wantErr bool
		errMsg  string
	}{
		{
			name: "valid minimal params",
			params: map[string]interface{}{
				"prompt": "Do something",
			},
			wantErr: false,
		},
		{
			name: "valid with extra params (ignored)",
			params: map[string]interface{}{
				"prompt":  "Do something",
				"tools":   []interface{}{"tool1", "tool2"},
				"timeout": "5m",
			},
			wantErr: false,
		},
		{
			name:    "missing prompt",
			params:  map[string]interface{}{},
			wantErr: true,
			errMsg:  "prompt is required",
		},
		{
			name: "empty prompt",
			params: map[string]interface{}{
				"prompt": "",
			},
			wantErr: true,
			errMsg:  "prompt is required",
		},
		{
			name: "prompt not string",
			params: map[string]interface{}{
				"prompt": 123,
			},
			wantErr: true,
			errMsg:  "prompt is required",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)

			if tt.wantErr {
				assert.Error(t, err)
				if tt.errMsg != "" {
					assert.Contains(t, err.Error(), tt.errMsg)
				}
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestAgentTool_HasRequestScopedState(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})
	assert.False(t, tool.HasRequestScopedState())
}

func TestAgentTool_Call_InvalidJSON(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})

	result, err := tool.Call(context.Background(), "not valid json")

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "invalid JSON input")
	assert.Empty(t, result)
}

func TestAgentTool_Call_MissingPrompt(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})

	result, err := tool.Call(context.Background(), `{"tools": ["tool1"]}`)

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "prompt is required")
	assert.Empty(t, result)
}

func TestAgentTool_GetFilteredToolSchemas(t *testing.T) {
	t.Run("filters excluded tools", func(t *testing.T) {
		mock := &mockSchemaProvider{
			tools: []llms.Tool{
				{Type: "function", Function: &llms.FunctionDefinition{Name: "Task"}},
				{Type: "function", Function: &llms.FunctionDefinition{Name: "aletheia"}},
				{Type: "function", Function: &llms.FunctionDefinition{Name: "other_tool"}},
			},
		}

		filtered := mock.GetFilteredToolSchemas("Task", "aletheia")

		assert.Len(t, filtered, 1)
		assert.Equal(t, "other_tool", filtered[0].Function.Name)
	})

	t.Run("returns all when no exclusions", func(t *testing.T) {
		mock := &mockSchemaProvider{
			tools: []llms.Tool{
				{Type: "function", Function: &llms.FunctionDefinition{Name: "tool1"}},
				{Type: "function", Function: &llms.FunctionDefinition{Name: "tool2"}},
			},
		}

		filtered := mock.GetFilteredToolSchemas()

		assert.Len(t, filtered, 2)
	})
}

func TestAgentInput_Structure(t *testing.T) {
	input := AgentInput{
		Prompt:       "Test prompt",
		SubagentType: "agent-critic",
	}

	assert.Equal(t, "Test prompt", input.Prompt)
	assert.Equal(t, "agent-critic", input.SubagentType)
}

func TestPackageDefaults(t *testing.T) {
	// Verify package-level defaults are reasonable
	assert.Equal(t, 20*time.Minute, defaultTimeout)
	assert.Equal(t, 25, maxIterations)
	assert.Contains(t, excludedTools, "Agent")
	assert.Contains(t, excludedTools, "aletheia_solve")
	assert.NotEmpty(t, defaultSystemPrompt)
}

// Test interface compliance
func TestAgentTool_InterfaceCompliance(t *testing.T) {
	// This test ensures agentTool implements the expected interfaces
	// The compile-time check at the top of agenttool.go handles this,
	// but we add this test for documentation purposes.

	tool := NewAgentTool(&mockSchemaProvider{})

	// Verify langchainToolCore interface methods exist and work
	_ = tool.Name()
	_ = tool.Description()
	_, _ = tool.Call(context.Background(), `{"prompt": "test"}`)

	// Verify GetOpenAISchema
	schema := tool.GetOpenAISchema()
	assert.NotNil(t, schema.Function)
}

// Test error handling with mock executor
func TestAgentTool_Call_WithMockExecutor(t *testing.T) {
	t.Run("handles tool schema provider", func(t *testing.T) {
		mock := &mockSchemaProvider{
			tools: []llms.Tool{
				{Type: "function", Function: &llms.FunctionDefinition{Name: "test_tool"}},
			},
		}

		_ = NewAgentTool(mock) // Verify construction works

		// Just verify the tool can be created and schema filtering works
		filtered := mock.GetFilteredToolSchemas("Task", "aletheia", "image_generation")
		assert.Len(t, filtered, 1)
		assert.Equal(t, "test_tool", filtered[0].Function.Name)
	})
}

// ---------------------------------------------------------------------------
// fork_context tests
// ---------------------------------------------------------------------------

// mockContextBucket implements models.ContextBucket for testing.
type mockContextBucket struct {
	data     map[string][]byte
	messages []*models.Message
	getErr   error // error to return from Get
	ctxErr   error // error to return from GetCurrentContext
}

func (m *mockContextBucket) CreateNestedBucket(string) error                      { return nil }
func (m *mockContextBucket) StoreMessages(string, []models.Message) error         { return nil }
func (m *mockContextBucket) StoreAndSwitchContext(string, []*models.Message) error { return nil }
func (m *mockContextBucket) GetLastMessage(string) (*models.Message, error)       { return nil, nil }
func (m *mockContextBucket) ShrinkTo(string, int) error                           { return nil }
func (m *mockContextBucket) Set(string, []byte) error                             { return nil }

func (m *mockContextBucket) Get(key string) ([]byte, error) {
	if m.getErr != nil {
		return nil, m.getErr
	}
	if m.data == nil {
		return nil, fmt.Errorf("key not found: %s", key)
	}
	v, ok := m.data[key]
	if !ok {
		return nil, fmt.Errorf("key not found: %s", key)
	}
	return v, nil
}

func (m *mockContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	if m.ctxErr != nil {
		return nil, m.ctxErr
	}
	return m.messages, nil
}

// mockRepo implements models.Repository for testing.
type mockRepo struct {
	bucket    models.ContextBucket
	getBktErr error
}

func (m *mockRepo) CreateBucket(string) error     { return nil }
func (m *mockRepo) DeleteBucket(string) error     { return nil }
func (m *mockRepo) InitContextBucket(string) error { return nil }
func (m *mockRepo) GetRunBucket(string) (models.RunBucket, error) {
	return nil, nil
}
func (m *mockRepo) GetBuckets() ([]string, error)  { return nil, nil }
func (m *mockRepo) GetTgBuckets() ([]string, error) { return nil, nil }
func (m *mockRepo) Close()                          {}

func (m *mockRepo) GetCtxBucket(string) (models.ContextBucket, error) {
	if m.getBktErr != nil {
		return nil, m.getBktErr
	}
	return m.bucket, nil
}

// contextWithChatID creates a context.Context with a valid requestID
// from which GetChatIDFromContext can extract the given chatID.
func contextWithChatID(chatID int64) context.Context {
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

func TestAgentTool_GetOpenAISchema_ForkContext(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})
	schema := tool.GetOpenAISchema()

	params, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok)

	properties, ok := params["properties"].(map[string]interface{})
	require.True(t, ok)

	forkContext, hasForkContext := properties["fork_context"]
	assert.True(t, hasForkContext, "schema should have 'fork_context' property")

	fcProps, ok := forkContext.(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "boolean", fcProps["type"])

	required, ok := params["required"].([]string)
	require.True(t, ok)
	for _, r := range required {
		assert.NotEqual(t, "fork_context", r)
	}
}

func TestAgentTool_Description_ForkContext(t *testing.T) {
	tool := NewAgentTool(&mockSchemaProvider{})
	desc := tool.Description()
	assert.Contains(t, desc, "fork_context")
	assert.Contains(t, desc, "By default")
}

func TestAgentInput_ForkContext(t *testing.T) {
	t.Run("default is false", func(t *testing.T) {
		input := AgentInput{Prompt: "test"}
		assert.False(t, input.ForkContext)
	})

	t.Run("JSON unmarshal", func(t *testing.T) {
		jsonStr := `{"prompt": "test", "fork_context": true}`
		var input AgentInput
		err := json.Unmarshal([]byte(jsonStr), &input)
		require.NoError(t, err)
		assert.True(t, input.ForkContext)
	})
}

func TestResolveForkedSystemPrompt(t *testing.T) {
	// Ensure config is initialized so resolveForkedSystemPrompt doesn't
	// panic on config.GetConfig() when agentContent is empty.
	originalConfig := config.GetConfig()
	config.SetConfig(&config.Config{})
	t.Cleanup(func() { config.SetConfig(originalConfig) })

	tests := []struct {
		name         string
		agentContent string
		wantContains string
	}{
		{
			name:         "agent content takes priority",
			agentContent: "You are a code reviewer.",
			wantContains: "code reviewer",
		},
		{
			name:         "empty agent content falls to default",
			agentContent: "",
			wantContains: "helpful assistant",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := resolveForkedSystemPrompt(tt.agentContent)
			assert.Contains(t, result, tt.wantContains)
		})
	}
}

func TestBuildMinimalContext(t *testing.T) {
	result := buildMinimalContext("system prompt", "user prompt")
	require.Len(t, result, 2)
	assert.Equal(t, llms.ChatMessageTypeSystem, result[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, result[1].Role)
}

func TestBuildForkedContext(t *testing.T) {
	// Ensure config is initialized; buildForkedContext calls agents.GetLoader()
	// and skills.GetLoader() which access config.GetConfig().
	originalConfig := config.GetConfig()
	config.SetConfig(&config.Config{})
	t.Cleanup(func() { config.SetConfig(originalConfig) })

	t.Run("chatID extraction failure returns minimal context", func(t *testing.T) {
		mock := &mockSchemaProvider{repo: &mockRepo{}}
		tool := NewAgentTool(mock)
		result := tool.buildForkedContext(context.Background(), "system prompt", "user prompt")
		require.Len(t, result, 2)
		assert.Equal(t, llms.ChatMessageTypeSystem, result[0].Role)
		assert.Equal(t, llms.ChatMessageTypeHuman, result[1].Role)
	})

	t.Run("bucket unavailable returns minimal context", func(t *testing.T) {
		mock := &mockSchemaProvider{repo: &mockRepo{getBktErr: fmt.Errorf("bucket not found")}}
		tool := NewAgentTool(mock)
		result := tool.buildForkedContext(contextWithChatID(12345), "system prompt", "user prompt")
		require.Len(t, result, 2)
	})

	t.Run("nil repository returns minimal context", func(t *testing.T) {
		mock := &mockSchemaProvider{repo: nil}
		tool := NewAgentTool(mock)
		result := tool.buildForkedContext(contextWithChatID(12345), "system prompt", "user prompt")
		require.Len(t, result, 2)
	})

	t.Run("full context with messages", func(t *testing.T) {
		bucket := &mockContextBucket{
			data: map[string][]byte{
				"compacted_context": []byte("previous context summary"),
				"pinned_memory":     []byte("important facts"),
			},
			messages: []*models.Message{
				{Role: "user", Text: "Hello"},
				{Role: "assistant", Text: "Hi there"},
			},
		}
		mock := &mockSchemaProvider{repo: &mockRepo{bucket: bucket}}
		tool := NewAgentTool(mock)
		result := tool.buildForkedContext(contextWithChatID(12345), "system prompt", "user prompt")
		require.GreaterOrEqual(t, len(result), 3)
		assert.Equal(t, llms.ChatMessageTypeSystem, result[0].Role)
	})

	t.Run("empty history returns system + human", func(t *testing.T) {
		bucket := &mockContextBucket{
			data:     map[string][]byte{},
			messages: []*models.Message{},
		}
		mock := &mockSchemaProvider{repo: &mockRepo{bucket: bucket}}
		tool := NewAgentTool(mock)
		result := tool.buildForkedContext(contextWithChatID(12345), "system prompt", "user prompt")
		require.Len(t, result, 2)
		assert.Equal(t, llms.ChatMessageTypeSystem, result[0].Role)
		assert.Equal(t, llms.ChatMessageTypeHuman, result[1].Role)
	})
}

// Benchmarks
func BenchmarkAgentTool_ValidateParameters(b *testing.B) {
	tool := NewAgentTool(&mockSchemaProvider{})
	params := map[string]interface{}{
		"prompt":  "Test prompt",
		"tools":   []interface{}{"tool1", "tool2"},
		"timeout": "5m",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tool.ValidateParameters(params)
	}
}

func BenchmarkAgentTool_GetOpenAISchema(b *testing.B) {
	tool := NewAgentTool(&mockSchemaProvider{})

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tool.GetOpenAISchema()
	}
}

// Ensure mock implements the interface at compile time
var _ toolSchemaProvider = (*mockSchemaProvider)(nil)

// Test that ProcessToolCall error is properly typed
func TestMockSchemaProvider_ProcessToolCall(t *testing.T) {
	expectedErr := errors.New("tool call failed")
	mock := &mockSchemaProvider{callError: expectedErr}

	result, err := mock.ProcessToolCall(context.Background(), llms.ToolCall{
		FunctionCall: &llms.FunctionCall{Name: "test"},
	})

	assert.Nil(t, result)
	assert.ErrorIs(t, err, expectedErr)
}
