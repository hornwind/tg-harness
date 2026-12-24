package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// mockLLM implements llms.Model for testing
type mockLLM struct {
	responses []*llms.ContentResponse
	callCount int
	err       error
}

func (m *mockLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	if m.err != nil {
		return nil, m.err
	}
	if m.callCount >= len(m.responses) {
		return &llms.ContentResponse{}, nil
	}
	resp := m.responses[m.callCount]
	m.callCount++
	return resp, nil
}

// Call implements the deprecated method required by llms.Model interface
func (m *mockLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, prompt),
	}, options...)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", nil
	}
	return resp.Choices[0].Content, nil
}

// mockExecutor implements ToolExecutor for testing
type mockExecutor struct {
	results map[string]interface{}
	errors  map[string]error
}

func (m *mockExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	if err, ok := m.errors[tc.FunctionCall.Name]; ok {
		return nil, err
	}
	return m.results[tc.FunctionCall.Name], nil
}

// hasLogMessage reports whether logs contain an entry at the given level whose
// message contains substr. Used to assert on structured logging output.
func hasLogMessage(logs *observer.ObservedLogs, level zapcore.Level, substr string) bool {
	for _, e := range logs.All() {
		if e.Level == level && strings.Contains(e.Message, substr) {
			return true
		}
	}
	return false
}

func TestAgent_NoToolCalls(t *testing.T) {
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{
					{Content: "Hello! How can I help you?"},
				},
			},
		},
	}
	executor := &mockExecutor{}
	agent := New(llm, executor)

	history := BuildHistory("You are helpful.", "Hello", nil)
	resp, err := agent.Execute(context.Background(), &history, nil)

	require.NoError(t, err)
	require.Len(t, resp.Choices, 1)
	assert.Equal(t, "Hello! How can I help you?", resp.Choices[0].Content)
	assert.Len(t, history, 3) // system + user + assistant (with reasoning content preserved)
	assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)
}

func TestAgent_SingleToolCall(t *testing.T) {
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{
					{
						Content: "",
						ToolCalls: []llms.ToolCall{
							{
								ID: "call-1",
								FunctionCall: &llms.FunctionCall{
									Name:      "get_weather",
									Arguments: `{"location": "NYC"}`,
								},
							},
						},
					},
				},
			},
			{
				Choices: []*llms.ContentChoice{
					{Content: "The weather in NYC is sunny."},
				},
			},
		},
	}
	executor := &mockExecutor{
		results: map[string]interface{}{
			"get_weather": map[string]string{"weather": "sunny"},
		},
	}
	agent := New(llm, executor)

	history := BuildHistory("You are helpful.", "What's the weather in NYC?", nil)
	tools := []llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{Name: "get_weather"}},
	}
	resp, err := agent.Execute(context.Background(), &history, llms.WithTools(tools))

	require.NoError(t, err)
	require.Len(t, resp.Choices, 1)
	assert.Equal(t, "The weather in NYC is sunny.", resp.Choices[0].Content)

	// Verify history contains: system, user, assistant (tool call), tool response, assistant (final)
	assert.Len(t, history, 5)
	assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)   // assistant with tool call
	assert.Equal(t, llms.ChatMessageTypeTool, history[3].Role) // tool response
	assert.Equal(t, llms.ChatMessageTypeAI, history[4].Role)   // final assistant response
}

func TestAgent_RecursiveToolCalls(t *testing.T) {
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{
					{
						ToolCalls: []llms.ToolCall{
							{ID: "call-1", FunctionCall: &llms.FunctionCall{Name: "step1"}},
						},
					},
				},
			},
			{
				Choices: []*llms.ContentChoice{
					{
						ToolCalls: []llms.ToolCall{
							{ID: "call-2", FunctionCall: &llms.FunctionCall{Name: "step2"}},
						},
					},
				},
			},
			{
				Choices: []*llms.ContentChoice{
					{Content: "Done!"},
				},
			},
		},
	}
	executor := &mockExecutor{
		results: map[string]interface{}{
			"step1": "result1",
			"step2": "result2",
		},
	}
	agent := New(llm, executor)

	history := BuildHistory("You are helpful.", "Do the task", nil)
	resp, err := agent.Execute(context.Background(), &history, nil)

	require.NoError(t, err)
	assert.Equal(t, "Done!", resp.Choices[0].Content)
	assert.Equal(t, 3, llm.callCount) // Initial + 2 recursions = 3 calls total
}

func TestAgent_MaxIterations(t *testing.T) {
	// Create LLM that always returns tool calls (infinite loop)
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{Choices: []*llms.ContentChoice{{ToolCalls: []llms.ToolCall{{ID: "call-1", FunctionCall: &llms.FunctionCall{Name: "loop"}}}}}},
			{Choices: []*llms.ContentChoice{{ToolCalls: []llms.ToolCall{{ID: "call-2", FunctionCall: &llms.FunctionCall{Name: "loop"}}}}}},
			{Choices: []*llms.ContentChoice{{ToolCalls: []llms.ToolCall{{ID: "call-3", FunctionCall: &llms.FunctionCall{Name: "loop"}}}}}},
		},
	}
	executor := &mockExecutor{results: map[string]interface{}{"loop": "result"}}
	observedCore, logs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}
	agent := New(llm, executor, WithMaxIterations(2), WithLogger(logger))

	history := BuildHistory("You are helpful.", "Loop", nil)
	_, err := agent.Execute(context.Background(), &history, nil)

	assert.ErrorIs(t, err, ErrMaxIterationsExceeded)
	assert.True(t, hasLogMessage(logs, zapcore.ErrorLevel, "Max iterations exceeded"))
}

func TestAgent_ReasoningContentPreserved(t *testing.T) {
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{
					{
						Content:          "Final answer",
						ReasoningContent: "Let me think about this...",
					},
				},
			},
		},
	}
	executor := &mockExecutor{}
	agent := New(llm, executor)

	history := BuildHistory("You are helpful.", "Think", nil)
	resp, err := agent.Execute(context.Background(), &history, nil)

	require.NoError(t, err)
	assert.Equal(t, "Let me think about this...", resp.Choices[0].ReasoningContent)
}

func TestAgent_ReasoningContentWithToolCalls(t *testing.T) {
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{
					{
						ReasoningContent: "I need to use a tool...",
						ToolCalls: []llms.ToolCall{
							{ID: "call-1", FunctionCall: &llms.FunctionCall{Name: "tool"}},
						},
					},
				},
			},
			{
				Choices: []*llms.ContentChoice{
					{Content: "Done"},
				},
			},
		},
	}
	executor := &mockExecutor{results: map[string]interface{}{"tool": "result"}}
	agent := New(llm, executor)

	history := BuildHistory("You are helpful.", "Test", nil)
	resp, err := agent.Execute(context.Background(), &history, nil)

	require.NoError(t, err)
	// Check that reasoning was preserved in history
	assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)
	assert.Equal(t, "I need to use a tool...", history[2].ReasoningContent)
	_ = resp
}

func TestAgent_ToolError(t *testing.T) {
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{
					{
						ToolCalls: []llms.ToolCall{
							{ID: "call-1", FunctionCall: &llms.FunctionCall{Name: "failing_tool"}},
						},
					},
				},
			},
			{
				Choices: []*llms.ContentChoice{
					{Content: "I see the tool failed, let me help anyway."},
				},
			},
		},
	}
	executor := &mockExecutor{
		errors: map[string]error{"failing_tool": errors.New("tool failed")},
	}
	observedCore, logs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}
	agent := New(llm, executor, WithLogger(logger))

	history := BuildHistory("You are helpful.", "Test", nil)
	resp, err := agent.Execute(context.Background(), &history, nil)

	require.NoError(t, err)
	assert.Equal(t, "I see the tool failed, let me help anyway.", resp.Choices[0].Content)

	// Verify error was logged
	assert.True(t, hasLogMessage(logs, zapcore.ErrorLevel, "Tool execution failed"),
		"expected error log for tool execution failure")

	// Verify tool response contains error
	assert.Equal(t, llms.ChatMessageTypeTool, history[3].Role)
	toolResp, ok := history[3].Parts[0].(llms.ToolCallResponse)
	require.True(t, ok)
	assert.Equal(t, "tool failed", toolResp.Content)
}

func TestAgent_LLMOptionsPassthrough(t *testing.T) {
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{Choices: []*llms.ContentChoice{{Content: "Response"}}},
		},
	}
	executor := &mockExecutor{}
	agent := New(llm, executor)

	history := BuildHistory("You are helpful.", "Test", nil)
	resp, err := agent.Execute(context.Background(), &history, nil, llms.WithTemperature(0.5))

	require.NoError(t, err)
	assert.NotNil(t, resp)
}

func TestAgent_LLMError(t *testing.T) {
	llm := &mockLLM{err: errors.New("API error")}
	executor := &mockExecutor{}
	agent := New(llm, executor)

	history := BuildHistory("You are helpful.", "Test", nil)
	_, err := agent.Execute(context.Background(), &history, nil)

	assert.ErrorContains(t, err, "API error")
}

func TestAgent_EmptyResponse(t *testing.T) {
	llm := &mockLLM{
		responses: []*llms.ContentResponse{
			{Choices: []*llms.ContentChoice{}},
		},
	}
	executor := &mockExecutor{}
	agent := New(llm, executor)

	history := BuildHistory("You are helpful.", "Test", nil)
	_, err := agent.Execute(context.Background(), &history, nil)

	assert.ErrorIs(t, err, ErrNoContent)
}

func TestBuildHistory(t *testing.T) {
	tests := []struct {
		name         string
		system       string
		user         string
		memory       []llms.MessageContent
		expectedLen  int
		expectedRole llms.ChatMessageType
	}{
		{
			name:        "basic",
			system:      "You are helpful.",
			user:        "Hello",
			memory:      nil,
			expectedLen: 2,
		},
		{
			name:   "with memory",
			system: "You are helpful.",
			user:   "Continue",
			memory: []llms.MessageContent{
				llms.TextParts(llms.ChatMessageTypeHuman, "Previous"),
				llms.TextParts(llms.ChatMessageTypeAI, "Response"),
			},
			expectedLen: 4, // system + memory(2) + user
		},
		{
			name:        "no system",
			system:      "",
			user:        "Hello",
			memory:      nil,
			expectedLen: 1, // only user
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			history := BuildHistory(tt.system, tt.user, tt.memory)
			assert.Len(t, history, tt.expectedLen)

			if tt.system != "" {
				assert.Equal(t, llms.ChatMessageTypeSystem, history[0].Role)
			}
			assert.Equal(t, llms.ChatMessageTypeHuman, history[len(history)-1].Role)
		})
	}
}

func TestBuildHistoryWithParts(t *testing.T) {
	userParts := []llms.ContentPart{
		llms.TextContent{Text: "What is this?"},
		llms.BinaryContent{Data: []byte("image"), MIMEType: "image/png"},
	}

	history := BuildHistoryWithParts("You are helpful.", userParts, nil)

	assert.Len(t, history, 2)
	assert.Equal(t, llms.ChatMessageTypeSystem, history[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, history[1].Role)
	assert.Len(t, history[1].Parts, 2)
}

func TestAppendAssistantMessage(t *testing.T) {
	tests := []struct {
		name     string
		resp     *llms.ContentResponse
		expected llms.MessageContent
	}{
		{
			name: "content only",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{Content: "Hello"},
				},
			},
			expected: llms.MessageContent{
				Role:  llms.ChatMessageTypeAI,
				Parts: []llms.ContentPart{llms.TextContent{Text: "Hello"}},
			},
		},
		{
			name: "with tool calls",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content: "Let me check",
						ToolCalls: []llms.ToolCall{
							{ID: "call-1", FunctionCall: &llms.FunctionCall{Name: "tool"}},
						},
					},
				},
			},
			expected: llms.MessageContent{
				Role: llms.ChatMessageTypeAI,
				Parts: []llms.ContentPart{
					llms.TextContent{Text: "Let me check"},
					llms.ToolCall{ID: "call-1", FunctionCall: &llms.FunctionCall{Name: "tool"}},
				},
			},
		},
		{
			name: "with reasoning",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{
					{
						Content:          "Answer",
						ReasoningContent: "Thinking...",
					},
				},
			},
			expected: llms.MessageContent{
				Role:             llms.ChatMessageTypeAI,
				Parts:            []llms.ContentPart{llms.TextContent{Text: "Answer"}},
				ReasoningContent: "Thinking...",
			},
		},
		{
			name: "nil history",
			resp: &llms.ContentResponse{
				Choices: []*llms.ContentChoice{{Content: "Test"}},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.name == "nil history" {
				appendAssistantMessage(nil, tt.resp, nil)
				return
			}

			var history []llms.MessageContent
			appendAssistantMessage(&history, tt.resp, nil)

			require.Len(t, history, 1)
			assert.Equal(t, tt.expected.Role, history[0].Role)
			assert.Equal(t, tt.expected.ReasoningContent, history[0].ReasoningContent)
		})
	}
}

func TestMarshalToolResult(t *testing.T) {
	tests := []struct {
		name     string
		result   interface{}
		err      error
		expected string
	}{
		{
			name:     "error case",
			result:   nil,
			err:      errors.New("failed"),
			expected: "failed",
		},
		{
			name:     "nil result",
			result:   nil,
			err:      nil,
			expected: "",
		},
		{
			name:     "map result",
			result:   map[string]string{"key": "value"},
			err:      nil,
			expected: `{"key":"value"}`,
		},
		{
			name:     "string result",
			result:   "simple string",
			err:      nil,
			expected: `"simple string"`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := marshalToolResult(tt.result, tt.err)
			assert.Equal(t, tt.expected, result)
		})
	}
}

type boundaryLLM struct {
	mockLLM
	generate func(context.Context) (*llms.ContentResponse, error)
}

func (m *boundaryLLM) GenerateContent(ctx context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	m.callCount++
	return m.generate(ctx)
}

func TestAgent_GenerationBoundary(t *testing.T) {
	providerErr := errors.New("provider failed")
	for _, followup := range []bool{false, true} {
		for _, scenario := range []string{"panic", "nil response", "empty choices", "nil choice", "provider error", "canceled success", "canceled error"} {
			t.Run(fmt.Sprintf("followup=%t/%s", followup, scenario), func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				model := &boundaryLLM{}
				model.generate = func(context.Context) (*llms.ContentResponse, error) {
					if followup && model.callCount == 1 {
						return &llms.ContentResponse{Choices: []*llms.ContentChoice{{ToolCalls: []llms.ToolCall{{ID: "tool-call", FunctionCall: &llms.FunctionCall{Name: "lookup"}}}}}}, nil
					}
					switch scenario {
					case "panic":
						panic("model failure")
					case "nil response":
						return nil, nil //nolint:nilnil // the scenario under test is a provider that returns no response and no error
					case "empty choices":
						return &llms.ContentResponse{}, nil
					case "nil choice":
						return &llms.ContentResponse{Choices: []*llms.ContentChoice{nil}}, nil
					case "provider error":
						return nil, providerErr
					case "canceled error":
						cancel()
						return nil, providerErr
					default:
						cancel()
						return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "late answer"}}}, nil
					}
				}
				history := BuildHistory("system", "user", nil)
				a := New(model, &mockExecutor{results: map[string]interface{}{"lookup": "found"}})
				resp, err := a.Execute(ctx, &history)
				require.Error(t, err)
				assert.Nil(t, resp)
				switch scenario {
				case "panic":
					assert.ErrorContains(t, err, "model call panicked")
				case "provider error":
					assert.ErrorIs(t, err, providerErr)
				case "canceled success", "canceled error":
					assert.ErrorIs(t, err, context.Canceled)
					assert.ErrorIs(t, err, ErrContextCancelled)
					assert.NotErrorIs(t, err, providerErr)
				default:
					assert.ErrorIs(t, err, ErrNoContent)
				}
				if followup {
					assert.Equal(t, 2, model.callCount)
					assert.Len(t, history, 4)
				} else {
					assert.Equal(t, 1, model.callCount)
					assert.Len(t, history, 2)
				}
			})
		}
	}
}

func TestAgent_ModelPanicLogsTypedPanicType(t *testing.T) {
	const panicCanary = "MODEL-PANIC-VALUE-CANARY-e7a2"
	observedCore, logs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}
	model := &boundaryLLM{}
	model.generate = func(context.Context) (*llms.ContentResponse, error) {
		panic(panicCanary)
	}
	history := BuildHistory("system", "user", nil)
	_, err := New(model, &mockExecutor{}, WithLogger(logger)).Execute(t.Context(), &history)
	require.ErrorIs(t, err, ErrModelPanic)
	assert.NotContains(t, err.Error(), panicCanary)
	entries := logs.FilterMessage("model call panicked").All()
	require.Len(t, entries, 1)
	assert.Equal(t, "string", entries[0].ContextMap()["panic_type"])
	for _, entry := range logs.All() {
		assert.NotContains(t, entry.Message, panicCanary)
		for field, value := range entry.ContextMap() {
			assert.NotContains(t, fmt.Sprint(value), panicCanary, "field %q must not contain raw panic value", field)
		}
	}
}

func TestAgent_AlreadyCancelledMakesNoModelCall(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	model := &mockLLM{responses: []*llms.ContentResponse{{Choices: []*llms.ContentChoice{{Content: "unused"}}}}}
	history := BuildHistory("system", "user", nil)
	_, err := New(model, nil).Execute(ctx, &history)
	require.ErrorIs(t, err, context.Canceled)
	require.ErrorIs(t, err, ErrContextCancelled)
	assert.Zero(t, model.callCount)
	assert.Len(t, history, 2)
}
