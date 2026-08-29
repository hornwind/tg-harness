package thinkingtool

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPlanTool_Name(t *testing.T) {
	tool := NewPlanTool()
	assert.Equal(t, "thinking_plan", tool.Name())
}

func TestPlanTool_Description(t *testing.T) {
	tool := NewPlanTool()
	assert.Contains(t, tool.Description(), "plan")
	assert.Contains(t, tool.Description(), "strategy")
}

func TestPlanTool_HasRequestScopedState(t *testing.T) {
	tool := NewPlanTool()
	assert.False(t, tool.HasRequestScopedState())
}

func TestPlanTool_GetOpenAISchema(t *testing.T) {
	tool := NewPlanTool()
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, "thinking_plan", schema.Function.Name)
	assert.Contains(t, schema.Function.Description, "plan")

	params, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])

	properties, ok := params["properties"].(map[string]interface{})
	require.True(t, ok)
	assert.Contains(t, properties, "plan")

	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Contains(t, required, "plan")
}

func TestPlanTool_ValidateParameters(t *testing.T) {
	tool := NewPlanTool()

	tests := []struct {
		name    string
		params  map[string]interface{}
		wantErr string
	}{
		{
			name:    "nil parameters",
			params:  nil,
			wantErr: "parameters cannot be nil",
		},
		{
			name:    "missing plan parameter",
			params:  map[string]interface{}{},
			wantErr: "missing required parameter: plan",
		},
		{
			name:    "wrong type for plan",
			params:  map[string]interface{}{"plan": 123},
			wantErr: "plan parameter must be a string",
		},
		{
			name:    "empty string for plan",
			params:  map[string]interface{}{"plan": ""},
			wantErr: "plan parameter cannot be empty",
		},
		{
			name:   "valid plan",
			params: map[string]interface{}{"plan": "test plan"},
		},
		{
			name:   "valid plan with unicode",
			params: map[string]interface{}{"plan": "test plan with emoji 🎯 and unicode 你好"},
		},
		{
			name:   "valid long plan",
			params: map[string]interface{}{"plan": string(make([]byte, 10000))},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)
			if tt.wantErr != "" {
				assert.Error(t, err)
				assert.Contains(t, err.Error(), tt.wantErr)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestPlanTool_Call(t *testing.T) {
	tool := NewPlanTool()
	ctx := context.Background()

	tests := []struct {
		name    string
		input   string
		want    string
		wantErr bool
	}{
		{
			name:    "invalid JSON",
			input:   "{invalid json",
			wantErr: true,
		},
		{
			name:  "valid plan",
			input: `{"plan": "test plan"}`,
			want:  `{"plan": "test plan"}`,
		},
		{
			name:  "valid plan with unicode",
			input: `{"plan": "Plan with emoji 🎯"}`,
			want:  `{"plan": "Plan with emoji 🎯"}`,
		},
		{
			name:  "valid plan with newlines",
			input: `{"plan": "Line 1\nLine 2\nLine 3"}`,
			want:  `{"plan": "Line 1\nLine 2\nLine 3"}`,
		},
		{
			name:  "valid plan with quotes",
			input: `{"plan": "Plan with \"quotes\" inside"}`,
			want:  `{"plan": "Plan with \"quotes\" inside"}`,
		},
		{
			name:  "empty object (identity - returns as-is)",
			input: `{}`,
			want:  `{}`,
		},
		{
			name:  "empty plan value (identity - returns as-is)",
			input: `{"plan": ""}`,
			want:  `{"plan": ""}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tool.Call(ctx, tt.input)
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.want, got)
			}
		})
	}
}

func TestCriticizeTool_Name(t *testing.T) {
	tool := NewCriticizeTool()
	assert.Equal(t, "thinking_criticize", tool.Name())
}

func TestCriticizeTool_Description(t *testing.T) {
	tool := NewCriticizeTool()
	assert.Contains(t, tool.Description(), "criticize")
	assert.Contains(t, tool.Description(), "evaluate")
}

func TestCriticizeTool_HasRequestScopedState(t *testing.T) {
	tool := NewCriticizeTool()
	assert.False(t, tool.HasRequestScopedState())
}

func TestCriticizeTool_GetOpenAISchema(t *testing.T) {
	tool := NewCriticizeTool()
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, "thinking_criticize", schema.Function.Name)
	assert.Contains(t, schema.Function.Description, "criticize")

	params, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])

	properties, ok := params["properties"].(map[string]interface{})
	require.True(t, ok)
	assert.Contains(t, properties, "criticism")

	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Contains(t, required, "criticism")
}

func TestCriticizeTool_ValidateParameters(t *testing.T) {
	tool := NewCriticizeTool()

	tests := []struct {
		name    string
		params  map[string]interface{}
		wantErr string
	}{
		{
			name:    "nil parameters",
			params:  nil,
			wantErr: "parameters cannot be nil",
		},
		{
			name:    "missing criticism parameter",
			params:  map[string]interface{}{},
			wantErr: "missing required parameter: criticism",
		},
		{
			name:    "wrong type for criticism",
			params:  map[string]interface{}{"criticism": 123},
			wantErr: "criticism parameter must be a string",
		},
		{
			name:    "empty string for criticism",
			params:  map[string]interface{}{"criticism": ""},
			wantErr: "criticism parameter cannot be empty",
		},
		{
			name:   "valid criticism",
			params: map[string]interface{}{"criticism": "test criticism"},
		},
		{
			name:   "valid criticism with unicode",
			params: map[string]interface{}{"criticism": "criticism with emoji ⚠️ and unicode 批评"},
		},
		{
			name:   "valid long criticism",
			params: map[string]interface{}{"criticism": string(make([]byte, 10000))},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)
			if tt.wantErr != "" {
				assert.Error(t, err)
				assert.Contains(t, err.Error(), tt.wantErr)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestCriticizeTool_Call(t *testing.T) {
	tool := NewCriticizeTool()
	ctx := context.Background()

	tests := []struct {
		name    string
		input   string
		want    string
		wantErr bool
	}{
		{
			name:    "invalid JSON",
			input:   "{invalid json",
			wantErr: true,
		},
		{
			name:  "valid criticism",
			input: `{"criticism": "test criticism"}`,
			want:  `{"criticism": "test criticism"}`,
		},
		{
			name:  "valid criticism with unicode",
			input: `{"criticism": "Criticism with emoji ⚠️"}`,
			want:  `{"criticism": "Criticism with emoji ⚠️"}`,
		},
		{
			name:  "valid criticism with newlines",
			input: `{"criticism": "Issue 1\nIssue 2\nIssue 3"}`,
			want:  `{"criticism": "Issue 1\nIssue 2\nIssue 3"}`,
		},
		{
			name:  "valid criticism with quotes",
			input: `{"criticism": "Criticism with \"quotes\" inside"}`,
			want:  `{"criticism": "Criticism with \"quotes\" inside"}`,
		},
		{
			name:  "empty object (identity - returns as-is)",
			input: `{}`,
			want:  `{}`,
		},
		{
			name:  "empty criticism value (identity - returns as-is)",
			input: `{"criticism": ""}`,
			want:  `{"criticism": ""}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tool.Call(ctx, tt.input)
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.want, got)
			}
		})
	}
}

// TestIntegrationWithLangChainTool verifies the tools implement the LangChainTool interface correctly
func TestIntegrationWithLangChainTool(t *testing.T) {
	// Test planTool
	planTool := NewPlanTool()

	// Verify LangChainTool interface implementation
	assert.Equal(t, "thinking_plan", planTool.Name())
	assert.NotEmpty(t, planTool.Description())

	schema := planTool.GetOpenAISchema()
	assert.Equal(t, "function", schema.Type)
	assert.NotNil(t, schema.Function)

	assert.False(t, planTool.HasRequestScopedState())

	// Test criticizeTool
	criticizeTool := NewCriticizeTool()

	// Verify LangChainTool interface implementation
	assert.Equal(t, "thinking_criticize", criticizeTool.Name())
	assert.NotEmpty(t, criticizeTool.Description())

	schema = criticizeTool.GetOpenAISchema()
	assert.Equal(t, "function", schema.Type)
	assert.NotNil(t, schema.Function)

	assert.False(t, criticizeTool.HasRequestScopedState())
}

// TestJSONSerialization tests that tools properly handle JSON serialization/deserialization
func TestJSONSerialization(t *testing.T) {
	ctx := context.Background()

	t.Run("planTool JSON roundtrip", func(t *testing.T) {
		tool := NewPlanTool()
		originalInput := `{"plan": "Test plan with unicode: 你好 🎯"}`

		// Call returns input unchanged (identity function)
		result, err := tool.Call(ctx, originalInput)
		require.NoError(t, err)

		// Verify it's the same input
		assert.Equal(t, originalInput, result)

		// Verify the JSON can be unmarshaled
		var parsed map[string]interface{}
		err = json.Unmarshal([]byte(result), &parsed)
		require.NoError(t, err)
		assert.Equal(t, "Test plan with unicode: 你好 🎯", parsed["plan"])
	})

	t.Run("criticizeTool JSON roundtrip", func(t *testing.T) {
		tool := NewCriticizeTool()
		originalInput := `{"criticism": "Test criticism with unicode: 批评 ⚠️"}`

		// Call returns input unchanged (identity function)
		result, err := tool.Call(ctx, originalInput)
		require.NoError(t, err)

		// Verify it's the same input
		assert.Equal(t, originalInput, result)

		// Verify the JSON can be unmarshaled
		var parsed map[string]interface{}
		err = json.Unmarshal([]byte(result), &parsed)
		require.NoError(t, err)
		assert.Equal(t, "Test criticism with unicode: 批评 ⚠️", parsed["criticism"])
	})
}

// BenchmarkPlanToolCall benchmarks the Call method with JSON parsing
func BenchmarkPlanToolCall(b *testing.B) {
	tool := NewPlanTool()
	ctx := context.Background()
	input := `{"plan": "benchmark test plan"}`

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = tool.Call(ctx, input)
	}
}

// BenchmarkCriticizeToolCall benchmarks the Call method with JSON parsing
func BenchmarkCriticizeToolCall(b *testing.B) {
	tool := NewCriticizeTool()
	ctx := context.Background()
	input := `{"criticism": "benchmark test criticism"}`

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = tool.Call(ctx, input)
	}
}

// --- metrics assertion matrix -----------------------------------------------

// chatCtx builds a context whose request ID embeds chatID, so metric tuples
// land on the numeric chat label instead of "unknown".
func chatCtx(t *testing.T, chatID int64) context.Context {
	t.Helper()
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, tool, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, tool, result))
}

// sumThinkingPlanCalls sums every tool_calls_total sample whose tool label
// is thinking_plan, across all chat_id and result values.
func sumThinkingPlanCalls(t *testing.T) float64 {
	return sumToolCallsFiltered(t, "thinking_plan")
}

// sumThinkingCriticizeCalls sums every tool_calls_total sample whose tool
// label is thinking_criticize, across all chat_id and result values.
func sumThinkingCriticizeCalls(t *testing.T) float64 {
	return sumToolCallsFiltered(t, "thinking_criticize")
}

func sumToolCallsFiltered(t *testing.T, toolName string) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" && lp.GetValue() == toolName {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestThinkingTools_MetricIncrements drives every exit of both instrumented
// Calls and asserts each invocation increments metrics.ToolCallsTotal exactly
// once with the exact expected label tuple. Every subtest uses before/after
// deltas because all subtests share the process-global registry; the
// per-tool whole-vector sum guards against double counting. These tests are
// the tools' only increment path today (the constructors are not registered
// in the production toolset), so they verify behavior, not liveness.
func TestThinkingTools_MetricIncrements(t *testing.T) {
	plan := NewPlanTool()
	criticize := NewCriticizeTool()
	ctx := chatCtx(t, 123456)

	t.Run("thinking_plan echo", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "thinking_plan", "processed")
		beforeAll := sumThinkingPlanCalls(t)

		_, err := plan.Call(ctx, `{"plan": "matrix step"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "thinking_plan", "processed"))
		assert.Equal(t, beforeAll+1, sumThinkingPlanCalls(t), "exactly one increment per invocation")
	})

	t.Run("thinking_criticize echo", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "thinking_criticize", "processed")
		beforeAll := sumThinkingCriticizeCalls(t)

		_, err := criticize.Call(ctx, `{"criticism": "matrix critique"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "thinking_criticize", "processed"))
		assert.Equal(t, beforeAll+1, sumThinkingCriticizeCalls(t), "exactly one increment per invocation")
	})

	t.Run("thinking_plan malformed JSON", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "thinking_plan", "error")
		beforeAll := sumThinkingPlanCalls(t)

		_, err := plan.Call(ctx, `{invalid json`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "thinking_plan", "error"))
		assert.Equal(t, beforeAll+1, sumThinkingPlanCalls(t), "exactly one increment per invocation")
	})

	t.Run("thinking_criticize malformed JSON", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "thinking_criticize", "error")
		beforeAll := sumThinkingCriticizeCalls(t)

		_, err := criticize.Call(ctx, `{invalid json`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "thinking_criticize", "error"))
		assert.Equal(t, beforeAll+1, sumThinkingCriticizeCalls(t), "exactly one increment per invocation")
	})

	t.Run("sentinel: bare-context success echo", func(t *testing.T) {
		beforeTuple := tupleValue("unknown", "thinking_plan", "processed")
		beforeAll := sumThinkingPlanCalls(t)

		_, err := plan.Call(context.Background(), `{"plan": "chatless step"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "thinking_plan", "processed"))
		assert.Equal(t, beforeAll+1, sumThinkingPlanCalls(t), "exactly one increment per invocation")
	})
}
