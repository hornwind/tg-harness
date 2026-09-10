package sequentialthinking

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

func TestNewSequentialThinkingTool(t *testing.T) {
	tool := NewSequentialThinkingTool()

	assert.NotNil(t, tool)
	assert.Equal(t, "sequentialthinking", tool.Name())
	assert.NotEmpty(t, tool.Description())
}

func TestSequentialThinkingTool_GetOpenAISchema(t *testing.T) {
	tool := NewSequentialThinkingTool()
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	assert.NotNil(t, schema.Function)
	assert.Equal(t, "sequentialthinking", schema.Function.Name)
	assert.Equal(t, tool.Description(), schema.Function.Description)

	// Check that sessionId is NOT in the schema
	params := schema.Function.Parameters.(map[string]interface{})
	properties := params["properties"].(map[string]interface{})
	assert.NotContains(t, properties, "sessionId")

	// Check required parameters
	required := params["required"].([]string)
	assert.Contains(t, required, "thought")
	assert.Contains(t, required, "nextThoughtNeeded")
	assert.Contains(t, required, "thoughtNumber")
	assert.Contains(t, required, "totalThoughts")
	assert.Len(t, required, 4) // Only the 4 required params, not sessionId
}

func TestSequentialThinkingTool_ValidateParameters(t *testing.T) {
	tool := NewSequentialThinkingTool()

	tests := []struct {
		name        string
		params      map[string]interface{}
		expectError bool
		errorMsg    string
	}{
		{
			name: "valid parameters",
			params: map[string]interface{}{
				"thought":           "This is a test thought",
				"nextThoughtNeeded": true,
				"thoughtNumber":     1,
				"totalThoughts":     5,
			},
			expectError: false,
		},
		{
			name:        "nil parameters",
			params:      nil,
			expectError: true,
			errorMsg:    "parameters cannot be nil",
		},
		{
			name: "missing thought",
			params: map[string]interface{}{
				"nextThoughtNeeded": true,
				"thoughtNumber":     1,
				"totalThoughts":     5,
			},
			expectError: true,
			errorMsg:    "missing required parameter: thought",
		},
		{
			name: "empty thought",
			params: map[string]interface{}{
				"thought":           "",
				"nextThoughtNeeded": true,
				"thoughtNumber":     1,
				"totalThoughts":     5,
			},
			expectError: true,
			errorMsg:    "thought parameter cannot be empty",
		},
		{
			name: "invalid thoughtNumber",
			params: map[string]interface{}{
				"thought":           "This is a test thought",
				"nextThoughtNeeded": true,
				"thoughtNumber":     0,
				"totalThoughts":     5,
			},
			expectError: true,
			errorMsg:    "thoughtNumber must be positive",
		},
		{
			name: "invalid totalThoughts",
			params: map[string]interface{}{
				"thought":           "This is a test thought",
				"nextThoughtNeeded": true,
				"thoughtNumber":     1,
				"totalThoughts":     0,
			},
			expectError: true,
			errorMsg:    "totalThoughts must be positive",
		},
		{
			name: "sessionId should be ignored (not cause error)",
			params: map[string]interface{}{
				"thought":           "This is a test thought",
				"nextThoughtNeeded": true,
				"thoughtNumber":     1,
				"totalThoughts":     5,
				"sessionId":         "should_be_ignored",
			},
			expectError: false,
		},
		{
			name: "valid with optional parameters",
			params: map[string]interface{}{
				"thought":           "This is a test thought",
				"nextThoughtNeeded": false,
				"thoughtNumber":     3,
				"totalThoughts":     3,
				"isRevision":        true,
				"revisesThought":    2,
			},
			expectError: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)

			if tt.expectError {
				assert.Error(t, err)
				if tt.errorMsg != "" {
					assert.Contains(t, err.Error(), tt.errorMsg)
				}
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestSequentialThinkingTool_Call_ValidInput(t *testing.T) {
	tool := NewSequentialThinkingTool()
	ctx := context.Background()

	// Add requestID to context for state management
	ctx = requeststate.SetRequestIDInContext(ctx, "test-request-call-valid")

	tests := []struct {
		name           string
		inputJSON      string
		expectError    bool
		validateResult func(*testing.T, string)
	}{
		{
			name: "valid input with all required fields",
			inputJSON: `{
				"thought": "This is a test thought",
				"nextThoughtNeeded": true,
				"thoughtNumber": 1,
				"totalThoughts": 3
			}`,
			expectError: false,
			validateResult: func(t *testing.T, result string) {
				// Result should be valid JSON
				assert.NotEmpty(t, result)
				assert.Contains(t, result, "thoughtNumber")
				assert.Contains(t, result, "totalThoughts")
				assert.Contains(t, result, "nextThoughtNeeded")
				assert.Contains(t, result, "branches")
				assert.Contains(t, result, "thoughtHistoryLength")

				// Parse and verify structure
				var resultData map[string]interface{}
				err := json.Unmarshal([]byte(result), &resultData)
				require.NoError(t, err)
				assert.Equal(t, 1.0, resultData["thoughtNumber"])
				assert.Equal(t, 3.0, resultData["totalThoughts"])
				assert.Equal(t, true, resultData["nextThoughtNeeded"])
				assert.Equal(t, 1.0, resultData["thoughtHistoryLength"])
			},
		},
		{
			name: "valid input with optional parameters",
			inputJSON: `{
				"thought": "Test thought with optional params",
				"nextThoughtNeeded": false,
				"thoughtNumber": 3,
				"totalThoughts": 3,
				"isRevision": true,
				"revisesThought": 2,
				"branchFromThought": 1,
				"branchId": "test-branch"
			}`,
			expectError: false,
			validateResult: func(t *testing.T, result string) {
				assert.NotEmpty(t, result)
				var resultData map[string]interface{}
				err := json.Unmarshal([]byte(result), &resultData)
				require.NoError(t, err)
				assert.Equal(t, 3.0, resultData["thoughtNumber"])
				assert.Equal(t, 3.0, resultData["totalThoughts"])
				assert.Equal(t, false, resultData["nextThoughtNeeded"])
			},
		},
		{
			name: "valid input - single thought (no next needed)",
			inputJSON: `{
				"thought": "Final thought",
				"nextThoughtNeeded": false,
				"thoughtNumber": 1,
				"totalThoughts": 1
			}`,
			expectError: false,
			validateResult: func(t *testing.T, result string) {
				assert.NotEmpty(t, result)
				var resultData map[string]interface{}
				err := json.Unmarshal([]byte(result), &resultData)
				require.NoError(t, err)
				assert.Equal(t, 1.0, resultData["thoughtNumber"])
				assert.Equal(t, 1.0, resultData["totalThoughts"])
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := tool.Call(ctx, tt.inputJSON)

			if tt.expectError {
				assert.Error(t, err)
			} else {
				require.NoError(t, err)
				if tt.validateResult != nil {
					tt.validateResult(t, result)
				}
			}
		})
	}
}

func TestSequentialThinkingTool_Call_InvalidJSON(t *testing.T) {
	tool := NewSequentialThinkingTool()
	ctx := context.Background()

	// Add requestID to context
	ctx = requeststate.SetRequestIDInContext(ctx, "test-request-call-invalid-json")

	tests := []struct {
		name          string
		inputJSON     string
		errorContains string
	}{
		{
			name:          "malformed JSON",
			inputJSON:     `{invalid json}`,
			errorContains: "failed to parse input",
		},
		{
			name:          "empty string",
			inputJSON:     ``,
			errorContains: "failed to parse input",
		},
		{
			name:          "invalid JSON syntax",
			inputJSON:     `{"thought": "test",}`,
			errorContains: "failed to parse input",
		},
		{
			name:          "JSON array instead of object",
			inputJSON:     `["thought", "test"]`,
			errorContains: "failed to parse input",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := tool.Call(ctx, tt.inputJSON)
			assert.Error(t, err)
			assert.Contains(t, err.Error(), tt.errorContains)
		})
	}
}

func TestSequentialThinkingTool_Call_MissingParameters(t *testing.T) {
	tool := NewSequentialThinkingTool()
	ctx := context.Background()

	// Add requestID to context
	ctx = requeststate.SetRequestIDInContext(ctx, "test-request-call-missing-params")

	tests := []struct {
		name          string
		inputJSON     string
		errorContains string
	}{
		{
			name:          "empty object",
			inputJSON:     `{}`,
			errorContains: "missing required parameter",
		},
		{
			name:          "missing thought",
			inputJSON:     `{"nextThoughtNeeded": true, "thoughtNumber": 1, "totalThoughts": 3}`,
			errorContains: "missing required parameter: thought",
		},
		{
			name:          "missing nextThoughtNeeded",
			inputJSON:     `{"thought": "test", "thoughtNumber": 1, "totalThoughts": 3}`,
			errorContains: "missing required parameter: nextThoughtNeeded",
		},
		{
			name:          "missing thoughtNumber",
			inputJSON:     `{"thought": "test", "nextThoughtNeeded": true, "totalThoughts": 3}`,
			errorContains: "missing required parameter: thoughtNumber",
		},
		{
			name:          "missing totalThoughts",
			inputJSON:     `{"thought": "test", "nextThoughtNeeded": true, "thoughtNumber": 1}`,
			errorContains: "missing required parameter: totalThoughts",
		},
		{
			name:          "empty thought string",
			inputJSON:     `{"thought": "", "nextThoughtNeeded": true, "thoughtNumber": 1, "totalThoughts": 3}`,
			errorContains: "thought parameter cannot be empty",
		},
		{
			name:          "invalid thoughtNumber (zero)",
			inputJSON:     `{"thought": "test", "nextThoughtNeeded": true, "thoughtNumber": 0, "totalThoughts": 3}`,
			errorContains: "thoughtNumber must be positive",
		},
		{
			name:          "invalid totalThoughts (zero)",
			inputJSON:     `{"thought": "test", "nextThoughtNeeded": true, "thoughtNumber": 1, "totalThoughts": 0}`,
			errorContains: "totalThoughts must be positive",
		},
		{
			name:          "invalid thoughtNumber type",
			inputJSON:     `{"thought": "test", "nextThoughtNeeded": true, "thoughtNumber": "invalid", "totalThoughts": 3}`,
			errorContains: "thoughtNumber parameter must be a valid integer",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := tool.Call(ctx, tt.inputJSON)
			assert.Error(t, err)
			assert.Contains(t, err.Error(), tt.errorContains)
		})
	}
}

func TestSequentialThinkingTool_Call_NoRequestID(t *testing.T) {
	tool := NewSequentialThinkingTool()
	ctx := context.Background()
	// NOTE: Not setting requestID in context

	inputJSON := `{
		"thought": "This is a test thought",
		"nextThoughtNeeded": false,
		"thoughtNumber": 1,
		"totalThoughts": 1
	}`

	_, err := tool.Call(ctx, inputJSON)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "request ID not found in context")
}

func TestSequentialThinkingTool_Call_DynamicTotalAdjustment(t *testing.T) {
	tool := NewSequentialThinkingTool()
	ctx := context.Background()

	// Add requestID to context
	ctx = requeststate.SetRequestIDInContext(ctx, "test-request-dynamic-total")

	// Test dynamic total adjustment when thoughtNumber exceeds totalThoughts
	inputJSON := `{
		"thought": "This thought extends beyond initial estimate",
		"nextThoughtNeeded": true,
		"thoughtNumber": 7,
		"totalThoughts": 5
	}`

	result, err := tool.Call(ctx, inputJSON)
	require.NoError(t, err)

	// Parse and verify total was adjusted
	var resultData map[string]interface{}
	err = json.Unmarshal([]byte(result), &resultData)
	require.NoError(t, err)

	// Total should be adjusted to match thoughtNumber
	assert.Equal(t, 7.0, resultData["thoughtNumber"])
	assert.Equal(t, 7.0, resultData["totalThoughts"])
	assert.Equal(t, true, resultData["nextThoughtNeeded"])
}

func TestSequentialThinkingTool_ProcessThought(t *testing.T) {
	tool := NewSequentialThinkingTool()
	ctx := context.Background()

	// Add requestID to context for state management
	ctx = requeststate.SetRequestIDInContext(ctx, "test-request-456")

	// Test basic thought processing
	thoughtData := &ThoughtData{
		Thought:           "This is a test thought",
		ThoughtNumber:     1,
		TotalThoughts:     3,
		NextThoughtNeeded: true,
	}

	result, err := tool.ProcessThought(ctx, thoughtData)
	require.NoError(t, err)

	assert.Equal(t, 1, result.ThoughtNumber)
	assert.Equal(t, 3, result.TotalThoughts)
	assert.Equal(t, true, result.NextThoughtNeeded)
	// assert.Equal(t, "default", result.SessionID)
	assert.Equal(t, 1, result.ThoughtHistoryLength)
	assert.NotNil(t, result.Branches)
}

func TestSequentialThinkingTool_ProcessThought_WithDynamicTotalAdjustment(t *testing.T) {
	tool := NewSequentialThinkingTool()
	ctx := context.Background()

	// Add requestID to context for state management
	ctx = requeststate.SetRequestIDInContext(ctx, "test-request-789")

	// Test dynamic total adjustment when thoughtNumber exceeds totalThoughts
	thoughtData := &ThoughtData{
		Thought:           "This thought extends beyond initial estimate",
		ThoughtNumber:     7,
		TotalThoughts:     5, // Less than thought number
		NextThoughtNeeded: true,
	}

	result, err := tool.ProcessThought(ctx, thoughtData)
	require.NoError(t, err)

	// Total should be adjusted to match thoughtNumber
	assert.Equal(t, 7, result.ThoughtNumber)
	assert.Equal(t, 7, result.TotalThoughts) // Adjusted
	assert.Equal(t, true, result.NextThoughtNeeded)
}

func TestThoughtData_Validate(t *testing.T) {
	tests := []struct {
		name        string
		thoughtData *ThoughtData
		expectError bool
	}{
		{
			name: "valid thought data",
			thoughtData: &ThoughtData{
				Thought:           "Valid thought",
				ThoughtNumber:     1,
				TotalThoughts:     5,
				NextThoughtNeeded: true,
			},
			expectError: false,
		},
		{
			name: "empty thought",
			thoughtData: &ThoughtData{
				Thought:           "",
				ThoughtNumber:     1,
				TotalThoughts:     5,
				NextThoughtNeeded: true,
			},
			expectError: true,
		},
		{
			name: "invalid thought number",
			thoughtData: &ThoughtData{
				Thought:           "Valid thought",
				ThoughtNumber:     0,
				TotalThoughts:     5,
				NextThoughtNeeded: true,
			},
			expectError: true,
		},
		{
			name: "invalid total thoughts",
			thoughtData: &ThoughtData{
				Thought:           "Valid thought",
				ThoughtNumber:     1,
				TotalThoughts:     0,
				NextThoughtNeeded: true,
			},
			expectError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.thoughtData.Validate()
			if tt.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestThoughtInput_Validate(t *testing.T) {
	tests := []struct {
		name         string
		thoughtInput *ThoughtInput
		expectError  bool
	}{
		{
			name: "valid input",
			thoughtInput: &ThoughtInput{
				Thought:           "Valid thought",
				NextThoughtNeeded: true,
				ThoughtNumber:     1,
				TotalThoughts:     5,
			},
			expectError: false,
		},
		{
			name: "empty thought",
			thoughtInput: &ThoughtInput{
				Thought:           "",
				NextThoughtNeeded: true,
				ThoughtNumber:     1,
				TotalThoughts:     5,
			},
			expectError: true,
		},
		{
			name: "invalid thought number",
			thoughtInput: &ThoughtInput{
				Thought:           "Valid thought",
				NextThoughtNeeded: true,
				ThoughtNumber:     0,
				TotalThoughts:     5,
			},
			expectError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.thoughtInput.Validate()
			if tt.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestStringMethods(t *testing.T) {
	// Test ThoughtData String()
	thought := ThoughtData{
		Thought:       "Test thought content",
		ThoughtNumber: 3,
		TotalThoughts: 5,
		IsRevision:    true,
		BranchID:      "branch1",
	}

	str := thought.String()
	assert.Contains(t, str, "Number: 3/5")
	assert.Contains(t, str, "Revision: true")
	assert.Contains(t, str, "Branch: branch1")

	// Test ThoughtInput String()
	input := ThoughtInput{
		Thought:           "This is a longer test thought content for testing",
		NextThoughtNeeded: true,
		ThoughtNumber:     2,
		TotalThoughts:     4,
	}

	str = input.String()
	assert.Contains(t, str, "Number: 2/4")
	assert.Contains(t, str, "Next: true")
	assert.Contains(t, str, "This is a longer tes...") // Truncated to 20 chars

	// Test ThoughtResult String()
	result := ThoughtResult{
		ThoughtNumber:        3,
		TotalThoughts:        5,
		NextThoughtNeeded:    false,
		ThoughtHistoryLength: 3,
	}

	str = result.String()
	assert.Contains(t, str, "Number: 3/5")
	assert.Contains(t, str, "Next: false")
	assert.Contains(t, str, "History: 3")
}

func TestParseIntParameter(t *testing.T) {
	tests := []struct {
		name        string
		param       interface{}
		expected    int
		expectError bool
	}{
		{"int", 5, 5, false},
		{"float64", 5.7, 5, false},
		{"string valid", "10", 10, false},
		{"string invalid", "abc", 0, true},
		{"invalid type", []int{}, 0, true},
		{"nil", nil, 0, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := parseIntParameter(tt.param, "testParam")
			if tt.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.expected, result)
			}
		})
	}
}

func TestSequentialThinkingTool_ToolInterface(t *testing.T) {
	tool := NewSequentialThinkingTool()

	t.Run("Name() returns correct name", func(t *testing.T) {
		assert.Equal(t, "sequentialthinking", tool.Name())
	})

	t.Run("Description() returns description", func(t *testing.T) {
		desc := tool.Description()
		assert.NotEmpty(t, desc)
		assert.Contains(t, desc, "thinking")
	})

	t.Run("HasRequestScopedState returns true", func(t *testing.T) {
		assert.True(t, tool.HasRequestScopedState())
	})

	t.Run("Call() method with valid input", func(t *testing.T) {
		ctx := requeststate.SetRequestIDInContext(context.Background(), "test-tool-interface-call")
		input := `{
			"thought": "Test thought for Call method",
			"nextThoughtNeeded": true,
			"thoughtNumber": 1,
			"totalThoughts": 5
		}`

		result, err := tool.Call(ctx, input)
		assert.NoError(t, err)
		assert.NotEmpty(t, result)
		// Result should be JSON string
		assert.Contains(t, result, "thoughtNumber")
		assert.Contains(t, result, "totalThoughts")
		assert.Contains(t, result, "nextThoughtNeeded")
	})
}

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, tool, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, tool, result))
}

// sumSequentialThinkingCalls sums every tool_calls_total sample whose tool
// label is sequentialthinking, across all chat_id and result values.
func sumSequentialThinkingCalls(t *testing.T) float64 {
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
				if lp.GetName() == "tool" && lp.GetValue() == "sequentialthinking" {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestSequentialThinkingTool_MetricIncrements drives every exit of the
// instrumented Call and asserts each invocation increments
// metrics.ToolCallsTotal exactly once with the exact expected label tuple.
// Every subtest uses before/after deltas because all subtests share chat_id
// 123456 in the global default registry; the whole-vector sum guards against
// double counting.
func TestSequentialThinkingTool_MetricIncrements(t *testing.T) {
	tool := NewSequentialThinkingTool()

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("intermediate thought", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "sequentialthinking", "thought")
		beforeAll := sumSequentialThinkingCalls(t)

		_, err := tool.Call(ctx, `{"thought": "Step one", "nextThoughtNeeded": true, "thoughtNumber": 1, "totalThoughts": 2}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "sequentialthinking", "thought"))
		assert.Equal(t, beforeAll+1, sumSequentialThinkingCalls(t), "exactly one increment per invocation")
	})

	t.Run("final thought", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "sequentialthinking", "thought")
		beforeAll := sumSequentialThinkingCalls(t)

		_, err := tool.Call(ctx, `{"thought": "Step two", "nextThoughtNeeded": false, "thoughtNumber": 2, "totalThoughts": 2}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "sequentialthinking", "thought"))
		assert.Equal(t, beforeAll+1, sumSequentialThinkingCalls(t), "exactly one increment per invocation")
	})

	t.Run("missing request ID labels unknown", func(t *testing.T) {
		beforeTuple := tupleValue("unknown", "sequentialthinking", "error")
		beforeAll := sumSequentialThinkingCalls(t)

		_, err := tool.Call(context.Background(), `{"thought": "Step one", "nextThoughtNeeded": true, "thoughtNumber": 1, "totalThoughts": 2}`)

		require.Error(t, err)
		assert.Contains(t, err.Error(), "request ID not found")
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "sequentialthinking", "error"))
		assert.Equal(t, beforeAll+1, sumSequentialThinkingCalls(t), "exactly one increment per invocation")
	})

	t.Run("invalid JSON", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "sequentialthinking", "error")
		beforeAll := sumSequentialThinkingCalls(t)

		_, err := tool.Call(ctx, `{invalid json}`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "sequentialthinking", "error"))
		assert.Equal(t, beforeAll+1, sumSequentialThinkingCalls(t), "exactly one increment per invocation")
	})

	t.Run("validation failure", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "sequentialthinking", "error")
		beforeAll := sumSequentialThinkingCalls(t)

		_, err := tool.Call(ctx, `{}`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "sequentialthinking", "error"))
		assert.Equal(t, beforeAll+1, sumSequentialThinkingCalls(t), "exactly one increment per invocation")
	})
}
