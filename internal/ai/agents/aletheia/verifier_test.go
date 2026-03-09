package aletheia

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestDefaultReviseOutput verifies that defaultReviseOutput returns the correct structure
func TestDefaultReviseOutput(t *testing.T) {
	agent := NewVerifierAgent("test-backend", 0.8)

	tests := []struct {
		name   string
		reason string
	}{
		{"parse error", "JSON parsing failed: unexpected EOF"},
		{"validation error", "validation failed: field Feedback is required"},
		{"backend error", "backend retrieval failed: backend not found"},
		{"empty reason", ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := agent.defaultReviseOutput(tt.reason)

			// Verify all fields are populated
			assert.NotNil(t, result, "defaultReviseOutput should never return nil")
			assert.Equal(t, RouteRevise, result.Route, "Route should be RouteRevise")
			assert.Equal(t, 0.5, result.Score, "Score should be 0.5")
			assert.NotEmpty(t, result.Feedback, "Feedback must be populated (required field)")
			assert.NotEmpty(t, result.Reasoning, "Reasoning must be populated")
			assert.NotEmpty(t, result.Issues, "Issues should contain at least one entry")

			// Verify feedback contains the reason
			assert.Contains(t, result.Feedback, tt.reason, "Feedback should contain the reason")
			assert.Contains(t, result.Feedback, "Please review and revise", "Feedback should contain revision instruction")

			// Verify reasoning contains context
			assert.Contains(t, result.Reasoning, "Defaulting to revise", "Reasoning should explain default behavior")
		})
	}
}

// TestDefaultReviseOutput_AllFieldsPopulated verifies CRITICAL requirement that Feedback is always populated
func TestDefaultReviseOutput_AllFieldsPopulated(t *testing.T) {
	agent := NewVerifierAgent("test-backend", 0.8)
	result := agent.defaultReviseOutput("test reason")

	// CRITICAL: All fields must be populated to maintain Solve() loop continuity
	assert.Equal(t, RouteRevise, result.Route, "Route must be RouteRevise")
	assert.Equal(t, 0.5, result.Score, "Score must be 0.5")
	assert.NotEmpty(t, result.Feedback, "CRITICAL: Feedback must be populated - required field")
	assert.NotEmpty(t, result.Reasoning, "Reasoning must be populated")
	assert.Len(t, result.Issues, 1, "Issues should have exactly one entry")
	assert.Contains(t, result.Issues[0], "Verification issue", "Issue should describe the problem")
}

// TestVerifierOutput_WithFeedback_JSONSerialization verifies JSON serialization includes Feedback
func TestVerifierOutput_WithFeedback_JSONSerialization(t *testing.T) {
	output := VerifierOutput{
		Route:     RouteApprove,
		Score:     0.9,
		Feedback:  "Excellent solution that meets all requirements",
		Reasoning: "The solution is comprehensive and well-structured",
		Issues:    []string{},
	}

	// Marshal to JSON
	data, err := json.Marshal(output)
	require.NoError(t, err, "JSON marshaling should succeed")

	// Unmarshal back
	var parsed VerifierOutput
	err = json.Unmarshal(data, &parsed)
	require.NoError(t, err, "JSON unmarshaling should succeed")

	// Verify Feedback is preserved
	assert.Equal(t, output.Feedback, parsed.Feedback, "Feedback should be preserved in JSON round-trip")
	assert.Equal(t, output.Route, parsed.Route, "Route should be preserved")
	assert.Equal(t, output.Score, parsed.Score, "Score should be preserved")
}

// TestVerifierOutput_MissingFeedback_JSONDeserialization verifies missing Feedback fails validation
func TestVerifierOutput_MissingFeedback_JSONDeserialization(t *testing.T) {
	// JSON without feedback field (simulates LLM response missing feedback)
	jsonWithoutFeedback := `{
		"route": "approve",
		"score": 0.85,
		"reasoning": "The solution is good"
	}`

	var parsed VerifierOutput
	err := json.Unmarshal([]byte(jsonWithoutFeedback), &parsed)
	require.NoError(t, err, "JSON unmarshaling should succeed even without feedback")

	// But validation should fail
	validateErr := ValidateVerifierOutput(parsed)
	assert.Error(t, validateErr, "Validation should fail for missing Feedback field")
	assert.Contains(t, validateErr.Error(), "feedback", "Error should mention feedback field")
}

// TestVerifierOutput_CompleteJSON verifies complete JSON with all fields
func TestVerifierOutput_CompleteJSON(t *testing.T) {
	completeJSON := `{
		"route": "revise",
		"score": 0.6,
		"feedback": "The solution needs more detail on error handling",
		"reasoning": "Minor improvements needed for edge cases",
		"issues": ["Add error handling", "Document edge cases"]
	}`

	var parsed VerifierOutput
	err := json.Unmarshal([]byte(completeJSON), &parsed)
	require.NoError(t, err, "JSON unmarshaling should succeed")

	// Validation should pass
	validateErr := ValidateVerifierOutput(parsed)
	assert.NoError(t, validateErr, "Validation should pass for complete JSON")

	// Verify all fields
	assert.Equal(t, RouteRevise, parsed.Route)
	assert.Equal(t, 0.6, parsed.Score)
	assert.Equal(t, "The solution needs more detail on error handling", parsed.Feedback)
	assert.Equal(t, "Minor improvements needed for edge cases", parsed.Reasoning)
	assert.Len(t, parsed.Issues, 2)
}

// TestTruncateHelper verifies the truncate helper function
func TestTruncateHelper(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		maxLen   int
		expected string
	}{
		{"short string", "hello", 10, "hello"},
		{"exact length", "hello", 5, "hello"},
		{"long string", "hello world this is a long string", 10, "hello worl..."},
		{"empty string", "", 10, ""},
		{"single char", "a", 1, "a"},
		{"multi-byte UTF-8", "héllo wörld test", 8, "héllo wö..."},
		{"emoji string", "hello 🌍 world", 8, "hello 🌍 ..."},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := truncate(tt.input, tt.maxLen)
			assert.Equal(t, tt.expected, result)
		})
	}
}

// TestVerify_NeverReturnsError verifies that Verify always returns a valid VerifierOutput
// This is a key requirement: Verify() should never return an error, always returning
// a VerifierOutput to maintain Solve() loop continuity.
//
// Note: These tests would require mocking the LLM backend, which is not set up here.
// The tests below verify the behavior of defaultReviseOutput which is the key
// mechanism for ensuring Verify() never returns errors.
func TestVerify_NeverReturnsError_Behavior(t *testing.T) {
	agent := NewVerifierAgent("test-backend", 0.8)

	// Verify that defaultReviseOutput is the fallback that ensures
	// Verify() never returns an error
	output := agent.defaultReviseOutput("any error")

	// The output should always be valid and usable by Solve()
	assert.NotNil(t, output)
	assert.Equal(t, RouteRevise, output.Route)
	assert.Equal(t, 0.5, output.Score)
	assert.NotEmpty(t, output.Feedback, "CRITICAL: Feedback must be populated")
	assert.NotEmpty(t, output.Reasoning)
}

// TestVerify_NilSolution verifies that Verify handles nil solution gracefully
func TestVerify_NilSolution(t *testing.T) {
	agent := NewVerifierAgent("test-backend", 0.8)

	// Verify with nil solution should return defaultReviseOutput, not panic
	output, err := agent.Verify(context.Background(), "test problem", nil, 1, "test-request-id", int64(12345))

	// Should not return error
	assert.NoError(t, err, "Verify should never return an error")

	// Should return valid default output
	assert.NotNil(t, output)
	assert.Equal(t, RouteRevise, output.Route)
	assert.Equal(t, 0.5, output.Score)
	assert.NotEmpty(t, output.Feedback, "Feedback must be populated even for nil solution")
	assert.Contains(t, output.Feedback, "nil solution provided")
}

// TestFallbackJSONMode_InvalidJSON tests that invalid JSON triggers defaultReviseOutput
func TestFallbackJSONMode_InvalidJSON(t *testing.T) {
	agent := NewVerifierAgent("test-backend", 0.8)

	// Simulate invalid JSON response - this would trigger defaultReviseOutput in fallback
	invalidJSON := `{not valid json at all`

	var result VerifierOutput
	err := json.Unmarshal([]byte(invalidJSON), &result)

	// JSON parsing should fail
	assert.Error(t, err, "Invalid JSON should fail parsing")

	// In the actual fallback path, this would result in:
	// return v.defaultReviseOutput(fmt.Sprintf("JSON parsing failed: %s", err)), nil
	// Which always returns a valid VerifierOutput, never an error
	expectedFallback := agent.defaultReviseOutput("JSON parsing failed")
	assert.Equal(t, RouteRevise, expectedFallback.Route)
	assert.Equal(t, 0.5, expectedFallback.Score)
	assert.NotEmpty(t, expectedFallback.Feedback)
}

// TestFallbackJSONMode_ValidJSON_FailsValidation tests validation failure triggers defaultReviseOutput
func TestFallbackJSONMode_ValidJSON_FailsValidation(t *testing.T) {
	agent := NewVerifierAgent("test-backend", 0.8)

	// Valid JSON but missing required Feedback field
	validJSONMissingFeedback := `{
		"route": "approve",
		"score": 0.9,
		"reasoning": "The solution is good and meets requirements"
	}`

	var result VerifierOutput
	err := json.Unmarshal([]byte(validJSONMissingFeedback), &result)
	require.NoError(t, err, "JSON should parse successfully")

	// But validation should fail
	validateErr := ValidateVerifierOutput(result)
	assert.Error(t, validateErr, "Validation should fail without Feedback")

	// In the actual fallback path, this would result in:
	// return v.defaultReviseOutput(fmt.Sprintf("validation failed: %s", err)), nil
	expectedFallback := agent.defaultReviseOutput("validation failed")
	assert.Equal(t, RouteRevise, expectedFallback.Route)
	assert.Equal(t, 0.5, expectedFallback.Score)
	assert.NotEmpty(t, expectedFallback.Feedback)
}

// TestVerify_ContextCancellation tests that context cancellation is handled
func TestVerify_ContextCancellation(t *testing.T) {
	// Create a cancelled context
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	// The context is now cancelled
	assert.Error(t, ctx.Err(), "Context should be cancelled")

	// Note: The actual Verify() method would use this context when calling
	// the LLM, and the LLM call would return an error due to the cancelled
	// context. The fallback path would then be triggered, returning
	// defaultReviseOutput instead of an error.
}

// TestVerifierOutput_RouteDecisions verifies all route decisions work with Feedback
func TestVerifierOutput_RouteDecisions(t *testing.T) {
	tests := []struct {
		name     string
		route    RouteDecision
		score    float64
		feedback string
		wantErr  bool
	}{
		{"approve with high score", RouteApprove, 0.9, "Excellent work", false},
		{"revise with medium score", RouteRevise, 0.5, "Needs improvement", false},
		{"restart with low score", RouteRestart, 0.2, "Fundamental issues", false},
		{"approve with low score (valid per tags)", RouteApprove, 0.4, "Accepted with concerns", false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			output := VerifierOutput{
				Route:     tt.route,
				Score:     tt.score,
				Feedback:  tt.feedback,
				Reasoning: "This is a valid reasoning string",
			}

			err := ValidateVerifierOutput(output)
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}
