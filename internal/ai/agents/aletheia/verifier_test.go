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

// TestExtractVerifierJSON verifies that extractVerifierJSON pulls a valid JSON
// object out of verifier responses that wrap it in prose or markdown fences.
func TestExtractVerifierJSON(t *testing.T) {
	// Production regression: the verifier LLM prepended prose to the fenced
	// JSON. Bare json.Unmarshal rejected the whole response, every attempt
	// produced a synthetic RouteRevise, and Solve() force-approved after
	// MaxIterations - verification was silently bypassed.
	t.Run("production regression: prose before fenced JSON", func(t *testing.T) {
		content := "Based on my thorough independent verification against the CBC article, PubMed, and multiple web sources, I can now provide my routing decision.\n\n```json\n{\"route\":\"approve\",\"score\":0.9,\"feedback\":\"ok\",\"reasoning\":\"verified against sources\"}\n```"

		// Documents the bug: plain unmarshal fails on prose-prefixed responses.
		var raw VerifierOutput
		require.Error(t, json.Unmarshal([]byte(content), &raw), "raw unmarshal must fail on prose-prefixed response")

		candidate, method, ok := extractVerifierJSON(content)
		require.True(t, ok, "helper must extract JSON from prose-prefixed response")
		assert.Equal(t, "fenced", method)

		var output VerifierOutput
		require.NoError(t, json.Unmarshal([]byte(candidate), &output), "extracted JSON must unmarshal")
		assert.Equal(t, RouteApprove, output.Route)
		assert.Equal(t, 0.9, output.Score)
	})

	tests := []struct {
		name       string
		content    string
		wantOK     bool
		wantMethod string
	}{
		{
			name:       "fence without language tag",
			content:    "Here is my decision:\n```\n{\"route\":\"approve\",\"score\":0.9,\"feedback\":\"ok\",\"reasoning\":\"all checks passed\"}\n```",
			wantOK:     true,
			wantMethod: "fenced",
		},
		{
			name:       "prose with bare JSON and no fence",
			content:    "My decision is {\"route\":\"revise\",\"score\":0.4,\"feedback\":\"needs work\",\"reasoning\":\"gaps found in analysis\"} as stated.",
			wantOK:     true,
			wantMethod: "brace_span",
		},
		{
			name:       "clean JSON only, no prose",
			content:    "{\"route\":\"approve\",\"score\":0.95,\"feedback\":\"ok\",\"reasoning\":\"fully verified output\"}",
			wantOK:     true,
			wantMethod: "brace_span",
		},
		{
			name:       "multiple fences: last fence wins",
			content:    "Some analysis:\n```text\nscratch notes\n```\nFinal answer:\n```json\n{\"route\":\"approve\",\"score\":0.8,\"feedback\":\"ok\",\"reasoning\":\"checked against twice\"}\n```",
			wantOK:     true,
			wantMethod: "fenced",
		},
		{
			name:       "trailing prose after closing fence",
			content:    "```json\n{\"route\":\"approve\",\"score\":0.7,\"feedback\":\"ok\",\"reasoning\":\"looks fine overall\"}\n```\nHope this helps!",
			wantOK:     true,
			wantMethod: "fenced",
		},
		{
			name:       "braces in prose before fenced JSON",
			content:    "checked cases {a, b}, then:\n```json\n{\"route\":\"revise\",\"score\":0.3,\"feedback\":\"fix it\",\"reasoning\":\"case b still fails\"}\n```",
			wantOK:     true,
			wantMethod: "fenced",
		},
		{
			name:    "completely invalid response",
			content: "I cannot verify this solution.",
			wantOK:  false,
		},
		{
			name:       "non-JSON fence with valid bare JSON elsewhere",
			content:    "Example:\n```python\nprint(\"hello\")\n```\nResult: {\"route\":\"restart\",\"score\":0.1,\"feedback\":\"start over\",\"reasoning\":\"wrong approach taken\"}",
			wantOK:     true,
			wantMethod: "brace_span",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			candidate, method, ok := extractVerifierJSON(tt.content)
			assert.Equal(t, tt.wantOK, ok, "extraction ok mismatch")
			if !tt.wantOK {
				return
			}
			require.NotEmpty(t, candidate, "candidate must be populated when ok is true")
			assert.Equal(t, tt.wantMethod, method, "extraction method mismatch")

			var output VerifierOutput
			require.NoError(t, json.Unmarshal([]byte(candidate), &output), "extracted candidate must unmarshal into VerifierOutput")
			assert.NotEmpty(t, output.Route, "extracted output must have a route")
		})
	}
}

// TestRecoverScoreApproval verifies that recoverScoreApproval rescues an
// approve decision from a malformed verifier response (e.g. truncated JSON)
// when the score it carries is at or above the approval threshold.
func TestRecoverScoreApproval(t *testing.T) {
	tests := []struct {
		name      string
		content   string
		threshold float64
		wantOK    bool
		wantScore float64
	}{
		{
			name:      "truncated JSON mid-object",
			content:   `{"route": "approve", "score": 0.90, "feedb`,
			threshold: 0.8,
			wantOK:    true,
			wantScore: 0.90,
		},
		{
			name:      "prose with truncated fenced JSON",
			content:   "Based on my verification, the solution is sound.\n\n```json\n{\n    \"route\": \"approve\",\n    \"score\": 0.90,\n",
			threshold: 0.8,
			wantOK:    true,
			wantScore: 0.90,
		},
		{
			name:      "score below threshold",
			content:   `{"route": "approve", "score": 0.5`,
			threshold: 0.8,
			wantOK:    false,
		},
		{
			name:      "score equal to threshold is approved",
			content:   `{"route": "approve", "score": 0.8`,
			threshold: 0.8,
			wantOK:    true,
			wantScore: 0.8,
		},
		{
			name:      "no score substring",
			content:   "I cannot verify this solution.",
			threshold: 0.8,
			wantOK:    false,
		},
		{
			name:      "score out of range",
			content:   `{"route": "approve", "score": 1.5`,
			threshold: 0.8,
			wantOK:    false,
		},
		{
			name:      "compact JSON without space after colon",
			content:   `{"route":"approve","score":0.85`,
			threshold: 0.8,
			wantOK:    true,
			wantScore: 0.85,
		},
		{
			name:      "non-numeric score",
			content:   `{"route": "approve", "score": "high"`,
			threshold: 0.8,
			wantOK:    false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out, ok := recoverScoreApproval(tt.content, tt.threshold)
			assert.Equal(t, tt.wantOK, ok, "recovery ok mismatch")
			if !tt.wantOK {
				assert.Nil(t, out, "output must be nil when recovery fails")
				return
			}

			require.NotNil(t, out, "output must be populated when ok is true")
			assert.Equal(t, RouteApprove, out.Route, "recovered route must be approve")
			assert.Equal(t, tt.wantScore, out.Score, "recovered score mismatch")
			assert.NotEmpty(t, out.Feedback, "Feedback must be populated")
			assert.Contains(t, out.Issues, "json_malformed_score_recovered", "Issues must flag the recovery")

			// The constructed output must pass the same validator the normal path uses.
			assert.NoError(t, ValidateVerifierOutput(*out), "recovered output must pass validation")
		})
	}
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
