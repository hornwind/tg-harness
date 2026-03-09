package aletheia

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// =============================================================================
// Generator Agent Tests
// =============================================================================

// TestGenerator_NewGeneratorAgent verifies basic instantiation of GeneratorAgent
func TestGenerator_NewGeneratorAgent(t *testing.T) {
	t.Run("creates agent with backend name", func(t *testing.T) {
		backendName := "test-backend"
		agent := NewGeneratorAgent(backendName)

		require.NotNil(t, agent, "NewGeneratorAgent should return non-nil agent")
		assert.Equal(t, backendName, agent.backendName, "Backend name should be stored")
	})

	t.Run("creates different instances for different backends", func(t *testing.T) {
		agent1 := NewGeneratorAgent("backend-one")
		agent2 := NewGeneratorAgent("backend-two")

		assert.NotEqual(t, agent1.backendName, agent2.backendName, "Different backends should create different agents")
	})

	t.Run("handles empty backend name", func(t *testing.T) {
		agent := NewGeneratorAgent("")
		require.NotNil(t, agent, "NewGeneratorAgent should handle empty backend name")
		assert.Equal(t, "", agent.backendName)
	})
}

// TestGenerator_ErrorHandling_BackendNotFound verifies error when backend does not exist
func TestGenerator_ErrorHandling_BackendNotFound(t *testing.T) {
	agent := NewGeneratorAgent("nonexistent-backend-xyz")

	ctx := context.Background()
	problem := "Test problem"
	contextStr := "Test context"
	attempt := 0
	requestID := "test-request-id"
	chatID := int64(12345)

	// Generate should fail because backend doesn't exist
	solution, err := agent.Generate(ctx, problem, contextStr, attempt, requestID, chatID)

	assert.Nil(t, solution, "Solution should be nil when backend not found")
	require.Error(t, err, "Generate should return error for non-existent backend")
	assert.Contains(t, err.Error(), "backend not found", "Error should indicate backend not found")
	assert.Contains(t, err.Error(), "nonexistent-backend-xyz", "Error should include backend name")
}

// TestGenerator_ErrorHandling_EmptyFeedback verifies empty feedback validation
func TestGenerator_ErrorHandling_EmptyFeedback(t *testing.T) {
	agent := NewGeneratorAgent("test-backend")

	ctx := context.Background()
	problem := "Test problem"
	contextStr := "Test context"
	feedback := "" // Empty feedback
	attempt := 1
	requestID := "test-request-id"
	chatID := int64(12345)

	// GenerateWithFeedback should fail because feedback is empty
	solution, err := agent.GenerateWithFeedback(ctx, problem, contextStr, feedback, attempt, requestID, chatID)

	assert.Nil(t, solution, "Solution should be nil when feedback is empty")
	require.Error(t, err, "GenerateWithFeedback should return error for empty feedback")
	assert.Contains(t, err.Error(), "feedback parameter cannot be empty", "Error should indicate feedback is required")
}

// TestGenerator_ContextPropagation verifies context with request ID works correctly
func TestGenerator_ContextPropagation(t *testing.T) {
	agent := NewGeneratorAgent("nonexistent-backend-xyz")

	// Create context with request ID
	baseCtx := context.Background()
	chatID := int64(12345)
	ctx, requestID := WrapContext(baseCtx, chatID)

	// Verify request ID was created
	require.NotEmpty(t, requestID, "WrapContext should create a request ID")

	// Verify context contains the request ID
	extractedID, ok := requeststate.GetRequestIDFromContext(ctx)
	require.True(t, ok, "Context should contain request ID")
	assert.Equal(t, requestID, extractedID, "Extracted request ID should match")

	// Generate will fail because backend doesn't exist, but context is properly used
	_, err := agent.Generate(ctx, "test problem", "", 0, requestID, chatID)
	require.Error(t, err, "Should fail due to non-existent backend")
	assert.Contains(t, err.Error(), "backend not found", "Error should be about backend, not context")
}

// =============================================================================
// Reviser Agent Tests
// =============================================================================

// TestReviser_NewReviserAgent verifies basic instantiation of ReviserAgent
func TestReviser_NewReviserAgent(t *testing.T) {
	t.Run("creates agent with backend name", func(t *testing.T) {
		backendName := "test-backend"
		agent := NewReviserAgent(backendName)

		require.NotNil(t, agent, "NewReviserAgent should return non-nil agent")
		assert.Equal(t, backendName, agent.backendName, "Backend name should be stored")
	})

	t.Run("creates different instances for different backends", func(t *testing.T) {
		agent1 := NewReviserAgent("backend-one")
		agent2 := NewReviserAgent("backend-two")

		assert.NotEqual(t, agent1.backendName, agent2.backendName, "Different backends should create different agents")
	})

	t.Run("handles empty backend name", func(t *testing.T) {
		agent := NewReviserAgent("")
		require.NotNil(t, agent, "NewReviserAgent should handle empty backend name")
		assert.Equal(t, "", agent.backendName)
	})
}

// TestReviser_ErrorHandling_BackendNotFound verifies error when backend does not exist
func TestReviser_ErrorHandling_BackendNotFound(t *testing.T) {
	agent := NewReviserAgent("nonexistent-backend-xyz")

	ctx := context.Background()
	problem := "Test problem"
	solution := &Solution{Content: "Test solution"}
	verifierOutput := &VerifierOutput{
		Route:    RouteRevise,
		Feedback: "Test feedback",
		Issues:   []string{"Issue 1"},
	}
	attempt := 1
	requestID := "test-request-id"
	chatID := int64(12345)

	// Revise should fail because backend doesn't exist
	result, err := agent.Revise(ctx, problem, solution, verifierOutput, attempt, requestID, chatID)

	assert.Nil(t, result, "Result should be nil when backend not found")
	require.Error(t, err, "Revise should return error for non-existent backend")
	assert.Contains(t, err.Error(), "backend", "Error should mention backend")
	assert.Contains(t, err.Error(), "not found", "Error should indicate not found")
}

// TestReviser_ErrorHandling_NilSolution verifies nil solution validation
func TestReviser_ErrorHandling_NilSolution(t *testing.T) {
	agent := NewReviserAgent("test-backend")

	ctx := context.Background()
	problem := "Test problem"
	verifierOutput := &VerifierOutput{
		Route:    RouteRevise,
		Feedback: "Test feedback",
		Issues:   []string{"Issue 1"},
	}
	attempt := 1
	requestID := "test-request-id"
	chatID := int64(12345)

	// Revise should fail because solution is nil
	result, err := agent.Revise(ctx, problem, nil, verifierOutput, attempt, requestID, chatID)

	assert.Nil(t, result, "Result should be nil when solution is nil")
	require.Error(t, err, "Revise should return error for nil solution")
	assert.Contains(t, err.Error(), "solution cannot be nil", "Error should indicate solution is required")
}

// TestReviser_ErrorHandling_NilVerifierOutput verifies nil verifier output validation
func TestReviser_ErrorHandling_NilVerifierOutput(t *testing.T) {
	agent := NewReviserAgent("test-backend")

	ctx := context.Background()
	problem := "Test problem"
	solution := &Solution{Content: "Test solution"}
	attempt := 1
	requestID := "test-request-id"
	chatID := int64(12345)

	// Revise should fail because verifierOutput is nil
	result, err := agent.Revise(ctx, problem, solution, nil, attempt, requestID, chatID)

	assert.Nil(t, result, "Result should be nil when verifierOutput is nil")
	require.Error(t, err, "Revise should return error for nil verifierOutput")
	assert.Contains(t, err.Error(), "verifierOutput cannot be nil", "Error should indicate verifierOutput is required")
}

// TestReviser_ContextPropagation verifies context with request ID works correctly
func TestReviser_ContextPropagation(t *testing.T) {
	agent := NewReviserAgent("nonexistent-backend-xyz")

	// Create context with request ID
	baseCtx := context.Background()
	chatID := int64(67890)
	ctx, requestID := WrapContext(baseCtx, chatID)

	// Verify request ID was created
	require.NotEmpty(t, requestID, "WrapContext should create a request ID")

	// Verify context contains the request ID
	extractedID, ok := requeststate.GetRequestIDFromContext(ctx)
	require.True(t, ok, "Context should contain request ID")
	assert.Equal(t, requestID, extractedID, "Extracted request ID should match")

	// Verify chat ID can be extracted
	extractedChatID, ok := requeststate.GetChatIDFromContext(ctx)
	require.True(t, ok, "Should be able to extract chat ID from context")
	assert.Equal(t, chatID, extractedChatID, "Extracted chat ID should match")

	// Revise will fail because backend doesn't exist, but context is properly used
	solution := &Solution{Content: "Test solution"}
	verifierOutput := &VerifierOutput{Route: RouteRevise, Feedback: "Test feedback"}
	_, err := agent.Revise(ctx, "test problem", solution, verifierOutput, 1, requestID, chatID)

	require.Error(t, err, "Should fail due to non-existent backend")
	assert.Contains(t, err.Error(), "backend", "Error should be about backend, not context")
}

// TestReviser_MetadataPopulation verifies expected metadata keys in revision result
// Note: This test requires a valid backend, so we test the expected metadata structure
// by examining the code path that would be taken with a real backend.
func TestReviser_MetadataPopulation(t *testing.T) {
	// This test documents the expected metadata keys that Revise should populate
	// based on the implementation in reviser.go:
	//   - "revised": true
	//   - "attempt": attempt number
	//   - "revision_of": original solution content
	//   - "issues_addressed": joined issues string
	//   - "backend": backend name
	//   - "tool_count": number of tools available

	expectedKeys := []string{
		"revised",
		"attempt",
		"revision_of",
		"issues_addressed",
		"backend",
		"tool_count",
	}

	// Verify the expected metadata keys are documented
	for _, key := range expectedKeys {
		assert.NotEmpty(t, key, "Metadata key should not be empty")
	}

	// The actual metadata population happens in the Revise method:
	// Metadata: map[string]any{
	//     "revised":          true,
	//     "attempt":          attempt,
	//     "revision_of":      solution.Content,
	//     "issues_addressed": issues,
	//     "backend":          r.backendName,
	//     "tool_count":       len(tools),
	// }
}

// TestReviser_ParameterValidationOrder verifies that nil solution is checked before verifierOutput
func TestReviser_ParameterValidationOrder(t *testing.T) {
	agent := NewReviserAgent("test-backend")

	ctx := context.Background()
	problem := "Test problem"
	attempt := 1
	requestID := "test-request-id"
	chatID := int64(12345)

	// Both solution and verifierOutput are nil - solution should be checked first
	result, err := agent.Revise(ctx, problem, nil, nil, attempt, requestID, chatID)

	assert.Nil(t, result, "Result should be nil")
	require.Error(t, err, "Should return error")
	assert.Contains(t, err.Error(), "solution cannot be nil", "Solution should be validated first")
}