package aletheia_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/agents/aletheia"
	"github.com/hornwind/tg-harness/pkg/agentpool"
)

// =============================================================================
// Reviser Agent Pool Submission Tests
// =============================================================================
//
// Unlike Verifier, Reviser follows STANDARD error propagation.
// It returns wrapped errors to the caller on failure.

// TestReviser_PoolAvailable verifies pool singleton is available.
func TestReviser_PoolAvailable(t *testing.T) {
	t.Parallel()
	pool := agentpool.GetManager().Pool()
	require.NotNil(t, pool, "Pool should be available via singleton")
}

// TestReviser_NilSolution_ReturnsError tests nil solution validation.
// Reviser returns wrapped error (standard pattern, unlike Verifier).
func TestReviser_NilSolution_ReturnsError(t *testing.T) {
	t.Parallel()

	reviser := aletheia.NewReviserAgent("test-backend")
	ctx := context.Background()
	verifierOutput := &aletheia.VerifierOutput{Feedback: "test feedback"}

	revised, err := reviser.Revise(ctx, "problem", nil, verifierOutput, 1, "req-1", 123)

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "solution cannot be nil")
	assert.Nil(t, revised)
}

// TestReviser_NilVerifierOutput_ReturnsError tests nil verifier output validation.
// Reviser returns wrapped error (standard pattern, unlike Verifier).
func TestReviser_NilVerifierOutput_ReturnsError(t *testing.T) {
	t.Parallel()

	reviser := aletheia.NewReviserAgent("test-backend")
	ctx := context.Background()
	solution := &aletheia.Solution{Content: "test solution"}

	revised, err := reviser.Revise(ctx, "problem", solution, nil, 1, "req-1", 123)

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "verifierOutput cannot be nil")
	assert.Nil(t, revised)
}

// TestReviser_BackendError_ReturnsWrappedError tests backend not found error.
// Reviser returns wrapped error (standard pattern, unlike Verifier).
func TestReviser_BackendError_ReturnsWrappedError(t *testing.T) {
	t.Parallel()

	reviser := aletheia.NewReviserAgent("nonexistent-backend-xyz")
	ctx := context.Background()
	solution := &aletheia.Solution{Content: "test solution"}
	verifierOutput := &aletheia.VerifierOutput{Feedback: "improve this solution"}

	revised, err := reviser.Revise(ctx, "problem", solution, verifierOutput, 1, "req-1", 123)

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "backend")
	assert.Nil(t, revised)
}

// TestReviser_ErrorWrapping tests error wrapping for different error paths.
func TestReviser_ErrorWrapping(t *testing.T) {
	t.Parallel()

	t.Run("nil solution returns error", func(t *testing.T) {
		t.Parallel()
		reviser := aletheia.NewReviserAgent("test-backend")
		ctx := context.Background()
		verifierOutput := &aletheia.VerifierOutput{Feedback: "test"}

		_, err := reviser.Revise(ctx, "problem", nil, verifierOutput, 1, "req-1", 123)

		assert.Error(t, err)
		assert.Contains(t, err.Error(), "solution cannot be nil")
	})

	t.Run("nil verifier output returns error", func(t *testing.T) {
		t.Parallel()
		reviser := aletheia.NewReviserAgent("test-backend")
		ctx := context.Background()
		solution := &aletheia.Solution{Content: "test"}

		_, err := reviser.Revise(ctx, "problem", solution, nil, 1, "req-1", 123)

		assert.Error(t, err)
		assert.Contains(t, err.Error(), "verifierOutput cannot be nil")
	})

	t.Run("backend not found returns wrapped error", func(t *testing.T) {
		t.Parallel()
		reviser := aletheia.NewReviserAgent("nonexistent-backend")
		ctx := context.Background()
		solution := &aletheia.Solution{Content: "test"}
		verifierOutput := &aletheia.VerifierOutput{Feedback: "test"}

		_, err := reviser.Revise(ctx, "problem", solution, verifierOutput, 1, "req-1", 123)

		assert.Error(t, err)
		// Should contain backend name in error
		assert.Contains(t, err.Error(), "backend")
	})
}
