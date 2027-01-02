package aletheia

import (
	"context"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestProtectionParity_BareIncomingContextGetsLeafScope checks that a job
// admitted from a caller without any tool-scope marker still runs with an
// explicit leaf marker, so presence checks in the restricted executor stay
// meaningful.
func TestProtectionParity_BareIncomingContextGetsLeafScope(t *testing.T) {
	jobCtxs := make(chan context.Context, 1)
	owner, delivered := newOwnerHarness(t, time.Minute, func(ctx context.Context, _ toolRequest) (solver.Result, error) {
		jobCtxs <- ctx
		return solver.Result{Status: solver.Approved}, nil
	})

	bare := ownerTestContext(t, 4242)
	_, ok := requeststate.ToolScopeFromContext(bare)
	require.False(t, ok, "fixture must start without a scope marker")

	require.NoError(t, owner.admit(bare, ownerRequest(4242)))
	expectOutcome(t, delivered)
	jobCtx := <-jobCtxs

	scope, ok := requeststate.ToolScopeFromContext(jobCtx)
	require.True(t, ok, "every job context carries an explicit leaf scope marker")
	assert.Equal(t, requeststate.ScopeSubagentLeaf, scope)
}
