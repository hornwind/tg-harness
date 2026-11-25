package requeststate

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestToolScopeRoundTrip(t *testing.T) {
	for _, scope := range []ToolScope{ScopeMain, ScopeSubagentLeaf, ScopeOrchestrator, ScopeCron, ScopeWiki} {
		got, ok := ToolScopeFromContext(WithToolScope(t.Context(), scope))
		assert.True(t, ok)
		assert.Equal(t, scope, got)
	}
}

func TestToolScopeAbsentReturnsFalse(t *testing.T) {
	_, ok := ToolScopeFromContext(t.Context())
	assert.False(t, ok)

	// A wrong-typed value under the key must read as absent, never panic.
	ctx := context.WithValue(t.Context(), toolScopeKey, "not-a-scope")
	_, ok = ToolScopeFromContext(ctx)
	assert.False(t, ok)
}

func TestToolScopeOverwritesInnermost(t *testing.T) {
	ctx := WithToolScope(t.Context(), ScopeMain)
	ctx = WithToolScope(ctx, ScopeSubagentLeaf)

	got, ok := ToolScopeFromContext(ctx)
	assert.True(t, ok)
	assert.Equal(t, ScopeSubagentLeaf, got)
}

// TestToolScopeWithdrawsGraphToolsGrant pins the ownership rule of the
// graph-tools grant: it belongs to the surface that issued it, so stamping a
// scope (the same one or another) withdraws it. A surface that re-stamps the
// scope of a context never inherits the grant.
func TestToolScopeWithdrawsGraphToolsGrant(t *testing.T) {
	granted := WithGraphToolsGrant(WithToolScope(t.Context(), ScopeOrchestrator))
	assert.True(t, GraphToolsGrantFromContext(granted))

	for _, tc := range []struct {
		name  string
		scope ToolScope
	}{
		{name: "different scope", scope: ScopeSubagentLeaf},
		{name: "same scope", scope: ScopeOrchestrator},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := WithToolScope(granted, tc.scope)

			assert.False(t, GraphToolsGrantFromContext(ctx))
			got, ok := ToolScopeFromContext(ctx)
			assert.True(t, ok)
			assert.Equal(t, tc.scope, got)
		})
	}
}
