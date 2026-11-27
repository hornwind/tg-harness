package graphtools

import (
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
)

// mainScopeCtx builds the trusted host state the guard requires.
func mainScopeCtx(t *testing.T, chatID int64) context.Context {
	t.Helper()
	ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
	return requeststate.WithToolScope(ctx, requeststate.ScopeMain)
}

// grantedScopeCtx stamps scope on the trusted host state and then issues the
// graph-tools grant, the order every dispatching surface uses.
func grantedScopeCtx(t *testing.T, chatID int64, scope requeststate.ToolScope) context.Context {
	t.Helper()
	return requeststate.WithGraphToolsGrant(requeststate.WithToolScope(mainScopeCtx(t, chatID), scope))
}

func TestRequireMainScope(t *testing.T) {
	tests := []struct {
		name    string
		ctx     context.Context
		wantErr bool
		wantGrp string // verified when wantErr is false
	}{
		{name: "explicit main with positive chat", ctx: mainScopeCtx(t, 123456789), wantGrp: "123456789"},
		{name: "explicit main with negative chat", ctx: mainScopeCtx(t, -1001234567890), wantGrp: "-1001234567890"},
		{name: "absent scope marker is not main", ctx: requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(1)), wantErr: true},
		{name: "subagent leaf rejected", ctx: requeststate.WithToolScope(mainScopeCtx(t, 1), requeststate.ScopeSubagentLeaf), wantErr: true},
		{name: "orchestrator rejected", ctx: requeststate.WithToolScope(mainScopeCtx(t, 1), requeststate.ScopeOrchestrator), wantErr: true},
		{name: "cron rejected", ctx: requeststate.WithToolScope(mainScopeCtx(t, 1), requeststate.ScopeCron), wantErr: true},
		{name: "wiki rejected", ctx: requeststate.WithToolScope(mainScopeCtx(t, 1), requeststate.ScopeWiki), wantErr: true},
		{name: "subagent leaf with grant accepted", ctx: grantedScopeCtx(t, 1, requeststate.ScopeSubagentLeaf), wantGrp: "1"},
		{name: "orchestrator with grant accepted", ctx: grantedScopeCtx(t, 1, requeststate.ScopeOrchestrator), wantGrp: "1"},
		{name: "cron rejected with grant", ctx: grantedScopeCtx(t, 1, requeststate.ScopeCron), wantErr: true},
		{name: "wiki rejected with grant", ctx: grantedScopeCtx(t, 1, requeststate.ScopeWiki), wantErr: true},
		{name: "absent scope marker rejected with grant", ctx: requeststate.WithGraphToolsGrant(requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(1))), wantErr: true},
		{name: "main scope without chat marker", ctx: requeststate.WithToolScope(t.Context(), requeststate.ScopeMain), wantErr: true},
		{name: "main scope with malformed request id", ctx: requeststate.WithToolScope(requeststate.SetRequestIDInContext(t.Context(), "garbage"), requeststate.ScopeMain), wantErr: true},
		{name: "main scope with zero chat id", ctx: mainScopeCtx(t, 0), wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			scope, err := requireMainScope(tt.ctx, "add_memory")
			if tt.wantErr {
				require.Error(t, err)
				assert.Contains(t, err.Error(), "add_memory rejected")
				return
			}
			require.NoError(t, err)
			assert.NotZero(t, scope.chatID)
			assert.Equal(t, tt.wantGrp, scope.group)
		})
	}
}

// TestGuardGrantWithdrawnByScopeReStamp pins the withdrawal case: the grant
// belongs to the surface that issued it, so a scope stamped after the grant
// leaves the leaf and orchestrator scopes refused exactly as without a
// grant. A verification loop that re-stamps the leaf scope can therefore
// never inherit a dispatching surface's grant.
func TestGuardGrantWithdrawnByScopeReStamp(t *testing.T) {
	granted := grantedScopeCtx(t, 42, requeststate.ScopeOrchestrator)
	if _, err := requireMainScope(granted, "add_memory"); err != nil {
		t.Fatalf("a granted orchestrator scope must pass before the re-stamp: %v", err)
	}

	for _, scope := range []requeststate.ToolScope{requeststate.ScopeSubagentLeaf, requeststate.ScopeOrchestrator} {
		t.Run(fmt.Sprintf("re-stamp to %s", scopeLabel(scope)), func(t *testing.T) {
			_, err := requireMainScope(requeststate.WithToolScope(granted, scope), "add_memory")
			require.Error(t, err)
			assert.Contains(t, err.Error(), "add_memory rejected")
		})
	}
}

// TestDelegatedAllowed pins the configuration read behind the grant: no
// global configuration and an unset switch both mean off.
func TestDelegatedAllowed(t *testing.T) {
	prev := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(prev) })

	t.Run("no configuration is off", func(t *testing.T) {
		config.SetConfig(nil)
		assert.False(t, DelegatedAllowed())
	})
	t.Run("unset switch is off", func(t *testing.T) {
		config.SetConfig(&config.Config{})
		assert.False(t, DelegatedAllowed())
	})
	t.Run("set switch is on", func(t *testing.T) {
		config.SetConfig(&config.Config{GraphMemory: config.GraphMemoryConfig{AllowDelegated: true}})
		assert.True(t, DelegatedAllowed())
	})
}
