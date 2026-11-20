package graphtools

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// mainScopeCtx builds the trusted host state the guard requires.
func mainScopeCtx(t *testing.T, chatID int64) context.Context {
	t.Helper()
	ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
	return requeststate.WithToolScope(ctx, requeststate.ScopeMain)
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
