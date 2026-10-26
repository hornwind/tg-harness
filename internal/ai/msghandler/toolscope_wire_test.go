package msghandler

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// scopeCapturingProcessor implements toolCallProcessor and records the
// execution context of every call. The direct executeSingleToolCall calls in
// this file are single-threaded, so no locking is needed.
type scopeCapturingProcessor struct {
	ctxs []context.Context
}

func (p *scopeCapturingProcessor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	p.ctxs = append(p.ctxs, ctx)
	return "ok", nil
}

// TestMsghandlerBindsMainScope pins the main-turn binding: a scope-less
// dispatch context reaches the processor carrying Main, while a context that
// already carries a scope keeps it.
func TestMsghandlerBindsMainScope(t *testing.T) {
	t.Run("scope-less context defaults to Main", func(t *testing.T) {
		proc := &scopeCapturingProcessor{}

		msg := executeSingleToolCall(t.Context(), proc, makeToolCalls("probe")[0])

		require.Equal(t, llms.ChatMessageTypeTool, msg.Role)
		require.Len(t, proc.ctxs, 1)
		scope, ok := requeststate.ToolScopeFromContext(proc.ctxs[0])
		assert.True(t, ok)
		assert.Equal(t, requeststate.ScopeMain, scope)
	})

	t.Run("already-set scope is preserved", func(t *testing.T) {
		proc := &scopeCapturingProcessor{}
		ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeSubagentLeaf)

		executeSingleToolCall(ctx, proc, makeToolCalls("probe")[0])

		require.Len(t, proc.ctxs, 1)
		scope, ok := requeststate.ToolScopeFromContext(proc.ctxs[0])
		assert.True(t, ok)
		assert.Equal(t, requeststate.ScopeSubagentLeaf, scope)
	})
}
