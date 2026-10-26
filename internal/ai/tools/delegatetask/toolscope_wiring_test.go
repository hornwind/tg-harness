package delegatetask_test

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
)

// scopeProvider delegates tool execution to the real executor while
// recording the execution scope the leaf agent's tool calls carry.
type scopeProvider struct {
	*tools.ToolExecutor
	mu     sync.Mutex
	scopes []requeststate.ToolScope
	absent int
}

func (p *scopeProvider) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	scope, ok := requeststate.ToolScopeFromContext(ctx)
	p.mu.Lock()
	if ok {
		p.scopes = append(p.scopes, scope)
	} else {
		p.absent++
	}
	p.mu.Unlock()
	return p.ToolExecutor.ProcessToolCall(ctx, tc)
}

func (p *scopeProvider) observed() ([]requeststate.ToolScope, int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]requeststate.ToolScope(nil), p.scopes...), p.absent
}

// newScopeProvider builds the scope-recording provider over the real tool
// executor with the shared no-op probe tool registered.
func newScopeProvider(t *testing.T) *scopeProvider {
	t.Helper()
	executor, err := tools.NewToolExecutor(wiringRepository{})
	require.NoError(t, err)
	require.NoError(t, executor.RegisterTool(&wiringNoopTool{}))
	return &scopeProvider{ToolExecutor: executor}
}

// TestDelegatetaskBindsLeafScope pins the leaf spawn wiring: the real tool
// runs its tool calls on the subagent-leaf surface even when the dispatching
// context already carries another surface's scope.
func TestDelegatetaskBindsLeafScope(t *testing.T) {
	wiringSetupConfig(t)

	t.Run("plain dispatch reads SubagentLeaf", func(t *testing.T) {
		newWiringLeafServer(t, "wiring-leaf-scope-plain", 200000,
			fmt.Sprintf(wiringToolCallBody, "s1", "wiring_probe", 1000),
			fmt.Sprintf(wiringPlainBody, 2000),
		)
		provider := newScopeProvider(t)
		tool := delegatetask.NewDelegateTaskTool(provider)

		out, err := tool.Call(wiringLeafCtx(), `{"prompt": "run the probe"}`)
		require.NoError(t, err)
		assert.Equal(t, "leaf done", out)

		scopes, absent := provider.observed()
		require.NotEmpty(t, scopes, "the probe round must have executed")
		assert.Zero(t, absent, "every leaf tool execution must carry a scope marker")
		for _, s := range scopes {
			assert.Equal(t, requeststate.ScopeSubagentLeaf, s)
		}
	})

	t.Run("parent surface scope is overwritten", func(t *testing.T) {
		newWiringLeafServer(t, "wiring-leaf-scope-parent", 200000,
			fmt.Sprintf(wiringToolCallBody, "s2", "wiring_probe", 1000),
			fmt.Sprintf(wiringPlainBody, 2000),
		)
		provider := newScopeProvider(t)
		tool := delegatetask.NewDelegateTaskTool(provider)

		parent := requeststate.WithToolScope(wiringLeafCtx(), requeststate.ScopeOrchestrator)
		out, err := tool.Call(parent, `{"prompt": "run the probe"}`)
		require.NoError(t, err)
		assert.Equal(t, "leaf done", out)

		scopes, _ := provider.observed()
		require.NotEmpty(t, scopes)
		for _, s := range scopes {
			assert.Equal(t, requeststate.ScopeSubagentLeaf, s)
		}
	})
}
