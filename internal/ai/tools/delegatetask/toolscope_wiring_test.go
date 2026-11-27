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
	"github.com/hornwind/tg-harness/pkg/config"
)

// scopeProvider delegates tool execution to the real executor while
// recording the execution scope and the graph-tools grant the leaf agent's
// tool calls carry.
type scopeProvider struct {
	*tools.ToolExecutor
	mu     sync.Mutex
	scopes []requeststate.ToolScope
	grants []bool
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
	p.grants = append(p.grants, requeststate.GraphToolsGrantFromContext(ctx))
	p.mu.Unlock()
	return p.ToolExecutor.ProcessToolCall(ctx, tc)
}

func (p *scopeProvider) observed() ([]requeststate.ToolScope, int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]requeststate.ToolScope(nil), p.scopes...), p.absent
}

// grantsObserved returns the graph-tools grant state of every tool execution,
// in execution order.
func (p *scopeProvider) grantsObserved() []bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]bool(nil), p.grants...)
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

// setAllowDelegated installs the graph-tools delegated switch on a shallow
// copy of the installed root config (a zero config when none is installed),
// leaving every other section untouched, and restores the previous config on
// cleanup. The switch is global state, so tests that use it must not run in
// parallel.
func setAllowDelegated(t *testing.T, enabled bool) {
	t.Helper()
	prev := config.GetConfig()
	next := config.Config{}
	if prev != nil {
		next = *prev
	}
	next.GraphMemory.AllowDelegated = enabled
	config.SetConfig(&next)
	t.Cleanup(func() { config.SetConfig(prev) })
}

// TestDelegatetaskBindsGraphToolsGrant pins the grant wiring at the leaf
// spawn boundary: a leaf's tool executions observe the graph-tools grant
// when graphmemory.allow_delegated is on, and never when it is off. The
// switch-on case only passes if the grant is stamped after the leaf scope,
// because stamping a scope withdraws any earlier grant.
func TestDelegatetaskBindsGraphToolsGrant(t *testing.T) {
	wiringSetupConfig(t)

	for _, tc := range []struct {
		name    string
		enabled bool
	}{
		{name: "switch on grants the leaf", enabled: true},
		{name: "switch off leaves the leaf ungranted", enabled: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setAllowDelegated(t, tc.enabled)
			newWiringLeafServer(t, fmt.Sprintf("wiring-leaf-grant-%t", tc.enabled), 200000,
				fmt.Sprintf(wiringToolCallBody, "g1", "wiring_probe", 1000),
				fmt.Sprintf(wiringPlainBody, 2000),
			)
			provider := newScopeProvider(t)
			tool := delegatetask.NewDelegateTaskTool(provider)

			out, err := tool.Call(wiringLeafCtx(), `{"prompt": "run the probe"}`)
			require.NoError(t, err)
			assert.Equal(t, "leaf done", out)

			scopes, absent := provider.observed()
			grants := provider.grantsObserved()
			require.Len(t, grants, 1, "the probe round must have executed exactly one tool call")
			assert.Zero(t, absent, "every leaf tool execution must carry a scope marker")
			assert.Equal(t, requeststate.ScopeSubagentLeaf, scopes[0])
			assert.Equal(t, tc.enabled, grants[0])
		})
	}
}
