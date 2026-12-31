package tools

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestRegistry_DelegateTaskRegistration verifies the delegate_task tool is
// registered under its new name and that no legacy "Agent" alias remains.
func TestRegistry_DelegateTaskRegistration(t *testing.T) {
	registry := NewLangChainToolRegistry()
	tool := delegatetask.NewDelegateTaskTool(nil)
	require.NoError(t, registry.RegisterTool(tool))

	found, err := registry.GetTool("delegate_task")
	require.NoError(t, err)
	assert.Equal(t, "delegate_task", found.Name())

	_, err = registry.GetTool("Agent")
	assert.ErrorIs(t, err, ErrToolNotFound)
}

func TestToolExecutor_RejectsUnboundDelegateTask(t *testing.T) {
	setupTestConfig()
	previous := config.GetConfig()
	cfg := *previous
	cfg.DelegateTask = config.DefaultDelegateTaskConfig()
	config.SetConfig(&cfg)
	t.Cleanup(func() { config.SetConfig(previous) })
	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, executor.Close()) })

	ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
	ctx = requeststate.SetRequestIDInContext(ctx, requeststate.GenerateRequestID(101))
	pool := agentpool.GetManager().Pool()
	before := pool.Stats().SubmittedTasks
	for _, args := range []string{
		`{"prompt":"detached task"}`,
		`{"prompt":"detached task","fork_context":true}`,
	} {
		_, err := executor.ProcessToolCall(ctx, llms.ToolCall{
			ID: "unbound", Type: "function",
			FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: args},
		})
		require.ErrorContains(t, err, "no authorized caller")
	}
	assert.Equal(t, before, pool.Stats().SubmittedTasks)
}
