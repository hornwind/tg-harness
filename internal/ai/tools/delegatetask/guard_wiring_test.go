package delegatetask

import (
	"context"
	"testing"

	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// guardRecordingExecutor records the tool names that reach the wrapped
// executor, so tests can prove rejected calls never got that far.
type guardRecordingExecutor struct {
	calls []string
}

func (r *guardRecordingExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	r.calls = append(r.calls, tc.FunctionCall.Name)
	return "allowed", nil
}

func TestLeafExecutorFor_ForkWrapsGuard(t *testing.T) {
	inner := &guardRecordingExecutor{}
	got := leafExecutorFor(constructionFork, inner, lightweight.SubagentExcludedTools, "delegate_task chat 42")

	for _, name := range lightweight.SubagentExcludedTools {
		_, err := got.ProcessToolCall(t.Context(), llms.ToolCall{
			ID:           "c1",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
		})
		require.Error(t, err, "excluded tool %s must be rejected", name)
		assert.Contains(t, err.Error(), name)
		assert.Contains(t, err.Error(), "not available inside a subagent session")
	}
	assert.Empty(t, inner.calls, "excluded names must never reach the wrapped executor")

	result, err := got.ProcessToolCall(t.Context(), llms.ToolCall{
		ID:           "c2",
		FunctionCall: &llms.FunctionCall{Name: "web_search", Arguments: "{}"},
	})
	require.NoError(t, err)
	assert.Equal(t, "allowed", result)
	assert.Equal(t, []string{"web_search"}, inner.calls)
}

func TestLeafExecutorFor_IsolatedReturnsExecutorUnchanged(t *testing.T) {
	inner := &mockSchemaProvider{}
	got := leafExecutorFor(constructionIsolated, inner, lightweight.SubagentExcludedTools, "delegate_task chat 42")
	assert.Same(t, lightweight.ToolExecutor(inner), got)
}
