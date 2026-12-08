package agent

import (
	"context"
	"errors"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// recordingExecutor records every call it receives.
type recordingExecutor struct {
	calls  []string
	result interface{}
	err    error
}

func (r *recordingExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	r.calls = append(r.calls, tc.FunctionCall.Name)
	return r.result, r.err
}

func toolCallFor(name string) llms.ToolCall {
	return llms.ToolCall{
		ID:           "call-1",
		FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
	}
}

func TestSubagentGuard_RejectedNameReturnsActionableError(t *testing.T) {
	inner := &recordingExecutor{result: "should not run"}
	guard := NewSubagentGuard(inner, SubagentExcludedTools, "leaf_test_identity")

	result, err := guard.ProcessToolCall(t.Context(), toolCallFor("delegate_task"))

	require.Error(t, err)
	assert.Nil(t, result)
	assert.Contains(t, err.Error(), "delegate_task")
	assert.Contains(t, err.Error(), "not available inside a subagent session")
	assert.Contains(t, err.Error(), "continue")
	assert.Empty(t, inner.calls, "wrapped executor must not be invoked for an excluded name")
}

func TestSubagentGuard_AllowedNamePassesThrough(t *testing.T) {
	t.Run("success result is preserved", func(t *testing.T) {
		inner := &recordingExecutor{result: "tool output"}
		guard := NewSubagentGuard(inner, SubagentExcludedTools, "leaf_test_identity")

		result, err := guard.ProcessToolCall(t.Context(), toolCallFor("web_search"))

		require.NoError(t, err)
		assert.Equal(t, "tool output", result)
		assert.Equal(t, []string{"web_search"}, inner.calls)
	})

	t.Run("error result is preserved", func(t *testing.T) {
		sentinel := errors.New("wrapped executor failure")
		inner := &recordingExecutor{err: sentinel}
		guard := NewSubagentGuard(inner, SubagentExcludedTools, "leaf_test_identity")

		result, err := guard.ProcessToolCall(t.Context(), toolCallFor("web_search"))

		assert.Nil(t, result)
		assert.ErrorIs(t, err, sentinel)
		assert.Len(t, inner.calls, 1)
	})
}

func TestSubagentGuard_EmptyExclusionSetPassesThrough(t *testing.T) {
	t.Run("nil exclusion list", func(t *testing.T) {
		inner := &recordingExecutor{result: "ran anyway"}
		guard := NewSubagentGuard(inner, nil, "leaf_test_identity")

		result, err := guard.ProcessToolCall(t.Context(), toolCallFor("delegate_task"))

		require.NoError(t, err)
		assert.Equal(t, "ran anyway", result)
		assert.Equal(t, []string{"delegate_task"}, inner.calls)
	})

	t.Run("empty exclusion list", func(t *testing.T) {
		inner := &recordingExecutor{result: "ran anyway"}
		guard := NewSubagentGuard(inner, []string{}, "leaf_test_identity")

		result, err := guard.ProcessToolCall(t.Context(), toolCallFor("orchestrator_stop"))

		require.NoError(t, err)
		assert.Equal(t, "ran anyway", result)
		assert.Equal(t, []string{"orchestrator_stop"}, inner.calls)
	})
}

func TestSubagentExcludedTools_CanonicalContents(t *testing.T) {
	expected := []string{
		"delegate_task",
		"agent",
		"orchestrator_status",
		"orchestrator_stop",
		"aletheia_solve",
		"image_generation",
		"context_compaction",
		"attach_files",
		"send_message", "send_sticker",
		"add_memory",
		"search_nodes",
		"search_memory_facts",
		"get_episodes",
		"delete_entity_edge",
		"get_episode_entities",
		"delete_episode",
		"add_triplet",
		"delete_entity_node",
	}
	assert.Equal(t, expected, SubagentExcludedTools)
}
