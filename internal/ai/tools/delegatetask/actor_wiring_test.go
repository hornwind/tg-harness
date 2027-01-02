package delegatetask

import (
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// TestWithLeafActor_CarriesActorAndChatID exercises the production wrap:
// the leaf context carries the subagent type and keeps the request ID
// chain, and an empty subagent type falls back to general_purpose.
func TestWithLeafActor_CarriesActorAndChatID(t *testing.T) {
	base := requeststate.SetRequestIDInContext(
		t.Context(), requeststate.GenerateRequestID(42))

	wrapped := withLeafActor(base, "code-review")
	assert.Equal(t, "code-review", requeststate.ActorFromContext(wrapped))
	chatID, ok := requeststate.GetChatIDFromContext(wrapped)
	assert.True(t, ok, "the actor wrap must not drop the request ID chain")
	assert.Equal(t, int64(42), chatID)

	assert.Equal(t, "general_purpose", requeststate.ActorFromContext(withLeafActor(base, "")))
}

// TestWithLeafActor_OverwritesInheritedActor pins the nested-spawn rule: a
// leaf spawned from a context that already carries an actor (e.g. an
// orchestrator session) reports the subagent type, never the inherited one.
func TestWithLeafActor_OverwritesInheritedActor(t *testing.T) {
	base := requeststate.WithActor(t.Context(), "orch_42_1")
	assert.Equal(t, "code-review", requeststate.ActorFromContext(withLeafActor(base, "code-review")))
}

// TestTaskToolsSurviveLeafFiltering pins the leaf-side task-tool
// visibility: the names are absent from the exclusion list, and the leaf
// request keeps them in both construction modes given a registry that
// holds them.
func TestTaskToolsSurviveLeafFiltering(t *testing.T) {
	for _, name := range tasktool.ToolNames {
		assert.NotContains(t, lightweight.SubagentExcludedTools, name)
	}

	names := slices.Concat([]string{"TaskCreate", "TaskGet", "TaskList", "TaskUpdate"}, []string{
		"agent",
		"attach_files",
		"delegate_task",
		"get_weather",
		"orchestrator_status",
		"read_file",
	})
	slices.Sort(names)
	seeded := make([]llms.Tool, 0, len(names))
	for _, name := range names {
		seeded = append(seeded, llms.Tool{
			Type:     "function",
			Function: &llms.FunctionDefinition{Name: name},
		})
	}
	schemas := &mockSchemaProvider{tools: seeded}

	isolated, err := buildLeafRequest(constructionIsolated, Parent{Tools: schemas.tools}, okBackendAccessor(), lightweight.SubagentExcludedTools)
	require.NoError(t, err)
	isolatedNames := toolNames(isolated.Tools)
	for _, name := range tasktool.ToolNames {
		assert.Contains(t, isolatedNames, name)
	}

	fork, err := buildLeafRequest(constructionFork, Parent{Tools: schemas.tools}, okBackendAccessor(), lightweight.SubagentExcludedTools)
	require.NoError(t, err)
	forkNames := toolNames(fork.Tools)
	for _, name := range tasktool.ToolNames {
		assert.Contains(t, forkNames, name)
	}
}
