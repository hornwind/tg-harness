package orchestrator

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
)

// TestWithSessionActor_CarriesActorAndChatID exercises the production wrap
// over the production session context constructor.
func TestWithSessionActor_CarriesActorAndChatID(t *testing.T) {
	sessionCtx, cancel := newSessionContext(42)
	t.Cleanup(cancel)
	key := newSessionKey(42)

	wrapped := withSessionActor(sessionCtx, key)

	assert.Equal(t, key, requeststate.ActorFromContext(wrapped))
	chatID, ok := requeststate.GetChatIDFromContext(wrapped)
	assert.True(t, ok)
	assert.Equal(t, int64(42), chatID)
}

// TestOrchestratorExcludedTools_DoNotContainTaskTools pins the session-side
// task-tool visibility: orchestrator sessions must keep the task tools, so
// no task tool name may join the session exclusion list.
func TestOrchestratorExcludedTools_DoNotContainTaskTools(t *testing.T) {
	for _, name := range tasktool.ToolNames {
		assert.NotContains(t, orchestratorExcludedTools, name)
	}
}
