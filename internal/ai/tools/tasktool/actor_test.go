package tasktool

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/stretchr/testify/assert"
)

// TestActor_DefaultAndInjection pins the attribution matrix: absent and
// empty actors read as "main" (unattributed), an injected actor wins, and
// a nested injection overwrites an outer one.
func TestActor_DefaultAndInjection(t *testing.T) {
	assert.Equal(t, "main", actorFromCtx(t.Context()), "absent actor reads as main")
	assert.Equal(t, "main", actorFromCtx(requeststate.WithActor(t.Context(), "")), "empty actor is indistinguishable from absent")
	assert.Equal(t, "go-expert-developer", actorFromCtx(requeststate.WithActor(t.Context(), "go-expert-developer")))
	assert.Equal(t,
		"code-review",
		actorFromCtx(requeststate.WithActor(requeststate.WithActor(t.Context(), "orch_42_1"), "code-review")),
		"nested spawns report the innermost agent",
	)
}
