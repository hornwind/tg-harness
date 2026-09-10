package requeststate

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestWithActor_RoundTrip(t *testing.T) {
	ctx := WithActor(t.Context(), "code-review")
	assert.Equal(t, "code-review", ActorFromContext(ctx))
}

func TestActorFromContext_AbsentAndEmpty(t *testing.T) {
	assert.Empty(t, ActorFromContext(t.Context()), "no actor set")

	// An explicitly empty value is indistinguishable from an absent one.
	assert.Empty(t, ActorFromContext(WithActor(t.Context(), "")))
}

func TestWithActor_Overwrites(t *testing.T) {
	ctx := WithActor(WithActor(t.Context(), "outer"), "inner")
	assert.Equal(t, "inner", ActorFromContext(ctx), "nested spawns report the innermost agent")
}

func TestWithActor_KeepsRequestIDChain(t *testing.T) {
	base := SetRequestIDInContext(t.Context(), GenerateRequestID(42))
	wrapped := WithActor(base, "go-expert-developer")

	chatID, ok := GetChatIDFromContext(wrapped)
	assert.True(t, ok, "the actor wrap must not drop the request ID chain")
	assert.Equal(t, int64(42), chatID)
	assert.Empty(t, ActorFromContext(base), "the actor does not leak into the parent context")
}
