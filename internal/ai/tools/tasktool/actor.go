package tasktool

import (
	"cmp"
	"context"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// actorFromCtx names the acting agent for log attribution. An absent or
// empty context value reads as "main", meaning unattributed.
func actorFromCtx(ctx context.Context) string {
	return cmp.Or(requeststate.ActorFromContext(ctx), "main")
}
