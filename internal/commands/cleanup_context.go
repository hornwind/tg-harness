package commands

import (
	"context"

	"github.com/hornwind/tg-harness/internal/ai/msghandler"
)

// cleanupFunc mirrors msghandler.ForceFullCompaction so tests can inject a
// fake. compacted=false means "nothing to compact" (a no-op signal, never
// an error).
type cleanupFunc func(ctx context.Context, chatID int64) (bool, error)

// CleanupContextCommand implements /cleanup_context: summarize the whole
// chat context into a fresh compacted_context and clear the live history.
type CleanupContextCommand struct {
	// cleanupFn is the dependency seam. Nil means resolve the production
	// MessageHandler singleton lazily at Execute time - never at init:
	// the registry is frozen at package init, while the handler singleton
	// is only constructed later during router startup. Tests inject a fake.
	cleanupFn cleanupFunc
}

func (c *CleanupContextCommand) Name() string { return "cleanup_context" }
func (c *CleanupContextCommand) Description() string {
	return "Summarize the whole chat context into a fresh summary (archives all history)"
}

func (c *CleanupContextCommand) Execute(ctx context.Context, req Request) (string, error) {
	fn := c.cleanupFn
	if fn == nil {
		// Lazy production default; the handler exists by the time any
		// carriage can be dispatched in a running process.
		fn = msghandler.GetMessageHandler().ForceFullCompaction
	}
	compacted, err := fn(ctx, req.ChatID)
	if err != nil {
		// Already self-contained and human-facing; relayed verbatim.
		return "", err
	}
	if !compacted {
		log.WithInt64("chatID", req.ChatID).
			WithString("command", "cleanup_context").
			Info("nothing to compact")
		return "Nothing to compact.", nil
	}
	log.WithInt64("chatID", req.ChatID).
		WithString("command", "cleanup_context").
		Info("context fully compacted")
	return "Context fully compacted; all messages archived.", nil
}

func init() {
	Register(&CleanupContextCommand{})
}
