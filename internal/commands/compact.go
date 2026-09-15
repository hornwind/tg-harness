package commands

import (
	"context"

	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/pkg/logging"
)

var log = logging.GetLogger()

// compactFunc mirrors msghandler.ForceCompaction so tests can inject a
// fake. compacted=false means "nothing to compact" (a no-op signal, never
// an error).
type compactFunc func(ctx context.Context, chatID int64) (bool, error)

// CompactCommand implements /compact: force the plain 75% context
// compaction for the requesting chat.
type CompactCommand struct {
	// compactFn is the dependency seam. Nil means resolve the production
	// MessageHandler singleton lazily at Execute time - never at init:
	// the registry is frozen at package init, while the handler singleton
	// is only constructed later during router startup. Tests inject a fake.
	compactFn compactFunc
}

func (c *CompactCommand) Name() string { return "compact" }
func (c *CompactCommand) Description() string {
	return "Compress the chat context now (archives history)"
}

func (c *CompactCommand) Execute(ctx context.Context, req Request) (string, error) {
	fn := c.compactFn
	if fn == nil {
		// Lazy production default; the handler exists by the time any
		// carriage can be dispatched in a running process.
		fn = msghandler.GetMessageHandler().ForceCompaction
	}
	compacted, err := fn(ctx, req.ChatID)
	if err != nil {
		// Already self-contained and human-facing; relayed verbatim.
		return "", err
	}
	if !compacted {
		log.WithInt64("chatID", req.ChatID).
			WithString("command", "compact").
			Info("nothing to compact")
		return "Nothing to compact.", nil
	}
	log.WithInt64("chatID", req.ChatID).
		WithString("command", "compact").
		Info("context compacted")
	return "Context compacted; older messages archived.", nil
}

func init() {
	Register(&CompactCommand{})
}
