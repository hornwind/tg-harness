package graphlog_test

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/graphlog"
)

// The no-op default has no output channel: emitting nothing means every
// level must complete safely, with and without fields.
func TestNoopLoggerSilent(t *testing.T) {
	t.Parallel()
	log := graphlog.NoopLogger()
	log.Info("episode added", graphlog.Field{Key: "count", Value: 3})
	log.Warn("slow query", graphlog.Field{Key: "op", Value: "search"}, graphlog.Field{Key: "ms", Value: 42})
	log.Error("write failed")
}
