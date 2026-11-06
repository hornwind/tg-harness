package graphmemory

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// A nil Config.Logger resolves once at construction to the global
// structured logger, so an unset logger surfaces library warnings instead
// of silently discarding them.
func TestNewGraphMemoryNilLoggerResolvesToGlobal(t *testing.T) {
	t.Parallel()
	root, err := driver.New(driver.Config{
		Addr:            "unused-local",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })

	g, err := New(falkorStorageFor(root), &scriptedLLM{responses: map[string]string{}}, &fakeEmbedder{}, nil, Config{})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if g.logger != logging.GetLogger() {
		t.Fatal("a nil Config.Logger must resolve to logging.GetLogger() at construction")
	}
}
