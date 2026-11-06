package graphmemory

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// declaringEmbedder declares a Dimension() that agrees with the root
// driver but answers with vectors of a different width: the embedder
// shape that passes the composition-time agreement check and only a
// check on the ACTUAL response catches.
type declaringEmbedder struct {
	declared int
	answer   []float32
}

func (e *declaringEmbedder) Dimension() int { return e.declared }

func (e *declaringEmbedder) EmbedBatch(_ context.Context, _ []string) ([][]float32, error) {
	return [][]float32{slices.Clone(e.answer)}, nil
}

// TestSearchThreadsDriverVectorDimension proves the public search wiring
// carries the root driver's vector dimension into the search entry: on a
// never-connected root, an embedder whose declared dimension agrees but
// whose answer is short or long fails the search with a LOCAL validation
// error - any dispatch on this root would surface as a connection
// failure instead, so the error kind also proves no dispatch ran.
func TestSearchThreadsDriverVectorDimension(t *testing.T) {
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
	for _, answer := range [][]float32{
		{0.1, 0.2, 0.3},           // short
		{0.1, 0.2, 0.3, 0.4, 0.5}, // long
	} {
		g, err := New(falkorStorageFor(root), &scriptedLLM{}, &declaringEmbedder{declared: 4, answer: answer}, nil, Config{})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		_, err = g.Search(t.Context(), search.SearchInput{Query: "width", Recipe: &search.NodeHybridRRF})
		graphErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || graphErr.Kind != grapherr.KindValidation {
			t.Fatalf("answer %d floats: error = %v, want a local validation error before dispatch", len(answer), err)
		}
	}
}
