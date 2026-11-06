package graphmemory

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// dimensionedEmbedder wraps the fake embedder with an exposed width, the
// optional surface the production embedder carries.
type dimensionedEmbedder struct {
	inner *fakeEmbedder
	width int
}

func (d *dimensionedEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	return d.inner.EmbedBatch(ctx, texts)
}

func (d *dimensionedEmbedder) Dimension() int { return d.width }

// Construction agrees the embedder's exposed width with the driver's
// configured dimension: a mismatch fails with a Validation error naming
// both widths, while an agreeing width and an embedder that exposes none
// both construct.
func TestNewAgreesEmbedderWidthWithDriverDimension(t *testing.T) {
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

	_, err = New(falkorStorageFor(root), &scriptedLLM{}, &dimensionedEmbedder{inner: &fakeEmbedder{}, width: 1024}, nil, Config{})
	if err == nil {
		t.Fatal("a 1024-width embedder against a 4-dimension root must fail construction")
	}
	gErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || gErr.Kind != grapherr.KindValidation {
		t.Fatalf("error = %+v, want the Validation kind", err)
	}
	if !strings.Contains(err.Error(), "1024-float") || !strings.Contains(err.Error(), "configured for 4") {
		t.Fatalf("error = %v, want both widths named", err)
	}

	if _, err := New(falkorStorageFor(root), &scriptedLLM{}, &dimensionedEmbedder{inner: &fakeEmbedder{}, width: 4}, nil, Config{}); err != nil {
		t.Fatalf("agreeing widths must construct, got %v", err)
	}
	if _, err := New(falkorStorageFor(root), &scriptedLLM{}, &fakeEmbedder{}, nil, Config{}); err != nil {
		t.Fatalf("an embedder without an exposed width must pass through unchecked, got %v", err)
	}
}
