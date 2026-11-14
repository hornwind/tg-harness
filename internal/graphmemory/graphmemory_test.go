package graphmemory

import (
	"strings"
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

// TestNewGraphMemoryExtractionMode covers the core extraction-mode
// validation and storage: the zero config normalizes to separate, the
// combined mode is stored as configured, and an unknown value fails
// construction naming the offending value and both accepted modes.
func TestNewGraphMemoryExtractionMode(t *testing.T) {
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

	t.Run("zero config normalizes to separate", func(t *testing.T) {
		t.Parallel()
		g, err := New(falkorStorageFor(root), &scriptedLLM{responses: map[string]string{}}, &fakeEmbedder{}, nil, Config{})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if g.extractionMode != ExtractionModeSeparate {
			t.Fatalf("extractionMode = %q, want %q", g.extractionMode, ExtractionModeSeparate)
		}
	})

	t.Run("combined mode stored as configured", func(t *testing.T) {
		t.Parallel()
		g, err := New(falkorStorageFor(root), &scriptedLLM{responses: map[string]string{}}, &fakeEmbedder{}, nil, Config{
			SingleEpisodeExtraction: ExtractionModeCombinedEnglish,
		})
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if g.extractionMode != ExtractionModeCombinedEnglish {
			t.Fatalf("extractionMode = %q, want %q", g.extractionMode, ExtractionModeCombinedEnglish)
		}
	})

	t.Run("unknown mode rejected with both accepted values", func(t *testing.T) {
		t.Parallel()
		g, err := New(falkorStorageFor(root), &scriptedLLM{responses: map[string]string{}}, &fakeEmbedder{}, nil, Config{
			SingleEpisodeExtraction: ExtractionMode("bogus"),
		})
		if err == nil {
			t.Fatal("New must reject an unknown extraction mode")
		}
		if g != nil {
			t.Fatal("no engine may be returned on rejection")
		}
		for _, want := range []string{"bogus", "separate", "combined_english"} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("error %q does not mention %q", err.Error(), want)
			}
		}
	})
}
