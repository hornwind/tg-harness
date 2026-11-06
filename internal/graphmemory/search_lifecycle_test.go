package graphmemory

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// newSearchLifecycleEnv builds a GraphMemory over a lazy, never-connected
// root. The search path's first provider touch is the query embedding
// (a cosine-carrying recipe embeds before any statement dispatches), so
// the admission and drain behavior of public Search is observable without
// a server; any dispatch would surface as a connection failure.
func newSearchLifecycleEnv(t *testing.T) (*GraphMemory, *fakeEmbedder) {
	t.Helper()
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
	emb := &fakeEmbedder{}
	g, err := New(falkorStorageFor(root), &scriptedLLM{}, emb, nil, Config{GroupID: testGroupID})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return g, emb
}

// stubbornEmbedder ignores its context and returns only on the test's
// manual release, so only actual completion ends the call. It proves
// Close's drain holds on search work a context cancellation cannot stop.
type stubbornEmbedder struct {
	inner   embedder.Embedder
	entered chan struct{}
	release chan struct{}
}

func (s *stubbornEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	s.entered <- struct{}{}
	<-s.release
	return s.inner.EmbedBatch(context.Background(), texts)
}

// Close must interrupt a search blocked inside the query embedding and
// still drain: the operation finishes before Close returns.
func TestCloseInterruptsBlockedSearchAndDrains(t *testing.T) {
	t.Parallel()
	g, _ := newSearchLifecycleEnv(t)
	blocked := &blockingEmbedder{
		inner:   g.emb,
		entered: make(chan struct{}, 1),
		release: make(chan struct{}),
	}
	g.emb = blocked

	outcome := make(chan error, 1)
	go func() {
		_, err := g.Search(t.Context(), search.SearchInput{
			Query:  "semantic query",
			Recipe: &search.NodeHybridRRF,
		})
		outcome <- err
	}()
	<-blocked.entered

	if err := g.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	select {
	case err := <-outcome:
		if !isCancelledKind(err) || !errors.Is(err, context.Canceled) {
			t.Fatalf("interrupted search error = %v, want the Canceled kind wrapping the shutdown cancellation", err)
		}
	default:
		t.Fatal("the blocked search was still running when Close returned")
	}
}

// Caller-visible completion, not cancellation, ends context-ignoring
// search work: Close holds until the blocked search actually finishes.
func TestCloseDrainsContextIgnoringSearchWork(t *testing.T) {
	t.Parallel()
	g, _ := newSearchLifecycleEnv(t)
	stubborn := &stubbornEmbedder{
		inner:   g.emb,
		entered: make(chan struct{}, 1),
		release: make(chan struct{}),
	}
	g.emb = stubborn

	outcome := make(chan error, 1)
	go func() {
		_, err := g.Search(t.Context(), search.SearchInput{
			Query:  "stubborn query",
			Recipe: &search.NodeHybridRRF,
		})
		outcome <- err
	}()
	<-stubborn.entered

	closed := make(chan error, 1)
	go func() { closed <- g.Close() }()
	select {
	case err := <-closed:
		t.Fatalf("Close returned while context-ignoring search work was still tracked: %v", err)
	case <-time.After(200 * time.Millisecond):
	}

	close(stubborn.release)
	select {
	case err := <-closed:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Close did not return after the blocking search completed")
	}
	select {
	case err := <-outcome:
		// The never-connected root turns the search's first statement
		// dispatch into a failure; only completion matters here.
		if err == nil {
			t.Fatal("the drain-held search completed without the expected dispatch failure")
		}
	default:
		t.Fatal("the blocking search had not finished when Close returned")
	}
}

// Post-close Search rejects with the Canceled kind carrying the shutdown
// sentinel before any dependency runs - blank and non-blank queries alike,
// because admission precedes the blank-query short-circuit.
func TestSearchRejectsPostCloseBeforeDependencies(t *testing.T) {
	t.Parallel()
	g, emb := newSearchLifecycleEnv(t)
	if err := g.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	for name, query := range map[string]string{"blank": "   ", "live": "anything"} {
		_, err := g.Search(t.Context(), search.SearchInput{
			Query:  query,
			Recipe: &search.NodeHybridRRF,
		})
		if !errors.Is(err, grapherr.ErrShutdown) {
			t.Fatalf("post-close %s Search = %v, want the shutdown sentinel", name, err)
		}
		if !isCancelledKind(err) {
			t.Fatalf("post-close %s Search = %v, want the Canceled kind", name, err)
		}
	}
	if peak := emb.peak.Load(); peak != 0 {
		t.Fatalf("post-close Search reached the embedder: peak in flight %d", peak)
	}
	if err := g.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}
