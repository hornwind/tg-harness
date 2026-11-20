package search

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// blockedReranker reports entry and then waits for the context it was
// handed, the propagation shape an orchestrator-owned shutdown relies on:
// the reranker must run under the context the public search carried in,
// so canceling that context interrupts the provider wait.
type blockedReranker struct {
	entered chan struct{}
}

func (b *blockedReranker) Rerank(ctx context.Context, _ string, _ []string) ([]crossencoder.ScoredIndex, error) {
	b.entered <- struct{}{}
	<-ctx.Done()
	return nil, grapherr.NewCancelledError("blocked-reranker", ctx.Err())
}

// The cross-encoder stage runs under the caller's context end to end:
// canceling the context passed to the entry interrupts a reranker
// blocked mid-provider-call, and the failure surfaces as the Canceled
// kind wrapping the cancellation cause. This is the leg Close cancels
// through when it interrupts a search whose reranker respects context.
func TestCrossEncoderRunsUnderEntryContext(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	reranker := &blockedReranker{entered: make(chan struct{}, 1)}
	env.deps.Reranker = reranker

	env.edge.responses[MethodBM25] = candidatesOf("rc-1", "rc-2")
	for _, id := range []string{"rc-1", "rc-2"} {
		env.reader.edges[id] = models.EntityEdge{UUID: id, Fact: id}
	}
	recipe := &Recipe{Name: "ce-blocked", Scope: ScopeEdge, Methods: []Method{MethodBM25}, Reranker: RerankerCrossEncoder, Limit: 10}

	ctx, cancel := context.WithCancel(t.Context())
	outcome := make(chan error, 1)
	go func() {
		_, err := Entry(ctx, env.deps, SearchInput{Query: "reranker blocking", Recipe: recipe})
		outcome <- err
	}()
	<-reranker.entered
	cancel()

	select {
	case err := <-outcome:
		gErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || gErr.Kind != grapherr.KindCancelled {
			t.Fatalf("error = %+v, want the Canceled kind", err)
		}
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("error = %v, want the cancellation cause wrapped", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("canceling the entry context did not interrupt the blocked reranker")
	}
}
