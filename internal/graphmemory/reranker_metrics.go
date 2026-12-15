package graphmemory

import (
	"context"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/metrics"
)

type measuredReranker struct {
	client crossencoder.CrossEncoder
}

func (r measuredReranker) Rerank(ctx context.Context, query string, texts []string) ([]crossencoder.ScoredIndex, error) {
	started := time.Now()
	result, err := r.client.Rerank(ctx, query, texts)
	if len(texts) > 0 {
		metrics.RecordGraphMemoryDependency("reranker", len(texts), started, err)
	}
	return result, err
}
