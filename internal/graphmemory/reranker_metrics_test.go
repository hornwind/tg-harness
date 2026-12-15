package graphmemory

import (
	"context"
	"errors"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
)

type measuredRerankerStub struct {
	ctx   context.Context
	query string
	texts []string
	err   error
}

func (s *measuredRerankerStub) Rerank(ctx context.Context, query string, texts []string) ([]crossencoder.ScoredIndex, error) {
	s.ctx, s.query, s.texts = ctx, query, texts
	return []crossencoder.ScoredIndex{{Index: 0, Score: 0.75}}, s.err
}

func TestMeasuredRerankerPreservesBoundary(t *testing.T) {
	for _, tc := range []struct {
		name   string
		texts  []string
		err    error
		result string
	}{
		{name: "success", texts: []string{"first", "second"}, result: "success"},
		{name: "failure", texts: []string{"first"}, err: errors.New("provider failed"), result: "error"},
		{name: "empty", result: "success"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			histogram := metrics.GraphMemoryDependencyDuration.WithLabelValues("reranker", tc.result).(prometheus.Metric)
			batch := metrics.GraphMemoryDependencyBatchItems.WithLabelValues("reranker").(prometheus.Metric)
			var before, after, beforeBatch, afterBatch dto.Metric
			require.NoError(t, histogram.Write(&before))
			require.NoError(t, batch.Write(&beforeBatch))
			stub := &measuredRerankerStub{err: tc.err}
			ctx := t.Context()
			scores, err := (measuredReranker{client: stub}).Rerank(ctx, "question", tc.texts)
			require.Equal(t, tc.err, err)
			require.Equal(t, []crossencoder.ScoredIndex{{Index: 0, Score: 0.75}}, scores)
			require.Same(t, ctx, stub.ctx)
			require.Equal(t, "question", stub.query)
			require.Equal(t, tc.texts, stub.texts)
			require.NoError(t, histogram.Write(&after))
			require.NoError(t, batch.Write(&afterBatch))
			observations := uint64(0)
			if len(tc.texts) > 0 {
				observations = 1
			}
			require.Equal(t, before.GetHistogram().GetSampleCount()+observations, after.GetHistogram().GetSampleCount())
			require.Equal(t, beforeBatch.GetHistogram().GetSampleSum()+float64(len(tc.texts)), afterBatch.GetHistogram().GetSampleSum())
		})
	}
}
