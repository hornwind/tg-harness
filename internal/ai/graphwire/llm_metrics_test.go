package graphwire

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
)

func histogramCount(t *testing.T, observer prometheus.Observer) uint64 {
	t.Helper()
	var sample dto.Metric
	require.NoError(t, observer.(prometheus.Metric).Write(&sample))
	return sample.GetHistogram().GetSampleCount()
}

func TestLLMMetricsAccountRejectedResponsesBeforeRetry(t *testing.T) {
	backend := "graphwire-metrics-retry"
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		content := "not JSON"
		if calls == 2 {
			content = `{"answer":42}`
		}
		if calls == 3 {
			content = `{"answer":"ok"}`
		}
		body := chatBody(content)
		body["usage"] = map[string]any{"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
		if err := json.NewEncoder(w).Encode(body); err != nil {
			t.Errorf("encoding response: %v", err)
		}
	}))
	defer server.Close()
	registerBackend(t, backend, false, server.URL)
	adapter := newTestAdapter(t, &fakePool{}, backend, backend, func(context.Context, time.Duration) error { return nil }, nil)
	tokens := metrics.GraphMemoryLLMTokens.WithLabelValues(backend, "default", "total")
	retries := metrics.GraphMemoryLLMRetries.WithLabelValues(backend, "default")
	missing := metrics.GraphMemoryLLMUsageMissing.WithLabelValues(backend, "default")
	invalid := metrics.GraphMemoryLLMAttemptDuration.WithLabelValues(backend, "default", "invalid_response")
	success := metrics.GraphMemoryLLMAttemptDuration.WithLabelValues(backend, "default", "success")
	beforeTokens, beforeRetries, beforeMissing := testutil.ToFloat64(tokens), testutil.ToFloat64(retries), testutil.ToFloat64(missing)
	beforeInvalid, beforeSuccess := histogramCount(t, invalid), histogramCount(t, success)
	_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.NoError(t, err)
	require.Equal(t, 3, calls)
	require.Equal(t, float64(42), testutil.ToFloat64(tokens)-beforeTokens)
	require.Equal(t, float64(2), testutil.ToFloat64(retries)-beforeRetries)
	require.Equal(t, beforeMissing, testutil.ToFloat64(missing))
	require.Equal(t, beforeInvalid+2, histogramCount(t, invalid))
	require.Equal(t, beforeSuccess+1, histogramCount(t, success))
}

func TestLLMMetricsPoolRejectionHasNoUsage(t *testing.T) {
	backend := "graphwire-metrics-pool-rejection"
	server, _ := newScriptedServer(t, []scriptedResp{{status: http.StatusOK, content: `{"answer":"ok"}`}})
	registerBackend(t, backend, false, server.URL)
	adapter := newTestAdapter(t, &fakePool{failWith: errors.New("pool stopped")}, backend, backend, nil, nil)
	rejected := metrics.GraphMemoryLLMAttemptDuration.WithLabelValues(backend, "small", "pool_rejected")
	missing := metrics.GraphMemoryLLMUsageMissing.WithLabelValues(backend, "small")
	beforeRejected, beforeMissing := histogramCount(t, rejected), testutil.ToFloat64(missing)
	_, err := adapter.Generate(t.Context(), llm.TierSmall, baseMessages(), testSchema())
	require.Error(t, err)
	require.Equal(t, beforeRejected+1, histogramCount(t, rejected))
	require.Equal(t, beforeMissing, testutil.ToFloat64(missing))
}
