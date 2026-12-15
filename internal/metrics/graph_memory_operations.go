package metrics

import (
	"math"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var GraphMemoryOperationDuration = promauto.NewHistogramVec(prometheus.HistogramOpts{
	Name: "graph_memory_operation_duration_seconds", Help: "Elapsed time of active graph memory operations, including tool and engine boundaries.", Buckets: subagentBuckets,
}, []string{"operation", "result"})

var GraphMemoryLLMAttemptDuration = promauto.NewHistogramVec(prometheus.HistogramOpts{
	Name: "graph_memory_llm_attempt_duration_seconds", Help: "Graph memory generation attempts from pool submission through response validation; pool_rejected never ran.", Buckets: llmLatencyBuckets,
}, []string{"backend", "tier", "result"})

var GraphMemoryLLMTokens = promauto.NewCounterVec(prometheus.CounterOpts{
	Name: "graph_memory_llm_tokens_total", Help: "Reported graph memory generation tokens; token kinds overlap and must not be summed.",
}, []string{"backend", "tier", "kind"})

var GraphMemoryLLMRetries = promauto.NewCounterVec(prometheus.CounterOpts{
	Name: "graph_memory_llm_retries_total", Help: "Additional graph memory generation attempts after the initial attempt.",
}, []string{"backend", "tier"})

var GraphMemoryLLMUsageMissing = promauto.NewCounterVec(prometheus.CounterOpts{
	Name: "graph_memory_llm_usage_missing_total", Help: "Graph memory responses with no usable adapter-visible token usage; provider omissions synthesized as zero by a client cannot be distinguished.",
}, []string{"backend", "tier"})

var GraphMemoryDependencyDuration = promauto.NewHistogramVec(prometheus.HistogramOpts{
	Name: "graph_memory_dependency_duration_seconds", Help: "Elapsed time of configured graph memory embedding requests and reranker calls.", Buckets: llmLatencyBuckets,
}, []string{"dependency", "result"})

var GraphMemoryDependencyBatchItems = promauto.NewHistogramVec(prometheus.HistogramOpts{
	Name: "graph_memory_dependency_batch_items", Help: "Actual texts or documents in each graph memory dependency request.", Buckets: []float64{1, 2, 4, 8, 16, 32, 64, 128, 256, 512},
}, []string{"dependency"})

// RecordGraphMemoryLLMUsage runs before content validation, so rejected responses
// still account for their reported usage. Zero usage is a reported observation.
func RecordGraphMemoryLLMUsage(backend, tier string, response *llms.ContentResponse) {
	if response == nil {
		return
	}
	found := false
	if len(response.Choices) > 0 && response.Choices[0] != nil {
		for key, kind := range GenerationInfoKind {
			raw, ok := response.Choices[0].GenerationInfo[key]
			if !ok {
				continue
			}
			var value float64
			switch v := raw.(type) {
			case int:
				value = float64(v)
			case int32:
				value = float64(v)
			case int64:
				value = float64(v)
			case float64:
				value = v
			default:
				continue
			}
			if value < 0 || math.IsNaN(value) || math.IsInf(value, 0) {
				continue
			}
			found = true
			GraphMemoryLLMTokens.WithLabelValues(backend, tier, kind).Add(value)
		}
	}
	if !found {
		GraphMemoryLLMUsageMissing.WithLabelValues(backend, tier).Inc()
	}
}

func RecordGraphMemoryDependency(dependency string, items int, started time.Time, err error) {
	result := "success"
	if err != nil {
		result = "error"
	}
	GraphMemoryDependencyDuration.WithLabelValues(dependency, result).Observe(time.Since(started).Seconds())
	GraphMemoryDependencyBatchItems.WithLabelValues(dependency).Observe(float64(items))
}
