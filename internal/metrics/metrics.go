package metrics

import (
	"math"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

// llmLatencyBuckets covers the observed 0.5-120s LLM latency range.
// prometheus.DefBuckets caps at 10s and would collapse most observations
// into the +Inf bucket, hiding the distribution.
var llmLatencyBuckets = []float64{0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 60, 90, math.Inf(1)}

// subagentBuckets gives percentile resolution across the 1-300s range
// that subagent runs routinely occupy.
var subagentBuckets = []float64{1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 300, math.Inf(1)}

// MessagesTotal counts processed incoming messages partitioned by chat and
// carriage message type. It is the entry-point counter for the bot pipeline.
var MessagesTotal = promauto.NewCounterVec(
	prometheus.CounterOpts{
		Name: "bot_messages_total",
		Help: "Processed incoming messages per chat.",
	},
	[]string{"chat_id", "msg_type"},
)

// LLMTokensTotal counts tokens consumed per LLM call. The "kind" label value
// must come from the GenerationInfoKind map so the spelling stays consistent
// across instrumentation sites.
var LLMTokensTotal = promauto.NewCounterVec(
	prometheus.CounterOpts{
		Name: "llm_tokens_total",
		Help: "Tokens per LLM call.",
	},
	[]string{"chat_id", "backend", "kind"},
)

// ContextLengthTokens reports the total token count of the most recent
// completed generation for a chat. It mirrors the value used as the
// compaction threshold, so it is not input-only. Pair every Set with an
// increment of ContextObservationsTotal so stale gauges are detectable.
var ContextLengthTokens = promauto.NewGaugeVec(
	prometheus.GaugeOpts{
		Name: "llm_context_length_tokens",
		Help: "Total tokens of the last completed generation (mirrors the compaction-threshold value; not input-only).",
	},
	[]string{"chat_id"},
)

// ContextObservationsTotal counts how many times ContextLengthTokens was set.
// A gauge reading without a matching recent observation count signals staleness.
var ContextObservationsTotal = promauto.NewCounterVec(
	prometheus.CounterOpts{
		Name: "llm_context_observations_total",
		Help: "Number of times the context gauge was set (staleness pairing).",
	},
	[]string{"chat_id"},
)

// LLMResponseDurationSeconds times a single GenerateContent call. Buckets are
// tuned for the observed LLM latency distribution; see llmLatencyBuckets.
var LLMResponseDurationSeconds = promauto.NewHistogramVec(
	prometheus.HistogramOpts{
		Name:    "llm_response_duration_seconds",
		Help:    "Wall-clock of one GenerateContent call.",
		Buckets: llmLatencyBuckets,
	},
	[]string{"chat_id", "backend"},
)

// SubagentDurationSeconds times a subagent run. Buckets are tuned for the
// 1-300s subagent runtime range; see subagentBuckets.
var SubagentDurationSeconds = promauto.NewHistogramVec(
	prometheus.HistogramOpts{
		Name:    "subagent_duration_seconds",
		Help:    "Subagent run wall-clock (from result.Duration).",
		Buckets: subagentBuckets,
	},
	[]string{"backend", "agent_name", "cron", "job_name"},
)

// GenerationInfoKind maps the langchaingo fork's capitalized generationInfo
// map keys to the lowercase "kind" label value used by LLMTokensTotal.
//
// SUBSET WARNING: these seven kinds are overlapping categories, not a
// partition. cached is a subset of prompt; reasoning, thinking, and
// completion_reasoning are subsets of completion; and total = prompt +
// completion. Summing all seven over-counts by roughly 2.5x. Query each kind
// independently; total is the authoritative cost figure.
var GenerationInfoKind = map[string]string{
	"PromptTokens":              "prompt",
	"CompletionTokens":          "completion",
	"TotalTokens":               "total",
	"PromptCachedTokens":        "cached",
	"ReasoningTokens":           "reasoning",
	"ThinkingTokens":            "thinking",
	"CompletionReasoningTokens": "completion_reasoning",
}
