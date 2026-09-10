package metrics

import (
	"fmt"
	"math"

	"github.com/hornwind/tg-harness/pkg/logging"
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

// ToolCallsTotal counts tool invocations partitioned by tool name, call
// result, and chat. Tools join this shared vector by passing their own
// registered tool name as the "tool" label value instead of declaring new
// metrics. The "result" vocabulary is a small bounded set per tool;
// "error" is the universal value for any path returning an error.
// Record through RecordToolCall, which owns label application and the
// fault guard.
var ToolCallsTotal = promauto.NewCounterVec(
	prometheus.CounterOpts{
		Name: "tool_calls_total",
		Help: "Tool invocations per tool, result, and chat.",
	},
	[]string{"chat_id", "tool", "result"},
)

// OrchestratorSessionsTotal counts orchestrator session completions
// partitioned by chat and terminal outcome. It counts settled sessions, not
// tool-call acks: the agent tool's Call-exit values on tool_calls_total
// measure the synchronous exit, while this counter records the asynchronous
// outcome of the session goroutine. The two series measure different events
// and must never be summed. Record through RecordOrchestratorSession, which
// owns label application and the fault guard.
var OrchestratorSessionsTotal = promauto.NewCounterVec(
	prometheus.CounterOpts{
		Name: "orchestrator_sessions_total",
		Help: "Orchestrator session completions per terminal outcome and chat.",
	},
	[]string{"chat_id", "outcome"},
)

// ToolResult is the label type for the "result" dimension of ToolCallsTotal.
// Values are typed constants so ad-hoc or misspelled strings fail to compile.
// The universal error value lives here; each tool declares its own success
// vocabulary constants of this type in its own package.
type ToolResult string

// ToolResultError is the universal result value for every tool path that
// returns a non-nil error.
const ToolResultError ToolResult = "error"

// RecordToolCall increments ToolCallsTotal for one tool invocation. A chatID
// of 0 is the reserved value for a chat that could not be resolved from the
// request context; it labels the series "unknown". All other values format
// as their decimal string. A fault inside the recording path is suppressed:
// the increment is dropped and nothing propagates to the caller.
func RecordToolCall(chatID int64, tool string, result ToolResult) {
	recordToolCall(ToolCallsTotal, chatID, tool, result)
}

// recordToolCall is the recording step. It takes the vector so tests can
// inject a fault without touching the package collector or exporting a
// seam. The recover guard lives here so a metrics fault cannot break a
// tool result, and it cannot mask panics from the caller.
func recordToolCall(vec *prometheus.CounterVec, chatID int64, tool string, result ToolResult) {
	defer func() {
		if r := recover(); r != nil {
			logging.GetLogger().
				WithString("component", "metrics").
				WithString("metric", "tool_calls_total").
				WithError(fmt.Errorf("%v", r)).
				Warn("tool call recording panicked; increment dropped")
		}
	}()
	chatIDStr := fmt.Sprintf("%d", chatID)
	if chatID == 0 {
		chatIDStr = "unknown"
	}
	vec.WithLabelValues(chatIDStr, tool, string(result)).Inc()
}

// SessionOutcome is the label type for the "outcome" dimension of
// OrchestratorSessionsTotal. Values are typed constants so ad-hoc or
// misspelled strings fail to compile. They mirror the orchestrator session
// outcome vocabulary: success, stopped, failed.
type SessionOutcome string

// Terminal orchestrator session outcomes.
const (
	SessionOutcomeSuccess SessionOutcome = "success"
	SessionOutcomeStopped SessionOutcome = "stopped"
	SessionOutcomeFailed  SessionOutcome = "failed"
)

// RecordOrchestratorSession increments OrchestratorSessionsTotal for one
// settled session. A chatID of 0 is the reserved value for a chat that could
// not be resolved; it labels the series "unknown". All other values format as
// their decimal string. A fault inside the recording path is suppressed: the
// increment is dropped and nothing propagates into session teardown.
func RecordOrchestratorSession(chatID int64, outcome SessionOutcome) {
	recordOrchestratorSession(OrchestratorSessionsTotal, chatID, outcome)
}

// recordOrchestratorSession is the recording step. It takes the vector so
// tests can inject a fault without touching the package collector or
// exporting a seam. The recover guard lives here so a metrics fault cannot
// break session teardown, and it cannot mask panics from the caller.
func recordOrchestratorSession(vec *prometheus.CounterVec, chatID int64, outcome SessionOutcome) {
	defer func() {
		if r := recover(); r != nil {
			logging.GetLogger().
				WithString("component", "metrics").
				WithString("metric", "orchestrator_sessions_total").
				WithError(fmt.Errorf("%v", r)).
				Warn("session outcome recording panicked; increment dropped")
		}
	}()
	chatIDStr := fmt.Sprintf("%d", chatID)
	if chatID == 0 {
		chatIDStr = "unknown"
	}
	vec.WithLabelValues(chatIDStr, string(outcome)).Inc()
}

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
