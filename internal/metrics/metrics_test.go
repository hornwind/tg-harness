package metrics

import (
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
)

// Compile-time guarantees that each exported collector has the expected
// concrete *Vec type. If a declaration's return type ever drifts, this
// stops compiling. The package importing without panicking also proves
// promauto did not detect a duplicate metric name at init time.
var (
	_ *prometheus.CounterVec   = MessagesTotal
	_ *prometheus.CounterVec   = LLMTokensTotal
	_ *prometheus.GaugeVec     = ContextLengthTokens
	_ *prometheus.CounterVec   = ContextObservationsTotal
	_ *prometheus.HistogramVec = LLMResponseDurationSeconds
	_ *prometheus.HistogramVec = SubagentDurationSeconds
	_ *prometheus.CounterVec   = ToolCallsTotal
	_ *prometheus.CounterVec   = OrchestratorSessionsTotal
)

// TestCollectors_NonNil verifies that promauto initialized every exported
// collector at package load time. A nil collector would panic on the first
// WithLabelValues call at runtime.
func TestCollectors_NonNil(t *testing.T) {
	assert.NotNil(t, MessagesTotal, "MessagesTotal must be initialized by promauto")
	assert.NotNil(t, LLMTokensTotal, "LLMTokensTotal must be initialized by promauto")
	assert.NotNil(t, ContextLengthTokens, "ContextLengthTokens must be initialized by promauto")
	assert.NotNil(t, ContextObservationsTotal, "ContextObservationsTotal must be initialized by promauto")
	assert.NotNil(t, LLMResponseDurationSeconds, "LLMResponseDurationSeconds must be initialized by promauto")
	assert.NotNil(t, SubagentDurationSeconds, "SubagentDurationSeconds must be initialized by promauto")
	assert.NotNil(t, ToolCallsTotal, "ToolCallsTotal must be initialized by promauto")
	assert.NotNil(t, OrchestratorSessionsTotal, "OrchestratorSessionsTotal must be initialized by promauto")
}

// TestGenerationInfoKind_Mapping verifies the kind map has exactly seven
// entries mapping the langchaingo fork's capitalized generationInfo keys to
// the lowercase label values used by LLMTokensTotal.
func TestGenerationInfoKind_Mapping(t *testing.T) {
	want := map[string]string{
		"PromptTokens":              "prompt",
		"CompletionTokens":          "completion",
		"TotalTokens":               "total",
		"PromptCachedTokens":        "cached",
		"ReasoningTokens":           "reasoning",
		"ThinkingTokens":            "thinking",
		"CompletionReasoningTokens": "completion_reasoning",
	}
	assert.Len(t, GenerationInfoKind, 7, "exactly seven kind mappings are required")
	assert.Equal(t, want, GenerationInfoKind, "kind mappings must match the contract")
}

// TestCollectors_WithLabelValues_Functional drives each collector through
// its recording path and asserts the value or series-count delta. Unique
// label values isolate each subtest from global-registry noise. Value
// assertions use the mandatory delta pattern: capture before, drive, then
// assert after-before.
func TestCollectors_WithLabelValues_Functional(t *testing.T) {
	t.Run("MessagesTotal counter value increments", func(t *testing.T) {
		c := MessagesTotal.WithLabelValues("facade_msg_chat", "private")
		before := testutil.ToFloat64(c)
		c.Inc()
		assert.Greater(t, testutil.ToFloat64(c)-before, 0.0,
			"Inc must increase the counter value")
	})

	t.Run("LLMTokensTotal counter value increments", func(t *testing.T) {
		c := LLMTokensTotal.WithLabelValues("facade_tok_chat", "default", "prompt")
		before := testutil.ToFloat64(c)
		c.Add(42)
		assert.Greater(t, testutil.ToFloat64(c)-before, 41.0,
			"Add(42) must increase the counter by approximately 42")
	})

	t.Run("ContextLengthTokens gauge sets absolute value", func(t *testing.T) {
		g := ContextLengthTokens.WithLabelValues("facade_gauge_chat")
		g.Set(5000)
		assert.Equal(t, 5000.0, testutil.ToFloat64(g),
			"Set is absolute on a gauge")
	})

	t.Run("ContextObservationsTotal counter value increments", func(t *testing.T) {
		c := ContextObservationsTotal.WithLabelValues("facade_obs_chat")
		before := testutil.ToFloat64(c)
		c.Inc()
		assert.Greater(t, testutil.ToFloat64(c)-before, 0.0,
			"Inc must increase the counter value")
	})

	t.Run("LLMResponseDurationSeconds registers a series", func(t *testing.T) {
		before := testutil.CollectAndCount(LLMResponseDurationSeconds)
		LLMResponseDurationSeconds.WithLabelValues("facade_lat_chat", "default").Observe(1.5)
		assert.Greater(t, testutil.CollectAndCount(LLMResponseDurationSeconds), before,
			"Observe must register a new label series")
	})

	t.Run("SubagentDurationSeconds registers a series", func(t *testing.T) {
		before := testutil.CollectAndCount(SubagentDurationSeconds)
		SubagentDurationSeconds.
			WithLabelValues("default", "general_purpose", "false", "none").
			Observe(5.0)
		assert.Greater(t, testutil.CollectAndCount(SubagentDurationSeconds), before,
			"Observe must register a new label series")
	})

	t.Run("MessagesTotal registers a series", func(t *testing.T) {
		before := testutil.CollectAndCount(MessagesTotal)
		MessagesTotal.WithLabelValues("facade_series_chat", "group").Inc()
		assert.Greater(t, testutil.CollectAndCount(MessagesTotal), before,
			"WithLabelValues must register a new label series")
	})

	t.Run("LLMTokensTotal registers a series", func(t *testing.T) {
		before := testutil.CollectAndCount(LLMTokensTotal)
		LLMTokensTotal.WithLabelValues("facade_series_tok", "default", "completion").Inc()
		assert.Greater(t, testutil.CollectAndCount(LLMTokensTotal), before,
			"WithLabelValues must register a new label series")
	})

	t.Run("ContextLengthTokens registers a series", func(t *testing.T) {
		before := testutil.CollectAndCount(ContextLengthTokens)
		ContextLengthTokens.WithLabelValues("facade_series_gauge").Set(1)
		assert.Greater(t, testutil.CollectAndCount(ContextLengthTokens), before,
			"WithLabelValues must register a new label series")
	})

	t.Run("ContextObservationsTotal registers a series", func(t *testing.T) {
		before := testutil.CollectAndCount(ContextObservationsTotal)
		ContextObservationsTotal.WithLabelValues("facade_series_obs").Inc()
		assert.Greater(t, testutil.CollectAndCount(ContextObservationsTotal), before,
			"WithLabelValues must register a new label series")
	})
}

// TestRecordToolCall drives the exported helper through its recording path
// with the file's mandatory before/after delta pattern; unique label values
// isolate each subtest from global-registry noise.
func TestRecordToolCall(t *testing.T) {
	t.Run("increments the exact label tuple", func(t *testing.T) {
		c := ToolCallsTotal.WithLabelValues("900001", "facade_helper", string(ToolResultError))
		before := testutil.ToFloat64(c)
		RecordToolCall(900001, "facade_helper", ToolResultError)
		assert.Equal(t, before+1, testutil.ToFloat64(c),
			"one RecordToolCall must be exactly one increment on the tuple")
	})

	t.Run("chat ID zero maps to unknown", func(t *testing.T) {
		c := ToolCallsTotal.WithLabelValues("unknown", "facade_helper", string(ToolResultError))
		before := testutil.ToFloat64(c)
		RecordToolCall(0, "facade_helper", ToolResultError)
		assert.Equal(t, before+1, testutil.ToFloat64(c),
			"reserved zero chat ID must label the series unknown, not 0")
	})

	t.Run("decimal chat ID is formatted by the helper", func(t *testing.T) {
		c := ToolCallsTotal.WithLabelValues("900002", "facade_helper", string(ToolResultError))
		before := testutil.ToFloat64(c)
		RecordToolCall(900002, "facade_helper", ToolResultError)
		assert.Equal(t, before+1, testutil.ToFloat64(c))
	})
}

func TestRecordToolCall_FaultSuppressed(t *testing.T) {
	t.Run("nil vector through the seam does not panic", func(t *testing.T) {
		assert.NotPanics(t, func() {
			recordToolCall(nil, 1, "facade_helper", ToolResultError)
		}, "a recording fault must be swallowed, never propagated")
	})
}

// TestRecordOrchestratorSession drives the exported helper through its
// recording path with the file's mandatory before/after delta pattern.
func TestRecordOrchestratorSession(t *testing.T) {
	t.Run("increments the exact label tuple", func(t *testing.T) {
		c := OrchestratorSessionsTotal.WithLabelValues("910001", string(SessionOutcomeFailed))
		before := testutil.ToFloat64(c)
		RecordOrchestratorSession(910001, SessionOutcomeFailed)
		assert.Equal(t, before+1, testutil.ToFloat64(c),
			"one RecordOrchestratorSession must be exactly one increment on the tuple")
	})

	t.Run("chat ID zero maps to unknown", func(t *testing.T) {
		c := OrchestratorSessionsTotal.WithLabelValues("unknown", string(SessionOutcomeSuccess))
		before := testutil.ToFloat64(c)
		RecordOrchestratorSession(0, SessionOutcomeSuccess)
		assert.Equal(t, before+1, testutil.ToFloat64(c),
			"reserved zero chat ID must label the series unknown, not 0")
	})

	t.Run("decimal chat ID is formatted by the helper", func(t *testing.T) {
		c := OrchestratorSessionsTotal.WithLabelValues("910002", string(SessionOutcomeStopped))
		before := testutil.ToFloat64(c)
		RecordOrchestratorSession(910002, SessionOutcomeStopped)
		assert.Equal(t, before+1, testutil.ToFloat64(c))
	})

	t.Run("outcome constants pin their values", func(t *testing.T) {
		assert.Equal(t, SessionOutcome("success"), SessionOutcomeSuccess)
		assert.Equal(t, SessionOutcome("stopped"), SessionOutcomeStopped)
		assert.Equal(t, SessionOutcome("failed"), SessionOutcomeFailed)
	})
}

func TestRecordOrchestratorSession_FaultSuppressed(t *testing.T) {
	t.Run("nil vector through the seam does not panic", func(t *testing.T) {
		assert.NotPanics(t, func() {
			recordOrchestratorSession(nil, 1, SessionOutcomeFailed)
		}, "a recording fault must be swallowed, never propagated")
	})
}
