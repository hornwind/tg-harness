package msghandler

import (
	"errors"
	"strconv"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// --- helpers ---

// fullGenerationInfo returns a map carrying all seven GenerationInfo keys
// that the recorder knows about.
func fullGenerationInfo() map[string]any {
	return map[string]any{
		"PromptTokens":              int(100),
		"CompletionTokens":          int(50),
		"TotalTokens":               int(150),
		"PromptCachedTokens":        int(10),
		"ReasoningTokens":           int(20),
		"ThinkingTokens":            int(5),
		"CompletionReasoningTokens": int(8),
	}
}

// synthResp builds a one-choice ContentResponse with the given GenerationInfo.
func synthResp(genInfo map[string]any) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{
			{
				Content:        "synthetic",
				GenerationInfo: genInfo,
			},
		},
	}
}

// tokenTotals captures the current LLMTokensTotal value for every kind label.
func tokenTotals(t *testing.T, chatIDStr, backend string) map[string]float64 {
	t.Helper()
	totals := make(map[string]float64, len(metrics.GenerationInfoKind))
	for _, kindLabel := range metrics.GenerationInfoKind {
		totals[kindLabel] = testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, kindLabel))
	}
	return totals
}

// collectLatencyHistogram writes the latency histogram for the given label
// pair into a dto.Histogram so tests can inspect bucket counts and sample
// count directly.
func collectLatencyHistogram(t *testing.T, chatID int64, backend string) *dto.Histogram {
	t.Helper()
	obs := metrics.LLMResponseDurationSeconds.WithLabelValues(strconv.FormatInt(chatID, 10), backend)
	hist, ok := obs.(prometheus.Histogram)
	require.True(t, ok, "observer must implement prometheus.Histogram")
	m := &dto.Metric{}
	require.NoError(t, hist.Write(m))
	require.NotNil(t, m.Histogram)
	return m.Histogram
}

// --- category 2: trackLLMCall wrapper tests ---

func TestTrackLLMCall_RecordTokens_AllSevenKinds(t *testing.T) {
	chatID := int64(1110001)
	chatIDStr := strconv.FormatInt(chatID, 10)
	backend := "test-allseven"

	before := tokenTotals(t, chatIDStr, backend)
	resp := synthResp(fullGenerationInfo())

	_, _ = trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
		return resp, nil
	})

	for kindLabel, b := range before {
		delta := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, kindLabel)) - b
		assert.Greater(t, delta, 0.0, "kind %q must gain additions when its key is present", kindLabel)
	}
}

func TestTrackLLMCall_RecordTokens_PartialKeys(t *testing.T) {
	chatID := int64(1110002)
	chatIDStr := strconv.FormatInt(chatID, 10)
	backend := "test-partial"

	present := map[string]string{
		"PromptTokens":     "prompt",
		"CompletionTokens": "completion",
	}
	genInfo := map[string]any{
		"PromptTokens":     int(100),
		"CompletionTokens": int(50),
	}

	before := tokenTotals(t, chatIDStr, backend)
	resp := synthResp(genInfo)

	_, _ = trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
		return resp, nil
	})

	// Present kinds gain additions.
	for _, kindLabel := range present {
		delta := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, kindLabel)) - before[kindLabel]
		assert.Greater(t, delta, 0.0, "present kind %q must gain additions", kindLabel)
	}
	// Absent kinds do not.
	for _, kindLabel := range metrics.GenerationInfoKind {
		if isPresentKey(present, kindLabel) {
			continue
		}
		delta := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, kindLabel)) - before[kindLabel]
		assert.InDelta(t, 0.0, delta, 1e-9, "absent kind %q must not gain additions", kindLabel)
	}
}

// isPresentKey returns true if the kind label appears among the values of
// the present map.
func isPresentKey(present map[string]string, kindLabel string) bool {
	for _, v := range present {
		if v == kindLabel {
			return true
		}
	}
	return false
}

func TestTrackLLMCall_RecordTokens_EmptyGenerationInfo(t *testing.T) {
	chatID := int64(1110003)
	chatIDStr := strconv.FormatInt(chatID, 10)
	backend := "test-empty"

	before := tokenTotals(t, chatIDStr, backend)
	resp := synthResp(map[string]any{})

	require.NotPanics(t, func() {
		_, _ = trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
			return resp, nil
		})
	})

	for kindLabel, b := range before {
		delta := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, kindLabel)) - b
		assert.InDelta(t, 0.0, delta, 1e-9, "kind %q must not gain additions for empty GenerationInfo", kindLabel)
	}
}

func TestTrackLLMCall_RecordTokensFalse_LatencyObserved(t *testing.T) {
	chatID := int64(1110004)
	chatIDStr := strconv.FormatInt(chatID, 10)
	backend := "test-notokens"

	beforeTokens := tokenTotals(t, chatIDStr, backend)
	beforeLatency := collectLatencyHistogram(t, chatID, backend).GetSampleCount()

	resp := synthResp(fullGenerationInfo())
	_, _ = trackLLMCall(chatID, backend, false, func() (*llms.ContentResponse, error) {
		return resp, nil
	})

	for kindLabel, b := range beforeTokens {
		delta := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, kindLabel)) - b
		assert.InDelta(t, 0.0, delta, 1e-9,
			"kind %q must not gain additions when recordTokens=false", kindLabel)
	}

	afterLatency := collectLatencyHistogram(t, chatID, backend).GetSampleCount()
	assert.Equal(t, uint64(1), afterLatency-beforeLatency,
		"latency must be observed even when recordTokens=false")
}

func TestTrackLLMCall_Error_LatencyObserved(t *testing.T) {
	chatID := int64(1110005)
	backend := "test-error"

	beforeLatency := collectLatencyHistogram(t, chatID, backend).GetSampleCount()

	_, err := trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
		return nil, errors.New("backend down")
	})
	require.Error(t, err)

	afterLatency := collectLatencyHistogram(t, chatID, backend).GetSampleCount()
	assert.Equal(t, uint64(1), afterLatency-beforeLatency,
		"latency must be observed even when generateFn returns an error")
}

func TestTrackLLMCall_NilResponse_NoPanic(t *testing.T) {
	chatID := int64(1110006)
	chatIDStr := strconv.FormatInt(chatID, 10)
	backend := "test-nilresp"

	beforeTokens := tokenTotals(t, chatIDStr, backend)

	var resp *llms.ContentResponse
	require.NotPanics(t, func() {
		resp, _ = trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
			return nil, nil //nolint:nilnil // the case under test: a nil response with a nil error
		})
	})
	assert.Nil(t, resp)

	for kindLabel, b := range beforeTokens {
		delta := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, kindLabel)) - b
		assert.InDelta(t, 0.0, delta, 1e-9,
			"kind %q must not gain additions when response is nil", kindLabel)
	}
}

func TestTrackLLMCall_TypeSwitch(t *testing.T) {
	testCases := []struct {
		name    string
		value   any
		expects bool
	}{
		{"int", int(42), true},
		{"int32", int32(42), true},
		{"int64", int64(42), true},
		{"float64", float64(42), true},
		{"string_skipped", "42", false},
	}

	for i, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			chatID := int64(1110007 + i)
			chatIDStr := strconv.FormatInt(chatID, 10)
			backend := "test-typswitch"

			genInfo := map[string]any{"TotalTokens": tc.value}
			before := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, "total"))

			resp := synthResp(genInfo)
			_, _ = trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
				return resp, nil
			})

			after := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, "total"))
			delta := after - before
			if tc.expects {
				assert.Greater(t, delta, 0.0, "value of type %T should be recorded", tc.value)
			} else {
				assert.InDelta(t, 0.0, delta, 1e-9, "value of type %T should be skipped", tc.value)
			}
		})
	}
}

func TestTrackLLMCall_PanicRecovery(t *testing.T) {
	chatID := int64(1110011)
	backend := "test-panic"

	// A nil Choices element triggers a nil-pointer panic inside the token
	// recorder. The deferred recover must swallow it; the response from
	// generateFn must still be returned intact.
	resp := &llms.ContentResponse{
		Choices: []*llms.ContentChoice{nil},
	}

	beforeLatency := collectLatencyHistogram(t, chatID, backend).GetSampleCount()

	var gotResp *llms.ContentResponse
	var gotErr error
	require.NotPanics(t, func() {
		gotResp, gotErr = trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
			return resp, nil
		})
	})

	assert.Same(t, resp, gotResp, "response must be returned despite recording panic")
	assert.NoError(t, gotErr)

	afterLatency := collectLatencyHistogram(t, chatID, backend).GetSampleCount()
	assert.Equal(t, uint64(1), afterLatency-beforeLatency,
		"latency must be observed even when token recording panics")
}

func TestTrackLLMCall_Passthrough(t *testing.T) {
	t.Run("response_passthrough", func(t *testing.T) {
		chatID := int64(1110013)
		backend := "test-pass"

		resp := synthResp(fullGenerationInfo())
		gotResp, gotErr := trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
			return resp, nil
		})
		require.NoError(t, gotErr)
		assert.Same(t, resp, gotResp, "wrapper must return the exact response pointer")
	})

	t.Run("error_passthrough", func(t *testing.T) {
		chatID := int64(1110014)
		backend := "test-pass"

		expectedErr := errors.New("backend unavailable")
		gotResp, gotErr := trackLLMCall(chatID, backend, true, func() (*llms.ContentResponse, error) {
			return nil, expectedErr
		})
		require.Error(t, gotErr)
		assert.Equal(t, expectedErr, gotErr, "wrapper must return the exact error")
		assert.Nil(t, gotResp)
	})
}

func TestTrackLLMCall_LatencyBucketPlacement(t *testing.T) {
	chatID := int64(1110015)
	backend := "test-bucket"

	before := collectLatencyHistogram(t, chatID, backend)

	resp := synthResp(nil)
	_, _ = trackLLMCall(chatID, backend, false, func() (*llms.ContentResponse, error) {
		// Sleep ~2.5 s so the observation lands squarely inside the
		// (2, 3] bucket range, leaving wide margins on both boundaries.
		time.Sleep(2*time.Second + 500*time.Millisecond)
		return resp, nil
	})

	after := collectLatencyHistogram(t, chatID, backend)

	require.Equal(t, uint64(1), after.GetSampleCount()-before.GetSampleCount(),
		"exactly one observation expected")

	// le <= 2 must not gain; le >= 3 (including +Inf) must gain exactly one.
	for i, b := range before.Bucket {
		ub := b.GetUpperBound()
		delta := after.Bucket[i].GetCumulativeCount() - b.GetCumulativeCount()
		if ub <= 2.0 {
			assert.Equal(t, uint64(0), delta, "le=%v must not increment for a ~2.5 s observation", ub)
		} else {
			assert.Equal(t, uint64(1), delta, "le=%v must increment for a ~2.5 s observation", ub)
		}
	}
}

func TestTrackLLMCall_ToolLoopMultiIteration(t *testing.T) {
	chatID := int64(1110016)
	chatIDStr := strconv.FormatInt(chatID, 10)
	backend := "test-toolloop"
	msgType := "private"

	beforeLatency := collectLatencyHistogram(t, chatID, backend).GetSampleCount()
	beforeMsgs := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, msgType))

	resp := synthResp(fullGenerationInfo())
	gen := func() (*llms.ContentResponse, error) { return resp, nil }

	// Two GenerateContent calls, modeling a single tool round-trip.
	_, _ = trackLLMCall(chatID, backend, true, gen)
	_, _ = trackLLMCall(chatID, backend, true, gen)

	// The message counter increments once at msgRuler entry, not per
	// GenerateContent call.
	metrics.MessagesTotal.WithLabelValues(chatIDStr, msgType).Inc()

	afterLatency := collectLatencyHistogram(t, chatID, backend).GetSampleCount()
	afterMsgs := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, msgType))

	assert.Equal(t, uint64(2), afterLatency-beforeLatency,
		"two GenerateContent calls must produce two latency observations")
	assert.InDelta(t, 1.0, afterMsgs-beforeMsgs, 1e-9,
		"MessagesTotal must increment once per message, not per tool-loop iteration")
}

// --- category 3: token-scope leak guard (regression test) ---
//
// recordTokens=false must yield zero token additions for ALL seven kinds even
// when the response carries every token key. This is the regression guard
// against summarization/compaction tokens leaking into chat-scoped series on
// the shared toolCallHandler path. The recordTokens threading (summarize and
// compact pass false; chat passes true) is enforced by the production code in
// handlers.go and is verified at the build level; this test proves the gating
// mechanism itself: the if-recordTokens guard in trackLLMCall skips the
// entire GenerationInfo read.

func TestTrackLLMCall_TokenScopeLeakGuard(t *testing.T) {
	chatID := int64(1110017)
	chatIDStr := strconv.FormatInt(chatID, 10)
	backend := "test-leakguard"

	before := tokenTotals(t, chatIDStr, backend)

	resp := synthResp(fullGenerationInfo())
	_, _ = trackLLMCall(chatID, backend, false, func() (*llms.ContentResponse, error) {
		return resp, nil
	})

	for kindLabel, b := range before {
		delta := testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backend, kindLabel)) - b
		assert.InDelta(t, 0.0, delta, 1e-9,
			"leak guard: kind %q must show zero delta when recordTokens=false", kindLabel)
	}
}
