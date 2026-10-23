package msghandler

import (
	"fmt"
	"strconv"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// trackLLMCall wraps an llm.GenerateContent call with latency and token
// recording. Latency is ALWAYS observed (even on error or when recordTokens
// is false). Tokens are recorded ONLY when recordTokens is true AND the
// response carries GenerationInfo. Any panic inside recording is recovered,
// logged, and swallowed -- a metrics bug must never break a chat reply.
//
// The deferred recover guards ONLY the recording code, not generateFn itself.
// generateFn is called BEFORE the recover is registered, so a panic raised by
// the LLM call propagates to the caller rather than being masked. Because the
// returns are named and already assigned by generateFn, a recording panic
// leaves the real response and error intact; the recover never assigns to them.
func trackLLMCall(
	chatID int64,
	backendName string,
	recordTokens bool,
	generateFn func() (*llms.ContentResponse, error),
) (resp *llms.ContentResponse, err error) {
	start := time.Now()

	// Invoke generateFn before registering the recover. A panic here is a
	// caller-side failure and must propagate, not be swallowed.
	resp, err = generateFn()

	// From here on, any panic comes from recording code. With named returns
	// already set by generateFn, the recover only logs -- it never touches
	// resp or err, so the caller still sees the real LLM result.
	defer func() {
		if r := recover(); r != nil {
			log.WithString("component", "metrics").
				WithAny("panic", r).
				Error("metrics recording panicked; swallowed to protect chat reply")
		}
	}()

	chatIDStr := strconv.FormatInt(chatID, 10)
	elapsed := time.Since(start).Seconds()
	// Latency is observed unconditionally: a failed call still consumed
	// wall-clock time, and that data is essential for diagnosing timeouts.
	metrics.LLMResponseDurationSeconds.WithLabelValues(chatIDStr, backendName).Observe(elapsed)

	// recordTokens=false skips the GenerationInfo read entirely (not just the
	// additions). This prevents summarization/compaction tokens from leaking
	// into chat-scoped series on the shared toolCallHandler path.
	if recordTokens && resp != nil && len(resp.Choices) > 0 {
		recordTokensFromGenerationInfo(chatID, backendName, resp)
	}

	return resp, err
}

// recordTokensFromGenerationInfo walks the response's GenerationInfo map and
// adds each known token kind to the LLMTokensTotal counter. Missing keys,
// unsupported value types, and nil-or-empty GenerationInfo are skipped
// silently. The entire body is guarded by a deferred recover so a malformed
// map or unexpected provider quirk can never break a chat reply.
func recordTokensFromGenerationInfo(chatID int64, backendName string, resp *llms.ContentResponse) {
	defer func() {
		if r := recover(); r != nil {
			log.WithString("component", "metrics").
				WithAny("panic", r).
				Error("token recording panicked; swallowed to protect chat reply")
		}
	}()

	if len(resp.Choices) == 0 {
		return
	}
	generationInfo := resp.Choices[0].GenerationInfo
	if len(generationInfo) == 0 {
		return
	}

	chatIDStr := strconv.FormatInt(chatID, 10)
	for genInfoKey, kindLabel := range metrics.GenerationInfoKind {
		raw, ok := generationInfo[genInfoKey]
		if !ok {
			continue
		}
		// Mirror the type-switch in parseCurrentContextLength (int, int32,
		// int64); float64 is added as a harmless superset since some
		// providers decode token counts as float64.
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
			log.WithString("component", "metrics").
				WithString("gen_info_key", genInfoKey).
				WithString("type", fmt.Sprintf("%T", raw)).
				Debug("skipping unsupported generationInfo value type")
			continue
		}
		if value < 0 {
			continue
		}
		metrics.LLMTokensTotal.WithLabelValues(chatIDStr, backendName, kindLabel).Add(value)
	}
}
