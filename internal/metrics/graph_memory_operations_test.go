package metrics

import (
	"math"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
)

func TestGraphMemoryUsage(t *testing.T) {
	for _, tc := range []struct {
		name    string
		value   any
		want    float64
		missing float64
	}{
		{"int", int(5), 5, 0}, {"int32", int32(6), 6, 0}, {"int64", int64(7), 7, 0},
		{"float", float64(8), 8, 0}, {"zero", 0, 0, 0}, {"negative", -1, 0, 1},
		{"string", "9", 0, 1}, {"nan", math.NaN(), 0, 1}, {"inf", math.Inf(1), 0, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend := t.Name()
			tokens := GraphMemoryLLMTokens.WithLabelValues(backend, "default", "prompt")
			missing := GraphMemoryLLMUsageMissing.WithLabelValues(backend, "default")
			beforeTokens, beforeMissing := testutil.ToFloat64(tokens), testutil.ToFloat64(missing)
			RecordGraphMemoryLLMUsage(backend, "default", &llms.ContentResponse{Choices: []*llms.ContentChoice{{GenerationInfo: map[string]any{"PromptTokens": tc.value}}, {GenerationInfo: map[string]any{"PromptTokens": 999}}}})
			require.Equal(t, tc.want, testutil.ToFloat64(tokens)-beforeTokens)
			require.Equal(t, tc.missing, testutil.ToFloat64(missing)-beforeMissing)
		})
	}
	t.Run("missing", func(t *testing.T) {
		backend := t.Name()
		missing := GraphMemoryLLMUsageMissing.WithLabelValues(backend, "small")
		before := testutil.ToFloat64(missing)
		RecordGraphMemoryLLMUsage(backend, "small", nil)
		require.Equal(t, before, testutil.ToFloat64(missing))
		RecordGraphMemoryLLMUsage(backend, "small", &llms.ContentResponse{})
		RecordGraphMemoryLLMUsage(backend, "small", &llms.ContentResponse{Choices: []*llms.ContentChoice{nil}})
		require.Equal(t, before+2, testutil.ToFloat64(missing))
	})
}
