package agent

import (
	"math"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func usageMap(prompt, completion, total int64) map[string]any {
	return map[string]any{
		"PromptTokens":     prompt,
		"CompletionTokens": completion,
		"TotalTokens":      total,
	}
}

func TestUsageCollector_ZeroValueAndOption(t *testing.T) {
	var zero UsageCollector
	require.Equal(t, ExecutionUsage{}, zero.Snapshot())

	omitted := New(nil, nil)
	require.Nil(t, omitted.options.usageCollector)

	explicitNil := New(nil, nil, WithUsageCollector(nil))
	require.Nil(t, explicitNil.options.usageCollector)

	collector := &UsageCollector{}
	agent := New(nil, nil, WithUsageCollector(collector))
	require.Same(t, collector, agent.options.usageCollector)

	collector.Observe(usageMap(10, 5, 15))
	got := collector.Snapshot()
	got.Compacted.PromptTokens = 999
	got.Current.CompletionTokens = 999
	require.Equal(t,
		ExecutionUsage{Current: TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}},
		collector.Snapshot(),
	)
}

func TestUsageCollector_ObserveValueAndParser(t *testing.T) {
	breakdown := usageMap(10, 5, 15)
	breakdown["PromptCachedTokens"] = int64(7)
	breakdown["PromptAudioTokens"] = int64(3)
	breakdown["ReasoningTokens"] = int64(4)
	breakdown["ThinkingTokens"] = int64(2)
	breakdown["ThinkingContent"] = "ignored"
	breakdown["CompletionReasoningTokens"] = int64(6)
	breakdown["CompletionAudioTokens"] = int64(1)
	breakdown["CompletionAcceptedPredictionTokens"] = int64(8)
	breakdown["CompletionRejectedPredictionTokens"] = int64(9)
	breakdown["Unrelated"] = int64(1000)

	prior := usageMap(100, 20, 120)
	priorTriple := TokenUsage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120}

	cases := []struct {
		name  string
		prior map[string]any
		info  map[string]any
		want  TokenUsage
	}{
		{
			name: "full triple from int64",
			info: usageMap(10, 5, 15),
			want: TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
		},
		{
			name: "whole numeric strings",
			info: map[string]any{
				"PromptTokens":     "120",
				"CompletionTokens": "30",
				"TotalTokens":      "150",
			},
			want: TokenUsage{PromptTokens: 120, CompletionTokens: 30, TotalTokens: 150},
		},
		{
			name: "integral floats",
			info: map[string]any{
				"PromptTokens":     float32(40),
				"CompletionTokens": float64(7),
				"TotalTokens":      float64(47),
			},
			want: TokenUsage{PromptTokens: 40, CompletionTokens: 7, TotalTokens: 47},
		},
		{
			name: "mixed accepted integer kinds",
			info: map[string]any{
				"PromptTokens":     int(11),
				"CompletionTokens": int32(22),
				"TotalTokens":      uint32(33),
			},
			want: TokenUsage{PromptTokens: 11, CompletionTokens: 22, TotalTokens: 33},
		},
		{
			name: "breakdown and unrelated fields ignored",
			info: breakdown,
			want: TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
		},
		{
			name: "missing total is not inferred",
			info: map[string]any{
				"PromptTokens":     10,
				"CompletionTokens": 5,
			},
			want: TokenUsage{PromptTokens: 10, CompletionTokens: 5},
		},
		{
			name:  "partial map replaces whole previous triple",
			prior: prior,
			info:  map[string]any{"PromptTokens": 110},
			want:  TokenUsage{PromptTokens: 110},
		},
		{
			name: "one valid field keeps valid and zeroes invalid",
			info: map[string]any{
				"PromptTokens":     110,
				"CompletionTokens": "bad",
				"TotalTokens":      -5,
			},
			want: TokenUsage{PromptTokens: 110},
		},
		{
			name:  "nil map leaves current unchanged",
			prior: prior,
			info:  nil,
			want:  priorTriple,
		},
		{
			name:  "empty map leaves current unchanged",
			prior: prior,
			info:  map[string]any{},
			want:  priorTriple,
		},
		{
			name:  "all zero map leaves current unchanged",
			prior: prior,
			info:  usageMap(0, 0, 0),
			want:  priorTriple,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var c UsageCollector
			if tc.prior != nil {
				c.Observe(tc.prior)
			}
			c.Observe(tc.info)
			require.Equal(t, tc.want, c.Snapshot().Current)
		})
	}

	t.Run("repeated observe replaces and never adds", func(t *testing.T) {
		var c UsageCollector
		c.Observe(usageMap(10, 1, 11))
		c.Observe(usageMap(20, 2, 22))
		require.Equal(t, TokenUsage{PromptTokens: 20, CompletionTokens: 2, TotalTokens: 22}, c.Snapshot().Current)
	})

	t.Run("invalid inputs leave current unchanged", func(t *testing.T) {
		invalid := []struct {
			name  string
			value any
		}{
			{"fractional float", 72400.7},
			{"fractional string", "12.5"},
			{"negative int", -1},
			{"zero", 0},
			{"padded string", " 12"},
			{"non-numeric string", "abc"},
			{"NaN", math.NaN()},
			{"positive infinity", math.Inf(1)},
			{"negative infinity", math.Inf(-1)},
			{"uint64 overflow", uint64(math.MaxUint64)},
			{"float64 overflow", float64(math.MaxInt64)},
			{"wrong kind struct", struct{}{}},
			{"wrong kind slice", []int{1}},
			{"nil value", nil},
		}
		for _, tc := range invalid {
			t.Run(tc.name, func(t *testing.T) {
				var c UsageCollector
				c.Observe(usageMap(100, 20, 120))
				c.Observe(map[string]any{
					"PromptTokens":     tc.value,
					"CompletionTokens": tc.value,
					"TotalTokens":      tc.value,
				})
				require.Equal(t, TokenUsage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120}, c.Snapshot().Current)
			})
		}
	})

	t.Run("map mutation after observe does not affect snapshot", func(t *testing.T) {
		var c UsageCollector
		info := usageMap(10, 5, 15)
		c.Observe(info)
		info["PromptTokens"] = int64(999)
		info["CompletionTokens"] = int64(999)
		info["TotalTokens"] = int64(999)
		info["Extra"] = int64(999)
		require.Equal(t, TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}, c.Snapshot().Current)
	})

	t.Run("closed segment does not fill missing fields of next segment", func(t *testing.T) {
		var c UsageCollector
		c.Observe(usageMap(100, 20, 120))
		c.closeSegment()
		c.Observe(map[string]any{"PromptTokens": 110})
		require.Equal(t, ExecutionUsage{
			Compacted: TokenUsage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120},
			Current:   TokenUsage{PromptTokens: 110},
		}, c.Snapshot())
	})
}

func TestUsageCollector_WorkedExample(t *testing.T) {
	c := &UsageCollector{}
	observe := func(prompt, completion, total int64) {
		c.Observe(usageMap(prompt, completion, total))
	}
	expect := func(want ExecutionUsage) {
		t.Helper()
		if got := c.Snapshot(); got != want {
			t.Fatalf("snapshot = %+v, want %+v", got, want)
		}
	}

	// Initial response requests tools.
	observe(10000, 1000, 11000)
	expect(ExecutionUsage{Current: TokenUsage{PromptTokens: 10000, CompletionTokens: 1000, TotalTokens: 11000}})

	// Continuation requests tools; the last observation replaces the first.
	observe(12000, 1000, 13000)
	expect(ExecutionUsage{Current: TokenUsage{PromptTokens: 12000, CompletionTokens: 1000, TotalTokens: 13000}})

	// An ineffective rewrite does not close a segment; the collector is untouched.
	expect(ExecutionUsage{Current: TokenUsage{PromptTokens: 12000, CompletionTokens: 1000, TotalTokens: 13000}})

	// Third response requests tools.
	observe(14000, 1000, 15000)
	expect(ExecutionUsage{Current: TokenUsage{PromptTokens: 14000, CompletionTokens: 1000, TotalTokens: 15000}})

	// Successful commit closes the segment before the next model response.
	// If the first call after commit fails before any valid response, this
	// snapshot is already the role total: (14000, 1000, 15000).
	c.closeSegment()
	expect(ExecutionUsage{Compacted: TokenUsage{PromptTokens: 14000, CompletionTokens: 1000, TotalTokens: 15000}})

	// New response fails structured validation: it is still observed as Current.
	observe(7200, 400, 7600)
	expect(ExecutionUsage{
		Compacted: TokenUsage{PromptTokens: 14000, CompletionTokens: 1000, TotalTokens: 15000},
		Current:   TokenUsage{PromptTokens: 7200, CompletionTokens: 400, TotalTokens: 7600},
	})

	// First correction reports no usage: Current is unchanged.
	c.Observe(nil)
	c.Observe(map[string]any{})
	c.Observe(map[string]any{"PromptTokens": 0, "CompletionTokens": 0, "TotalTokens": 0})
	expect(ExecutionUsage{
		Compacted: TokenUsage{PromptTokens: 14000, CompletionTokens: 1000, TotalTokens: 15000},
		Current:   TokenUsage{PromptTokens: 7200, CompletionTokens: 400, TotalTokens: 7600},
	})

	// Second correction succeeds: it replaces only Current.
	observe(7800, 500, 8300)
	want := ExecutionUsage{
		Compacted: TokenUsage{PromptTokens: 14000, CompletionTokens: 1000, TotalTokens: 15000},
		Current:   TokenUsage{PromptTokens: 7800, CompletionTokens: 500, TotalTokens: 8300},
	}
	expect(want)

	// Role total for this execution: (21800, 1500, 23300).
	total := TokenUsage{
		PromptTokens:     want.Compacted.PromptTokens + want.Current.PromptTokens,
		CompletionTokens: want.Compacted.CompletionTokens + want.Current.CompletionTokens,
		TotalTokens:      want.Compacted.TotalTokens + want.Current.TotalTokens,
	}
	if total != (TokenUsage{PromptTokens: 21800, CompletionTokens: 1500, TotalTokens: 23300}) {
		t.Fatalf("role total = %+v, want (21800,1500,23300)", total)
	}
}

func TestUsageCollector_CloseSegmentSaturates(t *testing.T) {
	var c UsageCollector

	c.Observe(usageMap(math.MaxInt64-2, math.MaxInt64-1, math.MaxInt64))
	c.closeSegment()
	require.Equal(t, ExecutionUsage{
		Compacted: TokenUsage{
			PromptTokens:     math.MaxInt64 - 2,
			CompletionTokens: math.MaxInt64 - 1,
			TotalTokens:      math.MaxInt64,
		},
	}, c.Snapshot())

	c.Observe(usageMap(5, 5, 5))
	c.closeSegment()
	require.Equal(t, ExecutionUsage{
		Compacted: TokenUsage{
			PromptTokens:     math.MaxInt64,
			CompletionTokens: math.MaxInt64,
			TotalTokens:      math.MaxInt64,
		},
	}, c.Snapshot())

	c.closeSegment()
	require.Equal(t, ExecutionUsage{
		Compacted: TokenUsage{
			PromptTokens:     math.MaxInt64,
			CompletionTokens: math.MaxInt64,
			TotalTokens:      math.MaxInt64,
		},
	}, c.Snapshot())
}

func isWholeUsageState(got ExecutionUsage, a TokenUsage) bool {
	if got.Current != (TokenUsage{}) && got.Current != a {
		return false
	}
	// The predicate assumes a unit prompt count (a.PromptTokens == 1), so
	// Compacted.PromptTokens equals the number of closed segments.
	k := got.Compacted.PromptTokens
	if k < 0 {
		return false
	}
	return got.Compacted.CompletionTokens == k*a.CompletionTokens &&
		got.Compacted.TotalTokens == k*a.TotalTokens
}

func TestUsageCollector_ConcurrentSnapshots(t *testing.T) {
	const (
		iterations = 200
		readers    = 4
	)
	a := TokenUsage{PromptTokens: 1, CompletionTokens: 10, TotalTokens: 100}
	info := usageMap(a.PromptTokens, a.CompletionTokens, a.TotalTokens)

	var c UsageCollector
	c.Observe(info)

	start := make(chan struct{})
	first := make(chan struct{}, readers)
	done := make(chan struct{})
	var wg sync.WaitGroup
	for range readers {
		wg.Go(func() {
			<-start
			assert.Truef(t, isWholeUsageState(c.Snapshot(), a), "initial snapshot is a torn state")
			first <- struct{}{}
			for {
				select {
				case <-done:
					return
				default:
				}
				got := c.Snapshot()
				assert.Truef(t, isWholeUsageState(got, a), "snapshot = %+v is a torn state", got)
			}
		})
	}

	close(start)
	for range readers {
		<-first
	}

	for range iterations {
		c.closeSegment()
		c.Observe(info)
	}
	close(done)
	wg.Wait()

	require.Equal(t, ExecutionUsage{
		Compacted: TokenUsage{
			PromptTokens:     iterations * a.PromptTokens,
			CompletionTokens: iterations * a.CompletionTokens,
			TotalTokens:      iterations * a.TotalTokens,
		},
		Current: a,
	}, c.Snapshot())
}
