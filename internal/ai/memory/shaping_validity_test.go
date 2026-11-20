package memory

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFactSearchValidityStatus(t *testing.T) {
	now := shapingClock().Add(500 * time.Millisecond)
	past := now.Add(-time.Hour)
	future := now.Add(time.Hour)
	justBefore := now.Add(-time.Nanosecond)
	tests := []struct {
		name       string
		start, end *time.Time
		want       string
	}{
		{"unknown bounds", nil, nil, "unknown"},
		{"unknown start with future end", nil, &future, "unknown"},
		{"unknown start with elapsed end", nil, &past, "ended"},
		{"end exactly at evaluation", &past, &now, "ended"},
		{"future start", &future, nil, "not_started"},
		{"start exactly at evaluation", &now, &future, "within_stored_bounds"},
		{"open after known start", &past, nil, "within_stored_bounds"},
		{"scheduled end", &past, &future, "within_stored_bounds"},
		{"equal bounds", &past, &past, "unknown"},
		{"inverted bounds", &future, &past, "unknown"},
		{"subsecond start", &now, nil, "within_stored_bounds"},
		{"subsecond end", &past, &justBefore, "ended"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			edge := datedEdge("fact", tt.start, tt.end)
			port := &fakeSearchPort{edges: []models.EntityEdge{edge}}
			clockCalls := 0
			shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time {
				clockCalls++
				return now
			}, nil)
			out, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", &FactSearchTemporal{IncludeInvalidated: true})
			require.NoError(t, err)
			env := decodeFacts(t, out)
			require.Len(t, env.Results, 1)
			assert.Equal(t, tt.want, env.Results[0].ValidityStatus)
			assert.Equal(t, now.Format(time.RFC3339Nano), env.EvaluatedAt)
			assert.Equal(t, "server_time", env.Basis)
			assert.Equal(t, 1, clockCalls)
		})
	}
}

func TestFactSearchValidityEvaluationBasis(t *testing.T) {
	now := shapingClock().Add(123456789 * time.Nanosecond)
	start := now.Add(-2 * time.Hour)
	end := now.Add(-time.Hour)
	historical := now.Add(-90 * time.Minute).In(time.FixedZone("offset", 2*60*60))
	tests := []struct {
		name       string
		temporal   *FactSearchTemporal
		wantBasis  string
		wantTime   time.Time
		wantStatus string
		wantCalls  int
	}{
		{"historical instant", &FactSearchTemporal{AsOf: &historical}, "as_of", historical.UTC(), "within_stored_bounds", 0},
		{"ignored as_of", &FactSearchTemporal{AsOf: &historical, IncludeInvalidated: true}, "server_time", now, "ended", 1},
		{"range uses server time", &FactSearchTemporal{InvalidAtBefore: &now}, "server_time", now, "ended", 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			port := &fakeSearchPort{edges: []models.EntityEdge{datedEdge("fact", &start, &end)}}
			calls := 0
			shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time {
				calls++
				return now
			}, nil)
			out, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", tt.temporal)
			require.NoError(t, err)
			env := decodeFacts(t, out)
			require.Len(t, env.Results, 1)
			assert.Equal(t, tt.wantStatus, env.Results[0].ValidityStatus)
			assert.Equal(t, tt.wantTime.Format(time.RFC3339Nano), env.EvaluatedAt)
			assert.Equal(t, tt.wantBasis, env.Basis)
			assert.Equal(t, tt.wantCalls, calls)
		})
	}

	t.Run("default admission and status share one precise instant", func(t *testing.T) {
		start := now.Add(-time.Nanosecond)
		end := now.Add(time.Nanosecond)
		port := &fakeSearchPort{edges: []models.EntityEdge{datedEdge("fact", &start, &end)}}
		calls := 0
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time {
			calls++
			return now.Add(time.Duration(calls-1) * time.Second)
		}, nil)
		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", nil)
		require.NoError(t, err)
		env := decodeFacts(t, out)
		require.Len(t, env.Results, 1)
		assert.Equal(t, "within_stored_bounds", env.Results[0].ValidityStatus)
		assert.Equal(t, start.Format(time.RFC3339Nano), env.Results[0].ValidAt)
		assert.Equal(t, end.Format(time.RFC3339Nano), env.Results[0].InvalidAt)
		assert.Equal(t, now.Format(time.RFC3339Nano), env.EvaluatedAt)
		assert.Equal(t, 1, calls)
	})

	t.Run("empty clipped response retains evaluation metadata", func(t *testing.T) {
		cfg := shapingTestConfig()
		cfg.ResultBudgetBytes = envelope.MinBudgetBytes(cfg.FactsCap * cfg.OverfetchFactor)
		edge := datedEdge("fact", &start, nil)
		edge.UUID = string(make([]byte, cfg.ResultBudgetBytes))
		port := &fakeSearchPort{edges: []models.EntityEdge{edge}}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return now }, nil)
		out, err := shaper.SearchMemoryFacts(t.Context(), "7", "q", nil)
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.Empty(t, env.Results)
		assert.True(t, env.Truncated)
		assert.Equal(t, now.Format(time.RFC3339Nano), env.EvaluatedAt)
		assert.Equal(t, "server_time", env.Basis)
		assert.LessOrEqual(t, len(out), cfg.ResultBudgetBytes)
	})
}
