package memory

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func TestFactComparisonPairs(t *testing.T) {
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	middle := start.Add(time.Hour)
	end := middle.Add(time.Hour)
	base := models.EntityEdge{UUID: "one", Name: "LIKES", SourceNodeUUID: "member", TargetNodeUUID: "tea", Fact: "Member likes tea", ValidAt: &start, InvalidAt: &end}
	for _, tc := range []struct {
		name   string
		change func(*models.EntityEdge)
		want   string
	}{
		{"compatible preference remains unverified", func(e *models.EntityEdge) { e.TargetNodeUUID = "coffee"; e.Fact = "Member likes coffee" }, "overlap"},
		{"same endpoints different account", func(e *models.EntityEdge) { e.Fact = "Member said they dislike tea" }, "overlap"},
		{"unknown end", func(e *models.EntityEdge) { e.InvalidAt = nil; e.Fact = "Member may like tea" }, "unknown"},
		{"different members same target", func(e *models.EntityEdge) { e.SourceNodeUUID = "other"; e.Fact = "Other likes tea" }, ""},
		{"same wording", func(e *models.EntityEdge) { e.Fact = " MEMBER  likes TEA " }, ""},
		{"different relation", func(e *models.EntityEdge) { e.Name = "DISLIKES" }, ""},
		{"disjoint boundary", func(e *models.EntityEdge) { e.ValidAt = &end; e.InvalidAt = nil; e.Fact = "Member now dislikes tea" }, ""},
		{"missing endpoint", func(e *models.EntityEdge) { e.TargetNodeUUID = ""; e.Fact = "Member likes something" }, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			other := base
			other.UUID = "two"
			other.ValidAt = &middle
			tc.change(&other)
			pairs := factComparisonPairs([]models.EntityEdge{base, other})
			if tc.want == "" {
				require.Empty(t, pairs)
				return
			}
			require.Len(t, pairs, 1)
			require.Equal(t, [2]string{"one", "two"}, pairs[0].FactUUIDs)
			require.Equal(t, tc.want, pairs[0].TemporalOverlap)
		})
	}
	t.Run("blank earlier assertion", func(t *testing.T) {
		one, two := base, base
		one.Fact = "   "
		two.UUID = "two"
		require.Empty(t, factComparisonPairs([]models.EntityEdge{one, two}))
	})
	t.Run("generic relation", func(t *testing.T) {
		one, two := base, base
		one.Name, two.Name = "RELATES_TO", "RELATES_TO"
		two.UUID, two.Fact = "two", "Member likes coffee"
		require.Empty(t, factComparisonPairs([]models.EntityEdge{one, two}))
	})
	t.Run("nearest earlier counterpart", func(t *testing.T) {
		one, two, three := base, base, base
		two.UUID, two.Fact = "two", "Member likes coffee"
		three.UUID, three.Fact = "three", "Member likes juice"
		pairs := factComparisonPairs([]models.EntityEdge{one, two, three})
		require.Len(t, pairs, 2)
		require.Equal(t, [2]string{"two", "three"}, pairs[1].FactUUIDs)
	})
}

func TestSearchFactsComparisonUsesOnlyReturnedResults(t *testing.T) {
	port := &fakeSearchPort{edges: []models.EntityEdge{
		{UUID: "one", Name: "LIKES", SourceNodeUUID: "member", TargetNodeUUID: "tea", Fact: "Member likes tea"},
		{UUID: "two", Name: "LIKES", SourceNodeUUID: "member", TargetNodeUUID: "coffee", Fact: "Member likes coffee"},
		{UUID: "three", Name: "LIKES", SourceNodeUUID: "member", TargetNodeUUID: "juice", Fact: "Member likes juice"},
	}}
	cfg := shapingTestConfig()
	cfg.FactsCap = 2
	shaper := NewSearchShaper(port, cfg, shapingClock, nil)
	out, err := shaper.SearchMemoryFacts(t.Context(), "7", "member preferences", nil)
	require.NoError(t, err)
	var env envelope.FactEnvelope
	require.NoError(t, json.Unmarshal([]byte(out), &env))
	require.Len(t, env.Results, 2)
	require.Equal(t, "LIKES", env.Results[0].Name)
	require.Len(t, env.ComparisonPairs, 1)
	require.Equal(t, [2]string{"one", "two"}, env.ComparisonPairs[0].FactUUIDs)
	require.Equal(t, "unknown", env.ComparisonPairs[0].TemporalOverlap)
	require.True(t, env.Truncated)
}
