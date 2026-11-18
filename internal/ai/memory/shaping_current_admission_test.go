package memory

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

type currentAdmissionPort struct {
	fakeSearchPort
	beforeSearch func()
}

func (p *currentAdmissionPort) Search(ctx context.Context, in search.SearchInput) (search.Results, error) {
	p.beforeSearch()
	return p.fakeSearchPort.Search(ctx, in)
}

func TestCurrentFactAdmissionMatchesExplicitAsOfBeforeSearch(t *testing.T) {
	clock := shapingClock()
	createdAfter := clock.Add(-24 * time.Hour)
	for _, tc := range []struct {
		name     string
		implicit *FactSearchTemporal
		explicit *FactSearchTemporal
	}{
		{"default", nil, &FactSearchTemporal{AsOf: &clock}},
		{"empty temporal", &FactSearchTemporal{}, &FactSearchTemporal{AsOf: &clock}},
		{"created only", &FactSearchTemporal{CreatedAtAfter: &createdAfter}, &FactSearchTemporal{AsOf: &clock, CreatedAtAfter: &createdAfter}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			explicitPort := &fakeSearchPort{}
			explicitShaper := NewSearchShaper(explicitPort, shapingTestConfig(), func() time.Time { return clock }, nil)
			_, err := explicitShaper.SearchMemoryFacts(t.Context(), "7", "member preferences", tc.explicit)
			require.NoError(t, err)
			require.Len(t, explicitPort.searchInputs, 1)

			clockReads := 0
			implicitPort := &currentAdmissionPort{beforeSearch: func() {
				assert.Equal(t, 1, clockReads, "capture the current instant before the bounded search runs")
			}}
			implicitShaper := NewSearchShaper(implicitPort, shapingTestConfig(), func() time.Time {
				clockReads++
				return clock
			}, nil)
			_, err = implicitShaper.SearchMemoryFacts(t.Context(), "7", "member preferences", tc.implicit)
			require.NoError(t, err)
			require.Len(t, implicitPort.searchInputs, 1)
			assert.Equal(t, 1, clockReads, "one captured instant defines current validity")
			assert.Equal(t, explicitPort.searchInputs[0].EdgeFilter, implicitPort.searchInputs[0].EdgeFilter,
				"default and created-only admission must constrain candidates like an explicit as_of at the same instant")
		})
	}
}

// boundedAdmissionPort applies the engine's temporal admission before its limit.
type boundedAdmissionPort struct{ fakeSearchPort }

func (p *boundedAdmissionPort) Search(ctx context.Context, in search.SearchInput) (search.Results, error) {
	result, err := p.fakeSearchPort.Search(ctx, in)
	if len(result.Edges) > in.Recipe.Limit {
		result.Edges = result.Edges[:in.Recipe.Limit]
	}
	return result, err
}

func TestCurrentFactAdmissionPreservesBoundedCandidateWindow(t *testing.T) {
	clock := shapingClock()
	ended := clock.Add(-time.Hour)
	future := clock.Add(time.Hour)
	port := &boundedAdmissionPort{fakeSearchPort: fakeSearchPort{edges: []models.EntityEdge{
		{UUID: "past", InvalidAt: &ended},
		{UUID: "future", ValidAt: &future},
		{UUID: "current", Fact: "Member likes tea"},
	}}}
	cfg := shapingTestConfig()
	cfg.FactsCap, cfg.OverfetchFactor = 1, 1
	shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)
	out, err := shaper.SearchMemoryFacts(t.Context(), "7", "member preferences", nil)
	require.NoError(t, err)
	require.Equal(t, []string{"current"}, resultUUIDs(decodeFacts(t, out)))
	require.Equal(t, []string{"7"}, port.searchInputs[0].GroupIDs)
}
