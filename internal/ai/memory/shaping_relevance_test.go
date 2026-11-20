package memory

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestSearchShaperConfiguredCosineFloors(t *testing.T) {
	cfg := shapingTestConfig()
	require.NoError(t, yaml.Unmarshal([]byte("node_min_cosine_score: 0.6\nfacts_min_cosine_score: 0.8\nnode_min_bm25_score: 1.5\nfacts_min_bm25_score: 2.5\n"), &cfg))
	port := &fakeSearchPort{}
	shaper := NewSearchShaper(port, cfg, nil, nil)
	_, err := shaper.SearchNodes(t.Context(), "42", "node")
	require.NoError(t, err)
	_, err = shaper.SearchMemoryFacts(t.Context(), "42", "fact", nil)
	require.NoError(t, err)
	require.Len(t, port.searchInputs, 2)
	require.InDelta(t, 0.6, port.searchInputs[0].Recipe.MinScore, 1e-12)
	require.InDelta(t, 0.8, port.searchInputs[1].Recipe.MinScore, 1e-12)
	require.Equal(t, 1.5, port.searchInputs[0].Recipe.BM25MinScore)
	require.Equal(t, 2.5, port.searchInputs[1].Recipe.BM25MinScore)
	require.Equal(t, 0.6, search.NodeHybridRRF.MinScore)
	require.Equal(t, 0.6, search.EdgeHybridRRF.MinScore)
	require.Zero(t, search.NodeHybridRRF.BM25MinScore)
	require.Zero(t, search.EdgeHybridRRF.BM25MinScore)
}

func TestSearchShaperCosineOmissionAndZero(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input string
		want  float64
	}{
		{name: "omitted", want: 0.6},
		{name: "zero", input: "node_min_cosine_score: 0\nfacts_min_cosine_score: 0\n", want: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := shapingTestConfig()
			require.NoError(t, yaml.Unmarshal([]byte(tc.input), &cfg))
			port := &fakeSearchPort{}
			shaper := NewSearchShaper(port, cfg, nil, nil)
			_, err := shaper.SearchNodes(t.Context(), "42", "node")
			require.NoError(t, err)
			_, err = shaper.SearchMemoryFacts(t.Context(), "42", "fact", nil)
			require.NoError(t, err)
			for _, in := range port.searchInputs {
				require.Equal(t, tc.want, in.Recipe.MinScore)
				require.Zero(t, in.Recipe.BM25MinScore)
			}
		})
	}
}
