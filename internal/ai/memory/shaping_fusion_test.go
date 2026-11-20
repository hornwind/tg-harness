package memory

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/require"
)

func TestSearchShaperFusionPropagation(t *testing.T) {
	for _, rerank := range []bool{false, true} {
		t.Run(map[bool]string{false: "rrf", true: "cross encoder"}[rerank], func(t *testing.T) {
			cfg := shapingTestConfig()
			cfg.RerankerEnabled = rerank
			cfg.Fusion = config.GraphMemoryFusionConfig{Method: search.FusionSoftmax, BM25Weight: 0, CosineWeight: 2, BM25Temperature: 0.5, CosineTemperature: 3, Normalization: "l2", Power: 2}
			port := &fakeSearchPort{}
			shaper := NewSearchShaper(port, cfg, nil, nil)
			_, err := shaper.SearchNodes(t.Context(), "42", "node")
			require.NoError(t, err)
			_, err = shaper.SearchMemoryFacts(t.Context(), "42", "fact", nil)
			require.NoError(t, err)
			require.Len(t, port.searchInputs, 2)
			for _, in := range port.searchInputs {
				require.Equal(t, cfg.Fusion.Options(), in.Recipe.Fusion)
				want := search.RerankerRRF
				if rerank {
					want = search.RerankerCrossEncoder
				}
				require.Equal(t, want, in.Recipe.Reranker)
			}
			port.searchInputs[0].Recipe.Fusion.CosineWeight = 99
			require.Equal(t, 2.0, port.searchInputs[1].Recipe.Fusion.CosineWeight)
			require.Nil(t, search.NodeHybridRRF.Fusion)
			require.Nil(t, search.EdgeHybridRRF.Fusion)
		})
	}
}

func TestSearchShaperBareFusionStaysLegacy(t *testing.T) {
	cfg := shapingTestConfig()
	cfg.Fusion = config.GraphMemoryFusionConfig{}
	port := &fakeSearchPort{}
	shaper := NewSearchShaper(port, cfg, nil, nil)
	_, err := shaper.SearchNodes(t.Context(), "42", "node")
	require.NoError(t, err)
	_, err = shaper.SearchMemoryFacts(t.Context(), "42", "fact", nil)
	require.NoError(t, err)
	for _, in := range port.searchInputs {
		require.Nil(t, in.Recipe.Fusion)
	}
}
