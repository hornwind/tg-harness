package config

import (
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/stretchr/testify/require"
)

func TestGraphMemoryFusionDefaultsAndPartialYAML(t *testing.T) {
	cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n")
	require.NoError(t, err)
	require.Equal(t, DefaultGraphMemoryConfig().Search.Fusion, cfg.GraphMemory.Search.Fusion)
	for _, method := range []string{"rrf", "softmax", "smooth_rrf", "linear", "power", "exponential"} {
		t.Run(method, func(t *testing.T) {
			cfg, err := loadGraphMemoryYAML(t, fmt.Sprintf("graph_memory:\n  search:\n    fusion:\n      method: %s\n", method))
			require.NoError(t, err)
			require.NoError(t, cfg.validateGraphMemory())
			options := cfg.GraphMemory.Search.Fusion.Options()
			require.Equal(t, search.FusionMethod(method), options.Method)
			require.Equal(t, 1.0, options.BM25Weight)
			require.Equal(t, 1.0, options.CosineTemperature)
			require.Equal(t, "minmax", options.Normalization)
		})
	}
	cfg, err = loadGraphMemoryYAML(t, "graph_memory:\n  search:\n    fusion:\n      bm25_weight: 0\n")
	require.NoError(t, err)
	require.NoError(t, cfg.validateGraphMemory())
	require.Zero(t, cfg.GraphMemory.Search.Fusion.BM25Weight)
	require.Equal(t, 1.0, cfg.GraphMemory.Search.Fusion.CosineWeight)
	var bare GraphMemoryFusionConfig
	require.Nil(t, bare.Options())
	bare.BM25Weight = 1
	require.NotNil(t, bare.Options())
	require.Error(t, bare.Options().Validate(), "partial nonzero config must not silently select legacy")
}

func TestGraphMemoryFusionEnvironmentAllLeaves(t *testing.T) {
	for key, value := range map[string]string{"METHOD": "power", "RANK_CONSTANT": "2", "BM25_WEIGHT": "0", "COSINE_WEIGHT": "3", "BM25_TEMPERATURE": "0.25", "COSINE_TEMPERATURE": "4", "NORMALIZATION": "l2", "POWER": "2"} {
		t.Setenv("TG_BOT_GRAPHMEMORY_SEARCH_FUSION_"+key, value)
	}
	cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n")
	require.NoError(t, err)
	require.NoError(t, cfg.validateGraphMemory())
	require.Equal(t, GraphMemoryFusionConfig{Method: search.FusionPower, RankConstant: 2, BM25Weight: 0, CosineWeight: 3, BM25Temperature: 0.25, CosineTemperature: 4, Normalization: "l2", Power: 2}, cfg.GraphMemory.Search.Fusion)
}

func TestGraphMemoryFusionInvalidWhileDisabled(t *testing.T) {
	for _, input := range []string{"method: unknown", "normalization: unknown", "rank_constant: -1", "rank_constant: .inf", "bm25_weight: -.inf", "cosine_weight: .nan", "bm25_weight: 0\n      cosine_weight: 0", "method: softmax\n      bm25_temperature: 0", "method: exponential\n      cosine_temperature: -1", "method: power\n      power: .nan", "method: power\n      power: 0"} {
		t.Run(input, func(t *testing.T) {
			cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n  search:\n    fusion:\n      "+input+"\n")
			if err == nil {
				err = cfg.validateGraphMemory()
			}
			require.Error(t, err)
		})
	}
}
