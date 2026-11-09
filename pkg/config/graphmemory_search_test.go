package config

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestGraphMemorySearchScoreValidationYAML(t *testing.T) {
	for _, field := range []string{"node_min_cosine_score", "facts_min_cosine_score", "node_min_bm25_score", "facts_min_bm25_score"} {
		for _, value := range []string{".nan", ".inf", "-.inf", "invalid"} {
			t.Run(field+"/"+value, func(t *testing.T) {
				cfg, err := loadGraphMemoryYAML(t, fmt.Sprintf("graphmemory:\n  search:\n    %s: %s\n", field, value))
				if err == nil {
					err = cfg.validateGraphMemory()
				}
				require.Error(t, err)
			})
		}
	}
	for _, input := range []string{
		"node_min_cosine_score: -1.01",
		"node_min_cosine_score: 1.01",
		"facts_min_cosine_score: -1.01",
		"facts_min_cosine_score: 1.01",
		"node_min_bm25_score: -0.01",
		"facts_min_bm25_score: -0.01",
	} {
		t.Run(input, func(t *testing.T) {
			cfg, err := loadGraphMemoryYAML(t, "graphmemory:\n  search:\n    "+input+"\n")
			require.NoError(t, err)
			require.Error(t, cfg.validateGraphMemory())
		})
	}
}

func TestGraphMemorySearchScoreDecode(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input string
		want  *float64
		bm25  float64
	}{
		{name: "omitted"},
		{name: "explicit zero", input: "node_min_cosine_score: 0\n    facts_min_cosine_score: 0", want: new(float64)},
		{name: "configured", input: "node_min_cosine_score: 0.6\n    facts_min_cosine_score: 0.6\n    node_min_bm25_score: 1.5\n    facts_min_bm25_score: 1.5", want: scorePointer(0.6), bm25: 1.5},
		{name: "minimum cosine", input: "node_min_cosine_score: -1\n    facts_min_cosine_score: -1", want: scorePointer(-1)},
		{name: "maximum cosine", input: "node_min_cosine_score: 1\n    facts_min_cosine_score: 1", want: scorePointer(1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadGraphMemoryYAML(t, "graphmemory:\n  search:\n    "+tc.input+"\n")
			require.NoError(t, err)
			require.NoError(t, cfg.validateGraphMemory())
			require.Equal(t, tc.want, cfg.GraphMemory.Search.NodeMinCosineScore)
			require.Equal(t, tc.want, cfg.GraphMemory.Search.FactsMinCosineScore)
			require.Equal(t, tc.bm25, cfg.GraphMemory.Search.NodeMinBM25Score)
			require.Equal(t, tc.bm25, cfg.GraphMemory.Search.FactsMinBM25Score)
		})
	}
}

func TestGraphMemorySearchScoreEnvironmentWithoutFileKeys(t *testing.T) {
	for _, key := range []string{
		"TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_COSINE_SCORE",
		"TG_BOT_GRAPHMEMORY_SEARCH_FACTS_MIN_COSINE_SCORE",
		"TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_BM25_SCORE",
		"TG_BOT_GRAPHMEMORY_SEARCH_FACTS_MIN_BM25_SCORE",
	} {
		t.Setenv(key, "")
	}
	t.Run("omitted", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, "graphmemory:\n  enabled: false\n")
		require.NoError(t, err)
		require.Nil(t, cfg.GraphMemory.Search.NodeMinCosineScore)
		require.Nil(t, cfg.GraphMemory.Search.FactsMinCosineScore)
		require.Zero(t, cfg.GraphMemory.Search.NodeMinBM25Score)
		require.Zero(t, cfg.GraphMemory.Search.FactsMinBM25Score)
	})
	t.Run("configured", func(t *testing.T) {
		t.Setenv("TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_COSINE_SCORE", "0")
		t.Setenv("TG_BOT_GRAPHMEMORY_SEARCH_FACTS_MIN_COSINE_SCORE", "0.7")
		t.Setenv("TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_BM25_SCORE", "1.25")
		t.Setenv("TG_BOT_GRAPHMEMORY_SEARCH_FACTS_MIN_BM25_SCORE", "2.5")
		cfg, err := loadGraphMemoryYAML(t, "graphmemory:\n  enabled: false\n")
		require.NoError(t, err)
		require.Equal(t, scorePointer(0), cfg.GraphMemory.Search.NodeMinCosineScore)
		require.Equal(t, scorePointer(0.7), cfg.GraphMemory.Search.FactsMinCosineScore)
		require.Equal(t, 1.25, cfg.GraphMemory.Search.NodeMinBM25Score)
		require.Equal(t, 2.5, cfg.GraphMemory.Search.FactsMinBM25Score)
	})
}

func scorePointer(score float64) *float64 {
	return &score
}
