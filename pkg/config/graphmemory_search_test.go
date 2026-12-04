package config

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestGraphMemorySearchScoreValidationYAML(t *testing.T) {
	type scoreCase struct {
		value string
		valid bool
	}
	cosineCases := []scoreCase{
		{value: "0", valid: true},
		{value: "1", valid: true},
		{value: "0.6", valid: true},
		{value: "-0.01", valid: false},
		{value: "-1", valid: false},
		{value: "1.01", valid: false},
		{value: ".nan", valid: false},
		{value: ".inf", valid: false},
		{value: "-.inf", valid: false},
		{value: "invalid", valid: false},
	}
	bm25Cases := []scoreCase{
		{value: "0", valid: true},
		{value: "1.5", valid: true},
		{value: "-0.01", valid: false},
		{value: ".nan", valid: false},
		{value: ".inf", valid: false},
		{value: "-.inf", valid: false},
		{value: "invalid", valid: false},
	}
	rerankerCases := []scoreCase{
		{value: "0", valid: true},
		{value: "1", valid: true},
		{value: "0.5", valid: true},
		{value: "-0.01", valid: false},
		{value: "1.01", valid: false},
		{value: ".nan", valid: false},
	}

	for _, group := range []struct {
		fields []string
		cases  []scoreCase
	}{
		{fields: []string{"node_min_cosine_score", "facts_min_cosine_score"}, cases: cosineCases},
		{fields: []string{"node_min_bm25_score", "facts_min_bm25_score"}, cases: bm25Cases},
		{fields: []string{"reranker_min_score"}, cases: rerankerCases},
	} {
		for _, field := range group.fields {
			for _, tc := range group.cases {
				t.Run(field+"/"+tc.value, func(t *testing.T) {
					cfg, err := loadGraphMemoryYAML(t, fmt.Sprintf("graph_memory:\n  search:\n    %s: %s\n", field, tc.value))
					if err == nil {
						err = cfg.validateGraphMemory()
					}
					if tc.valid {
						require.NoError(t, err)
					} else {
						require.Error(t, err)
					}
				})
			}
		}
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
		{name: "maximum cosine", input: "node_min_cosine_score: 1\n    facts_min_cosine_score: 1", want: scorePointer(1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  search:\n    "+tc.input+"\n")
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
		cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n")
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
		cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n")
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
