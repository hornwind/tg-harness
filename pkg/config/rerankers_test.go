package config

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// validRerankerConfig returns a structurally valid llama.cpp reranker entry.
func validRerankerConfig() RerankerConfig {
	return RerankerConfig{
		Name:           "bge-m3-reranker",
		BaseURL:        "http://192.168.66.77:8181",
		APIKey:         "SECRET-reranker-key-42",
		Model:          "bge-reranker-v2-m3-q8_0",
		Protocol:       RerankerProtocolLlamaCpp,
		RequestTimeout: "30s",
	}
}

func TestRerankerConfigValidate(t *testing.T) {
	tests := []struct {
		name          string
		mutate        func(*RerankerConfig)
		expectError   bool
		errorContains string
	}{
		{name: "valid llamacpp entry passes", mutate: func(*RerankerConfig) {}},
		{name: "valid tei entry passes", mutate: func(r *RerankerConfig) { r.Protocol = RerankerProtocolTEI }},
		{name: "omitted protocol defaults to tei", mutate: func(r *RerankerConfig) { r.Protocol = "" }},
		{
			name:          "empty name rejected",
			mutate:        func(r *RerankerConfig) { r.Name = "" },
			expectError:   true,
			errorContains: "missing name",
		},
		{
			name:          "empty url rejected",
			mutate:        func(r *RerankerConfig) { r.BaseURL = "" },
			expectError:   true,
			errorContains: "missing url",
		},
		{
			name:          "relative url rejected",
			mutate:        func(r *RerankerConfig) { r.BaseURL = "192.168.66.77:8181" },
			expectError:   true,
			errorContains: "invalid url",
		},
		{
			name:          "empty model rejected",
			mutate:        func(r *RerankerConfig) { r.Model = "" },
			expectError:   true,
			errorContains: "missing model",
		},
		{
			name:          "unknown protocol rejected",
			mutate:        func(r *RerankerConfig) { r.Protocol = "openai" },
			expectError:   true,
			errorContains: "protocol",
		},
		{
			name:          "unparsable timeout rejected",
			mutate:        func(r *RerankerConfig) { r.RequestTimeout = "abc" },
			expectError:   true,
			errorContains: "invalid request_timeout",
		},
		{
			name:          "zero timeout rejected",
			mutate:        func(r *RerankerConfig) { r.RequestTimeout = "0s" },
			expectError:   true,
			errorContains: "non-positive request_timeout",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			entry := validRerankerConfig()
			tt.mutate(&entry)
			err := entry.Validate()
			if tt.expectError {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.errorContains)
				assert.NotContains(t, err.Error(), entry.APIKey)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestConfigValidateRerankerEntries(t *testing.T) {
	newConfig := func(entries ...RerankerConfig) Config {
		return Config{
			TgToken:   "test-token",
			Aletheia:  DefaultAletheiaConfig(),
			Worker:    DefaultWorkerConfig(),
			ChatWiki:  DefaultChatWikiConfig(),
			Rerankers: entries,
		}
	}

	t.Run("valid entry list passes", func(t *testing.T) {
		second := validRerankerConfig()
		second.Name = "secondary"
		cfg := newConfig(validRerankerConfig(), second)
		assert.NoError(t, cfg.validate())
	})

	t.Run("duplicate names fail", func(t *testing.T) {
		cfg := newConfig(validRerankerConfig(), validRerankerConfig())
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "duplicate reranker name")
		assert.Contains(t, err.Error(), "bge-m3-reranker")
	})

	t.Run("invalid entry fails without graphmemory section", func(t *testing.T) {
		bad := validRerankerConfig()
		bad.RequestTimeout = "abc"
		cfg := newConfig(bad)
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "rerankers configuration error (entry 0)")
		assert.Contains(t, err.Error(), "invalid request_timeout")
	})
}

func TestRerankerSectionUnmarshal(t *testing.T) {
	t.Run("full section decodes", func(t *testing.T) {
		yamlContent := `
rerankers:
  - name: "bge-m3-reranker"
    url: "http://192.168.66.77:8181"
    api_key: "reranker"
    model: "bge-reranker-v2-m3-q8_0"
    protocol: llamacpp
    request_timeout: "30s"
  - name: "tei-reranker"
    url: "http://tei.local:8080"
    model: "bge-reranker-v2-m3"
    request_timeout: "1m"
`
		cfg := &Config{}
		require.NoError(t, yaml.Unmarshal([]byte(yamlContent), cfg))
		require.Len(t, cfg.Rerankers, 2)
		first := cfg.Rerankers[0]
		assert.Equal(t, "bge-m3-reranker", first.Name)
		assert.Equal(t, "http://192.168.66.77:8181", first.BaseURL)
		assert.Equal(t, "reranker", first.APIKey)
		assert.Equal(t, "bge-reranker-v2-m3-q8_0", first.Model)
		assert.Equal(t, RerankerProtocolLlamaCpp, first.Protocol)
		assert.Equal(t, "30s", first.RequestTimeout)
		assert.Empty(t, cfg.Rerankers[1].Protocol, "omitted protocol stays empty and means tei")
	})

	t.Run("without rerankers section yields empty list", func(t *testing.T) {
		cfg := &Config{}
		require.NoError(t, yaml.Unmarshal([]byte("tg_token: \"test-token\"\n"), cfg))
		assert.Len(t, cfg.Rerankers, 0)
	})
}

func TestGetRerankerConfigs(t *testing.T) {
	cfg := &Config{Rerankers: []RerankerConfig{validRerankerConfig()}}
	entries := cfg.GetRerankerConfigs()
	require.Len(t, entries, 1)
	assert.Equal(t, "bge-m3-reranker", entries[0].Name)
}

func TestGraphMemoryRerankerNameValidation(t *testing.T) {
	t.Run("omitted name is disabled and valid", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.GraphMemory = validEnabledGraphMemory()
		cfg.Rerankers = []RerankerConfig{validRerankerConfig()}
		assert.Empty(t, cfg.GraphMemory.RerankerName)
		assert.NoError(t, cfg.validate())
	})

	t.Run("known name passes when enabled", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.GraphMemory = validEnabledGraphMemory()
		cfg.GraphMemory.RerankerName = "bge-m3-reranker"
		cfg.Rerankers = []RerankerConfig{validRerankerConfig()}
		assert.NoError(t, cfg.validate())
	})

	t.Run("unknown name fails when enabled", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.GraphMemory = validEnabledGraphMemory()
		cfg.GraphMemory.RerankerName = "missing-reranker"
		cfg.Rerankers = []RerankerConfig{validRerankerConfig()}
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "reranker_name")
		assert.Contains(t, err.Error(), "missing-reranker")
	})

	t.Run("disabled section skips the cross-reference", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.GraphMemory = GraphMemoryConfig{RerankerName: "missing-reranker"}
		assert.NoError(t, cfg.validate())
	})
}

func TestGraphMemoryRerankerMinScoreDecode(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input string
		want  *float64
	}{
		{name: "omitted"},
		{name: "explicit zero", input: "reranker_min_score: 0", want: new(float64)},
		{name: "trial floor", input: "reranker_min_score: 0.001", want: scorePointer(0.001)},
		{name: "maximum", input: "reranker_min_score: 1", want: scorePointer(1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadGraphMemoryYAML(t, fmt.Sprintf("graph_memory:\n  search:\n    %s\n", tc.input))
			require.NoError(t, err)
			require.NoError(t, cfg.validateGraphMemory())
			require.Equal(t, tc.want, cfg.GraphMemory.Search.RerankerMinScore)
		})
	}
	for _, input := range []string{
		"reranker_min_score: -0.01",
		"reranker_min_score: 1.01",
		"reranker_min_score: .nan",
		"reranker_min_score: .inf",
		"reranker_min_score: -.inf",
		"reranker_min_score: invalid",
	} {
		t.Run(input, func(t *testing.T) {
			cfg, err := loadGraphMemoryYAML(t, fmt.Sprintf("graph_memory:\n  search:\n    %s\n", input))
			if err == nil {
				err = cfg.validateGraphMemory()
			}
			require.Error(t, err)
		})
	}
}

func TestGraphMemoryRerankerEnvironment(t *testing.T) {
	for _, key := range []string{
		"TG_BOT_GRAPHMEMORY_RERANKER_NAME",
		"TG_BOT_GRAPHMEMORY_SEARCH_RERANKER_MIN_SCORE",
	} {
		t.Setenv(key, "")
	}
	t.Run("omitted", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n")
		require.NoError(t, err)
		assert.Empty(t, cfg.GraphMemory.RerankerName)
		assert.Nil(t, cfg.GraphMemory.Search.RerankerMinScore)
	})
	t.Run("env overrides without file keys", func(t *testing.T) {
		t.Setenv("TG_BOT_GRAPHMEMORY_RERANKER_NAME", "env-reranker")
		t.Setenv("TG_BOT_GRAPHMEMORY_SEARCH_RERANKER_MIN_SCORE", "0.001")
		cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n")
		require.NoError(t, err)
		assert.Equal(t, "env-reranker", cfg.GraphMemory.RerankerName)
		require.Equal(t, scorePointer(0.001), cfg.GraphMemory.Search.RerankerMinScore)
	})
	t.Run("env overrides file values", func(t *testing.T) {
		t.Setenv("TG_BOT_GRAPHMEMORY_RERANKER_NAME", "env-reranker")
		t.Setenv("TG_BOT_GRAPHMEMORY_SEARCH_RERANKER_MIN_SCORE", "0.25")
		cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  reranker_name: file-reranker\n  search:\n    reranker_min_score: 0.5\n")
		require.NoError(t, err)
		assert.Equal(t, "env-reranker", cfg.GraphMemory.RerankerName)
		require.Equal(t, scorePointer(0.25), cfg.GraphMemory.Search.RerankerMinScore)
	})
}

// TestRerankerEnabledDecodeLeak pins the derived carrier as NOT
// user-decodable: a reranker_enabled key in YAML must never enable the
// reranker path, through either the viper/mapstructure load or a plain
// yaml decode. Enablement is set at wiring time only.
func TestRerankerEnabledDecodeLeak(t *testing.T) {
	t.Run("viper load ignores the key", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n  search:\n    reranker_enabled: true\n")
		require.NoError(t, err)
		assert.False(t, cfg.GraphMemory.Search.RerankerEnabled, "reranker_enabled in YAML must not enable the derived carrier")
	})
	t.Run("plain yaml decode ignores the key", func(t *testing.T) {
		cfg := &Config{}
		require.NoError(t, yaml.Unmarshal([]byte("graph_memory:\n  search:\n    reranker_enabled: true\n"), cfg))
		assert.False(t, cfg.GraphMemory.Search.RerankerEnabled)
	})
}
