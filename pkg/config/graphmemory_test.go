package config

import (
	"fmt"
	"strings"
	"testing"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// loadGraphMemoryYAML drives the full production decode sequence (viper
// defaults + section unmarshal + whole-struct decode) on the given YAML, so
// defaults application and file-key spelling are exercised exactly as at
// startup. Same mechanism as the worker real-load tests.
func loadGraphMemoryYAML(t *testing.T, yamlStr string) (*Config, error) {
	t.Helper()
	v := viper.New()
	v.SetConfigType("yaml")
	require.NoError(t, bindEnvironment(v))
	require.NoError(t, v.ReadConfig(strings.NewReader(yamlStr)))
	setDefaults(v)
	cfg := &Config{}
	if err := loadFromViper(v, cfg); err != nil {
		return cfg, err
	}
	if err := v.Unmarshal(cfg); err != nil {
		return cfg, fmt.Errorf("unable to decode into struct: %w", err)
	}
	return cfg, nil
}

// graphMemoryBaseConfig returns a config whose non-graphmemory sections are
// valid, with one embedder entry ("main", 1536 dims) and two models, so
// graphmemory cross-reference validation can be exercised in isolation.
func graphMemoryBaseConfig() *Config {
	return &Config{
		TgToken:  "test-token",
		Worker:   DefaultWorkerConfig(),
		ChatWiki: DefaultChatWikiConfig(),
		Models: []ModelConfig{
			{Name: "main-model", Model: "m1", Url: "https://api.example.com/v1", ApiKey: "sk-test"},
			{Name: "small-model", Model: "m2", Url: "https://api.example.com/v1", ApiKey: "sk-test"},
		},
		Embedders: []EmbedderConfig{validEmbedderConfig()},
	}
}

// validEnabledGraphMemory returns a fully valid enabled section referencing
// the base config's models and embedder.
func validEnabledGraphMemory() GraphMemoryConfig {
	return GraphMemoryConfig{
		Enabled:         true,
		Addr:            "localhost:6379",
		ConnectTimeout:  "5s",
		ReadTimeout:     "30s",
		WriteTimeout:    "30s",
		QueryTimeout:    "60s",
		VectorDimension: 1536,
		Metric:          "cosine",
		Backends:        GraphMemoryBackends{Default: "main-model", Small: "small-model"},
		EmbedderName:    "main",
	}
}

func TestGraphMemoryOmittedConfigUnchanged(t *testing.T) {
	cfg, err := loadGraphMemoryYAML(t, `
tgToken: "test-token"
dbPath: "/tmp/bot.db"
logLevel: "info"
models:
  - name: "default"
    model: "gpt-4o"
    url: "https://api.example.com/v1"
    apiKey: "sk-test"
chat_wiki:
  wiki_dir: "/data/my-wiki"
`)
	require.NoError(t, err)

	// Pre-existing behavior is untouched.
	assert.Equal(t, "test-token", cfg.TgToken)
	assert.Equal(t, "/tmp/bot.db", cfg.DbPath)
	assert.Equal(t, "info", cfg.LogLevel)
	require.Len(t, cfg.Models, 1)
	assert.Equal(t, "default", cfg.Models[0].Name)
	assert.False(t, cfg.Models[0].JSONSchemaResponseFormat)
	assert.Equal(t, "/data/my-wiki", cfg.ChatWiki.WikiDir)

	// The omitted section loads disabled with defaults applied.
	assert.False(t, cfg.GraphMemory.Enabled)
	assert.Equal(t, DefaultGraphMemoryConfig(), cfg.GraphMemory)

	// A disabled section requires nothing: full validate passes.
	assert.NoError(t, cfg.validate())

	// Getter returns the section.
	got := cfg.GetGraphMemoryConfig()
	assert.False(t, got.Enabled)
	assert.Equal(t, "localhost:6379", got.Addr)
}

func TestGraphMemoryDisabledRequiresNothing(t *testing.T) {
	t.Run("zero section passes validate", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.GraphMemory = GraphMemoryConfig{}
		assert.NoError(t, cfg.validate())
	})

	t.Run("explicitly disabled with empty references passes", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.GraphMemory = GraphMemoryConfig{Enabled: false}
		assert.NoError(t, cfg.validate())
	})

	t.Run("disabled yaml section without backends or embedder loads", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tgToken: "test-token"
graphmemory:
  enabled: false
`)
		require.NoError(t, err)
		assert.False(t, cfg.GraphMemory.Enabled)
		assert.NoError(t, cfg.validate())
	})
}

func TestGraphMemoryEnabledCrossReferences(t *testing.T) {
	t.Run("full section loads through the production path", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tgToken: "test-token"
models:
  - name: "main-model"
    model: "m1"
    url: "https://api.example.com/v1"
    apiKey: "sk-test"
  - name: "small-model"
    model: "m2"
    url: "https://api.example.com/v1"
    apiKey: "sk-test"
embedders:
  - name: "main"
    url: "https://api.example.com/v1"
    apiKey: "sk-embed"
    model: "text-embedding-3-small"
    dimensions: 1536
    requestTimeout: "30s"
graphmemory:
  enabled: true
  addr: "falkor.example:6379"
  username: "graph"
  password: "super-secret"
  connect_timeout: "4s"
  read_timeout: "31s"
  write_timeout: "32s"
  query_timeout: "61s"
  vector_dimension: 1536
  metric: "cosine"
  backends:
    default: "main-model"
    small: "small-model"
  language_instruction: "Answer in English."
  embedder_name: "main"
`)
		require.NoError(t, err)
		g := cfg.GraphMemory
		assert.True(t, g.Enabled)
		assert.Equal(t, "falkor.example:6379", g.Addr)
		assert.Equal(t, "graph", g.Username)
		assert.Equal(t, "super-secret", g.Password)
		assert.Equal(t, "4s", g.ConnectTimeout)
		assert.Equal(t, "31s", g.ReadTimeout)
		assert.Equal(t, "32s", g.WriteTimeout)
		assert.Equal(t, "61s", g.QueryTimeout)
		assert.Equal(t, 1536, g.VectorDimension)
		assert.Equal(t, "cosine", g.Metric)
		assert.Equal(t, "main-model", g.Backends.Default)
		assert.Equal(t, "small-model", g.Backends.Small)
		assert.Equal(t, "Answer in English.", g.LanguageInstruction)
		assert.Equal(t, "main", g.EmbedderName)
		assert.NoError(t, cfg.validate())
	})

	t.Run("default alias accepted with models present", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.Backends = GraphMemoryBackends{Default: "default", Small: "small-model"}
		cfg.GraphMemory = g
		assert.NoError(t, cfg.validate())
	})

	t.Run("missing model name rejected", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.Backends.Small = "nope"
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graphmemory.backends.small")
		assert.Contains(t, err.Error(), "nope")
	})

	t.Run("empty tier name rejected", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.Backends.Default = ""
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graphmemory.backends.default")
	})

	t.Run("unknown embedder name rejected", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.EmbedderName = "ghost"
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graphmemory.embedder_name")
		assert.Contains(t, err.Error(), "ghost")
	})

	t.Run("default alias rejected when models is empty", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.Models = nil
		g := validEnabledGraphMemory()
		g.Backends = GraphMemoryBackends{Default: "default", Small: "default"}
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graphmemory.backends.default")
		assert.Contains(t, err.Error(), "no models are configured")
	})

	t.Run("explicit tier name rejected when models is empty", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.Models = nil
		cfg.GraphMemory = validEnabledGraphMemory() // names models that no longer exist
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "does not name a configured model")
	})

	t.Run("dimension mismatch is the constructor's check, not validate's", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.VectorDimension = 999 // embedder is 1536
		cfg.GraphMemory = g
		assert.NoError(t, cfg.validate())
	})

	t.Run("secrets never appear in errors", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.Password = "super-secret-password"
		g.Backends.Default = "missing"
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.NotContains(t, err.Error(), "super-secret-password")
	})
}

func TestGraphMemoryTimeoutsAndMetric(t *testing.T) {
	cases := []struct {
		name     string
		disabled bool
		mutate   func(*GraphMemoryConfig)
		wantErr  string // empty means expect success
	}{
		{
			name:    "enabled zero timeout rejected",
			mutate:  func(g *GraphMemoryConfig) { g.ConnectTimeout = "0s" },
			wantErr: "graphmemory.connect_timeout must be a positive duration",
		},
		{
			name:    "enabled negative timeout rejected",
			mutate:  func(g *GraphMemoryConfig) { g.WriteTimeout = "-5m" },
			wantErr: "graphmemory.write_timeout must be a positive duration",
		},
		{
			name:    "enabled unparsable timeout rejected",
			mutate:  func(g *GraphMemoryConfig) { g.QueryTimeout = "abc" },
			wantErr: "graphmemory.query_timeout",
		},
		{
			name:    "enabled missing timeout rejected",
			mutate:  func(g *GraphMemoryConfig) { g.ReadTimeout = "" },
			wantErr: "graphmemory.read_timeout is required",
		},
		{
			name:    "enabled non-cosine metric rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Metric = "euclidean" },
			wantErr: "graphmemory.metric",
		},
		{
			name:    "enabled zero dimension rejected",
			mutate:  func(g *GraphMemoryConfig) { g.VectorDimension = 0 },
			wantErr: "graphmemory.vector_dimension",
		},
		{
			name:   "enabled empty metric accepted",
			mutate: func(g *GraphMemoryConfig) { g.Metric = "" },
		},
		{
			// A malformed section fails the load even when disabled.
			name:     "disabled unparsable timeout still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.ConnectTimeout = "abc" },
			wantErr:  "graphmemory.connect_timeout",
		},
		{
			name:     "disabled negative dimension still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.VectorDimension = -1 },
			wantErr:  "graphmemory.vector_dimension",
		},
		{
			// Disabled semantics are parse-only: a parsable non-positive
			// value is tolerated until the section is enabled.
			name:     "disabled zero timeout parses and is accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.ReadTimeout = "0s" },
		},
		{
			name:     "disabled empty timeouts accepted",
			disabled: true,
			mutate: func(g *GraphMemoryConfig) {
				g.ConnectTimeout, g.ReadTimeout, g.WriteTimeout, g.QueryTimeout = "", "", "", ""
			},
		},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg := graphMemoryBaseConfig()
			g := validEnabledGraphMemory()
			if tt.disabled {
				g = DefaultGraphMemoryConfig()
			}
			tt.mutate(&g)
			cfg.GraphMemory = g
			err := cfg.validate()
			if tt.wantErr == "" {
				assert.NoError(t, err)
			} else {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.wantErr)
			}
		})
	}
}

func TestModelConfigJSONSchemaFlagUnmarshal(t *testing.T) {
	cfg, err := loadGraphMemoryYAML(t, `
tgToken: "test-token"
models:
  - name: "one"
    model: "m1"
    url: "https://api.example.com/v1"
    apiKey: "sk-test"
    jsonSchemaResponseFormat: true
  - name: "two"
    model: "m2"
    url: "https://api.example.com/v1"
    apiKey: "sk-test"
`)
	require.NoError(t, err)
	require.Len(t, cfg.Models, 2)
	assert.True(t, cfg.Models[0].JSONSchemaResponseFormat)
	assert.False(t, cfg.Models[1].JSONSchemaResponseFormat, "flag defaults to false when absent")
}
