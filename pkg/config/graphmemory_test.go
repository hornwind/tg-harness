package config

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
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
		Aletheia: DefaultAletheiaConfig(),
		Worker:   DefaultWorkerConfig(),
		ChatWiki: DefaultChatWikiConfig(),
		Models: []ModelConfig{
			{Name: "main-model", Model: "m1", URL: "https://api.example.com/v1", APIKey: "sk-test"},
			{Name: "small-model", Model: "m2", URL: "https://api.example.com/v1", APIKey: "sk-test"},
		},
		Embedders: []EmbedderConfig{validEmbedderConfig()},
	}
}

// validEnabledGraphMemory returns a fully valid enabled section referencing
// the base config's models and embedder. The numeric subsections ride the
// defaults so they are valid without per-test setup.
func validEnabledGraphMemory() GraphMemoryConfig {
	g := DefaultGraphMemoryConfig()
	g.Enabled = true
	g.VectorDimension = 1536
	g.LLMBackends = GraphMemoryBackends{Default: "main-model", Small: "small-model"}
	g.EmbedderName = "main"
	return g
}

// enabledGraphMemoryYAML renders a fully valid enabled section. A nil
// instruction omits the language_instruction key entirely; a non-nil value
// is written out as that explicit string (including the empty string), so
// the same decode sequence covers the default and both override forms.
func enabledGraphMemoryYAML(languageInstruction *string) string {
	instructionLine := ""
	if languageInstruction != nil {
		instructionLine = fmt.Sprintf("  language_instruction: %q\n", *languageInstruction)
	}
	return fmt.Sprintf(`tg_token: "test-token"
models:
  - name: "main-model"
    model: "m1"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
  - name: "small-model"
    model: "m2"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
embedders:
  - name: "main"
    url: "https://api.example.com/v1"
    api_key: "sk-embed"
    model: "text-embedding-3-small"
    dimensions: 1536
    request_timeout: "30s"
graph_memory:
  enabled: true
  addr: "falkor.example:6379"
  connect_timeout: "4s"
  read_timeout: "31s"
  write_timeout: "32s"
  query_timeout: "61s"
  vector_dimension: 1536
  metric: "cosine"
  llm_backends:
    default: "main-model"
    small: "small-model"
%s  embedder_name: "main"
`, instructionLine)
}

func TestGraphMemoryOmittedConfigUnchanged(t *testing.T) {
	cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
db_path: "/tmp/bot.db"
log_level: "info"
models:
  - name: "default"
    model: "gpt-4o"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
chat_wiki:
  wiki_dir: "/data/my-wiki"
`)
	require.NoError(t, err)

	// Pre-existing behavior is untouched.
	assert.Equal(t, "test-token", cfg.TgToken)
	assert.Equal(t, "/tmp/bot.db", cfg.DBPath)
	assert.Equal(t, "info", cfg.LogLevel)
	require.Len(t, cfg.Models, 1)
	assert.Equal(t, "default", cfg.Models[0].Name)
	assert.False(t, cfg.Models[0].JSONSchemaResponseFormat)
	assert.Equal(t, "/data/my-wiki", cfg.ChatWiki.WikiDir)

	// The omitted section loads disabled with defaults applied.
	assert.False(t, cfg.GraphMemory.Enabled)
	assert.Equal(t, DefaultGraphMemoryConfig(), cfg.GraphMemory)
	assert.Equal(t, DefaultLanguageInstruction, cfg.GraphMemory.LanguageInstruction,
		"the omitted section carries the built-in English instruction")

	// A disabled section requires nothing: full validate passes.
	assert.NoError(t, cfg.validate())

	// Getter returns the section.
	got := cfg.GetGraphMemoryConfig()
	assert.False(t, got.Enabled)
	assert.Equal(t, "localhost:6379", got.Addr)
}

func TestGraphMemoryLanguageInstruction(t *testing.T) {
	override := "Respond in the language of the source."
	empty := ""

	t.Run("enabled section without the key keeps the default", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, enabledGraphMemoryYAML(nil))
		require.NoError(t, err)
		assert.Equal(t, DefaultLanguageInstruction, cfg.GraphMemory.LanguageInstruction)
		assert.NoError(t, cfg.validate())
	})

	t.Run("configured override replaces the default wholesale", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, enabledGraphMemoryYAML(&override))
		require.NoError(t, err)
		assert.Equal(t, override, cfg.GraphMemory.LanguageInstruction)
		assert.False(t, strings.Contains(cfg.GraphMemory.LanguageInstruction, "Write ALL extracted information"),
			"a non-empty override must replace the default, never concatenate it")
		assert.NoError(t, cfg.validate())
	})

	t.Run("explicit empty appends nothing", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, enabledGraphMemoryYAML(&empty))
		require.NoError(t, err)
		assert.Empty(t, cfg.GraphMemory.LanguageInstruction)
		assert.NoError(t, cfg.validate())
	})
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
tg_token: "test-token"
graph_memory:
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
tg_token: "test-token"
models:
  - name: "main-model"
    model: "m1"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
  - name: "small-model"
    model: "m2"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
embedders:
  - name: "main"
    url: "https://api.example.com/v1"
    api_key: "sk-embed"
    model: "text-embedding-3-small"
    dimensions: 1536
    request_timeout: "30s"
graph_memory:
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
  llm_backends:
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
		assert.Equal(t, "main-model", g.LLMBackends.Default)
		assert.Equal(t, "small-model", g.LLMBackends.Small)
		assert.Equal(t, "Answer in English.", g.LanguageInstruction)
		assert.Equal(t, "main", g.EmbedderName)
		assert.NoError(t, cfg.validate())
	})

	t.Run("default alias accepted with models present", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.LLMBackends = GraphMemoryBackends{Default: "default", Small: "small-model"}
		cfg.GraphMemory = g
		assert.NoError(t, cfg.validate())
	})

	t.Run("missing model name rejected", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.LLMBackends.Small = "nope"
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph_memory.llm_backends.small")
		assert.Contains(t, err.Error(), "nope")
	})

	t.Run("empty tier name rejected", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.LLMBackends.Default = ""
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph_memory.llm_backends.default")
	})

	t.Run("unknown embedder name rejected", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.EmbedderName = "ghost"
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph_memory.embedder_name")
		assert.Contains(t, err.Error(), "ghost")
	})

	t.Run("default alias rejected when models is empty", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		cfg.Models = nil
		g := validEnabledGraphMemory()
		g.LLMBackends = GraphMemoryBackends{Default: "default", Small: "default"}
		cfg.GraphMemory = g
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph_memory.llm_backends.default")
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
		g.LLMBackends.Default = "missing"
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
			wantErr: "graph_memory.connect_timeout must be a positive duration",
		},
		{
			name:    "enabled negative timeout rejected",
			mutate:  func(g *GraphMemoryConfig) { g.WriteTimeout = "-5m" },
			wantErr: "graph_memory.write_timeout must be a positive duration",
		},
		{
			name:    "enabled unparsable timeout rejected",
			mutate:  func(g *GraphMemoryConfig) { g.QueryTimeout = "abc" },
			wantErr: "graph_memory.query_timeout",
		},
		{
			name:    "enabled missing timeout rejected",
			mutate:  func(g *GraphMemoryConfig) { g.ReadTimeout = "" },
			wantErr: "graph_memory.read_timeout is required",
		},
		{
			name:    "enabled non-cosine metric rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Metric = "euclidean" },
			wantErr: "graph_memory.metric",
		},
		{
			name:    "enabled zero dimension rejected",
			mutate:  func(g *GraphMemoryConfig) { g.VectorDimension = 0 },
			wantErr: "graph_memory.vector_dimension",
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
			wantErr:  "graph_memory.connect_timeout",
		},
		{
			name:     "disabled negative dimension still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.VectorDimension = -1 },
			wantErr:  "graph_memory.vector_dimension",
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
tg_token: "test-token"
models:
  - name: "one"
    model: "m1"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    json_schema_response_format: true
  - name: "two"
    model: "m2"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
`)
	require.NoError(t, err)
	require.Len(t, cfg.Models, 2)
	assert.True(t, cfg.Models[0].JSONSchemaResponseFormat)
	assert.False(t, cfg.Models[1].JSONSchemaResponseFormat, "flag defaults to false when absent")
}

// graphMemoryMutateCase is one row of the numeric-validation mutate tables.
type graphMemoryMutateCase struct {
	name     string
	disabled bool
	mutate   func(*GraphMemoryConfig)
	wantErr  string // empty means expect success
}

// runGraphMemoryMutateCases runs the mutate-table pattern shared by the
// numeric validation tests: each case starts from a valid section (enabled,
// or the disabled defaults), applies the mutation, and asserts validate's
// outcome.
func runGraphMemoryMutateCases(t *testing.T, cases []graphMemoryMutateCase) {
	t.Helper()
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

// TestGraphMemoryNumericDefaults pins the journal, tool-limit, entity-type,
// and search defaults: scheduler sizing, retry shaping, admission caps, and
// result budgets all start from these values.
func TestGraphMemoryNumericDefaults(t *testing.T) {
	g := DefaultGraphMemoryConfig()
	assert.Equal(t, GraphMemoryBackendFalkorDB, g.DatabaseBackend)
	assert.Equal(t, GraphMemoryExtractionSeparate, g.SingleEpisodeExtraction)
	assert.Equal(t, GraphMemoryBoltConfig{}, g.Bolt)
	assert.Equal(t, 4, g.Journal.WorkerConcurrency)
	assert.Equal(t, "30s", g.Journal.RetryBase)
	assert.Equal(t, "10m", g.Journal.RetryCap)
	assert.Equal(t, 5, g.Journal.MaxAttempts)
	assert.Equal(t, "15m", g.Journal.JobTimeout)
	assert.Equal(t, "30s", g.Journal.DrainGrace)
	assert.Equal(t, 128, g.Journal.PerChatLimit)
	assert.Equal(t, 4096, g.Journal.GlobalLimit)
	assert.Equal(t, 64*1024, g.Journal.MaxEntryBytes)
	assert.Equal(t, 64*1024, g.Tools.MaxRawArgsBytes)
	assert.Equal(t, 256, g.Tools.MaxNameBytes)
	assert.Equal(t, 32*1024, g.Tools.MaxTextBytes)
	assert.Equal(t, 2*1024, g.Tools.MaxSourceDescriptionBytes)
	assert.Equal(t, 2*1024, g.Tools.MaxQueryBytes)
	assert.Equal(t, []GraphMemoryEntityTypeConfig{}, g.EntityTypes.Custom)
	assert.Equal(t, []string{}, g.EntityTypes.Excluded)
	assert.Equal(t, 64, g.EntityTypes.MaxNameBytes)
	assert.Equal(t, 4*1024, g.EntityTypes.MaxDescriptionBytes)
	assert.Equal(t, 10, g.Search.NodeCap)
	assert.Equal(t, 20, g.Search.FactsCap)
	assert.Equal(t, 3, g.Search.OverfetchFactor)
	assert.Equal(t, 10, g.Search.EpisodesDefaultLimit)
	assert.Equal(t, 50, g.Search.EpisodesMaxLimit)
	assert.Equal(t, 16*1024, g.Search.ResultBudgetBytes)
}

// TestGraphMemoryAllowDelegated pins the delegated-surface switch: it is off
// in the built-in defaults and in a section that omits the key, so the graph
// tools stay main-conversation-only until an operator sets the key, and the
// documented key spelling decodes.
func TestGraphMemoryAllowDelegated(t *testing.T) {
	assert.False(t, DefaultGraphMemoryConfig().AllowDelegated,
		"delegated graph tools must be opt-in")

	t.Run("omitted key decodes to off", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
`)
		require.NoError(t, err)
		assert.False(t, cfg.GraphMemory.AllowDelegated)
		assert.NoError(t, cfg.validate())
	})

	t.Run("explicit true decodes", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
  allow_delegated: true
`)
		require.NoError(t, err)
		assert.True(t, cfg.GraphMemory.AllowDelegated)
		assert.NoError(t, cfg.validate())
	})
}

// TestGraphMemoryNewKeysHaveDefaults proves every new key carries a viper
// default: a minimal section decodes to the default values, and overriding
// one nested key leaves every sibling at its default. A key missing its
// SetDefault would decode to a zero value and fail here.
func TestGraphMemoryNewKeysHaveDefaults(t *testing.T) {
	t.Run("disabled section decodes every new key to its default", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
`)
		require.NoError(t, err)
		def := DefaultGraphMemoryConfig()
		assert.Equal(t, def.Journal, cfg.GraphMemory.Journal)
		assert.Equal(t, def.Tools, cfg.GraphMemory.Tools)
		assert.Equal(t, def.EntityTypes, cfg.GraphMemory.EntityTypes)
		assert.Equal(t, def.Search, cfg.GraphMemory.Search)
		assert.Equal(t, GraphMemoryBackendFalkorDB, cfg.GraphMemory.DatabaseBackend)
		assert.Equal(t, GraphMemoryBoltConfig{}, cfg.GraphMemory.Bolt)
		assert.NoError(t, cfg.validate())
	})

	t.Run("single override keeps sibling defaults", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
  journal:
    retry_base: "45s"
`)
		require.NoError(t, err)
		def := DefaultGraphMemoryConfig()
		def.Journal.RetryBase = "45s"
		assert.Equal(t, def, cfg.GraphMemory)
		assert.Equal(t, GraphMemoryBackendFalkorDB, cfg.GraphMemory.DatabaseBackend)
		assert.Equal(t, GraphMemoryBoltConfig{}, cfg.GraphMemory.Bolt)
		assert.NoError(t, cfg.validate())
	})

	t.Run("minimal section decodes extraction mode to separate", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
`)
		require.NoError(t, err)
		assert.Equal(t, GraphMemoryExtractionSeparate, cfg.GraphMemory.SingleEpisodeExtraction)
		assert.NoError(t, cfg.validate())
	})

	t.Run("sibling override leaves extraction mode at separate", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
  journal:
    retry_base: "45s"
`)
		require.NoError(t, err)
		assert.Equal(t, GraphMemoryExtractionSeparate, cfg.GraphMemory.SingleEpisodeExtraction)
	})

	t.Run("explicit combined_english decodes", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
  single_episode_extraction: combined_english
`)
		require.NoError(t, err)
		assert.Equal(t, GraphMemoryExtractionCombinedEnglish, cfg.GraphMemory.SingleEpisodeExtraction)
		assert.NoError(t, cfg.validate())
	})

	t.Run("unknown extraction mode in yaml fails validate", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
  single_episode_extraction: unified
`)
		require.NoError(t, err)
		err = cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "graph_memory.single_episode_extraction")
	})
}

func TestGraphMemoryJournalValidation(t *testing.T) {
	runGraphMemoryMutateCases(t, []graphMemoryMutateCase{
		{
			name:    "enabled zero worker concurrency rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Journal.WorkerConcurrency = 0 },
			wantErr: "graph_memory.journal.worker_concurrency must be positive",
		},
		{
			name:    "enabled negative max attempts rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Journal.MaxAttempts = -1 },
			wantErr: "graph_memory.journal.max_attempts must not be negative",
		},
		{
			name:    "enabled unparsable retry base rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Journal.RetryBase = "abc" },
			wantErr: "graph_memory.journal.retry_base",
		},
		{
			name:    "enabled empty retry base rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Journal.RetryBase = "" },
			wantErr: "graph_memory.journal.retry_base is required",
		},
		{
			name:    "enabled zero job timeout rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Journal.JobTimeout = "0s" },
			wantErr: "graph_memory.journal.job_timeout must be a positive duration",
		},
		{
			name:     "disabled unparsable job timeout still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Journal.JobTimeout = "abc" },
			wantErr:  "graph_memory.journal.job_timeout",
		},
		{
			name:     "disabled zero worker concurrency accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Journal.WorkerConcurrency = 0 },
		},
		{
			// Disabled semantics are parse-only, like the driver timeouts.
			name:     "disabled zero job timeout parses and is accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Journal.JobTimeout = "0s" },
		},
		{
			name:     "disabled empty journal durations accepted",
			disabled: true,
			mutate: func(g *GraphMemoryConfig) {
				g.Journal.RetryBase, g.Journal.RetryCap, g.Journal.JobTimeout, g.Journal.DrainGrace = "", "", "", ""
			},
		},
		{
			name:     "disabled negative per chat limit still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Journal.PerChatLimit = -1 },
			wantErr:  "graph_memory.journal.per_chat_limit must not be negative",
		},
		{
			name:     "disabled retry base above cap rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Journal.RetryBase = "11m" },
			wantErr:  "graph_memory.journal.retry_cap",
		},
	})
}

func TestGraphMemoryToolLimitValidation(t *testing.T) {
	runGraphMemoryMutateCases(t, []graphMemoryMutateCase{
		{
			name:    "enabled zero max raw args bytes rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Tools.MaxRawArgsBytes = 0 },
			wantErr: "graph_memory.tools.max_raw_args_bytes must be positive",
		},
		{
			name:     "disabled zero max raw args bytes accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Tools.MaxRawArgsBytes = 0 },
		},
		{
			name:    "enabled negative max text bytes rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Tools.MaxTextBytes = -1 },
			wantErr: "graph_memory.tools.max_text_bytes must not be negative",
		},
		{
			name:     "disabled negative max text bytes still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Tools.MaxTextBytes = -1 },
			wantErr:  "graph_memory.tools.max_text_bytes must not be negative",
		},
	})
}

func TestGraphMemorySearchValidation(t *testing.T) {
	runGraphMemoryMutateCases(t, []graphMemoryMutateCase{
		{
			name:    "enabled episodes default above max rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Search.EpisodesDefaultLimit = 51 },
			wantErr: "graph_memory.search.episodes_default_limit",
		},
		{
			name:     "disabled episodes default above max still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Search.EpisodesDefaultLimit = 51 },
			wantErr:  "graph_memory.search.episodes_default_limit",
		},
		{
			name:    "enabled facts cap overfetch overflow rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Search.FactsCap = math.MaxInt32 },
			wantErr: "graph_memory.search.facts_cap",
		},
		{
			name:     "disabled facts cap overfetch overflow still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Search.FactsCap = math.MaxInt32 },
			wantErr:  "graph_memory.search.facts_cap",
		},
		{
			// A zero factor must skip the bounded-division check, not panic.
			name:     "disabled zero overfetch factor accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Search.OverfetchFactor = 0 },
		},
		{
			// 200 bytes clears every read floor but sits below the mutation
			// completion floor: the gap between the two must be rejected,
			// not just the region below the read floor.
			name:    "enabled budget in the read-to-mutation floor gap rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Search.ResultBudgetBytes = 200 },
			wantErr: "is below the largest mandatory result envelope",
		},
		{
			name:    "enabled budget one below the eight-tool floor rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Search.ResultBudgetBytes = envelope.MinBudgetBytes(60) - 1 },
			wantErr: "is below the largest mandatory result envelope",
		},
		{
			name:   "enabled budget at the eight-tool floor accepted",
			mutate: func(g *GraphMemoryConfig) { g.Search.ResultBudgetBytes = envelope.MinBudgetBytes(60) },
		},
		{
			name:     "disabled zero budget accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Search.ResultBudgetBytes = 0 },
		},
	})
}

// TestGraphMemoryBackendSelection covers provider selection across the
// enabled gate: an enabled section requires only the selected provider's
// endpoint, while malformed provider and auth input fails on every section.
func TestGraphMemoryBackendSelection(t *testing.T) {
	runGraphMemoryMutateCases(t, []graphMemoryMutateCase{
		{
			name:   "enabled explicit falkordb accepted",
			mutate: func(g *GraphMemoryConfig) { g.DatabaseBackend = GraphMemoryBackendFalkorDB },
		},
		{
			name: "enabled memgraph with bolt uri accepted without addr",
			mutate: func(g *GraphMemoryConfig) {
				g.DatabaseBackend = GraphMemoryBackendMemgraph
				g.Addr = ""
				g.Bolt.URI = "bolt://localhost:7687"
			},
		},
		{
			name: "enabled neo4j with bolt uri accepted without addr",
			mutate: func(g *GraphMemoryConfig) {
				g.DatabaseBackend = GraphMemoryBackendNeo4j
				g.Addr = ""
				g.Bolt.URI = "bolt+s://neo4j.example:7687"
			},
		},
		{
			// The inactive provider's credentials must not be required, and a
			// stray legacy pair must not make an enabled Bolt section invalid.
			name: "enabled bolt provider ignores falkordb credentials",
			mutate: func(g *GraphMemoryConfig) {
				g.DatabaseBackend = GraphMemoryBackendMemgraph
				g.Addr = ""
				g.Username = "legacy"
				g.Password = "legacy-secret"
				g.Bolt.URI = "bolt://localhost:7687"
			},
		},
		{
			name:    "enabled memgraph missing bolt uri rejected",
			mutate:  func(g *GraphMemoryConfig) { g.DatabaseBackend = GraphMemoryBackendMemgraph },
			wantErr: "graph_memory.bolt.uri is required",
		},
		{
			name: "enabled bolt credentials pair accepted",
			mutate: func(g *GraphMemoryConfig) {
				g.DatabaseBackend = GraphMemoryBackendMemgraph
				g.Addr = ""
				g.Bolt.URI = "bolt://localhost:7687"
				g.Bolt.Username = "graph"
				g.Bolt.Password = "secret"
			},
		},
		{
			name:    "enabled unknown provider rejected",
			mutate:  func(g *GraphMemoryConfig) { g.DatabaseBackend = "postgres" },
			wantErr: "graph_memory.database_backend",
		},
		{
			name:    "enabled wrong case provider rejected",
			mutate:  func(g *GraphMemoryConfig) { g.DatabaseBackend = "Memgraph" },
			wantErr: "graph_memory.database_backend",
		},
		{
			name:    "enabled padded provider rejected without trimming",
			mutate:  func(g *GraphMemoryConfig) { g.DatabaseBackend = " memgraph" },
			wantErr: "graph_memory.database_backend",
		},
		{
			name:     "disabled unknown provider still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.DatabaseBackend = "postgres" },
			wantErr:  "graph_memory.database_backend",
		},
		{
			name:     "disabled wrong case provider still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.DatabaseBackend = "MEMGRAPH" },
			wantErr:  "graph_memory.database_backend",
		},
		{
			name:     "disabled empty provider accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.DatabaseBackend = "" },
		},
		{
			name:     "disabled bolt uri only accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Bolt.URI = "bolt://localhost:7687" },
		},
		{
			name:     "disabled bolt username only accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Bolt.Username = "graph" },
		},
		{
			name:     "disabled zero bolt section accepted",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Bolt = GraphMemoryBoltConfig{} },
		},
		{
			// A password without a username is malformed input, not a missing
			// completeness item: it fails on every section and provider.
			name:    "enabled falkordb bolt password without username rejected",
			mutate:  func(g *GraphMemoryConfig) { g.Bolt.Password = "secret" },
			wantErr: "graph_memory.bolt.password",
		},
		{
			name:     "disabled bolt password without username rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.Bolt.Password = "secret" },
			wantErr:  "graph_memory.bolt.password",
		},
		{
			name:   "enabled falkordb tolerates stray bolt uri",
			mutate: func(g *GraphMemoryConfig) { g.Bolt.URI = "bolt://localhost:7687" },
		},
		{
			// A weakly typed file value arrives as the string "123".
			name:    "enabled weakly typed numeric provider rejected",
			mutate:  func(g *GraphMemoryConfig) { g.DatabaseBackend = "123" },
			wantErr: "graph_memory.database_backend",
		},
	})
}

// TestGraphMemoryExtractionModeSelection covers the extraction-mode
// enumeration across the enabled gate: both mode constants are accepted on
// an enabled section, empty stays the legacy default, and every malformed
// nonempty value fails on every section, disabled or not.
func TestGraphMemoryExtractionModeSelection(t *testing.T) {
	runGraphMemoryMutateCases(t, []graphMemoryMutateCase{
		{
			name:   "enabled explicit separate accepted",
			mutate: func(g *GraphMemoryConfig) { g.SingleEpisodeExtraction = GraphMemoryExtractionSeparate },
		},
		{
			name:   "enabled combined_english accepted",
			mutate: func(g *GraphMemoryConfig) { g.SingleEpisodeExtraction = GraphMemoryExtractionCombinedEnglish },
		},
		{
			name:   "enabled empty extraction accepted",
			mutate: func(g *GraphMemoryConfig) { g.SingleEpisodeExtraction = "" },
		},
		{
			name:    "enabled unknown mode rejected",
			mutate:  func(g *GraphMemoryConfig) { g.SingleEpisodeExtraction = "combined" },
			wantErr: `use exactly "separate" or "combined_english"`,
		},
		{
			name:    "enabled wrong case mode rejected",
			mutate:  func(g *GraphMemoryConfig) { g.SingleEpisodeExtraction = "Separate" },
			wantErr: "graph_memory.single_episode_extraction",
		},
		{
			name:    "enabled uppercase mode rejected",
			mutate:  func(g *GraphMemoryConfig) { g.SingleEpisodeExtraction = "COMBINED_ENGLISH" },
			wantErr: "graph_memory.single_episode_extraction",
		},
		{
			name:    "enabled padded mode rejected without trimming",
			mutate:  func(g *GraphMemoryConfig) { g.SingleEpisodeExtraction = " separate" },
			wantErr: "graph_memory.single_episode_extraction",
		},
		{
			name:     "disabled unknown mode still rejected",
			disabled: true,
			mutate:   func(g *GraphMemoryConfig) { g.SingleEpisodeExtraction = "combined" },
			wantErr:  "graph_memory.single_episode_extraction",
		},
	})
}

// TestGraphMemoryBoltURIValidation covers the static direct-address rules:
// no routing schemes, no embedded credentials, no unsupported schemes, and a
// nonempty host. Failures that could echo a secret never quote the URI.
func TestGraphMemoryBoltURIValidation(t *testing.T) {
	cases := []struct {
		name     string
		uri      string
		disabled bool
		wantErr  string
		redacted bool // the error must not echo the raw URI
	}{
		{name: "direct bolt uri accepted", uri: "bolt://localhost:7687"},
		{name: "tls bolt uri accepted", uri: "bolt+s://graph.example:7687"},
		{name: "self signed bolt uri accepted", uri: "bolt+ssc://graph.example:7687"},
		{name: "neo4j routing scheme rejected", uri: "neo4j://localhost:7687", wantErr: "routing"},
		{name: "neo4j tls routing scheme rejected", uri: "neo4j+s://graph.example:7687", wantErr: "routing"},
		{name: "neo4j self signed routing scheme rejected", uri: "neo4j+ssc://graph.example:7687", wantErr: "routing"},
		{name: "http scheme rejected", uri: "http://localhost:7687", wantErr: "not a supported Bolt address"},
		{
			// No userinfo, so only the query string could carry a secret; the
			// unsupported-scheme message must not echo the URI.
			name:     "unsupported scheme with query credential redacted",
			uri:      "http://host:1?password=hunter2",
			wantErr:  "not a supported Bolt address",
			redacted: true,
		},
		{name: "scheme-less address rejected", uri: "localhost:7687", wantErr: "not a supported Bolt address"},
		{name: "empty host rejected", uri: "bolt://", wantErr: "has no host"},
		{
			name:     "empty host with query credential redacted",
			uri:      "bolt://?password=hunter2",
			wantErr:  "has no host",
			redacted: true,
		},
		{
			name:     "unparseable uri rejected while disabled",
			uri:      "://missing-scheme",
			disabled: true,
			wantErr:  "not a parseable URI",
			redacted: true,
		},
		{
			name:     "embedded credentials rejected while disabled",
			uri:      "bolt://graph:hunter2@localhost:7687",
			disabled: true,
			wantErr:  "embedded credentials",
			redacted: true,
		},
		{
			// The userinfo check runs before the scheme check, so a routing
			// URI carrying a password is still reportable without it.
			name:     "embedded credentials with routing scheme redacted",
			uri:      "neo4j://graph:hunter2@localhost:7687",
			wantErr:  "embedded credentials",
			redacted: true,
		},
		{name: "valid uri accepted while disabled", uri: "bolt://localhost:7687", disabled: true},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg := graphMemoryBaseConfig()
			g := validEnabledGraphMemory()
			if tt.disabled {
				g = DefaultGraphMemoryConfig()
			}
			g.DatabaseBackend = GraphMemoryBackendMemgraph
			g.Addr = ""
			g.Bolt.URI = tt.uri
			cfg.GraphMemory = g

			err := cfg.validate()
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
			assert.NotContains(t, err.Error(), "hunter2")
			if tt.redacted {
				assert.NotContains(t, err.Error(), tt.uri)
			}
		})
	}
}

// TestGraphMemoryBoltDatabaseValidation covers the static database-name
// rule: no control characters, enforced even while disabled; empty is
// allowed because the provider-specific name is resolved at construction.
func TestGraphMemoryBoltDatabaseValidation(t *testing.T) {
	cases := []struct {
		name     string
		database string
		disabled bool
		wantErr  string
	}{
		{name: "empty name accepted", database: ""},
		{name: "provider name accepted", database: "memgraph"},
		{name: "neo4j name accepted", database: "neo4j"},
		{name: "custom name accepted", database: "graph_memory_v2"},
		{name: "newline rejected while disabled", database: "memgraph\n", disabled: true, wantErr: "control characters"},
		{name: "nul rejected", database: "graph\x00memory", wantErr: "control characters"},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg := graphMemoryBaseConfig()
			g := validEnabledGraphMemory()
			if tt.disabled {
				g = DefaultGraphMemoryConfig()
			}
			g.DatabaseBackend = GraphMemoryBackendMemgraph
			g.Addr = ""
			g.Bolt.URI = "bolt://localhost:7687"
			g.Bolt.Database = tt.database
			cfg.GraphMemory = g

			err := cfg.validate()
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}
}

// TestGraphMemoryBackendDecode drives the new keys through the production
// decode path: an omitted backend picks the registered default, an explicit
// empty value overrides it, the bolt keys decode independently, and a
// weakly typed value reaches validation as a string.
func TestGraphMemoryBackendDecode(t *testing.T) {
	cases := []struct {
		name            string
		yaml            string
		wantLoadErr     string
		wantBackend     string
		wantBolt        GraphMemoryBoltConfig
		wantValidateErr string
	}{
		{
			name: "omitted backend decodes to falkordb with empty bolt",
			yaml: `
tg_token: "test-token"
graph_memory:
  enabled: false
`,
			wantBackend: GraphMemoryBackendFalkorDB,
		},
		{
			name: "explicit empty backend stays empty",
			yaml: `
tg_token: "test-token"
graph_memory:
  enabled: false
  database_backend: ""
`,
			wantBackend: "",
		},
		{
			name: "memgraph section decodes every bolt key",
			yaml: `
tg_token: "test-token"
graph_memory:
  enabled: false
  database_backend: memgraph
  bolt:
    uri: "bolt://localhost:7687"
    database: "memgraph"
    username: "graph"
    password: "secret"
`,
			wantBackend: GraphMemoryBackendMemgraph,
			wantBolt: GraphMemoryBoltConfig{
				URI:      "bolt://localhost:7687",
				Database: "memgraph",
				Username: "graph",
				Password: "secret",
			},
		},
		{
			name: "single bolt override keeps sibling keys empty",
			yaml: `
tg_token: "test-token"
graph_memory:
  enabled: false
  database_backend: neo4j
  bolt:
    uri: "bolt://localhost:7687"
`,
			wantBackend: GraphMemoryBackendNeo4j,
			wantBolt:    GraphMemoryBoltConfig{URI: "bolt://localhost:7687"},
		},
		{
			name: "numeric backend decodes as its string and is rejected",
			yaml: `
tg_token: "test-token"
graph_memory:
  enabled: false
  database_backend: 123
`,
			wantBackend:     "123",
			wantValidateErr: "graph_memory.database_backend",
		},
		{
			name: "list backend fails the section decode",
			yaml: `
tg_token: "test-token"
graph_memory:
  enabled: false
  database_backend: [a]
`,
			wantLoadErr: "failed to unmarshal graph_memory",
		},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg, err := loadGraphMemoryYAML(t, tt.yaml)
			if tt.wantLoadErr != "" {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.wantLoadErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.wantBackend, cfg.GraphMemory.DatabaseBackend)
			assert.Equal(t, tt.wantBolt, cfg.GraphMemory.Bolt)

			err = cfg.validate()
			if tt.wantValidateErr == "" {
				assert.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantValidateErr)
		})
	}
}

// TestGraphMemoryLegacyFalkorDBConfigResolvesIdentically pins the
// compatibility contract: a legacy enabled section with no database_backend
// key loads as falkordb, carries no Bolt settings, and validates unchanged.
func TestGraphMemoryLegacyFalkorDBConfigResolvesIdentically(t *testing.T) {
	cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
models:
  - name: "main-model"
    model: "m1"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
embedders:
  - name: "main"
    url: "https://api.example.com/v1"
    api_key: "sk-embed"
    model: "text-embedding-3-small"
    dimensions: 1536
    request_timeout: "30s"
graph_memory:
  enabled: true
  addr: "falkor.example:6379"
  username: "graph"
  password: "super-secret"
  vector_dimension: 1536
  llm_backends:
    default: "main-model"
    small: "main-model"
  embedder_name: "main"
`)
	require.NoError(t, err)
	g := cfg.GraphMemory
	assert.Equal(t, GraphMemoryBackendFalkorDB, g.DatabaseBackend)
	assert.Equal(t, GraphMemoryBackendFalkorDB, g.ResolvedDatabaseBackend())
	assert.Equal(t, GraphMemoryBoltConfig{}, g.Bolt)
	assert.Equal(t, "falkor.example:6379", g.Addr)
	assert.Equal(t, "graph", g.Username)
	assert.Equal(t, "super-secret", g.Password)
	assert.Equal(t, "5s", g.ConnectTimeout)
	assert.Equal(t, "30s", g.ReadTimeout)
	assert.Equal(t, "30s", g.WriteTimeout)
	assert.Equal(t, "60s", g.QueryTimeout)
	assert.Equal(t, "cosine", g.Metric)
	assert.Equal(t, 1536, g.VectorDimension)
	assert.NoError(t, cfg.validate())
}

// TestResolvedDatabaseBackend pins the single resolution point: an empty
// value is the legacy default, every provider constant passes through.
func TestResolvedDatabaseBackend(t *testing.T) {
	cases := []struct {
		name       string
		configured string
		want       string
	}{
		{name: "empty resolves to falkordb", configured: "", want: GraphMemoryBackendFalkorDB},
		{name: "falkordb passes through", configured: GraphMemoryBackendFalkorDB, want: GraphMemoryBackendFalkorDB},
		{name: "memgraph passes through", configured: GraphMemoryBackendMemgraph, want: GraphMemoryBackendMemgraph},
		{name: "neo4j passes through", configured: GraphMemoryBackendNeo4j, want: GraphMemoryBackendNeo4j},
		{name: "unknown passes through for validation to reject", configured: "postgres", want: "postgres"},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			g := GraphMemoryConfig{DatabaseBackend: tt.configured}
			assert.Equal(t, tt.want, g.ResolvedDatabaseBackend())
		})
	}
}

// TestResolvedSingleEpisodeExtraction pins the single resolution point: an
// empty value is the legacy default, every mode constant passes through.
func TestResolvedSingleEpisodeExtraction(t *testing.T) {
	cases := []struct {
		name       string
		configured string
		want       string
	}{
		{name: "empty resolves to separate", configured: "", want: GraphMemoryExtractionSeparate},
		{name: "separate passes through", configured: GraphMemoryExtractionSeparate, want: GraphMemoryExtractionSeparate},
		{name: "combined_english passes through", configured: GraphMemoryExtractionCombinedEnglish, want: GraphMemoryExtractionCombinedEnglish},
		{name: "unknown passes through for validation to reject", configured: "bogus", want: "bogus"},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			g := GraphMemoryConfig{SingleEpisodeExtraction: tt.configured}
			assert.Equal(t, tt.want, g.ResolvedSingleEpisodeExtraction())
		})
	}
}

// runMutated validates a valid enabled section with the given caps and
// result budget, returning validate's error.
func runMutated(t *testing.T, factsCap, overfetchFactor, budget int) error {
	t.Helper()
	cfg := graphMemoryBaseConfig()
	g := validEnabledGraphMemory()
	g.Search.FactsCap = factsCap
	g.Search.OverfetchFactor = overfetchFactor
	g.Search.ResultBudgetBytes = budget
	cfg.GraphMemory = g
	return cfg.validate()
}

// TestGraphMemoryResultBudgetFloorTracksCandidateLimit proves the budget
// floor follows the codec at the configured candidate limit: the floor is
// derived from the codec, one byte below is rejected naming the exact
// minimum, and the floor itself is accepted. The mutation completion floor
// dominates every reachable candidate limit today, so the derived floor is
// flat across digit widths; deriving it keeps the pair honest if a future
// read envelope ever widens past it.
func TestGraphMemoryResultBudgetFloorTracksCandidateLimit(t *testing.T) {
	tests := []struct {
		name            string
		factsCap        int
		overfetchFactor int
	}{
		{"single digit candidate limit", 2, 3},
		{"default two digit candidate limit", 20, 3},
		{"three digit candidate limit", 200, 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wantFloor := envelope.MinBudgetBytes(tt.factsCap * tt.overfetchFactor)
			rejected := runMutated(t, tt.factsCap, tt.overfetchFactor, wantFloor-1)
			require.Error(t, rejected)
			assert.Contains(t, rejected.Error(), fmt.Sprintf("of %d bytes", wantFloor))

			accepted := runMutated(t, tt.factsCap, tt.overfetchFactor, wantFloor)
			assert.NoError(t, accepted)
		})
	}
}

// TestGraphMemoryEntityTypesSurfaceDecodes proves the entity-type surface
// decodes through the production path and that validation adds no semantic
// checks: reserved labels, duplicate names, and unknown exclusions pass here
// and are rejected only later, where types are validated for engine
// construction.
func TestGraphMemoryEntityTypesSurfaceDecodes(t *testing.T) {
	t.Run("custom entries and exclusions decode", func(t *testing.T) {
		cfg, err := loadGraphMemoryYAML(t, `
tg_token: "test-token"
graph_memory:
  enabled: false
  entity_types:
    custom:
      - name: "Entity"
        description: "reserved built-in label"
      - name: "project"
        description: "A project or repository."
    excluded:
      - "Entity"
      - "ghost-type"
`)
		require.NoError(t, err)
		g := cfg.GraphMemory
		assert.Equal(t, []GraphMemoryEntityTypeConfig{
			{Name: "Entity", Description: "reserved built-in label"},
			{Name: "project", Description: "A project or repository."},
		}, g.EntityTypes.Custom)
		assert.Equal(t, []string{"Entity", "ghost-type"}, g.EntityTypes.Excluded)
		assert.NoError(t, cfg.validate())
	})

	t.Run("no semantic checks run at validation", func(t *testing.T) {
		cfg := graphMemoryBaseConfig()
		g := validEnabledGraphMemory()
		g.EntityTypes.Custom = []GraphMemoryEntityTypeConfig{
			{Name: "Entity", Description: "reserved"},
			{Name: "dup", Description: "first"},
			{Name: "dup", Description: "second"},
		}
		g.EntityTypes.Excluded = []string{"Entity", "ghost-type"}
		cfg.GraphMemory = g
		assert.NoError(t, cfg.validate())
	})
}
