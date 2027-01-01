package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// validEmbedderConfig returns a structurally valid embedder entry.
func validEmbedderConfig() EmbedderConfig {
	return EmbedderConfig{
		Name:           "main",
		BaseURL:        "https://api.example.com/v1",
		APIKey:         "sk-test",
		Model:          "text-embedding-3-small",
		Dimensions:     1536,
		RequestTimeout: "30s",
	}
}

// TestEmbedderConfigValidate verifies per-entry structural validation.
func TestEmbedderConfigValidate(t *testing.T) {
	tests := []struct {
		name          string
		mutate        func(*EmbedderConfig)
		expectError   bool
		errorContains string
	}{
		{
			name:        "valid entry passes",
			mutate:      func(e *EmbedderConfig) {},
			expectError: false,
		},
		{
			name:          "empty name rejected",
			mutate:        func(e *EmbedderConfig) { e.Name = "" },
			expectError:   true,
			errorContains: "missing name",
		},
		{
			name:          "empty url rejected",
			mutate:        func(e *EmbedderConfig) { e.BaseURL = "" },
			expectError:   true,
			errorContains: "missing url",
		},
		{
			name:          "relative url rejected",
			mutate:        func(e *EmbedderConfig) { e.BaseURL = "api.example.com/v1" },
			expectError:   true,
			errorContains: "invalid url",
		},
		{
			name:          "empty model rejected",
			mutate:        func(e *EmbedderConfig) { e.Model = "" },
			expectError:   true,
			errorContains: "missing model",
		},
		{
			name:          "zero dimensions rejected",
			mutate:        func(e *EmbedderConfig) { e.Dimensions = 0 },
			expectError:   true,
			errorContains: "invalid dimensions 0",
		},
		{
			name:          "negative dimensions rejected",
			mutate:        func(e *EmbedderConfig) { e.Dimensions = -5 },
			expectError:   true,
			errorContains: "invalid dimensions -5",
		},
		{
			name:          "unparsable timeout rejected",
			mutate:        func(e *EmbedderConfig) { e.RequestTimeout = "abc" },
			expectError:   true,
			errorContains: "invalid request_timeout",
		},
		{
			name:          "zero timeout rejected",
			mutate:        func(e *EmbedderConfig) { e.RequestTimeout = "0s" },
			expectError:   true,
			errorContains: "non-positive request_timeout",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			entry := validEmbedderConfig()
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

// TestConfigValidateEmbedderEntries verifies the validate() loop over
// embedder entries, which runs regardless of any graphmemory config.
func TestConfigValidateEmbedderEntries(t *testing.T) {
	newConfig := func(entries ...EmbedderConfig) Config {
		return Config{
			TgToken:   "test-token",
			Aletheia:  DefaultAletheiaConfig(),
			Worker:    DefaultWorkerConfig(),
			ChatWiki:  DefaultChatWikiConfig(),
			Embedders: entries,
		}
	}

	t.Run("valid entry list passes", func(t *testing.T) {
		cfg := newConfig(validEmbedderConfig(), func() EmbedderConfig {
			e := validEmbedderConfig()
			e.Name = "secondary"
			e.Model = "text-embedding-3-large"
			e.Dimensions = 3072
			return e
		}())
		assert.NoError(t, cfg.validate())
	})

	t.Run("duplicate names fail", func(t *testing.T) {
		dup := validEmbedderConfig()
		cfg := newConfig(validEmbedderConfig(), dup)
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "duplicate embedder name")
		assert.Contains(t, err.Error(), dup.Name)
	})

	t.Run("zero dimensions fail without graphmemory section", func(t *testing.T) {
		cfg := newConfig(func() EmbedderConfig {
			e := validEmbedderConfig()
			e.Dimensions = 0
			return e
		}())
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "embedders configuration error (entry 0)")
		assert.Contains(t, err.Error(), "invalid dimensions")
	})

	t.Run("invalid entry fails even with graphmemory absent and token set", func(t *testing.T) {
		cfg := newConfig(func() EmbedderConfig {
			e := validEmbedderConfig()
			e.RequestTimeout = "abc"
			return e
		}())
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "invalid request_timeout")
	})
}

// TestEmbedderSectionUnmarshal tests YAML unmarshaling of the embedders
// section via plain yaml.Unmarshal, the same mechanism chatwiki_test uses.
func TestEmbedderSectionUnmarshal(t *testing.T) {
	t.Run("with embedders section", func(t *testing.T) {
		yamlContent := `
embedders:
  - name: "main"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    model: "text-embedding-3-small"
    dimensions: 1536
    request_timeout: "30s"
  - name: "secondary"
    url: "https://other.example.com/v1"
    api_key: "sk-other"
    model: "text-embedding-3-large"
    dimensions: 3072
    request_timeout: "1m"
`
		cfg := &Config{}
		err := yaml.Unmarshal([]byte(yamlContent), cfg)
		require.NoError(t, err)

		require.Len(t, cfg.Embedders, 2)

		first := cfg.Embedders[0]
		assert.Equal(t, "main", first.Name)
		assert.Equal(t, "https://api.example.com/v1", first.BaseURL)
		assert.Equal(t, "sk-test", first.APIKey)
		assert.Equal(t, "text-embedding-3-small", first.Model)
		assert.Equal(t, 1536, first.Dimensions)
		assert.Equal(t, "30s", first.RequestTimeout)

		second := cfg.Embedders[1]
		assert.Equal(t, "secondary", second.Name)
		assert.Equal(t, "https://other.example.com/v1", second.BaseURL)
		assert.Equal(t, "text-embedding-3-large", second.Model)
		assert.Equal(t, 3072, second.Dimensions)
		assert.Equal(t, "1m", second.RequestTimeout)
	})

	t.Run("without embedders section yields empty list", func(t *testing.T) {
		yamlContent := `
tg_token: "test-token"
`
		cfg := &Config{}
		err := yaml.Unmarshal([]byte(yamlContent), cfg)
		require.NoError(t, err)

		assert.Len(t, cfg.Embedders, 0)
	})

	t.Run("old config without embedders loads unchanged", func(t *testing.T) {
		yamlContent := `
tg_token: "test-token"
db_path: "/tmp/bot.db"
log_level: "info"
models:
  - name: "default"
    model: "gpt-4o"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
chat_wiki:
  wiki_dir: "/data/my-wiki"
`
		cfg := &Config{}
		err := yaml.Unmarshal([]byte(yamlContent), cfg)
		require.NoError(t, err)

		assert.Equal(t, "test-token", cfg.TgToken)
		assert.Equal(t, "/tmp/bot.db", cfg.DBPath)
		assert.Equal(t, "info", cfg.LogLevel)
		require.Len(t, cfg.Models, 1)
		assert.Equal(t, "default", cfg.Models[0].Name)
		assert.Equal(t, "/data/my-wiki", cfg.ChatWiki.WikiDir)
		assert.Len(t, cfg.Embedders, 0)
	})
}

// TestGetEmbedderConfigs tests the GetEmbedderConfigs getter.
func TestGetEmbedderConfigs(t *testing.T) {
	cfg := &Config{Embedders: []EmbedderConfig{validEmbedderConfig()}}

	entries := cfg.GetEmbedderConfigs()
	require.Len(t, entries, 1)
	assert.Equal(t, "main", entries[0].Name)
}
