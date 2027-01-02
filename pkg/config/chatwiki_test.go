package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// TestChatWikiConfigDefaults verifies DefaultChatWikiConfig returns correct values.
func TestChatWikiConfigDefaults(t *testing.T) {
	cfg := DefaultChatWikiConfig()

	assert.Equal(t, "./wiki", cfg.WikiDir)
	assert.Equal(t, "Below is the wiki index of knowledge compiled from past conversations. Use it as persistent context.", cfg.IndexPrompt)
	assert.Equal(t, 50, cfg.SparseThreshold)
	assert.Equal(t, "60m", cfg.AutoCompileInterval)
}

// TestChatWikiConfigValidation tests validation of ChatWikiConfig fields.
func TestChatWikiConfigValidation(t *testing.T) {
	tests := []struct {
		name          string
		config        Config
		expectError   bool
		errorContains string
	}{
		{
			name: "valid defaults",
			config: Config{
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: DefaultChatWikiConfig(),
				Worker:   DefaultWorkerConfig(),
			},
			expectError: false,
		},
		{
			name: "valid custom wiki dir",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig {
					cfg := DefaultChatWikiConfig()
					cfg.WikiDir = "/home/user/wiki"
					cfg.SparseThreshold = 100
					return cfg
				}(),
			},
			expectError: false,
		},
		{
			name: "empty wiki dir is allowed",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig {
					cfg := DefaultChatWikiConfig()
					cfg.WikiDir = ""
					cfg.Enabled = false
					return cfg
				}(),
			},
			expectError: false,
		},
		{
			name: "relative path allowed",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "relative/path"; return cfg }(),
			},
			expectError: false,
		},
		{
			name: "root directory rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "etc directory rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/etc"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "usr directory rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/usr"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "threshold zero rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.SparseThreshold = 0; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.sparse_threshold must be at least 1",
		},
		{
			name: "threshold negative rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.SparseThreshold = -5; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.sparse_threshold must be at least 1",
		},
		{
			name: "threshold one is valid",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.SparseThreshold = 1; return cfg }(),
			},
			expectError: false,
		},
		{
			name: "/var rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/var"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/sys rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/sys"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/proc rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/proc"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/dev rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/dev"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/bin rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/bin"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/sbin rejected",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/sbin"; return cfg }(),
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "subdirectory of system dir is allowed",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig { cfg := DefaultChatWikiConfig(); cfg.WikiDir = "/var/lib/wiki"; return cfg }(),
			},
			expectError: false,
		},
		{
			name: "valid auto compile interval",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig {
					cfg := DefaultChatWikiConfig()
					cfg.WikiDir = "/opt/wiki"
					cfg.AutoCompileInterval = "30m"
					return cfg
				}(),
			},
			expectError: false,
		},
		{
			name: "invalid auto compile interval format",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig {
					cfg := DefaultChatWikiConfig()
					cfg.WikiDir = "/opt/wiki"
					cfg.AutoCompileInterval = "abc"
					return cfg
				}(),
			},
			expectError:   true,
			errorContains: "chat_wiki.auto_compile_interval must be a valid duration",
		},
		{
			name: "auto compile interval too short",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig {
					cfg := DefaultChatWikiConfig()
					cfg.WikiDir = "/opt/wiki"
					cfg.AutoCompileInterval = "30s"
					return cfg
				}(),
			},
			expectError:   true,
			errorContains: "chat_wiki.auto_compile_interval must be at least 1 minute",
		},
		{
			name: "auto compile interval exactly 1 minute",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig {
					cfg := DefaultChatWikiConfig()
					cfg.WikiDir = "/opt/wiki"
					cfg.AutoCompileInterval = "1m"
					return cfg
				}(),
			},
			expectError: false,
		},
		{
			name: "auto compile interval empty is allowed",
			config: Config{
				Worker:   DefaultWorkerConfig(),
				TgToken:  "test-token",
				Aletheia: DefaultAletheiaConfig(),
				ChatWiki: func() ChatWikiConfig {
					cfg := DefaultChatWikiConfig()
					cfg.WikiDir = "/opt/wiki"
					cfg.AutoCompileInterval = ""
					return cfg
				}(),
			},
			expectError: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.config.validate()
			if tt.expectError {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tt.errorContains)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

// TestChatWikiConfigUnmarshal tests YAML unmarshaling of chat_wiki section.
func TestChatWikiConfigUnmarshal(t *testing.T) {
	t.Run("with chat_wiki section", func(t *testing.T) {
		yamlContent := `
chat_wiki:
  wiki_dir: "/data/my-wiki"
  index_prompt: "Custom prompt text"
  sparse_threshold: 100
`
		cfg := &Config{}
		err := yaml.Unmarshal([]byte(yamlContent), cfg)
		require.NoError(t, err)

		assert.Equal(t, "/data/my-wiki", cfg.ChatWiki.WikiDir)
		assert.Equal(t, "Custom prompt text", cfg.ChatWiki.IndexPrompt)
		assert.Equal(t, 100, cfg.ChatWiki.SparseThreshold)
	})

	t.Run("without chat_wiki section falls back to zero values", func(t *testing.T) {
		yamlContent := `
tg_token: "test-token"
`
		cfg := &Config{}
		err := yaml.Unmarshal([]byte(yamlContent), cfg)
		require.NoError(t, err)

		assert.Empty(t, cfg.ChatWiki.WikiDir)
		assert.Empty(t, cfg.ChatWiki.IndexPrompt)
		assert.Zero(t, cfg.ChatWiki.SparseThreshold)
	})
}

// TestGetChatWikiConfig tests the GetChatWikiConfig method.
func TestGetChatWikiConfig(t *testing.T) {
	cfg := &Config{
		ChatWiki: func() ChatWikiConfig {
			cfg := DefaultChatWikiConfig()
			cfg.WikiDir = "/test/wiki"
			cfg.IndexPrompt = "test prompt"
			cfg.SparseThreshold = 25
			return cfg
		}(),
	}

	wikiCfg := cfg.GetChatWikiConfig()
	require.NotNil(t, wikiCfg)
	assert.Equal(t, "/test/wiki", wikiCfg.WikiDir)
	assert.Equal(t, "test prompt", wikiCfg.IndexPrompt)
	assert.Equal(t, 25, wikiCfg.SparseThreshold)
}
