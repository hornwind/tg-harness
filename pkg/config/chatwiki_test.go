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

	assert.Equal(t, "/opt/agent/wiki", cfg.WikiDir)
	assert.Equal(t, "Below is the wiki index of knowledge compiled from past conversations. Use it as persistent context.", cfg.IndexPrompt)
	assert.Equal(t, 50, cfg.SparseThreshold)
}

// TestChatWikiConfigValidation tests validation of ChatWikiConfig fields.
func TestChatWikiConfigValidation(t *testing.T) {
	tests := []struct {
		name        string
		config      Config
		expectError bool
		errorContains string
	}{
		{
			name: "valid defaults",
			config: Config{
				TgToken:  "test-token",
				ChatWiki: DefaultChatWikiConfig(),
			},
			expectError: false,
		},
		{
			name: "valid custom wiki dir",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/home/user/wiki",
					SparseThreshold: 100,
				},
			},
			expectError: false,
		},
		{
			name: "empty wiki dir is allowed",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "",
					SparseThreshold: 50,
				},
			},
			expectError: false,
		},
		{
			name: "relative path rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "relative/path",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir must be an absolute path",
		},
		{
			name: "root directory rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "etc directory rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/etc",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "usr directory rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/usr",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "threshold zero rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/opt/agent/wiki",
					SparseThreshold: 0,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.sparse_threshold must be at least 1",
		},
		{
			name: "threshold negative rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/opt/agent/wiki",
					SparseThreshold: -5,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.sparse_threshold must be at least 1",
		},
		{
			name: "threshold one is valid",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/opt/agent/wiki",
					SparseThreshold: 1,
				},
			},
			expectError: false,
		},
		{
			name: "/var rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/var",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/sys rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/sys",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/proc rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/proc",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/dev rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/dev",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/bin rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/bin",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "/sbin rejected",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/sbin",
					SparseThreshold: 50,
				},
			},
			expectError:   true,
			errorContains: "chat_wiki.wiki_dir cannot be set to system directory",
		},
		{
			name: "subdirectory of system dir is allowed",
			config: Config{
				TgToken: "test-token",
				ChatWiki: ChatWikiConfig{
					WikiDir:         "/var/lib/wiki",
					SparseThreshold: 50,
				},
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
tgToken: "test-token"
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
		ChatWiki: ChatWikiConfig{
			WikiDir:         "/test/wiki",
			IndexPrompt:     "test prompt",
			SparseThreshold: 25,
		},
	}

	wikiCfg := cfg.GetChatWikiConfig()
	require.NotNil(t, wikiCfg)
	assert.Equal(t, "/test/wiki", wikiCfg.WikiDir)
	assert.Equal(t, "test prompt", wikiCfg.IndexPrompt)
	assert.Equal(t, 25, wikiCfg.SparseThreshold)
}
