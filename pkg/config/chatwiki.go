package config

// ChatWikiConfig holds configuration for the wiki memory system.
type ChatWikiConfig struct {
	// WikiDir is the absolute filesystem path where wiki data is stored.
	WikiDir string `yaml:"wiki_dir" mapstructure:"wiki_dir"`
	// IndexPrompt is the prompt prefix prepended to the wiki index content.
	IndexPrompt string `yaml:"index_prompt" mapstructure:"index_prompt"`
	// SparseThreshold is the word count threshold below which a wiki page is flagged as sparse.
	SparseThreshold int `yaml:"sparse_threshold" mapstructure:"sparse_threshold"`

	// Enabled is the master toggle for the wiki-memory system.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`
	// AutoCompile toggles auto-trigger after context compaction.
	// When false, wiki tools still work but no auto-trigger occurs.
	AutoCompile bool `yaml:"auto_compile" mapstructure:"auto_compile"`
	// AutoCompileInterval is the interval between automatic wiki compilations.
	// Parsed via time.ParseDuration. Must be at least 1 minute.
	AutoCompileInterval string `yaml:"auto_compile_interval" mapstructure:"auto_compile_interval"`
	// Timeout is the max duration for the full wiki pipeline (lint + compile).
	// Parsed via time.ParseDuration.
	Timeout string `yaml:"timeout" mapstructure:"timeout"`
	// MaxFilesPerRun is the max archive files processed per compilation run.
	MaxFilesPerRun int `yaml:"max_files_per_run" mapstructure:"max_files_per_run"`
	// ContextWindow is the token budget for context estimation.
	ContextWindow int `yaml:"context_window" mapstructure:"context_window"`
}

// DefaultChatWikiConfig returns the default wiki memory configuration.
func DefaultChatWikiConfig() ChatWikiConfig {
	return ChatWikiConfig{
		WikiDir:         "./wiki", // must be relative path
		IndexPrompt:     "Below is the wiki index of knowledge compiled from past conversations. Use it as persistent context.",
		SparseThreshold: 50,

		Enabled:             false,
		AutoCompile:         false,
		AutoCompileInterval: "60m",
		Timeout:             "1200s",
		MaxFilesPerRun:      8,
		ContextWindow:       200000,
	}
}

// GetChatWikiConfig returns the ChatWiki configuration from the main config.
func (c *Config) GetChatWikiConfig() *ChatWikiConfig {
	return &c.ChatWiki
}
