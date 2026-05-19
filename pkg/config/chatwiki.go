package config

// ChatWikiConfig holds configuration for the wiki memory system.
type ChatWikiConfig struct {
	// WikiDir is the absolute filesystem path where wiki data is stored.
	WikiDir string `yaml:"wiki_dir" mapstructure:"wiki_dir"`
	// IndexPrompt is the prompt prefix prepended to the wiki index content.
	IndexPrompt string `yaml:"index_prompt" mapstructure:"index_prompt"`
	// SparseThreshold is the word count threshold below which a wiki page is flagged as sparse.
	SparseThreshold int `yaml:"sparse_threshold" mapstructure:"sparse_threshold"`
}

// DefaultChatWikiConfig returns the default wiki memory configuration.
func DefaultChatWikiConfig() ChatWikiConfig {
	return ChatWikiConfig{
		WikiDir:         "/opt/agent/wiki",
		IndexPrompt:     "Below is the wiki index of knowledge compiled from past conversations. Use it as persistent context.",
		SparseThreshold: 50,
	}
}

// GetChatWikiConfig returns the ChatWiki configuration from the main config.
func (c *Config) GetChatWikiConfig() *ChatWikiConfig {
	return &c.ChatWiki
}
