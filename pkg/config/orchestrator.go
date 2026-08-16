package config

// CompactionConfig configures mid-session history compaction for the
// orchestrator. It is nested under OrchestratorConfig.
type CompactionConfig struct {
	// Enabled turns mid-session compaction on or off. When false, sessions
	// run without compaction and rely solely on the model context limit.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`

	// TriggerRatio is the fraction of the model context usage above which
	// compaction is attempted before the next LLM call.
	TriggerRatio float64 `yaml:"trigger_ratio" mapstructure:"trigger_ratio"`

	// CharFallbackCeiling is the total history character count above which
	// compaction triggers when token usage is unavailable. This is an
	// uncalibrated heuristic: it exists as a safety net, not a precise
	// signal.
	CharFallbackCeiling int `yaml:"char_fallback_ceiling" mapstructure:"char_fallback_ceiling"`

	// CompactRatio is the fraction of unpinned history archived per
	// compaction run.
	CompactRatio float64 `yaml:"compact_ratio" mapstructure:"compact_ratio"`

	// ArchiveDir is the directory where compaction archives are written.
	ArchiveDir string `yaml:"archive_dir" mapstructure:"archive_dir"`

	// CleanupPrompt is the prompt used to clean the archived verbatim
	// transcript into structured notes. Empty string selects the built-in
	// default prompt.
	CleanupPrompt string `yaml:"cleanup_prompt" mapstructure:"cleanup_prompt"`

	// LeafEnabled turns compaction on for delegate_task leaf subagents. It
	// is off by default so main-bot delegation behavior stays unchanged
	// until leaf compaction is explicitly opted into.
	LeafEnabled bool `yaml:"leaf_enabled" mapstructure:"leaf_enabled"`
}

// OrchestratorConfig holds configuration for the orchestrator sessions.
type OrchestratorConfig struct {
	// SystemPromptFile is the path to the orchestrator system prompt file.
	// Empty string selects the built-in default prompt.
	SystemPromptFile string `yaml:"system_prompt_file" mapstructure:"system_prompt_file"`

	// RulesDir is the directory holding orchestrator rule documents.
	// Empty string, or a missing directory, is not an error: rules are
	// simply not loaded.
	RulesDir string `yaml:"rules_dir" mapstructure:"rules_dir"`

	// MaxSubagents is the maximum number of subagents a single session may
	// dispatch.
	MaxSubagents int `yaml:"max_subagents" mapstructure:"max_subagents"`

	// MaxIterations is the orchestrator loop cap. Zero means unlimited,
	// matching the native semantics of the underlying agent loop.
	MaxIterations int `yaml:"max_iterations" mapstructure:"max_iterations"`

	// Compaction configures mid-session history compaction.
	Compaction CompactionConfig `yaml:"compaction" mapstructure:"compaction"`
}

// DefaultOrchestratorConfig returns the default orchestrator configuration:
// 16-way subagent dispatch, a 256-iteration loop cap, compaction enabled at
// 75% context usage with a 50% archive ratio, and leaf compaction off.
func DefaultOrchestratorConfig() OrchestratorConfig {
	return OrchestratorConfig{
		SystemPromptFile: "",
		RulesDir:         "",
		MaxSubagents:     16,
		MaxIterations:    256,
		Compaction: CompactionConfig{
			Enabled:             true,
			TriggerRatio:        0.75,
			CharFallbackCeiling: 400000,
			CompactRatio:        0.5,
			ArchiveDir:          "./orchestrator_archive",
			CleanupPrompt:       "",
			LeafEnabled:         false,
		},
	}
}

// GetOrchestratorConfig returns the orchestrator configuration from the
// main config. Read it at use time, never at package initialization.
func (c *Config) GetOrchestratorConfig() *OrchestratorConfig {
	return &c.Orchestrator
}
