package config

// CompactionConfig configures adaptive mid-session history compaction for the
// orchestrator and delegate-task leaf sessions. It is nested under
// OrchestratorConfig.
type CompactionConfig struct {
	// Enabled turns mid-session compaction on or off for orchestrator
	// sessions. When false, orchestrator sessions run without adaptive
	// compaction.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`

	// LeafEnabled turns compaction on for delegate_task leaf subagents and
	// scheduled subagent runs. It is independent of Enabled and off by
	// default.
	LeafEnabled bool `yaml:"leaf_enabled" mapstructure:"leaf_enabled"`

	// TriggerRatio is the fraction of the model context window at which
	// compaction triggers before the next working request.
	TriggerRatio float64 `yaml:"trigger_ratio" mapstructure:"trigger_ratio"`

	// TargetRatio is the soft fraction of the model context window to retain
	// after compaction.
	TargetRatio float64 `yaml:"target_ratio" mapstructure:"target_ratio"`

	// GenerationReserve is the explicit token reserve for generation. Zero
	// selects positive models[].max_tokens as a planning hint when available,
	// otherwise a bounded trial reserve.
	GenerationReserve int `yaml:"generation_reserve" mapstructure:"generation_reserve"`

	// ArchiveDir is the directory where session archives are written.
	ArchiveDir string `yaml:"archive_dir" mapstructure:"archive_dir"`

	// CleanupPrompt is the system prompt used to summarize archived
	// transcripts. Empty string selects the built-in adaptive prompt.
	CleanupPrompt string `yaml:"cleanup_prompt" mapstructure:"cleanup_prompt"`
}

// Legacy compaction keys removed from the active schema. They are checked
// during configuration loading so operators receive migration guidance
// instead of silent re-interpretation.
const (
	legacyCompactionCompactRatioKey        = "orchestrator.compaction.compact_ratio"
	legacyCompactionCharFallbackCeilingKey = "orchestrator.compaction.char_fallback_ceiling"
)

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
// 48-way subagent dispatch, a 256-iteration loop cap, orchestrator compaction
// enabled with a 75% trigger, 50% target and automatic reserve, and leaf
// compaction off.
func DefaultOrchestratorConfig() OrchestratorConfig {
	return OrchestratorConfig{
		SystemPromptFile: "",
		RulesDir:         "",
		MaxSubagents:     48,
		MaxIterations:    256,
		Compaction: CompactionConfig{
			Enabled:           true,
			LeafEnabled:       false,
			TriggerRatio:      0.75,
			TargetRatio:       0.5,
			GenerationReserve: 0,
			ArchiveDir:        "./orchestrator_archive",
			CleanupPrompt:     "",
		},
	}
}

// GetOrchestratorConfig returns the orchestrator configuration from the
// main config. Read it at use time, never at package initialization.
func (c *Config) GetOrchestratorConfig() *OrchestratorConfig {
	return &c.Orchestrator
}
