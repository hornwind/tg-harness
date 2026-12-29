package config

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestDefaultOrchestratorConfig pins every orchestrator and compaction
// default value.
func TestDefaultOrchestratorConfig(t *testing.T) {
	cfg := DefaultOrchestratorConfig()

	assert.Empty(t, cfg.Model, "empty selection leaves the built-in agent purpose in effect")
	assert.Empty(t, cfg.RulesDir)
	assert.Equal(t, 48, cfg.MaxSubagents)
	assert.Equal(t, 256, cfg.MaxIterations)

	assert.True(t, cfg.Compaction.Enabled)
	assert.Equal(t, 0.75, cfg.Compaction.TriggerRatio)
	assert.Equal(t, 0.5, cfg.Compaction.TargetRatio)
	assert.Equal(t, 0, cfg.Compaction.GenerationReserve, "zero selects automatic reserve planning")
	assert.Equal(t, "./orchestrator_archive", cfg.Compaction.ArchiveDir)
	assert.Empty(t, cfg.Compaction.CleanupPrompt, "empty cleanup prompt selects the built-in default")
	assert.False(t, cfg.Compaction.LeafEnabled, "leaf compaction must be opt-in")
}

func TestOrchestratorModelLoadsFromYAML(t *testing.T) {
	cfg, err := initConfigFromYAML(t, `tg_token: test-token
main_system_prompt_file_path: main-prompt.txt
orchestrator:
  model: " CoDiNg "
  system_prompt_file: removed-path-that-does-not-exist.txt
  rules_dir: orchestration-rules
`)
	require.NoError(t, err)
	assert.Equal(t, models.ModelPurpose(" CoDiNg "), cfg.Orchestrator.Model)
	assert.Equal(t, "orchestration-rules", cfg.Orchestrator.RulesDir)
	assert.Equal(t, "main-prompt.txt", cfg.MainSystemPromptFilePath)
}

// TestGetOrchestratorConfig verifies the accessor reaches the Config struct
// (lazy read: the built-in default config works with no file present).
func TestGetOrchestratorConfig(t *testing.T) {
	acc := defaultConfig.GetOrchestratorConfig()
	assert.Equal(t, defaultConfig.Orchestrator, *acc)
	assert.Equal(t, 48, acc.MaxSubagents)
}
