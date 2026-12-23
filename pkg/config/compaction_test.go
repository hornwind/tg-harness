package config

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/spf13/cobra"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func compactionBaseConfig(models []ModelConfig) *Config {
	cfg := defaultConfig
	cfg.TgToken = "test-token"
	cfg.Models = models
	return &cfg
}

func disabledCompactionConfig(models []ModelConfig) *Config {
	cfg := compactionBaseConfig(models)
	cfg.Orchestrator.Compaction.Enabled = false
	cfg.Orchestrator.Compaction.LeafEnabled = false
	return cfg
}

func initConfigFromYAML(t *testing.T, yamlContent string) (*Config, error) {
	t.Helper()
	prev := GetConfig()
	t.Cleanup(func() { SetConfig(prev) })
	configFile := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(configFile, []byte(yamlContent), 0o600))
	cmd := &cobra.Command{}
	SetFlags(cmd)
	require.NoError(t, cmd.PersistentFlags().Set("config", configFile))
	return InitConfig(cmd)
}

func warnEntries(obs *observer.ObservedLogs) []observer.LoggedEntry {
	return obs.FilterLevelExact(zapcore.WarnLevel).All()
}

func legacyWarningCount(obs *observer.ObservedLogs, key string) int {
	count := 0
	for _, entry := range warnEntries(obs) {
		if entry.ContextMap()["key"] == key {
			count++
		}
	}
	return count
}

func assertNoLegacyWarnings(t *testing.T, obs *observer.ObservedLogs) {
	t.Helper()
	for _, entry := range warnEntries(obs) {
		assert.NotContains(t, entry.Message, "compact_ratio")
		assert.NotContains(t, entry.Message, "char_fallback_ceiling")
	}
}

func TestValidateDuplicateModelNames(t *testing.T) {
	cases := []struct {
		name        string
		models      []ModelConfig
		wantContain []string
	}{
		{
			name: "nonadjacent duplicates with different purposes",
			models: []ModelConfig{
				{Name: "summary", Purpose: models.ModelPurposeChat},
				{Name: "other", Purpose: models.ModelPurposeVision},
				{Name: "worker", Purpose: models.ModelPurposeAgent},
				{Name: "summary", Purpose: models.ModelPurposeSummarization},
			},
			wantContain: []string{
				`models[3].name duplicates models[0].name ("summary"). Choose a unique backend name.`,
			},
		},
		{
			name: "duplicate explicit default",
			models: []ModelConfig{
				{Name: "default", Purpose: models.ModelPurposeDefault},
				{Name: "default", Purpose: models.ModelPurposeAgent},
			},
			wantContain: []string{
				`models[1].name duplicates models[0].name ("default"). Choose a unique backend name.`,
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := disabledCompactionConfig(tc.models)
			err := cfg.validate()
			require.Error(t, err)
			for _, want := range tc.wantContain {
				assert.Contains(t, err.Error(), want)
			}
		})
	}

	t.Run("rejected even with both compaction switches disabled", func(t *testing.T) {
		cfg := disabledCompactionConfig([]ModelConfig{
			{Name: "dup", APIKey: "sk-secret-canary"},
			{Name: "unique"},
			{Name: "dup", APIKey: "sk-secret-canary-2"},
		})
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), `models[2].name duplicates models[0].name ("dup")`)
		assert.NotContains(t, err.Error(), "sk-secret-canary")
	})

	t.Run("accepts unique names, same provider model and case-distinct names", func(t *testing.T) {
		cfg := disabledCompactionConfig([]ModelConfig{
			{Name: "Summary", Model: "gpt-4o"},
			{Name: "summary", Model: "gpt-4o"},
			{Name: "third", Model: "gpt-4o"},
		})
		require.NoError(t, cfg.validate())
	})

	t.Run("accepts generated default alias and explicit default with unique names", func(t *testing.T) {
		implicit := disabledCompactionConfig([]ModelConfig{
			{Name: "first", Model: "gpt-4o"},
			{Name: "second", Model: "gpt-4o"},
		})
		require.NoError(t, implicit.validate())

		explicit := disabledCompactionConfig([]ModelConfig{
			{Name: "first", Model: "gpt-4o"},
			{Name: "default", Model: "gpt-4o"},
		})
		require.NoError(t, explicit.validate())
	})
}

func TestCompactionLegacyKeyWarnings(t *testing.T) {
	legacyBase := "tg_token: token\n"
	cases := []struct {
		name        string
		yaml        string
		env         map[string]string
		wantWarns   map[string]int
		wantTarget  float64
		wantTrigger float64
		wantEnabled bool
		wantLeaf    bool
	}{
		{
			name:        "absent section uses defaults with no warnings",
			yaml:        legacyBase,
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
		{
			name:        "partial current keys only produces no warning",
			yaml:        "tg_token: token\norchestrator:\n  compaction:\n    enabled: false\n",
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: false,
			wantLeaf:    false,
		},
		{
			name:        "partial leaf switch preserves independent false orchestrator switch",
			yaml:        "tg_token: token\norchestrator:\n  compaction:\n    enabled: false\n    leaf_enabled: true\n",
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: false,
			wantLeaf:    true,
		},
		{
			name:        "legacy compact_ratio default warns once and new defaults apply",
			yaml:        "tg_token: token\norchestrator:\n  compaction:\n    compact_ratio: 0.5\n",
			wantWarns:   map[string]int{"orchestrator.compaction.compact_ratio": 1},
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
		{
			name:        "legacy zero compact_ratio warns once",
			yaml:        "tg_token: token\norchestrator:\n  compaction:\n    compact_ratio: 0\n",
			wantWarns:   map[string]int{"orchestrator.compaction.compact_ratio": 1},
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
		{
			name:        "legacy char fallback former default warns once",
			yaml:        "tg_token: token\norchestrator:\n  compaction:\n    char_fallback_ceiling: 400000\n",
			wantWarns:   map[string]int{"orchestrator.compaction.char_fallback_ceiling": 1},
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
		{
			name:        "legacy zero char fallback warns once",
			yaml:        "tg_token: token\norchestrator:\n  compaction:\n    char_fallback_ceiling: 0\n",
			wantWarns:   map[string]int{"orchestrator.compaction.char_fallback_ceiling": 1},
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
		{
			name: "both legacy keys warn once each",
			yaml: "tg_token: token\norchestrator:\n  compaction:\n    compact_ratio: 0.3\n    char_fallback_ceiling: 12345\n",
			wantWarns: map[string]int{
				"orchestrator.compaction.compact_ratio":         1,
				"orchestrator.compaction.char_fallback_ceiling": 1,
			},
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
		{
			name: "environment-only legacy key warns once",
			yaml: legacyBase,
			env: map[string]string{
				"TG_BOT_ORCHESTRATOR.COMPACTION.COMPACT_RATIO": "0.12345",
			},
			wantWarns:   map[string]int{"orchestrator.compaction.compact_ratio": 1},
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
		{
			name: "same legacy key in file and environment warns once",
			yaml: "tg_token: token\norchestrator:\n  compaction:\n    compact_ratio: 0.25\n",
			env: map[string]string{
				"TG_BOT_ORCHESTRATOR.COMPACTION.COMPACT_RATIO": "0.25",
			},
			wantWarns:   map[string]int{"orchestrator.compaction.compact_ratio": 1},
			wantTarget:  0.5,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
		{
			name:        "mixed configuration uses explicit target ratio and warns for legacy key",
			yaml:        "tg_token: token\norchestrator:\n  compaction:\n    compact_ratio: 0.9\n    target_ratio: 0.4\n",
			wantWarns:   map[string]int{"orchestrator.compaction.compact_ratio": 1},
			wantTarget:  0.4,
			wantTrigger: 0.75,
			wantEnabled: true,
			wantLeaf:    false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for key, value := range tc.env {
				t.Setenv(key, value)
			}
			obs := captureConfigLogs(t)
			cfg, err := initConfigFromYAML(t, tc.yaml)
			require.NoError(t, err)

			assert.Equal(t, tc.wantTarget, cfg.Orchestrator.Compaction.TargetRatio)
			assert.Equal(t, tc.wantTrigger, cfg.Orchestrator.Compaction.TriggerRatio)
			assert.Equal(t, tc.wantEnabled, cfg.Orchestrator.Compaction.Enabled)
			assert.Equal(t, tc.wantLeaf, cfg.Orchestrator.Compaction.LeafEnabled)
			assert.Equal(t, 0, cfg.Orchestrator.Compaction.GenerationReserve)
			assert.Equal(t, "./orchestrator_archive", cfg.Orchestrator.Compaction.ArchiveDir)
			assert.Empty(t, cfg.Orchestrator.Compaction.CleanupPrompt)

			for _, key := range []string{
				"orchestrator.compaction.compact_ratio",
				"orchestrator.compaction.char_fallback_ceiling",
			} {
				assert.Equal(t, tc.wantWarns[key], legacyWarningCount(obs, key), key)
			}
			if len(tc.wantWarns) == 0 {
				assertNoLegacyWarnings(t, obs)
			}
			for _, entry := range warnEntries(obs) {
				fields := entry.ContextMap()
				assert.NotContains(t, fields, "config")
				if fields["key"] == "orchestrator.compaction.compact_ratio" {
					assert.Contains(t, entry.Message, "target_ratio")
					assert.NotContains(t, entry.Message, "0.12345")
				}
				if fields["key"] == "orchestrator.compaction.char_fallback_ceiling" {
					assert.Contains(t, entry.Message, "context_length")
				}
			}
		})
	}
}

func TestCompactionLegacyWarningDoesNotLeakConfiguration(t *testing.T) {
	obs := captureConfigLogs(t)
	yamlContent := `tg_token: SECRET-TOKEN-CANARY
openai_api_key: SECRET-OPENAI-CANARY
orchestrator:
  compaction:
    char_fallback_ceiling: 777
`
	cfg, err := initConfigFromYAML(t, yamlContent)
	require.NoError(t, err)
	require.NotNil(t, cfg)
	for _, entry := range obs.All() {
		assert.NotContains(t, entry.Message, "SECRET-TOKEN-CANARY")
		assert.NotContains(t, entry.Message, "SECRET-OPENAI-CANARY")
		for _, value := range entry.ContextMap() {
			assert.NotContains(t, fmt.Sprint(value), "SECRET-TOKEN-CANARY")
			assert.NotContains(t, fmt.Sprint(value), "SECRET-OPENAI-CANARY")
		}
		assert.NotContains(t, entry.Message, "777")
	}
}

func TestCompactionLegacyWarningRunsBeforeTypedDecodeError(t *testing.T) {
	obs := captureConfigLogs(t)
	yamlContent := `tg_token: token
orchestrator:
  compaction:
    compact_ratio: 0.9
    generation_reserve: 1.5
`
	_, err := initConfigFromYAML(t, yamlContent)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "orchestrator.compaction.generation_reserve")
	assert.Equal(t, 1, legacyWarningCount(obs, "orchestrator.compaction.compact_ratio"),
		"legacy warning must be emitted after reading and before typed decode fails")
}

func TestCompactionValidatesRatiosAndReserve(t *testing.T) {
	t.Run("nonfinite and out-of-range ratios fail naming key and value", func(t *testing.T) {
		cases := []struct {
			name    string
			target  float64
			trigger float64
			want    []string
		}{
			{"target nan", math.NaN(), 0.75, []string{"orchestrator.compaction.target_ratio", "NaN", "finite", "0 < target_ratio < trigger_ratio < 1"}},
			{"target inf", math.Inf(1), 0.75, []string{"orchestrator.compaction.target_ratio", "+Inf", "finite", "0 < target_ratio < trigger_ratio < 1"}},
			{"target zero", 0, 0.75, []string{"orchestrator.compaction.target_ratio", "got 0", "0 < target_ratio < trigger_ratio < 1"}},
			{"target one", 1, 0.75, []string{"orchestrator.compaction.target_ratio", "got 1", "0 < target_ratio < trigger_ratio < 1"}},
			{"target equal trigger", 0.75, 0.75, []string{"orchestrator.compaction.target_ratio", "orchestrator.compaction.trigger_ratio", "0.75", "0 < target_ratio < trigger_ratio < 1"}},
			{"trigger nan", 0.5, math.NaN(), []string{"orchestrator.compaction.trigger_ratio", "NaN", "finite", "0 < target_ratio < trigger_ratio < 1"}},
			{"trigger inf", 0.5, math.Inf(-1), []string{"orchestrator.compaction.trigger_ratio", "-Inf", "finite", "0 < target_ratio < trigger_ratio < 1"}},
			{"trigger one", 0.5, 1, []string{"orchestrator.compaction.trigger_ratio", "got 1", "0 < target_ratio < trigger_ratio < 1"}},
			{"trigger negative", 0.5, -0.1, []string{"orchestrator.compaction.trigger_ratio", "got -0.1", "0 < target_ratio < trigger_ratio < 1"}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				cfg := disabledCompactionConfig(nil)
				cfg.Orchestrator.Compaction.TargetRatio = tc.target
				cfg.Orchestrator.Compaction.TriggerRatio = tc.trigger
				err := cfg.validate()
				require.Error(t, err)
				for _, want := range tc.want {
					assert.Contains(t, err.Error(), want)
				}
			})
		}
	})

	t.Run("YAML nonfinite ratio fails validation", func(t *testing.T) {
		_, err := initConfigFromYAML(t, "tg_token: token\norchestrator:\n  compaction:\n    target_ratio: .nan\n")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "orchestrator.compaction.target_ratio")
		assert.Contains(t, err.Error(), "NaN")
	})

	t.Run("negative reserve fails", func(t *testing.T) {
		cfg := disabledCompactionConfig(nil)
		cfg.Orchestrator.Compaction.GenerationReserve = -5
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "orchestrator.compaction.generation_reserve")
		assert.Contains(t, err.Error(), "-5")
		assert.Contains(t, err.Error(), "allowed range")
	})

	t.Run("nonintegral reserve fails in file and environment inputs", func(t *testing.T) {
		cfg, err := initConfigFromYAML(t, "tg_token: token\norchestrator:\n  compaction:\n    generation_reserve: 1.5\n")
		require.Error(t, err)
		assert.Nil(t, cfg)
		assert.Contains(t, err.Error(), "orchestrator.compaction.generation_reserve")
		assert.Contains(t, err.Error(), "1.5")
		assert.Contains(t, err.Error(), "allowed range")

		t.Setenv("TG_BOT_ORCHESTRATOR.COMPACTION.GENERATION_RESERVE", "2.5")
		_, err = initConfigFromYAML(t, "tg_token: token\n")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "orchestrator.compaction.generation_reserve")
		assert.Contains(t, err.Error(), "2.5")
	})

	t.Run("negative reserve from environment fails validation", func(t *testing.T) {
		t.Setenv("TG_BOT_ORCHESTRATOR.COMPACTION.GENERATION_RESERVE", "-3")
		_, err := initConfigFromYAML(t, "tg_token: token\n")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "orchestrator.compaction.generation_reserve")
		assert.Contains(t, err.Error(), "-3")
	})
}

func TestCompactionValidatesEligibleModelCapacities(t *testing.T) {
	t.Run("both switches off skip capacity requirements", func(t *testing.T) {
		cfg := disabledCompactionConfig([]ModelConfig{
			{Name: "first", Purpose: models.ModelPurposeChat},
			{Name: "agent", Purpose: models.ModelPurposeAgent},
			{Name: "sum", Purpose: models.ModelPurposeSummarization},
			{Name: "default", Purpose: models.ModelPurposeDefault},
		})
		require.NoError(t, cfg.validate())
	})

	t.Run("agent purpose candidate requires context length", func(t *testing.T) {
		cfg := compactionBaseConfig([]ModelConfig{
			{Name: "main", ContextLength: 128000},
			{Name: "worker", Purpose: models.ModelPurposeAgent, ContextLength: 0},
		})
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "models[1].context_length")
		assert.Contains(t, err.Error(), `"worker"`)
		assert.Contains(t, err.Error(), "agent")
		assert.Contains(t, err.Error(), "got 0")
		assert.Contains(t, err.Error(), "allowed range")
	})

	t.Run("summarization candidate requires context length", func(t *testing.T) {
		cfg := compactionBaseConfig([]ModelConfig{
			{Name: "main", ContextLength: 128000},
			{Name: "summarizer", Purpose: models.ModelPurposeSummarization, ContextLength: -4},
		})
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "models[1].context_length")
		assert.Contains(t, err.Error(), `"summarizer"`)
		assert.Contains(t, err.Error(), "summarization")
		assert.Contains(t, err.Error(), "got -4")
	})

	t.Run("automatic first-model alias is validated", func(t *testing.T) {
		cfg := compactionBaseConfig([]ModelConfig{
			{Name: "first", Purpose: models.ModelPurposeChat, ContextLength: 0},
			{Name: "other", Purpose: models.ModelPurposeChat, ContextLength: 128000},
		})
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "models[0].context_length")
		assert.Contains(t, err.Error(), `"first"`)
		assert.Contains(t, err.Error(), "automatic first-model alias")
	})

	t.Run("explicit default replaces automatic alias and unrelated models are skipped", func(t *testing.T) {
		cfg := compactionBaseConfig([]ModelConfig{
			{Name: "chat-first", Purpose: models.ModelPurposeChat, ContextLength: 0},
			{Name: "default", Purpose: models.ModelPurposeDefault, ContextLength: 128000},
			{Name: "chat-other", Purpose: models.ModelPurposeChat, ContextLength: 0},
		})
		require.NoError(t, cfg.validate())
	})

	t.Run("explicit default capacity is validated", func(t *testing.T) {
		cfg := compactionBaseConfig([]ModelConfig{
			{Name: "chat-first", Purpose: models.ModelPurposeChat, ContextLength: 128000},
			{Name: "default", Purpose: models.ModelPurposeDefault, ContextLength: 0},
		})
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "models[1].context_length")
		assert.Contains(t, err.Error(), `"default"`)
	})

	t.Run("non-default-named default purpose backend is not eligible", func(t *testing.T) {
		cfg := compactionBaseConfig([]ModelConfig{
			{Name: "agent", Purpose: models.ModelPurposeAgent, ContextLength: 128000},
			{Name: "fallback", Purpose: models.ModelPurposeDefault, ContextLength: 0},
		})
		require.NoError(t, cfg.validate(),
			"runtime routes default by backend name, so a non-default-named purpose-default entry is not a compaction role")
	})

	t.Run("leaf enabled validates resolved default working route", func(t *testing.T) {
		cfg := compactionBaseConfig([]ModelConfig{
			{Name: "first", Purpose: models.ModelPurposeChat, ContextLength: 0},
		})
		cfg.Orchestrator.Compaction.Enabled = false
		cfg.Orchestrator.Compaction.LeafEnabled = true
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "models[0].context_length")
		assert.Contains(t, err.Error(), "automatic first-model alias")
	})

	t.Run("total model contexts are validated independently for mismatched capacities", func(t *testing.T) {
		cfg := compactionBaseConfig([]ModelConfig{
			{Name: "working", Purpose: models.ModelPurposeAgent, ContextLength: 131072},
			{Name: "summary", Purpose: models.ModelPurposeSummarization, ContextLength: 8192},
		})
		require.NoError(t, cfg.validate())

		cfg.Models[1].ContextLength = 2
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "models[1].context_length=2")
		assert.Contains(t, err.Error(), `"summary"`)
		assert.Contains(t, err.Error(), "summary")
		assert.Contains(t, err.Error(), "allowed range")
	})
}

func TestCompactionAutomaticReserveCorrection(t *testing.T) {
	input := sessioncompact.LimitInput{
		Backend:           "small",
		ContextTokens:     32768,
		TargetRatio:       0.50,
		TriggerRatio:      0.75,
		GenerationReserve: 0,
		MaxTokensHint:     20480,
	}
	limits, err := sessioncompact.ComputeLimits(input, nil)
	require.NoError(t, err)
	assert.Equal(t, 8192, limits.ReserveTokens)
	assert.Equal(t, 24576, limits.EffectiveTriggerTokens)

	cfg := compactionBaseConfig([]ModelConfig{{
		Name:          "small",
		Purpose:       models.ModelPurposeAgent,
		ContextLength: 32768,
		MaxTokens:     20480,
	}})
	obs := captureConfigLogs(t)
	require.NoError(t, cfg.validate())

	entries := obs.FilterMessage("automatic generation reserve corrected").All()
	require.Len(t, entries, 1)
	fields := entries[0].ContextMap()
	assert.Equal(t, "small", fields["backend"])
	assert.Equal(t, int64(32768), fields["capacity"])
	assert.Equal(t, int64(16384), fields["target"])
	assert.Equal(t, int64(20480), fields["original_reserve"])
	assert.Equal(t, int64(8192), fields["corrected_reserve"])
	reason, ok := fields["reason"].(string)
	require.True(t, ok)
	assert.NotEmpty(t, reason)

	t.Run("same explicit reserve violates target and fails validation", func(t *testing.T) {
		explicit := compactionBaseConfig([]ModelConfig{{
			Name:          "small",
			Purpose:       models.ModelPurposeAgent,
			ContextLength: 32768,
			MaxTokens:     20480,
		}})
		explicit.Orchestrator.Compaction.GenerationReserve = 20480
		err := explicit.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "models[0].context_length=32768")
		assert.Contains(t, err.Error(), `"small"`)
		assert.Contains(t, err.Error(), "orchestrator.compaction.generation_reserve=20480")
		assert.Contains(t, err.Error(), "16383")
		assert.Contains(t, err.Error(), "allowed range")
	})

	t.Run("valid explicit reserve passes", func(t *testing.T) {
		explicit := compactionBaseConfig([]ModelConfig{{
			Name:          "small",
			Purpose:       models.ModelPurposeAgent,
			ContextLength: 32768,
			MaxTokens:     20480,
		}})
		explicit.Orchestrator.Compaction.GenerationReserve = 4096
		require.NoError(t, explicit.validate())
	})
}

func TestCompactionRejectsTinyWindows(t *testing.T) {
	cfg := compactionBaseConfig([]ModelConfig{{
		Name:          "tiny",
		Purpose:       models.ModelPurposeAgent,
		ContextLength: 2,
	}})
	err := cfg.validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "models[0].context_length=2")
	assert.Contains(t, err.Error(), `"tiny"`)
	assert.Contains(t, err.Error(), "allowed range")

	cfg = compactionBaseConfig([]ModelConfig{{
		Name:          "negative-context",
		Purpose:       models.ModelPurposeAgent,
		ContextLength: -1,
	}})
	err = cfg.validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "models[0].context_length")
	assert.Contains(t, err.Error(), "got -1")
}

func TestConfigTemplatePassesStartupValidation(t *testing.T) {
	prev := GetConfig()
	t.Cleanup(func() { SetConfig(prev) })
	templatePath, err := filepath.Abs(filepath.Join("..", "..", "config-template.yaml"))
	require.NoError(t, err)

	cmd := &cobra.Command{}
	SetFlags(cmd)
	require.NoError(t, cmd.PersistentFlags().Set("config", templatePath))
	cfg, err := InitConfig(cmd)
	require.NoError(t, err)
	require.NotNil(t, cfg)
	require.NotEmpty(t, cfg.Models)
	assert.Greater(t, cfg.Models[0].ContextLength, 0,
		"template must provide an explicit context_length on its automatic default source")
	assert.Equal(t, DefaultOrchestratorConfig().Compaction, cfg.Orchestrator.Compaction)
}
