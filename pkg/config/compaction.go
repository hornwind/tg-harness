package config

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/spf13/viper"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

const compactionRatioRange = "0 < target_ratio < trigger_ratio < 1"

// warnLegacyCompactionKeys reports obsolete compaction keys that were present
// in loaded configuration or environment inputs. Each distinct key warns once
// per load without logging its value.
func warnLegacyCompactionKeys(v *viper.Viper) {
	if v == nil {
		return
	}
	logger := logging.GetLogger()
	if logger == nil {
		return
	}
	guidance := []struct {
		key     string
		message string
	}{
		{
			key:     legacyCompactionCompactRatioKey,
			message: "orchestrator.compaction.compact_ratio is no longer supported and was ignored; set orchestrator.compaction.target_ratio to the fraction of the context window to keep after compaction (for example 0.50); old message-count fractions do not translate directly",
		},
		{
			key:     legacyCompactionCharFallbackCeilingKey,
			message: "orchestrator.compaction.char_fallback_ceiling is no longer supported and was ignored; configure models[].context_length accurately because compaction estimates context size from it instead of character counts",
		},
	}
	for _, entry := range guidance {
		if v.InConfig(entry.key) || v.IsSet(entry.key) {
			logger.WithString("key", entry.key).Warn(entry.message)
		}
	}
}

// validateRawGenerationReserve rejects non-integral or unparseable values
// before Viper's weak decoding can coerce them. Integral and negative values
// continue through normal typed decoding so validation can report them with
// the same key and range guidance.
func validateRawGenerationReserve(v *viper.Viper) error {
	if v == nil {
		return nil
	}
	const key = "orchestrator.compaction.generation_reserve"
	raw := v.Get(key)
	if raw == nil {
		return nil
	}
	if isIntegralTokenValue(raw) {
		return nil
	}
	return fmt.Errorf(
		"%s must be a nonnegative integer token count, got %v; allowed range: 0 (automatic) or a positive integer token reserve",
		key, raw,
	)
}

func isIntegralTokenValue(raw any) bool {
	switch value := raw.(type) {
	case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
		return true
	case float32:
		return isIntegralFloat(float64(value))
	case float64:
		return isIntegralFloat(value)
	case string:
		trimmed := strings.TrimSpace(value)
		if trimmed == "" {
			return false
		}
		if _, err := strconv.ParseInt(trimmed, 10, 64); err == nil {
			return true
		}
		parsed, err := strconv.ParseFloat(trimmed, 64)
		return err == nil && isIntegralFloat(parsed)
	default:
		return false
	}
}

func isIntegralFloat(value float64) bool {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return false
	}
	if math.Trunc(value) != value {
		return false
	}
	return value >= math.MinInt64 && value <= math.MaxInt64
}

// validateCompaction checks adaptive compaction policy and the capacity of
// every configured model eligible for an active orchestrator or summary role.
func (c *Config) validateCompaction() error {
	policy := c.Orchestrator.Compaction
	if policy == (CompactionConfig{}) {
		// A programmatically constructed config that never set the block has
		// no policy to validate; loaded configs always carry defaults here.
		return nil
	}
	if err := validateCompactionRatios(policy.TargetRatio, policy.TriggerRatio); err != nil {
		return err
	}
	if policy.GenerationReserve < 0 {
		return fmt.Errorf(
			"orchestrator.compaction.generation_reserve must be nonnegative, got %d; allowed range: 0 (automatic) or a positive integer token reserve",
			policy.GenerationReserve,
		)
	}
	if !policy.Enabled && !policy.LeafEnabled {
		return nil
	}

	rolesByModel := compactionEligibleRoles(c.Models)
	for i := range c.Models {
		roles := rolesByModel[i]
		if len(roles) == 0 {
			continue
		}
		if err := validateCompactionModelCapacity(i, c.Models[i], roles, policy); err != nil {
			return err
		}
	}
	return nil
}

func validateCompactionRatios(target, trigger float64) error {
	if math.IsNaN(target) || math.IsInf(target, 0) {
		return fmt.Errorf(
			"orchestrator.compaction.target_ratio must be finite, got %v; allowed range: %s",
			target, compactionRatioRange,
		)
	}
	if target <= 0 || target >= 1 {
		return fmt.Errorf(
			"orchestrator.compaction.target_ratio must be greater than 0 and less than 1, got %v; allowed range: %s",
			target, compactionRatioRange,
		)
	}
	if math.IsNaN(trigger) || math.IsInf(trigger, 0) {
		return fmt.Errorf(
			"orchestrator.compaction.trigger_ratio must be finite, got %v; allowed range: %s",
			trigger, compactionRatioRange,
		)
	}
	if trigger <= 0 || trigger >= 1 {
		return fmt.Errorf(
			"orchestrator.compaction.trigger_ratio must be greater than 0 and less than 1, got %v; allowed range: %s",
			trigger, compactionRatioRange,
		)
	}
	if target >= trigger {
		return fmt.Errorf(
			"orchestrator.compaction.target_ratio must be less than orchestrator.compaction.trigger_ratio: got target_ratio=%v trigger_ratio=%v; allowed range: %s",
			target, trigger, compactionRatioRange,
		)
	}
	return nil
}

func compactionEligibleRoles(configured []ModelConfig) map[int][]string {
	roles := make(map[int][]string)
	addRole := func(index int, role string) {
		for _, existing := range roles[index] {
			if existing == role {
				return
			}
		}
		roles[index] = append(roles[index], role)
	}
	defaultIndex := -1
	defaultRole := "default"
	for i := range configured {
		if configured[i].Name == "default" {
			defaultIndex = i
			defaultRole = "default"
			break
		}
	}
	if defaultIndex < 0 && len(configured) > 0 {
		defaultIndex = 0
		defaultRole = "default (automatic first-model alias)"
	}
	for i := range configured {
		if configured[i].Purpose == models.ModelPurposeAgent {
			addRole(i, "agent")
		}
		if configured[i].Purpose == models.ModelPurposeSummarization {
			addRole(i, "summarization")
		}
		if i == defaultIndex {
			addRole(i, defaultRole)
		}
	}
	return roles
}

func validateCompactionModelCapacity(index int, model ModelConfig, roles []string, policy CompactionConfig) error {
	backendName := model.Name
	if backendName == "" {
		backendName = fmt.Sprintf("models[%d]", index)
	}
	roleText := strings.Join(roles, ", ")
	if model.ContextLength <= 0 {
		return fmt.Errorf(
			"models[%d].context_length must be positive for backend %q (%s), got %d; allowed range: > 0 tokens",
			index, backendName, roleText, model.ContextLength,
		)
	}
	hint := 0
	if model.MaxTokens > 0 {
		hint = model.MaxTokens
	}
	_, err := sessioncompact.ComputeLimits(sessioncompact.LimitInput{
		Backend:           backendName,
		ContextTokens:     model.ContextLength,
		TargetRatio:       policy.TargetRatio,
		TriggerRatio:      policy.TriggerRatio,
		GenerationReserve: policy.GenerationReserve,
		MaxTokensHint:     hint,
	}, logging.GetLogger())
	if err != nil {
		return fmt.Errorf(
			"models[%d].context_length=%d for backend %q (%s) with orchestrator.compaction.generation_reserve=%d cannot be used: %w; allowed range: context tokens that satisfy 0 < target < effective trigger < context with at least one reserved and working token",
			index, model.ContextLength, backendName, roleText, policy.GenerationReserve, err,
		)
	}
	return nil
}
