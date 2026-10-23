package aletheia

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// materializeOpts applies an option set to a fresh holder so opaque
// CallOption functions become comparable fields.
func materializeOpts(opts []llms.CallOption) *llms.CallOptions {
	holder := &llms.CallOptions{}
	for _, opt := range opts {
		opt(holder)
	}
	return holder
}

// countModeOpts applies each option to a fresh holder in isolation and
// counts how many materialize the given mode. Only a WithThinkingMode
// option does; budget and return-thinking options seed the provider-default
// mode instead, and tools options carry no thinking config at all.
func countModeOpts(opts []llms.CallOption, mode llms.ThinkingMode) int {
	count := 0
	for _, opt := range opts {
		holder := &llms.CallOptions{}
		opt(holder)
		if cfg := llms.GetThinkingConfig(holder); cfg != nil && cfg.Mode == mode {
			count++
		}
	}
	return count
}

// helperOptsTools is the fixed tool fixture shared by the three helper pins.
func helperOptsTools() []llms.Tool {
	return []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_file"}}}
}

// TestBuildGeneratorOpts_CarriesBackendMode pins the generator option
// helper: exactly one mode option equal to the backend's mode, with the
// sibling budget and return-thinking options intact.
func TestBuildGeneratorOpts_CarriesBackendMode(t *testing.T) {
	mode := llms.ThinkingModeLow

	opts := buildGeneratorOpts(mode, helperOptsTools())

	assert.Equal(t, 1, countModeOpts(opts, mode))
	cfg := llms.GetThinkingConfig(materializeOpts(opts))
	require.NotNil(t, cfg)
	assert.Equal(t, mode, cfg.Mode)
	assert.Equal(t, 16384, cfg.BudgetTokens)
	assert.True(t, cfg.ReturnThinking)
}

// TestBuildVerifierOpts_CarriesBackendMode pins the verifier option helper
// the same way.
func TestBuildVerifierOpts_CarriesBackendMode(t *testing.T) {
	mode := llms.ThinkingModeLow

	opts := buildVerifierOpts(mode, helperOptsTools())

	assert.Equal(t, 1, countModeOpts(opts, mode))
	cfg := llms.GetThinkingConfig(materializeOpts(opts))
	require.NotNil(t, cfg)
	assert.Equal(t, mode, cfg.Mode)
	assert.Equal(t, 16384, cfg.BudgetTokens)
	assert.True(t, cfg.ReturnThinking)
}

// TestBuildReviserOpts_CarriesBackendMode pins the reviser option helper
// the same way.
func TestBuildReviserOpts_CarriesBackendMode(t *testing.T) {
	mode := llms.ThinkingModeLow

	opts := buildReviserOpts(mode, helperOptsTools())

	assert.Equal(t, 1, countModeOpts(opts, mode))
	cfg := llms.GetThinkingConfig(materializeOpts(opts))
	require.NotNil(t, cfg)
	assert.Equal(t, mode, cfg.Mode)
	assert.Equal(t, 16384, cfg.BudgetTokens)
	assert.True(t, cfg.ReturnThinking)
}
