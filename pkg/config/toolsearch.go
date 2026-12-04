package config

import (
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	// toolSearchDefaultLimit is the default and fallback value for
	// tool_search.search_limit.
	toolSearchDefaultLimit = 5

	// toolSearchMinLimit and toolSearchMaxLimit bound the accepted
	// search_limit range. Configured values outside it fall back to the
	// default with a warning.
	toolSearchMinLimit = 1
	toolSearchMaxLimit = 10

	// toolSearchDefaultSchemaBudgetBytes is the default and fallback value
	// for tool_search.schema_budget_bytes.
	toolSearchDefaultSchemaBudgetBytes = 8192

	// toolSearchDefaultResultBudgetBytes is the default and fallback value
	// for tool_search.search_result_budget_bytes.
	toolSearchDefaultResultBudgetBytes = 32768
)

// ToolSearchConfig holds configuration for deferred-tool discovery.
type ToolSearchConfig struct {
	// Enabled turns the tool_search feature on. Explicit opt-in: false
	// means the feature is absent for every consumer.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`

	// AlwaysEager lists exact registered tool names that stay native even
	// when size-eligible for deferral. Precedence is resolved at
	// finalization, not here.
	AlwaysEager []string `yaml:"always_eager" mapstructure:"always_eager"`

	// ExtraDeferred lists exact registered tool names to defer even though
	// they would stay native by default. Precedence is resolved at
	// finalization, not here.
	ExtraDeferred []string `yaml:"extra_deferred" mapstructure:"extra_deferred"`

	// SearchLimit is the default number of search results. Valid range is
	// 1-10; out-of-range values fall back to the default with a warning.
	SearchLimit int `yaml:"search_limit" mapstructure:"search_limit"`

	// SchemaBudgetBytes caps the per-entry schema disclosure. Must be
	// positive; other values fall back to the default with a warning.
	SchemaBudgetBytes int `yaml:"schema_budget_bytes" mapstructure:"schema_budget_bytes"`

	// SearchResultBudgetBytes caps the serialized search response. Only
	// positivity is validated here; the comparison against the derived
	// envelope reserve happens at finalization time.
	SearchResultBudgetBytes int `yaml:"search_result_budget_bytes" mapstructure:"search_result_budget_bytes"`
}

// DefaultToolSearchConfig returns the default tool_search configuration.
func DefaultToolSearchConfig() ToolSearchConfig {
	return ToolSearchConfig{
		Enabled:                 false,
		AlwaysEager:             []string{},
		ExtraDeferred:           []string{},
		SearchLimit:             toolSearchDefaultLimit,
		SchemaBudgetBytes:       toolSearchDefaultSchemaBudgetBytes,
		SearchResultBudgetBytes: toolSearchDefaultResultBudgetBytes,
	}
}

// GetToolSearchConfig returns the tool_search configuration from the main
// config. Read it at use time, never at package initialization.
func (c *Config) GetToolSearchConfig() *ToolSearchConfig {
	return &c.ToolSearch
}

// GetSearchLimit validates the configured limit: zero (Viper's value for an
// absent key) selects the default silently, values outside 1-10 warn once
// and fall back to the default.
func (t *ToolSearchConfig) GetSearchLimit() int {
	if t.SearchLimit == 0 {
		return toolSearchDefaultLimit
	}
	if t.SearchLimit < toolSearchMinLimit || t.SearchLimit > toolSearchMaxLimit {
		logging.GetLogger().
			WithString("component", "config").
			WithInt("configured", t.SearchLimit).
			WithInt("min", toolSearchMinLimit).
			WithInt("max", toolSearchMaxLimit).
			WithInt("fallback", toolSearchDefaultLimit).
			Warn("tool_search.search_limit is outside the 1-10 range; falling back to the default")
		return toolSearchDefaultLimit
	}
	return t.SearchLimit
}

// GetSchemaBudgetBytes validates positivity; zero (an absent key) selects
// the default silently, nonpositive values warn and fall back to the
// default.
func (t *ToolSearchConfig) GetSchemaBudgetBytes() int {
	if t.SchemaBudgetBytes == 0 {
		return toolSearchDefaultSchemaBudgetBytes
	}
	if t.SchemaBudgetBytes < 0 {
		logging.GetLogger().
			WithString("component", "config").
			WithInt("configured", t.SchemaBudgetBytes).
			WithInt("fallback", toolSearchDefaultSchemaBudgetBytes).
			Warn("tool_search.schema_budget_bytes is not positive; falling back to the default")
		return toolSearchDefaultSchemaBudgetBytes
	}
	return t.SchemaBudgetBytes
}

// GetSearchResultBudgetBytes validates positivity only; zero (an absent
// key) selects the default silently, nonpositive values warn and fall back
// to the default. The comparison against the derived envelope reserve R
// happens at finalization time.
func (t *ToolSearchConfig) GetSearchResultBudgetBytes() int {
	if t.SearchResultBudgetBytes == 0 {
		return toolSearchDefaultResultBudgetBytes
	}
	if t.SearchResultBudgetBytes < 0 {
		logging.GetLogger().
			WithString("component", "config").
			WithInt("configured", t.SearchResultBudgetBytes).
			WithInt("fallback", toolSearchDefaultResultBudgetBytes).
			Warn("tool_search.search_result_budget_bytes is not positive; falling back to the default")
		return toolSearchDefaultResultBudgetBytes
	}
	return t.SearchResultBudgetBytes
}
