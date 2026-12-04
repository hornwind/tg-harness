package config

import (
	"strings"
	"testing"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

const (
	toolSearchLimitWarnMsg  = "tool_search.search_limit is outside the 1-10 range; falling back to the default"
	toolSearchSchemaWarnMsg = "tool_search.schema_budget_bytes is not positive; falling back to the default"
	toolSearchResultWarnMsg = "tool_search.search_result_budget_bytes is not positive; falling back to the default"
)

// warnCount returns how many warn-level entries carry the exact message.
func warnCount(obs *observer.ObservedLogs, msg string) int {
	n := 0
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if e.Message == msg {
			n++
		}
	}
	return n
}

// TestToolSearchConfigDefaults pins the six defaults.
func TestToolSearchConfigDefaults(t *testing.T) {
	cfg := DefaultToolSearchConfig()
	assert.False(t, cfg.Enabled)
	assert.Empty(t, cfg.AlwaysEager)
	assert.Empty(t, cfg.ExtraDeferred)
	assert.Equal(t, 5, cfg.SearchLimit)
	assert.Equal(t, 8192, cfg.SchemaBudgetBytes)
	assert.Equal(t, 32768, cfg.SearchResultBudgetBytes)

	acc := defaultConfig.GetToolSearchConfig()
	assert.Equal(t, defaultConfig.ToolSearch, *acc)
}

// TestToolSearchConfigSearchLimitInvalidFallsBack: zero (absent key) stays
// silent, out-of-range values warn exactly once and return 5.
func TestToolSearchConfigSearchLimitInvalidFallsBack(t *testing.T) {
	tests := []struct {
		name       string
		configured int
		wantWarn   bool
	}{
		{name: "zero is an absent key and stays silent", configured: 0, wantWarn: false},
		{name: "negative falls back", configured: -3, wantWarn: true},
		{name: "above max falls back", configured: 11, wantWarn: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			obs := captureConfigLogs(t)
			cfg := &ToolSearchConfig{SearchLimit: tc.configured}

			assert.Equal(t, 5, cfg.GetSearchLimit())

			want := 0
			if tc.wantWarn {
				want = 1
			}
			assert.Equal(t, want, warnCount(obs, toolSearchLimitWarnMsg))
		})
	}
}

// TestToolSearchConfigBudgetsInvalidFallBack: zero stays silent, negative
// values warn exactly once per budget and return the defaults.
func TestToolSearchConfigBudgetsInvalidFallBack(t *testing.T) {
	tests := []struct {
		name       string
		configured int
		wantWarn   bool
	}{
		{name: "zero is an absent key and stays silent", configured: 0, wantWarn: false},
		{name: "negative falls back", configured: -1, wantWarn: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			obs := captureConfigLogs(t)
			cfg := &ToolSearchConfig{
				SchemaBudgetBytes:       tc.configured,
				SearchResultBudgetBytes: tc.configured,
			}

			assert.Equal(t, 8192, cfg.GetSchemaBudgetBytes())
			assert.Equal(t, 32768, cfg.GetSearchResultBudgetBytes())

			want := 0
			if tc.wantWarn {
				want = 1
			}
			assert.Equal(t, want, warnCount(obs, toolSearchSchemaWarnMsg))
			assert.Equal(t, want, warnCount(obs, toolSearchResultWarnMsg))
		})
	}
}

// TestToolSearchConfigValidBoundariesPreserved: limit 1 and 10 and both
// budgets at 1 are honored verbatim, with no warnings.
func TestToolSearchConfigValidBoundariesPreserved(t *testing.T) {
	obs := captureConfigLogs(t)
	cfg := &ToolSearchConfig{
		SearchLimit:             1,
		SchemaBudgetBytes:       1,
		SearchResultBudgetBytes: 1,
	}
	assert.Equal(t, 1, cfg.GetSearchLimit())
	assert.Equal(t, 1, cfg.GetSchemaBudgetBytes())
	assert.Equal(t, 1, cfg.GetSearchResultBudgetBytes())

	cfg.SearchLimit = 10
	assert.Equal(t, 10, cfg.GetSearchLimit())

	assert.Empty(t, obs.FilterLevelExact(zapcore.WarnLevel).All())
}

// TestToolSearchConfigMapstructureBinding: a config map carrying all six
// keys populates every field through the Viper path (setDefaults +
// Unmarshal), and with no file the six SetDefault defaults flow through.
func TestToolSearchConfigMapstructureBinding(t *testing.T) {
	t.Run("all six keys bind", func(t *testing.T) {
		yamlContent := `
tool_search:
  enabled: true
  always_eager: [get_current_time, web_search]
  extra_deferred: [calculator]
  search_limit: 7
  schema_budget_bytes: 4096
  search_result_budget_bytes: 16384
`
		v := viper.New()
		setDefaults(v)
		v.SetConfigType("yaml")
		require.NoError(t, v.ReadConfig(strings.NewReader(yamlContent)))

		cfg := &Config{}
		require.NoError(t, v.Unmarshal(cfg))

		got := cfg.GetToolSearchConfig()
		assert.True(t, got.Enabled)
		assert.Equal(t, []string{"get_current_time", "web_search"}, got.AlwaysEager)
		assert.Equal(t, []string{"calculator"}, got.ExtraDeferred)
		assert.Equal(t, 7, got.SearchLimit)
		assert.Equal(t, 4096, got.SchemaBudgetBytes)
		assert.Equal(t, 16384, got.SearchResultBudgetBytes)
	})

	t.Run("defaults apply through setDefaults", func(t *testing.T) {
		v := viper.New()
		setDefaults(v)

		cfg := &Config{}
		require.NoError(t, v.Unmarshal(cfg))

		assert.Equal(t, DefaultToolSearchConfig(), cfg.ToolSearch)
	})
}
