package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// TestDefaultMetricsConfig verifies the default values: disabled, bound to
// all interfaces on port 2112, serving at /metrics.
func TestDefaultMetricsConfig(t *testing.T) {
	got := DefaultMetricsConfig()
	assert.Equal(t, MetricsConfig{
		Enabled: false,
		Addr:    "0.0.0.0:2112",
		Path:    "/metrics",
	}, got)
}

// TestUnmarshal_MetricsSection verifies that an explicit metrics section
// unmarshals into Config.Metrics with all three fields flowing through.
func TestUnmarshal_MetricsSection(t *testing.T) {
	yamlContent := `
metrics:
  enabled: true
  addr: "127.0.0.1:9090"
  path: "/custom-metrics"
`
	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	assert.True(t, cfg.Metrics.Enabled, "metrics.enabled must unmarshal into Config.Metrics.Enabled")
	assert.Equal(t, "127.0.0.1:9090", cfg.Metrics.Addr, "metrics.addr must unmarshal into Config.Metrics.Addr")
	assert.Equal(t, "/custom-metrics", cfg.Metrics.Path, "metrics.path must unmarshal into Config.Metrics.Path")
}

// TestUnmarshal_MetricsPartial verifies that partial YAML sets only the
// provided fields, leaving the rest at their zero values. Defaults are
// applied by the Viper layer (SetDefault), not by raw YAML unmarshal.
func TestUnmarshal_MetricsPartial(t *testing.T) {
	yamlContent := `
metrics:
  enabled: true
`
	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	assert.True(t, cfg.Metrics.Enabled, "provided field must be set")
	assert.Empty(t, cfg.Metrics.Addr, "unset fields remain zero-valued")
	assert.Empty(t, cfg.Metrics.Path, "unset fields remain zero-valued")
}

// TestUnmarshal_WithoutMetricsSection verifies that a missing metrics
// section leaves Config.Metrics at its zero value. Defaults are injected by
// the Viper layer in the full Load path, not by YAML unmarshal itself.
func TestUnmarshal_WithoutMetricsSection(t *testing.T) {
	yamlContent := `
tg_token: "test-token"
`
	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	assert.False(t, cfg.Metrics.Enabled, "missing section yields zero-value false")
	assert.Empty(t, cfg.Metrics.Addr, "missing section yields empty addr")
	assert.Empty(t, cfg.Metrics.Path, "missing section yields empty path")
}
