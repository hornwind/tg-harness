package config

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// minimalValidConfig returns a Config that passes all validate() checks
// without any models populated. Models can be added by the caller so the
// capabilities validation loop is the only behavior under test.
func minimalValidConfig() *Config {
	return &Config{
		TgToken:  "token",
		Aletheia: DefaultAletheiaConfig(),
		ChatWiki: DefaultChatWikiConfig(),
		Worker:   DefaultWorkerConfig(),
	}
}

// loadConfigFromYAML drives the production viper+mapstructure decode path so
// weak-typing coercion is exercised, not yaml.v3 directly.
func loadConfigFromYAML(t *testing.T, yamlStr string) *Config {
	t.Helper()
	v := viper.New()
	v.SetConfigType("yaml")
	require.NoError(t, v.ReadConfig(strings.NewReader(yamlStr)))
	// Defaults first, like the production loader: file values still win.
	setDefaults(v)
	cfg := &Config{}
	require.NoError(t, loadFromViper(v, cfg))
	return cfg
}

func TestValidate_Capabilities_KnownValues_Pass(t *testing.T) {
	c := minimalValidConfig()
	c.Models = []ModelConfig{{
		Name: "m1",
		Capabilities: []models.Capability{
			models.CapabilityText,
			models.CapabilityImageUnderstanding,
			models.CapabilityVideoUnderstanding,
			models.CapabilityAudioUnderstanding,
		},
	}}
	assert.NoError(t, c.validate())
}

func TestValidate_Capabilities_UnknownValue_FailsNamingModel(t *testing.T) {
	c := minimalValidConfig()
	c.Models = []ModelConfig{{
		Name:         "m1",
		Capabilities: []models.Capability{models.CapabilityText, "textt"},
	}}
	err := c.validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "m1")
	assert.Contains(t, err.Error(), "textt")
}

func TestValidate_Capabilities_UnnamedModel_FailsNamingPosition(t *testing.T) {
	c := minimalValidConfig()
	c.Models = []ModelConfig{{
		Capabilities: []models.Capability{"bogus"},
	}}
	err := c.validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "position 0")
	assert.Contains(t, err.Error(), "bogus")
}

func TestValidate_Capabilities_Empty_Passes(t *testing.T) {
	c := minimalValidConfig()
	c.Models = []ModelConfig{{Name: "m1"}}
	assert.NoError(t, c.validate())
}

func TestValidate_Capabilities_Duplicates_Pass(t *testing.T) {
	c := minimalValidConfig()
	c.Models = []ModelConfig{{
		Name: "m1",
		Capabilities: []models.Capability{
			models.CapabilityText,
			models.CapabilityText,
			models.CapabilityImageUnderstanding,
		},
	}}
	// Deduplication is a registry concern; config must not reject duplicates.
	assert.NoError(t, c.validate())
}

// TestCapabilityRule_AcceptsExactlyConstantValues drives the validator
// instance directly to prove the custom "capability" rule accepts exactly
// the four models.Capability constants and rejects everything else,
// including case and whitespace variants.
func TestCapabilityRule_AcceptsExactlyConstantValues(t *testing.T) {
	v := getModelValidator()
	good := []models.Capability{
		models.CapabilityText,
		models.CapabilityImageUnderstanding,
		models.CapabilityVideoUnderstanding,
		models.CapabilityAudioUnderstanding,
	}
	for _, cap := range good {
		m := ModelConfig{Name: "x", Capabilities: []models.Capability{cap}}
		assert.NoError(t, v.Struct(m), "expected %q to be accepted", cap)
	}
	bad := []string{"", "Text", " text", "text-understanding", "42", "IMAGE-UNDERSTANDING"}
	for _, cap := range bad {
		m := ModelConfig{Name: "x", Capabilities: []models.Capability{models.Capability(cap)}}
		assert.Error(t, v.Struct(m), "expected %q to be rejected", cap)
	}
}

func TestCapabilities_YAMLScalar_CoercesToOneElementList(t *testing.T) {
	const yamlStr = `
tg_token: "t"
models:
  - name: m1
    capabilities: text
`
	// If this load errors, viper does not coerce a scalar into a slice; that
	// is a finding to report, not a test bug to paper over.
	c := loadConfigFromYAML(t, yamlStr)
	require.Len(t, c.Models, 1)
	require.Len(t, c.Models[0].Capabilities, 1)
	assert.Equal(t, models.CapabilityText, c.Models[0].Capabilities[0])
	// ChatWiki defaults are set so validate() reaches the capabilities loop
	// instead of failing on unrelated zero-value checks.
	c.ChatWiki = DefaultChatWikiConfig()
	assert.NoError(t, c.validate())
}

func TestCapabilities_YAMLNonStringScalar_RejectedAsUnknown(t *testing.T) {
	const yamlStr = `
tg_token: "t"
models:
  - name: m1
    capabilities: 42
`
	// Same framing: if the load errors instead of coercing 42 to "42", that
	// is a finding, not a test failure to hide.
	c := loadConfigFromYAML(t, yamlStr)
	c.ChatWiki = DefaultChatWikiConfig()
	err := c.validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "42")
}
