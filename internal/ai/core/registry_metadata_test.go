package core

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
)

func orderedNames(registry *BackendRegistry) []string {
	backends := registry.OrderedBackends()
	names := make([]string, 0, len(backends))
	for _, backend := range backends {
		names = append(names, backend.GetName())
	}
	return names
}

func TestBackendRegistrationMetadata(t *testing.T) {
	registry := &BackendRegistry{backends: make(map[string]*Backend)}
	cfg := config.ModelConfig{
		Name:           "shared-model",
		URL:            "http://127.0.0.1:1/v1",
		APIKey:         "secret",
		Model:          "same-model",
		MaxTokens:      1024,
		RequestTimeout: "250ms",
	}

	require.NoError(t, registry.RegisterBackend("first", cfg, true, models.ModelPurposeSummarization, newOfflineLLM(t)))
	secondCfg := cfg
	secondCfg.RequestTimeout = "2s"
	require.NoError(t, registry.RegisterBackend("second", secondCfg, true, models.ModelPurposeDefault, newOfflineLLM(t)))

	assert.Equal(t, []string{"first", "second"}, orderedNames(registry))

	first, err := registry.GetBackend("first")
	require.NoError(t, err)
	second, err := registry.GetBackend("second")
	require.NoError(t, err)

	assert.Equal(t, "first", first.ConfigurationOrigin())
	assert.Equal(t, "second", second.ConfigurationOrigin())
	assert.NotEqual(t, first.ConfigurationOrigin(), second.ConfigurationOrigin(),
		"distinct explicit registrations keep distinct origins even with identical endpoint, model and credentials")
	assert.False(t, first.IsAutomaticAlias())
	assert.False(t, second.IsAutomaticAlias())
	assert.Equal(t, 250*time.Millisecond, first.GetRequestTimeout())
	assert.Equal(t, 2*time.Second, second.GetRequestTimeout())
	assert.Equal(t, 1024, first.GetMaxTokens())
	assert.Equal(t, 1024, second.GetMaxTokens())

	invalidTimeout := cfg
	invalidTimeout.RequestTimeout = "not-a-duration"
	invalidTimeout.MaxTokens = 0
	overwriteLlm := newOfflineLLM(t)
	require.NoError(t, registry.RegisterBackend("first", invalidTimeout, true, models.ModelPurposeSummarization, overwriteLlm))
	assert.Equal(t, []string{"first", "second"}, orderedNames(registry),
		"overwriting an existing registration must keep its position")
	replaced, err := registry.GetBackend("first")
	require.NoError(t, err)
	assert.Same(t, overwriteLlm, replaced.GetLLM())
	assert.Equal(t, defaultRequestTimeout, replaced.GetRequestTimeout())
	assert.Equal(t, 0, replaced.GetMaxTokens(), "zero max_tokens stays unset")
	assert.Equal(t, "first", replaced.ConfigurationOrigin())

	require.NoError(t, registry.RemoveBackend("first"))
	assert.Equal(t, []string{"second"}, orderedNames(registry))
}

func TestZeroValueRegistryCanRegisterAndOrder(t *testing.T) {
	var registry BackendRegistry
	cfg := config.ModelConfig{Name: "only", ContextLength: 1000, MaxTokens: 512}
	require.NoError(t, registry.RegisterBackend("only", cfg, true, models.ModelPurposeSummarization, nil))

	assert.Equal(t, []string{"only"}, orderedNames(&registry))
	backend, err := registry.GetBackend("only")
	require.NoError(t, err)
	assert.Equal(t, "only", backend.ConfigurationOrigin())
	assert.Equal(t, defaultRequestTimeout, backend.GetRequestTimeout())
	assert.Equal(t, 512, backend.GetMaxTokens())
}

func TestFillRegistryAutomaticDefaultProvenanceAndOrder(t *testing.T) {
	prev := globalRegistry
	globalRegistry = &BackendRegistry{backends: make(map[string]*Backend)}
	t.Cleanup(func() { globalRegistry = prev })

	cfg := &config.Config{
		Models: []config.ModelConfig{
			{
				Name:           "first",
				URL:            "http://127.0.0.1:1/v1",
				APIKey:         "first-key",
				Model:          "first-model",
				Purpose:        models.ModelPurposeChat,
				MaxTokens:      2048,
				RequestTimeout: "3s",
			},
			{
				Name:           "second",
				URL:            "http://127.0.0.1:1/v1",
				APIKey:         "second-key",
				Model:          "second-model",
				Purpose:        models.ModelPurposeSummarization,
				RequestTimeout: "4s",
			},
		},
	}

	require.NoError(t, FillRegistry(cfg))
	assert.Equal(t, []string{"first", "second", "default"}, orderedNames(GetBackendRegistry()))

	first, err := GetBackendRegistry().GetBackend("first")
	require.NoError(t, err)
	second, err := GetBackendRegistry().GetBackend("second")
	require.NoError(t, err)
	alias, err := GetBackendRegistry().GetBackend("default")
	require.NoError(t, err)

	assert.Equal(t, "first", first.ConfigurationOrigin())
	assert.Equal(t, "second", second.ConfigurationOrigin())
	assert.False(t, first.IsAutomaticAlias())
	assert.False(t, second.IsAutomaticAlias())

	assert.Equal(t, 2048, first.GetMaxTokens())
	assert.Equal(t, 2048, alias.GetMaxTokens(), "the automatic default alias mirrors its source planning hint")
	assert.True(t, alias.IsAutomaticAlias())
	assert.Equal(t, first.ConfigurationOrigin(), alias.ConfigurationOrigin(),
		"the automatic default alias shares its source configuration origin")
	assert.Equal(t, 3*time.Second, alias.GetRequestTimeout())
	assert.NotSame(t, first.GetLLM(), alias.GetLLM(),
		"the automatic default alias uses its own client")
	assert.Equal(t, models.ModelPurposeDefault, alias.GetPurpose())

	agentBackend, err := GetBackendRegistry().ResolveAgentBackend(AgentBackendOptions{})
	require.NoError(t, err)
	assert.Same(t, alias, agentBackend)

	byPurpose, err := GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeSummarization)
	require.NoError(t, err)
	assert.Same(t, second, byPurpose)
}

func TestFillRegistryExplicitDefaultRemainsDistinct(t *testing.T) {
	prev := globalRegistry
	globalRegistry = &BackendRegistry{backends: make(map[string]*Backend)}
	t.Cleanup(func() { globalRegistry = prev })

	shadow := config.ModelConfig{
		URL:     "http://127.0.0.1:1/v1",
		APIKey:  "shared-key",
		Model:   "shared-model",
		Purpose: models.ModelPurposeDefault,
	}
	cfg := &config.Config{
		Models: []config.ModelConfig{
			func() config.ModelConfig {
				m := shadow
				m.Name = "first"
				m.Purpose = models.ModelPurposeChat
				return m
			}(),
			func() config.ModelConfig {
				m := shadow
				m.Name = "default"
				return m
			}(),
		},
	}

	require.NoError(t, FillRegistry(cfg))
	assert.Equal(t, []string{"first", "default"}, orderedNames(GetBackendRegistry()))

	first, err := GetBackendRegistry().GetBackend("first")
	require.NoError(t, err)
	explicitDefault, err := GetBackendRegistry().GetBackend("default")
	require.NoError(t, err)

	assert.False(t, explicitDefault.IsAutomaticAlias())
	assert.Equal(t, "default", explicitDefault.ConfigurationOrigin())
	assert.NotEqual(t, first.ConfigurationOrigin(), explicitDefault.ConfigurationOrigin())
	assert.NotSame(t, first.GetLLM(), explicitDefault.GetLLM())
}

func TestFillRegistrySkipsMissingRegistration(t *testing.T) {
	prev := globalRegistry
	globalRegistry = &BackendRegistry{backends: make(map[string]*Backend)}
	t.Cleanup(func() { globalRegistry = prev })

	cfg := &config.Config{
		Models: []config.ModelConfig{
			{
				Name:    "missing",
				URL:     "http://127.0.0.1:1/v1",
				APIKey:  "",
				Model:   "missing-model",
				Purpose: models.ModelPurposeSummarization,
			},
			{
				Name:           "sum",
				URL:            "http://127.0.0.1:1/v1",
				APIKey:         "sum-key",
				Model:          "sum-model",
				Purpose:        models.ModelPurposeSummarization,
				RequestTimeout: "1s",
			},
			{
				Name:           "default",
				URL:            "http://127.0.0.1:1/v1",
				APIKey:         "default-key",
				Model:          "default-model",
				Purpose:        models.ModelPurposeDefault,
				RequestTimeout: "2s",
			},
		},
	}

	require.NoError(t, FillRegistry(cfg))
	assert.Equal(t, []string{"sum", "default"}, orderedNames(GetBackendRegistry()))

	_, err := GetBackendRegistry().GetBackend("missing")
	require.Error(t, err)
	explicitDefault, err := GetBackendRegistry().GetBackend("default")
	require.NoError(t, err)
	assert.False(t, explicitDefault.IsAutomaticAlias())
	assert.Equal(t, "default", explicitDefault.ConfigurationOrigin())
}

func TestGetBackendByPurposeKeepsImplicitDefaultAndIgnoresAvailability(t *testing.T) {
	registry := &BackendRegistry{backends: make(map[string]*Backend)}
	require.NoError(t, registry.RegisterBackend("default", config.ModelConfig{Name: "default"}, false, models.ModelPurposeDefault, newOfflineLLM(t)))

	got, err := registry.GetBackendByPurpose(models.ModelPurposeSummarization)
	require.NoError(t, err)
	assert.Equal(t, "default", got.GetName(),
		"the global lookup still falls back to default when no purpose match exists")

	require.NoError(t, registry.RegisterBackend("sum", config.ModelConfig{Name: "sum"}, false, models.ModelPurposeSummarization, newOfflineLLM(t)))
	got, err = registry.GetBackendByPurpose(models.ModelPurposeSummarization)
	require.NoError(t, err)
	assert.Equal(t, "sum", got.GetName(),
		"the global lookup still returns a purpose match regardless of availability")
}
