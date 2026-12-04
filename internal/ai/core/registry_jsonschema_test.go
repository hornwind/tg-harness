package core

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newOfflineLLM builds a real *openai.LLM without any network traffic:
// openai.New only validates options; the dummy BaseURL is never dialed.
func newOfflineLLM(t *testing.T) *openai.LLM {
	t.Helper()
	llm, err := openai.New(
		openai.WithToken("t"),
		openai.WithModel("m"),
		openai.WithBaseURL("http://127.0.0.1:0/v1"),
	)
	require.NoError(t, err)
	return llm
}

func TestRegisterBackendPropagatesJSONSchemaFlag(t *testing.T) {
	registry := &BackendRegistry{backends: make(map[string]*Backend)}
	llm := newOfflineLLM(t)

	flagged := config.ModelConfig{Name: "flagged", JSONSchemaResponseFormat: true}
	plain := config.ModelConfig{Name: "plain"}

	require.NoError(t, registry.RegisterBackend("flagged", flagged, true, models.ModelPurposeChat, llm))
	require.NoError(t, registry.RegisterBackend("plain", plain, true, models.ModelPurposeChat, llm))

	flaggedBackend, err := registry.GetBackend("flagged")
	require.NoError(t, err)
	assert.True(t, flaggedBackend.SupportsJSONSchemaResponseFormat())

	plainBackend, err := registry.GetBackend("plain")
	require.NoError(t, err)
	assert.False(t, plainBackend.SupportsJSONSchemaResponseFormat())
}

func TestJSONSchemaFlagDefaultsFalse(t *testing.T) {
	registry := &BackendRegistry{backends: make(map[string]*Backend)}

	err := registry.RegisterBackend("plain", config.ModelConfig{Name: "plain"}, true, models.ModelPurposeChat, nil)
	require.NoError(t, err)

	backend, err := registry.GetBackend("plain")
	require.NoError(t, err)
	assert.False(t, backend.SupportsJSONSchemaResponseFormat())
}

// TestFillRegistryImplicitDefaultCarriesFlag pins the implicit "default"
// alias: FillRegistry registers cfg.Models[0] under "default" when no model
// carries that name, so the alias mirrors Models[0]'s JSON-schema flag with
// zero fillregistry changes.
func TestFillRegistryImplicitDefaultCarriesFlag(t *testing.T) {
	prev := globalRegistry
	globalRegistry = &BackendRegistry{backends: make(map[string]*Backend)}
	t.Cleanup(func() { globalRegistry = prev })

	cfg := &config.Config{
		Models: []config.ModelConfig{
			{
				Name:                     "main-llm",
				URL:                      "https://api.example.com/v1",
				APIKey:                   "test-key",
				Model:                    "test-model",
				Purpose:                  "default",
				JSONSchemaResponseFormat: true,
			},
		},
	}

	require.NoError(t, FillRegistry(cfg))

	implicit, err := GetBackendRegistry().GetBackend("default")
	require.NoError(t, err)
	assert.True(t, implicit.SupportsJSONSchemaResponseFormat())
}
