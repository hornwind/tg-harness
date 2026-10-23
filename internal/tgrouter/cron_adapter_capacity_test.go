package tgrouter

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
)

// TestCronAdapterForwardsCapacity pins the widened cron backend surface:
// the adapter wrapping the registry backend forwards the capacity method,
// so a cron controller built on it can read the resolved backend's context
// length without the import cycle returning.
func TestCronAdapterForwardsCapacity(t *testing.T) {
	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL("http://127.0.0.1:0"),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)

	modelCfg := config.ModelConfig{
		Name:          "cron-capacity-model",
		Model:         "test-model",
		Url:           "http://127.0.0.1:0",
		ApiKey:        "test-key",
		ContextLength: 131072,
	}
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend("cron-capacity-model", modelCfg, true, models.ModelPurposeDefault, fakeLLM))
	t.Cleanup(func() { _ = registry.RemoveBackend("cron-capacity-model") })

	adapter := &cronBackendRegistryAdapter{registry: registry}
	backend, err := adapter.GetBackend("cron-capacity-model")
	require.NoError(t, err)
	assert.Equal(t, 131072, backend.ContextLength(),
		"the adapter forwards the wrapped registry backend's context length")
}
