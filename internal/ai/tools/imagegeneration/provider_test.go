package imagegeneration

import (
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/require"
)

func TestNewProviderClient_SelectsBackend(t *testing.T) {
	tests := []struct {
		name       string
		typeValue  string
		wantOpenAI bool
	}{
		{name: "empty type", typeValue: "", wantOpenAI: true},
		{name: "openai", typeValue: config.ImageGenerationTypeOpenAI, wantOpenAI: true},
		{name: "unknown type falls back to openai", typeValue: "qwen", wantOpenAI: true},
		{name: "dashscope", typeValue: config.ImageGenerationTypeDashScope, wantOpenAI: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := config.ImageGenerationConfig{
				Enabled:  true,
				Type:     tt.typeValue,
				Endpoint: "https://api.example.com/v1",
				APIKey:   "test-key",
				Model:    "qwen-image-3.0",
			}

			client := newProviderClient(cfg)
			t.Cleanup(client.Close)

			if tt.wantOpenAI {
				_, ok := client.(*ImageGenClient)
				require.True(t, ok, "expected the OpenAI adapter, got %T", client)
				return
			}
			_, ok := client.(*dashScopeClient)
			require.True(t, ok, "expected the DashScope adapter, got %T", client)
		})
	}
}
