package core

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/require"
)

func TestChatOriginTracksTargetInsteadOfAlias(t *testing.T) {
	registry := &BackendRegistry{backends: make(map[string]*Backend)}
	model := config.ModelConfig{Model: "configured", URL: "https://user:secret@first.example/v1"}
	require.NoError(t, registry.RegisterBackend("default", model, true, models.ModelPurposeDefault, nil))
	first, _ := registry.GetBackend("default")
	origin := first.ChatOrigin()
	require.Equal(t, "openai_chat", origin.API)
	require.Equal(t, "configured", origin.Model)
	require.False(t, strings.Contains(origin.Backend, "secret"))
	require.False(t, strings.Contains(origin.Backend, "first.example"))
	model.URL = "https://second.example/v1"
	require.NoError(t, registry.RegisterBackend("default", model, true, models.ModelPurposeDefault, nil))
	second, _ := registry.GetBackend("default")
	require.NotEqual(t, origin.Backend, second.ChatOrigin().Backend)
	require.NoError(t, registry.RegisterBackend("other", model, true, models.ModelPurposeDefault, nil))
	other, _ := registry.GetBackend("other")
	require.Equal(t, second.ChatOrigin(), other.ChatOrigin())
}
