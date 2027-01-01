package msghandler

import (
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewMessageHandler_RecordsToolExecutorInitError(t *testing.T) {
	previousConfig := config.GetConfig()
	t.Cleanup(func() {
		handlerStorage = nil
		once = sync.Once{}
		config.SetConfig(previousConfig)
	})
	handlerStorage = nil
	once = sync.Once{}

	aletheiaCfg := config.DefaultAletheiaConfig()
	aletheiaCfg.GeneratorBackend = "missing-aletheia-backend"
	aletheiaCfg.VerifierBackend = ""
	aletheiaCfg.ReviserBackend = ""
	config.SetConfig(&config.Config{Aletheia: aletheiaCfg})

	handler := NewMessageHandler(NewMockRepository())
	require.NotNil(t, handler)
	assert.Nil(t, handler.GetToolExecutor())
	initErr := handler.InitError()
	require.Error(t, initErr)
	assert.Contains(t, initErr.Error(), "aletheia")
	assert.Contains(t, initErr.Error(), "missing-aletheia-backend")
}
