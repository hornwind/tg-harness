package tools

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestRegistry_TaskToolRegistration verifies all four task tools register
// under their exact names and expose non-empty schemas. A fresh registry is
// used so the process-global singleton is not polluted.
func TestRegistry_TaskToolRegistration(t *testing.T) {
	registry := NewLangChainToolRegistry()
	for _, tool := range tasktool.NewTools(nil) {
		require.NoError(t, registry.RegisterTool(tool))
	}

	for _, name := range tasktool.ToolNames {
		found, err := registry.GetTool(name)
		require.NoError(t, err)
		assert.Equal(t, name, found.Name())
		assert.NotNil(t, found.GetOpenAISchema().Function)
	}
}
