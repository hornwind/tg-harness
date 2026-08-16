package tools

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestRegistry_DelegateTaskRegistration verifies the delegate_task tool is
// registered under its new name and that no legacy "Agent" alias remains.
func TestRegistry_DelegateTaskRegistration(t *testing.T) {
	registry := NewLangChainToolRegistry()
	tool := delegatetask.NewDelegateTaskTool(nil)
	require.NoError(t, registry.RegisterTool(tool))

	found, err := registry.GetTool("delegate_task")
	require.NoError(t, err)
	assert.Equal(t, "delegate_task", found.Name())

	_, err = registry.GetTool("Agent")
	assert.ErrorIs(t, err, ErrToolNotFound)
}
