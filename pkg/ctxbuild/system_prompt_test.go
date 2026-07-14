package ctxbuild

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/prompts"
)

func TestPrepareSystemPromptMsg_AllFields(t *testing.T) {
	result, err := prepareSystemPromptMsg("base prompt", "ctx summary", "memory", "agents list")
	require.NoError(t, err)
	assert.Contains(t, result, "base prompt")
	assert.Contains(t, result, "<context_summary>\nctx summary\n</context_summary>")
	assert.Contains(t, result, "<pinned_memory>\nmemory\n</pinned_memory>")
	assert.Contains(t, result, "<available_agents>\nagents list\n</available_agents>")
}

func TestPrepareSystemPromptMsg_NoAgents(t *testing.T) {
	result, err := prepareSystemPromptMsg("prompt", "ctx", "", "")
	require.NoError(t, err)
	assert.NotContains(t, result, "<available_agents>")
	assert.NotContains(t, result, "<pinned_memory>")
}

func TestPrepareSystemPromptMsg_NoContextOrMemory(t *testing.T) {
	result, err := prepareSystemPromptMsg("just prompt", "", "", "")
	require.NoError(t, err)
	assert.Contains(t, result, "just prompt")
	assert.NotContains(t, result, "<context_summary>")
	assert.NotContains(t, result, "<pinned_memory>")
	assert.NotContains(t, result, "<available_agents>")
}

func TestPrepareSystemPromptMsg_BlockOrder(t *testing.T) {
	result, _ := prepareSystemPromptMsg("P", "C", "M", "A")
	idxPrompt := strings.Index(result, "P")
	idxContext := strings.Index(result, "<context_summary>")
	idxMemory := strings.Index(result, "<pinned_memory>")
	idxAgents := strings.Index(result, "<available_agents>")
	assert.True(t, idxPrompt < idxContext, "SystemPrompt must precede context_summary")
	assert.True(t, idxContext < idxMemory, "context_summary must precede pinned_memory")
	assert.True(t, idxMemory < idxAgents, "pinned_memory must precede available_agents")
}

func TestPrepareSystemPromptMsg_EmptyPrompt_Error(t *testing.T) {
	_, err := prepareSystemPromptMsg("", "ctx", "", "")
	require.Error(t, err)
}

// TestPrepareSystemPromptMsg_UndefinedKey_Error proves D4 parity
// (missingkey=error). Under the DEFAULT option, a missing key renders
// "<no value>"; under missingkey=error it errors. This test isolates the
// library behavior with a throwaway bare-output template so it stays
// valid even if systemPromptTemplate is later refactored.
func TestPrepareSystemPromptMsg_UndefinedKey_Error(t *testing.T) {
	const tpl = "System: {{ .SystemPrompt }}\nMissing: {{ .ThisKeyDoesNotExist }}"
	values := map[string]any{
		"SystemPrompt": "hello",
	}
	_, err := prompts.RenderTemplate(tpl, prompts.TemplateFormatGoTemplate, values)
	assert.Error(t, err, "missingkey=error must reject undefined output keys")
}
