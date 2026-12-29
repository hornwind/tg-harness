package imageagent

import (
	"errors"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

func TestDefaultSystemPrompt_RequiredInstructions(t *testing.T) {
	for _, want := range []string{
		"image_generation_tool",
		"single job",
		"reference image",
		"self-contained text prompt",
		"sequentialthinking",
		"aspect_ratio",
		"negative_prompt",
		"Never answer with text alone",
		"never ask the user questions",
		"immediate error",
		"retry",
		"accepts the request",
		"stop",
		"delivers the generated images",
	} {
		assert.Contains(t, defaultSystemPrompt, want)
	}
}

func TestResolveSystemPrompt_UsesOperatorDefinition(t *testing.T) {
	logs := captureLogs(t)
	log := logging.GetLogger().WithString("component", "imageagent")
	prompt := resolveSystemPrompt(&agents.Agent{Content: "  custom image-generation instructions  \n"}, nil, log)
	assert.Equal(t, "custom image-generation instructions", prompt)
	assert.False(t, hasLogMessage(logs, zapcore.WarnLevel, "image-generation agent definition unavailable; using built-in default prompt"))
}

func TestResolveSystemPrompt_FallbackOnErrorOrEmpty(t *testing.T) {
	tests := []struct {
		name       string
		definition *agents.Agent
		err        error
	}{
		{name: "error", err: errors.New("read failed")},
		{name: "missing"},
		{name: "empty", definition: &agents.Agent{}},
		{name: "whitespace", definition: &agents.Agent{Content: "  \n\t "}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logs := captureLogs(t)
			log := logging.GetLogger().WithString("component", "imageagent")
			prompt := resolveSystemPrompt(tt.definition, tt.err, log)
			assert.Equal(t, defaultSystemPrompt, prompt)
			if tt.err != nil {
				assert.True(t, hasLogMessage(logs, zapcore.WarnLevel, "image-generation agent definition unavailable; using built-in default prompt"))
			} else {
				assert.True(t, hasLogMessage(logs, zapcore.WarnLevel, "image-generation agent definition is empty; using built-in default prompt"))
			}
		})
	}
}

func TestMissingAgentFile_UsesDefaultPrompt(t *testing.T) {
	loader := agents.NewAgentLoader(t.TempDir())
	require.NoError(t, loader.Scan())

	definition, err := loader.GetAgent(agentDefinitionName)
	var notFound *agents.AgentNotFoundError
	require.ErrorAs(t, err, &notFound)

	log := logging.GetLogger().WithString("component", "imageagent")
	prompt := resolveSystemPrompt(definition, err, log)
	assert.Equal(t, defaultSystemPrompt, prompt)
}
