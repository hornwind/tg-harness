package imageagent

import (
	"errors"
	"path/filepath"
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
	prompt := resolveSystemPrompt(func() (string, error) {
		return "  custom image-generation instructions  \n", nil
	}, log)
	assert.Equal(t, "custom image-generation instructions", prompt)
	assert.False(t, hasLogMessage(logs, zapcore.WarnLevel, "image-generation agent definition unavailable; using built-in default prompt"))
}

func TestResolveSystemPrompt_FallbackOnErrorOrEmpty(t *testing.T) {
	tests := []struct {
		name     string
		resolver PromptResolver
	}{
		{
			name:     "error",
			resolver: func() (string, error) { return "", errors.New("read failed") },
		},
		{
			name:     "empty",
			resolver: func() (string, error) { return "", nil },
		},
		{
			name:     "whitespace",
			resolver: func() (string, error) { return "  \n\t ", nil },
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logs := captureLogs(t)
			log := logging.GetLogger().WithString("component", "imageagent")
			prompt := resolveSystemPrompt(tt.resolver, log)
			assert.Equal(t, defaultSystemPrompt, prompt)
			if tt.name == "error" {
				assert.True(t, hasLogMessage(logs, zapcore.WarnLevel, "image-generation agent definition unavailable; using built-in default prompt"))
			} else {
				assert.True(t, hasLogMessage(logs, zapcore.WarnLevel, "image-generation agent definition is empty; using built-in default prompt"))
			}
		})
	}
}

func TestDefaultPromptResolver_UsesStandardLoaderSeam(t *testing.T) {
	original := getAgentDefinition
	t.Cleanup(func() { getAgentDefinition = original })

	var requestedName string
	getAgentDefinition = func(name string) (*agents.Agent, error) {
		requestedName = name
		return &agents.Agent{Content: "operator prompt body"}, nil
	}
	prompt, err := defaultPromptResolver()
	require.NoError(t, err)
	assert.Equal(t, "image-generation", requestedName)
	assert.Equal(t, "operator prompt body", prompt)

	getAgentDefinition = func(string) (*agents.Agent, error) {
		return nil, &agents.AgentNotFoundError{Name: "image-generation"}
	}
	_, err = defaultPromptResolver()
	require.Error(t, err)

	getAgentDefinition = func(string) (*agents.Agent, error) { return &agents.Agent{}, nil }
	prompt, err = defaultPromptResolver()
	require.NoError(t, err)
	assert.Empty(t, prompt)
}

func TestRepositoryWithoutAgentFile_UsesDefaultPrompt(t *testing.T) {
	loader := agents.NewAgentLoader(filepath.Join("..", "..", "..", "..", "agents"))
	require.NoError(t, loader.Scan())

	_, err := loader.GetAgent(agentDefinitionName)
	var notFound *agents.AgentNotFoundError
	require.ErrorAs(t, err, &notFound)

	log := logging.GetLogger().WithString("component", "imageagent")
	prompt := resolveSystemPrompt(func() (string, error) {
		loaded, err := loader.GetAgent(agentDefinitionName)
		if err != nil {
			return "", err
		}
		return loaded.Content, nil
	}, log)
	assert.Equal(t, defaultSystemPrompt, prompt)
}
