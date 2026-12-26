package imageagent

import (
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const agentDefinitionName = "image-generation"

// defaultSystemPrompt is the built-in prompt used when no operator-provided
// image-generation agent definition is available.
const defaultSystemPrompt = `You are the image-generation agent. Your single job is to produce one successful call to image_generation_tool for the user's request.

Examine the user's request and every attached reference image carefully. Translate the relevant visual details from the reference images (subject, composition, style, colors, lighting, and mood) into a self-contained text prompt for image_generation_tool.

You may use sequentialthinking to plan the prompt. You may use context_status to check context usage.

Call image_generation_tool with a prompt, and include aspect_ratio, n, or negative_prompt only when the user's request implies them and the exposed image_generation_tool schema allows those fields.

Never answer with text alone and never ask the user questions. If image_generation_tool returns an immediate error, correct the arguments and retry. Once image_generation_tool accepts the request, stop: the system delivers the generated images to the chat automatically.`

// PromptResolver returns the image-generation agent definition body. A
// non-empty result becomes the agent's system prompt; an error or whitespace
// content falls back to the built-in default prompt.
type PromptResolver func() (string, error)

// getAgentDefinition is the standard agent loader seam. Tests override it to
// simulate an operator-provided definition without touching the process-wide
// loader.
var getAgentDefinition = func(name string) (*agents.Agent, error) {
	return agents.GetLoader().GetAgent(name)
}

func defaultPromptResolver() (string, error) {
	definition, err := getAgentDefinition(agentDefinitionName)
	if err != nil {
		return "", err
	}
	if definition == nil {
		return "", nil
	}
	return definition.Content, nil
}

func resolveSystemPrompt(resolver PromptResolver, log *logging.Logger) string {
	if resolver == nil {
		resolver = defaultPromptResolver
	}
	content, err := resolver()
	if err != nil {
		log.WithError(err).Warn("image-generation agent definition unavailable; using built-in default prompt")
		return defaultSystemPrompt
	}
	if strings.TrimSpace(content) == "" {
		log.Warn("image-generation agent definition is empty; using built-in default prompt")
		return defaultSystemPrompt
	}
	return strings.TrimSpace(content)
}
