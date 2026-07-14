package ctxbuild

import (
	"fmt"

	"github.com/tmc/langchaingo/prompts"
)

// systemPromptTemplate renders the system prompt with optional context,
// pinned memory, and available agents sections. Uses langchaingo/prompts
// (NOT stdlib text/template) for sprig functions and missingkey=error
// semantics (Design Decision D4).
const systemPromptTemplate = `
{{ .SystemPrompt }}

{{- if .Context }}
<context_summary>
{{ .Context }}
</context_summary>
{{ end }}

{{- if .PinnedMemory }}
<pinned_memory>
{{ .PinnedMemory }}
</pinned_memory>
{{ end }}

{{- if .AvailableAgents }}
<available_agents>
{{ .AvailableAgents }}
</available_agents>
{{ end }}
`

// prepareSystemPromptMsg renders the system prompt template with compacted
// context, pinned memory, and available agents metadata.
//
// Uses langchaingo/prompts.RenderTemplate (NOT stdlib text/template) to
// preserve sprig functions and missingkey=error semantics (D4).
//
// Returns an error if template rendering fails (e.g., due to an undefined
// key triggering missingkey=error).
//
// NOTE: The upstream PrepareSystemPromptMsg takes 6 params (systemPrompt,
// context, memory, availableSkills, availableAgents, skillsPath). This
// module drops availableSkills and skillsPath because skills are injected
// as separate <loaded_skill> system messages by Build, not baked into
// the system prompt template.
func prepareSystemPromptMsg(systemPrompt, context, memory, availableAgents string) (string, error) {
	if systemPrompt == "" {
		return "", ErrEmptySystemPrompt
	}

	values := map[string]any{
		"SystemPrompt":    systemPrompt,
		"Context":         context,
		"PinnedMemory":    memory,
		"AvailableAgents": availableAgents,
	}

	rendered, err := prompts.RenderTemplate(
		systemPromptTemplate,
		prompts.TemplateFormatGoTemplate,
		values,
	)
	if err != nil {
		return "", fmt.Errorf(
			"system prompt rendering failed: template execution error. Check template variables and syntax. Cause: %s",
			err,
		)
	}
	return rendered, nil
}
