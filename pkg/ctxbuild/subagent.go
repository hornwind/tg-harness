package ctxbuild

import (
	"github.com/tmc/langchaingo/llms"
)

// BuildMinimal constructs a minimal context with just a system prompt and a
// human message, with an optional skills-reminder system message emitted
// between them when Options.SkillsReminder is non-empty. The reminder is
// emitted verbatim; the caller is responsible for any wrapping. It performs
// no database access and holds no per-chat lock (D3: lock-free). Mirrors cron
// buildMinimalContext (controller.go:773).
func (m *manager) BuildMinimal(systemPrompt, userPrompt string) []llms.MessageContent {
	out := make([]llms.MessageContent, 0, 3)
	out = append(out, llms.MessageContent{
		Role:  llms.ChatMessageTypeSystem,
		Parts: []llms.ContentPart{llms.TextContent{Text: systemPrompt}},
	})
	if m.opts.SkillsReminder != "" {
		out = append(out, llms.MessageContent{
			Role:  llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{Text: m.opts.SkillsReminder}},
		})
	}
	out = append(out, llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{Text: userPrompt}},
	})
	return out
}
