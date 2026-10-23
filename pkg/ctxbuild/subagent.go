package ctxbuild

import (
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// BuildMinimal constructs a minimal context with just a system prompt and a
// human message, with an optional skills-reminder system message emitted
// between them when Options.SkillsReminder is non-empty. The reminder is
// emitted verbatim; the caller is responsible for any wrapping. It performs
// no database access and holds no per-chat lock. Cron's isolated (non-fork)
// subagent path uses this method (via ctxwiring.NewManager) to assemble its
// three-message context.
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
