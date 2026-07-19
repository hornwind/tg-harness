package ctxbuild

import (
	"context"
	"fmt"
	"strconv"

	"github.com/hornwind/tg-harness/internal/models"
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

// BuildForked constructs context for subagent or cron use from existing DB
// history. It emits the system prompt as a bare system message, then pinned
// memory and compacted context each as their own wrapped system message
// (skipping empties), followed by the optional skills reminder, the live
// chat history, and a final human message. On bucket-open failure it falls
// back to BuildMinimal. It is lock-free.
//
// The conversion pipeline uses the character-name suppressing variant
// (ModelToChatMessageBatch with m.opts.CharacterName) so a forked subagent
// context does not carry the parent's CharacterName persona.
func (m *manager) BuildForked(ctx context.Context, chatID int64, systemPrompt, userPrompt string) ([]llms.MessageContent, error) {
	msgSlice := make([]*models.Message, 0, 100)

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil || ctxBkt == nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to get context bucket for forked build, using minimal context")
		return m.BuildMinimal(systemPrompt, userPrompt), nil
	}

	// Read compacted context and pinned memory (non-fatal if absent).
	compactedBytes, _ := ctxBkt.Get(KeyCompactedContext)
	pinnedBytes, _ := ctxBkt.Get(KeyPinnedMemory)

	// Bare system prompt.
	msgSlice = append(msgSlice, &models.Message{
		Role: "system",
		Text: systemPrompt,
	})

	// Pinned memory (skip when empty; never emit lone wrapper tags).
	if len(pinnedBytes) > 0 {
		msgSlice = append(msgSlice, &models.Message{
			Role: "system",
			Text: fmt.Sprintf("<pinned_memory>\n%s\n</pinned_memory>", string(pinnedBytes)),
		})
	}

	// Compacted context (skip when empty).
	if len(compactedBytes) > 0 {
		msgSlice = append(msgSlice, &models.Message{
			Role: "system",
			Text: fmt.Sprintf("<context_summary>\n%s\n</context_summary>", string(compactedBytes)),
		})
	}

	// Skills reminder verbatim (skip when empty; caller already wrapped it).
	if m.opts.SkillsReminder != "" {
		msgSlice = append(msgSlice, &models.Message{
			Role: "system",
			Text: m.opts.SkillsReminder,
		})
	}

	// Live DB history (non-fatal on read error).
	history, histErr := ctxBkt.GetCurrentContext("")
	if histErr != nil {
		m.logger.WithError(histErr).WithInt64("chatID", chatID).
			Warn("failed to read history in BuildForked")
	} else if len(history) > 0 {
		msgSlice = append(msgSlice, history...)
	}

	// Convert through the type pipeline (character-name suppressing variant).
	chatMsgs := ModelToChatMessageBatch(msgSlice, m.opts.CharacterName)
	contents := ChatMessagesToMessageContents(chatMsgs)

	// Append the human message last.
	contents = append(contents, llms.TextParts(llms.ChatMessageTypeHuman, userPrompt))

	return contents, nil
}
