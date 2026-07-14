package ctxbuild

import (
	"context"
	"strconv"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/tmc/langchaingo/llms"
)

// BuildMinimal constructs a minimal context with just a system prompt and a
// human message. It performs no database access and holds no per-chat lock
// (D3: lock-free). Mirrors cron buildMinimalContext (controller.go:773).
func (m *manager) BuildMinimal(systemPrompt, userPrompt string) []llms.MessageContent {
	return []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{Text: systemPrompt}},
		},
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: []llms.ContentPart{llms.TextContent{Text: userPrompt}},
		},
	}
}

// BuildForked constructs context for subagent/cron use from existing DB
// history. It reads compacted_context, pinned_memory, and the current history
// for the chat, renders the system prompt with AvailableAgents, converts the
// assembled messages through the type pipeline, and appends the human message.
// On bucket error it falls back to BuildMinimal. It is lock-free (not in the
// D3 lock-holding list).
//
// D8: uses the character-name suppressing conversion variant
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

	// Read compacted context (non-fatal if absent).
	compactedBytes, _ := ctxBkt.Get(KeyCompactedContext)

	// Read pinned memory (non-fatal if absent).
	pinnedBytes, _ := ctxBkt.Get(KeyPinnedMemory)

	// Render system prompt with AvailableAgents.
	rendered, renderErr := prepareSystemPromptMsg(
		systemPrompt,
		string(compactedBytes),
		string(pinnedBytes),
		m.opts.AvailableAgents,
	)
	if renderErr != nil {
		// Fall back to the bare system prompt.
		m.logger.WithError(renderErr).Warn("system prompt rendering failed in BuildForked, using bare prompt")
		msgSlice = append(msgSlice, &models.Message{
			Role: "system",
			Text: systemPrompt,
		})
	} else {
		msgSlice = append(msgSlice, &models.Message{
			Role: "system",
			Text: rendered,
		})
	}

	// Read and append history (non-fatal if it fails).
	history, histErr := ctxBkt.GetCurrentContext("")
	if histErr != nil {
		m.logger.WithError(histErr).WithInt64("chatID", chatID).
			Warn("failed to read history in BuildForked")
	} else if len(history) > 0 {
		msgSlice = append(msgSlice, history...)
	}

	// Convert through the type pipeline.
	// D8: character-name suppressing variant.
	chatMsgs := ModelToChatMessageBatch(msgSlice, m.opts.CharacterName)
	contents := ChatMessagesToMessageContents(chatMsgs)

	// Append human message.
	contents = append(contents, llms.TextParts(llms.ChatMessageTypeHuman, userPrompt))

	return contents, nil
}
