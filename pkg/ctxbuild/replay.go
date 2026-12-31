package ctxbuild

import (
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// validateHistoryForReplay rejects nil rows, foreign or malformed records and
// invalid tool-call groups before any summary, generation, archive or storage
// write. A Chat record from another backend or model replays when it is
// portable plain text or completed tool exchanges, and its saved reasoning is
// omitted during projection instead of being forwarded. A recorded API that
// differs from the selected target is still rejected. Foreign APIs and
// unsupported native projections are rejected by Project regardless of
// content. Legacy records without a recorded origin remain valid
// Chat-completions input under the legacy compatibility policy.
func validateHistoryForReplay(history []*models.Message, target *messagestorage.Origin, operation string, chatID int64) error {
	if len(history) == 0 {
		return nil
	}
	rows := make([]models.Message, len(history))
	for i, msg := range history {
		if msg == nil {
			return fmt.Errorf("%s failed for chat %d: history record %d is nil; storage was not modified", operation, chatID, i)
		}
		if _, err := messagestorage.Project(*msg); err != nil {
			return replayRecordError(operation, chatID, i, err)
		}
		if err := validateRecordOrigin(msg, target); err != nil {
			return replayRecordError(operation, chatID, i, err)
		}
		rows[i] = *msg
	}
	if _, err := messagestorage.ValidateAndAdjustSplit(rows, 0); err != nil {
		return fmt.Errorf(
			"%s failed for chat %d: history does not form valid tool call groups; storage was not modified. Cause: %w",
			operation, chatID, err,
		)
	}
	return nil
}

func replayRecordError(operation string, chatID int64, index int, err error) error {
	return fmt.Errorf(
		"%s failed for chat %d: history record %d is not replayable; storage was not modified. Cause: %w",
		operation, chatID, index, err,
	)
}

func validateRecordOrigin(msg *models.Message, target *messagestorage.Origin) error {
	origin, err := messagestorage.RecordOrigin(*msg)
	if err != nil {
		return err
	}
	if origin == nil || target == nil {
		return nil
	}
	if origin.API != target.API {
		return fmt.Errorf(
			"%w: recorded origin api=%q does not match selected chat target api=%q",
			messagestorage.ErrUnsupportedProjection, origin.API, target.API,
		)
	}
	return nil
}

// replayReasoning keeps saved reasoning only when the record's recorded origin
// matches the selected target; provider-specific state from another backend or
// model is omitted instead of blocking the build or being forwarded.
func replayReasoning(msg *models.Message, target *messagestorage.Origin) (string, error) {
	if msg.ReasoningContent == "" || target == nil {
		return msg.ReasoningContent, nil
	}
	origin, err := messagestorage.RecordOrigin(*msg)
	if err != nil {
		return "", err
	}
	if origin == nil || (origin.API == target.API && origin.Backend == target.Backend && origin.Model == target.Model) {
		return msg.ReasoningContent, nil
	}
	return "", nil
}

// projectHistoryMessages renders validated stored history directly into
// llms.MessageContent. Trusted configured sections are built by Build as
// system messages; stored rows never gain system authority here. Historical
// system rows, prior summaries, pins and wiki/model notes become unprivileged
// human content.
func projectHistoryMessages(history []*models.Message, characterName string, target *messagestorage.Origin, chatID int64) ([]llms.MessageContent, error) {
	if len(history) == 0 {
		return nil, nil
	}
	out := make([]llms.MessageContent, 0, len(history))
	for i, msg := range history {
		if msg == nil {
			return nil, fmt.Errorf("context build failed for chat %d: history record %d is nil", chatID, i)
		}
		if isEmptyUserRow(msg) {
			continue
		}
		mc, err := projectHistoryMessage(msg, characterName, target)
		if err != nil {
			return nil, replayRecordError("context build", chatID, i, err)
		}
		out = append(out, mc)
	}
	return out, nil
}

// isEmptyUserRow identifies an authored-empty user row (for example an
// instruction-only greeting whose instructions are deliberately not replayed).
// Tool call shape is validated structurally before rendering; raw empty shapes
// such as null or [] do not make an otherwise empty greeting substantive.
func isEmptyUserRow(msg *models.Message) bool {
	return msg.Role == "user" &&
		msg.Text == "" &&
		strings.TrimSpace(msg.RelatedMsg) == "" &&
		strings.TrimSpace(msg.ReplyContext) == ""
}

func projectHistoryMessage(msg *models.Message, characterName string, target *messagestorage.Origin) (llms.MessageContent, error) {
	projected, err := messagestorage.Project(*msg)
	if err != nil {
		return llms.MessageContent{}, err
	}

	switch msg.Role {
	case "assistant":
		reasoning, err := replayReasoning(msg, target)
		if err != nil {
			return llms.MessageContent{}, err
		}
		var calls []llms.ToolCall
		for _, part := range projected.Parts {
			if call, ok := part.(llms.ToolCall); ok {
				calls = append(calls, call)
			}
		}
		parts := make([]llms.ContentPart, 0, len(calls)+1)
		if len(calls) == 0 {
			parts = append(parts, llms.TextContent{Text: msg.Text})
		} else {
			if msg.Text != "" {
				parts = append(parts, llms.TextContent{Text: msg.Text})
			}
			for _, call := range calls {
				parts = append(parts, call)
			}
		}
		return llms.MessageContent{
			Role:             llms.ChatMessageTypeAI,
			Parts:            parts,
			ReasoningContent: reasoning,
		}, nil

	case "tool":
		return llms.MessageContent{
			Role:  llms.ChatMessageTypeTool,
			Parts: projected.Parts,
		}, nil

	case "user", "system":
		text := renderHistoricalText(msg, characterName)
		return llms.MessageContent{
			Role:  llms.ChatMessageTypeHuman,
			Parts: []llms.ContentPart{llms.TextContent{Text: text}},
		}, nil

	default:
		return llms.MessageContent{}, fmt.Errorf(
			"%w: unsupported historical role %q",
			messagestorage.ErrUnsupportedProjection, msg.Role,
		)
	}
}

// renderHistoricalText keeps the existing historical metadata rendering while
// omitting stored instructions entirely. reply_context is rendered once beside
// the user text as historical data.
func renderHistoricalText(msg *models.Message, characterName string) string {
	var b strings.Builder
	if strings.TrimSpace(msg.RelatedMsg) != "" {
		fmt.Fprintf(&b, "<related_message>\n%s\n</related_message>\n", msg.RelatedMsg)
		b.WriteString("\n---\n")
	}
	if strings.TrimSpace(msg.Timestamp) != "" {
		fmt.Fprintf(&b, "<timestamp>%s</timestamp>\n", msg.Timestamp)
	}
	if strings.TrimSpace(msg.Username) != "" && msg.Username != characterName {
		fmt.Fprintf(&b, "<username>%s</username>\n", msg.Username)
	}
	if msg.Text != "" {
		b.WriteString(msg.Text)
	}
	if strings.TrimSpace(msg.ReplyContext) != "" {
		if b.Len() > 0 && !strings.HasSuffix(b.String(), "\n") {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "<reply_context>\n%s\n</reply_context>", msg.ReplyContext)
	}
	return b.String()
}

// projectConfiguredDialogue emits configured example dialogue with its
// explicit roles preserved, without the historical metadata wrappers.
func projectConfiguredDialogue(dialog []models.Message) ([]llms.MessageContent, error) {
	if len(dialog) == 0 {
		return nil, nil
	}
	out := make([]llms.MessageContent, 0, len(dialog))
	for i := range dialog {
		mc, err := messagestorage.Project(dialog[i])
		if err != nil {
			return nil, fmt.Errorf(
				"context build failed: configured example dialogue message %d is not supported. Cause: %w",
				i, err,
			)
		}
		out = append(out, mc)
	}
	return out, nil
}

func systemMessage(text string) llms.MessageContent {
	return llms.MessageContent{
		Role:  llms.ChatMessageTypeSystem,
		Parts: []llms.ContentPart{llms.TextContent{Text: text}},
	}
}

func historicalUserMessage(text string) llms.MessageContent {
	return llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{Text: text}},
	}
}
