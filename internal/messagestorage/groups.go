package messagestorage

import (
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// ValidateAndAdjustSplit moves a cut through an exchange after its last result.
func ValidateAndAdjustSplit(messages []models.Message, split int) (int, error) {
	if split < 0 || split > len(messages) {
		return 0, invalid("split outside history")
	}
	var pending []string
	start := 0
	for i, m := range messages {
		content, err := Project(m)
		if err != nil {
			return 0, err
		}
		if len(pending) > 0 {
			if content.Role != llms.ChatMessageTypeTool || len(content.Parts) != 1 {
				return 0, invalid("missing tool result")
			}
			result, ok := content.Parts[0].(llms.ToolCallResponse)
			if !ok || result.ToolCallID != pending[0] {
				return 0, invalid("tool result order")
			}
			pending = pending[1:]
			if len(pending) == 0 && split > start && split <= i {
				split = i + 1
			}
			continue
		}
		if content.Role == llms.ChatMessageTypeTool {
			return 0, invalid("orphan tool result")
		}
		seen := map[string]bool{}
		for _, part := range content.Parts {
			if call, ok := part.(llms.ToolCall); ok {
				if content.Role != llms.ChatMessageTypeAI || call.ID == "" || seen[call.ID] {
					return 0, invalid("duplicate or misplaced call")
				}
				seen[call.ID] = true
				pending = append(pending, call.ID)
			}
		}
		start = i
	}
	if len(pending) > 0 {
		return 0, invalid("unfinished tool group")
	}
	return split, nil
}
