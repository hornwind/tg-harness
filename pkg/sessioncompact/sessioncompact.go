// Package sessioncompact implements repository-independent adaptive history
// compaction for a running agent session: calibrated request-size estimation,
// construction-owned region layout with whole interaction-group cuts, local
// transcript and tool-result archives, summary-backed or archive-only
// replacement, and bounded progress and failure handling.
//
// The package is generic: identity, backend capacity, layout, request shape
// and policy are supplied by callers; nothing about a specific session type is
// hard-coded. A Session serves exactly one session and is single-goroutine by
// contract.
package sessioncompact

import (
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// stripReasoning returns a shallow cleanup projection of messages with all
// provider reasoning removed without mutating the original messages: the
// separate ReasoningContent field is cleared and ThinkingContent and
// RedactedThinkingContent parts are omitted recursively, including inside
// CachedContent. Non-reasoning parts and cache metadata are preserved.
// Provider reasoning may belong to another provider or account fallback target,
// so it must not be rendered or measured into cleanup input; archives and
// retained live messages keep the raw rendering path.
func stripReasoning(messages []llms.MessageContent) []llms.MessageContent {
	projected := make([]llms.MessageContent, len(messages))
	for i, msg := range messages {
		msg.ReasoningContent = ""
		if len(msg.Parts) > 0 {
			parts := make([]llms.ContentPart, 0, len(msg.Parts))
			for _, part := range msg.Parts {
				if kept, ok := cleanupContentPart(part); ok {
					parts = append(parts, kept)
				}
			}
			msg.Parts = parts
		}
		projected[i] = msg
	}
	return projected
}

func cleanupContentPart(part llms.ContentPart) (llms.ContentPart, bool) {
	switch value := part.(type) {
	case llms.ThinkingContent, llms.RedactedThinkingContent:
		return nil, false
	case llms.CachedContent:
		inner, ok := cleanupContentPart(value.ContentPart)
		if !ok {
			return nil, false
		}
		value.ContentPart = inner
		return value, true
	default:
		return part, true
	}
}

// messageGroup is one indivisible interaction unit: either a single message
// or an assistant tool-call message with all matching responses.
type messageGroup struct {
	end int // exclusive
}

// groupMessageUnits partitions messages into indivisible interaction groups.
// An assistant message carrying tool calls is grouped with every matching
// response that immediately follows; every other message is its own unit.
// Malformed or incomplete groups are rejected before any destructive change.
func groupMessageUnits(messages []llms.MessageContent) ([]messageGroup, error) {
	groups := make([]messageGroup, 0, len(messages))
	for i := 0; i < len(messages); {
		msg := messages[i]
		if msg.Role == llms.ChatMessageTypeTool {
			return nil, fmt.Errorf("tool response at index %d has no preceding assistant tool call", i)
		}
		if msg.Role == llms.ChatMessageTypeFunction {
			if len(msg.Parts) != 1 {
				return nil, fmt.Errorf("function message at index %d must contain one response", i)
			}
			if _, ok := msg.Parts[0].(llms.ToolCallResponse); !ok {
				return nil, fmt.Errorf("invalid function response at index %d", i)
			}
			groups = append(groups, messageGroup{end: i + 1})
			i++
			continue
		}
		expectedIDs, hasToolCalls, err := assistantToolCallIDs(msg)
		if err != nil {
			return nil, fmt.Errorf("assistant message at index %d: %w", i, err)
		}
		if !hasToolCalls {
			groups = append(groups, messageGroup{end: i + 1})
			i++
			continue
		}

		end := i + 1
		seen := make(map[string]bool, len(expectedIDs))
		for end < len(messages) && messages[end].Role == llms.ChatMessageTypeTool {
			parts := messages[end].Parts
			if len(parts) != 1 {
				return nil, fmt.Errorf("tool response at index %d must contain exactly one response", end)
			}
			response, ok := parts[0].(llms.ToolCallResponse)
			if !ok {
				return nil, fmt.Errorf("tool response at index %d: tool message has no tool call response part", end)
			}
			id := response.ToolCallID
			if !expectedIDs[id] {
				return nil, fmt.Errorf("tool response at index %d has unexpected call ID %q", end, id)
			}
			if seen[id] {
				return nil, fmt.Errorf("tool response at index %d duplicates call ID %q", end, id)
			}
			seen[id] = true
			end++
		}
		if len(seen) != len(expectedIDs) {
			return nil, fmt.Errorf("assistant tool-call group at index %d has %d of %d responses", i, len(seen), len(expectedIDs))
		}
		groups = append(groups, messageGroup{end: end})
		i = end
	}
	return groups, nil
}

func assistantToolCallIDs(msg llms.MessageContent) (map[string]bool, bool, error) {
	ids := make(map[string]bool)
	calls := 0
	for _, part := range msg.Parts {
		for {
			cached, ok := part.(llms.CachedContent)
			if !ok {
				break
			}
			part = cached.ContentPart
		}
		switch part.(type) {
		case *llms.ToolCall, *llms.ToolCallResponse, *llms.CachedContent:
			return nil, false, fmt.Errorf("unsupported pointer tool or cache part")
		case llms.ToolCallResponse:
			return nil, false, fmt.Errorf("response outside tool message")
		}
		call, ok := part.(llms.ToolCall)
		if !ok {
			continue
		}
		if msg.Role != llms.ChatMessageTypeAI || call.ID == "" {
			return nil, false, fmt.Errorf("tool call requires assistant role and nonempty ID")
		}
		calls++
		if ids[call.ID] {
			return nil, false, fmt.Errorf("duplicate tool call ID %q", call.ID)
		}
		ids[call.ID] = true
	}
	if calls == 0 {
		return nil, false, nil
	}
	return ids, true, nil
}

// sanitizeIdentity keeps archive file names free of path separators and
// other filesystem-hostile characters. Identities are internally generated,
// but defense here guarantees no path traversal even if generation changes.
func sanitizeIdentity(identity string) string {
	var sb strings.Builder
	for _, r := range identity {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_':
			sb.WriteRune(r)
		default:
			sb.WriteRune('_')
		}
	}
	return sb.String()
}
