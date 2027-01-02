// Package sessioncompact implements repository-independent adaptive history
// compaction for a running agent session: calibrated request-size estimation,
// construction-owned region layout with whole interaction-group cuts, local
// transcript and tool-result archives, summary-backed or archive-only
// replacement, and bounded progress and failure handling.
//
// The package is generic: identity, backend capacity, layout, request shape
// and policy are supplied by callers; nothing about a specific session type is
// hard-coded. A Session serves exactly one session. Its lifecycle has one
// writer; CompactionCount and SummaryUsage are safe for concurrent reads during
// worker execution, while all other Session methods remain single-goroutine.
//
// # Compaction Count
//
// CompactionCount returns the committed-replacement count: every committed
// replacement of working history, including a commit below the desired
// reduction that still fits. Only a successful history commit increments the
// count; an attempted rewrite alone does not close a segment. Do not infer
// success from message count, attempt logs, target attainment or the number of
// summary calls, because rewrites may reduce bytes while retaining the same
// number of messages.
//
// The count is the segment boundary signal for working usage. WorkingStart is
// a delegation-owned history boundary for fork construction and must never
// replace this count.
//
// # Summary Usage
//
// SummaryUsage returns the existing SummaryUsage value type.
// PromptTokens, CompletionTokens and TotalTokens map from the session's summary
// counters, and PromptReported, CompletionReported and TotalReported map from
// the corresponding completeness flags. With no summary calls it returns the
// zero value.
//
// A field's Reported flag is true only when reported by every counted summary
// call. A false flag can accompany a positive partial sum; keep that sum.
// Fallback attempts and result files are not counted as calls. Accumulation
// happens where Rewrite returns, including available usage on failed,
// ineffective and canceled attempts, and the existing sum is preserved across
// retries and fallback targets.
//
// Getter reads are side-effect free: they never finalize, log, clear or
// increment anything. FinalizeExecution retains its existing lifecycle and
// single totals event; a getter never finalizes or emits diagnostics.
//
// # Working Usage and Summary Usage
//
// Summary usage is cumulative across independent summarization calls and is
// separate from working execution usage (ExecutionUsage and UsageCollector in
// pkg/lightweight-agent). Keep the two quantities in distinct result fields;
// do not merge summary calls into working segments or working usage into
// summary totals. The segment model, worked example and full consumer handoff
// contract are documented in pkg/lightweight-agent.
//
// # Ownership and Concurrency
//
// One lifecycle writer owns the session. The summary accumulator and the
// successful committed-replacement increment are guarded by the same
// synchronization used by their readers (SummaryUsage and CompactionCount); a
// short private mutex suffices. Logging, rewriting, model calls, compactor
// calls, provider parsing and waits stay outside the lock. Do not introduce a
// second source of truth or make other session methods generally concurrent.
//
// The session getters and the UsageCollector snapshot in pkg/lightweight-agent
// need no joint transaction; separate reads can see different instants.
// Session.WorkingStart and ToolRoundBinder are delegation-owned history
// boundaries. WorkingStart can stay constant across successful rewrites and
// never replaces the committed-compaction count.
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
