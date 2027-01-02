package ctxbuild

import (
	"encoding/json"
	"errors"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

type ForkOptions struct {
	Composition       Composition
	AgentInstructions string
	LoadedSkills      []string
	Prompt            string
}

type ForkResult struct {
	Messages      []llms.MessageContent
	Composition   Composition
	ProtectedTask int
}

// BuildFork snapshots a complete request without rebuilding or sanitizing it.
func BuildFork(history []llms.MessageContent, opts ForkOptions) (*ForkResult, error) {
	c := opts.Composition
	if len(history) == 0 || strings.TrimSpace(opts.Prompt) == "" || c.EligiblePriorSummary > 1 {
		return nil, errors.New("invalid fork prefix, summary count or prompt")
	}
	messages := make([]llms.MessageContent, 0, len(history)+len(opts.LoadedSkills)+2)
	start := 0
	for _, count := range [...]int{c.ProtectedStatic, c.ProtectedPinnedMemory, c.EligiblePriorSummary, c.ProtectedExamples, c.EligibleInherited} {
		if count < 0 || count > len(history)-start {
			return nil, errors.New("invalid fork segment length")
		}
		// Each segment must contain complete exchanges, including at a compaction boundary.
		pending := make(map[string]string)
		for _, m := range history[start : start+count] {
			tool := m.Role == llms.ChatMessageTypeTool
			if tool != (len(pending) > 0) || tool && len(m.Parts) != 1 {
				return nil, errors.New("unexpected or missing fork tool response")
			}
			m.Parts = slices.Clone(m.Parts)
			for i, part := range m.Parts {
				cloned, err := copyForkPart(part, m.Role, pending)
				if err != nil {
					return nil, err
				}
				m.Parts[i] = cloned
			}
			messages = append(messages, m)
		}
		if len(pending) > 0 {
			return nil, errors.New("incomplete tool exchange in fork segment")
		}
		start += count
	}
	if start != len(history) {
		return nil, errors.New("fork composition does not cover history")
	}
	if opts.AgentInstructions != "" {
		messages = append(messages, llms.TextParts(llms.ChatMessageTypeSystem, opts.AgentInstructions))
	}
	for _, skill := range opts.LoadedSkills {
		messages = append(messages, llms.TextParts(llms.ChatMessageTypeSystem, skill))
	}
	messages = append(messages, llms.TextParts(llms.ChatMessageTypeHuman, opts.Prompt))
	return &ForkResult{Messages: messages, Composition: c, ProtectedTask: len(messages) - start}, nil
}

func copyForkPointer[T llms.ContentPart](p *T, role llms.ChatMessageType, pending map[string]string) (llms.ContentPart, error) {
	if p == nil {
		return nil, errors.New("nil fork content part")
	}
	part, err := copyForkPart(*p, role, pending)
	if err != nil {
		return nil, err
	}
	v := part.(T)
	return any(&v).(llms.ContentPart), nil
}

func copyForkPart(part llms.ContentPart, role llms.ChatMessageType, pending map[string]string) (llms.ContentPart, error) {
	switch v := part.(type) {
	case *llms.TextContent:
		return copyForkPointer(v, role, pending)
	case *llms.BinaryContent:
		return copyForkPointer(v, role, pending)
	case *llms.ThinkingContent:
		return copyForkPointer(v, role, pending)
	case *llms.RedactedThinkingContent:
		return copyForkPointer(v, role, pending)
	case *llms.ToolCall:
		return copyForkPointer(v, role, pending)
	case *llms.ToolCallResponse:
		return copyForkPointer(v, role, pending)
	case *llms.ImageURLContent:
		return copyForkPointer(v, role, pending)
	case *llms.CachedContent:
		return copyForkPointer(v, role, pending)
	case llms.CachedContent:
		inner, err := copyForkPart(v.ContentPart, role, pending)
		if err != nil {
			return nil, err
		}
		v.ContentPart = inner
		if v.CacheControl != nil {
			control := *v.CacheControl
			v.CacheControl = &control
		}
		return v, nil
	case llms.ToolCall:
		if role != llms.ChatMessageTypeAI || strings.TrimSpace(v.ID) == "" || pending[v.ID] != "" || v.FunctionCall == nil || (v.Type != "" && v.Type != "function") {
			return nil, errors.New("invalid or duplicate fork tool call")
		}
		f := *v.FunctionCall
		if strings.TrimSpace(f.Name) == "" || !strings.HasPrefix(strings.TrimSpace(f.Arguments), "{") || !json.Valid([]byte(f.Arguments)) {
			return nil, errors.New("invalid fork function name or arguments")
		}
		pending[v.ID] = f.Name
		v.FunctionCall = &f
		return v, nil
	case llms.ToolCallResponse:
		name, ok := pending[v.ToolCallID]
		if role != llms.ChatMessageTypeTool || !ok || (v.Name != "" && name != v.Name) {
			return nil, errors.New("unmatched fork tool response")
		}
		delete(pending, v.ToolCallID)
		return v, nil
	case llms.BinaryContent:
		v.Data = slices.Clone(v.Data)
		part = v
	case llms.TextContent, llms.ThinkingContent, llms.RedactedThinkingContent, llms.ImageURLContent:
	default:
		return nil, errors.New("unsupported fork content part")
	}
	if role == llms.ChatMessageTypeTool {
		return nil, errors.New("invalid fork tool response part")
	}
	return part, nil
}
