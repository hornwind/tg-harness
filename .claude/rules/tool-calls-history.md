# History & Tool Calls Architecture (CRITICAL)

Many LLM providers (DeepSeek, OpenAI o1, Anthropic extended thinking) have **strict requirements** for message history when tool calls are involved. Violating these requirements causes API errors.

## Provider Requirements

| Provider | Requirement | Error if Violated |
|----------|-------------|-------------------|
| **DeepSeek Reasoner** | `reasoning_content` REQUIRED in assistant messages with `tool_calls` | `400: Missing reasoning_content field` |
| **OpenAI o1** | Tool calls require specific message sequencing | API rejection |
| **Anthropic** | Extended thinking has similar requirements | API rejection |

## Correct History Flow

```
[0] SystemMessage {Role: System, Parts: [TextPart]}
[1] HumanMessage {Role: Human, Parts: [TextPart]}
[2] AssistantMessage {Role: AI, Parts: [ToolCall], ReasoningContent: "..."}
    MUST include ReasoningContent if model returned it
[3] ToolMessage {Role: Tool, Parts: [ToolCallResponse]}
    MUST follow each ToolCall with ToolCallResponse
[4] AssistantMessage {Role: AI, Parts: [TextPart]}
    Final response (no tool calls)
```

## Common Mistakes

1. **Duplicate Assistant Messages**: `[AI+ToolCalls] -> [AI+ToolCalls (DUP)] -> [Tool Response]` WRONG
   Error: `insufficient tool messages following tool_calls message`

2. **Missing Tool Response**: `[AI+ToolCalls] -> [Human Message]` WRONG
   Error: `assistant message with tool_calls must be followed by tool messages`

3. **Missing ReasoningContent for Tool Calls**: `[AI+ToolCalls, ReasoningContent=""] -> API` WRONG for DeepSeek
   Error: `Missing reasoning_content field in assistant message`

## Correct Implementation Pattern

**Reference:** `pkg/lightweight-agent/` and `internal/ai/msghandler/handlers.go`

```go
func (a *Agent) Execute(ctx context.Context, history *[]llms.MessageContent, llmOpts ...llms.CallOption) {
    firstResp, _ := a.llm.GenerateContent(ctx, *history, llmOpts...)
    finalResp, _ := a.toolLoop(ctx, history, firstResp, llmOpts, 0)
    appendAssistantMessage(history, finalResp)  // AFTER tool loop completes
}

func (a *Agent) toolLoop(ctx context.Context, history *[]llms.MessageContent, resp *llms.ContentResponse, ...) {
    if len(resp.Choices[0].ToolCalls) == 0 {
        return resp, nil  // DON'T append here, let Execute() handle it
    }
    appendAssistantMessage(history, resp)  // Includes ReasoningContent!
    executeToolCalls(ctx, a.executor, resp.Choices[0].ToolCalls, history)
    nextResp, _ := a.llm.GenerateContent(ctx, *history, llmOpts...)
    if len(nextResp.Choices[0].ToolCalls) > 0 {
        return a.toolLoop(ctx, history, nextResp, llmOpts, depth+1)
    }
    return nextResp, nil
}
```

## appendAssistantMessage

```go
func appendAssistantMessage(history *[]llms.MessageContent, resp *llms.ContentResponse) {
    choice := resp.Choices[0]
    parts := []llms.ContentPart{}
    if choice.Content != "" {
        parts = append(parts, llms.TextContent{Text: choice.Content})
    }
    for _, tc := range choice.ToolCalls {
        parts = append(parts, tc)
    }
    msg := llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: parts}
    if choice.ReasoningContent != "" {
        msg.ReasoningContent = choice.ReasoningContent
    }
    *history = append(*history, msg)
}
```

## Key Rules

1. Each assistant message appended exactly ONCE (tool-calling responses in tool loop BEFORE execution, final response AFTER loop exits)
2. Tool responses immediately follow their tool calls (one `ToolMessage` per `ToolCall`)
3. ReasoningContent preserved for tool-calling messages (required by DeepSeek, recommended for all)
4. History passed by pointer for in-place mutation

## Checklist for New Tool-Calling Code

- [ ] Assistant messages with tool calls appended BEFORE executing tools
- [ ] Final responses (no tool calls) appended AFTER tool loop completes
- [ ] `ReasoningContent` preserved when present in response
- [ ] Tool responses use `llms.ChatMessageTypeTool` role with `ToolCallResponse`
- [ ] Each `ToolCall` gets exactly one `ToolCallResponse` with matching `ToolCallID`