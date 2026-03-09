# Aletheia Agent Package

Multi-agent system for iterative solution generation, verification, and revision.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Solve()                                  │
│  Orchestrates the iterative generation-verification loop         │
└─────────────────────────────────────────────────────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│  Generator  │      │  Verifier   │      │   Reviser   │
│   Agent     │      │   Agent     │      │   Agent     │
└─────────────┘      └─────────────┘      └─────────────┘
```

## LangChaingo Integration Patterns

### 1. Memory Integration

Each agent maintains conversation history via `ChatMessageHistory`:

```go
type GeneratorAgent struct {
    backendName string
    logger      *logging.Logger
    history     *memory.ChatMessageHistory  // Conversation memory
}

func NewGeneratorAgent(backendName string) *GeneratorAgent {
    return &GeneratorAgent{
        backendName: backendName,
        logger:      logging.GetLogger().WithString("agent", "generator"),
        history:     memory.NewChatMessageHistory(),
    }
}
```

### 2. Executor with Memory

**CRITICAL**: When attaching memory to an executor, you must use specific patterns.

#### Creating Memory-Enabled Executor

```go
// Create conversation buffer with history
// IMPORTANT: WithReturnMessages(false) returns history as a STRING, not a slice
conversationMemory := memory.NewConversationBuffer(
    memory.WithChatHistory(g.history),
    memory.WithReturnMessages(false),  // MUST be false for executor compatibility
)

// Create executor WITH MEMORY
executor := agents.NewExecutor(agent, agents.WithMemory(conversationMemory))
```

#### Executing with Memory

**WRONG** - `chains.Run()` with string input:
```go
// This FAILS with memory: "input to executor not string: history"
result, err := chains.Run(ctx, executor, prompt)
```

**CORRECT** - `chains.Call()` with map input:
```go
// Memory-backed chains require map input for proper variable merging
result, err := chains.Call(ctx, executor, map[string]any{
    "input": prompt,
})
if err != nil {
    return nil, fmt.Errorf("agent execution failed: %w", err)
}

// Extract output from result map
output, ok := result["output"].(string)
if !ok {
    return nil, fmt.Errorf("unexpected output format from agent")
}
```

### 3. Memory Lifecycle

Clear memory after each `Solve()` cycle to prevent cross-request contamination:

```go
func (g *GeneratorAgent) Clear(ctx context.Context) error {
    return g.history.Clear(ctx)
}
```

Call `clearAllMemories()` at all exit points in `Solve()`:
- After successful `RouteApprove`
- After any error via `handleSolveError`
- After context cancellation

## Key Learnings

### Why `WithReturnMessages(false)`?

| Setting | Returns | Executor Compatible |
|---------|---------|---------------------|
| `WithReturnMessages(true)` | `[]schema.ChatMessage` (slice) | ❌ NO - causes "input not string" error |
| `WithReturnMessages(false)` | `string` (formatted text) | ✅ YES |

The executor's input validation expects all memory variables to be strings. When `true`, the memory returns `history` as a slice of message objects, which fails validation.

### Why `chains.Call()` vs `chains.Run()`?

| Function | Input Type | Memory Support |
|----------|------------|----------------|
| `chains.Run()` | `string` | ❌ No - doesn't merge memory variables |
| `chains.Call()` | `map[string]any` | ✅ Yes - merges input with memory |

When memory is attached:
1. Memory loads variables (e.g., `{"history": "previous conversation..."}`)
2. Your input `{"input": "prompt"}` gets merged with memory variables
3. Executor receives: `{"input": "prompt", "history": "previous conversation..."}`
4. Output returns as `map[string]any{"output": "result"}`

### Memory Architecture Flow

```
ChatMessageHistory  ──►  ConversationBuffer  ──►  Executor
      │                      │                     │
      │                      │                     │
   Stores raw           Wraps history         Receives merged
   messages             with options          input + memory
                              │
                              ▼
                    WithReturnMessages(false)
                    = history as string
```

## Common Pitfalls

### 1. Using `chains.Run()` with memory
```go
// ❌ WRONG
result, err := chains.Run(ctx, executor, prompt)

// ✅ CORRECT
result, err := chains.Call(ctx, executor, map[string]any{"input": prompt})
output := result["output"].(string)
```

### 2. Using `WithReturnMessages(true)`
```go
// ❌ WRONG - causes "input to executor not string: history"
memory.NewConversationBuffer(
    memory.WithChatHistory(history),
    memory.WithReturnMessages(true),
)

// ✅ CORRECT
memory.NewConversationBuffer(
    memory.WithChatHistory(history),
    memory.WithReturnMessages(false),
)
```

### 3. Forgetting to extract output from map
```go
// ❌ WRONG - result is map, not string
result, err := chains.Call(ctx, executor, map[string]any{"input": prompt})
return &Solution{Content: result}  // compile error

// ✅ CORRECT
result, err := chains.Call(ctx, executor, map[string]any{"input": prompt})
output := result["output"].(string)
return &Solution{Content: output}
```

### 4. Not clearing memory between requests
```go
// ❌ WRONG - memory accumulates across requests
func Solve(...) error {
    generatorAgent := NewGeneratorAgent(...)
    // ... use agent ...
    return nil  // Memory never cleared
}

// ✅ CORRECT
func Solve(...) error {
    generatorAgent := NewGeneratorAgent(...)
    // ... use agent ...
    defer clearAllMemories(ctx, generatorAgent, verifierAgent, reviserAgent)
    return nil
}
```

## Testing

Run tests with:
```bash
go test ./internal/ai/agents/aletheia/... -v
```

## References

- [LangChaingo Agents Documentation](https://github.com/tmc/langchaingo/tree/main/docs/docs/modules/agents)
- [LangChaingo Chains Documentation](https://github.com/tmc/langchaingo/tree/main/docs/docs/modules/chains)
- [LangChaingo Memory Documentation](https://github.com/tmc/langchaingo/tree/main/docs/docs/modules/memory)
