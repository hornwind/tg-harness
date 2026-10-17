# Tool Development Guide

## Overview

This guide explains how to write AI tools for the tg-harness codebase, covering both stateless tools (global state) and stateful tools (request-scoped state). The tool system uses LangChain Go integration with OpenAI function calling support.

**Key Architectural Patterns:**
1. **Singleton Registry** - Tools are registered once at startup in `ToolRegistry`
2. **Request-Scoped State** - Stateful tools use `RequestStateManager` for per-request isolation
3. **Disposable Pattern** - `IsDisposable()` tells the system whether tool state needs cleanup

---

## Table of Contents

1. [Core Interface](#core-interface)
2. [Tool State Patterns](#tool-state-patterns)
3. [Stateless Tool (Global State)](#stateless-tool-global-state)
4. [Stateful Tool (Request-Scoped)](#stateful-tool-request-scoped)
5. [Tool Registration](#tool-registration)
6. [Message Handler Integration](#message-handler-integration)
7. [Complete Example](#complete-example)

---

## Core Interface

All tools must implement the `LangChainTool` interface defined in `internal/ai/tools/langchain_integration.go`:

```go
// From: internal/ai/tools/langchain_integration.go:107-129
type LangChainTool interface {
    // Name returns the tool name
    Name() string

    // Description returns the tool description for AI understanding
    Description() string

    // Call executes the tool with input string and returns result
    Call(ctx context.Context, input string) (string, error)

    // GetOpenAISchema returns the OpenAI function calling schema for this tool
    GetOpenAISchema() llms.Tool

    // ValidateParameters validates the parameters for this tool
    ValidateParameters(params map[string]interface{}) error

    // ExecuteWithContext executes the tool with the given parameters and context
    ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error)

    // IsDisposable indicates whether this tool maintains request-scoped state
    // that should be isolated per request and cleaned up after use
    IsDisposable() bool
}
```

---

## Tool State Patterns

### Comparison Table

| Aspect | Stateful (`sequentialthinking/`) | Stateless (`originalseqthinking/`) |
|--------|----------------------------------|-----------------------------------|
| **State Storage** | `RequestStateManager` per request | Direct struct fields (global) |
| **Context Required** | YES - requestID must exist | NO |
| **State Isolation** | Per-request isolation | Global state shared across all requests |
| **Cleanup** | Automatic via defer in handler | Manual/none |
| **Thread Safety** | Manager handles locking | Internal mutex |
| **Use Case** | Multi-user concurrent requests | Single-user/sequential processing |
| **IsDisposable()** | `true` | `false` (should be) |

---

## Stateless Tool (Global State)

### When to Use

- Single-user scenarios
- Simple operations without state persistence
- Tools that don't need isolation between concurrent requests

### Implementation Pattern

```go
// From: internal/ai/tools/originalseqthinking/sequentialthinking.go:30-42
type sequentialThinkingTool struct {
    thoughts []ThoughtData            // Direct thought history storage
    branches map[string][]ThoughtData // Direct branch storage
    mutex    sync.RWMutex             // Thread safety for concurrent access
}

func NewSequentialThinkingTool() SequentialThinkingTool {
    return &sequentialThinkingTool{
        thoughts: make([]ThoughtData, 0),
        branches: make(map[string][]ThoughtData),
    }
}
```

### Key Points

1. **State is stored directly in struct fields**
2. **Internal mutex for thread safety** - required because global state is shared
3. **No context dependency** - `ExecuteWithContext` doesn't need requestID
4. **`IsDisposable() = false`** - state is not request-scoped

### ExecuteWithContext Implementation

```go
// From: internal/ai/tools/originalseqthinking/sequentialthinking.go:262-324
func (t *sequentialThinkingTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
    // 1. Validate parameters
    if err := t.ValidateParameters(params); err != nil {
        return nil, fmt.Errorf("invalid parameters: %w", err)
    }

    // 2. Extract parameters directly
    thought := params["thought"].(string)
    // ... extract other parameters ...

    // 3. Create ThoughtData
    thoughtData := ThoughtData{...}

    // 4. Process using global state
    result, err := t.ProcessThought(ctx, &thoughtData)
    if err != nil {
        return nil, fmt.Errorf("thought processing failed: %w", err)
    }

    return result, nil
}
```

---

## Stateful Tool (Request-Scoped)

### When to Use

- Multi-user concurrent scenarios
- Tools that maintain state across multiple calls within a single request
- When state isolation between requests is critical

### Implementation Pattern

```go
// From: internal/ai/tools/sequentialthinking/sequentialthinking.go:13-51
// State structure - stored per request
type SequentialThinkingState struct {
    Thoughts []ThoughtData            // Thought history for this request
    Branches map[string][]ThoughtData // Branch storage for this request
    Step     int                      // Current step in the thinking process
}

// Optional: Cleanup method for resource release
func (sts *SequentialThinkingState) Cleanup() error {
    sts.Thoughts = nil
    sts.Branches = nil
    return nil
}

// Tool holds RequestStateManager, NOT direct state
type requestScopedSequentialThinkingTool struct {
    stateManager requeststate.RequestStateManager
}

func NewSequentialThinkingTool() SequentialThinkingTool {
    stateManager := requeststate.NewDefaultRequestStateManager()
    return &requestScopedSequentialThinkingTool{
        stateManager: stateManager,
    }
}
```

### Key Points

1. **State is stored in `RequestStateManager`** - NOT in the tool struct
2. **Context with requestID is required** - state lookup fails without it
3. **`IsDisposable() = true`** - signals that cleanup should happen
4. **State implements optional `Cleanup()` method** - called automatically

### ExecuteWithContext Implementation

```go
// From: internal/ai/tools/sequentialthinking/sequentialthinking.go:271-371
func (t *requestScopedSequentialThinkingTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
    // 1. Validate parameters
    if err := t.ValidateParameters(params); err != nil {
        return nil, fmt.Errorf("invalid parameters: %w", err)
    }

    // 2. Get request ID from context - REQUIRED for stateful tools
    requestID, exists := requeststate.GetRequestIDFromContext(ctx)
    if !exists {
        return nil, fmt.Errorf("request ID not found in context")
    }

    // 3. Get existing state or create new
    if state, exists := t.stateManager.GetState(requestID, t.Name()); exists {
        stsState, ok := state.(*SequentialThinkingState)
        if !ok {
            stsState = t.initializeState()
            if err := t.stateManager.SetState(requestID, t.Name(), stsState); err != nil {
                return nil, fmt.Errorf("failed to initialize tool state: %w", err)
            }
        }

        // Validate state integrity
        if err := stsState.Validate(); err != nil {
            if err := t.stateManager.SetState(requestID, t.Name(), t.initializeState()); err != nil {
                return nil, fmt.Errorf("failed to reinitialize tool state: %w", err)
            }
            stsState = t.initializeState()
        }

        return t.executeWithState(ctx, stsState, params)
    } else {
        // Initialize new state for this request
        stsState := t.initializeState()
        if err := t.stateManager.SetState(requestID, t.Name(), stsState); err != nil {
            return nil, fmt.Errorf("failed to initialize tool state: %w", err)
        }
        return t.executeWithState(ctx, stsState, params)
    }
}

// executeWithState executes the tool using the provided state
func (t *requestScopedSequentialThinkingTool) executeWithState(ctx context.Context, state *SequentialThinkingState, params map[string]interface{}) (interface{}, error) {
    // 1. Extract parameters
    // ... parameter extraction ...

    // 2. Create ThoughtData
    thoughtData := ThoughtData{...}

    // 3. Process the thought using the state
    result, err := t.processThought(ctx, state, &thoughtData)
    if err != nil {
        return nil, fmt.Errorf("thought processing failed: %w", err)
    }

    // 4. Update state in manager (CRITICAL - persist changes)
    requestID, _ := requeststate.GetRequestIDFromContext(ctx)
    if err := t.stateManager.SetState(requestID, t.Name(), state); err != nil {
        // Log error but don't fail the operation
    }

    return result, nil
}
```

---

## Tool Registration

### Registration Location

Tools are registered in `internal/ai/tools/langchain_integration.go` in the `initializeTools()` method:

```go
// From: internal/ai/tools/langchain_integration.go:354-374
func (te *ToolExecutor) initializeTools() error {
    entityTools := []LangChainTool{
        sequentialthinking.NewSequentialThinkingTool(),
        // Add your tools here
    }

    for _, tool := range entityTools {
        if err := te.registry.RegisterTool(tool); err != nil {
            return fmt.Errorf("failed to register tool %s: %w", tool.Name(), err)
        }
    }

    log.Infof("registered %d tools", len(entityTools))
    return nil
}
```

---

## Message Handler Integration

### Handler Initialization

The `MessageHandler` singleton in `internal/ai/msghandler/handlers.go` initializes both the tool executor and state manager:

```go
// From: internal/ai/msghandler/handlers.go:31-61
type MessageHandler struct {
    storage      models.Repository
    toolExecutor *tools.ToolExecutor     // Long-lived tools
    stateManager requeststate.RequestStateManager  // For disposable tools
}

func NewMessageHandler(storage models.Repository) *MessageHandler {
    once.Do(func() {
        toolExecutor, err := tools.NewToolExecutor(storage)
        stateManager := requeststate.NewDefaultRequestStateManager()

        handlerStorage = &MessageHandler{
            storage:      storage,
            toolExecutor: toolExecutor,
            stateManager: stateManager,
        }
    })
    return handlerStorage
}
```

### Request Lifecycle with Cleanup

**Critical:** The defer cleanup ensures state is released when the request completes:

```go
// From: internal/ai/msghandler/handlers.go:67-79
func (mh *MessageHandler) HandleImmediateResponse(ctx context.Context, chatID int64, carriage *models.Carriage) (*models.Carriage, error) {
    // Extract request ID from context and setup cleanup when request completes
    requestID, hasRequestID := requeststate.GetRequestIDFromContext(ctx)
    if hasRequestID {
        // CRITICAL: Setup cleanup when entire request completes
        defer mh.stateManager.CleanupRequest(requestID)
    }

    // ... rest of message handling ...
}
```

### Tool Calling Loop

The recursive tool calling loop handles multiple tool calls in sequence:

```go
// From: internal/ai/msghandler/handlers.go:192-250
func (mh *MessageHandler) toolCallHandler(ctx context.Context, chatID int64, backend *core.Backend, historyptr *[]llms.MessageContent, toolsList *[]llms.Tool, firstResp *llms.ContentResponse) (*llms.ContentResponse, error) {
    // ...

    // Execute tool calls from first response
    if len(firstResp.Choices[0].ToolCalls) > 0 {
        if err := mh.executeToolCalls(ctx, firstResp.Choices[0].ToolCalls, historyptr); err != nil {
            log.WithError(err).Error("Failed to execute tool calls")
        }
    }

    // Generate final response with tool results included in history
    finalResp, err := llm.GenerateContent(ctx, *historyptr, llms.WithTools(*toolsList))

    // If we have more tool calls, recurse
    if len(finalResp.Choices[0].ToolCalls) > 0 {
        return mh.toolCallHandler(ctx, chatID, backend, historyptr, toolsList, finalResp)
    }

    return finalResp, nil
}
```

---

## Complete Example

### Example: Simple Calculator Tool (Stateless)

```go
package calculator

import (
    "context"
    "encoding/json"
    "fmt"

    "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

type calculatorTool struct{}

func NewCalculatorTool() *calculatorTool {
    return &calculatorTool{}
}

func (t *calculatorTool) Name() string {
    return "calculator"
}

func (t *calculatorTool) Description() string {
    return "Performs basic arithmetic operations"
}

func (t *calculatorTool) GetOpenAISchema() llms.Tool {
    return llms.Tool{
        Type: "function",
        Function: &llms.FunctionDefinition{
            Name:        "calculator",
            Description: t.Description(),
            Parameters: map[string]interface{}{
                "type": "object",
                "properties": map[string]interface{}{
                    "operation": map[string]interface{}{
                        "type":        "string",
                        "description": "Operation: add, subtract, multiply, divide",
                        "enum":        []string{"add", "subtract", "multiply", "divide"},
                    },
                    "a": map[string]interface{}{
                        "type":        "number",
                        "description": "First number",
                    },
                    "b": map[string]interface{}{
                        "type":        "number",
                        "description": "Second number",
                    },
                },
                "required": []string{"operation", "a", "b"},
            },
        },
    }
}

func (t *calculatorTool) ValidateParameters(params map[string]interface{}) error {
    if params == nil {
        return fmt.Errorf("parameters cannot be nil")
    }

    // Check operation
    op, exists := params["operation"]
    if !exists {
        return fmt.Errorf("missing required parameter: operation")
    }
    opStr, ok := op.(string)
    if !ok {
        return fmt.Errorf("operation must be a string")
    }

    validOps := map[string]bool{"add": true, "subtract": true, "multiply": true, "divide": true}
    if !validOps[opStr] {
        return fmt.Errorf("invalid operation: %s", opStr)
    }

    // Check a and b are numbers
    if _, exists := params["a"]; !exists {
        return fmt.Errorf("missing required parameter: a")
    }
    if _, exists := params["b"]; !exists {
        return fmt.Errorf("missing required parameter: b")
    }

    return nil
}

func (t *calculatorTool) Call(ctx context.Context, input string) (string, error) {
    var params map[string]interface{}
    if err := json.Unmarshal([]byte(input), &params); err != nil {
        return "", err
    }
    result, err := t.ExecuteWithContext(ctx, params)
    if err != nil {
        return "", err
    }
    return fmt.Sprintf("%v", result), nil
}

func (t *calculatorTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
    operation := params["operation"].(string)
    a := params["a"].(float64)
    b := params["b"].(float64)

    switch operation {
    case "add":
        return a + b, nil
    case "subtract":
        return a - b, nil
    case "multiply":
        return a * b, nil
    case "divide":
        if b == 0 {
            return nil, fmt.Errorf("division by zero")
        }
        return a / b, nil
    default:
        return nil, fmt.Errorf("unknown operation: %s", operation)
    }
}

func (t *calculatorTool) IsDisposable() bool {
    return false  // No state to clean up
}
```

### Example: Counter Tool (Stateful)

```go
package counter

import (
    "context"
    "encoding/json"
    "fmt"
    "sync"

    "github.com/hornwind/tg-harness/internal/ai/requeststate"
    "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// CounterState - per-request state
type CounterState struct {
    Count int
    mutex sync.Mutex
}

func (cs *CounterState) Cleanup() error {
    cs.Count = 0
    return nil
}

type counterTool struct {
    stateManager requeststate.RequestStateManager
}

func NewCounterTool() *counterTool {
    return &counterTool{
        stateManager: requeststate.NewDefaultRequestStateManager(),
    }
}

func (t *counterTool) Name() string {
    return "counter"
}

func (t *counterTool) Description() string {
    return "Increments a counter value and returns the current count"
}

func (t *counterTool) GetOpenAISchema() llms.Tool {
    return llms.Tool{
        Type: "function",
        Function: &llms.FunctionDefinition{
            Name:        "counter",
            Description: t.Description(),
            Parameters: map[string]interface{}{
                "type":       "object",
                "properties": map[string]interface{}{},
                "required":   []string{},
            },
        },
    }
}

func (t *counterTool) ValidateParameters(params map[string]interface{}) error {
    return nil  // No parameters to validate
}

func (t *counterTool) Call(ctx context.Context, input string) (string, error) {
    result, err := t.ExecuteWithContext(ctx, map[string]interface{}{})
    if err != nil {
        return "", err
    }
    resultJSON, _ := json.Marshal(result)
    return string(resultJSON), nil
}

func (t *counterTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
    // Get request ID from context - REQUIRED
    requestID, exists := requeststate.GetRequestIDFromContext(ctx)
    if !exists {
        return nil, fmt.Errorf("request ID not found in context")
    }

    // Get or initialize state
    var state *CounterState
    if s, exists := t.stateManager.GetState(requestID, t.Name()); exists {
        state = s.(*CounterState)
    } else {
        state = &CounterState{Count: 0}
        if err := t.stateManager.SetState(requestID, t.Name(), state); err != nil {
            return nil, err
        }
    }

    // Modify state
    state.mutex.Lock()
    state.Count++
    count := state.Count
    state.mutex.Unlock()

    // Persist state
    if err := t.stateManager.SetState(requestID, t.Name(), state); err != nil {
        return nil, err
    }

    return map[string]interface{}{"count": count}, nil
}

func (t *counterTool) IsDisposable() bool {
    return true  // State needs cleanup
}
```

**Critical Implementation Details:**
1. **State Persistence** - Always call `SetState()` after modifying state in stateful tools
2. **RequestID Context** - Stateful tools MUST have requestID in context (set by MessageHandler)
3. **Cleanup Safety** - The defer pattern ensures cleanup even on panic/early return

---

## Checklist for New Tools

### Stateless Tool
- [ ] Implement `LangChainTool` interface
- [ ] Store state in struct fields
- [ ] Add internal `sync.RWMutex` for thread safety
- [ ] Return `false` for `IsDisposable()`
- [ ] No dependency on context's requestID

### Stateful Tool
- [ ] Implement `LangChainTool` interface
- [ ] Create state struct with optional `Cleanup()` method
- [ ] Store `RequestStateManager`, not state directly
- [ ] Return `true` for `IsDisposable()`
- [ ] Extract requestID from context in `ExecuteWithContext()`
- [ ] Always call `SetState()` after modifying state
- [ ] Handle missing requestID gracefully

### Registration
- [ ] Add tool instantiation in `initializeTools()`
- [ ] Verify tool appears in `GetToolSchemas()` output

---

## Related Files

| File | Purpose |
|------|---------|
| `internal/ai/tools/langchain_integration.go:107-129` | `LangChainTool` interface |
| `internal/ai/tools/sequentialthinking/sequentialthinking.go` | Stateful tool example |
| `internal/ai/tools/originalseqthinking/sequentialthinking.go` | Stateless tool example |
| `internal/ai/requeststate/state_manager.go` | Request state manager |
| `internal/ai/msghandler/handlers.go:67-79` | Request lifecycle with cleanup |
| `internal/ai/msghandler/handlers.go:192-250` | Tool calling loop |
