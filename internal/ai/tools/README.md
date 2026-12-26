# Tools Package

The `tools` package provides LangChain tool integration for entity management operations. This package implements the LangChain tool interface with OpenAI function calling support, enabling AI agents to perform operations through natural language tool calls.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tool Interface](#tool-interface)
- [Tool Registration](#tool-registration)
- [Tool Execution](#tool-execution)
- [Available Tools](#available-tools)
- [Third-Party Tools](#third-party-tools)
- [Request-Scoped State](#request-scoped-state)
- [Error Handling](#error-handling)
- [Implementation Examples](#implementation-examples)

## Overview

This package provides a complete tool integration system that bridges LangChain's tool interface with OpenAI's function calling capabilities. It follows enterprise-grade patterns including:

- **Singleton Registry Pattern** for tool management
- **Factory Pattern** for deferred tool creation
- **Adapter Pattern** for third-party tool integration
- **Request-Scoped State Management** for tool isolation

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   LangChainToolRegistry                      │
│                  (Singleton Pattern)                         │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ tools: map[string]LangChainTool                       │  │
│  │ factories: map[string]ToolFactory                     │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ RegisterTool() / RegisterToolFactory()
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    LangChainTool Interface                   │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ Name() string                                         │  │
│  │ Description() string                                  │  │
│  │ Call(ctx, input) (string, error)                     │  │
│  │ GetOpenAISchema() llms.Tool                           │  │
│  │ ValidateParameters(params) error                     │  │
│  │ ExecuteWithContext(ctx, params) (interface{}, error) │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            │
                            ├─────────────────────────────────┐
                            ▼                                 ▼
┌──────────────────────────────┐              ┌──────────────────────────────────┐
│    Native Tool               │              │   LangChainToolAdapter           │
│    Implementation            │              │   (Third-Party Tools)            │
└──────────────────────────────┘              └──────────────────────────────────┘
```

## Tool Interface

The `LangChainTool` interface extends LangChain's `tools.Tool` interface with additional methods for OpenAI integration and state management.

```go
type LangChainTool interface {
    // LangChain core methods (from tools.Tool)
    Name() string
    Description() string
    Call(ctx context.Context, input string) (string, error)

    // Extended methods for OpenAI integration
    GetOpenAISchema() llms.Tool
    ValidateParameters(params map[string]interface{}) error
    ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error)
}
```

### Interface Methods

| Method | Description |
|--------|-------------|
| `Name()` | Returns the unique tool name used for registration |
| `Description()` | Returns a description for AI understanding |
| `Call()` | Executes the tool with JSON string input (LangChain core) |
| `GetOpenAISchema()` | Returns OpenAI function calling schema |
| `ValidateParameters()` | Validates tool parameters before execution |
| `ExecuteWithContext()` | Executes the tool with parameter map |

## Tool Registration

The registry provides two methods for registering tools:

### 1. Direct Tool Registration

Register a tool instance immediately:

```go
import "github.com/hornwind/tg-harness/internal/ai/tools"

// Create tool instance
tool := sequentialthinking.NewSequentialThinkingTool()

// Register directly
registry := tools.GetLangChainToolRegistry()
if err := registry.RegisterTool(tool); err != nil {
    log.Fatalf("Failed to register tool: %v", err)
}
```

### 2. Factory Registration

Register a factory for deferred tool creation (useful for breaking circular dependencies):

```go
import "github.com/hornwind/tg-harness/internal/ai/tools"

registry := tools.GetLangChainToolRegistry()

// Register factory - tool created on first use
registry.RegisterToolFactory("my_tool", func() (tools.LangChainTool, error) {
    // Perform any initialization here
    return NewMyTool(dependency1, dependency2), nil
})

// Tool is created lazily when first accessed
tool, err := registry.GetTool("my_tool")
```

### Registration API

| Method | Description |
|--------|-------------|
| `RegisterTool(tool)` | Register a tool instance immediately |
| `RegisterToolFactory(name, factory)` | Register a factory for lazy initialization |
| `GetTool(name)` | Retrieve a tool by name (resolves factories) |
| `RemoveTool(name)` | Remove a tool from the registry |
| `ListTools()` | List all registered tool names |
| `GetOpenAITools()` | Get all tool schemas for OpenAI function calling |

## Tool Execution

The `ToolExecutor` provides the execution engine for tools with repository integration.

```go
import "github.com/hornwind/tg-harness/internal/ai/tools"

// Create executor with repository
executor, err := tools.NewToolExecutor(repo)
if err != nil {
    return fmt.Errorf("failed to create tool executor: %w", err)
}

// Execute a tool by name with parameters
result, err := executor.ExecuteTool(ctx, "sequentialthinking", map[string]interface{}{
    "thought":           "Let me analyze this problem step by step",
    "thoughtNumber":     1,
    "totalThoughts":     5,
    "nextThoughtNeeded": true,
})
if err != nil {
    return fmt.Errorf("tool execution failed: %w", err)
}
```

### Tool Schema Filtering

The `GetToolSchemas()` method supports filtering using functional options. This is useful when different use cases need different tool subsets.

#### Without Options (Backward Compatible)

Get all registered tools:

```go
// All tools - same behavior as before
allTools := executor.GetToolSchemas()
```

#### Include Only Specific Tools

Restrict to only specified tools:

```go
// Only thinking tools for summarization
thinkingTools := executor.GetToolSchemas(
    tools.WithTools("sequentialthinking", "plan", "criticize"),
)
```

#### Exclude Specific Tools

Exclude tools from the result:

```go
// All tools except image generation
filteredTools := executor.GetToolSchemas(
    tools.WithoutTools("image_generation"),
)
```

#### Combined Filtering

Combine include and exclude filters (includeOnly applied first, then exclude):

```go
// Include thinking tools, but exclude criticize
combinedFilter := executor.GetToolSchemas(
    tools.WithTools("sequentialthinking", "plan", "criticize"),
    tools.WithoutTools("criticize"),
)
// Result: sequentialthinking, plan
```

#### Filter Behavior

- **No options**: Returns all registered tools (backward compatible)
- **Empty WithTools()**: Returns empty list (valid edge case)
- **Non-existent tools**: Logged as warnings, no errors returned
- **Multiple options**: Applied cumulatively

### Processing OpenAI Tool Calls

Process OpenAI function call responses:

```go
// OpenAI returns a tool call
toolCall := llms.ToolCall{
    FunctionCall: &llms.FunctionCall{
        Name:      "sequentialthinking",
        Arguments: `{"thought":"...","thoughtNumber":1,...}`,
    },
}

// Process the tool call
result, err := executor.ProcessToolCall(ctx, toolCall)
if err != nil {
    return fmt.Errorf("tool call failed: %w", err)
}
```

## Available Tools

### 1. Sequential Thinking Tool (`sequentialthinking`)

A tool for dynamic and reflective step-by-step reasoning through complex problems.

**Key Features:**
- Multi-step reasoning with hypothesis generation and verification
- Thought revision and branching capabilities
- Request-scoped state management
- Dynamic total adjustment

**Usage:**
```go
tool := sequentialthinking.NewSequentialThinkingTool()
registry.RegisterTool(tool)
```

**Parameters:**
- `thought` (string, required): Current thinking step
- `thoughtNumber` (int, required): Current thought number (1-indexed)
- `totalThoughts` (int, required): Estimated total thoughts
- `nextThoughtNeeded` (bool, required): Whether more thoughts needed
- `isRevision` (bool, optional): Whether this revises previous thinking
- `revisesThought` (int, optional): Which thought is being reconsidered
- `branchFromThought` (int, optional): Branching point thought number
- `branchId` (string, optional): Branch identifier

### 2. Image Generation Tools (`image_generation` and `image_generation_tool`)

Asynchronous text-to-image generation through the configured provider backend, selected by `image_generation.type`: `openai` (default) or `dashscope`. The feature has two layers with distinct names:

- **`image_generation`** is the main-facing tool registered for the main conversation. Its schema has a required `prompt` and an optional `references` array of up to four items, each supplying exactly one of `image_path` (a local path under `./images` from `<list_of_images>`) or `image_url` (an absolute http/https URL). Raw generation parameters (`aspect_ratio`, `n`, `negative_prompt`) are not exposed; passing them returns an actionable error asking for those details in `prompt`.
- **`image_generation_tool`** is the private raw generation tool in `internal/ai/tools/imagegeneration`. It is never registered in the process tool registry and is invoked only by the image agent's executor. Its raw schema (`prompt`, `negative_prompt` for supporting models, `aspect_ratio`, `n`) is documented in that package's README.

**Registration and configuration:**

- Registered only when the nested `image_generation.enabled` setting is true; when disabled, neither tool, the image agent, nor the provider adapter is constructed and no images directory is touched.
- Enabling registers only the main-facing `image_generation` tool. It requires a configured backend with purpose `vision` for the image agent; without one, calls return an actionable error synchronously before starting a run.
- The nested section supplies `type`, `endpoint`, `api_key`, `model`, and `prompt_extend`. The flat `images_dir` setting remains the generated-image output directory, with the `/tmp/generated_images` executor fallback; reference local paths always scope to `./images`.
- For `openai`, the endpoint is the API base URL and the SDK appends `/images/generations`. For `dashscope`, the endpoint is the full generation URL used verbatim, for example `https://ap-southeast-1.maas.qwencloudapi.com/api/v1/services/aigc/multimodal-generation/generation`. DashScope requires an HTTPS endpoint and a non-empty API key.
- Startup configuration validation owns enabled-and-incomplete failures. The executor does not duplicate or weaken it.
- Both provider transports live inside `internal/ai/tools/imagegeneration` behind the tool interface: the OpenAI SDK and the hand-written DashScope `net/http` adapter do not spread outside the package. The package README records the policy exception.
- Reference URL fetching reuses `vision_fetch_user_agent` and `vision_fetch_timeout_seconds`; no new configuration keys are introduced.

**Behavior:** A main `image_generation` call performs structural validation, resolves the strict `vision`-purpose backend, acquires the per-chat gate lease, starts a detached background run, and returns acceptance immediately without file, network, or decode I/O. The run prepares references asynchronously (symlink-evaluated `./images` containment, SSRF-guarded fetch with the vision settings, JPEG/PNG/WebP validation, two-megapixel resize, no byte cap), then runs the image agent as a concrete `pkg/lightweight-agent` agent through `pkg/agentpool`. The agent's tool surface is exactly `image_generation_tool`, `sequentialthinking`, and `context_status`; any other name is rejected. A shared budget allows three total attempts (initial pass plus at most two nudges after non-accepting text answers, with immediate generation errors also consuming attempts). The system prompt comes from an operator-provided `agents/image-generation.md` resolved through the standard loader when present, with a built-in default fallback; the repository does not ship that file. After acceptance, the raw tool runs the provider request on a detached 30-minute context, saves images under chat-unique names, and delivers one output carriage before the success history note. Failures after acceptance (reference preparation, attempt budget, agent runtime, or provider delivery) are logged and stored only as assistant-role tool-notice history entries; the user receives no separate error message. There is no health check and no automatic retry.

**Exposure:** `image_generation` is available only to the main conversation and delegate-task fork mode. Orchestrator sessions, isolated delegate-task leaves, cron, wiki compiler/query tools and deferred scope, Aletheia, and reply/compaction summarization helpers exclude it. Fork mode keeps the full schema array for prompt-prefix parity and may execute the main-facing `image_generation` tool directly (asynchronous acceptance into the image-agent run, bounded by the per-chat gate). Leaves cannot call `image_generation` and cannot reach the private raw `image_generation_tool`, which is absent from the registry.

**Usage (production construction is conditional):**

```go
cfg := config.GetConfig()
if imageCfg := cfg.GetImageGenerationConfig(); imageCfg.Enabled {
    imagesDir := cfg.ImagesDir
    if imagesDir == "" {
        imagesDir = "/tmp/generated_images"
    }
    rawTool := imagegeneration.NewImageGenerationTool(*imageCfg, imagesDir)
    userAgent, fetchTimeout := resolveVisionFetchConfig(cfg)
    mainTool := imageagent.NewImageGenerationTool(imageagent.Config{
        RawTool:        rawTool,
        FetchUserAgent: userAgent,
        FetchTimeout:   fetchTimeout,
        Pool:           agentpool.GetManager().Pool(),
        QueueSource:    queuepool.GetQueuePool(),
    })
    registry.RegisterTool(mainTool)
}
```

### 3. Memory Graph Tools (`memorygraph`)

Tools for knowledge graph operations (entity management).

**Available Operations:**
- `search_entities`: Find entities using natural language queries
- `add_observations`: Record new observations about entities
- `create_knowledge`: Establish new entities and relationships
- `query_graph`: Perform complex graph traversal queries

### 4. Graph Memory Tools (`graphtools`)

Five tools over the durable graph-memory journal, main-conversation-only by
default:

- `add_memory`: store one character-authored episode; acceptance is durable journaling only
- `search_nodes`: text search of entity nodes in the chat's graph memory
- `search_memory_facts`: text search of currently valid relationship facts
- `get_episodes`: newest-first list of stored episodes (no episode text)
- `delete_entity_edge`: delete exactly one relationship edge by UUID; count-only result

**Key Features:**
- Registered eagerly into the live tool executor by the router when `graph_memory.enabled` is true; a failed registration withdraws all five names and startup continues without graph tools
- Every Call requires an explicitly present execution scope and a trusted nonzero chat ID; an absent scope marker is not main. The main and dreaming scopes are always accepted; the subagent-leaf and orchestrator scopes are accepted only with the host-trusted grant that `delegate_task` and the orchestrator stamp when `graph_memory.allow_delegated` is true (default false). Cron, wiki and the Aletheia verification loop are rejected even where a schema is visible
- Tool descriptions state mechanics, caps, and honest result limits; they never tell the character when to recall or write
- Byte caps bound input size; results serialize as complete JSON envelopes under the configured encoded-byte budget

This package is distinct from the legacy `memorygraph` package above, which this feature does not change.

**Contracts and operations:** see `features/graph-tools/README.md`; configuration keys and defaults are documented in `pkg/config/README.md`.

## Third-Party Tools

The `LangChainToolAdapter` enables integration of third-party LangChain tools.

### Adapter Pattern

Wrap any tool implementing `tools.Tool` from the LangChain ecosystem:

```go
import "github.com/hornwind/tg-harness/pkg/langchaingo/tools"

// Assume you have a third-party LangChain tool
var thirdPartyTool tools.Tool = someThirdPartyTool()

// Create OpenAI schema for the tool
openAISchema := llms.Tool{
    Type: "function",
    Function: &llms.FunctionDefinition{
        Name:        thirdPartyTool.Name(),
        Description: thirdPartyTool.Description(),
        Parameters: map[string]interface{}{
            "type": "object",
            "properties": map[string]interface{}{
                "input": map[string]interface{}{
                    "type":        "string",
                    "description": "Tool input",
                },
            },
            "required": []string{"input"},
        },
    },
}

// Wrap the tool with our adapter
adapter := tools.NewLangChainToolAdapter(thirdPartyTool, openAISchema)

// Register with our registry
registry := tools.GetLangChainToolRegistry()
if err := registry.RegisterTool(adapter); err != nil {
    log.Fatalf("Failed to register tool: %v", err)
}
```

### Adapter Limitations

The adapter provides default implementations:
- `ValidateParameters()`: Accepts all parameters (third-party tools validate internally)
- `ExecuteWithContext()`: Converts params to JSON and calls `Call()`

For strict validation or custom behavior, implement `LangChainTool` directly.

## Request-Scoped State

Tools can maintain per-request state for isolation and cleanup.

### State Manager Interface

```go
type RequestStateManager interface {
    GetState(requestID, toolName string) (interface{}, bool)
    SetState(requestID, toolName string, state interface{}) error
    CleanupRequest(requestID string) error
    GetActiveRequestCount() int
}
```

### Implementing Request-Scoped State

```go
// 1. Create state type
type MyToolState struct {
    Counter int
    Data    []string
}

// 2. Implement cleanup
func (s *MyToolState) Cleanup() error {
    // Release resources
    s.Data = nil
    return nil
}

// 3. Access state in tool
func (t *MyTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
    // Get request ID from context
    requestID, exists := requeststate.GetRequestIDFromContext(ctx)
    if !exists {
        return nil, fmt.Errorf("request ID not found in context")
    }

    // Get or create state
    var state *MyToolState
    if s, exists := t.stateManager.GetState(requestID, t.Name()); exists {
        state = s.(*MyToolState)
    } else {
        state = &MyToolState{}
        t.stateManager.SetState(requestID, t.Name(), state)
    }

    // Use state
    state.Counter++

    return map[string]interface{}{"count": state.Counter}, nil
}
```

### Context Management

Set request ID in context:

```go
import "github.com/hornwind/tg-harness/internal/ai/requeststate"

// Generate request ID
requestID := requeststate.GenerateRequestID(chatID)

// Add to context
ctx = requeststate.SetRequestIDInContext(ctx, requestID)

// Clean up when done
defer func() {
    stateManager.CleanupRequest(requestID)
}()
```

## Error Handling

The package defines specific error types for tool operations.

### Error Types

| Error | Description |
|-------|-------------|
| `ErrToolNotFound` | Tool is not registered in the system |
| `ErrInvalidParameters` | Tool call parameters are invalid or missing |
| `ErrExecutionFailed` | Tool execution failed due to runtime errors |

### ToolExecutionError

Execution errors are wrapped with context:

```go
type ToolExecutionError struct {
    ToolName string
    Err      error
}

func (e *ToolExecutionError) Error() string {
    return fmt.Sprintf("tool execution failed for '%s': %v", e.ToolName, e.Err)
}

func (e *ToolExecutionError) Unwrap() error {
    return e.Err
}
```

### Checking Error Types

```go
import "errors"

var execErr *tools.ToolExecutionError
if errors.As(err, &execErr) {
    log.Printf("Tool %s failed: %v", execErr.ToolName, execErr.Err)
}
```

## Implementation Examples

### Example 1: Creating a Custom Tool

```go
package mytools

import (
    "context"
    "encoding/json"
    "fmt"

    "github.com/hornwind/tg-harness/internal/ai/tools"
    "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// MyTool implements the LangChainTool interface
type MyTool struct {
    config map[string]string
}

func NewMyTool(config map[string]string) *MyTool {
    return &MyTool{config: config}
}

func (t *MyTool) Name() string {
    return "my_tool"
}

func (t *MyTool) Description() string {
    return "A custom tool for specific operations"
}

func (t *MyTool) Call(ctx context.Context, input string) (string, error) {
    var params map[string]interface{}
    if err := json.Unmarshal([]byte(input), &params); err != nil {
        return "", err
    }

    result, err := t.ExecuteWithContext(ctx, params)
    if err != nil {
        return "", err
    }

    return json.Marshal(result)
}

func (t *MyTool) GetOpenAISchema() llms.Tool {
    return llms.Tool{
        Type: "function",
        Function: &llms.FunctionDefinition{
            Name:        "my_tool",
            Description: t.Description(),
            Parameters: map[string]interface{}{
                "type": "object",
                "properties": map[string]interface{}{
                    "query": map[string]interface{}{
                        "type":        "string",
                        "description": "The query to process",
                    },
                },
                "required": []string{"query"},
            },
        },
    }
}

func (t *MyTool) ValidateParameters(params map[string]interface{}) error {
    query, exists := params["query"]
    if !exists {
        return fmt.Errorf("missing required parameter: query")
    }

    if _, ok := query.(string); !ok {
        return fmt.Errorf("query must be a string")
    }

    return nil
}

func (t *MyTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
    if err := t.ValidateParameters(params); err != nil {
        return nil, err
    }

    query := params["query"].(string)

    // Perform tool logic
    result := map[string]interface{}{
        "query":  query,
        "result": "processed",
    }

    return result, nil
}
```

### Example 2: Registering Tools with Factory

```go
package main

import (
    "github.com/hornwind/tg-harness/internal/ai/tools"
    "github.com/hornwind/tg-harness/internal/models"
)

func InitializeTools(repo models.Repository) error {
    registry := tools.GetLangChainToolRegistry()

    // Register tools with factory for lazy initialization
    registry.RegisterToolFactory("my_tool", func() (tools.LangChainTool, error) {
        // Perform any setup that requires repo
        return mytools.NewMyTool(map[string]string{
            "endpoint": "https://api.example.com",
        }), nil
    })

    return nil
}
```

### Example 3: Using Tools in AI Processing

```go
package main

import (
    "context"
    "fmt"

    "github.com/hornwind/tg-harness/internal/ai/tools"
    "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func ProcessWithTools(ctx context.Context, llm *llms.OpenAI, userMessage string) error {
    // Create tool executor
    executor, err := tools.NewToolExecutor(repo)
    if err != nil {
        return err
    }

    // Get tool schemas for function calling
    toolSchemas := executor.GetToolSchemas()

    // Generate content with tools
    messages := []llms.MessageContent{
        llms.TextParts(llms.ChatMessageTypeHuman, userMessage),
    }

    response, err := llm.GenerateContent(ctx, messages, llms.WithTools(toolSchemas))
    if err != nil {
        return err
    }

    // Process tool calls if present
    for _, choice := range response.Choices {
        for _, toolCall := range choice.ToolCalls {
            result, err := executor.ProcessToolCall(ctx, toolCall)
            if err != nil {
                return fmt.Errorf("tool call failed: %w", err)
            }

            fmt.Printf("Tool result: %v\n", result)
        }
    }

    return nil
}
```

## Best Practices

1. **Use Factory Registration** for tools with complex dependencies to avoid circular imports
2. **Implement ValidateParameters()** to fail fast on invalid input
3. **Use Request-Scoped State** for tools that need to maintain per-request context
4. **Always Clean Up State** by implementing `Cleanup()` methods
5. **Handle Context Cancellation** by checking `ctx.Done()` in long-running operations
6. **Log Tool Execution** with structured logging for debugging
7. **Return Structured Errors** using `ToolExecutionError` for better error handling
