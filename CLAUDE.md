# tg-harness Development Guidelines

Comprehensive codebase audit completed: 2026-02-22

## Project Overview

Enterprise-grade Telegram bot application with AI-powered conversation capabilities. Provides OpenAI/LangChain integration, MCP (Model Context Protocol) support, and multi-agent verification systems (Aletheia).

---

## Tech Stack

### Core Dependencies

| Category | Library | Version | Purpose |
|----------|---------|---------|---------|
| **Language** | Go | 1.26 | Modern language features, enterprise patterns |
| **AI/LLM** | go-openai | v1.41.2 | OpenAI API client |
| **AI/LLM** | langchaingo | v0.1.14 | LangChain framework for AI pipelines (**local fork**) |
| **AI/LLM** | mcp-go | v0.43.2 | Model Context Protocol server |
| **AI/LLM** | langchaingo-mcp-adapter | latest | MCP adapter for LangChain |
| **Bot** | telebot.v4 | v4.0.0-beta.7 | Telegram Bot API wrapper |
| **Database** | bbolt | v1.4.3 | Embedded key-value store (BoltDB fork) |
| **Logging** | zap | v1.27.1 | Structured logging (Uber) |
| **CLI** | cobra | v1.10.2 | CLI framework |
| **CLI** | viper | v1.21.0 | Configuration management |
| **Testing** | testify | v1.11.1 | Testing framework (assert, mock, require) |
| **Concurrency** | pond/v2 | v2.6.0 | Worker pool management |
| **Concurrency** | queue | v1.4.0 | Concurrent message queue |
| **Concurrency** | x/sync | v0.19.0 | Extended sync primitives (errgroup) |
| **Utilities** | backoff/v5 | v5.0.3 | Exponential backoff for retries |
| **Utilities** | validator/v10 | v10.30.1 | Struct validation |
| **Utilities** | goldmark | v1.4.13 | Markdown parser |

### Infrastructure Components

- **Centralized Logging**: Uber Zap-based structured logging with singleton pattern (`pkg/logging`)
- **Configuration System**: Viper-based multi-source configuration with validation (`pkg/config`)
- **Backend Registry**: Dynamic AI backend registration with health status tracking (`internal/ai/core/registry.go`)
- **Health Checker**: Periodic backend health monitoring with exponential backoff (`internal/ai/core/healthchecker.go`)
- **Tool Registry**: LangChain-compatible tool registration with OpenAI schema generation (`internal/ai/tools/`)
- **Message Handler**: Singleton message processing orchestration (`internal/ai/msghandler/`)
- **Notifier**: Chat-specific typing notification management (`internal/ai/notifier/`)
- **Queue Pool System**: Chat-isolated dual-queue management with activity tracking (`internal/queuepool/`)
- **Test Infrastructure**: Comprehensive mocks, factories, and error testing utilities (`tests/`)
- **MCP Integration**: Model Context Protocol servers for filesystem, git, sequential thinking (`internal/ai/tools/mcpintegration/`)
- **Aletheia Agent**: Multi-pass answer verification system (`internal/ai/agents/aletheia/`)
- **Agent System**: Delegatable subagents with skill context (`internal/ai/agents/`, `internal/ai/tools/delegatetask/`)

### Architecture Patterns

| Pattern | Location | Description |
|---------|----------|-------------|
| **Singleton** | Multiple | Global services via `sync.Once` (logging, config, registry, queue pool, health checker, notifier) |
| **Registry** | `internal/ai/core/`, `internal/ai/tools/` | Dynamic registration with thread-safe operations |
| **Worker Pool** | `internal/ai/worker/supervisor.go` | Pond-based concurrent processing with restart policies |
| **Consumer** | `internal/ai/worker/consumer.go` | Queue → Storage → AI → Response pipeline |
| **Repository** | `internal/repository/` | Data storage abstraction (BoltDB, ChromaDB, Memgraph) |
| **Factory** | `tests/unit/factories/`, `internal/ai/tools/` | Test data generation, deferred tool creation |
| **Message Handler** | `internal/ai/msghandler/` | Specialized handlers for immediate, reply, accumulation responses |
| **MCP Integration** | `internal/ai/tools/mcpintegration/` | Model Context Protocol client registry |
| **Agent Loader** | `internal/ai/agents/loader.go` | Two-layer agent loading (metadata cache + on-demand content) |

---

## Project Structure

```text
tg-harness/
├── cmd/                              # Application entry points
│   └── main.go                       # Main entry point (Cobra CLI)
│
├── pkg/                              # Public reusable packages
│   ├── config/                       # Configuration (Viper-based)
│   │   ├── config.go                 # Multi-source config loading
│   │   ├── langchain.go              # LangChain settings
│   │   └── README.md                 # Configuration guide
│   ├── goldmark-tgmd/                # Telegram Markdown rendering
│   ├── lightweight-agent/            # Stateless AI agent with recursive tool calling
│   │   └── doc.go                    # Agent documentation
│   ├── logging/                      # Structured logging (Uber Zap)
│   │   └── logger.go                 # Singleton with fluent interface
│   └── utils/                        # Utility functions
│
├── internal/                         # Private application packages
│   ├── ai/                           # AI processing architecture
│   │   ├── agents/                   # AI agent implementations
│   │   │   ├── doc.go                # Package documentation
│   │   │   ├── loader.go             # Agent discovery and loading
│   │   │   ├── types.go              # Agent types and registry
│   │   │   ├── helpers.go            # FormatAgentsMetadata helper
│   │   │   └── aletheia/             # Multi-agent verification system
│   │   │       ├── doc.go            # Package documentation
│   │   │       └── README.md         # Aletheia architecture
│   │   ├── core/                     # AI core interfaces and registry
│   │   │   ├── registry.go           # Backend registry (singleton)
│   │   │   ├── fillregistry.go       # Registry initialization
│   │   │   ├── healthchecker.go      # Health monitoring (singleton)
│   │   │   └── models.go             # AI model definitions
│   │   ├── msghandler/               # Message processing handlers
│   │   │   ├── doc.go                # Usage patterns
│   │   │   ├── examples_test.go      # Example patterns
│   │   │   └── handlers.go           # AI message processing
│   │   ├── skills/                   # Skill loading system
│   │   │   ├── loader.go             # Skill discovery and loading
│   │   │   └── types.go              # Skill types
│   │   ├── tools/                    # LangChain tool integration
│   │   │   ├── langchain_integration.go  # Tool registry & executor
│   │   │   ├── README.md             # Tools documentation
│   │   │   ├── delegatetask/         # Agent tool for subagent delegation
│   │   │   ├── contextcompaction/    # Context compaction tools
│   │   │   ├── imagegeneration/      # Image generation tools
│   │   │   ├── mcpintegration/       # MCP integration (registry.go)
│   │   │   ├── memorygraph/          # Knowledge graph operations
│   │   │   ├── sequentialthinking/   # Sequential thinking tool
│   │   │   └── thinkingtool/         # Thinking tool implementations
│   │   ├── worker/                   # Worker pool for AI processing
│   │   │   ├── supervisor.go         # Worker lifecycle (pond-based)
│   │   │   └── consumer.go           # MessageRuler consumer
│   │   ├── notifier/                 # Typing notification service
│   │   └── requeststate/             # Request-scoped state management
│   │
│   ├── bot/                          # Telegram bot (Telebot v4)
│   ├── cmd/                          # Internal CLI commands
│   ├── models/                       # PROTECTED - Core interfaces
│   │   ├── models.go                 # Repository, ContextBucket interfaces
│   │   └── README.md                 # Models architecture
│   ├── queuepool/                    # Concurrent queue management
│   │   └── queuepool.go              # Chat-specific dual-queue system
│   ├── repository/                   # Data persistence layer
│   │   └── bboltstor/                # BoltDB implementation
│   ├── testing/                      # Testing utilities
│   │   ├── httprr/                   # HTTP request/response recording
│   │   └── httputil/                 # HTTP testing utilities
│   └── tgrouter/                     # Telegram message routing
│       ├── router.go                 # Main router
│       └── queue_integration.go      # Queue integration
│
├── agents/                           # Agent definition files (markdown)
│   └── *.md                          # Agent files with YAML frontmatter
│
├── tests/                            # Test infrastructure
│   ├── test_config.go                # Test configuration
│   ├── test_helpers.go               # Common helpers
│   └── unit/                         # Unit tests
│       ├── errors/                   # Error scenario testing
│       ├── factories/                # Test data factories
│       │   └── message_factory.go    # Message generation
│       └── mocks/                    # Mock implementations
│           ├── openai_mock.go        # OpenAI API mock
│           ├── repository_mock.go    # Repository mock
│           ├── telegram_mock.go      # Telegram API mock
│           └── queue_mock.go         # Queue system mock
│
├── config-template.yaml              # Production config template
├── go.mod                            # Go module definition
└── go.sum                            # Dependency checksums
```

---

## Key Architecture Components

### AI Processing Pipeline (`internal/ai/`)

**Reply Message Workflow:**
1. **Accumulation Retrieval** - Fetch accumulated messages from storage
2. **AI Summarization** - Generate concise summary using LangChain
3. **Context Injection** - Inject summary via Message.Instructions field
4. **Response Generation** - Delegate to immediate response with enhanced context
5. **Cleanup** - Clear accumulation bucket (non-blocking)

**Features:**
- Context injection and AI summarization for reply/mention messages
- Graceful fallback to immediate response if context injection fails
- Message type routing for private, reply, and mention messages
- Agent metadata injected into system prompt for subagent discovery

### Message Flow Architecture

```
Telegram → tgrouter → queuepool (chat-isolated) → worker/consumer → msghandler → AI Backend → Response
```

- **Queue Pool**: Chat-isolated dual-queue system with activity tracking
- **Worker Pool**: Pond-based concurrent processing with supervisor lifecycle
- **Consumer Pattern**: MessageRuler orchestrates Queue → Storage → AI → Response

### Enterprise Infrastructure

- **Singleton Services**: All global services use `sync.Once` for thread-safe initialization
- **Thread-Safe Registries**: `sync.RWMutex` protected maps for backend/tool registration
- **Structured Logging**: Fluent interface with typed field methods (`.WithString()`, `.WithInt()`, `.WithError()`)

---

## Coding Conventions

### Package-Level Logger
```go
var log = logging.GetLogger()

log.WithString("key", "value").
    WithInt("chatID", 123).
    WithError(err).
    Info("message")
```

### Singleton Pattern
```go
var defaultInstance *Type
var once sync.Once

func GetInstance() *Type {
    once.Do(func() {
        defaultInstance = &Type{...}
    })
    return defaultInstance
}
```

### Custom Error Types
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

### Testing with Testify
```go
func TestFeature(t *testing.T) {
    t.Run("scenario description", func(t *testing.T) {
        // Arrange
        registry := &BackendRegistry{...}

        // Act
        err := registry.RegisterBackend(...)

        // Assert
        assert.NoError(t, err)
        assert.NotNil(t, backend)
    })
}
```

---

## Context Preservation Rules (CRITICAL)

**Read implementation guides for understanding and orchestration, then delegate implementation to specialized agents via Agent tool.** Pass ALL necessary context AND link to implementation plan to the subagent.

### Key Documentation Files (agents read when needed)

- `internal/models/README.md` - Core data structures (PROTECTED)
- `internal/ai/msghandler/doc.go` - Message handler usage patterns
- `internal/ai/tools/README.md` - LangChain tool integration
- `internal/ai/agents/doc.go` - Agent system documentation
- `internal/ai/agents/aletheia/README.md` - Aletheia multi-agent system
- `pkg/config/README.md` - Configuration system guide
- `pkg/lightweight-agent/doc.go` - Stateless agent documentation
- `pkg/logging/logger.go` - Logging interface and patterns
- `internal/queuepool/queuepool.go` - Queue system documentation

---

## Protected Packages

### `internal/models/` - STRICTLY PROHIBITED TO MODIFY

**Contains:** `Repository`, `ContextBucket`, `Message`, `Carriage` - core interfaces and data structures.

**Policy:** Changes require full architectural review via `solution-architect` agent.

---

## Important

- ALL instructions within this document MUST BE FOLLOWED (not optional unless stated)
- ASK FOR CLARIFICATION if uncertain about anything
- DO NOT edit more code than necessary
- DO NOT WASTE TOKENS - be succinct and concise
- NEVER pass nil Context - use `context.TODO()` if unsure

### BoltDB Bucket Naming Convention (CRITICAL)

**Chat buckets MUST use the EXACT Telegram ID as the bucket name - NO PREFIXES!**

```go
// CORRECT - Direct Telegram ID
bucketName := fmt.Sprintf("%d", chatID)  // "123456789"

// WRONG - Never add prefixes to chat buckets
bucketName := fmt.Sprintf("chat_%d", chatID)  // "chat_123456789" - FORBIDDEN!
bucketName := fmt.Sprintf("user_%d", chatID)  // "user_123456789" - FORBIDDEN!
```

**Why this matters:**
- All features (chat history, cron runs, context) share the SAME bucket namespace
- Using prefixes creates orphan buckets that break cross-feature compatibility
- Prefixes are ONLY allowed for NESTED buckets inside a chat bucket (e.g., `ctxA`, `ctxB`, `runs`)

**Example bucket structure:**
```
123456789/          <- Chat bucket = exact Telegram ID
├── ctxA/           <- Nested bucket (prefix OK inside)
├── ctxB/           <- Nested bucket (prefix OK inside)
└── runs/           <- Nested bucket (prefix OK inside)
```

### Local langchaingo Fork

The project uses a **custom fork** of `github.com/tmc/langchaingo` with local fixes:

```go
// go.mod
replace github.com/tmc/langchaingo => ../langchaingo
```

**Implications:**
- Changes to LangChain integration should consider the fork may have different behavior than upstream
- The fork is located at `../langchaingo` (relative to the repository)
- When debugging LangChain-related issues, check the fork's implementation first

#### Fork Customizations for ReasoningContent

The fork includes critical changes for **reasoning model support** (DeepSeek Reasoner, OpenAI o1, etc.):

| File | Change | Purpose |
|------|--------|---------|
| `llms/generatecontent.go:17` | `ReasoningContent string` field | Stores thinking/reasoning content in `MessageContent` |
| `llms/chat_messages.go:68` | `ReasoningContent` field in `ChatMessage` | API response parsing |
| `llms/openai/openaillm.go:148-158` | Conditional `ReasoningContent` handling | Sends reasoning to API when needed |
| `llms/openai/internal/openaiclient/chat.go` | `reasoning_content` JSON fields | Streaming response handling |

**Key Behavior:**
- `ReasoningContent` is stored as a **separate field** on `MessageContent`, NOT in `Parts`
- When `llms.WithReturnThinking(true)` is set, `ReasoningContent` is included in API requests
- For assistant messages with `ToolCalls`, `ReasoningContent` MUST be preserved in history

---

## History & Tool Calls Architecture Pattern (CRITICAL)

### Overview

Many LLM providers (DeepSeek, OpenAI o1, Anthropic extended thinking) have **strict requirements** for message history when tool calls are involved. Violating these requirements causes API errors.

### Provider Requirements

| Provider | Requirement | Error if Violated |
|----------|-------------|-------------------|
| **DeepSeek Reasoner** | `reasoning_content` REQUIRED in assistant messages with `tool_calls` | `400: Missing reasoning_content field` |
| **OpenAI o1** | Tool calls require specific message sequencing | API rejection |
| **Anthropic** | Extended thinking has similar requirements | API rejection |

### Correct History Flow for Tool Calls

```
MESSAGE HISTORY SEQUENCE
================================================================================

 [0] SystemMessage {Role: System, Parts: [TextPart]}
 [1] HumanMessage {Role: Human, Parts: [TextPart]}
 [2] AssistantMessage {Role: AI, Parts: [ToolCall], ReasoningContent: "..."}
     MUST include ReasoningContent if model returned it
 [3] ToolMessage {Role: Tool, Parts: [ToolCallResponse]}
     MUST follow each ToolCall with ToolCallResponse
 [4] AssistantMessage {Role: AI, Parts: [TextPart]}
     Final response (no tool calls)

================================================================================
```

### Common Mistakes

1. **Duplicate Assistant Messages**
   ```
   [AI+ToolCalls] -> [AI+ToolCalls (DUP)] -> [Tool Response]  WRONG
   ```
   Error: `insufficient tool messages following tool_calls message`

2. **Missing Tool Response**
   ```
   [AI+ToolCalls] -> [Human Message]  WRONG
   ```
   Error: `assistant message with tool_calls must be followed by tool messages`

3. **Missing ReasoningContent for Tool Calls**
   ```
   [AI+ToolCalls, ReasoningContent=""] -> API  WRONG for DeepSeek
   ```
   Error: `Missing reasoning_content field in assistant message`

### Correct Implementation Pattern

**Reference Implementation:** `pkg/lightweight-agent/` and `internal/ai/msghandler/handlers.go`

```go
// CORRECT: Single append point for each response type
func (a *Agent) Execute(ctx context.Context, history *[]llms.MessageContent, llmOpts ...llms.CallOption) {
    // 1. Initial LLM call
    firstResp, _ := a.llm.GenerateContent(ctx, *history, llmOpts...)

    // 2. Enter tool loop (handles tool-calling responses)
    finalResp, _ := a.toolLoop(ctx, history, firstResp, llmOpts, 0)

    // 3. Append FINAL response (no tool calls) AFTER tool loop completes
    appendAssistantMessage(history, finalResp)
}

func (a *Agent) toolLoop(ctx context.Context, history *[]llms.MessageContent, resp *llms.ContentResponse, ...) {
    // Early exit if no tool calls - DON'T append here, let Execute() handle it
    if len(resp.Choices[0].ToolCalls) == 0 {
        return resp, nil
    }

    // Append assistant message WITH tool calls (intermediate response)
    appendAssistantMessage(history, resp)  // Includes ReasoningContent!

    // Execute tools (appends tool responses)
    executeToolCalls(ctx, a.executor, resp.Choices[0].ToolCalls, history)

    // Next LLM call
    nextResp, _ := a.llm.GenerateContent(ctx, *history, llmOpts...)

    // Recurse if more tool calls, otherwise return (Execute will append)
    if len(nextResp.Choices[0].ToolCalls) > 0 {
        return a.toolLoop(ctx, history, nextResp, llmOpts, depth+1)
    }
    return nextResp, nil
}
```

### appendAssistantMessage Implementation

```go
func appendAssistantMessage(history *[]llms.MessageContent, resp *llms.ContentResponse) {
    choice := resp.Choices[0]

    // Build parts: content + tool calls
    parts := []llms.ContentPart{}
    if choice.Content != "" {
        parts = append(parts, llms.TextContent{Text: choice.Content})
    }
    for _, tc := range choice.ToolCalls {
        parts = append(parts, tc)  // ToolCall as ContentPart
    }

    msg := llms.MessageContent{
        Role:  llms.ChatMessageTypeAI,
        Parts: parts,
    }

    // CRITICAL: Preserve ReasoningContent as separate field
    if choice.ReasoningContent != "" {
        msg.ReasoningContent = choice.ReasoningContent
    }

    *history = append(*history, msg)
}
```

### Key Rules

1. **Each assistant message appended exactly ONCE**
   - Tool-calling responses -> appended in tool loop BEFORE tool execution
   - Final non-tool response -> appended AFTER tool loop exits

2. **Tool responses immediately follow their tool calls**
   - `executeToolCalls` appends one `ToolMessage` per `ToolCall`

3. **ReasoningContent preserved for tool-calling messages**
   - Required by DeepSeek, recommended for all reasoning models

4. **History passed by pointer for in-place mutation**
   - Avoids copying large histories
   - All functions see the same underlying slice

### When Adding New Tool-Calling Code

Always follow this checklist:

- [ ] Assistant messages with tool calls are appended BEFORE executing tools
- [ ] Final responses (no tool calls) are appended AFTER tool loop completes
- [ ] `ReasoningContent` is preserved when present in response
- [ ] Tool responses use `llms.ChatMessageTypeTool` role with `ToolCallResponse`
- [ ] Each `ToolCall` gets exactly one `ToolCallResponse` with matching `ToolCallID`

---

## Hints - Delegation-First Approach

**CRITICAL: NEVER implement directly** - Always delegate via Agent tool to preserve context.

| Task | Delegate to | Via |
|------|-------------|-----|
| Implementation | `go-expert-developer` | `Agent` tool |
| Code review | `code-review` | `Agent` tool |
| Architecture exploration | `Explore` | `Agent` tool |
| Planning/design | `solution-architect` | `Agent` tool |
| Debugging | `deep-debugger` | `Agent` tool |
| Refactoring | `refactorer` | `Agent` tool |
| Evaluation | `agent-critic` | `Agent` tool |

**Other resources:**
- Use `context7` MCP for library docs
- Use `sequentialthinking` MCP for complex problem-solving

---

## Workflow: Context-Length Aware Multi-Phase Delegation

### Phase 1: Discovery (Explore Agent)
```bash
Agent(subagent_type="Explore",
     prompt="Identify packages needing changes for: [task]
             DO NOT read file contents.
             Only: 1) Check directory structure
                   2) Read package godoc comments
                   3) List impacted files
             Output: Package list with impact reason")
```

### Phase 2: Planning (solution-architect)
```bash
Agent(subagent_type="solution-architect",
     prompt="Design implementation for: [task]
             Impacted packages: [from Phase 1]
             Read only relevant README/doc.go files
             Output: Structured approach with file-level changes")
```

### Phase 3: Implementation by Package (go-expert-developer)
**Split implementation by package, NOT one large call:**

```bash
# Agent 1: Core changes only
Agent(subagent_type="go-expert-developer",
     prompt="[task] - internal/ai/core/ changes
             READ ONLY: internal/ai/core/*.go
             DO NOT read: backends/, worker/, msghandler/, tools/")

# Agent 2: Handler changes only
Agent(subagent_type="go-expert-developer",
     prompt="[task] - internal/ai/msghandler/ changes
             READ ONLY: internal/ai/msghandler/*.go, internal/models/*.go
             DO NOT read: tools/, worker/")

# Agent 3: Tests only
Agent(subagent_type="go-expert-developer",
     prompt="[task] - test implementation
             READ ONLY: tests/unit/mocks/*.go, tests/unit/factories/*.go
             Follow existing test patterns")
```

### Phase 4: Review (code-review)
```bash
Agent(subagent_type="code-review",
     prompt="Review changes for [task]
             Focus on: changed files from Phase 3
             Check: Go conventions, error handling, race conditions")
```

### Phase 5: Evaluation (agent-critic)
```bash
Agent(subagent_type="agent-critic",
     prompt="Evaluate implementation quality for [task]
             Changed files: [list from Phase 3]
             Note: No metrics/monitoring/performance tests needed")
```

### File-Level Scoping Rules

| Working On | Read Only | Never Read |
|------------|-----------|------------|
| `internal/ai/core/` | `internal/ai/core/*.go` | `backends/`, `worker/`, `msghandler/`, `tools/` |
| `internal/ai/msghandler/` | `internal/ai/msghandler/*.go`, `internal/models/*.go` | `tools/`, `worker/` |
| `internal/ai/tools/` | `internal/ai/tools/*.go` | `msghandler/`, `worker/`, `backends/` |
| `internal/queuepool/` | `internal/queuepool/*.go` | `ai/`, `bot/`, `repository/` |
| `pkg/config/` | `pkg/config/*.go`, `go.mod` | All of `internal/` |
| `tests/` | `tests/**/*.go` | Implementation code |

---

## Agent Tool

The Agent tool enables spawning specialized subagents with configurable system prompts and skill context.

### Tool Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `subagent_type` | string | No | Agent name to load. Empty = default prompt. |

### Behavior

1. **Empty `subagent_type`**: Uses default hardcoded system prompt
2. **Valid agent name**: Loads agent content from `agents/{name}.md` as system prompt
3. **Non-existent agent**: Logs warning, falls back to default prompt
4. **Skills injection**: Agent's specified skills are injected as system messages
5. **Available skills**: `<available_skills>` block is ALWAYS included if skills exist

### Agent File Format

Agent files are markdown files in the `agents/` directory:

```markdown
---
name: my-agent
description: What this agent does
skills:
  - skill1
  - skill2
---

# Agent System Prompt

Your instructions to the subagent go here.
```

**Frontmatter fields:**
- `name` (required): Must match pattern `^[a-z][a-z0-9-]*$`
- `description` (required): Brief description for logging/metadata
- `skills` (optional): YAML list or comma-separated string of skill names

### Usage Examples

```
// Default agent (no specific type)
{"subagent_type": ""}

// Specific agent
{"subagent_type": "code-reviewer"}

// Non-existent agent (falls back to default with warning)
{"subagent_type": "unknown-agent"}
```

### Key Files

| File | Purpose |
|------|---------|
| `internal/ai/tools/delegatetask/delegatetask.go` | Tool implementation |
| `internal/ai/agents/loader.go` | Agent loading from markdown |
| `internal/ai/agents/helpers.go` | FormatAgentsMetadata helper |
| `agents/*.md` | Agent definition files |

### Constraints

- Subagents do NOT see other agents (FR-11)
- Agent tool is excluded from subagent tools (prevents recursive spawning)
- Skills not found are logged as warnings, not errors (FR-8)
- Agent names must match `^[a-z][a-z0-9-]*$` pattern (FR-12)
