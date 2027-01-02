## Project Overview

Enterprise-grade Telegram bot application with AI-powered conversation capabilities. Provides OpenAI/LangChain integration, MCP (Model Context Protocol) support, and Aletheia solve/verify tooling.

Always consult [CODE_STANDARDS.md](CODE_STANDARDS.md) when planning or implementing changes.

---

### Go diagnostics

gopls `unused`/`unusedfunc` hints contradict `.golangci.yml`, which explicitly disables `unused`: dismiss them as false positives, since a symbol may be test-consumed or consumed by a later task. Trust `golangci-lint` plus compiled `go build`/`go vet`/`go test` results. Genuine modern-go hints such as `mapsloop` and `errorsastype` remain actionable.

## Tech Stack

### Core Dependencies

| Category | Library | Version | Purpose |
|----------|---------|---------|---------|
| **Language** | Go | see `go.mod` | Modern language features, enterprise patterns |
| **AI/LLM** | go-openai | v1.41.2 | OpenAI API client |
| **AI/LLM** | langchaingo | in-tree copy | LangChain framework for AI pipelines (`pkg/langchaingo/`, vendored copy of the former local fork; provenance in `pkg/langchaingo/README.md`) |
| **AI/LLM** | mcp-go | v0.43.2 | Model Context Protocol server |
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
- **Aletheia Tool**: Iterative solve/verify tool (`internal/ai/tools/aletheia/`) backed by the graph-based solver (`pkg/aletheia/`)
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

### Required LLM Integration

- **Main Conversation Route**: `internal/ai/msghandler` MUST execute the main turn's initial generation, empty-response retry, and post-tool continuations synchronously on the chat worker, outside `pkg/agentpool`, using a concrete single-generation `pkg/lightweight-agent` agent. These calls inherit the turn context and use the registered backend's `request_timeout`. Pool admission and `agent_pool.task_timeout` apply only to pooled tasks.
- **Shared Agents**: All other application LLM generation, including auxiliary generation inside `msghandler`, tool-free calls, and structured calls, MUST use concrete agents from `pkg/lightweight-agent` through the existing `pkg/agentpool`. If a requirement is unsupported, extend these shared implementations compatibly; do not create task-specific substitutes, custom `Agent`-compatible implementations, or direct feature-level model-call bypasses.
- **Configured Backends**: Backend selection, model, provider, and generation settings MUST come from the existing configuration and configured backend registry. Consume the configured values; do not hardcode backend/model names or generation options, or silently override configured settings in application code.
- **Model API Client**: Model API clients MUST use `pkg/langchaingo`; extend it when needed instead of implementing clients throughout application code. Code may be imported or ported from the original upstream langchaingo only after asking for and receiving user approval, then customized locally.

---

## Key Documentation Files (read as needed)

- `internal/models/README.md` - Core data structures
- `internal/ai/msghandler/doc.go` - Message handler usage patterns
- `internal/ai/tools/README.md` - LangChain tool integration
- `internal/ai/agents/doc.go` - Agent system documentation
- `pkg/aletheia/doc.go` - Aletheia solver API and consumer contract
- `pkg/config/README.md` - Configuration system guide
- `pkg/lightweight-agent/doc.go` - Stateless agent documentation
- `pkg/logging/logger.go` - Logging interface and patterns
- `internal/queuepool/queuepool.go` - Queue system documentation

---

## Important

- ALL instructions within this document MUST BE FOLLOWED (not optional unless stated)
- ASK FOR CLARIFICATION if uncertain about anything
- DO NOT edit more code than necessary
- DO NOT WASTE TOKENS - be succinct and concise
- NEVER pass nil Context - use `context.TODO()` if unsure
- Target the `go.mod` Go version when writing Go. The modern-go skill sometimes reports the version as "unknown" inside subagents; use the go.mod version anyway (`maps.Copy`, `errors.AsType`, and similar) so modern idioms are not missed.

### In-Tree langchaingo Copy

LangChain lives in-tree under `pkg/langchaingo/`. It is a verbatim
copy of the former local fork of `github.com/tmc/langchaingo`; provenance
(fork commit + staged patches) is recorded in `pkg/langchaingo/README.md`.

**Implications:**
- The copy is treated as vendored upstream code: lint-excluded, never restyled
- It may differ in behavior from upstream `github.com/tmc/langchaingo`
- When debugging LangChain-related issues, check `pkg/langchaingo/` first

#### Customizations for ReasoningContent

The copy includes critical changes for **reasoning model support** (DeepSeek Reasoner, OpenAI o1, etc.):

| File | Change | Purpose |
|------|--------|---------|
| `pkg/langchaingo/llms/generatecontent.go:17` | `ReasoningContent string` field | Stores thinking/reasoning content in `MessageContent` |
| `pkg/langchaingo/llms/chat_messages.go:68` | `ReasoningContent` field in `ChatMessage` | API response parsing |
| `pkg/langchaingo/llms/openai/openaillm.go:148-158` | Conditional `ReasoningContent` handling | Sends reasoning to API when needed |
| `pkg/langchaingo/llms/openai/internal/openaiclient/chat.go` | `reasoning_content` JSON fields | Streaming response handling |

**Key Behavior:**
- `ReasoningContent` is stored as a **separate field** on `MessageContent`, NOT in `Parts`
- When `llms.WithReturnThinking(true)` is set, `ReasoningContent` is included in API requests
- For assistant messages with `ToolCalls`, `ReasoningContent` MUST be preserved in history

---

**Other resources:**
- Use `context7` MCP for library docs
- Use `sequentialthinking` MCP for complex problem-solving and multistep reasoning
