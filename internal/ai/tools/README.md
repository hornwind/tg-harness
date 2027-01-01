# Tools Package

The `tools` package provides LangChain tool integration for entity management operations. This package implements the LangChain tool interface with OpenAI function calling support, enabling AI agents to perform operations through natural language tool calls.

## Delegating from a tool round

The registered `delegate_task` exposes the schema. Execution requires an authorized caller and its restricted executor. A fork snapshots the exact submitted prefix before the current tool block and inherits the ordered declarations, backend, sampling and reasoning replay. Missing or empty history falls back to isolated routing. Invalid history fails before submission. Both modes enforce inherited permissions, including deferred targets. The default `delegate_task.max_depth` of 1 prevents further delegation by a child. Zero disables delegation. Orchestration requires isolation and counts nested dispatches against the same session cap.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Tool Interface](#tool-interface)
- [Tool Registration](#tool-registration)
- [Tool Execution](#tool-execution)
- [Available Tools](#available-tools)
- [Embedded Shell Tools](#embedded-shell-tools)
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

Native feature tools such as filesystem and shell are constructed behind their feature switches in `ToolExecutor.initializeTools`; the embedded shell package owns its service, host and CRI executors, CRI client/streaming, workload lifecycle, output capture, filters, and thin `LangChainTool` adapters.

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

Native shell tools use a feature-gated direct registration path in `ToolExecutor.initializeTools`: when `shell.enabled` is false, nothing is constructed, connected, probed, pruned, prewarmed, or registered; when true, exactly `execute_command` and `shell_info` are registered after named-environment snapshot resolution, with the filesystem accessibility predicate and bot-ID provider supplied by the executor. In enabled CRI mode startup synchronously prepares and prunes once, logs preparation failures and continues with tools registered so the next authorized valid command retries its environment, and starts opted-in prewarm in the background. Registration failure rolls back the partial shell registration and closes the service; `ToolExecutor.Close` closes the stored shell service. See [Embedded Shell Tools](#embedded-shell-tools).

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
- Enabling registers only the main-facing `image_generation` tool. The image agent tries the `image-generation` definition's `model` purpose, then purpose `vision`, then the backend named `default`. The call returns a configuration error before starting a run if selection fails or the selected backend has no model client.
- The nested section supplies `type`, `endpoint`, `api_key`, `model`, and `prompt_extend`. The flat `images_dir` setting remains the generated-image output directory, with the `/tmp/generated_images` executor fallback; reference local paths always scope to `./images`.
- For `openai`, the endpoint is the API base URL and the SDK appends `/images/generations`. For `dashscope`, the endpoint is the full generation URL used verbatim, for example `https://ap-southeast-1.maas.qwencloudapi.com/api/v1/services/aigc/multimodal-generation/generation`. DashScope requires an HTTPS endpoint and a non-empty API key.
- Startup configuration validation owns enabled-and-incomplete failures. The executor does not duplicate or weaken it.
- Both provider transports live inside `internal/ai/tools/imagegeneration` behind the tool interface: the OpenAI SDK and the hand-written DashScope `net/http` adapter do not spread outside the package. The package README records the policy exception.
- Reference URL fetching reuses `vision_fetch_user_agent` and `vision_fetch_timeout_seconds`; no new configuration keys are introduced.

The call validates the input structure, loads the `image-generation` definition through the standard loader, selects its backend, acquires the per-chat gate lease, and starts the background run before returning acceptance. The definition load reads the Markdown file in the calling turn when the definition is present. The image agent uses its body as the system prompt and falls back to the built-in prompt when the definition is unavailable or the body is blank.

The background run prepares references before submitting the lightweight agent to the shared pool. It checks local paths against symlink-resolved `./images`, uses SSRF-guarded URL fetching, validates JPEG/PNG/WebP, and downsizes large images to two megapixels. Reference reads have no byte cap. The selected image-agent endpoint receives the prepared images, including when it is the endpoint named `default`. Configure an endpoint that accepts image inputs for requests with references. The text-to-image provider receives the agent's text prompt and generation parameters. The prompt can describe details from the reference images.

The image-agent run uses a 20-minute cooperative deadline and a shared budget of three attempts, including the initial pass, nudges after text answers without acceptance, and immediate generation errors. Its tools are `image_generation_tool`, `sequentialthinking`, and `context_status`. Once the raw tool accepts the request, it takes over the lease and runs one provider attempt with its own 30-minute request timeout. It saves images under chat-unique names and queues the output before writing the success history note. Reference preparation, exhausted attempts, agent runtime, and provider delivery failures after acceptance are logged and recorded as assistant-role history notices. There is no separate error message to the user or health check for the generator.

Only the main conversation and successful `delegate_task` forks can call `image_generation` when enabled. The fork uses the same asynchronous pipeline and per-chat gate as the main conversation. Orchestration, isolated delegation (including fork requests that fall back to isolated mode), cron, Wiki, Aletheia role toolsets, and reply and compaction summarization exclude the tool. The image agent's executor alone can call the private `image_generation_tool`.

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
- Every Call requires an explicitly present execution scope and a trusted nonzero chat ID; an absent scope marker is not main. The main and dreaming scopes are always accepted; the subagent-leaf and orchestrator scopes are accepted only with the host-trusted grant that `delegate_task` and the orchestrator stamp when `graph_memory.allow_delegated` is true (default false). Cron, wiki and Aletheia role executions are rejected even where a schema is visible
- Tool descriptions state mechanics, caps, and honest result limits; they never tell the character when to recall or write
- Byte caps bound input size; results serialize as complete JSON envelopes under the configured encoded-byte budget

This package is distinct from the legacy `memorygraph` package above, which this feature does not change.

**Contracts and operations:** see `features/graph-tools/README.md`; configuration keys and defaults are documented in `pkg/config/README.md`.

Native shell tools (`execute_command`, `shell_info`) are a separate opt-in feature documented in [Embedded Shell Tools](#embedded-shell-tools).

### 5. Aletheia Solve/Verify Tool (`aletheia`)

The `aletheia` tool lives in `internal/ai/tools/aletheia` and adapts the graph-backed solver in `pkg/aletheia` to the tool registry. It is registered only when `aletheia.enabled` is true. `Call` validates a JSON object (`problem`, optional `context`, `criteria`, `candidate`, and `mode` of `solve` or `verify`), enforces one active job per chat, returns an acknowledgment once, and runs the solver in a background job whose deadline is `aletheia.timeout`. Exactly one terminal message is offered to the chat's `Inputs` queue: domain outcomes use `MsgTypeReply` (approved candidate content; `Verification (<verdict>): <feedback>` for verify outcomes; the solver explanation for `Unsolved`/`Inconclusive`/`Rejected`/`Exhausted`), and technical failures use a sanitized `MsgTypeIntervalResponse`; no attempt footer, draft, reasoning, raw error, or archive path is delivered.

Each role resolves the live registered tools through an explicit tool source and skips `aletheia`, `image_generation`, `send_message`, `send_sticker`, and the 9 graph-memory tools before lookup. Role declarations are identical, `Toolset.Catalog` stays empty, and a restricted raw-string executor refuses undeclared names before dispatch while preserving raw string results; the executor is wrapped once with `delegatetask.NewExecutionExecutor` so round binding remains visible. Role job contexts carry leaf scope with any graph-tools grant withdrawn. Each role runs mandatory fresh compaction using the shared `orchestrator.compaction` policy independent of the compaction switches, and requires a non-blank archive directory. On executor close, admission and delivery close, active jobs are canceled and joined up to a 10-second drain before shell/MCP close. Logs use component `aletheia` and omit prompts, candidates, and tool payloads. See [tools and agents](../../../docs/tools-and-agents.md#aletheia-verification).

## Embedded Shell Tools

The `internal/ai/tools/shell` package implements the native `execute_command` and `shell_info` tools behind the disabled-by-default `shell.enabled` switch. Configuration resolves into an immutable named-environment snapshot (`config.ShellSnapshot`: `default_environment`, per-environment effective settings, and optional global `cri` settings); one executor per environment shares a single CRI client when the global block exists. The canonical YAML shape is the [Combined configuration example](../../../docs/configuration.md#combined-configuration-example) in the [configuration reference](../../../docs/configuration.md#shell); the [template](../../../config-template.yaml) documents the same keys and defaults, and the filter contract is the [Command filter interface](shell/filter.go). The package contains the shared shell service, validated request/filter chain, `mvdan.cc/sh/v3/syntax` parsing, shared output capture, host executor, per-environment CRI executors, CRI gRPC client, loopback streaming executor, workload model/hash/provisioning, CRI lifecycle/recovery/probe, POSIX launcher, read-only overview/detail info assembly, prune/storage attribution, and two stateless adapters.

### Registration and startup

- Registration is gated on the raw `shell.enabled` flag. While disabled, no shell service is constructed, no filesystem predicate or bot-ID dependency is required, no gRPC connection, image call, discovery, prune, prewarm, probe, or tool registration occurs, and malformed shell fields are ignored. Changing `enabled`, `default_environment`, `environments`, or `cri` requires a restart.
- When enabled, `ToolExecutor.initializeTools` validates the named schema and resolves `ShellConfig.Effective()` into the snapshot, builds one shell service with the filesystem-service predicate (always false when filesystem is disabled) and the bot-ID provider value, and registers exactly `execute_command` and `shell_info` in deterministic order. Config validation and service-construction failures abort registration before tools are constructed, close a constructed shared client once, and do not leave partial registrations. A registration failure removes any already-registered shell name and closes the service before returning the error. A minimal `enabled: true` yields the built-in `host` environment; an explicit `environments` mapping replaces the built-in set; CRI entries require a global `cri` block.
- Both adapters report `HasRequestScopedState() == false`; per-call state is local and the shared service holds immutable snapshot settings plus per-environment executor state. Neither tool is in the `parallel.Substrings` dispatch list. Each `Call` records `metrics.RecordToolCall` with the chat ID from context, tool name, and success/error outcome (chat ID 0 when absent).
- In enabled CRI mode, startup synchronously validates configuration/construction (fatal on failure), creates one shared client, inventories this instance's sandboxes, checks filesystem safeguards, and performs the prune/warning pass before tools become active or prewarm starts. Preparation failures (runtime unavailable, inventory/safeguard/root failure, partial prune, deadline expiry, or missing instance identity) are logged with structured stage/environment/resource identity, and startup continues with both tools registered, host environments usable, prewarm skipped, and prune not retried until restart. The next authorized valid `execute_command` in a CRI environment retries that environment's recovery; unauthorized, malformed, filter-rejected, and unknown-environment calls never recover, and `shell_info` never recovers. There is no automatic host fallback.
- Host environment construction and startup are local no-ops with no CRI initialization. Startup logs per-environment warnings when `runAsUser` is omitted and when seccomp is `Unconfined` (once per startup even if preparation fails). The sandbox always requests `RuntimeDefault` seccomp. `shell_info` is strictly read-only in both host and CRI modes: overview reads configuration only with zero CRI calls; detail discovers only the selected environment without mutation, probe, pull, provision, or prewarm.
- After successful startup preparation, each CRI environment with `cri.prewarm: true` prepares in the background using normal discovery/reuse/creation/readiness; failures log with the environment name and retry on the next valid command in that environment. Environments with `prewarm: false` prepare lazily on first execution. Concurrent prewarm and command execution for one environment coordinate through its lifecycle guard; unrelated environments progress independently. Shutdown cancels prewarm, drains in-flight calls/workers, closes the shared client once, and leaves workloads running.

### Tool contracts, schemas, and results

Tool definitions are static and independent of loaded configuration: no dynamic enums, names, or descriptions. `execute_command` has a JSON object schema with optional `environment` string, required `command` (non-empty string, no NUL), and optional `directory` (non-empty string, no NUL), `timeout` (positive Go duration string no greater than the selected environment's effective timeout; equal or shorter accepted), and `background` (boolean, default false). `shell_info` accepts only optional `environment` string. Both reject unknown fields, duplicate/case-variant keys, null, wrong types, trailing JSON data, blank values, invalid durations, and `timeout` with `background: true` with actionable parameter errors before side effects. `ValidateParameters` provides argument-level parity with `Call` for JSON shape/keys, snapshot-aware environment resolution, and per-environment shell/timeout validation without caller-scope authorization.

Selector resolution runs after authorization and strict decoding, before dialect parsing/filters/directory resolution/timeout validation/workload preparation:

| Selector | `execute_command` | `shell_info` |
| --- | --- | --- |
| Omitted or `""` | Default environment | Overview |
| `"default"` | Default environment | Default environment detail |
| Exact configured name | That environment | That environment detail |
| Anything else | Actionable error | Actionable error |

Unknown names return the same error from both tools with sorted available names and concrete default (`Unknown environment "golang". Available environments: development, host, python. Default: development.`) and never fall back, run a command, or contact CRI. `shell_info` overview returns `default_environment` and `environments` keyed by name with `runtime`, `shell`, configured `working_dir` (empty when unset), optional `description`, and CRI-only `image`; it makes zero CRI calls and does not query images. Detail returns `environment`, optional `description`, `runtime`, `shell`, `working_dir` (effective absolute host resolution for host; configured container working directory for CRI), `timeout`, and `max_output_bytes`; CRI detail adds `image`, `lifetime`, `container_status`, `recreation_pending`, and `mounts`. Mount fields are snake_case: `name`, `host_path` (omitted when empty), `empty_dir` (omitted when false/not emptyDir), `mount_path`, `read_only`, and `filesystem_accessible`; `filesystem_accessible` is computed with the active filesystem service's `ResolvePath` boundary on the host mount root (false when disabled, outside/only a nested allowed root, or `empty_dir`; not proof of OS/namespace/descendant access). The implicit `tg-harness-tmp` mount at `/tmp` is listed when active. Responses omit environment variable names/values, secrets, endpoint/instance identity, image env contents, and Python inventory.

`Call` returns one JSON object string for successful command runs and Go errors for validation/authorization/resolution/filter/launch/infrastructure failures. The resolved `environment` name appears in every successful result:

- `status: "completed"` has `environment`, integer `exit_code`, `stdout`, `stderr`, integer `duration_ms`, `truncated`, and optional `message` only for host `WaitDelay` pipe abandonment after natural exit. A nil streaming result is treated as the runtime's normal-completion report with `exit_code` 0 (including a status-less clean EOF and cri-dockerd's still-running nil return; the public API cannot distinguish them, so this ambiguity is accepted). Typed nonzero-exit errors yield their code; natural 124 and 127 without a launcher marker are completed results.
- `status: "timeout"` has `environment`, `stdout`, `stderr`, `duration_ms`, `truncated`, and explanatory `message`, with no `exit_code`. Host timeout kills the command process group with immediate SIGKILL plus a one-second `WaitDelay`; CRI timeout only cancels the bot wait and stream, and the message states the process may still be running. Caller cancellation returns an actionable error with the same warning. Non-nil post-launch transport/stream/decode failures return unknown-outcome errors without automatic replay.
- `status: "started"` has `environment`, integer `pid`, and `log_file` only.

### Filters, output, and background launcher

After authorization, strict decoding, environment resolution, and argument validation, the command is parsed once with `mvdan.cc/sh/v3/syntax` in the selected environment's configured dialect (`sh` POSIX, `bash` Bash, `zsh` Zsh with experimental parser support; `sh`/`bash` authoritative). The fixed private filter chain runs `backgroundOperatorFilter` then `allowAll`; each filter is a single check receiving trusted context and the validated request and never rewrites or executes it. The mandatory first filter rejects a trailing top-level `&` (including before a trailing comment) and tells the caller to remove it and use `background: true`; quoted/escaped ampersands, `&&`, `2>&1`, heredoc data, `cmd & wait`, and `(cmd &)` pass. There is no command allowlist, filter configuration, priority registry, history, or list tool, and the syntactic rule is a guardrail rather than a sandbox (deliberate detachment and nested interpreters remain possible). Rejection happens before recovery, image pull, log creation, or launch; command text is never rewritten.

Foreground output shares the selected environment's budget (entry override, global `shell.max_output_bytes`, or `32768`); both streams drain to completion while transient capture holds bounded head and tail windows (about three times the budget across both streams). If both fit, both are kept; otherwise a stream at most half the budget is kept fully and the other may use the remainder, or both get half (stdout floor, remainder to stderr). A shortened stream retains floor(allowance/2) beginning bytes and the remainder end bytes around the inline `... [<N> bytes omitted by output limit; redirect output to a file for complete output] ...` marker; the marker is outside the retained budget, truncated is true only for budget shortening, and invalid UTF-8 is replaced in JSON strings while counts use original bytes.

Background launch uses a combined log path, returns PID, log path, and `environment` only, and has no job manager, registry, status query, notification, cleanup, rotation, retention guarantee, or timeout. Host logs are unique owner-only temporary files removed on launch failure; cleanup otherwise follows the system temporary policy. CRI background uses a fixed POSIX launcher script with positional arguments and a per-call 128-bit random marker, creates `/tmp/tg-harness-shell-<32 hex>.log` via a guarded noclobber subshell (`set -C`) that refuses pre-existing files and symlinks without following or truncating them, reports a marker plus fixed log-stage indication and exit 125 on failure, then reopens the just-created path as a dedicated append descriptor for child stdout/stderr with `/dev/null` stdin, prints the child PID, and exits promptly. Another process already sharing that workload's filesystem authority could replace the log path between exclusive creation and this append reopen; v1 accepts that same-workload time-of-check/time-of-use window and provides no stronger cross-chat boundary. A natural 125/127 without a marker is completed. The bot waits under a 30-second control deadline and returns a launch-stage unknown-outcome error without replay when the launcher does not complete with a valid positive PID; an immediately exiting child still reports started. The log path is fixed under `/tmp`, so `/tmp` must be writable in that environment; with a read-only root filesystem, the global `emptyDirRoot` provides an automatic writable `/tmp` mount for that environment when configured (unless an explicit mount path cleans to `/tmp`), otherwise provide writable storage at `/tmp` (for example by bind mounting a writable location at `/tmp`); background logs and workspace files can grow without bound.

### Actor scopes, host versus CRI, and limitations

Both tools enforce one execution-scope allowlist: missing scope or `ScopeMain`, `ScopeSubagentLeaf` (including leaf/fork and Aletheia role executions), `ScopeOrchestrator`, and `ScopeCron` are allowed; `ScopeWiki`, `ScopeDreaming`, `ScopeSummarization`, and unknown/future scopes are denied before argument validation, environment resolution, and any side effect. Unknown scopes are fail-closed at execution only (no schema/discovery exclusion is claimed for them). `ScopeSummarization` is appended to the tool scope enum, stamped at entry to both summarization functions with overwrite semantics that also withdraw any inherited graph-tools grant (a production no-op kept as defense in depth), and excluded from both summarizers' schema lists (`WithoutTools`) and from `toolsearch.ScopeExclusions` alongside Wiki's mirrored exclusion lists. Native names remain eager unless explicitly listed in `tool_search.extra_deferred`. Schema hiding is defense in depth, never the only control. The service authorization seam reserves a future per-chat policy boundary, but v1 implements no per-chat filtering, per-chat containers, chat label on workloads, or per-chat isolation; all authorized surfaces can select any configured environment.

Each host environment executes its configured shell executable resolved on the bot PATH with `-c` and the original command, minimal inherited env (omitted `inheritEnv` defaults to PATH/HOME/LANG/USER/TZ; explicit `[]` inherits none) plus static overrides with no expansion and no other bot env leak, closed stdin, own process group, separate streams, and pre-validated accessible working directory (relative `host.workingDir` resolves against the bot process cwd; a relative per-call `directory` resolves against the effective host working directory; an absolute per-call `directory` is used directly). Multiple host environments are independent entries sharing the host OS and host logs; configuring any explicit mapping removes the built-in host unless a host entry is declared. Host gives commands bot-process OS access, which is why it requires explicit opt-in.

Each CRI environment manages one labeled sandbox and workload container with its own identity and lifecycle; all CRI environments share one CRI client from the global `cri` block. Ownership labels are `app.kubernetes.io/managed-by=tg-harness`, `app.kubernetes.io/component=shell`, `app.kubernetes.io/instance=<instance>`, and `tg-harness.io/environment=<name>` on sandbox and workload container; namespace is `tg-harness`, sandbox metadata name is `<owner>-<environment>`, workload container metadata name is `shell`, and annotations include `tg-harness.io/config-hash`, `tg-harness.io/empty-dir` when managed generations are used, `tg-harness.io/empty-dir-root` for storage attribution, and sandbox `tg-harness.io/sandbox-seccomp: RuntimeDefault`. Effective instance identity is configured `shell.cri.instanceName` or `bot-<bot id>`; missing identity is preparation failure/unavailable/retryable, never `bot-0`. The workload joins the PodSandbox network namespace; no host networking, ports, DNS overrides, firewall/NetworkPolicy, privileged mode, capability additions, `valueFrom`/`envFrom`, probes/lifecycle/devices/AppArmor, `emptyDir` options (`medium`/`sizeLimit`), or hostPath types beyond `Directory`/`DirectoryOrCreate` are mapped.

Seccomp defaults to `RuntimeDefault` for sandbox and workload; per-environment `Localhost` requires a clean absolute `localhostProfile`, and `Unconfined` logs a per-environment startup warning. Security defaults map `allowPrivilegeEscalation: false` to `NoNewPrivs: true`, `readOnlyRootFilesystem: false`, and `capabilities.drop: ["ALL"]` (explicit `[]` drops none); user/group are absent by default (image identity, possibly root; explicit `0` is root; group requires user; omitting `runAsUser` logs a per-environment startup warning; numeric fields reject floats/NaN/Inf rather than coercing). Static per-environment `cri.env` overrides image ENV at creation without expansion or bot env copy. CPU/memory limits default to `1000m`/`1Gi`, explicit `"0"` disables that limit, positive memory sets memory and swap limits equal (disabling extra swap), limits are collective for all workload processes, and enforcement is trusted from CRI without cgroup or Docker inspection (silently ignored limits may go undetected). CRI v1 has no pids limit field and cri-dockerd v0.4.11 does not map one; process limits remain an external systemd/cgroup bound (for example `TasksMax=80%`).

CRI mounts are per environment, passed in configuration order with separate host/container paths and read-only flags, without relabeling or uid/gid mapping; duplicate mount paths are rejected while nested/overlapping paths are accepted with runtime-dependent visibility and hashed as a sorted set. Volumes are named `hostPath` or `emptyDir: {}` sources (exactly one per volume). Only mounted volumes are provisioned during creation/recovery in configuration order (`Directory` requires an existing directory; `DirectoryOrCreate` creates missing directories/parents with 0755 and rejects existing non-directories); unreferenced volumes are validated syntactically but never provisioned. HostPath paths must be clean absolute paths, not `/`, without symlinks or symlinked ancestors, and must not overlap `/`, the CRI runtime endpoint socket path, global `shell.cri.emptyDirRoot`, or that environment's `Localhost` seccomp profile; provisioning rechecks with `os.Lstat` and rejects non-directories. Across all environments the protected-path inventory includes every `hostPath` source, the runtime endpoint socket, and every configured `Localhost` profile, and emptyDir storage is checked for separation from all of them including prefixes awaiting creation. `emptyDir` requires global `shell.cri.emptyDirRoot` as a real mode-0700 directory owned by the bot user; each environment derives a managed parent `tg-harness-<sha256 hex>` from runtime endpoint, instance name, and environment name, each workload gets generation directories with private parents and bind-mounts only `0777` leaves, reuse keeps files, replacement gets fresh directories, and old generations are retired only after confirmed container removal with matching ownership/environment/fingerprint and safe path boundaries, without sweeping after ambiguous errors; disk-backed data has no quota. With `readOnlyRootFilesystem: true` and `emptyDirRoot` set, implicit `tg-harness-tmp` is mounted at `/tmp` for that environment unless an explicit mount path cleans to `/tmp`. Filesystem roots and shell mounts are independent grants. `shell_info` reports `host_path`/`empty_dir`/`mount_path`/`read_only`/`filesystem_accessible` snake_case fields per mount, lists the implicit tmp mount when enabled, and omits env names/values, secrets, endpoint, instance identity, image env contents, and Python inventory. Each container shares the kernel, may run as root, can modify writable binds, and shares workload/network/capacity across all chats that select it; keep the management socket outside all workload mounts.

### CRI transport, config hash, lifecycle, and recovery

CRI management and Exec negotiation use generated `k8s.io/cri-api` clients over plain gRPC on the Unix socket with insecure local transport. Exec streams use loopback-only validated URLs (`http`, loopback IP literal or `localhost`, explicit port, non-empty path, no userinfo; wildcard/non-loopback rejected before dial), reject redirects, and never log, return, or embed session URLs in errors; URL-bearing errors are sanitized. Streaming uses `remotecommand.NewFallbackExecutor` with SPDY primary (`NewSPDYExecutorRejectRedirects`) and WebSocket V5 secondary, falling back only after an observed non-101/non-3xx HTTP upgrade rejection with no 101 response, no output byte, live context, and no URL-policy error. Transport failures without an observed HTTP response (dial/connection refusal, reset, EOF, timeout) return launch-stage errors with loopback guidance without fallback or replay; post-101/post-output failures are terminal unknown-outcome errors without replay. Stream contexts attach a discard klog logger suppressing contextual client-go V(4) logs; package-global klog stays at default verbosity and is not routed, and verbosity is not raised. `ExecSync` is never called (its 16 MiB cap and lack of partial timeout output do not fit the contract), and no Docker CLI, direct Engine SDK, custom protocol, or containerd/CRI-O compatibility is claimed. Docker requires cri-dockerd v0.4.11 with mandatory `--streaming-bind-addr=127.0.0.1` reachable from the bot; the default binds all addresses, and unreachable listeners are diagnosed with bind/reachability guidance without the URL.

Config hash `sha256:<lowercase hex>` (version 2) covers effective per-environment image, command/args, workingDir, sorted static env, effective limits (distinguishing unlimited), security context including seccomp type and localhost profile path, effective `emptyDirRoot` when temporary storage is used, and mounted-only volume/mount configuration; it excludes lifetime, conflict policy, endpoint, instance name, shell name, image pull policy, timeout, output limit, description, prewarm, default selection, other environments, digest itself, runtime metadata, and unreferenced volumes. A stored hash mismatch (including version-1 hashes) marks that environment's workload `outdated` and recreates it, discarding the old writable layer; hashes never select or delete resources and no raw env values enter metadata. Image pull policy (`IfNotPresent` default, `Always`, `Never`) applies at creation/recovery, not reuse; a policy-only change leaves a healthy workload running and applies at the next creation. Lifetime is absolute age from the container CRI start time (default 0 unlimited, no activity reset, no timer/polling); the first authorized valid command in that environment after expiry recreates from its configured image regardless of active work, discarding the writable layer and interrupting processes in that environment while bind-mounted files persist; idle expiry does nothing and `shell_info` reports `expired`/`recreation_pending: true` without renewal. Missing/unusable start timestamp is an operational discovery error. A legacy sandbox lacking the `tg-harness.io/sandbox-seccomp: RuntimeDefault` annotation is treated as unready and replaced.

Conflicts precede ordinary recovery per environment: multiple owned sandboxes for that environment or any container not exactly one expected workload container (four labels plus metadata name `shell`) is a conflict. Default `conflictPolicy: Error` reports with zero deletions; opt-in `Recreate` removes all conflicting sandboxes owned by this instance for that environment including foreign members, then creates one fresh sandbox/workload. `Recreate` evidence collection uses discovery container annotations for one owned sandbox and re-lists containers per sandbox when multiple owned sandboxes exist; a re-list failure logs a warning and still removes the sandbox, leaving unattributable storage to warn/leave. Labels are discovery hints, not authentication or a lock; use distinct instance names for concurrent installations. Recovery discovery runs inside the selected environment's single-flight guard from the start, listing owned sandboxes for that environment including stopped and all containers without state filtering; discovery failures are operational errors proving neither absence nor conflict. Missing resources are created, healthy matching unexpired workloads reused, stopped/outdated/expired workloads recreated, a ready sandbox missing its workload gets one, and an unready sandbox is replaced with its workload; mounted volumes, the emptyDir root, and images are prepared before destructive/creation side effects, partial failures return staged errors for fresh discovery next call, and the bounded probe plus ensure run inside the guard while user-command streaming runs outside it. Fixed internal deadlines are 30 seconds per management/status/Exec-negotiation RPC, 5 minutes for image pull, 15 seconds for stream establishment (also bounded by remaining foreground timeout), 60 seconds per probe attempt, 60 seconds for the startup/ensure attempt, and 30 seconds for background launcher control.

Startup preparation performs one synchronous warning/prune pass before prewarm (see [Startup, pruning, and degradation](../../../docs/configuration.md#startup-pruning-and-degradation)). `shell.cri.pruneUnconfiguredEnvironments: false` (default) warns and leaves unconfigured sandboxes untouched; `true` removes each retired sandbox including foreign members independent of `conflictPolicy`, requires unique non-empty sandbox IDs, attempts all candidates and aggregates failures, never deletes hostPath data, has no rollback, and relies on next-start rediscovery. Missing environment labels or labels outside configured CRI names are retired; a configured host name is retired; explicit host-only config with global `cri` retires all owned sandboxes. Confirmed temporary-directory cleanup failures are logged and follow preparation failure degradation; lost metadata can prevent automatic disk cleanup and logs manual guidance with the original root. Old single-runtime workloads lack `tg-harness.io/environment` and appear unconfigured; old generations lack `tg-harness.io/empty-dir-root` and are left for manual cleanup.

The `shell_info` status matrix is `running`, `expired`, `outdated`, `stopped`, `unready`, `missing`, `conflict`, or `unavailable`; `recreation_pending` is true for `missing`, `unready`, `stopped`, `outdated`, `expired`, and `conflict` under `Recreate`, false for `running`, `conflict` under `Error`, and `unavailable`. `expired` may still be running; missing identity or discovery failure is `unavailable`, never `stopped`. Read-only discovery acquires no guard and performs no mutation, probe, pull, or provisioning.

### Errors, Close, and legacy retirement

All tool errors are self-contained and actionable: after selection they name the concrete environment and stage (config, authorization, resolution, validation, syntax/filter, directory, CRI connect, image, sandbox, workload, stream, probe, launch, conflict/recovery) and recovery action, and unknown post-launch outcomes say so and forbid automatic replay. Errors and logs omit environment values, secrets, runtime endpoint/session URLs, raw command output beyond bounded result fields, and command bodies; per-call logs omit command text/output, and container metadata contains only labels and config-hash/emptyDir annotations. Structured logs record startup preparation/warnings, per-environment prewarm failures, recovery/probe/conflict/removal/expiry stages, prune outcomes, and legacy warnings; there is no separate shell execution history.

`ToolExecutor.Close` calls the stored shell service closer once, which cancels prewarm, drains active calls/workers, and closes the shared CRI gRPC connection while joining any shell close error with MCP client close errors through `errors.Join` without stopping containers/sandboxes or killing host background children; shutdown leaves workloads running for next-start recovery. Reverting or disabling the feature requires restart and operator cleanup by the four labels and original `emptyDirRoot`; no bot-storage persistence exists. Clean up new per-environment sandboxes before rolling back to single-runtime code so old three-label discovery does not see conflicts.

After MCP registration, `ToolExecutor.initializeTools` inspects the registry and, if any registered tool name still carries the legacy external shell prefix, logs one structured warning with sorted names instructing the operator to retire the external MCP shell server and stale tool-search overrides. It never fails initialization or removes tools, runs regardless of whether native shell is enabled, and leaves generic MCP support unchanged. Legacy shell names were removed from production exclusion lists and fixtures with no compatibility aliases; only the single detector literal and its colocated regression/scan test file may contain the legacy prefix.

Automated shell tests use injected fake CRI clients/streams, fake clocks, and real host `sh`/`bash`; they do not prove live CRI negotiation, multi-environment interoperability, loopback reachability, image defaults, cgroup enforcement, or mount behavior. The manual live CRI gate against Docker Engine and cri-dockerd v0.4.11 has not been executed in this environment; no live interoperability is claimed until it is observed. Multi-environment live checks remain pending in the manual acceptance checklist.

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
