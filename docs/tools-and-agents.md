# Tools, agents, and skills

The bot's model uses tools to perform work beyond writing a reply. Ask for the outcome in Telegram; the tool names here help the self-host owner configure and diagnose the capability. Tools are not Telegram slash commands. Start with [usage](usage.md), and use the [configuration reference](configuration.md) for complete settings.

## Availability and discovery

There are three separate questions: whether a tool is registered, whether the model sees its schema immediately, and whether the tool's prerequisites let it run.

- **Eager tools** have their schemas included in the model's ordinary tool list. Most built-ins use this path.
- **Deferred tools** are discovered through `search_tools` and invoked through `call_tool`. This requires `tool_search.enabled: true` and at least one eligible registered tool. It defaults to disabled. The default candidate set includes `mcp_*` tools; `tool_search.extra_deferred` and `tool_search.always_eager` use exact registered names to adjust exposure. Search does not install or enable tools.
- **Conditional registration or execution** still applies. Graph tools need successful graph-memory startup; MCP tools need enabled, reachable servers and successful discovery; Aletheia is registered only when enabled. Core tools such as vision can be registered while their configured backend or service is unavailable.

Deferred discovery respects the execution surface's restrictions. It is not a way for a subagent to recover tools that are reserved for the main conversation. If a desired tool is absent, check startup logs, the relevant feature switch, backend purposes, and external services before changing the prompt.

## Search, analysis, images, and delivery

| Request | Tool | Prerequisite and visible behavior |
|---|---|---|
| Search for information on the public web | `websearch` | Outbound access to DuckDuckGo's HTML search endpoint. Returns titles, snippets, and URLs; it is not a general page reader. No separate search API key is configured for this built-in. |
| Analyze a photo or diagram | `vision_analyze` | A configured model with purpose `vision`, supported image decoding, and a readable local image or reachable HTTP(S) image URL. Returns an answer to a question about the image. |
| Generate an illustration | `image_generation` | Disabled by default. Requires `image_generation.enabled: true` with a valid provider `endpoint` and `model`, a configured backend with purpose `vision` for the image agent, and a writable `images_dir`. Accepts prompt and optional reference images, returns acceptance first, and delivers Telegram photos later if generation succeeds. No health endpoint. |
| Send existing local files | `attach_files` | Files under `attach_files_allowed_dirs`, default `./images`, each smaller than 50 MiB. Valid files accompany the next text reply. |
| Send an intermediate message | `send_message` | Main conversation delivery context. Lets the model send a message during a tool-driven turn. |
| Inspect context usage | `context_status` | Reports the current execution's context observation; usage depends on available provider token information and configured context capacity. |
| Reduce current chat context | `context_compaction` | Main conversation context and summarization backend. Accepts an optional `memoryBlock` for pinned memory. |
| Work through a problem in steps | `sequentialthinking` | Built-in reasoning aid; it is not an independent external verification service. |

For example, `Search the release notes and list three changes with links` can use `websearch` with `query` and optional `max_results` (default 5, clamped to 1–20). Opening full pages requires another suitable tool, such as one supplied by MCP.

For image analysis, `vision_analyze` takes a `question` and exactly one of `image_path` or `image_url`. Telegram image intake already places local image references in the conversation. HTTP image retrieval uses `vision_fetch_user_agent` and `vision_fetch_timeout_seconds`. Vision builds need CGO and libvips; see [deployment](deployment.md).

`image_generation` is disabled by default. The nested `image_generation` section selects a backend with `type: openai` (default) or `type: dashscope` and requires an endpoint and model when enabled, plus an API key (optional for OpenAI local providers; required for DashScope) and prompt-extension switch. For `openai`, the endpoint is the API base URL and the SDK appends `/images/generations`; for `dashscope`, it is the full generation URL used verbatim. DashScope requires an HTTPS endpoint and a non-empty API key.

The main model calls `image_generation` with a required `prompt` and an optional `references` array of at most four images; each reference supplies exactly one of `image_path` (a local path from `<list_of_images>` under `./images`) or `image_url` (an absolute http/https URL). Raw generation parameters (`aspect_ratio`, `n`, `negative_prompt`) are not exposed to the main model, and passing them returns an actionable error asking for those details in `prompt`. A configured backend with purpose `vision` is required for the image agent; without one, the call returns an actionable error before starting work.

The tool returns acceptance immediately without touching references in the calling turn. A background run prepares references asynchronously (symlink-evaluated `./images` containment, SSRF-guarded URL fetch using `vision_fetch_user_agent` and `vision_fetch_timeout_seconds`, JPEG/PNG/WebP validation, two-megapixel resize, no byte cap), then runs the image agent as a concrete `lightweight-agent` task through the shared agent pool. The agent's tool surface is exactly the private raw `image_generation_tool` (not registered in the process tool registry), `sequentialthinking`, and `context_status`. It has three shared attempts (the initial pass plus at most two nudges when the agent answers without calling the generation tool; immediate generation errors also consume attempts). The system prompt is loaded from an operator-provided `agents/image-generation.md` through the standard loader when present, with a built-in default fallback; the repository does not ship this file. If an operator adds it, the loader advertises the definition and `delegate_task` can resolve it, but leaf subagents cannot generate images. Successful images are delivered as Telegram photos with the existing success note. At most one image pipeline runs per chat, but concurrent chats are not globally capped, so provider-side quotas remain the operational spend control. Failures after acceptance (reference preparation, attempt budget, agent runtime, or provider delivery) are logged and recorded only as assistant-role history-only tool notices; the user receives no separate error message. There is no health endpoint.

`attach_files` accepts `files`, an array of local paths. Paths are checked after symlink resolution, and rejected paths are reported individually. Allow only directories whose contents chat users may receive. It does not create a file or grant filesystem read/write tools. Such tools, when needed, must come from an enabled MCP server. See [usage](usage.md) for inbound media limits.

## Task tracking and reminders

`TaskCreate`, `TaskGet`, `TaskList`, and `TaskUpdate` maintain one persistent task list per chat. For example, `Track these three rollout steps and mark the first as in progress` lets the model record work and report status later. A recorded task is bookkeeping; it does not by itself start a worker or schedule a future run. Group members share the chat's list.

`schedule_reminder` creates a one-shot scheduled run. It accepts `delay` (for example `30m`, `2h`, or `3d`), `message`, and optional `run_as_subagent`. The default is `false`; `true` requests a tool-enabled scheduled agent run. A successful tool response identifies the scheduled time and run ID. Delivery requires the cron controller to be enabled and running, so configure `cron_tasks.enabled` before relying on reminders. See [scheduled tasks](scheduled-tasks.md) for scheduling, persistence, execution mode, and failure handling.

## Delegated subagents

Use a subagent for a bounded task whose result the main model needs before answering. For example: `Use a subagent to compare the maintenance risks in these two supplied proposals, then recommend one. Include both proposals in the delegated prompt.`

`delegate_task` requires a self-contained `prompt`, accepts optional `subagent_type`, and accepts optional `fork_context` (default `false`). An agent definition supplies instructions, not a separate provider subscription or dedicated worker pool. The selected model comes from the configured backend registry: purpose `agent`, falling back to the default backend when no agent-purpose backend is configured. Backend configuration also supplies its context capacity and thinking mode.

### Context and results

In ordinary isolated mode the leaf receives the task, selected agent/default instructions, selected agent skills, and shared context-building reminders. It does not inherit the full chat history. Make the task prompt include the facts, paths, constraints, and output needed for the task.

With `fork_context: true`, the bot builds a copy of the current chat context and appends the agent instructions, selected skills, and task. If the chat context cannot be built, it falls back to isolated construction. Forking can expose more conversation to the configured model and use more tokens. It does not create a separate storage or filesystem sandbox. Tools that the leaf is permitted to use can still act on shared resources.

Each leaf is a concrete `pkg/lightweight-agent` agent submitted as an `AgentTask` to the process-wide `pkg/agentpool` manager. `delegate_task` uses `SubmitSync`: the calling model waits for that leaf's completion or caller cancellation. On success, the leaf's text result returns to the calling model, which continues its own turn and composes the user-facing answer. Submission or execution failures return tool errors. This is not a separate Telegram response or a durable background job.

### Shared limits and timeouts

The agent pool is shared across chats and features, not allocated per conversation. During normal configured startup its defaults are:

```yaml
agent_pool:
  max_workers: 32
  queue_size: 32
  non_blocking: true
  task_timeout: "60m"

delegate_task:
  timeout: "70m"
```

`max_workers` bounds concurrently executing pool tasks; `queue_size` bounds queued work. Saturation can reject a submission with a pool-full error. These are process limits, not guarantees that 32 provider requests can run successfully: model rate limits, memory, and other features can constrain throughput. The pool is initialized once from loaded configuration; restart to apply pool changes. The bare pool constructor, used without loaded application configuration, has different queue/submission defaults (100 queued tasks and blocking mode), so do not use those as the deployed bot's defaults.

The pool's timeout is an execution default, and individual callers may override it. `delegate_task.timeout` overrides it for the leaf and also caps the surrounding submission/wait call. Its effective default is 70 minutes. Empty, invalid, or configured values below 60 minutes fall back to 70 minutes; a value such as `90s` does not enforce a 90-second delegation cap. Valid values of 60 minutes or more are used as supplied. Leaves also have a 180-iteration agent-loop cap. Optional leaf history compaction is controlled only by `orchestrator.compaction.leaf_enabled`, which defaults to `false` and is independent of `orchestrator.compaction.enabled`. It applies to `delegate_task` leaves and scheduled `RunAsSubagent` runs, including isolated and fork modes; ordinary cron jobs and Dreaming runs remain unaffected.

When leaf compaction is enabled, each `delegate_task` leaf and scheduled `RunAsSubagent` run receives fresh adaptive session state. A `delegate_task` leaf uses its resolved agent/default backend capacity; a scheduled run keeps cron's default working backend. Both use effective tool declarations, the captured isolated or fork context layout, and the shared `orchestrator.compaction` ratios, reserve, `archive_dir`, and `cleanup_prompt`. Summary generation runs inline on the active pool worker so a single-worker pool cannot deadlock waiting for itself. Summary cleanup candidates are tried in order: configured `summarization` backends, the running backend, then the default backend. **Fallback may send removed conversation text, tool arguments, and tool outputs to another configured endpoint or account.** Archived transcripts can contain sensitive conversation and tool data; files use private permissions in a per-session `0700` subdirectory under `archive_dir`. There is no built-in retention, and owner-managed cleanup must target those nested session directories and allow active sessions to finish before removal. Scheduled subagent compaction keeps the run's default working backend, filtered tool scope, subagent execution guard, request identity, task ID, timeout, and persisted run record.

If an enabled leaf or scheduled subagent run has no file-read tool, it logs a warning because the run cannot read compaction archives back; the archive still remains on disk for the owner. A filesystem tool supplied through MCP whose name contains `read_text_file`, such as `mcp_filesystem_read_text_file`, satisfies this capability. Without such a tool, the run may lose access to archived details after compaction. Ensure the tool's allowed directories include `orchestrator.compaction.archive_dir` if read-back is required.

Cancellation or expiry stops the synchronous wait and propagates through the task context. Running work releases resources when its model/tool execution observes cancellation; cancellation does not roll back external tool side effects or guarantee an immediate worker release. There is no separate per-leaf Telegram cancel command. Background orchestration has its own stop control below.

The same pool also serves Aletheia's generation/verification/revision, vision analysis, wiki queries and compilation, configured cron agent work, graph-memory LLM operations, and Dreaming work when enabled. A busy background feature can therefore delay or reject chat delegation. Telegram's `worker` pool handles chat-turn scheduling separately; increasing it does not increase `agent_pool.max_workers`.

### Leaf tool restrictions

A leaf cannot start nested `delegate_task` or `agent` work, inspect or stop orchestration, invoke `aletheia_solve`, compact the main context, attach files, or call `send_message`. It returns findings to its caller instead. Isolated leaves receive filtered schemas. Forked leaves may see schemas retained for a shared prompt prefix; the execution guard still rejects these restricted calls, except that fork mode may execute the main-facing `image_generation` directly (asynchronous acceptance into the image-agent run, bounded by its per-chat gate). Isolated leaves have no `image_generation` schema entry, and no leaf can reach the private raw `image_generation_tool`, which is absent from the registry.

Graph-memory tools are excluded by default. `graph_memory.allow_delegated: true` permits them on delegated leaf and orchestrator surfaces when graph memory is available; this broadens access to shared graph state, including available mutation tools. It does not remove other leaf restrictions. See [memory](memory.md).

## Background orchestration

For a larger job, ask `Start background research comparing these three supplied options. Return the criteria, evidence, and recommendation.` The `agent` tool takes a complete `prompt` and returns a session identifier immediately. It plans, can dispatch several `delegate_task` leaves in parallel, collects their results, and delivers a final result or failure/stopped message to the chat later.

The orchestration session starts with isolated context; the prompt is its task instruction, so include needed information. It does not automatically inherit the live chat history. Only one session may be active per chat. Its state is in memory rather than a durable resumable job store.

Use natural-language requests to invoke these controls:

| Request | Tool | Scope |
|---|---|---|
| `What is the background research doing?` | `orchestrator_status` | Current chat's session key, elapsed time, dispatch counts, and in-flight prompt summaries. |
| `Stop the background research.` | `orchestrator_stop` | Cancels the current chat's session and its context; the session reports stopping when it handles cancellation. |

These tools take no chat ID argument. They resolve the current chat internally. An active session must finish or be stopped before another starts. Cancellation does not undo work already performed.

`orchestrator.max_subagents` defaults to 48 and caps **total dispatches over the session**, including finished and failed dispatches. It is not 48 concurrent workers. `orchestrator.max_iterations` defaults to 256; zero means unlimited loop iterations. The orchestration agent runs outside the shared pool, while its delegated leaves use that pool. The session has no overall deadline; leaf timeouts, iteration/dispatch limits, explicit stop, or process shutdown limit its work.

The orchestrator can delegate but cannot recursively launch another orchestration session. Its leaves must be isolated: `fork_context: true` is rejected during orchestration. The session cannot use Aletheia, image generation, main-context compaction, file attachment, `send_message`, or its own status/stop controls. Graph tools follow `graph_memory.allow_delegated`.

Session compaction defaults to enabled for orchestration sessions at 75% context-window usage with a 50% target ratio, writing to `./orchestrator_archive`. Unlike the old history-fraction setting, `target_ratio` is the soft fraction of the model context window to keep. Planning uses the selected backend's declared `models[].context_length`; if an automatic reserve cannot fit the configured ratios, startup or session setup logs a warning and corrects the planning reserve, while an explicit invalid reserve is rejected. Archive read-back needs a suitable available file-read tool, such as an MCP filesystem `read_text_file` tool allowed to read the archive directory. Archive files use per-session `0700` subdirectories under `archive_dir`; there is no built-in retention, so owner-managed cleanup must target those nested session directories and allow active sessions to finish before removal. Summary cleanup tries configured summarization backends, then the running session backend, then default; fallback may send removed conversation text, tool arguments, and tool outputs to another configured endpoint or account. These settings are separate from main-chat compaction and from leaf compaction; `enabled` does not control `delegate_task` leaves or scheduled `RunAsSubagent` runs, and `leaf_enabled` does not control orchestration sessions. Aletheia, Wiki compilation, Dreaming, and ordinary cron jobs (non-subagent prompts) do not use these switches. Configure `orchestrator.system_prompt_file` and `orchestrator.rules_dir` for owner-supplied orchestration instructions.

## Agent definitions and skills

`agents_dir` defaults to `./agents`. Agent Markdown files have discovery metadata and an instruction body. The model sees metadata first, and `delegate_task` reads the chosen definition when used. A missing requested definition logs a warning and falls back to default subagent instructions rather than proving the named specialist ran. This checkout includes `dreaming-consolidator` and `dreaming-graph`; it does not bundle a general catalog of research or coding specialists.

For a local specialist, create a Markdown file such as `agents/release-reviewer.md`:

```markdown
---
name: release-reviewer
description: Compare supplied release notes and identify operational risks.
---
Use the supplied release notes. Separate confirmed changes from assumptions.
Return migration risks and questions the owner must resolve.
```

Then ask the bot to delegate with `subagent_type: release-reviewer`. A definition may also list `skills` in its frontmatter. Restart for deterministic discovery after installing definitions; normal compaction also rescans agents and skills.

Skills live at `./skills/<name>/SKILL.md`. `load_skill` loads their full instructions on demand after lightweight metadata discovery; configured `always_loaded_skills` bodies are included when building context. For example:

```markdown
---
name: release-checklist
description: A checklist for reviewing the owner's release notes.
---
Check breaking changes, required migrations, rollback steps, and open questions.
```

Save this as `skills/release-checklist/SKILL.md`, then ask the bot to load `release-checklist`. The repository does not currently include a root `skills/` directory; absence means an empty skill registry, not a startup failure. Loaded skill names are persisted for the chat and refreshed during compaction. Skill text supplies instructions, not executables or credentials; it cannot enable a missing MCP service or bypass tool restrictions. Treat local agent and skill content as trusted owner-managed instructions. See [configuration](configuration.md) for `always_loaded_skills` and restart behavior.

## Aletheia verification

Ask `Use Aletheia to verify this proposed answer and explain remaining uncertainty` to request `aletheia_solve`. It generates an answer, verifies it, and revises as needed. The tool acknowledges accepted work and delivers the result later. Its generator, verifier, and reviser use the same configured shared agent pool as delegation, not a separate reserve of workers.

`aletheia.enabled` defaults to `true`, but enabling registration does not verify every normal reply automatically. The model must invoke the tool. Configure `generator_backend`, `verifier_backend`, and `reviser_backend` with available backend names; all default to `default`. Defaults are five attempts, a verifier threshold of 0.8, and a whole-workflow timeout of `600s`. Different backend names do not guarantee independent evidence or a correct answer. Aletheia's tool provider excludes graph-memory and image-generation tools.

## MCP and memory capabilities

MCP connects tools from owner-configured external servers and defaults to disabled. Set `mcp.enabled: true` and configure `mcp.servers`. Each entry uses either `command` for a local stdio process or `url` for a remote endpoint. Startup initializes servers and enumerates their tools; only successfully discovered tools can be exposed. Names and capabilities depend on those servers. The bot does not ship a guaranteed shell, browser, or general filesystem tool just because MCP support exists.

### Filesystem server example

Add this section to the bot's YAML configuration, or merge the server entry into an existing `mcp.servers` map:

```yaml
mcp:
  enabled: true
  servers:
    rust-mcp-filesystem:
      command: /usr/local/bin/rust-mcp-filesystem
      args:
        - "-w"
        - /opt/test/files
        - /opt/test/skills
        - /opt/test/agents
        - /opt/test/archive
        - /opt/test/wiki
        - /opt/test/images
        - /opt/test/research
      env:
        RUST_LOG: info
      timeout: "120s"
```

Install the server separately and set `command` to its actual executable path. Replace the `/opt/test` paths with your deployment directories, accessible to the server process, and allow only files chat users may access through its tools. This server configuration does not set the bot's own `agents_dir`, `chat_wiki.wiki_dir`, `images_dir`, or attachment permissions; configure those separately where needed.

`mcp.enabled` controls initialization of all configured servers. The `timeout` is per server; this example uses `120s`, and an unset or zero value falls back to `30s`. A shorter caller deadline takes effect first. There is no global `mcp.timeout` setting or per-server `enabled` switch. See the [MCP configuration reference](configuration.md#mcp).

### Remote Streamable HTTP server

Use `url` instead of `command` for a remote server. It selects the 2026-07-28 Streamable HTTP transport over `http` or `https`. The endpoint is used as supplied. Each request is an HTTP POST, and the response may be JSON or an SSE stream, as described in the [official specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http). The client does not perform OAuth flows or use the legacy HTTP+SSE transport.

```yaml
mcp:
  enabled: true
  servers:
    remote-service:
      url: "https://mcp.example.com/mcp"
      # Optional static token, sent as Authorization: Bearer <token>.
      # A token requires an https URL. All endpoint redirects are rejected.
      # token: "<access-token>"
      timeout: "30s"
```

Replace the example endpoint and keep any real token private. `args` and `env` apply only to local `command` servers.

A timed-out request stops waiting; it does not restart a stdio process or replay the request. After a stdio transport is confirmed down, the next operation reconnects. The original tool outcome may be unknown.

For example, asking `Read /srv/bot/reference/runbook.md and summarize the recovery steps` requires an enabled file-reading server that can actually access that path. Server permissions apply in addition to the model's visible tool set. If tool search is enabled, the model may first discover the server tool with `search_tools` and then use `call_tool`.

Optional knowledge tools include `wiki_query`, `wiki_linter`, and the graph-memory tools such as `add_memory`, `search_nodes`, and `search_memory_facts`. Wiki operations need the appropriate chat wiki and its files; graph tools require enabled and successfully initialized graph memory. See [memory](memory.md) for their different roles, storage, and prerequisites.

For setup and troubleshooting, continue with [getting started](getting-started.md), [deployment](deployment.md), and [operations](operations.md). Return to the [project overview](../README.md).
