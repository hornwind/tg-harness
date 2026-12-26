# Configuration reference

Use [getting started](getting-started.md) for a minimal configuration. The [template](../config-template.yaml) is a collection of examples, including commented options and illustrative values. Defaults below come from [configuration loading](../pkg/config/config.go) and section constructors or consumer fallbacks; template values are not automatically defaults.

## Files, flags, and environment

Use `--config ./config.yaml` to select a file. Without it, configuration searches for `config.yaml` in the working directory, `./config`, then `$HOME/.openai-tgbot`. A missing default file is accepted, but required values still apply. Changed flags override environment values, which override the file, which overrides defaults.

| Flag | YAML key |
| --- | --- |
| `--config` | Selects the configuration file. |
| `--token` | `tg_token` |
| `--db-path` | `db_path` |
| `--log-level` | `log_level` |

Flat environment names use the `TG_BOT_` prefix: `TG_BOT_TG_TOKEN`, `TG_BOT_DB_PATH`, `TG_BOT_LOG_LEVEL`, and `TG_BOT_OPENAI_API_KEY` have explicit bindings. Automatic lookup also handles flat fields, for example `TG_BOT_ALWAYS_LOADED_SKILLS` (comma-separated names).

**Use YAML for nested settings unless an explicit alias is listed below.** Automatic lookup replaces dashes, not dots: it does not generally turn `aletheia.max_attempts` into `TG_BOT_ALETHEIA_MAX_ATTEMPTS`. Despite comments in the template, generic snake-case aliases for Aletheia, cron, worker, and other nested sections are not explicitly bound. The whole-struct decode can resolve dotted names such as `TG_BOT_WORKER.POOL_MAX_WORKERS`; these are awkward in shells and should not be assumed equivalent to underscore names. Arrays of models, jobs, servers, and providers are clearest in YAML.

Explicit graph aliases use `TG_BOT_GRAPHMEMORY_` (no underscore between GRAPH and MEMORY), followed by:

- `USER_CONTEXT_ENABLED`, `USER_CONTEXT_USE_MESSAGE_EMBEDDING`, `USER_CONTEXT_TOP_N`, `USER_CONTEXT_MESSAGE_TOP_N`, `USER_CONTEXT_CANDIDATE_LIMIT`, `USER_CONTEXT_MAX_CONTEXT_BYTES`, `USER_CONTEXT_TIMEOUT`.
- `SEARCH_NODE_MIN_COSINE_SCORE`, `SEARCH_FACTS_MIN_COSINE_SCORE`, `SEARCH_NODE_MIN_BM25_SCORE`, `SEARCH_FACTS_MIN_BM25_SCORE`, `SEARCH_RERANKER_MIN_SCORE`.
- `SEARCH_FUSION_METHOD`, `SEARCH_FUSION_RANK_CONSTANT`, `SEARCH_FUSION_BM25_WEIGHT`, `SEARCH_FUSION_COSINE_WEIGHT`, `SEARCH_FUSION_BM25_TEMPERATURE`, `SEARCH_FUSION_COSINE_TEMPERATURE`, `SEARCH_FUSION_NORMALIZATION`, `SEARCH_FUSION_POWER`.
- `RERANKER_NAME`.

Environment overrides are not shell interpolation inside YAML. A model key containing `${SOME_KEY}` remains that configured string. Restart after configuration changes; do not assume hot reload.

## Reading the tables

Keys use dotted notation for nesting and `[]` for list entries. `""`, `[]`, and `{}` mean empty string, list, and map. Unless noted, unset strings/numbers/bools have Go zero values; no provider-side generation default is implied. Durations use Go duration syntax such as `30s`, `5m`, or `2h` (`1d` is not a Go duration). Byte budgets measure UTF-8 bytes, not characters or tokens.

Startup validates the Telegram token, model-name uniqueness, active compaction policy, model capacity for compaction-eligible roles when either compaction switch is enabled, and many optional sections even when their features are disabled. The router additionally requires at least one model. Successful validation does not test credentials, endpoint availability, model support, or a live answer.

## Bot, access, and prompts

Source: [root configuration](../pkg/config/config.go), [router](../internal/tgrouter/router.go), and [context construction](../internal/ai/msghandler/context.go).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `tg_token` | `""` | Required Telegram bot token. |
| `db_path` | `""` | Directory containing `data.db`; empty means the working directory. Create the parent before startup. Template uses `./data`. |
| `log_level` | `debug` | Global logging verbosity; normal choices `debug`, `info`, `warn`, `error`. |
| `parse_mode` | `""` | Optional Telegram parse mode; unset leaves the bot default. |
| `character_name` | `""` | Character name used in application prompts. |
| `allow_users` | `[]` | Numeric sender IDs allowed for private intake and command checks. Empty admits no private users. |
| `allow_groups` | `[]` | Numeric group chat IDs admitted for group intake. Does not itself grant sender admin privileges. |
| `admin_users` | `[]` | Admin command senders; every ID must be positive and also in `allow_users`. Omitted means no admins. |
| `steering_mode_enabled` | `true` | Admit eligible queued messages into an active main-chat tool loop. |
| `main_system_prompt_file_path` | `""` | Readable system-prompt file, required for usable chat context; no prompt file is supplied at the template path. |
| `openai_api_key` | `""` | Legacy root key passed into router options; configure each actual backend under `models[].api_key`. |
| `greet_prompt` | `""` | Greeting instruction used by the router. |
| `cooldown_answer_prompt` | `""` | Additional instruction used in reply/context summarization flows. |
| `context_compaction_prompt` | `""` | Prompt for compacting stored conversation context; Dreaming tail summary uses a built-in fallback when empty. |
| `summarization_prompt` | `""` | Prompt for accumulation/context summaries. |
| `reply_answer_prompt` | `""` | Instruction appended for reply/steering answer flows. |
| `example_dialogue` | `[]` | Seed messages inserted before stored conversation history. Use `username`, `role`, and `text`, as in the template. |
| `enable_merkle_compaction` | `false` | Enable static-context Merkle change detection; independent of ordinary conversation/orchestrator compaction. |

`example_dialogue` decodes the internal Message structure rather than a dedicated schema. In addition to the template's `username`, `role`, and `text`, its field-name keys include `id` (0), `instructions` (empty), `relatedmsg` (empty), `timestamp` (empty), `toolcalls` (empty raw JSON bytes), and `reasoningcontent` (empty). These have no YAML/mapstructure tags: JSON spellings such as `related_message` do not define the configuration spelling. Prefer the three documented text fields rather than synthesizing stored tool-call state. See [Message](../internal/models/models.go).

## Models

Source: [ModelConfig](../pkg/config/config.go), [backend construction](../internal/ai/core/fillregistry.go), and [registry](../internal/ai/core/registry.go). `models` defaults to `[]`; configure at least one entry.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `models[].name` | `""` | Backend registry name; must be nonempty for registration and unique across the entire `models` list. Name an entry `default` or the first entry supplies that alias. |
| `models[].url` | OpenAI client default | OpenAI-compatible base URL; empty resolves to `https://api.openai.com/v1`. Application construction explicitly passes this field even when empty, overriding the client’s initial `OPENAI_BASE_URL` lookup. Set `url` explicitly for non-OpenAI endpoints. |
| `models[].api_key` | `""` | Provider credential, passed directly to the client. |
| `models[].model` | `""` | Provider model ID. Use an ID your endpoint actually serves. |
| `models[].temperature` | `0` | Sampling temperature; provider/model restrictions apply. |
| `models[].top_p` | `0` | Nucleus sampling parameter; provider/model restrictions apply. |
| `models[].frequency_penalty` | `0` | Frequency penalty. |
| `models[].presence_penalty` | `0` | Presence penalty. |
| `models[].max_tokens` | `0` | Generation token setting; zero is not a documented provider-independent output limit. |
| `models[].request_timeout` | `15m` consumer fallback | One HTTP request timeout; empty or invalid duration falls back to 15 minutes. |
| `models[].context_length` | `0` | Declared model context size in tokens; set accurately for context planning. Must be positive for backends that fill an active compaction role. |
| `models[].trigger_compaction_at` | 75% of `context_length` when zero | Compaction threshold in tokens; with both unset the derived value is zero. |
| `models[].thinking_mode` | `xhigh` after registration | Allowed: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `auto`. Omitted configuration normalizes to `xhigh` at registration. Explicit `none` or `auto` does not set `reasoning_effort` in the normal backend-mode path; the empty wire field is omitted. |
| `models[].purpose` | empty | Backend selection purpose: `chat`, `agent`, `vision`, `default`, or `summarization` are the documented choices. |
| `models[].capabilities` | `[text]` at registration | Input modalities: `text`, `image-understanding`, `video-understanding`, `audio-understanding`; unknown values fail configuration validation. |
| `models[].json_schema_response_format` | `false` | Opt into native JSON Schema output for graph-memory structured calls. False uses schema-as-prompt fallback; enable only if the endpoint supports it. |
| `models[].health_check` | omitted | Parsed optional health-check object with the same leaf keys as the global section; the current checker does not consume per-model overrides. |
| `models[].scaling` | omitted | Optional context-utilization scaling; each configured sampling range replaces the corresponding static value. |

Within `models[].scaling`, each of `temperature`, `top_p`, `frequency_penalty`, and `presence_penalty` has `start_val`, `end_val`, and `default` float fields (all zero if absent). Start/end cover 0%/100% context utilization; `default` is used when no stored token count exists. Temperature and top-p use linear scaling; penalties use the existing power scaler. Configure complete ranges intentionally.

Backend construction logs and skips errors; registration does not make an inference request. Reasoning mode and sampling compatibility depend on your provider. Do not copy model-specific claims from template examples as universal requirements.

### Model name uniqueness and compaction capacity

`models[].name` values are registry keys. Startup rejects duplicate names across the entire list before registry construction, regardless of compaction switches. Comparison is exact and case-sensitive. The error names the duplicate entries and backend name, for example:

```text
models[3].name duplicates models[0].name ("summary"). Choose a unique backend name.
```

This is a startup-breaking change for configurations that reused a name: rename every duplicate entry to a unique name. Before restarting, update all references to renamed backends and verify that each resolves to the intended model and account. The same provider model may appear under distinct backend names, and names that differ only by case are distinct. The error does not include credentials.

When `orchestrator.compaction.enabled` or `orchestrator.compaction.leaf_enabled` is true, startup also validates compaction capacity for every backend eligible for an active role: entries with purpose `agent` or `summarization`, plus the resolved default backend (an explicit entry named `default`, otherwise the automatic first-model alias). Unrelated `chat`, `vision`, or other entries are skipped, including entries whose purpose is `default` but whose name is not `default`. Both switches off skips these capacity requirements.

For a backend with context size `C = models[].context_length`, target ratio `target_ratio`, and trigger ratio `trigger_ratio`, planning uses `T = floor(C * target_ratio)` and `G = floor(C * trigger_ratio)`. Startup requires `0 < T < G < C` after rounding. The reserve is an explicit `generation_reserve` `R` when positive; when zero, a positive `models[].max_tokens` supplies the planning reserve, otherwise a trial reserve `min(ceil(C/8), 32768)` is used. Planning computes `I = C - R` and effective trigger `E = min(G, I)` and requires `T < E`, with at least one reserved and one working token. An explicit reserve that violates this is rejected rather than clamped. An automatic reserve that violates it is corrected to `floor((C - T) / 2)` and logs a warning with the backend, context size, target, original and corrected reserve, and reason. For example, with `C = 32768`, `target_ratio = 0.50`, `trigger_ratio = 0.75`, and `max_tokens = 20480`, the automatic reserve is corrected from 20480 to 8192, making the effective trigger 24576; setting `generation_reserve: 20480` explicitly fails validation. The reserve is only a planning budget and never overrides backend generation parameters or equates a provider thinking budget. Tiny windows that cannot satisfy these inequalities are rejected; validation errors include the key, offending non-secret value, backend name where applicable, and allowed range.

## Health checks

Source: [HealthCheckConfig](../pkg/config/config.go), [checker startup](../internal/ai/core/fillregistry.go), and [health checker](../internal/ai/core/healthchecker.go). The same leaf keys are parsed under `health_check` and `models[].health_check`, but only the global enabled switch, interval, and custom headers affect the current checker. Per-model health-check objects are parsed but unused.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `health_check.enabled` | `false` | Start the global checker. It checks all registered backends except the backend named `default`; per-model enabled values do not opt individual backends in or out. |
| `health_check.interval` | `60s` | Global cadence; empty or invalid duration falls back to 60 seconds. |
| `health_check.timeout` | `10s` configured default | Parsed but not used by the current checker; its HTTP client independently uses a fixed 10-second timeout. |
| `health_check.max_failures` | `3` configured default | Parsed but not used as a failure threshold. A request transport failure immediately marks the backend unavailable. |
| `health_check.headers` | `{}` | Global custom HTTP headers for checks. Authorization comes from the model API key; a custom Authorization header is skipped. |

Checks use each backend's configured base URL with `/models` appended. Consecutive failures feed the existing retry backoff, but `max_failures` does not control availability. The template describes per-model overrides and failure thresholds that are not implemented by the current checker; setting those fields does not provide those behaviors.

## LangChain history and conversion

Source: [root defaults](../pkg/config/config.go) and [LangChain accessors](../pkg/config/langchain.go). These are history/conversion settings, separate from graph memory and model context size.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `langchain.chat_history.max_messages_per_session` | `1000` | Per-session message capacity. |
| `langchain.chat_history.max_concurrent_sessions` | `10000` | Concurrent session capacity. |
| `langchain.chat_history.operation_timeout` | `30s` | History operation timeout; invalid parse falls back to 30 seconds in the accessor. |
| `langchain.memory.conversation_buffer.max_token_limit` | `2000` | Conversation buffer token setting. |
| `langchain.memory.conversation_buffer.summary_buffer.max_token_limit` | `4000` | Summary buffer token setting. |
| `langchain.conversion.preserve_unknown_types` | `true` | Preserve unknown message types as generic messages. |
| `langchain.conversion.log_unsupported_types` | `true` | Log unsupported message conversions. |
| `langchain.conversion.sanitize_content` | `true` | Sanitize converted message content. |

Positive capacities/token limits and a parseable operation timeout are the dedicated LangChain validator contract; the main startup validator does not call that dedicated validator. Do not assume every invalid value is rejected at startup.

## Media and skills

Source: [tool initialization](../internal/ai/tools/langchain_integration.go), [root fields](../pkg/config/config.go), [filesystem configuration](../pkg/config/filesystem.go), [image-generation configuration](../pkg/config/imagegeneration.go), and [image-agent tool](../internal/ai/tools/imageagent/tool.go).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `image_generation.enabled` | `false` | Explicit opt-in; when false the tool is not registered and the provider fields are not required. When true, the registered main-facing `image_generation` tool is backed by the image agent. |
| `image_generation.type` | `"openai"` | Backend selector: `openai` or `dashscope`. Empty is treated as `openai`. Unknown values fail startup validation when enabled. |
| `image_generation.endpoint` | `""` | For `openai`, the API base URL; the SDK appends `/images/generations`. For `dashscope`, the full generation URL used verbatim, for example `https://ap-southeast-1.maas.qwencloudapi.com/api/v1/services/aigc/multimodal-generation/generation`. Required when enabled and must be an absolute HTTP(S) URL with a host; `dashscope` requires `https`. |
| `image_generation.api_key` | `""` | Bearer credential; never logged or rendered. Optional for `openai` local providers; required non-empty for `dashscope`. The OpenAI SDK rejects a non-empty key over `http`; DashScope validation requires `https`. |
| `image_generation.model` | `""` | Provider image model. Required when enabled. |
| `image_generation.prompt_extend` | `false` | Prompt-extension flag, always sent from this value. |
| `images_dir` | `/tmp/generated_images` in tool initialization | Generated-image output directory. Template uses `./images`; the lower-level image constructor has its own `./images` fallback, but application tool initialization supplies `/tmp/generated_images` when unset. Reference `image_path` inputs to `image_generation` are always scoped to `./images`, independent of this setting. |
| `attach_files_allowed_dirs` | `[./images]` consumer fallback | Directories the attach-files tool may upload from. Relative paths resolve once at startup. Expanding this list exposes more host files to model-requested uploads. Validation resolves the pathname, but Telegram reopens it when sending; keep this list disjoint from writable `filesystem.allowed_directories` (or restrict write exposure) when attachments matter, since writes, moves, renames, or existing symlink targets in overlapping roots can change what a queued pathname resolves to between validation and delivery. |
| `vision_fetch_user_agent` | `Mozilla/5.0 (compatible; VisionTool/1.0)` | HTTP image-fetch User-Agent; blank/whitespace selects fallback. |
| `vision_fetch_timeout_seconds` | `30` consumer fallback | Per-attempt image download timeout in seconds; zero or negative uses 30. |
| `agents_dir` | `./agents` | Directory of Markdown agent definitions with YAML frontmatter. |
| `always_loaded_skills` | `[]` | Skill names whose bodies enter every built context. Unknown names warn and are skipped; read when the manager is constructed, so restart after changes. |

When `image_generation.enabled` is true, startup configuration validation rejects an unknown `image_generation.type`; `openai` and an empty value keep the existing endpoint/model rules. `dashscope` requires an `https` endpoint with a host, a non-empty `api_key`, and a non-empty `model`; failures name the offending key. A disabled section requires no provider fields and skips these checks.

Enabling the flag now exposes the main-facing `image_generation` tool (prompt plus up to four optional reference images) backed by the image agent. The image agent requires a configured backend with purpose `vision` and runs through the shared agent pool; calls fail synchronously with configuration guidance when no vision-purpose backend is available. Reference URL fetching reuses `vision_fetch_user_agent` and `vision_fetch_timeout_seconds`, and local reference paths are scoped to `./images`. No new configuration keys are introduced. An optional operator-created `agents/image-generation.md` overrides the image agent's built-in system prompt; the repository does not ship the file and the default works without it.

DashScope requests `response_format=b64_json`. The provider documents that response for `qwen-image-3.0`, `qwen-image-3.0-pro`, `qwen-image-2.1-pro`, and `qwen-image-2.1-turbo`. If a configured model returns only image URLs instead, the tool reports a `billed-undelivered` failure with guidance and does not download the URLs.

## Filesystem

Source: [filesystem configuration](../pkg/config/filesystem.go), [root configuration](../pkg/config/config.go), [tool initialization](../internal/ai/tools/langchain_integration.go), [filesystem service](../internal/ai/tools/filesystem/service.go), and [path scope](../internal/ai/tools/pathscope/pathscope.go).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `filesystem.enabled` | `false` | Explicit opt-in for the 17 native filesystem tools. When false, none is constructed or registered. The single switch enables both read-only and write tools for every LLM surface; there is no separate read-only mode or per-tool switch. |
| `filesystem.allowed_directories` | `[]` | Directories the native filesystem tools may access. Entries are exact literal directory paths, not patterns, globs, or wildcard expansions; each accepted directory covers that directory and everything beneath it (component-wise containment). No default directory is supplied; an empty resolved list is fail-closed and denies every path. Relative entries resolve at tool construction against the process working directory, and a leading `~` path component expands to the user home directory; `~x` remains relative. Widen only to directories whose contents the model may read, write, move, and edit. |

Environment aliases are explicit underscore bindings: `TG_BOT_FILESYSTEM_ENABLED` (boolean) and `TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES` (comma-separated list). A non-empty environment value overrides the YAML value. An explicitly empty environment value is treated as unset because viper's `AllowEmptyEnv` is not enabled, so it falls back to the YAML value or the default; clear a YAML-configured list in YAML or supply a non-empty environment value. Environment entries have the same literal semantics with no wildcard expansion, for example `TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES=/srv/bot/workspace,/srv/bot/reports`.

Wildcard characters are literal pathname characters, not patterns: `*` resolves as a relative directory literally named `*` under the process working directory, and `/srv/*` or `~/*` names literal directories named `*` under `/srv` or the user home directory; none matches arbitrary children. Entries that do not exist or are not directories are dropped at construction with warnings (the literal `*` directories must exist to be accepted).

Correct YAML example:

```yaml
filesystem:
  enabled: true
  allowed_directories:
    - "/srv/bot/workspace"  # exact directory and its subtree
    - "./reports"           # relative to the process working directory
    - "~/shared"            # leading ~ expands to the user home directory
```

Incorrect wildcard example (literal names, not wildcards; dropped with warnings unless those exact directories exist):

```yaml
filesystem:
  enabled: true
  allowed_directories:
    - "*"            # literal directory named * under the working directory
    - "/srv/bot/*"   # literal directory named * under /srv/bot; does not match children
    - "~/*"          # literal directory named * under the home directory
```

To allow all possible paths, configure an existing ancestor such as `/` (the filesystem root); `*` does not do that. Configuring `/` makes the entire host filesystem readable and writable across every filesystem-enabled surface and session and removes confinement, so it is not recommended.

Startup configuration validation does not reject invalid directory entries. When the tools are constructed, blank or whitespace-only entries (including empty elements from a trailing or duplicate comma in the environment list) and entries that do not exist, are not directories, or cannot be opened are dropped with a structured warning naming the entry and reason, and the remaining entries are used; duplicate canonical roots keep the first occurrence. An operator typo therefore narrows access with a warning. When at least one root is accepted, construction logs one Info record `filesystem allowed directories accepted` with `count` and the canonical `paths` in configuration order; an empty accepted set logs no accepted-roots record. When the resolved list is empty, the tools still register if enabled, every path operation is denied, and `list_allowed_directories` reports the empty-list message; otherwise that tool returns the canonical effective roots so operators can verify configuration.

Enabling `filesystem` registers all 17 native tools (`directory_size`, `create_directory`, `directory_tree`, `list_allowed_directories`, `list_directory`, `list_directory_with_sizes`, `get_file_info`, `head_file`, `tail_file`, `read_file_lines`, `read_multiple_files`, `read_file`, `edit_file`, `move_file`, `write_file`, `search_files`, and `search_files_content`) and exposes read and write operations to every LLM surface: main chat, leaf and fork subagents, orchestrator sessions, cron, wiki, and Aletheia. Their schemas are eager by default, though when tool search is enabled an explicit `tool_search.extra_deferred` entry can still defer them through the existing override; no exclusion list was changed. Keep allowed directories narrow; access is confined through `os.Root` handles, and operators should not place bind mounts, `/proc` entries, device nodes, or hard-linked files under an allowed directory; `os.Root` confines pathname resolution, not inodes, so an existing hard-linked file inside an allowed directory can affect its outside name. Writes are direct and non-atomic, with no locking or serialization between writers: concurrent writes or edits to the same file from different chats, sessions, agents, or processes can overwrite each other's changes (lost updates), and a failed write after truncation may leave empty or partial content; coordinate or avoid sharing write targets, keep backups, and use `edit_file` `dryRun` preview where appropriate. `edit_file` holds sequential edits in memory with no content-size or expansion cap for `dryRun` preview or actual writes, so compact `replaceAll` edits can grow content dramatically from a small input file; keep edit requests bounded and scope allowed directories narrowly. Registration happens at executor initialization, so changing `filesystem.enabled` or `filesystem.allowed_directories` requires a restart. See [tools and agents](tools-and-agents.md#native-filesystem-tools) for tool behavior and caveats.

## MCP

Source: [MCP configuration](../pkg/config/config.go). See [tools and agents](tools-and-agents.md) for the execution boundary.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `mcp.enabled` | `false` | When false, no MCP server initialization or connection. |
| `mcp.servers` | `{}` | Map from unique server name to the following settings. |
| `mcp.servers.<name>.command` | `""` | Local executable in PATH or an absolute path, run on the bot host. Mutually exclusive with `url`. |
| `mcp.servers.<name>.args` | `[]` | Arguments for a local `command`; each item is one argument. |
| `mcp.servers.<name>.env` | `{}` | Environment passed to a local `command` process. |
| `mcp.servers.<name>.url` | `""` | Remote MCP endpoint as supplied. Selects 2026-07-28 Streamable HTTP over `http` or `https`; mutually exclusive with `command`. |
| `mcp.servers.<name>.token` | `""` | Optional bearer token sent in the `Authorization` header. Requires an `https` URL. All endpoint redirects are rejected, including tokenless HTTP requests. |
| `mcp.servers.<name>.timeout` | `30s` getter fallback | Maximum wait for one server operation; zero or unset selects 30 seconds. A shorter caller deadline takes effect first. Use a duration string. |

The 2026-07-28 Streamable HTTP transport sends each request with HTTP POST and accepts a JSON or SSE response, as described in the [official specification](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http). The client does not perform OAuth flows or use the legacy HTTP+SSE transport.

## Aletheia

Source: [Aletheia defaults](../pkg/config/aletheia.go). These configure the verification workflow; they do not mean every ordinary message automatically enters it. See [tools and agents](tools-and-agents.md).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `aletheia.enabled` | `true` | Verification workflow switch. |
| `aletheia.max_attempts` | `5` | Maximum revision attempts. |
| `aletheia.verifier_threshold` | `0.8` | Acceptance score threshold, intended range 0–1. |
| `aletheia.timeout` | `600s` | Whole-workflow duration; empty getter fallback 600 seconds. Invalid duration returns an error. |
| `aletheia.generator_backend` | `default` | Initial-answer backend name. |
| `aletheia.verifier_backend` | `default` | Verification backend name. |
| `aletheia.reviser_backend` | `default` | Revision backend name. |

## Shared agents and chat workers

Sources: [agent pool](../pkg/config/agentpool.go), [worker](../pkg/config/worker.go), and [delegation](../pkg/config/delegatetask.go).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `agent_pool.max_workers` | `32` | Global concurrent lightweight-agent workers, shared across consumers including delegated work. |
| `agent_pool.queue_size` | `32` | Shared pending-task queue capacity. |
| `agent_pool.non_blocking` | `true` | Full pool returns an error rather than blocking submission. |
| `agent_pool.task_timeout` | `60m` | Per-pool-task timeout; empty getter fallback 60 minutes. |
| `worker.pool_max_workers` | `10` | Concurrent expensive chat turns; integer ≥1. |
| `worker.pool_queue_size` | `100` | Queued expensive turns; integer ≥1. Zero is rejected to preserve bounded admission. |
| `worker.idle_retire_timeout` | `10m` | Retire fully idle chat actors; nonempty, strictly positive duration. |
| `worker.suspend_cooldown` | `1m` | Delay between suspended-chat retry attempts; nonempty, strictly positive duration. |
| `delegate_task.timeout` | `70m` | Delegated task timeout. Empty selects 70m; values below 60m warn and fall back to 70m; invalid duration returns an error. |

Delegated subagents share the application's global agent pool; they do not create an independent worker budget per task. Chat-worker capacity, shared pool admission/queueing, per-task timeouts, and orchestrator dispatch limits are distinct constraints. Raising `max_subagents` alone does not raise pool capacity or guarantee concurrent progress. The `worker` section rejects unknown keys, nested values, noninteger capacities, and nonstring durations; other sections retain tolerant decoding.

## Orchestrator

Source: [orchestrator defaults](../pkg/config/orchestrator.go).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `orchestrator.system_prompt_file` | `""` | Empty uses built-in orchestrator prompt. |
| `orchestrator.rules_dir` | `""` | Rule documents; empty or missing directory simply loads no rules. |
| `orchestrator.max_subagents` | `48` | Per-session subagent dispatch limit, separate from the shared pool. |
| `orchestrator.max_iterations` | `256` | Orchestrator tool-loop cap; zero means unlimited. |
| `orchestrator.compaction.enabled` | `true` | Enable adaptive compaction for orchestrator sessions. Independent of `leaf_enabled`. |
| `orchestrator.compaction.leaf_enabled` | `false` | Enable adaptive compaction for `delegate_task` leaf sessions and scheduled `RunAsSubagent` runs. Independent of `enabled`. |
| `orchestrator.compaction.trigger_ratio` | `0.75` | Conservative estimated context-window usage fraction that triggers compaction before a working request; requires `0 < target_ratio < trigger_ratio < 1`. |
| `orchestrator.compaction.target_ratio` | `0.50` | Soft fraction of the context window to retain after compaction; not a fraction of message history. |
| `orchestrator.compaction.generation_reserve` | `0` | Nonnegative integer generation token reserve. Zero selects a positive `models[].max_tokens` planning hint or a trial `min(ceil(C/8), 32768)`; it does not change backend generation parameters or thinking budgets. |
| `orchestrator.compaction.archive_dir` | `./orchestrator_archive` | Filesystem archive location for session transcripts and oversized tool results. |
| `orchestrator.compaction.cleanup_prompt` | `""` | Empty uses the built-in adaptive cleanup prompt; a nonempty value replaces the cleanup system prompt verbatim while dynamic budget guidance stays separate. |

Compaction planning uses the backend's declared `models[].context_length`; configure it accurately for every eligible role. The capacity inequalities and automatic-reserve correction are described under [Models](#models). Policy errors reject nonfinite ratios, values outside `0 < target_ratio < trigger_ratio < 1`, negative or nonintegral reserves, and unusable rounded windows. Explicit invalid values are never silently clamped.

Summary cleanup resolves candidates per compaction instead of sticking to one fallback: the first available configured `summarization` backend, then the running session backend, then the `default` backend. Provider failures advance to the next candidate. **Privacy:** fallback routing may send removed conversation text, tool arguments, and tool outputs to another configured endpoint or account; configure summarization and default backends accordingly. The local archive remains on disk and is referenced in the replacement summary; reading it back requires a file-read tool available on that session surface with `orchestrator.compaction.archive_dir` in its allowed directories (for native tools, `filesystem.allowed_directories`; for MCP, the server's allowed directories). The read-back heuristic recognizes native `read_file` and `read_multiple_files` as well as `head_file`, `tail_file`, `read_file_lines`, and the MCP-compatible names `read_text_file` and `read_multiple_text_files`. For native read-back, `orchestrator.compaction.archive_dir` must exist when the executor initializes to be accepted by `filesystem.allowed_directories` (a missing entry is dropped with a warning); because that list is global, adding the archive directory exposes archive contents to every filesystem-enabled surface and session, including other chats and agents, with write access, so scope it deliberately. Archive files are published into a private per-session subdirectory (mode `0700`, files `0600`) under `archive_dir`; there is no built-in retention, so owner-managed cleanup must remove those nested session directories (a top-level `archive_dir/*.md` glob misses them) and allow active sessions to finish before removal. `orchestrator.compaction.enabled` affects orchestrator sessions only; `leaf_enabled` affects `delegate_task` leaves and scheduled `RunAsSubagent` runs only. Enabled scheduled subagents use cron's default working backend with their existing filtered tool scope, subagent guard, and run persistence for both isolated and fork context modes; summary cleanup runs inline on the active pool worker. Main-chat compaction (`models[].trigger_compaction_at`, `context_compaction_prompt`, `summarization_prompt`), Aletheia, Dreaming, Wiki compilation, and ordinary cron jobs are separate paths and do not change with these switches; adaptive session cleanup uses only `orchestrator.compaction.cleanup_prompt` or its built-in default.

### Compaction configuration migration

The retired keys `orchestrator.compaction.compact_ratio` and `orchestrator.compaction.char_fallback_ceiling` are no longer active. If an explicit value for either key is supplied by file or environment, loading logs one warning per retired key with upgrade guidance and ignores the value; defaults do not trigger warnings, and warning messages never include the configured value. Legacy-only configurations receive the new defaults; configurations that mix retired keys with new keys use the explicit new values; absent or partial sections, explicit `enabled: false`/`leaf_enabled` values, `archive_dir`, and `cleanup_prompt` are preserved.

The removed keys are not translated because their units changed:

- `compact_ratio` was a fraction of unpinned message history archived per compaction, whereas `target_ratio` is a soft fraction of the model's context window to retain after compaction. The former default `0.5` is not equivalent to `target_ratio: 0.50`. Do not copy an old `compact_ratio` value as `target_ratio`; choose `target_ratio` from the fraction of the context window you want kept (the new default is `0.50`) and verify the resulting behavior.
- `char_fallback_ceiling` was a history-character heuristic. Adaptive compaction replaces it with a calibrated token estimator and the declared `models[].context_length`, so there is no direct token replacement for the former default `400000`. Configure accurate `context_length` values and remove the character ceiling key.

The same key supplied by both file and environment warns once per load. Legacy keys are not accepted as compatibility aliases; remove them after migrating so startup is warning-free.

## Wiki

Source: [Wiki defaults](../pkg/config/chatwiki.go) and [startup validation](../pkg/config/config.go). See the separate [Wiki example](memory.md).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `chat_wiki.enabled` | `false` | Enable Wiki subsystem; distinct from graph memory. |
| `chat_wiki.wiki_dir` | `./wiki` | Page storage; required when enabled. Root/system directory values `/`, `/etc`, `/usr`, `/bin`, `/sbin`, `/var`, `/sys`, `/proc`, `/dev` are rejected. |
| `chat_wiki.index_prompt` | built-in English prefix | Default: "Below is the wiki index of knowledge compiled from past conversations. Use it as persistent context." |
| `chat_wiki.sparse_threshold` | `50` | Word count below which pages are sparse; must be ≥1. |
| `chat_wiki.auto_compile` | `false` | Automatic compilation after compaction; false does not remove enabled Wiki tools. |
| `chat_wiki.auto_compile_interval` | `60m` | Cooldown between automatic compilations; nonempty values must parse and be ≥1 minute. |
| `chat_wiki.timeout` | `1200s` | Whole lint/compile pipeline duration; must parse. |
| `chat_wiki.max_files_per_run` | `8` | Archive files per compilation; integer 1–50. |
| `chat_wiki.context_window` | `200000` | Token budget for estimation; must be positive. |

## Embedders and rerankers

Sources: [embedders](../pkg/config/embedders.go) and [rerankers](../pkg/config/rerankers.go). Both root lists default to `[]`. Every present entry is validated, even if graph memory is disabled; names must be unique within each list.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `embedders[].name` | `""` | Required registry name referenced by `graph_memory.embedder_name`. |
| `embedders[].url` | `""` | Required absolute OpenAI-compatible embedding base URL. |
| `embedders[].api_key` | `""` | Embedding credential. |
| `embedders[].model` | `""` | Required embedding model ID. |
| `embedders[].dimensions` | `0` | Required positive vector width; must match actual output and graph vector dimension. |
| `embedders[].request_timeout` | no default | Required positive duration; bounds the whole embedding invocation including retries/waits. |
| `rerankers[].name` | `""` | Required registry name referenced by `graph_memory.reranker_name`. |
| `rerankers[].url` | `""` | Required absolute base URL; requests post to `<url>/rerank`. |
| `rerankers[].api_key` | `""` | Bearer credential; empty sends no authorization header. |
| `rerankers[].model` | `""` | Required reranker model ID. |
| `rerankers[].protocol` | `tei` when empty | Exactly `tei` or `llamacpp`, case-sensitive. |
| `rerankers[].request_timeout` | no default | Required positive duration for one full round trip. |

## Graph memory

Source: [graph configuration and validation](../pkg/config/graphmemory.go). See [Memory](memory.md) for Memgraph/local-embedder setup and [Deployment](deployment.md) for the disposable database fixtures.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `graph_memory.enabled` | `false` | Construct graph service and register tools; disabled requires no model/provider references. |
| `graph_memory.allow_delegated` | `false` | Allow graph tools in delegate-task and orchestrator scopes. Cron and Wiki agents remain excluded; main chat and Dreaming have their own allowed paths. |
| `graph_memory.database_backend` | `falkordb` | Exactly `falkordb`, `memgraph`, or `neo4j`; empty resolves to FalkorDB. |
| `graph_memory.single_episode_extraction` | `separate` | Exactly `separate` or `combined_english`; empty selects separate. Combined mode is experimental for English-source text only; avoid mixed-language traffic. |
| `graph_memory.addr` | `localhost:6379` | FalkorDB host:port only; required when enabled with FalkorDB, ignored for Bolt providers. |
| `graph_memory.username` | `""` | FalkorDB username only. |
| `graph_memory.password` | `""` | FalkorDB password only. |
| `graph_memory.bolt.uri` | `""` | Required for enabled Memgraph/Neo4j: direct `bolt://`, `bolt+s://`, or `bolt+ssc://` with host and no embedded credentials. `neo4j://` routing schemes are rejected. |
| `graph_memory.bolt.database` | provider default | Empty selects `memgraph` or `neo4j` according to provider; control characters rejected. |
| `graph_memory.bolt.username` | `""` | Bolt authentication username; empty with empty password selects no authentication. |
| `graph_memory.bolt.password` | `""` | Bolt password; password without username is invalid, even while disabled. |
| `graph_memory.connect_timeout` | `5s` | Connection timeout; parseable when set, strictly positive when enabled. |
| `graph_memory.read_timeout` | `30s` | FalkorDB socket timeout; not the Bolt operation timeout. |
| `graph_memory.write_timeout` | `30s` | FalkorDB socket timeout; not the Bolt operation timeout. |
| `graph_memory.query_timeout` | `60s` | Graph operation duration; strictly positive when enabled. |
| `graph_memory.vector_dimension` | `1024` | Nonnegative; positive when enabled and must equal selected embedder dimension at construction. |
| `graph_memory.metric` | `cosine` | Enabled configuration accepts only empty or `cosine`. |
| `graph_memory.llm_backends.default` | `""` | Required enabled extraction tier: configured `models[].name` or implicit `default` alias. |
| `graph_memory.llm_backends.small` | `""` | Required enabled small tier; same name rules. |
| `graph_memory.embedder_name` | `""` | Required when enabled; must match an embedder entry. |
| `graph_memory.reranker_name` | `""` | Optional matching reranker; empty disables cross-encoder reranking. |
| `graph_memory.language_instruction` | built-in English extraction instruction | Appended to extraction system messages. Nonempty value replaces default; explicit empty appends nothing. |

The default `language_instruction` is: "Write ALL extracted information - entity names, facts, summaries, and attribute values - in English. Keep proper names, product names, and identifiers exactly as written in the source text." It is prefixed by two newlines in source.

Provider fields are independent: FalkorDB credentials/address never supply Bolt credentials/address. Invalid provider names, extraction modes, nonempty Bolt URI forms, numeric limits, search floors, and duration syntax can fail loading even when graph memory is disabled. Construction also verifies runtime registrations; startup may continue without graph memory after a wiring failure.

## Graph journal, tools, and entity types

All keys below are nested under `graph_memory`. Source: [graph configuration](../pkg/config/graphmemory.go). Numeric limits cannot be negative and must be positive when enabled. Journal durations must parse when nonempty and be positive when enabled.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `graph_memory.journal.worker_concurrency` | `4` | Cross-chat durable-write workers. |
| `graph_memory.journal.retry_base` | `30s` | Base retry delay. |
| `graph_memory.journal.retry_cap` | `10m` | Maximum retry delay; must be ≥ retry_base. |
| `graph_memory.journal.max_attempts` | `5` | Maximum engine attempts per journal job. |
| `graph_memory.journal.job_timeout` | `15m` | One journal job execution timeout. |
| `graph_memory.journal.drain_grace` | `30s` | Shutdown drain grace period. |
| `graph_memory.journal.per_chat_limit` | `128` | Retained journal entries per chat, including retained failures. |
| `graph_memory.journal.global_limit` | `4096` | Retained entries across chats. |
| `graph_memory.journal.max_entry_bytes` | `65536` | Maximum encoded journal-entry bytes. |
| `graph_memory.tools.max_raw_args_bytes` | `65536` | Raw tool JSON bytes. |
| `graph_memory.tools.max_name_bytes` | `256` | Episode-name bytes. |
| `graph_memory.tools.max_text_bytes` | `32768` | Episode-text bytes. |
| `graph_memory.tools.max_source_description_bytes` | `2048` | Source-description bytes. |
| `graph_memory.tools.max_query_bytes` | `2048` | Search-query bytes. |
| `graph_memory.entity_types.custom` | `[]` | Custom type list; each entry has `name` and `description` strings, empty by default. Safe labels, uniqueness, reserved built-in labels and exclusions are checked by engine construction. |
| `graph_memory.entity_types.excluded` | `[]` | Entity type names to exclude; construction validates known exclusions. |
| `graph_memory.entity_types.max_name_bytes` | `64` | Maximum custom type-name bytes. |
| `graph_memory.entity_types.max_description_bytes` | `4096` | Maximum custom type-description bytes. |

## Graph search

Source: [configuration](../pkg/config/graphmemory.go) and [fusion implementation](../internal/graphmemory/search/fusion.go). Numeric result caps must be nonnegative and positive when enabled.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `graph_memory.search.node_cap` | `10` | Maximum node search results. |
| `graph_memory.search.facts_cap` | `20` | Maximum fact search results. |
| `graph_memory.search.overfetch_factor` | `3` | Fact candidate multiplier. Product with facts_cap must fit signed 32-bit bound. |
| `graph_memory.search.episodes_default_limit` | `10` | Default episode-list limit; cannot exceed episodes_max_limit. |
| `graph_memory.search.episodes_max_limit` | `50` | Hard episode-list cap. |
| `graph_memory.search.result_budget_bytes` | `16384` | Budget for complete encoded tool result envelopes. When enabled it must fit the largest mandatory envelope; raising candidate limits can require a larger budget. |
| `graph_memory.search.node_min_cosine_score` | unset → `0.6` | Finite normalized score in [0,1], computed as (1 + raw cosine)/2. Explicit zero is a value, distinct from omitted. |
| `graph_memory.search.facts_min_cosine_score` | unset → `0.6` | Same normalized scale and omission semantics as node cosine floor. |
| `graph_memory.search.node_min_bm25_score` | `0` | Finite nonnegative provider-score floor; zero disables lexical filtering. |
| `graph_memory.search.facts_min_bm25_score` | `0` | Finite nonnegative provider-score floor; zero disables lexical filtering. |
| `graph_memory.search.reranker_min_score` | unset | Finite sigmoid probability in [0,1], inclusive score ≥ floor. Unset/zero disables floor; ignored without reranker. |
| `graph_memory.search.fusion.method` | `rrf` | `rrf`, `softmax`, `smooth_rrf`, `linear`, `power`, or `exponential`. |
| `graph_memory.search.fusion.rank_constant` | `0` | Finite nonnegative rank constant. |
| `graph_memory.search.fusion.bm25_weight` | `1` | Finite nonnegative lexical weight; at least one of the two weights must be positive. |
| `graph_memory.search.fusion.cosine_weight` | `1` | Finite nonnegative vector weight. |
| `graph_memory.search.fusion.bm25_temperature` | `1` | Finite positive for softmax, smooth_rrf, exponential methods. |
| `graph_memory.search.fusion.cosine_temperature` | `1` | Finite positive for softmax, smooth_rrf, exponential methods. |
| `graph_memory.search.fusion.normalization` | `minmax` | Exactly `minmax` or `l2`; score-based fusion normalization. |
| `graph_memory.search.fusion.power` | `1` | Finite positive exponent when method is power. |

`reranker_enabled` is derived during wiring and is not a configuration option. Do not copy the template’s explicit zero cosine-floor examples unless you intend to lower the inherited floor.

## Participant context

Source: [configuration validation](../pkg/config/graphmemory.go). Both graph-memory and user-context enabled switches are required; this is request-only retrieval, independent of graph-tool exposure.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `graph_memory.user_context.enabled` | `false` | Automatically retrieve participant facts for eligible main-chat messages. |
| `graph_memory.user_context.use_message_embedding` | `true` | Add topical facts for messages over five words using the graph embedder. False uses exact graph reads without model calls. |
| `graph_memory.user_context.top_n` | `5` | Nickname-fact limit; positive when active. |
| `graph_memory.user_context.message_top_n` | `3` | Additional distinct topical-fact limit; positive when message embedding active. |
| `graph_memory.user_context.candidate_limit` | `30` | Candidates per pool, not combined; positive and ≥ each active top-N. |
| `graph_memory.user_context.max_context_bytes` | `2048` | Shared byte budget for complete injected XML plus separator; positive when active. |
| `graph_memory.user_context.timeout` | `30s` | End-to-end retrieval duration; at least 5 seconds when active. |

## Scheduled tasks

Source: [cron configuration](../pkg/config/crontasks.go). See [scheduled tasks](scheduled-tasks.md) for runnable job examples. Jobs are structurally validated even when disabled.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `cron_tasks.enabled` | `false` | Master scheduling switch. |
| `cron_tasks.timezone` | `UTC` | IANA timezone for ordinary cron schedules. |
| `cron_tasks.controller_interval` | `30s` | Pending-run polling duration. |
| `cron_tasks.archive_interval` | `5m` | Archive polling duration. |
| `cron_tasks.archive_after` | `1h` | Age threshold for terminal-run archival; use Go durations such as 24h, not 1d. |
| `cron_tasks.archive_dir` | `./archive/cron` | Required nonempty when cron enabled; writable archive directory. |
| `cron_tasks.jobs` | `[]` | Ordinary scheduled job entries. |
| `cron_tasks.jobs[].name` | no default | Required unique name, 1–100 characters. |
| `cron_tasks.jobs[].schedule` | no default | Required five-field cron expression. |
| `cron_tasks.jobs[].chat_id` | `0` invalid | Required nonzero numeric Telegram chat ID. |
| `cron_tasks.jobs[].prompt` | no default | Required nonempty task prompt. |
| `cron_tasks.jobs[].timeout` | `5m` getter fallback | Job duration. Nonempty configured value must parse. |
| `cron_tasks.jobs[].enabled` | `false` when omitted | Set true explicitly. A source comment says true, but the bool field has no per-entry defaulting. |
| `cron_tasks.jobs[].run_as_subagent` | `false` | Run through the tool-capable agent path. |
| `cron_tasks.jobs[].agent` | `""` | Agent definition name for the job prompt. |
| `cron_tasks.jobs[].fork_context` | `false` | Include conversation context. |
| `cron_tasks.jobs[].silent` | `false` | Suppress visible Telegram output. |

## Dreaming

Source: [Dreaming configuration](../pkg/config/dreaming.go). No separate enabled flag: per-chat jobs plus `cron_tasks.enabled` enable capture/registration. No jobs means no capture or run.

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `dreaming.model` | `""` | Empty selects chat default; otherwise configured model name or implicit default alias. |
| `dreaming.word_budget` | `100000` | Whitespace-word input-window budget; zero selects default, negative rejected. Provisional; token estimate warnings are advisory, not a runtime model-context bound. |
| `dreaming.run_timeout` | `2h` | Cooperative deadline across phases; empty selects default, nonpositive/unparseable rejected. Does not guarantee wall-clock completion. |
| `dreaming.graph_agent_max_iterations` | `64` | Outer graph-agent loop cap; zero selects default, negative rejected. |
| `dreaming.buffer_dir` | `./dreaming_buffer` | Per-chat buffer root; empty selects default. |
| `dreaming.jobs` | `[]` | One job per target chat; with cron disabled, configuration warns and stays inactive. |
| `dreaming.jobs[].chat_id` | no default | Required canonical decimal int64 string, nonzero, no leading zeros, plus sign, prefixes, or whitespace; unique per chat. |
| `dreaming.jobs[].schedule` | no default | Required five-field cron with explicit TZ= or CRON_TZ= timezone prefix; does not inherit cron_tasks.timezone. |

## Metrics and deferred tool discovery

Sources: [metrics](../pkg/config/metrics.go), [startup validation](../pkg/config/config.go), and [tool search](../pkg/config/toolsearch.go).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `metrics.enabled` | `false` | Start Prometheus HTTP endpoint. No built-in authentication or authorization. |
| `metrics.addr` | `0.0.0.0:2112` | Listen address. Prefer loopback/private binding or protected network. |
| `metrics.path` | `/metrics` | When enabled: nonempty, starts with /, contains no `..`. |
| `tool_search.enabled` | `false` | Opt into deferred-tool discovery; absent from consumers while disabled. |
| `tool_search.always_eager` | `[]` | Exact registered tool names to keep native; precedence resolved at tool finalization. |
| `tool_search.extra_deferred` | `[]` | Exact tool names to defer beyond normal policy. |
| `tool_search.search_limit` | `5` | Default discovery count, range 1–10. Zero silently defaults; out of range warns and falls back to 5. |
| `tool_search.schema_budget_bytes` | `8192` | Per-entry disclosed-schema byte budget; zero defaults, negative warns and falls back. |
| `tool_search.search_result_budget_bytes` | `32768` | Serialized discovery response budget; zero defaults, negative warns and falls back. Finalization additionally checks required envelope reserve. |

For metrics access, data handling, and troubleshooting, continue with [operations](operations.md).
