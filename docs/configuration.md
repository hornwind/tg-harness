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

**Use YAML for nested settings unless an explicit alias is listed below.** Automatic lookup handles flat top-level fields and explicitly bound nested aliases; it does not synthesize underscore aliases for arbitrary nested keys. Explicit Aletheia aliases are listed under [Aletheia](#aletheia); nested cron, worker, and provider arrays/maps are clearest in YAML.

Explicit graph aliases use `TG_BOT_GRAPHMEMORY_` (no underscore between GRAPH and MEMORY), followed by:

- `USER_CONTEXT_ENABLED`, `USER_CONTEXT_USE_MESSAGE_EMBEDDING`, `USER_CONTEXT_TOP_N`, `USER_CONTEXT_MESSAGE_TOP_N`, `USER_CONTEXT_CANDIDATE_LIMIT`, `USER_CONTEXT_MAX_CONTEXT_BYTES`, `USER_CONTEXT_TIMEOUT`.
- `SEARCH_NODE_MIN_COSINE_SCORE`, `SEARCH_FACTS_MIN_COSINE_SCORE`, `SEARCH_NODE_MIN_BM25_SCORE`, `SEARCH_FACTS_MIN_BM25_SCORE`, `SEARCH_RERANKER_MIN_SCORE`.
- `SEARCH_FUSION_METHOD`, `SEARCH_FUSION_RANK_CONSTANT`, `SEARCH_FUSION_BM25_WEIGHT`, `SEARCH_FUSION_COSINE_WEIGHT`, `SEARCH_FUSION_BM25_TEMPERATURE`, `SEARCH_FUSION_COSINE_TEMPERATURE`, `SEARCH_FUSION_NORMALIZATION`, `SEARCH_FUSION_POWER`.
- `RERANKER_NAME`.

Environment overrides are not shell interpolation inside YAML. A model key containing `${SOME_KEY}` remains that configured string. Restart after configuration changes; do not assume hot reload.

## Reading the tables

Keys use dotted notation for nesting and `[]` for list entries. `""`, `[]`, and `{}` mean empty string, list, and map. Unless noted, unset strings/numbers/bools have Go zero values; no provider-side generation default is implied. Durations use Go duration syntax such as `30s`, `5m`, or `2h` (`1d` is not a Go duration). Byte budgets measure UTF-8 bytes, not characters or tokens.

Startup validates the Telegram token, model-name uniqueness, active compaction policy, model capacity for compaction-eligible roles when either compaction switch is enabled, Aletheia value ranges and prompt-base syntax, and many optional sections even when their features are disabled. The router additionally requires at least one model. Successful validation does not test credentials, endpoint availability, model support, or a live answer.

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
| `models[].purpose` | empty | Backend routing purpose. Use a built-in value such as `chat`, `agent`, `vision`, `default`, or `summarization`, or define a custom purpose such as `coding`. |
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

When `orchestrator.compaction.enabled` or `orchestrator.compaction.leaf_enabled` is true, startup validates capacity for the built-in compaction routes. It checks entries with purpose `agent` or `summarization` and the backend registered as `default` (an explicit entry or the automatic first-model alias). Session setup also checks the capacity of the backend actually selected for the run, including any backend selected by an agent definition or `orchestrator.model`. Both switches off skips these compaction checks.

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

Enabling the flag exposes the main-facing `image_generation` tool with a prompt and up to four optional reference images. Its agent runs in the shared pool using the `image-generation` definition’s purpose, then purpose `vision`, then the backend named `default`. Any of those endpoints, including `default`, can receive reference images and must support image inputs if references are used. Reference URL fetching reuses `vision_fetch_user_agent` and `vision_fetch_timeout_seconds`. Local reference paths are scoped to `./images`. To supply a custom system prompt or purpose, create `image-generation.md` in `agents_dir`. The built-in prompt works without that file.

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

## Shell

Source: [shell configuration](../pkg/config/shell.go), [root configuration](../pkg/config/config.go), [tool initialization](../internal/ai/tools/langchain_integration.go), and the [shell package](../internal/ai/tools/shell). The canonical YAML shape is the [Combined configuration example](#combined-configuration-example) below and the [template](../config-template.yaml); the filter extension point is the [Command filter interface](../internal/ai/tools/shell/filter.go).

The native `execute_command` and `shell_info` tools are disabled by default (`shell.enabled: false`). While disabled, validation is a no-op, malformed shell fields are ignored, and neither tool is constructed or registered; no CRI connection, image call, discovery, prune, prewarm, or probe occurs. When enabled, configuration validation checks the shared settings, the global `cri` block when present, and every `environments` entry, including unused and lazy entries. Runtime, shell, image, mounts, instance identity, environment names, resources, and security settings are operator-only; the model can only select a configured environment name per call. Changing `shell.enabled`, `shell.default_environment`, `shell.environments`, or `shell.cri` requires a restart. `Config.String()` is unchanged and does not render the shell section.

**Enabling shell access with a host environment runs commands on the host with the bot process's permissions**, including access to files and sockets. A minimal enabled configuration containing only `enabled: true` provides the single built-in host environment named `host`. An explicit `environments` mapping replaces the entire built-in set; only explicitly configured host entries can execute on the host. CRI entries require the global `cri` block, and a CRI failure never triggers a fallback to a host environment.

All admitted chats and groups can select any configured environment. All chats share each environment's files, processes, logs, network access, and capacity; different environments have separate executors and, for CRI, separate sandboxes and emptyDir storage. There is no per-chat isolation or chat-selectable environment alias.

**Shell configuration is YAML-only.** There is no supported environment-variable interface: no explicit bindings are added, and underscore spellings such as `TG_BOT_SHELL_*` never resolve. Because the production loader performs a whole-struct decode with viper `AutomaticEnv`, a dotted `TG_BOT_SHELL.*` name may incidentally resolve through pre-existing viper behavior; that spelling is unsupported and unstable, not an interface, and must not be relied on. Use YAML for every shell setting. Validation failures are actionable, name the offending key including the environment for entry-scoped settings, and state allowed values.

### Shell common keys

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `shell.enabled` | `false` | Explicit opt-in for both native shell tools. Disabled skips validation, construction, CRI initialization, startup preparation, prewarm, and registration; restart after changing. |
| `shell.default_environment` | single entry name | Optional exact environment name. When one environment is configured, it is the default; with multiple environments this key is required and must match a configured name exactly. Values are not lowercased by Viper, so write them lowercase and match the normalized entry names. Omitted or explicit null/empty values are rejected where invalid. |
| `shell.shell` | `bash` | Shared default shell: exactly `sh`, `bash`, or `zsh`. `sh` selects POSIX syntax, `bash` selects Bash syntax, and `zsh` selects Zsh syntax, which is experimental and may reject or misparse valid Zsh constructs; `sh` and `bash` are authoritative. Each environment may override it. |
| `shell.timeout` | `60s` | Shared positive Go duration default and foreground per-call maximum. A per-call `timeout` may be equal or shorter than the selected environment's effective timeout; longer, zero, negative, and invalid durations are rejected. Does not apply to background commands. |
| `shell.max_output_bytes` | `32768` | Shared positive integer stdout/stderr final capture budget; each environment may override it. |

### Shell environment keys

Environment names are mapping keys under `shell.environments`. Viper lowercases mapping keys recursively before shell decoding, so declarations are normalized to lowercase; use lowercase DNS-1123 label names of 1–63 ASCII characters matching `^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`. The name `default` is reserved for tool selectors; `host` must use the host runtime; multiple host environments are allowed. Quote numeric-looking names such as `"123"` in YAML so keys and references remain strings. Duplicate names after lowercase normalization are rejected.

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `shell.environments.<name>.runtime` | required | Required string, exactly `host` or `cri`. Every entry must declare it. A host entry rejects a CRI block even when empty or null; a CRI entry rejects a host block. |
| `shell.environments.<name>.description` | `""` | Optional operator description shown by `shell_info` discovery and detail. It is excluded from workload identity and config hashes. |
| `shell.environments.<name>.shell` | global `shell.shell` | Optional per-environment override of `sh`, `bash`, or `zsh`. Invalid explicit overrides are rejected rather than falling back. |
| `shell.environments.<name>.timeout` | global `shell.timeout` | Optional per-environment positive duration and foreground per-call maximum. Overrides may increase or decrease the limit. |
| `shell.environments.<name>.max_output_bytes` | global `shell.max_output_bytes` | Optional positive per-environment foreground capture budget. |

### Shell host keys

Every key below is relative to `shell.environments.<name>.host`; invalid values report the full environment-scoped path such as `shell.environments.local.host.workingDir`. The matching host block is optional for host entries; an omitted or empty host block uses defaults.

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `host.inheritEnv` | `[PATH, HOME, LANG, USER, TZ]` | Variable names copied from the bot process environment only when present. Omitted `inheritEnv` uses the default five names; an explicit `[]` inherits none. Entries must be non-empty, unique names without `=` or NUL. Missing bot variables are omitted; no other bot variable leaks. |
| `host.env` | `[]` | Static `name`/`value` entries. Names must be non-empty, unique within the list, and without `=` or NUL; values contain no NUL. Entries override inherited variables of the same name, an explicit empty value sets the variable empty, and values are never expanded. |
| `host.workingDir` | `""` | No NUL. Relative paths resolve against the bot process working directory; empty uses the bot process working directory. A per-call `directory` overrides it, with relative arguments resolved from that base. The effective directory must exist, be a directory, and be accessible before any log or process side effect. |

### Shell global CRI keys

The optional global `cri` block holds settings shared by every CRI environment. It requires an explicit `environments` mapping (a global `cri` block without `environments` errors); explicit empty or null `environments` or global `cri` blocks are rejected. Host-only configurations may keep a valid global `cri` block for inspection and cleanup of retired CRI workloads. Global CRI settings are exclusive to this block; placing endpoint, instance identity, root, or prune settings under an environment entry is rejected.

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `shell.cri.runtimeEndpoint` | `unix:///run/cri-dockerd.sock` | A `unix://` URL with an empty host, absolute path, and no query, fragment, or userinfo. Management and Exec negotiation use plain gRPC over this local Unix socket with insecure local transport. The default applies inside a supplied global block; removing the block disables all CRI initialization. |
| `shell.cri.instanceName` | `""` | Optional. When set, a valid Kubernetes label value: at most 63 characters from `[A-Za-z0-9._-]`, starting and ending alphanumeric. Empty derives `bot-<telegram_bot_id>` at runtime; when name and bot identity are both unavailable (bot ID ≤ 0), startup preparation cannot identify the instance and CRI commands return unavailable/retryable errors, never using `bot-0` or host fallback. Use a distinct instance name for concurrent installations sharing one runtime; sharing an identity can cause one installation to remove another's workloads. |
| `shell.cri.emptyDirRoot` | `""` | Clean absolute host path without NUL. When temporary storage is needed, the bot creates the missing root and parent directories with mode `0700` if permitted. It never changes ownership or permissions of existing directories. Required by the union of all configured CRI environments that use `emptyDir` volumes or enable the implicit `/tmp` emptyDir (`readOnlyRootFilesystem: true`). Allowed unused when no environment uses temporary storage. When used, the path must be a real path without symlinks, owned by the bot user with mode `0700`, and must not overlap any configured `hostPath` source, any localhost seccomp profile, or the runtime endpoint socket after prefix/symlink resolution. Disk-backed `emptyDir` data has no built-in quota. Per-environment managed parents live under this root; only leaf directories (mode `0777` for the image identity) are bind-mounted, with private parents kept host-side. |
| `shell.cri.pruneUnconfiguredEnvironments` | `false` | Boolean. Applies once at startup to this instance's owned sandboxes. `false` warns about each unconfigured/retired sandbox and leaves it untouched and inaccessible through tools; `true` removes each retired sandbox including foreign containers inside it, independent of `conflictPolicy`. Never deletes `hostPath` directories. See [Startup, pruning, and degradation](#startup-pruning-and-degradation). |

### Shell per-environment CRI keys

Every key below is relative to `shell.environments.<name>.cri`; invalid values report the full environment-scoped path such as `shell.environments.development.cri.image`. A CRI entry requires its matching workload block with a non-empty `image` and requires a non-empty global `cri` block. Workload defaults are resolved per entry with no inheritance between entries.

| Key | Default | Meaning and validation |
| --- | --- | --- |
| `prewarm` | `false` | Boolean. Controls startup scheduling only: when `true`, preparation runs in the background after successful startup preparation; `false` prepares lazily on the first authorized valid command. Failures log with the environment name and retry on the next authorized valid command. Inspection never prepares. |
| `lifetime` | `"0"` | Non-negative Go duration; `"0"` means unlimited, and negative or invalid durations are rejected at config load. Measured as absolute age from the workload container's CRI start timestamp, never reset by activity; checked read-only at startup recovery and before valid commands in that environment. |
| `conflictPolicy` | `"Error"` | Exactly `Error` or `Recreate`. `Error` reports conflicts without deleting anything. Opt-in `Recreate` removes all conflicting sandboxes for this environment and instance, including foreign containers inside them, before creating one fresh sandbox and workload. |
| `image` | required | Required non-empty when the entry uses `runtime: cri`; no NUL. The image must provide the configured shell and a startup process that stays alive; the bot injects no keepalive. Operator-only; use `imagePullPolicy` for acquisition behavior. |
| `imagePullPolicy` | `"IfNotPresent"` | Exactly `IfNotPresent`, `Always`, or `Never`. Applied at workload creation/recovery only, never when reusing a healthy workload; a pull-policy change alone does not recreate a healthy workload and takes effect at the next creation/recovery. `IfNotPresent` checks and pulls only when absent; `Always` pulls on every creation; `Never` fails when absent; a lookup error is an infrastructure error distinct from absence. |
| `command` | `[]` | String list; elements contain no NUL. Kubernetes override semantics: both `command` and `args` omitted or empty keep image defaults; non-empty `command` replaces the image entrypoint and is the command run; non-empty `args` with empty `command` supplies arguments to the image entrypoint; both present run `command` with `args`. |
| `args` | `[]` | String list; elements contain no NUL. Omitted/empty or combined semantics as above with `command`. No keepalive command is injected; a workload that exits immediately is diagnosed with guidance to configure a long-lived startup process. |
| `workingDir` | `""` | When non-empty, an absolute container path starting with `/` and without NUL; empty uses the image `WORKDIR`. Per-call `directory` overrides it for one invocation, with a relative per-call path resolved from the effective container working directory (the configured value or image `WORKDIR`). |
| `env` | `[]` | Static `name`/`value` entries with the same name/value/duplicate/NUL rules as host env. Applied as static overrides on top of image `ENV` at container creation: an explicit empty value sets the variable empty, values are never expanded, no bot environment is copied, and there are no per-exec env fields. |
| `resources.limits.cpu` | `"1000m"` | Non-negative Kubernetes quantity parsed by `resource.ParseQuantity`; positive values need at least 1 milli-CPU (`1m`). Omitted uses the default; explicit `"0"` disables the limit (unlimited). Positive CPU maps to a fixed 100000 microsecond period and a quota of milli-CPU × 100 microseconds. |
| `resources.limits.memory` | `"1Gi"` | Non-negative Kubernetes quantity parsed by `resource.ParseQuantity`; positive values need at least 1 byte. Omitted uses the default; explicit `"0"` disables the limit (unlimited). Positive memory sets both memory and swap limits to the same byte value, disabling additional swap; unlimited memory sets neither. Limits cover all workload processes collectively. Enforcement is trusted from CRI without cgroup or Docker inspection, and silently ignored runtime limits can go undetected; creation/start errors are surfaced. |
| `securityContext.runAsUser` | omitted | Optional non-negative integer. Omitted uses the image identity (often root/0) and logs a per-environment startup warning recommending an explicit value; `0` is explicit root. Numeric values must be integers: YAML floats such as `1000.0`, non-finite values, and invalid typings are rejected rather than truncated to `0`. |
| `securityContext.runAsGroup` | omitted | Optional non-negative integer; when set, `runAsUser` must also be set. Omitted uses the image identity/primary group; `0` is explicit group root. Integer decoding follows the same strict rules as `runAsUser`. |
| `securityContext.allowPrivilegeEscalation` | `false` | `false` (default) maps to CRI `NoNewPrivs: true`; `true` enables privilege escalation. Privileged mode and capability additions are never mapped. |
| `securityContext.readOnlyRootFilesystem` | `false` | Maps to a read-only container root filesystem. CRI background logs always use the fixed path `/tmp/tg-harness-shell-<32 hex>.log` inside the container, so `/tmp` must be writable. When this is `true` and the global `shell.cri.emptyDirRoot` is set, an implicit disk-backed `emptyDir` named `tg-harness-tmp` is mounted at `/tmp` unless an explicit mount path cleans to `/tmp`; otherwise provide writable storage at `/tmp` (for example by bind mounting a writable location at `/tmp`). |
| `securityContext.seccompProfile.type` | `"RuntimeDefault"` | Exactly `RuntimeDefault`, `Localhost`, or `Unconfined`. `RuntimeDefault` asks the CRI runtime for its default profile; `Localhost` loads `localhostProfile`; `Unconfined` disables workload seccomp and logs a per-environment startup warning. The sandbox always requests `RuntimeDefault` regardless of this setting. The effective type and profile path are part of the config hash. |
| `securityContext.seccompProfile.localhostProfile` | `""` | Required for `Localhost` and forbidden otherwise: a clean absolute path without NUL. The runtime host must be able to read the profile file. Keep the profile and its parent directories outside writable mounts and filesystem tool write grants. Changing file contents in place is not detected by the hash; use a new path to force replacement. |
| `securityContext.capabilities.drop` | `["ALL"]` | Omitted `capabilities.drop` uses `["ALL"]`; an explicit `[]` drops none. Entries must be non-empty, unique strings without NUL. `capabilities.add` is unsupported and never mapped. |
| `volumes` | `[]` | Named volumes with exactly one source: `hostPath` (`hostPath.path` and `hostPath.type`) or `emptyDir: {}` (an empty mapping only; `medium`/`sizeLimit` options are unsupported). Names are non-empty, unique, NUL-free, and must not be the reserved implicit `/tmp` volume name `tg-harness-tmp`. `hostPath.path` must be a clean absolute host path without NUL, must not be `/`, must not contain symlinked components, and must not overlap the CRI runtime endpoint socket path, global `shell.cri.emptyDirRoot`, or that environment's `Localhost` seccomp profile; `hostPath.type` is exactly `Directory` or `DirectoryOrCreate`. `Directory` requires an existing directory; `DirectoryOrCreate` creates a missing directory and parents with mode 0755 and rejects an existing non-directory. Only volumes referenced by at least one configured mount are provisioned, in configuration order, during workload creation/recovery for that environment; unreferenced volumes are validated syntactically but never provisioned. `shell_info` never provisions. |
| `volumeMounts` | `[]` | Entries reference an existing volume `name`, give an absolute unique `mountPath` without NUL, and default `readOnly` to `false`. Duplicate mount paths are rejected; nested or overlapping mount paths are accepted syntactically and their visibility/precedence is runtime-dependent and not normalized. Mounts are passed to CRI in configuration order with host and container paths that may differ, without relabeling or uid/gid mapping; mount ordering is canonicalized for hashing. `emptyDir` mounts share one writable leaf per volume within the workload; the implicit `/tmp` mount appears in `shell_info` when enabled. |

### Presence, empty, zero, and validation semantics

- **Environment selection:** Enabled with no `environments` and no global `cri` yields the built-in `host` environment. A global `cri` block without `environments` errors. A CRI environment requires a non-empty global `cri` block; a host-only configuration may retain a valid global `cri` block for inspection/cleanup. An explicit mapping replaces the built-in set; one declared entry is the default, while multiple entries require an explicit `default_environment` matching a normalized name exactly. Never infer a runtime or default from YAML order or a name.
- **Viper normalization and names:** Viper lowercases mapping keys recursively; declarations are normalized to lowercase before validation, and `default_environment` values are not lowercased and must be written lowercase to match exactly. Selectors match configured names exactly with no case folding or trimming. Quote numeric-looking names and references in YAML. Explicit empty or null `environments` or global `cri` blocks are rejected, as are old single-runtime keys such as `shell.runtime`, `shell.host.*`, and global workload keys such as `shell.cri.lifetime`, `shell.cri.image`, or `shell.cri.volumes`; there are no compatibility aliases or automatic conversion. Duplicate keys and YAML aliases remain parser/Viper-resolved.
- **Omitted versus explicit values:** An omitted `host.inheritEnv` uses the five-name default while `inheritEnv: []` inherits nothing. An omitted `capabilities.drop` uses `["ALL"]` while explicit `capabilities.drop: []` drops none. Omitted CPU or memory limits use defaults while explicit `"0"` disables that limit (unlimited). Missing `resources`, `limits`, `securityContext`, or `capabilities` subtrees apply defaults; empty nested maps decode identically to their absence. An omitted or empty seccomp profile uses `RuntimeDefault`; `Localhost` requires `localhostProfile` while other types reject it; the opposite runtime block is rejected even when empty or null.
- **Per-entry validation:** Every entry is validated before startup, including unused and lazy entries, with environment-scoped paths such as `shell.environments.development.cri.image` and `shell.environments.local.host.workingDir`. `runAsUser: 0` is explicit root, distinct from an absent `runAsUser`, which leaves the image identity and logs a per-environment startup warning. `runAsGroup` without `runAsUser` is rejected. Integer fields reject floats (including integral `1000.0`), infinities, and NaN instead of silently coercing them. Negative user/group IDs, negative quantities, invalid durations, invalid endpoint/instance-label/pull-policy/conflict-policy/hostPath-type enums, duplicate env names, duplicate volume names, duplicate mount paths, unknown volume references, non-clean host paths, relative CRI working directories or mount paths, and invalid seccomp profiles fail validation with key-naming errors; a relative `host.workingDir` is allowed and resolves against the bot process working directory.
- **Metadata and secrets:** Static env and volume/security settings are secret-free in metadata: labels contain the ownership labels plus `tg-harness.io/environment`, container annotations contain `tg-harness.io/config-hash` (`sha256:<lowercase hex>`), `tg-harness.io/empty-dir` (generation name) when managed emptyDir mounts are used, and `tg-harness.io/empty-dir-root` (root fingerprint) for managed temporary storage, and sandbox annotations contain `tg-harness.io/sandbox-seccomp`. Raw environment values are never written to labels or annotations.
- **Disabled sections:** Disabled malformed sections are ignored completely. Enabled validation checks shared settings, the global CRI block when present, and every environment entry; a malformed unselected environment or lazy entry still fails configuration validation.

### Combined configuration example

The [template](../config-template.yaml) documents the same keys with disabled defaults and a commented mixed example. The example explicitly enables shell access, mixes a host environment with a CRI environment, and selects a default; image, startup, workspace, user IDs, storage, and lifetime are deployment choices.

```yaml
shell:
  enabled: true
  default_environment: development
  shell: bash
  timeout: 60s
  max_output_bytes: 32768
  cri:
    runtimeEndpoint: unix:///run/cri-dockerd.sock
    instanceName: my-workspace          # optional; falls back to bot-<telegram_bot_id>
    emptyDirRoot: /var/lib/tg-harness
    pruneUnconfiguredEnvironments: false
  environments:
    host:
      runtime: host
      description: Local project files
      host:
        workingDir: .
        inheritEnv: [PATH, HOME, LANG, USER, TZ]
    development:
      runtime: cri
      description: Debian shell with a temporary workspace
      timeout: 300s
      max_output_bytes: 65535
      cri:
        image: docker.io/library/debian:bookworm-slim
        command: ["sleep"]
        args: ["infinity"]
        workingDir: /workspace
        lifetime: 24h
        prewarm: true
        conflictPolicy: Error
        volumes:
          - name: workspace
            emptyDir: {}
        volumeMounts:
          - name: workspace
            mountPath: /workspace
```

For this mixed configuration, omit `environment` or pass `"default"` to execute in `development`, pass `"host"` to execute on the host, and call `shell_info` with `{}` to list `default_environment` and both environments. The global `emptyDirRoot` is required because `development` mounts an `emptyDir`; prepare it as a real private mode-0700 directory owned by the bot user (see [EmptyDir storage and cleanup](#emptydir-storage-and-cleanup)). To use only a local host environment, replace the mapping with:

```yaml
shell:
  enabled: true
  default_environment: local
  environments:
    local:
      runtime: host
      host:
        workingDir: .
```

A minimal CRI-only configuration keeps the global block and declares one CRI entry, which is the default automatically:

```yaml
shell:
  enabled: true
  cri:
    runtimeEndpoint: unix:///run/cri-dockerd.sock
    instanceName: my-workspace
  environments:
    development:
      runtime: cri
      description: Debian shell with a temporary workspace
      cri:
        image: docker.io/library/debian:bookworm-slim
        command: ["sleep"]
        args: ["infinity"]
        workingDir: /tmp
```

A host directory must exist and permit access by the configured user. A global `cri` block is valid with only host entries for inspecting or pruning retired CRI workloads. Set `conflictPolicy: Recreate` only when removing unexpected members of that environment's sandbox is acceptable. Use `"0"` for unlimited lifetime. A running container may remain alive after bot shutdown. To use a temporary writable volume, add `emptyDir: {}` to an environment volume, reference it from that environment's `volumeMounts`, and set the global `shell.cri.emptyDirRoot` to a private mode-0700 directory owned by the bot user; with `readOnlyRootFilesystem: true` and `emptyDirRoot` set, an implicit `emptyDir` named `tg-harness-tmp` is mounted at `/tmp` for that environment unless an explicit mount path cleans to `/tmp`.

### Environment selection and JSON contracts

Both tools accept an optional string `environment`. Selector resolution happens after actor authorization and strict JSON decoding, before shell dialect parsing, filters, directory resolution, timeout validation, or workload preparation. Unknown names return the same actionable error from both tools with sorted available names and the concrete default, for example `Unknown environment "golang". Available environments: development, host, python. Default: development.`; they never fall back, run a command, or contact CRI.

| Selector | `execute_command` | `shell_info` |
| --- | --- | --- |
| Omitted or `""` | Execute in default environment | List environments (overview) |
| `"default"` | Execute in default environment | Inspect default environment (detail) |
| Exact configured name | Execute in that environment | Inspect that entry (detail) |
| Anything else | Actionable tool error | Actionable tool error |

Tool descriptions and schemas are static and independent of loaded configuration: no dynamic enums, names, or descriptions. `execute_command` accepts required non-empty `command` plus optional `directory`, `timeout`, `background`, and `environment`; `shell_info` accepts only optional `environment`. Both reject unknown fields, duplicate or case-variant keys, null, wrong types, and trailing JSON with actionable errors.

`shell_info` overview (omitted or `""`) uses configuration alone with zero CRI calls and no image query. It returns `default_environment` and an `environments` object keyed by name; each entry contains `runtime`, `shell`, `working_dir` (configured value only: host configured `working_dir` or empty; CRI configured container working directory or empty), optional `description`, and CRI-only `image`. Detail (`"default"` or an exact name) returns `environment`, optional `description`, `runtime`, `shell`, `working_dir` (preserving effective absolute host resolution; configured container working directory for CRI), `timeout`, and `max_output_bytes`. CRI detail additionally returns `image`, `lifetime`, `container_status`, `recreation_pending`, and `mounts` in configuration order with snake_case fields: `name`, `host_path` (omitted when empty), `empty_dir` (omitted when false or not an emptyDir), `mount_path`, `read_only`, and `filesystem_accessible`. `emptyDir` mounts include `empty_dir: true`, omit `host_path`, and report `filesystem_accessible: false`; the implicit `tg-harness-tmp` mount at `/tmp` appears when enabled. `container_status` is `running`, `expired`, `outdated`, `stopped`, `unready`, `missing`, `conflict`, or `unavailable`; `recreation_pending` is true when the next authorized valid command may create or replace the workload (`missing`, `unready`, `stopped`, `outdated`, `expired`, and `conflict` under `Recreate`) and false for `running`, `conflict` under `Error`, and `unavailable`. `expired` may still be running; `unavailable` is unknown, never reported as `stopped`. Host detail and overview make zero CRI calls; CRI detail discovers only the selected environment and never mutates, probes, pulls, provisions, or prepares it. Responses omit environment variable names/values, secrets, runtime endpoint/connection details, instance identity, image environment contents, and Python inventory.

Every completed, timed-out, and background-started `execute_command` JSON result includes the resolved `environment` name. Status-specific fields remain: `completed` adds `environment` to `status`, `exit_code`, `stdout`, `stderr`, `duration_ms`, `truncated`, and optional `message`; `timeout` adds `environment` and still omits `exit_code`; `started` keeps `pid` and `log_file` plus `environment`. Foreground timeout may only shorten the selected environment's timeout; explicit timeout with `background: true` is rejected; the background acknowledgement deadline is separate from process lifetime.

### Command filters and the background operator

After actor authorization, strict JSON decoding, environment resolution, and argument validation, `execute_command` parses the command once with `mvdan.cc/sh/v3/syntax` in the selected environment's configured shell dialect (`sh` POSIX, `bash` Bash, `zsh` Zsh with experimental parser support; `sh` and `bash` are authoritative) and runs the fixed ordered [command filter chain](../internal/ai/tools/shell/filter.go) shared by direct and deferred calls, both runtimes, and both execution modes. Each filter receives the trusted caller context and the validated request and returns nil or an actionable deny error; it never rewrites or executes the command. The mandatory first filter, `backgroundOperatorFilter`, rejects a trailing top-level shell background operator `&` (regardless of the `background` flag, including before a trailing comment) with guidance to remove the trailing `&` and use `background: true`. Quoted or escaped ampersands, logical `&&`, redirections such as `2>&1`, heredoc data, `cmd & wait`, and `(cmd &)` remain valid. The second slot is `allowAll` in v1; a future policy can replace only that slot. There is no command allowlist, filter configuration, priority registry, command rewriting, shell history, `list_allowed_commands`, or `list_recent_commands`; the command text is never rewritten. This syntactic guardrail is not a sandbox: deliberate detachment, nested interpreters, and scripts can still run arbitrary commands. Rejection occurs before recovery, image pull, log creation, or process/stream start.

### Kubernetes subset, security, and mounts

Only the documented subset is mapped. Unsupported Kubernetes fields are never mapped: `valueFrom`, `envFrom`, secrets/config maps, host-variable expansion, `privileged`, `capabilities.add`, host networking, port publication, DNS overrides, probes, lifecycle hooks, devices, AppArmor, firewall/NetworkPolicy management, CNI setup, `emptyDir` options such as `medium`/`sizeLimit`, and hostPath types beyond `Directory`/`DirectoryOrCreate`. The workload joins the PodSandbox network namespace; network access depends on runtime and operator configuration, and the bot provides no egress policy.

Kubernetes-similar fields have deliberate differences: `seccompProfile.localhostProfile` is a clean absolute runtime-host path rather than Kubernetes' relative profile path; `emptyDir` accepts only the empty mapping `{}` and requires the non-Kubernetes global `shell.cri.emptyDirRoot` extension; `hostPath.type` is required (no default); `imagePullPolicy` defaults to `IfNotPresent` and `allowPrivilegeEscalation` defaults to `false` (`NoNewPrivs: true`); disk-backed `emptyDir` has no quota. CRI v1 `LinuxContainerResources` has no pids limit field and cri-dockerd v0.4.11 does not map `PidsLimit`/`Unified`, so no pids key is offered; process limits remain an external systemd/cgroup bound (for example the service unit's `TasksMax=80%`).

Security defaults are `allowPrivilegeEscalation: false` (`NoNewPrivs: true`), `readOnlyRootFilesystem: false`, `capabilities.drop: ["ALL"]`, and seccomp `RuntimeDefault` for both the sandbox and each workload container, with image identity when user/group are absent (startup logs per-environment warnings when `runAsUser` is omitted and when seccomp is `Unconfined`). Each container shares the host kernel, may run as root under image defaults, can modify any writable bind mount, and shares its workload and network with all admitted chats and groups that select that environment. Keep the CRI management socket outside all workload mounts. Across all environments, the protected-path inventory covers every `hostPath` volume source, the runtime endpoint socket path, and every configured localhost seccomp profile, checked with lexical and symlink-resolved prefix tests. `emptyDirRoot` and managed temporary-storage parents must not overlap any protected path, including prefixes awaiting creation. Each workload's hostPath mounts must not overlap `/`, the runtime endpoint socket, global `emptyDirRoot`, or its own Localhost seccomp profile. HostPath provisioning rejects `/`, non-clean paths, symlinks or symlinked ancestors, existing non-directories; existing symlinks on the resolved path are rejected with `os.Lstat`. Filesystem tool roots and shell mounts are independent grants: a read-only shell mount does not remove an authorized filesystem writer, and files can change between validation and later reads or attachments. `filesystem_accessible` in `shell_info` is true only for a hostPath mount when the active filesystem service's resolution boundary permits the host mount root itself (disabled filesystem tools, an empty/invalid root set, a mount root outside allowed roots, or only a nested subdirectory grant yields false); it is false for `emptyDir` mounts. It cannot prove OS access, namespace identity, or every descendant's permissions. `shell_info` is strictly read-only: it never probes, pulls images, provisions `DirectoryOrCreate`, creates directories, creates/recreates/stops/removes workloads, or renews expiry, and it omits environment variable names/values, secrets, runtime endpoint/connection details, instance identity, image environment contents, and Python inventory.

The bot checks both configured and resolved socket and profile paths against host mounts before provisioning, before container creation, and on reuse. A read-only mount may contain a profile. No mount may expose the management socket or the configured `emptyDirRoot`. The bot and runtime must see the same host paths. Keep path ancestors under trusted control and avoid bind-mount aliases. CRI accepts path strings, so these checks cannot prevent a concurrent rename during runtime mount setup.

### Startup, pruning, and degradation

- **Startup order:** Configuration validation and service construction (`Effective`, `NewService`) failures follow ordinary registration abort/rollback: tools are not left registered, initialization fails, and the service closes a constructed shared CRI client once. Without a global `cri` block, CRI is skipped entirely. With a global `cri` block, startup creates one shared client and synchronously inventories sandboxes for this instance by the three ownership labels, checks filesystem safeguards, and performs the prune/warning pass before serving tools or starting prewarm work. Matching configured CRI environments are not pruned.
- **Degradation:** Any startup preparation failure (unavailable runtime, failed inventory/safeguard/root check, partial prune, or deadline expiry) is logged with structured stage, environment/resource identity, and actionable error. By design, startup continues: both tools remain registered, host environments remain usable, prewarm is skipped, and prune is not retried until the next restart. The next authorized valid command in a CRI environment retries per-environment recovery. Config or construction failures are not degraded this way and abort initialization. Missing instance identity (no configured `instanceName` and bot ID ≤ 0) is a preparation failure; CRI commands return the actionable identity error and never use `bot-0`.
- **Pruning classification:** A sandbox owned by this instance whose `tg-harness.io/environment` label is missing or not a configured CRI environment is unconfigured. A configured host environment name is unconfigured for pruning; an explicit host-only configuration with a global `cri` block makes every owned sandbox unconfigured, allowing cleanup of all retired workloads. Renaming a CRI entry or converting it to host retires its old workload. Other instances' sandboxes are never candidates.
- **Warn-only versus prune:** With `shell.cri.pruneUnconfiguredEnvironments: false` (default), startup logs a warning for each unconfigured sandbox and leaves it untouched; it is inaccessible through the tools, and restoring a matching CRI environment allows normal reuse/conflict handling. With the flag `true`, startup removes each retired sandbox including foreign containers inside it, independent of `conflictPolicy`, and logs each removal with environment and sandbox identity. The sandbox is the ownership unit. `hostPath` directories and their contents are never deleted.
- **Failure handling and cleanup limits:** Every candidate is attempted despite individual failures; errors aggregate environment names or sandbox identifiers. Confirmed removal or confirmed temporary-directory cleanup failures are logged and fail startup preparation for the log-and-continue path; there is no rollback. A later startup rediscovers remaining resources. If CRI metadata disappeared before disk cleanup, automatic retry cannot be guaranteed; warnings name the affected location and manual-cleanup guidance. Missing or duplicate sandbox IDs are rejected rather than guessed. See [Migration and rollback](#migration-and-rollback) for old single-runtime cleanup and rollback details.
- **Prewarm:** After successful startup preparation, each CRI environment with `prewarm: true` is prepared in the background using normal discovery/reuse/creation/readiness; failures log with the environment name and retry on the next authorized valid command in that environment. Environments with `prewarm: false` prepare on first execution. Concurrent prewarm and command execution for one environment coordinate through its shared lifecycle guard; unrelated environments progress independently. Prewarm is canceled on shutdown, and inspection never prepares a workload.
- **Instance uniqueness:** Keep one running installation per instance identity on a CRI runtime. Reusing an identity can let one installation prune or recreate another's workloads. Concurrent installations on one runtime require distinct `shell.cri.instanceName` values (configure it explicitly when relying on bot-ID fallback could collide).

### Lifecycle, config hash, and recovery

- **Per-environment isolation:** Each environment has its own executor and lifecycle state. CRI environments share one CRI client when the global block exists, but own separate sandboxes, workload containers, lifecycle guards, readiness caches, and emptyDir parents even when images and settings are identical. A change to another environment, the default selection, a description, or `prewarm` does not trigger replacement. Lifecycle locks and recovery for one environment do not serialize unrelated environments.
- **Identity labels and names:** Sandboxes and workload containers carry `app.kubernetes.io/managed-by=tg-harness`, `app.kubernetes.io/component=shell`, `app.kubernetes.io/instance=<instance name>`, and `tg-harness.io/environment=<environment name>`. The sandbox metadata name is `<owner>-<environment>`, in namespace `tg-harness`; the workload container metadata name is `shell`. The owner is the lowercase instance name with dots and underscores replaced by hyphens. To fit 63 characters, each part gets up to 31 characters plus any space the other leaves unused. Display names can coincide. Discovery uses the full original labels. The sandbox annotation `tg-harness.io/sandbox-seccomp: RuntimeDefault` records its seccomp request. The container annotation `tg-harness.io/config-hash` is `sha256:<lowercase hex>` (hash version 2).
- **Image acquisition and readiness:** Image pull policy applies at workload creation/recovery, not when reusing a healthy container. A failed readiness probe or startup check logs the stage and likely cause (socket, adapter, image pull, sandbox/container, exited startup process, missing shell, unreachable loopback listener) without logging the session URL. The probe runs `true` through the configured shell via the normal CRI Exec/stream path inside the real workload and requires exit status 0; a verified container skips repeat probes, while an unverified or recreated container probes on the next authorized valid command. A successful probe proves execution at that moment only.
- **Config hash and drift:** The hash covers canonical deterministic serialization of effective per-environment image, command/args, workingDir, sorted static env, effective limits (distinguishing unlimited), effective security context including seccomp type and localhost profile path, effective `emptyDirRoot` when temporary storage is used, and mounted-only volume/mount configuration in fixed field order. It excludes lifetime, conflict policy, runtime endpoint, instance name, shell name, image pull policy, tool timeout, output limit, description, prewarm, default selection, other-environment settings, runtime metadata, and unreferenced volumes. Discovery compares the stored annotation to the effective hash; a mismatch (including any version-1 hash) marks the workload `outdated` and triggers recreation of that environment's workload, discarding its old writable layer. Hashes never select or delete resources, and no raw environment values enter metadata.
- **Lifetime:** Lifetime is absolute age from that workload container's CRI start timestamp with no activity reset, timer, polling loop, or idle check. The first authorized valid `execute_command` in the environment after expiry recreates its workload from the configured image regardless of active foreground or background work: the old writable layer is discarded, processes in that container are interrupted (including other chats' work), bind-mounted host files persist including partial writes, container-local background logs under `/tmp` disappear unless `/tmp` is backed by persistent storage, and an old PID may refer to an unrelated process. A replaced `emptyDir` generation is retired only after CRI confirms removal of the old container; a reused container keeps its generation and files, and failed or ambiguous CRI removal never triggers a directory sweep. Idle expiry triggers nothing; `shell_info` reports `expired` and `recreation_pending: true` without renewal. A missing or unusable start timestamp is an operational discovery error.
- **Conflicts:** Conflict handling precedes ordinary recovery for the selected environment. Multiple owned sandboxes for that environment or any container in its sandbox that is not exactly one expected workload container (four labels plus metadata name `shell`) is a conflict. Default `conflictPolicy: Error` reports without deleting anything. Opt-in `Recreate` removes all conflicting sandboxes for that environment and instance verified by ownership labels, including foreign members, then creates one fresh sandbox and workload; `Recreate` evidence collection uses discovery container annotations for one owned sandbox and re-lists containers per sandbox when multiple owned sandboxes exist, and a re-list failure logs a warning and still removes the sandbox, leaving unattributable storage to warn/leave. Labels are discovery hints, not authentication or a distributed lock; never select or delete resources by configuration hash; use distinct instance names for concurrent installations of the same bot.
- **Recovery and guard:** Discovery runs inside the selected environment's single-flight guard from the start, listing owned sandboxes for that environment including stopped sandboxes and all containers per sandbox without state filtering; a failed list/status is an operational error proving neither absence nor conflict. Missing resources are created; a healthy matching unexpired workload is reused; a stopped, expired, or outdated workload is recreated; a ready sandbox missing its workload gets one; an unready sandbox is replaced with its workload. A legacy sandbox without the `tg-harness.io/sandbox-seccomp: RuntimeDefault` annotation is treated as unready and replaced, because an existing sandbox cannot acquire seccomp through container-only creation. Mounted volumes, the emptyDir root, and the image are prepared before destructive/creation effects; a container disappearing between ensure and exec is an infrastructure error, and any failure returns a staged error for fresh discovery on the next valid call. Ensure including the bounded probe runs inside the guard and the guard is released before user-command streaming; recovery does not wait for active user jobs, and expiry recreation may interrupt them.
- **Startup and recovery deadlines:** Internal deadlines are fixed constants: 30 seconds per CRI unary management/status/Exec-negotiation RPC, 5 minutes for image pull, 15 seconds for stream establishment (also bounded by remaining foreground timeout), 60 seconds per probe attempt, 60 seconds for the startup/ensure attempt, and 30 seconds for background launcher control. No new config key changes these bounds. Preexisting startup inventory/prune is bounded per RPC; prewarm uses the normal 60-second ensure attempt.
- **Shutdown:** Normal shutdown cancels prewarm, stops new calls, waits for in-flight calls and prewarm workers, and closes the shared CRI client once (including failure paths), while leaving sandboxes, workloads, and host background children running. `ToolExecutor.Close` closes the shell CRI connection, joining errors with MCP close, without stopping workloads or killing host background children.

### EmptyDir storage and cleanup

`emptyDir` volume data is disk-backed with no built-in quota or RAM-backed mode. The global `shell.cri.emptyDirRoot` must be a private real directory owned by the bot user with mode `0700`, without symlinks. Under it, each environment gets a managed parent `tg-harness-<sha256 hex>` derived from the runtime endpoint, instance name, and environment name; each workload that uses temporary storage gets a generation directory (`work-[0-9]+`) under its environment parent. Repeated mounts of one volume share its leaf; distinct volumes and environments remain separate. A new container gets a fresh generation; a reused container keeps its generation and files. Container annotations record `tg-harness.io/empty-dir` (generation basename) and `tg-harness.io/empty-dir-root` (`sha256:<hex>` fingerprint of the configured root).

If local preparation fails before calling CRI, the bot attempts to remove the unfinished generation. The previous generation is removed only after CRI confirms removal of that individual container, requiring matching ownership, a usable environment label (not `host` or `default`), matching root fingerprint annotations, and safe path boundaries; failed or ambiguous CRI calls never trigger a directory sweep. Replacing a whole sandbox (legacy unready sandbox, `conflictPolicy: Recreate`, or prune), a failed `CreateContainer` after mounts were prepared, external deletions, ambiguous CRI errors, changing `emptyDirRoot` or `instanceName`, removing the last temporary mount, and private subdirectories owned by another UID can leave orphan `work-*` generation directories on disk. Metadata never supplies arbitrary paths, foreign members' annotations are never used to infer storage, and missing environment labels are never guessed. If storage cannot be attributed safely, including a missing or changed root or absent/mismatched fingerprint, the bot warns and leaves the directory. For manual cleanup, stop the relevant server, verify the old container is gone and that no other process uses the directory, use the original root before changing or removing it, remove only verified unused generation directories (or unused instance/environment parents), and use a dedicated filesystem with a quota if disk exhaustion matters. Never delete the whole `emptyDirRoot` blindly.

### Transport and cri-dockerd

CRI management and Exec negotiation use plain gRPC over the configured Unix socket with insecure local transport; command streams use Kubernetes `remotecommand` only (no Docker CLI, direct Engine/Moby SDK, custom stream protocol, or `ExecSync`, whose 16 MiB cap and lack of partial timeout output do not meet the contract). Before dialing, the returned session URL must be `http` with an explicit valid port, non-empty path, no userinfo, and a loopback IP literal (127.0.0.0/8 or ::1) or `localhost`; wildcard and non-loopback destinations are rejected with operator guidance. Redirects are rejected and never followed. SPDY is primary and WebSocket V5 secondary through the fallback executor. In the fallback predicate, an observed 101 response means the switched-protocol stream was established, a 3xx response is a redirect (rejected and never followed), and any other observed HTTP response means the listener rejected the upgrade before a stream existed. Fallback occurs only after an observed non-101/non-3xx HTTP upgrade rejection with no 101 response, no output byte, live context, and no URL-policy error; any transport failure without an observed HTTP response (including dial/connection refusal, reset, EOF, or timeout) returns a launch-stage error with loopback reachability guidance, never falls back, and never replays. Failures after an observed 101 or any output byte are terminal for the call; post-upgrade transport/stream/decode failures report an unknown outcome without replay. The session URL is never logged, returned, or embedded in errors; URL-bearing errors are sanitized. Stream contexts carry a discard contextual klog logger that suppresses client-go V(4) messages, while package-global klog remains at its default verbosity, is not routed to operational logs, and verbosity is not raised. Loopback connections use standard no-proxy behavior and introduce no TLS or userinfo. Using CRI with Docker requires Docker Engine with cri-dockerd v0.4.11 and must configure the adapter's mandatory `--streaming-bind-addr=127.0.0.1` (or another reachable loopback IP); the default binds all addresses, and the bot refuses wildcard/non-loopback destinations. An unreachable streaming listener is diagnosed with loopback bind/reachability guidance without logging the URL; a bot in a separate network namespace can reach the mounted Unix socket yet fail the stream connection. No compatibility is claimed for containerd or CRI-O; only cri-dockerd v0.4.11 is targeted, and live interoperability requires the manual live CRI acceptance gate.

### Migration and rollback

The named-environment schema replaces the old single-runtime schema. Old files are rejected when shell is enabled; there is no conversion, compatibility alias, or runtime inference. Common mappings:

| Old single-runtime key | Named-environment replacement |
| --- | --- |
| `shell.runtime` | Remove; each `shell.environments.<name>.runtime` is required. A minimal `enabled: true` still yields the built-in `host`; explicit mappings replace it. |
| `shell.host.*` | `shell.environments.<name>.host.*` for each host entry. |
| `shell.cri.runtimeEndpoint`, `shell.cri.instanceName`, `shell.cri.emptyDirRoot`, `shell.cri.pruneUnconfiguredEnvironments` | Remain under the global `shell.cri` block, now paired with an explicit `environments` mapping. `instanceName` is optional with bot-ID fallback; `pruneUnconfiguredEnvironments` defaults to `false`. |
| `shell.cri.lifetime`, `shell.cri.conflictPolicy`, `shell.cri.image`, `shell.cri.imagePullPolicy`, `shell.cri.command`, `shell.cri.args`, `shell.cri.workingDir`, `shell.cri.env`, `shell.cri.resources`, `shell.cri.securityContext`, `shell.cri.volumes`, `shell.cri.volumeMounts` | Move under `shell.environments.<name>.cri.*` for each CRI entry. Add `shell.environments.<name>.cri.prewarm` (default `false`) where startup background preparation is desired. |

Old single-runtime workloads lack the `tg-harness.io/environment` label and are therefore unconfigured to the new code: at startup they are warned about or removed depending on `shell.cri.pruneUnconfiguredEnvironments`, and they are never adopted as a configured environment. Old emptyDir generations lack the `tg-harness.io/empty-dir-root` fingerprint and are left on disk with manual-cleanup guidance; the new code does not guess a missing environment or sweep directories. To roll back after running named environments, clean up new per-environment sandboxes before returning to single-runtime code (old three-label discovery would see multiple sandboxes as conflicts). Disabling `shell.enabled` stops registration, CRI initialization, and probing immediately but does not delete running workloads; remove them by their four labels (`app.kubernetes.io/managed-by=tg-harness`, `app.kubernetes.io/component=shell`, `app.kubernetes.io/instance=<instance>`, and `tg-harness.io/environment=<environment>`) and check the original `emptyDirRoot` for `tg-harness-<digest>` parents. There is no bot database migration or persisted bot state.

### Actor matrix and legacy retirement

| Surface | Scope | Shell tools |
| --- | --- | --- |
| Main chat / missing scope marker | `ScopeMain` or absent | Allowed |
| Leaf and fork subagents (including Aletheia role executions) | `ScopeSubagentLeaf` | Allowed |
| Orchestrator sessions | `ScopeOrchestrator` | Allowed |
| Cron runs | `ScopeCron` | Allowed |
| Wiki query/tool-search | `ScopeWiki` | Denied; excluded from schemas, catalog/search, and `call_tool` |
| Dreaming | `ScopeDreaming` | Denied; Dreaming allowlist/guard excludes |
| Internal summarization | `ScopeSummarization` | Denied; schema lists and `ScopeExclusions` exclude |
| Unknown/future scope values | unrecognized | Denied at execution only, fail-closed; no schema/discovery exclusion is claimed |

Authorization checks the trusted context scope before argument validation, environment resolution, and every side effect on direct, schema, deferred discovery, `call_tool`, and Aletheia paths; schema hiding is defense in depth, never the only control. `ScopeSummarization` is appended to the scope set and stamped at entry to both summarization functions (`summarizeMessages` and `summarizeMessagesWithInstructions`) using overwrite semantics that also withdraws any inherited graph-tools grant (a production no-op retained as defense in depth). Both summarization schema lists exclude `execute_command` and `shell_info`; Wiki's three mirrored exclusion lists contain the native names in place of the removed legacy names, and tool search uses the same scope exclusions. All authorized surfaces can select any configured environment; there is no per-chat filtering, per-chat container, or chat label, and no per-chat isolation is provided.

Legacy external MCP shell exclusion names were removed from production lists and test fixtures without compatibility aliases; native tools remain eager unless explicitly listed in `tool_search.extra_deferred`. A still-configured external MCP shell server can expose its tools independently through generic MCP registration, including after exclusion removal. At startup the bot logs a structured warning when any registered tool still carries the legacy prefix, independent of whether native shell is enabled, and keeps the tools; operators must retire the external MCP shell server and review stale `tool_search` overrides. Generic MCP support is unchanged.

### Results, timeouts, background, and output

`execute_command` returns one JSON object string including the resolved `environment` for every successful status. `completed` includes `environment`, `status: "completed"`, integer `exit_code`, `stdout`, `stderr`, `duration_ms`, `truncated`, and an optional `message` only when host `WaitDelay` abandoned still-open descendant pipes after a natural exit (output may then be incomplete; `truncated` remains budget-only). `timeout` includes `environment`, `status: "timeout"`, `stdout`, `stderr`, `duration_ms`, `truncated`, and an explanatory `message`, omitting `exit_code`. `started` includes `environment`, `status: "started"`, integer `pid`, and `log_file`. Nonzero exits (including natural 124 and a user-command 127 without a launcher marker) are normal completed results; natural exit 124 when the deadline did not fire is completed. A nil streaming result is treated as the runtime's normal-completion report with exit code 0, including a status-less clean EOF and the cri-dockerd adapter's documented nil return when its post-exec inspections still see a running process; the public remotecommand API cannot distinguish these, so this residual ambiguity is accepted and may be observed in the live smoke. Typed nonzero-exit errors yield their code; non-nil transport, stream, or decode failures never complete. Validation, authorization, resolution, filter, launch, and infrastructure failures are tool errors naming the concrete environment after selection; unresolved/unknown requests never fabricate an environment.

Host foreground timeout sends immediate SIGKILL to the command's process group and waits up to a 1-second `WaitDelay`; the timeout result contains partial captured output with a warning and no exit code. CRI timeout only stops the bot waiting and cancels the stream; the process may still be running and writing files, and the result says so without claiming termination. Caller cancellation kills the host process group or closes the CRI stream with a warning that the process may still run and returns an actionable error. A successful recovery followed by a launch failure reports the launch stage without retrying in the same call; post-upgrade failures are unknown-outcome errors and are never automatically replayed. A foreground shell that exits while an earlier backgrounded child still holds the output pipes can keep the CRI stream open until the bot-side deadline, yielding a timeout warning; host mode bounds this with `WaitDelay` and adds the completed warning message.

Background execution (`background: true`) starts a new shell in the selected environment with combined stdout/stderr redirected to an exclusive temporary log and returns only a runtime-local PID and log path; a trailing top-level `&` is rejected instead. In host mode the log is a unique owner-only temporary file, launch failure removes it, and cleanup depends on the system temporary-file policy. In CRI mode the launcher uses a fixed POSIX script with positional arguments, a per-call 128-bit random marker, and a random 128-bit log path `/tmp/tg-harness-shell-<32 hex>.log`; a guarded noclobber subshell (`set -C`) creates the log exclusively and refuses pre-existing files or symlinks without following or truncating them, then the launcher reopens the just-created path for append to attach the child's stdout/stderr, printing a marker with the log-stage indication and exiting 125 on failure (an actionable log-storage error). Another process already sharing that workload's filesystem authority could replace the log path between exclusive creation and this append reopen; v1 accepts that same-workload time-of-check/time-of-use window and provides no stronger cross-chat boundary. The log path is fixed under `/tmp`, so `/tmp` must be writable; with a read-only root filesystem, `emptyDirRoot` provides an automatic writable `/tmp` mount for that environment when configured (unless an explicit mount path cleans to `/tmp`), otherwise provide writable storage at `/tmp` (for example by bind mounting a writable location at `/tmp`). A natural command exit 125 without a marker is completed. The launcher redirects the child, prints its PID, and exits promptly; the bot waits for that control stream under a 30-second deadline and returns `unknown outcome` without replay if completion or a valid positive PID is not observed (the command may have started). An immediate child exit still reports `started`. There is no job manager, job registry, status query, completion notification, log rotation, retention guarantee, cleanup policy, or background timeout; a PID may identify a shell running a pipeline and can be reused, and background logs and workspace files can grow without bound.

Foreground stdout and stderr share the selected environment's `max_output_bytes` budget (environment override → global `shell.max_output_bytes` → 32768). During capture each stream transiently retains bounded head and tail windows (about three times the budget across both streams) while draining to completion. Finalization keeps both streams fully when their total is within budget. Otherwise a stream at or under half the budget is kept fully and the other may use the remainder (for example 2 KiB of stderr allows up to 30 KiB of stdout at the default 32768), and when both exceed half the budget stdout gets `floor(budget/2)` and stderr the remainder (16 KiB each at the default). A shortened stream keeps floor(allowance/2) beginning bytes and the remainder end bytes around the inline marker `... [<N> bytes omitted by output limit; redirect output to a file for complete output] ...` with newlines; the marker is metadata outside the retained byte budget, and a zero allowance yields marker-only text. `truncated` is true only when the budget shortened a stream, not for a timeout. Output is returned in JSON strings where invalid UTF-8 sequences are replaced with the Unicode replacement character while budgets and omitted counts use original bytes. Redirect to a file when complete output is required.

## Aletheia

Source: [Aletheia defaults](../pkg/config/aletheia.go). These settings configure the `aletheia` solve/verify tool (`internal/ai/tools/aletheia`, built on the graph-backed `pkg/aletheia` solver). They do not mean every ordinary message enters it automatically; the model must invoke the tool. See [tools and agents](tools-and-agents.md#aletheia-verification).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `aletheia.enabled` | `true` | Registers the `aletheia` tool. When false, no tool, job owner, or background job is created. |
| `aletheia.max_steps` | `100` | Solver graph step budget; must be greater than 0. |
| `aletheia.validation_retries` | absent (solver default `2`) | Per-role validation retry count after a correctable response error. Absent uses 2; explicit `0` disables retries; must be 0 or greater. No Viper default is registered, so absent and `0` stay distinct. |
| `aletheia.timeout` | `"40m"` | Job deadline as a positive Go duration; empty, unparseable, or non-positive values are rejected at load. Keep at or below `agent_pool.task_timeout` (default `60m`); the pool timeout independently bounds each role call. This interaction is documented, not validated at load. |
| `aletheia.generator_backend` | `"default"` | Base backend name for all roles. When `aletheia.enabled` is true, an empty or unknown name (not a `models[].name` entry or the implicit `"default"` alias) is rejected at configuration load; tool construction rechecks the runtime registry and aborts startup on failure. |
| `aletheia.verifier_backend` | `"default"` | Verifier backend name. Empty inherits `generator_backend`; non-empty names are cross-checked against configured models at load and resolve literally from the runtime registry. Unknown names fail startup. |
| `aletheia.reviser_backend` | `"default"` | Reviser backend name. Empty inherits `generator_backend`; non-empty names are cross-checked against configured models at load and resolve literally from the runtime registry. Unknown names fail startup. |
| `aletheia.instructions` | `""` | Optional instructions shared by every role; blank or whitespace-only text is ignored. |
| `aletheia.generator_prompt.base` | `""` | Empty selects the built-in generator prompt; a non-empty whitespace-only base is rejected at load. |
| `aletheia.generator_prompt.instructions` | `""` | Optional generator-specific instructions; blank or whitespace-only text is ignored. |
| `aletheia.verifier_prompt.base` | `""` | Empty selects the built-in verifier prompt; a non-empty whitespace-only base is rejected at load. |
| `aletheia.verifier_prompt.instructions` | `""` | Optional verifier-specific instructions; blank or whitespace-only text is ignored. |
| `aletheia.reviser_prompt.base` | `""` | Empty selects the built-in reviser prompt; a non-empty whitespace-only base is rejected at load. |
| `aletheia.reviser_prompt.instructions` | `""` | Optional reviser-specific instructions; blank or whitespace-only text is ignored. |

Environment aliases are explicit flat names:

- `TG_BOT_ALETHEIA_ENABLED`, `TG_BOT_ALETHEIA_MAX_STEPS`, `TG_BOT_ALETHEIA_VALIDATION_RETRIES`, `TG_BOT_ALETHEIA_TIMEOUT`, `TG_BOT_ALETHEIA_GENERATOR_BACKEND`, `TG_BOT_ALETHEIA_VERIFIER_BACKEND`, `TG_BOT_ALETHEIA_REVISER_BACKEND`, `TG_BOT_ALETHEIA_INSTRUCTIONS`.
- `TG_BOT_ALETHEIA_GENERATOR_PROMPT_BASE`, `TG_BOT_ALETHEIA_GENERATOR_PROMPT_INSTRUCTIONS`, `TG_BOT_ALETHEIA_VERIFIER_PROMPT_BASE`, `TG_BOT_ALETHEIA_VERIFIER_PROMPT_INSTRUCTIONS`, `TG_BOT_ALETHEIA_REVISER_PROMPT_BASE`, `TG_BOT_ALETHEIA_REVISER_PROMPT_INSTRUCTIONS`.

An explicitly empty environment value is treated as unset, because Viper's `AllowEmptyEnv` is not enabled; clear or override the YAML value instead. Do not use dotted environment names. Different backend names do not guarantee independent evidence or a correct answer.

**Compaction:** every Aletheia role runs mandatory fresh compaction using the shared `orchestrator.compaction` policy (`target_ratio`, `trigger_ratio`, `generation_reserve`, `archive_dir`, `cleanup_prompt`) regardless of `orchestrator.compaction.enabled` and `leaf_enabled`. `archive_dir` must be non-blank (default `./orchestrator_archive`); an explicit blank value fails solver construction per job with a logged, sanitized chat failure.

**Retired keys:** `max_attempts` and `verifier_threshold` are no longer supported. When present in a config file or legacy environment input, each logs one migration warning and is ignored; values are never converted into `max_steps`, `validation_retries`, or verdict settings. Replace `max_attempts` with `max_steps` (and optionally `validation_retries`) and remove `verifier_threshold`; the verifier now returns discrete `approve`, `revise`, `restart`, or `inconclusive` verdicts. Defaults register neither retired key, so clean configurations do not warn. The old flat environment names `TG_BOT_ALETHEIA_MAX_ATTEMPTS` and `TG_BOT_ALETHEIA_VERIFIER_THRESHOLD` are not active bindings.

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
| `delegate_task.max_depth` | `1` | Maximum delegation edges from the caller root. Zero disables delegation. Forks, isolated tasks and fallback each use one edge. |
| `delegate_task.timeout` | `70m` | Delegated task timeout. Empty selects 70m; values below 60m warn and fall back to 70m; invalid duration returns an error. |

Delegated subagents share the application's global agent pool; they do not create an independent worker budget per task. Chat-worker capacity, shared pool admission/queueing, per-task timeouts, and orchestrator dispatch limits are distinct constraints. Raising `max_subagents` alone does not raise pool capacity or guarantee concurrent progress. The `worker` section rejects unknown keys, nested values, noninteger capacities, and nonstring durations; other sections retain tolerant decoding.

## Orchestrator

Source: [orchestrator defaults](../pkg/config/orchestrator.go).

| Key | Default | Meaning and constraints |
| --- | --- | --- |
| `orchestrator.model` | `""` | Optional backend purpose tried after the `orchestrator` agent definition’s `model` and before purpose `agent`. |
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

Summary cleanup resolves candidates per compaction instead of sticking to one fallback: the first available configured `summarization` backend, then the running session backend, then the `default` backend. Provider failures advance to the next candidate. **Privacy:** fallback routing may send removed conversation text, tool arguments, and tool outputs to another configured endpoint or account; configure summarization and default backends accordingly. The local archive remains on disk and is referenced in the replacement summary; reading it back requires a file-read tool available on that session surface with `orchestrator.compaction.archive_dir` in its allowed directories (for native tools, `filesystem.allowed_directories`; for MCP, the server's allowed directories). The read-back heuristic recognizes native `read_file`, `read_multiple_files`, `head_file`, `tail_file`, and `read_file_lines`, matching by substring so MCP-prefixed names containing one of those also qualify. For native read-back, `orchestrator.compaction.archive_dir` must exist when the executor initializes to be accepted by `filesystem.allowed_directories` (a missing entry is dropped with a warning); because that list is global, adding the archive directory exposes archive contents to every filesystem-enabled surface and session, including other chats and agents, with write access, so scope it deliberately. Archive files are published into a private per-session subdirectory (mode `0700`, files `0600`) under `archive_dir`; there is no built-in retention, so owner-managed cleanup must remove those nested session directories (a top-level `archive_dir/*.md` glob misses them) and allow active sessions to finish before removal. `orchestrator.compaction.enabled` affects orchestrator sessions only; `leaf_enabled` affects `delegate_task` leaves and scheduled `RunAsSubagent` runs only. Scheduled subagents use the working backend selected for their effective context mode. Summary cleanup runs inline on the active pool worker. Main-chat compaction (`models[].trigger_compaction_at`, `context_compaction_prompt`, `summarization_prompt`), Dreaming, Wiki compilation, and ordinary cron jobs are separate paths and do not change with these switches; adaptive session cleanup uses only `orchestrator.compaction.cleanup_prompt` or its built-in default. Aletheia roles always use the shared `orchestrator.compaction` policy regardless of these switches, and a blank `archive_dir` fails solver construction per job with a logged, sanitized chat failure (see [Aletheia](#aletheia)).

### Orchestrator prompt migration

Review the visibility of the old prompt before moving it. The bot advertises the `orchestrator` definition by name and description. Models can call it through `delegate_task` as an ordinary leaf and send its instructions to the backend selected for that leaf.

To migrate owner-supplied instructions, create `orchestrator.md` under `agents_dir` and place the old prompt body below the frontmatter.

```markdown
---
name: orchestrator
description: Plans and delegates multi-step work.
---
Plan the requested work and track delegated tasks until completion.
```

Remove `orchestrator.system_prompt_file` from the configuration. An absent definition or blank body selects the built-in system prompt. The session appends `orchestrator.rules_dir` rules in filename order, then any skills declared in the definition. See the [agent routing order](tools-and-agents.md#backend-selection).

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
| `dreaming.model` | `""` | Exact backend name or implicit `default` alias. The graph agent checks this after the agent file’s purpose and before purpose `chat` and the named `default` backend. |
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
