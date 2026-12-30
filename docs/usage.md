# Using the bot in Telegram

This guide is for the owner and members of a self-hosted bot. Complete [getting started](getting-started.md) and [deployment](deployment.md) first; configuration keys below are explained in the [configuration reference](configuration.md).

## Allow users and groups

Access is denied unless you explicitly allow the private user or group. Use numeric Telegram IDs, not usernames:

```yaml
allow_users: [123456789]
allow_groups: [-1001234567890]
admin_users: [123456789]
```

Replace the example IDs with your own. Empty `allow_users` and `allow_groups` lists admit no ordinary private or group messages. Rejected updates are silently ignored, so a missing allowlist entry can look like an offline bot.

Private chats check the sender against `allow_users`. Groups check the chat against `allow_groups`; individual group members do not each need an `allow_users` entry to interact in an allowed group. Treat a group allowlist entry as access for that group's members and conversation.

`admin_users` is a separate permission for admin commands, not a way around the chat allowlist. Every admin ID must be positive and also appear in `allow_users`, or configuration validation fails. A Telegram group administrator is not automatically a bot administrator. These lists are captured at startup; restart after changing them.

## When it answers

| In Telegram | Bot behavior |
|---|---|
| Send a private message | Starts a direct response. |
| Reply to a message sent by this bot | Responds with reply context and accumulated group conversation when available. |
| Mention the bot using Telegram's mention entity | Starts mention handling with accumulated conversation when available. |
| Send ordinary text to an allowed group | Stores it as accumulated context for a later addressed turn, without starting an immediate answer. |

For example, let a group discuss two proposed dates, then send `@YourBot summarize the options and unresolved questions`. The bot can use the messages it received during that discussion. Replying to its answer is another way to continue. Only messages Telegram actually delivers to the bot can enter context; see [operations](operations.md) when group messages appear to be missing.

Accumulated messages belong to the chat, not to an individual member. A reply or mention consumes an accumulation snapshot for its response; small snapshots are formatted directly and larger ones are summarized with a model. Messages arriving later remain available for a later turn. If context preparation fails, the handler can fall back to a direct response, so every answer is not guaranteed to include the full discussion.

### Add instructions while work is running

`steering_mode_enabled` defaults to `true`. A follow-up such as `Focus on the cheaper option and include its limitations` can be incorporated into an active private/reply/mention turn between tool rounds. It need not become a separate answer.

This is opportunistic: it does not interrupt an in-flight model or tool call, and a response without another tool round may finish before seeing the follow-up. Commands, media, stickers, ordinary group messages, and group follow-ups that need a separate accumulation snapshot keep their normal queued handling. Set `steering_mode_enabled: false` to process follow-ups as ordinary queued turns.

## Commands

| Command | Who can use it | Effect in the current chat |
|---|---|---|
| `/compact` | Allowed chat participants | Summarizes the older 75% of the compaction input, archives that history, and retains the recent tail. Reports when there is nothing to compact. |
| `/cleanup_context` | Allowed chat participants | Summarizes all live history together with the prior summary, archives the history, and leaves no live message tail. Reports when there is nothing to compact. |
| `/ping` | Configured `admin_users` only, in an allowed chat | Runs the admin diagnostic command. |

The command menu hides admin commands from ordinary users, but authorization also runs when a command is submitted directly. Neither compaction command is admin-only. In a group, both act on the shared conversation.

Compaction is not a request to forget or delete all data. It preserves a summary and writes archives; it can also refresh agent and skill discovery and trigger enabled wiki compilation. See [memory and context](memory.md) for what persists and [operations](operations.md) for backups and stored files.

## Send and receive images and files

Send a photo, or an image document with an `image/*` MIME type, with a question such as `What does this chart show?`. In a group, mention the bot in the caption or reply to its message to request an answer. Telegram albums are collected into one image turn. The bot downloads inbound images beneath `./images` and gives the model local image references; image understanding needs a configured model with purpose `vision`.

The analysis path decodes JPEG, PNG, and WebP. Stickers have a separate captioning path; animated/video stickers use their preview when available. Support for stickers does not imply support for arbitrary video input.

PDFs and other non-image documents are ignored by this Telegram intake. Voice, audio, and video messages have no registered intake handlers. If an image download fails, the bot can report the intake failure; Telegram download limits and provider availability still apply.

The `attach_files` tool can send existing local files alongside the bot's next text reply. For example, `Send the report at /srv/bot/reports/weekly.txt` is usable only if the file exists and its resolved path is inside `attach_files_allowed_dirs`. The default allowed directory is `./images`; each file must be smaller than 50 MiB. This is an outbound attachment capability, not a general document-upload reader and not a filesystem access grant. Validation resolves the pathname, but Telegram reopens it when sending: keep `attach_files_allowed_dirs` disjoint from writable `filesystem.allowed_directories` (or restrict write exposure) when attachments matter, since overlapping writable roots or existing symlink targets can change what a queued pathname resolves to between validation and delivery.

Native filesystem tools are a separate opt-in feature controlled by `filesystem.enabled` and `filesystem.allowed_directories`. They are disabled by default. When enabled, the assistant can list, search, read, create, edit, and move files only within the configured allowed directories; no allowed directory is configured by default, and an empty allowed list denies every path. Entries are exact literal directory paths, not patterns or globs: each covers its directory and subtree, `*` and paths like `/srv/*` or `~/*` name literal directories named `*` rather than wildcards, and configuring `/` allows all paths but removes confinement and exposes the entire host filesystem read/write to every filesystem-enabled surface and session, so it is not recommended. The same switch includes write access, and there is no read-only mode. Accepted roots are logged at tool construction and reported by `list_allowed_directories`. MCP is not required for these tools when they are enabled; existing MCP filesystem servers remain optional. See the [configuration reference](configuration.md) and [tools and agents](tools-and-agents.md#native-filesystem-tools).

All configured allowed directories are shared by every chat and agent. Tool results pass through the model's normal tool-output handling, so reading and then rewriting JSON-looking files from decoded output can change bytes; use line-numbered reads or verify exact bytes before overwriting when byte-exact preservation matters. Writes are direct and non-atomic, with no locking or serialization between writers: concurrent writes or edits to the same file from different chats, sessions, agents, or processes can overwrite each other's changes (lost updates), and a failed write after truncation may leave empty or partial content. Coordinate or avoid sharing write targets, keep backups, and use `edit_file` `dryRun` preview where appropriate. `edit_file` applies sequential edits in memory with no content-size or expansion cap for preview or actual writes, so compact `replaceAll` edits can grow content dramatically from a small input file; keep edit requests bounded.

## Shell commands

Shell execution is an operator opt-in feature (`shell.enabled`, disabled by default) that adds two model tools: `execute_command` to run a command and `shell_info` to discover and inspect configured shell environments without executing anything. The operator defines named environments under `shell.environments`, choosing each environment's runtime (`host` or `cri`), shell, timeout, output budget, and matching host or CRI settings, and selects the default with `shell.default_environment` when multiple environments exist. The model can select only a configured environment name per call; it cannot change runtime, shell, image, mounts, identity, resources, or security settings. A minimal enabled configuration provides the built-in `host` environment; an explicit mapping replaces it, and host execution is never an automatic fallback from a failing CRI environment.

Ask for outcomes in plain language, for example `List the available shell environments`, `Run ls -la in /workspace using the development environment and summarize the output`, or `Show the shell limits and mounts for development`. All admitted chats and groups can use any configured environment and share that environment's files, processes, logs, network access, and capacity. Different environments have separate executors and, for CRI, separate containers, lifetimes, and storage; per-chat isolation is not provided. Each call starts a fresh shell, so shell variables and `cd` do not persist between calls—pass a working `directory` or make the command self-contained. Keep mounts narrow and keep the CRI management socket outside all workload mounts. A container shares the kernel, may run as root under image defaults, and can modify writable mounts, so operators should apply suitable user, rootfs, and network settings.

When calling `execute_command` yourself, omit `environment` or pass `""` or `"default"` to use the configured default, or pass an exact configured name to select another environment. `shell_info` with no `environment` (or `""`) lists `default_environment` and each environment's `runtime`, `shell`, configured `working_dir`, optional `description`, and CRI-only `image` without contacting CRI. `shell_info` with `"default"` or an exact configured name inspects that environment's limits and runtime details, including CRI status and mounts, without creating or changing anything. An unknown name returns an actionable error with the sorted available names and default; it never falls back or executes.

Foreground commands wait until completion or the selected environment's effective timeout (entry override, shared `shell.timeout`, or `60s` default); a per-call `timeout` may only shorten it. A command exiting with a nonzero status, including 124, is a normal result; only validation, filtering, launch, or infrastructure failures are tool errors. On host timeout the bot sends SIGKILL to the command's process group; on CRI timeout the bot stops waiting and cancels the stream, and the process may still be running and writing files inside that environment's container. If the shell exits while an earlier background child still holds output pipes, the call can wait until the timeout; host mode adds a warning when pipe output was abandoned after a one-second wait. Cancellation or a connection loss after launch can leave the outcome unknown; the tool reports this without automatically replaying the command. Every successful result includes the resolved `environment` name.

Use `background: true` for asynchronous work instead of a trailing top-level `&`, which is rejected with guidance. Background execution rejects an explicit foreground timeout; acknowledgement has its own bounded deadline, while the launched process has no foreground time limit. A background launch returns only a runtime-local PID and a combined log path; there is no job manager, status query, cleanup, notification, or log rotation, the PID may be reused or refer to a shell running a pipeline, an immediately exiting command still reports `started`, and background logs and workspace files can grow without bound. In CRI mode the log path is fixed under `/tmp` (`/tmp/tg-harness-shell-<32 hex>.log`), so `/tmp` must be writable in that environment; with a read-only root filesystem, the global `emptyDirRoot` provides an automatic writable `/tmp` mount for that environment when configured (unless an explicit mount path cleans to `/tmp`), otherwise provide writable storage at `/tmp` (for example by bind mounting a writable location at `/tmp`). The launcher creates the log exclusively and then reopens that same path for append; another process already sharing that workload's filesystem authority could replace the path between those steps, an accepted same-workload limitation because v1 provides no stronger cross-chat boundary. If the launcher does not return a PID within its control deadline, the outcome is reported as unknown and is not replayed.

Foreground stdout and stderr share the selected environment's configured output budget (entry override, shared `shell.max_output_bytes`, or `32768`). Oversized output is shortened to its beginning and end around a marker stating the omitted byte count; the `truncated` field is true only for budget omission. Redirect output to a file in that environment when you need the complete text, and read it with the filesystem tools when available. Invalid UTF-8 is replaced in JSON output.

`shell_info` is read-only and never executes commands, probes, pulls images, creates directories or workloads, repairs, stops, recreates, or renews expiry. Overview returns `default_environment` and an `environments` map with each entry's `runtime`, `shell`, configured `working_dir`, optional `description`, and CRI-only `image`. Host detail reports `environment`, optional `description`, `runtime`, `shell`, `timeout`, `max_output_bytes`, and the effective absolute `working_dir`. CRI detail also reports `image`, configured container `working_dir`, `lifetime`, `container_status` (`running`, `expired`, `outdated`, `stopped`, `unready`, `missing`, `conflict`, or `unavailable`), `recreation_pending`, and `mounts` in configuration order with snake_case fields `name`, `host_path` (omitted when empty), `empty_dir` (omitted when false/not emptyDir), `mount_path`, `read_only`, and `filesystem_accessible`; the implicit `tg-harness-tmp` mount at `/tmp` is listed when enabled. `expired` may still be running; `unavailable` means the state is unknown and is not reported as stopped. The report omits environment variable names and values, secrets, runtime endpoint details, instance identity, image environment contents, and Python inventory; any command can still read values configured for it and print them into chat history. `filesystem_accessible` only reports whether the filesystem tool's allowed roots permit the host mount root itself; it cannot prove OS permissions, namespace identity, or descendant access. It is false when filesystem tools are disabled or for `empty_dir` mounts.

Wiki agents, Dreaming runs, and internal summarization cannot use the shell tools; main chat, leaf and fork subagents (including Aletheia), orchestrator sessions, and cron runs can. Unknown future scopes are denied at execution. Schema hiding is defense in depth, not the only check.

Shell configuration is YAML-only with no supported environment-variable aliases. Names are normalized to lowercase by Viper; use lowercase DNS-1123 labels, reserve `default` for selectors, use `host` only for host entries, quote numeric-looking names, and write `default_environment` in lowercase because it is matched exactly. Old single-runtime keys (`shell.runtime`, `shell.host.*`, global workload keys such as `shell.cri.image`) are rejected when shell is enabled; there are no aliases or automatic conversion. For [CRI with Docker](cri-dockerd.md), the operator must run Docker Engine with cri-dockerd v0.4.11 configured with `--streaming-bind-addr=127.0.0.1` (or another loopback address reachable from the bot); the adapter's default binds all addresses and is rejected. If an external MCP shell server is still configured, retire it and review stale `tool_search` overrides: the bot logs a startup warning when legacy shell tool names remain registered, and generic MCP support still exposes configured servers independently. See the [configuration reference](configuration.md#shell) and [tools and agents](tools-and-agents.md#shell-tools) for the full settings, actor matrix, and limitations.

## Conversation context

The bot stores history per chat in its local database. The main prompt, conversation history, compacted summary, pinned memory, available agent metadata, and configured skill context contribute to a turn. Optional wiki and graph memory provide additional forms of recall; they are described in [memory](memory.md).

Automatic main-chat compaction uses the chat model's effective `trigger_compaction_at` token threshold and reported token usage. During backend registration, a zero or omitted threshold becomes 75% of that model's configured `context_length`; an explicit positive threshold is used directly. Crossing the effective threshold requests 75% compaction after a response. If the effective threshold is still nonpositive, the automatic size check is skipped. `/compact` and `/cleanup_context` remain available for manual use. Static prompt/context changes can also cause summary and context rebuilding when Merkle change detection is enabled.

You can ask the bot to inspect `context_status` or use `context_compaction` with a `memoryBlock` containing information to pin across compaction. These are model tools, not Telegram slash commands. A pinned memory block is distinct from graph memory and does not guarantee that the model will reproduce every old message exactly.

## Ask for capabilities in plain language

Tool names identify what the model can call; users normally request the outcome in chat:

- `Search the web for the latest release notes and include the source links.`
- `Use a subagent to compare these two proposals, then give me your decision.`
- `Start background research on these three options. Keep the final answer to one page.`
- `What is the background research doing?` or `Stop the background research.`
- `Remind me in 30 minutes to review the deployment.`
- `List the files under /srv/bot/project and read its README.`

The model decides whether to call the corresponding tool. A capability being registered does not prove that its external service, local files, or configured backend are usable. Native filesystem requests work only when `filesystem.enabled` is true and the requested paths are inside `filesystem.allowed_directories`. See [tools and agents](tools-and-agents.md) for prerequisites, execution limits, background-work controls, and native filesystem details, and [scheduled tasks](scheduled-tasks.md) before relying on reminders.

Return to the [project overview](../README.md).
