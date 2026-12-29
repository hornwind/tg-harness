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
| Generate an illustration | `image_generation` | Disabled by default. Requires `image_generation.enabled: true` with a valid provider `endpoint` and `model`, an image-agent backend that supports image inputs when using references, and a writable `images_dir`. Accepts prompt and optional reference images, returns acceptance first, and delivers Telegram photos later if generation succeeds. No health endpoint. |
| Send existing local files | `attach_files` | Files under `attach_files_allowed_dirs`, default `./images`, each smaller than 50 MiB. Valid files accompany the next text reply. |
| Send an intermediate message | `send_message` | Main conversation delivery context. Lets the model send a message during a tool-driven turn. |
| Inspect context usage | `context_status` | Reports the current execution's context observation; usage depends on available provider token information and configured context capacity. |
| Reduce current chat context | `context_compaction` | Main conversation context and summarization backend. Accepts an optional `memoryBlock` for pinned memory. |
| Work through a problem in steps | `sequentialthinking` | Built-in reasoning aid; it is not an independent external verification service. |

For example, `Search the release notes and list three changes with links` can use `websearch` with `query` and optional `max_results` (default 5, clamped to 1–20). Opening full pages requires another suitable tool, such as one supplied by MCP.

For image analysis, `vision_analyze` takes a `question` and exactly one of `image_path` or `image_url`. Telegram image intake already places local image references in the conversation. HTTP image retrieval uses `vision_fetch_user_agent` and `vision_fetch_timeout_seconds`. Vision builds need CGO and libvips; see [deployment](deployment.md).

`image_generation` is disabled by default. The nested `image_generation` section selects a backend with `type: openai` (default) or `type: dashscope` and requires an endpoint and model when enabled, plus an API key (optional for OpenAI local providers; required for DashScope) and prompt-extension switch. For `openai`, the endpoint is the API base URL and the SDK appends `/images/generations`; for `dashscope`, it is the full generation URL used verbatim. DashScope requires an HTTPS endpoint and a non-empty API key.

The main model calls `image_generation` with a required `prompt` and an optional `references` array of at most four images. Each reference supplies exactly one of `image_path` (a local path from `<list_of_images>` under `./images`) or `image_url` (an absolute HTTP(S) URL). Put requests for aspect ratio, image count, and exclusions in `prompt`. The image agent tries the `image-generation` definition's purpose, then purpose `vision`, then the backend named `default`.

Before acknowledging, the tool checks the argument structure, loads the `image-generation` definition when present, selects the backend, and acquires the per-chat slot. To supply a custom system prompt, create `image-generation.md` under `agents_dir`. An unavailable definition or blank body uses the built-in prompt. The loader advertises installed definitions for delegation. Only the main conversation and successful `delegate_task` forks can invoke the public image tool.

The background run handles reference reads, URL fetching, decoding, and resizing. It checks local paths against symlink-resolved `./images`, uses SSRF-guarded fetches with the vision fetch settings, validates JPEG/PNG/WebP, and downsizes large images to two megapixels. Reference reads have no byte cap. The selected image-agent endpoint receives the prepared image data, including when that endpoint is named `default`. The separate text-to-image provider receives the agent's text prompt and generation parameters, which can include a description of reference details.

The image agent runs in the shared pool, with a 20-minute cooperative deadline and a shared budget of three attempts. Only its executor can invoke the private `image_generation_tool` to submit the final prompt. The resulting provider request has a separate 30-minute timeout. Successful images are sent as Telegram photos. The per-chat slot prevents overlapping image pipelines in the same chat. Failures after acceptance are logged and recorded as history-only notices.

`attach_files` accepts `files`, an array of local paths. Paths are checked after symlink resolution, and rejected paths are reported individually. Allow only directories whose contents chat users may receive. It is an independent outbound attachment capability governed by `attach_files_allowed_dirs` (default `./images`); it does not create files and does not grant filesystem access. Validation resolves the pathname, but Telegram reopens that pathname when sending: if writable `filesystem.allowed_directories` overlap `attach_files_allowed_dirs` (or otherwise reach attachment paths), filesystem writes, moves, renames, or existing symlink targets can change what a queued pathname resolves to between validation and delivery, so keep attachment directories disjoint from writable allowed directories (or restrict write exposure) when attachments matter. Native filesystem tools are a separate opt-in feature controlled by `filesystem.enabled` and `filesystem.allowed_directories`; MCP filesystem servers remain optional. See [usage](usage.md) for inbound media limits.

### Native filesystem tools

The native tools are a pure-Go opt-in feature gated by `filesystem.enabled` (default `false`). When enabled, all 17 tools are registered eagerly; when disabled, none is constructed or registered. `filesystem.allowed_directories` is the access boundary: there is no default directory, an empty resolved list is fail-closed and denies every path, and one switch enables both read-only and write tools for every LLM surface (there is no read-only mode or per-tool switch). Environment aliases are `TG_BOT_FILESYSTEM_ENABLED` and comma-separated `TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES`; a non-empty env value overrides YAML, while an empty env value is treated as unset and falls back to YAML or the default. Blank or invalid entries are dropped with warnings at construction because startup configuration validation does not reject them; an operator typo therefore narrows access with a warning. When at least one root is accepted, construction logs an Info `filesystem allowed directories accepted` record with `count` and the canonical `paths` in configuration order; an empty accepted set logs no accepted-roots record. `list_allowed_directories` returns the canonical effective roots so operators can verify configuration. Registration happens at executor initialization, so changing the switch or list requires a restart. Entries are exact literal directory paths, not patterns or globs: each accepted directory covers that directory and its subtree, and `*`, `/srv/*`, or `~/*` name literal directories named `*` (dropped with warnings unless those exact directories exist) rather than wildcards. Configuring `/` allows all paths but removes confinement and exposes the entire host filesystem read/write across every filesystem-enabled surface and session, so it is not recommended. No MCP filesystem server is required when the native tools are enabled; existing MCP filesystem servers remain usable. See the [configuration reference](configuration.md#filesystem) for YAML and environment examples and the full settings.

**Read-only and metadata (11 tools):**

- `list_allowed_directories`: no parameters; returns the canonical allowed roots or an empty-list message.
- `list_directory`: immediate entries as `[DIR]` or `[FILE]` lines in filesystem order, hidden entries included.
- `list_directory_with_sizes`: sorted entries with formatted sizes and file/directory/size totals.
- `directory_tree`: recursive two-space-indented JSON tree; optional `max_depth`, directories always include `children`.
- `directory_size`: recursively totals non-directory entry sizes; `human-readable` or `bytes`; cycle-guarded.
- `get_file_info`: size, created/modified/accessed timestamps, `isDirectory`, `isFile`, and Unix octal permissions; works for any file type without opening special files.
- `read_file`: complete regular UTF-8 text file; optional `with_line_numbers`; strict UTF-8 and no byte limit.
- `read_multiple_files`: multiple regular UTF-8 files in input order with per-path error sections.
- `head_file`: first requested lines preserving original line endings and lossy UTF-8 decoding.
- `tail_file`: last requested logical lines preserving endings; a trailing newline terminates the final line.
- `read_file_lines`: 0-based line range with optional limit, preserving line endings and final-newline state.

**Search (2 tools):**

- `search_files`: recursive file-name/path search with glob includes, exclude patterns, and optional inclusive size bounds; returns absolute display paths or `No matches found`; hidden entries included, no gitignore, depth, or result cap.
- `search_files_content`: directory-only content search with case-insensitive literal or regex `query`, glob include/exclude and size filters, UTF-8 and UTF-16 BOM handling, NUL stop, and line/offset/snippet output; non-regular and unreadable files are skipped.

**Write (4 tools):**

- `create_directory`: creates a directory and missing parents; succeeds if it already exists.
- `write_file`: creates or overwrites a regular file with verbatim UTF-8 content; does not create parent directories.
- `move_file`: moves or renames files and directories with rename-overwrite semantics for an existing destination file; rejects moving onto any existing destination directory (empty or non-empty), rejects destination paths ending in a trailing directory separator, does not create the destination parent, and cross-root moves require a shared filesystem.
- `edit_file`: applies sequential exact or whitespace-tolerant line-wise edits to a regular UTF-8 file and returns a fenced unified diff; supports `dryRun` and `replaceAll`, and skips write-back when normalized content is unchanged.

**Exposure:** once enabled, all 17 tools are visible and executable on the main conversation, leaf and fork subagents, orchestrator sessions, cron runs, wiki agents, and Aletheia. Schemas are eager by default, though when tool search is enabled an explicit `tool_search.extra_deferred` entry can still defer them through the existing override; no exclusion list was changed. Subagents, forked sessions, and scheduled or background work can therefore execute write tools, so scope `filesystem.allowed_directories` accordingly.

**Caveats and deviations:** content tools require a regular file: FIFOs, sockets, and device nodes are rejected on read/write and skipped by content search, while metadata-only tools list, size, and classify special files from metadata without opening them; `get_file_info` never opens special files. Path arguments are canonicalized with symlink resolution before selecting an allowed root: a direct symlink argument whose canonical target lies in an allowed root (including another allowed root) is accepted and operated on through that target's matched root, while symlink targets outside allowed roots are denied. Actual confined file operations then run through the matched `os.Root` handle: relative symlinks that remain inside the root are followed, while escaping relative symlinks and absolute symlinks are rejected by the OS confinement layer during traversal or operation, and a root-seeded ancestor identity guard stops symlink cycles from hanging traversal. No byte or entry caps apply to text reads, searches, trees, or directory size. Writes are direct and non-atomic, with no locking or serialization between writers: concurrent writes or edits to the same file from different chats, sessions, agents, or processes can overwrite each other's changes (lost updates), and a failed write after truncation may leave empty or partial content. `move_file`'s rejection of an existing destination directory is checked before the rename and is best-effort under concurrent filesystem mutation. Coordinate or avoid sharing write targets, keep backups, check writable space and permissions, and use `edit_file` `dryRun` preview where appropriate; `edit_file` returns the unified diff in both modes, and unchanged content skips write-back. Even so, `edit_file` holds and applies sequential edits in memory with no content-size or expansion cap for `dryRun` preview or actual writes; compact `replaceAll` edits can grow content dramatically and cause large memory allocations even from a small input file, so keep edit requests bounded and operators scope allowed directories. Read-only tools are parallel-dispatch eligible while write tools execute sequentially, but a read and a write call in the same model batch may overlap, so same-path read/write ordering within one batch is not guaranteed. `os.Root` confines pathname resolution, not inodes: it does not block bind mounts, `/proc`, device nodes, other special entries placed inside an allowed directory, or hard links, and an existing hard-linked file inside an allowed directory can affect its outside name. Allow ordinary project directories and control mounts, and review existing hard links inside allowed directories. Deliberate deviations from the Rust reference implementation are documented rather than hidden: `tail_file` returns logical last lines for newline-terminated files; `edit_file`'s line-wise fallback counts all matches, rejects multiple matches without `replaceAll`, preserves the final newline, rejects empty `oldText`, and omits `oldText` from error text; invalid regexes fail before scanning; special files are rejected or skipped as above; and repeated-line diff tie-breaking may differ while remaining a valid unified diff. Do not assume exact bug-for-bug parity at every edge.

**Result handling:** native tools return plain text that passes through the existing framework tool-result handling. Decoding executors can decode and re-encode JSON-looking file content (for example main chat sees file content `hello` as `hello`, `"hello"` as `hello`, `null` as `{}`, and `9007199254740993` as `9007199254740992`, losing integer precision), while raw-string executors such as Aletheia and the wiki registry provider receive the `Call` output unchanged; the lightweight-agent consumer still JSON-encodes string results in history. Reading a JSON file through a decoding surface and later rewriting it from decoded output can change bytes; use `read_file` with `with_line_numbers` to inspect actual line structure or verify exact bytes before editing.

**Name-based integration:** four read-only native names (`directory_size`, `read_file`, `read_multiple_files`, and `search_files`) are parallel-dispatch eligible through `parallel.Substrings` (33 entries, retaining existing names); write tools stay sequential. `read_file` and `read_multiple_files` were added to the archive read-back heuristics in cron, orchestrator, and delegatetask, so they satisfy the read-back warning check. Because matching is substring-based, the global `search_files` entry also makes the literal MCP name `mcp_rust-mcp-filesystem_search_files` parallel-dispatch eligible even when native tools are disabled (a harmless read-only side effect); `read_file` also matches `read_file_lines`. Native `search_files` is visible to wiki agents while the literal MCP name `mcp_rust-mcp-filesystem_search_files` remains excluded from wiki sessions; no exclusion-list change was made for either list.

## Shell tools

The native shell tools are a separately gated opt-in feature (`shell.enabled`, default `false`) and are documented in the [configuration reference](configuration.md#shell) and the template. When disabled, neither `execute_command` nor `shell_info` is registered and no CRI connection or probe occurs. Runtime selection and all shell settings are operator-only: the operator selects exactly one runtime per bot instance (`host` by default or `cri` for container execution), and the model cannot choose or change runtime, shell, image, mounts, instance identity, environment, resources, or security settings. Host commands run with the bot process's OS permissions, including access to reachable sockets. CRI failures never trigger a fallback to the host. In CRI mode one long-lived workload container is shared across all admitted chats and groups, so files, processes, logs, network access, and capacity are shared; each call starts a fresh shell, so shell variables and `cd` do not persist. The canonical YAML shape is the [Combined configuration example](configuration.md#combined-configuration-example) and the [template](../config-template.yaml), and the filter extension point is the [Command filter interface](../internal/ai/tools/shell/filter.go).

### Tool contracts

- **`execute_command`** accepts exactly four JSON arguments: required non-empty `command` string without NUL; optional non-empty `directory` string without NUL overriding the working directory for that call (relative host paths resolve against the effective host working directory; relative CRI paths resolve against the container working directory); optional `timeout` Go duration string, positive and not greater than the configured `shell.timeout` (shorter or equal accepted); and optional `background` boolean, default `false`. An explicit `timeout` with `background: true` is rejected because the timeout applies only to foreground commands. It returns one JSON object string: completed includes `status: "completed"`, integer `exit_code`, `stdout`, `stderr`, `duration_ms`, `truncated`, and an optional `message` only for host `WaitDelay` pipe abandonment after natural exit; timeout includes `status: "timeout"`, `stdout`, `stderr`, `duration_ms`, `truncated`, and `message` with no `exit_code`; background started includes `status: "started"`, integer `pid`, and `log_file`. A nonzero exit (including natural 124 and a user-command 127 without a launcher marker) is a completed result, not a tool error. A nil streaming result is treated as the runtime's normal-completion report with exit code 0, including a status-less clean EOF and the cri-dockerd adapter's documented nil return when its post-exec inspections still see a running process; the public API cannot distinguish these, so the ambiguity is accepted.
- **`shell_info`** takes no parameters; pass `{}` and no keys (any supplied parameter is rejected). It is strictly read-only. Host mode returns `runtime` (`host`), `shell`, `timeout`, `max_output_bytes`, and `working_dir` (the effective absolute host working directory). CRI mode returns `runtime` (`cri`), `shell`, `timeout`, `max_output_bytes`, `image`, `working_dir` (configured container working directory, empty when the image default applies), `lifetime`, `container_status`, `recreation_pending`, and `mounts` in configuration order with `name`, `mountPath`, `readOnly`, and `filesystemAccessible`, plus `hostPath` for hostPath mounts or `emptyDir: true` for emptyDir mounts. `emptyDir` mounts omit `hostPath` and report `filesystemAccessible: false`; the implicit writable `tg-harness-tmp` mount at `/tmp` is listed when `readOnlyRootFilesystem: true` and `emptyDirRoot` is set without an explicit mount path cleaning to `/tmp`. `container_status` is `running`, `expired`, `outdated`, `stopped`, `unready`, `missing`, `conflict`, or `unavailable`. `recreation_pending` is true for the next authorized valid command when the status is `missing`, `unready`, `stopped`, `outdated`, or `expired`, and for `conflict` only under `conflictPolicy: Recreate`; it is false for `running`, `conflict` under `Error`, and `unavailable`. `expired` may still be running; `unavailable` is unknown, never reported as `stopped`. The response omits environment names/values, secrets, runtime endpoint/connection details, instance identity, image environment contents, and Python inventory.

### Validation, filtering, and effects

Authorization checks the trusted context scope before argument validation and every side effect; malformed JSON, missing/unknown fields, wrong types, blank values, invalid ranges, and timeout-with-background return actionable parameter errors before any recovery, log creation, or execution. After validation, the command is parsed once in the configured shell dialect (`sh` POSIX, `bash` Bash, `zsh` Zsh with experimental parser support; `sh` and `bash` are authoritative; parse errors are actionable) and passes the fixed ordered private filter chain: mandatory `backgroundOperatorFilter` first, then `allowAll`. The mandatory filter rejects only a trailing top-level shell `&` (including before a trailing comment) with guidance to remove it and use `background: true`; quoted/escaped ampersands, `&&`, `2>&1`, heredoc data, `cmd & wait`, and `(cmd &)` pass. The command is never rewritten. No command allowlist, filter configuration, priorities, execution history, `list_allowed_commands`, or `list_recent_commands` exists; the syntactic check is a guardrail, not a sandbox, and deliberate detachment, nested interpreters, or scripts can still run arbitrary commands. Rejections happen before recovery, image pull, log creation, or process/stream start.

### Timeouts, cancellation, and unknown outcomes

Foreground calls wait synchronously with `shell.timeout` as the default. Environment preparation (CRI recovery/creation/probe) uses bounded internal deadlines and does not consume the foreground timeout. Host timeout sends immediate SIGKILL to the command's process group and waits up to a 1-second `WaitDelay`; if a descendant keeps output pipes open past `WaitDelay` after a natural exit, the result stays `completed` with the shell's exit code and adds a warning `message` while `truncated` remains budget-only. CRI timeout only stops the bot waiting and cancels the stream; the process may still be running and writing files, and the result says so without claiming termination. Caller cancellation kills the host process group or cancels the CRI stream (warning the process may still run) and returns an actionable error. A command whose shell exits while an earlier backgrounded child still holds the stream pipes can keep the CRI stream open until the bot-side deadline, yielding the timeout warning. A post-launch transport, stream, or decode failure leaves the outcome unknown: the tool returns an actionable infrastructure error naming the stage, does not automatically replay, and warns that retrying is safe only up to launching the retry's own command. A successful recovery followed by a launch failure reports the launch stage without replay in the same call.

### Background execution and output limits

Set `background: true` for asynchronous work. A trailing top-level `&` is rejected regardless of the background flag and cannot be used instead. Background launch returns only the runtime-local PID and a temporary combined stdout/stderr log path (`status: "started"`); there is no job manager, registry, status query, completion notification, cleanup policy, log rotation, or retention guarantee, and a timeout never applies. The PID may identify a shell running a pipeline and can be reused; an immediately exiting child still reports `started`. Host logs are unique owner-only temporary files, removed on launch failure, and otherwise governed by the system temporary-directory policy. In CRI mode the fixed POSIX launcher receives the directory, shell, original command, log path, and a per-call 128-bit random marker as positional arguments; it creates `/tmp/tg-harness-shell-<32 hex>.log` through a guarded noclobber subshell, which refuses pre-existing files or symlinks without following or truncating them, then reopens the just-created path for append to attach the child's stdout/stderr, reports a marker with the log-stage indication and exit 125 on failure, prints its PID, and exits promptly. Another process already sharing the workload's filesystem authority could replace the log path between exclusive creation and this append reopen; v1 accepts that same-workload time-of-check/time-of-use window and provides no stronger cross-chat boundary. The log path is fixed under `/tmp`, so `/tmp` must be writable; with a read-only root filesystem, `emptyDirRoot` provides an automatic writable `/tmp` mount when configured (unless an explicit mount path cleans to `/tmp`), otherwise provide writable storage at `/tmp` (for example by bind mounting a writable location at `/tmp`); background logs and workspace files can grow without bound. If the launcher does not complete within the 30-second control deadline (or emits no valid positive PID), the tool returns a launch-stage unknown-outcome error stating the command may have started, without replay.

Foreground stdout and stderr share one `shell.max_output_bytes` budget and continue draining to completion. If both fit, both are returned fully. Otherwise a stream at or under half the budget is kept fully and the other may use the remainder (2 KiB of stderr allows up to 30 KiB of stdout at the default 32768), and when both exceed half the budget each gets its half share (16 KiB each at the default; odd budgets give the remainder to stderr). A shortened stream keeps its beginning and end around the inline marker `... [<N> bytes omitted by output limit; redirect output to a file for complete output] ...` with newlines, and `truncated` is true only when the budget shortened a stream (not for timeout). Redirect to a file when complete output is needed. Invalid UTF-8 is replaced with the Unicode replacement character in JSON strings while budgets and omitted counts use original bytes.

### Workspace, mounts, and accessibility

`shell.cri.volumes` supports named `hostPath` volumes of type `Directory` (must already exist) or `DirectoryOrCreate` (creates a missing directory and parents with mode 0755; an existing non-directory is rejected) and named `emptyDir` volumes configured as `emptyDir: {}`. Exactly one source is allowed per volume; `emptyDir` options such as `medium` or `sizeLimit` are rejected. Only volumes referenced by at least one configured mount are provisioned, in configuration order, during workload creation/recovery; unreferenced volumes are validated syntactically but never provisioned, and `shell_info` never provisions. `hostPath` paths must be clean absolute paths without NUL or symlinks/symlinked ancestors, must not be `/`, must not overlap the CRI runtime endpoint socket path or `shell.cri.emptyDirRoot`, and provisioning rechecks the existing path with `os.Lstat` and rejects non-directories. `emptyDir` requires `shell.cri.emptyDirRoot` to be a real path without symlinks and a private mode-0700 directory owned by the bot user; the bot keeps per-container generation directories with a private parent and bind-mounts only `0777` leaf directories per volume. The generation name is recorded in container annotation `tg-harness.io/empty-dir`; reuse keeps the same generation, replacement gets fresh directories, and retirement happens only after CRI confirms removal of the old container with no sweep after ambiguous failures. `emptyDir` is disk-backed with no built-in quota; explicit `hostPath` mounts expose the selected host paths instead. Mounts reference volumes by name with an absolute `mountPath` and `readOnly` (default false), are passed in configuration order with host and container paths that may differ, and perform no relabeling or uid/gid mapping. Duplicate mount paths are rejected; nested or overlapping mount paths are accepted syntactically and their visibility/precedence is runtime-dependent and not normalized. Static `shell.cri.env` entries override image `ENV` at container creation with no value expansion and no bot environment copy. Mounts are independent of `filesystem.allowed_directories`: a read-only shell mount does not remove an authorized filesystem writer, and files may change between validation and later reads or attachments. `filesystemAccessible` is true only for a hostPath mount when the active filesystem service's resolution boundary permits the host mount root itself; it is false when filesystem tools are disabled, the root is outside/only a subdirectory of allowed roots, or the mount is `emptyDir`, and it cannot prove OS access, namespace identity, or descendant permissions. The container shares the kernel, may run as root under image defaults, can modify writable binds, and joins the PodSandbox network namespace with no bot-managed egress policy. Seccomp defaults to `RuntimeDefault` for the sandbox and workload container; `Localhost` loads a clean absolute runtime-host profile path, and `Unconfined` logs a startup warning. Keep the CRI management socket outside all workload mounts.

### CRI prerequisites, lifecycle, and recovery

[Running shell commands in Docker](cri-dockerd.md) requires Docker Engine and cri-dockerd v0.4.11 with the adapter's mandatory `--streaming-bind-addr=127.0.0.1` (or another reachable loopback IP); the default binds all addresses and is rejected by the loopback-only stream URL check. The bot validates the returned session URL (`http`, explicit port, non-empty path, no userinfo, loopback IP literal or `localhost`) before dialing, rejects redirects, and never logs, returns, or embeds the session URL in errors. Stream frames use Kubernetes `remotecommand` with SPDY primary and WebSocket V5 secondary; fallback occurs only after an observed non-101/non-3xx HTTP upgrade rejection with no 101 response and no output byte, while transport failures without an observed HTTP response (including connection refusal, reset, EOF, or timeout) return launch-stage errors without fallback or replay. Post-upgrade failures are unknown-outcome errors and are never replayed. Contextual klog logs are suppressed with a discard logger while package-global klog remains at default verbosity and unrouted. `ExecSync` is not used (16 MiB cap and no partial output on timeout), and no Docker CLI, direct Engine SDK, custom protocol, or containerd/CRI-O compatibility is claimed. An unreachable streaming listener is diagnosed with loopback bind/reachability guidance without logging the URL.

Image pull policy applies at workload creation/recovery, not reuse; a policy-only change leaves a healthy workload running and applies at the next creation/recovery. The container annotation `tg-harness.io/config-hash` (`sha256:<hex>`, hash version 2) covers effective image, command/args, workingDir, sorted static env, limits distinguishing unlimited, security context including seccomp type/localhost profile path, `emptyDirRoot`, and mounted-only volume/mount configuration, and excludes lifetime, conflict policy, endpoint, instance name, shell name, pull policy, timeout, output limit, digest, runtime metadata, and unreferenced volumes; drift (including version-1 hashes) marks the workload `outdated` and recreates it. The sandbox carries annotation `tg-harness.io/sandbox-seccomp: RuntimeDefault` and requests `RuntimeDefault` seccomp; a legacy sandbox without that marker is treated as unready and replaced since an existing sandbox cannot acquire seccomp through container-only creation. Startup logs warnings when `runAsUser` is omitted and when seccomp is `Unconfined`. Lifetime is absolute age from the container's CRI start time with no activity reset: the first authorized valid command after expiry recreates from the configured image regardless of active work, discards the writable layer, interrupts processes across chats, and preserves bind-mounted files including partial writes; idle expiry does nothing and `shell_info` reports `expired` with `recreation_pending: true` without renewal. Conflicts precede recovery: multiple owned sandboxes or any unexpected/foreign member in an owned sandbox is a conflict; default `Error` reports without deletion, while opt-in `Recreate` removes all conflicting sandboxes for this instance including foreign members and creates one fresh workload. Labels are discovery hints, not authentication or a lock; hashes never select resources; distinct `instanceName` values are required for concurrent installations of the same bot. CRI v1 has no pids limit field and cri-dockerd v0.4.11 does not map one, so no pids key is provided; process limits remain an external systemd/cgroup bound (for example `TasksMax=80%`).

Startup in enabled CRI mode synchronously attempts bounded recovery and a `true` availability probe through the configured shell via the normal CRI Exec/stream path, leaving the workload running. Failures log the stage and cause and startup continues with both tools registered; only the next authorized valid `execute_command` retries, never unauthorized, malformed, or filter-rejected calls and never `shell_info`. Internal deadlines are fixed: 30 seconds per management/status/Exec-negotiation RPC, 5 minutes for image pull, 15 seconds for stream establishment, 60 seconds per probe attempt, 60 seconds for the startup attempt, and 30 seconds for background launcher control. At shutdown, sandboxes and workloads remain running; `ToolExecutor.Close` closes the shell CRI connection, joining errors with MCP close, without stopping workloads or killing host background children. Disabling the feature and restarting stops registration and CRI initialization immediately; existing workloads remain and must be removed manually by their ownership labels (`app.kubernetes.io/managed-by=tg-harness`, `app.kubernetes.io/component=shell`, instance label). No bot-storage persistence exists, and no live CRI interoperability is claimed without the recorded manual gate.

### Actor matrix and legacy migration

| Surface | Access |
| --- | --- |
| Main chat (missing scope or `ScopeMain`) | Allowed |
| Leaf/fork subagents, including Aletheia (`ScopeSubagentLeaf`) | Allowed |
| Orchestrator sessions (`ScopeOrchestrator`) | Allowed |
| Cron runs (`ScopeCron`) | Allowed |
| Wiki query/tool-search (`ScopeWiki`) | Denied; excluded from schemas, discovery, and `call_tool` |
| Dreaming (`ScopeDreaming`) | Denied; allowlist/guard excludes |
| Internal summarization (`ScopeSummarization`) | Denied; stamped and schema/deferred exclusions applied |
| Unknown/future scopes | Denied at execution only, fail-closed; no schema/discovery exclusion claimed |

Enforcement happens at execution on every path before validation and side effects; schema and discovery hiding are defense in depth, not the only control. `ScopeSummarization` is appended to the scope enum, stamped at both summarization entry points with overwrite semantics that withdraw inherited graph-tool grants (a production no-op kept as defense in depth), and mapped in `ScopeExclusions` alongside Wiki's mirrored exclusion lists. The authorization seam reserves a future per-chat policy boundary; v1 does not implement per-chat filtering, per-chat containers, or chat labels on the shared workload and provides no per-chat isolation. Legacy external MCP shell names were removed from production exclusion lists and test fixtures with no compatibility aliases; native shell tools remain eager unless listed in `tool_search.extra_deferred`. A still-configured external MCP shell server can expose legacy-named tools independently through generic MCP; startup logs one structured warning when such tools are registered (whether native shell is enabled or not) and instructs operators to retire the external MCP shell server and review stale `tool_search` overrides. Generic MCP support is unchanged. For configuration and defaults, see [configuration](configuration.md#shell).

## Task tracking and reminders

`TaskCreate`, `TaskGet`, `TaskList`, and `TaskUpdate` maintain one persistent task list per chat. For example, `Track these three rollout steps and mark the first as in progress` lets the model record work and report status later. A recorded task is bookkeeping; it does not by itself start a worker or schedule a future run. Group members share the chat's list.

`schedule_reminder` creates a one-shot scheduled run. It accepts `delay` (for example `30m`, `2h`, or `3d`), `message`, and optional `run_as_subagent`. The default is `false`; `true` requests a tool-enabled scheduled agent run. A successful tool response identifies the scheduled time and run ID. Delivery requires the cron controller to be enabled and running, so configure `cron_tasks.enabled` before relying on reminders. See [scheduled tasks](scheduled-tasks.md) for scheduling, persistence, execution mode, and failure handling.

## Delegated subagents

Use a subagent for a bounded task whose result the main model needs before answering. For example: `Use a subagent to compare the maintenance risks in these two supplied proposals, then recommend one. Include both proposals in the delegated prompt.`

`delegate_task` requires a self-contained `prompt`, accepts optional `subagent_type`, and accepts optional `fork_context` (default `false`). An agent definition supplies instructions. Isolated runs try the agent definition’s `model` purpose, then purpose `agent`, then the backend named `default`. The selected backend supplies the model, context capacity, and thinking mode.

### Context and results

In ordinary isolated mode the leaf receives the task, selected agent/default instructions, selected agent skills, and shared context-building reminders. It does not inherit the full chat history. Make the task prompt include the facts, paths, constraints, and output needed for the task.

With `fork_context: true`, the bot builds a read-only copy of the current chat context and appends the agent instructions, selected skills, and task. A successful fork uses the same configured backend that produced the calling turn. Unavailable history falls back to isolated construction and routing. Invalid or incompatible history, or ready history without a calling backend, returns a tool error. Forking can expose more conversation to the model and use more tokens. Tools that the leaf is permitted to use can still act on shared resources.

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

When leaf compaction is enabled, each `delegate_task` leaf and scheduled `RunAsSubagent` run receives fresh adaptive session state. Both use their run’s selected backend, effective tool declarations, the captured isolated or fork context layout, and the shared `orchestrator.compaction` ratios, reserve, `archive_dir`, and `cleanup_prompt`. Summary generation runs inline on the active pool worker so a single-worker pool cannot deadlock waiting for itself. Summary cleanup candidates are tried in order: configured `summarization` backends, the running backend, then the default backend. **Fallback may send removed conversation text, tool arguments, and tool outputs to another configured endpoint or account.** Archived transcripts can contain sensitive conversation and tool data; files use private permissions in a per-session `0700` subdirectory under `archive_dir`. There is no built-in retention, and owner-managed cleanup must target those nested session directories and allow active sessions to finish before removal. Scheduled subagent compaction retains the run’s filtered tool scope, subagent execution guard, request identity, task ID, timeout, and persisted run record.

If an enabled leaf or scheduled subagent run has no recognized file-read tool, it logs a warning because the run cannot read compaction archives back; the archive still remains on disk for the owner. The read-back heuristic recognizes native `read_file`, `read_multiple_files`, `head_file`, `tail_file`, and `read_file_lines`, matching by substring so MCP-prefixed names containing one of those also qualify. Without such a tool, the run may lose access to archived details after compaction. Ensure the tool's allowed directories include `orchestrator.compaction.archive_dir` if read-back is required; for native tools, add that directory to `filesystem.allowed_directories`. That directory must exist when the executor initializes to be accepted (a missing entry is dropped with a warning). Because `filesystem.allowed_directories` is global, adding the archive directory exposes archive contents to every filesystem-enabled surface and session, including other chats and agents, with write access; scope it deliberately.

Cancellation or expiry stops the synchronous wait and propagates through the task context. Running work releases resources when its model/tool execution observes cancellation; cancellation does not roll back external tool side effects or guarantee an immediate worker release. There is no separate per-leaf Telegram cancel command. Background orchestration has its own stop control below.

The same pool also serves Aletheia's generation/verification/revision, vision analysis, wiki queries and compilation, configured cron agent work, graph-memory LLM operations, and Dreaming work when enabled. A busy background feature can therefore delay or reject chat delegation. Telegram's `worker` pool handles chat-turn scheduling separately; increasing it does not increase `agent_pool.max_workers`.

### Leaf tool restrictions

A leaf cannot start nested `delegate_task` or `agent` work, inspect or stop orchestration, invoke `aletheia_solve`, compact the main context, attach files, or call `send_message`. It returns findings to its caller instead. Isolated leaves receive filtered schemas. Forked leaves may see schemas retained for a shared prompt prefix; the execution guard still rejects these restricted calls, except that fork mode may execute the main-facing `image_generation` directly (asynchronous acceptance into the image-agent run, bounded by its per-chat gate). Isolated leaves have no `image_generation` schema entry, and no leaf can reach the private raw `image_generation_tool`, which is absent from the registry.

Native filesystem tools are not excluded from leaf or fork sessions when `filesystem.enabled` is true; leaf and fork agents can see and execute all 17 tools, including the write tools, so scope `filesystem.allowed_directories` accordingly. No exclusion-list change was made for the filesystem tools.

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

The orchestrator can delegate but cannot recursively launch another orchestration session. Its leaves must be isolated: `fork_context: true` is rejected during orchestration. The session cannot use Aletheia, image generation, main-context compaction, file attachment, `send_message`, or its own status/stop controls. Native filesystem tools are visible and executable to orchestrator sessions when `filesystem.enabled` is true, including the write tools; no exclusion-list change was made. Graph tools follow `graph_memory.allow_delegated`.

Session compaction defaults to enabled for orchestration sessions at 75% context-window usage with a 50% target ratio, writing to `./orchestrator_archive`. Unlike the old history-fraction setting, `target_ratio` is the soft fraction of the model context window to keep. Planning uses the selected backend's declared `models[].context_length`; if an automatic reserve cannot fit the configured ratios, startup or session setup logs a warning and corrects the planning reserve, while an explicit invalid reserve is rejected. Archive read-back needs a suitable available file-read tool whose allowed directories include the archive directory; this can be native `read_file`, `read_multiple_files`, `head_file`, `tail_file`, or `read_file_lines` (with `orchestrator.compaction.archive_dir` in `filesystem.allowed_directories`) or an MCP filesystem tool whose name contains one of those substrings. For native read-back, `orchestrator.compaction.archive_dir` must exist when the executor initializes to be accepted by `filesystem.allowed_directories` (a missing entry is dropped with a warning); adding it to that global list exposes archive contents to every filesystem-enabled surface and session, including other chats and agents, with write access, so scope it deliberately. Archive files use per-session `0700` subdirectories under `archive_dir`; there is no built-in retention, so owner-managed cleanup must target those nested session directories and allow active sessions to finish before removal. Summary cleanup tries configured summarization backends, then the running session backend, then default; fallback may send removed conversation text, tool arguments, and tool outputs to another configured endpoint or account. These settings are separate from main-chat compaction and from leaf compaction; `enabled` does not control `delegate_task` leaves or scheduled `RunAsSubagent` runs, and `leaf_enabled` does not control orchestration sessions. Aletheia, Wiki compilation, Dreaming, and ordinary cron jobs (non-subagent prompts) do not use these switches.

The session loads the `orchestrator` definition’s Markdown body and declared skills. A missing definition or blank body uses the built-in prompt. Rules from `orchestrator.rules_dir` follow the prompt in filename order. A definition named `orchestrator` is discoverable and callable through ordinary delegation, where the leaf restrictions and delegation routing apply. Review that visibility before moving private instructions. See the [prompt migration example](configuration.md#orchestrator-prompt-migration).

## Agent definitions and skills

`agents_dir` defaults to `./agents`. Agent Markdown files have discovery metadata and an instruction body. The model sees metadata first, and `delegate_task` reads the chosen definition when used. A missing requested definition logs a warning and falls back to default subagent instructions rather than proving the named specialist ran. This checkout includes `dreaming-consolidator` and `dreaming-graph`; it does not bundle a general catalog of research or coding specialists.

For a local specialist, create a Markdown file such as `agents/release-reviewer.md`:

```markdown
---
name: release-reviewer
description: Compare supplied release notes and identify operational risks.
model: Coding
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

### Backend selection

In an agent file, `model` names a purpose configured in `models[].purpose`. For example, set a backend’s `purpose: coding` to match the release-reviewer definition above. Purpose strings are trimmed and lowercased for matching. Backend names and provider model IDs keep their exact spelling. Agent names and descriptions are advertised to the model. The purpose is routing metadata and metadata edits take effect after a successful rescan.

Each route tries the entries in order until it finds a registered backend. Within a purpose, the first registered match wins. A missing explicit purpose produces a warning with the selected backend when routing succeeds. A generation failure uses that route’s normal error handling on the selected backend.

| Run | Backend selection order |
|---|---|
| Isolated `delegate_task`, including a fork that falls back to isolated | Agent file purpose → purpose `agent` → key `default` |
| Successful `delegate_task` fork | Actual backend of the calling turn |
| Session started with the `agent` tool | `orchestrator` file purpose → `orchestrator.model` purpose → purpose `agent` → key `default` |
| Scheduled isolated subagent | Agent file purpose → key `default` |
| Scheduled forked subagent | Key `default`, the main chat backend |
| Image agent | `image-generation` file purpose → purpose `vision` → key `default` |
| Dreaming consolidator | `dreaming-consolidator` file purpose → purpose `summarization` → key `default` |
| Dreaming graph agent | `dreaming-graph` file purpose → optional backend key `dreaming.model` → purpose `chat` → key `default` |

An explicit purpose selection of `default` tries purpose `default` first and then immediately looks up the key `default`. A terminal key lookup uses the registered name directly. If no backend is named `default` in the configuration, startup creates the alias from the first model entry.

## Aletheia verification

Ask `Use Aletheia to verify this proposed answer and explain remaining uncertainty` to request `aletheia_solve`. It generates an answer, verifies it, and revises as needed. The tool acknowledges accepted work and delivers the result later. Its generator, verifier, and reviser use the same configured shared agent pool as delegation, not a separate reserve of workers.

`aletheia.enabled` defaults to `true`, but enabling registration does not verify every normal reply automatically. The model must invoke the tool. Configure `generator_backend`, `verifier_backend`, and `reviser_backend` with available backend names; all default to `default`. Defaults are five attempts, a verifier threshold of 0.8, and a whole-workflow timeout of `600s`. Different backend names do not guarantee independent evidence or a correct answer. Aletheia's tool provider excludes graph-memory and image-generation tools; native filesystem tools are not excluded and remain visible and executable to Aletheia when enabled.

## MCP and memory capabilities

MCP connects tools from owner-configured external servers and defaults to disabled. Set `mcp.enabled: true` and configure `mcp.servers`. Each entry uses either `command` for a local stdio process or `url` for a remote endpoint. Startup initializes servers and enumerates their tools; only successfully discovered tools can be exposed. Names and capabilities depend on those servers. MCP support does not itself supply a filesystem server or any other tool; filesystem access does not require MCP when the native filesystem tools are enabled through `filesystem.enabled` and `filesystem.allowed_directories` (see [Native filesystem tools](#native-filesystem-tools)). MCP remains available for tools not implemented natively, such as media reads, duplicate or empty-directory utilities, and zip/unzip, and for existing server deployments.

### Filesystem server example

The native filesystem tools cover the 17 tools documented above without MCP when enabled. The `rust-mcp-filesystem` server example below remains an option for the additional Rust-only tools (for example media reads, duplicate or empty-directory utilities, and zip/unzip) or for existing deployments that already rely on it; it is not required for the native tool set.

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

Install the server separately and set `command` to its actual executable path. Replace the `/opt/test` paths with your deployment directories, accessible to the server process, and allow only files chat users may access through its tools. This server configuration does not set the bot's own `agents_dir`, `chat_wiki.wiki_dir`, `images_dir`, `filesystem.allowed_directories`, or attachment permissions; configure those separately where needed.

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

For example, asking `Read /srv/bot/reference/runbook.md and summarize the recovery steps` requires an available file-reading tool that can actually access that path: native `read_file` with the path under `filesystem.allowed_directories`, or an enabled MCP file-reading server whose permissions include the path. Server permissions apply in addition to the model's visible tool set. If tool search is enabled, the model may first discover an MCP server tool with `search_tools` and then use `call_tool`.

Optional knowledge tools include `wiki_query`, `wiki_linter`, and the graph-memory tools such as `add_memory`, `search_nodes`, and `search_memory_facts`. Wiki operations need the appropriate chat wiki and its files; graph tools require enabled and successfully initialized graph memory. See [memory](memory.md) for their different roles, storage, and prerequisites.

For setup and troubleshooting, continue with [getting started](getting-started.md), [deployment](deployment.md), and [operations](operations.md). Return to the [project overview](../README.md).
