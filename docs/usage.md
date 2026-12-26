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
