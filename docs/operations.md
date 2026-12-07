# Operations

Operate the bot as a process with several independent stores and external services. A successful Telegram reply does not verify optional graph, Wiki, cron, or Dreaming components. Start with [getting started](getting-started.md), [configuration](configuration.md), and [deployment](deployment.md).

## Logs and metrics

The logger writes Zap console-formatted logs to stderr with ISO8601 timestamps and caller information. Capture stderr with your process supervisor or container logging system and configure retention there. `log_level` / `--log-level` controls verbosity; runtime level changes affect the process globally. Debug logs and error messages may reveal request or operational details, so restrict log access.

For failures, retain the component, chat ID, run/job ID, episode UUID, timestamp, and error together. These identify which store and workflow need inspection. Dreaming logs report per-stage completion, model-reported token counts, and its final outcome summary; absent usage is not evidence of zero token use.

Metrics are disabled by default. A local-only example is:

```yaml
metrics:
  enabled: true
  addr: "127.0.0.1:2112"
  path: "/metrics"
```

After launch, inspect it locally:

```sh
curl --fail http://127.0.0.1:2112/metrics
```

When enabled without an address override, the default is `0.0.0.0:2112`, serving `/metrics`. There is no built-in authentication or authorization. Bind privately or protect access with a firewall or an authenticated reverse proxy. Metrics can contain operational labels such as chat identifiers; treat access as privileged. This command is a suggested operator check, not a reported live test.

## Shutdown and persistent paths

The router implements teardown for the bot, album buffer, worker supervisor, cron scheduler/controller, tool executor and MCP connections, health checker, and graph memory. Graph memory closes before the bbolt repository because workers may still update its journal. The graph journal's default drain grace is `30s`, followed by cancellation and waiting for owned work to settle.

Do not assume the CLI wires operating-system signals into that teardown: `cmd/main.go` currently calls command execution directly, and its signal-handling example is commented out. A SIGTERM or forced termination must not be described as a verified graceful shutdown. Account for interrupted work when inspecting the next startup, and verify your actual supervisor behavior before relying on drain time.

| Data | Location |
| --- | --- |
| Conversation context, pending/terminal cron runs, graph write journal | `<db_path>/data.db`. |
| Extracted graph memory and embeddings | Your graph-provider database and its storage volumes. |
| Wiki pages and compilation metadata | `chat_wiki.wiki_dir`, default `./wiki`. |
| Conversation compaction archive inputs | `./archive/context_<chatID>/`. |
| Archived scheduled runs | `cron_tasks.archive_dir`, default `./archive/cron`. |
| Dreaming buffer inputs | `dreaming.buffer_dir`, default `./dreaming_buffer`. |
| Orchestrator compaction archives | `orchestrator.compaction.archive_dir`, default `./orchestrator_archive`. |

Relative paths depend on the process working directory. Preserve that directory across deployments, create the database parent directory before launch, and give the process write permission to enabled data paths. Do not point multiple bot processes at one bbolt file. Preserve configuration, prompt files, agents, skills, and required media/output paths alongside the data they describe.

## Backups and recovery

There is no application backup/restore command or established coordinated recovery procedure across these stores. Plan backups for bbolt, the graph database, Wiki and archive directories, Dreaming buffers, and configuration. Use the database provider's supported backup procedure for graph storage. The repository's graph-provider Compose fixtures have no volume mappings and are disposable; they do not supply a production persistence or backup strategy.

For a simple offline file backup, first ensure the bot process has stopped and no process is writing its local files, then copy `data.db` and the relevant directories. A raw copy of an actively written bbolt file is not a documented safe backup workflow here. Coordinate graph-provider snapshots with the local journal: restoring only one side can replay already-applied work, lose accepted work, or leave journal/graph state inconsistent. Preserve the original copies while assessing a recovery.

After restoring with an operator-managed procedure, verify path ownership, configuration, model/embedder compatibility, graph connectivity, pending writes, and scheduled runs before reopening normal traffic. Cron archives and Wiki pages are not substitutes for the live database. Graph facts alone do not restore pending journal payloads. Treat pending reminders and jobs as potentially still actionable after restoring their bbolt records.

## Graph write journal and manual reconciliation

`add_memory` reports three distinct admission outcomes: accepted, definitely not accepted, or acceptance unknown. Acceptance commits the episode and ordering information to bbolt; graph processing happens later. An unknown outcome includes an episode UUID and must not be blindly resubmitted. Each new call gets a fresh UUID and can duplicate logical content.

| Journal state | Operational meaning |
| --- | --- |
| `pending` | Accepted and awaiting processing in per-chat order. |
| `in-flight` | Claimed by a worker before the engine call. |
| Successful completion | Local row is removed after success. |
| `failed` | Terminal failure with proven no semantic graph mutation; retained for diagnostics and quota. |
| `needs-reconciliation` | Mutation may have occurred or its outcome is unknown; retained and never automatically retried. |
| Corrupt/unknown-version row | Preserved raw; blocks that chat like a reconciliation row. |

A reconciliation row blocks new graph submissions and mutations for its chat; other chats continue. Failed, quarantined, and corrupt rows count toward admission limits. Increasing quota does not resolve an uncertain mutation.

Default retry behavior is exponential backoff from `30s` up to `10m`, with at most five engine attempts and a `15m` per-job deadline. Validation failures are terminal. Retryable readiness/transport/query failures are retried only when mutation safety allows it. A durable mutation marker takes precedence over the reported error: possible mutation leads to quarantine rather than a blind retry. Disabling graph memory preserves journal data and stops journal processing.

For an uncertain or blocked write:

1. Retain the exact error, episode UUID, chat ID, and logs. Prevent further manual mutations in that chat while investigating; a live bot may otherwise continue other work.
2. Preserve the bbolt file and graph state using a safe backup procedure. Do not delete the journal row, reset the database, or repeatedly call `add_memory` to test recovery.
3. Inspect the retained payload and actual graph records for that episode with qualified operator tooling. Establish whether semantic writes occurred and whether they completed; do not infer this only from a timeout or transport error.
4. Reconcile graph and journal together through a reviewed manual maintenance procedure. This repository does not expose a model-facing reset or a supported CLI reconciliation command, so the exact repair depends on the observed state and must be reviewed before modifying storage.

Deleting a graph entity or episode does not itself reconcile a journal row, repair all derived graph state, or guarantee erasure from other stores and backups. Synchronous graph mutations have their own partial/unknown outcome risks. See [memory](memory.md) for the distinction between graph facts, episode admission, Wiki files, and conversation context.

## Access and privacy

Configure `allow_users`, `allow_groups`, and `admin_users` deliberately before use; see [Telegram usage](usage.md) for their current command and message boundaries. Tool execution can contact configured model endpoints, graph/embedding services, and MCP servers. Tool-enabled scheduled jobs and delegated agents act with the process's permitted integrations, subject to their tool-scope guards. Prompt instructions are not a replacement for host or service permissions.

Protect the Telegram token, model API keys, embedding credentials, database credentials, and MCP environment values. Use restrictive file permissions and private service networking. A local embedder keeps embedding requests local to that endpoint; it does not make graph extraction or the rest of the bot local when model backends are remote.

Conversation text can persist in bbolt, compaction archives, Wiki pages, graph episodes/facts, Dreaming buffers, cron archives, logs, and backups. Clearing one store is not a complete deletion across all of them. Limit host-file exposure with `attach_files_allowed_dirs`, and grant configured MCP executables only the filesystem and network access they need. The bot's chat separation does not remove the need to protect shared host storage and external databases.

## Troubleshooting

| Symptom | Check first |
| --- | --- |
| Cannot open database | Existing parent of `db_path`, permissions, working directory, and another process holding `data.db`. |
| Bot replies but graph tools are unavailable | `graph_memory.enabled`, startup wiring errors, both configured LLM tiers, embedder registration, vector width, and database connectivity. |
| Local Memgraph/embedder connection fails | Actual published ports and URLs from the bot's network namespace; container loopback is not the host. |
| Accepted memory is not searchable yet | Asynchronous processing, correct chat, journal errors/quarantine, extraction result, and query relevance. Avoid duplicate submissions. |
| Graph writes refuse a chat | Reconciliation/corrupt rows or quota; follow the manual procedure above. |
| Wiki query has no information | Compaction archives exist, both automatic flags enabled, cooldown elapsed after a trigger, compiler logs, and `index.md` plus referenced pages in that chat's Wiki. |
| Reminder/job does not execute | Cron master switch, controller/scheduler startup, explicit job enable flag, timezone, due time, pending run status, and model/pool errors. |
| Dreaming captures nothing | Cron enabled, exact per-chat Dreaming job configured, and a later compaction occurred; there is no backfill. |
| Dreaming fails or retains buffers | Stage errors, pool capacity, model window/timeout, graph wiring, mutation blocks, and filesystem permissions. |
| Archives grow unexpectedly | Archive retention is operator-managed; deletion/sync errors can preserve or duplicate records. |
| Metrics are unavailable | Enable flag, bind address/port, configured path, listener errors, and network protections. |

These are source-derived checks, not results from a live deployment. [Scheduled tasks](scheduled-tasks.md) explains run lifecycle; [tools and agents](tools-and-agents.md) explains tool discovery and permissions. Return to the [documentation home](README.md).
