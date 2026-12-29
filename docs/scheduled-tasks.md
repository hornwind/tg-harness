# Scheduled tasks and Dreaming

Cron jobs run configured prompts for a chat. One-shot reminders create future runs through a tool. Dreaming uses the cron controller for silent graph-memory maintenance. All require a running process and configured model backends; enabling them does not establish that an external service is reachable.

## Recurring jobs

Add a job to a working configuration, replacing the example chat ID with your actual nonzero Telegram chat ID:

```yaml
cron_tasks:
  enabled: true
  timezone: "Europe/London"
  controller_interval: "30s"
  archive_interval: "5m"
  archive_after: "1h"
  archive_dir: "./archive/cron"
  jobs:
    - name: "weekday-planning"
      schedule: "0 9 * * 1-5"
      chat_id: 123456789
      prompt: "Ask me which task I want to prioritize today."
      timeout: "5m"
      enabled: true
      run_as_subagent: false
      fork_context: false
      silent: false
```

The five cron fields are minute, hour, day of month, month, and weekday. This example runs at 09:00 Monday through Friday in the configured timezone. Use an IANA timezone such as `UTC` or `Europe/London`, and account for local daylight-saving changes. Give each job a unique `name` of 1–100 characters and a nonempty `prompt`.

| Setting | Meaning and default |
| --- | --- |
| `cron_tasks.enabled` | Master switch; false. |
| `timezone` | Cron timezone; `UTC`. |
| `controller_interval` | Poll pending runs; `30s`. |
| `archive_interval` | Check old terminal runs for archival; `5m`. |
| `archive_after` | Age before terminal runs are archived; `1h`. |
| `archive_dir` | Writable archive destination; `./archive/cron`; required when enabled. |
| `jobs` | Recurring job list; empty. |
| Job `enabled` | Set true explicitly; omission leaves the YAML job disabled. |
| Job `timeout` | Execution timeout; `5m`. |
| Job `run_as_subagent` | Enable the agent/tool execution path; false. |
| Job `agent` | Optional loaded agent name for the system prompt, skills, and isolated backend purpose. An absent definition uses the character prompt. |
| Job `fork_context` | Include the chat conversation context; false. |
| Job `silent` | Suppress visible Telegram output; false. |

Use Go duration strings such as `30s`, `5m`, and `24h` for these settings, not `1d`. Tool-enabled runs use filtered subagent tool access; `run_as_subagent: true` does not grant every main-conversation tool or bypass its scope guards. An isolated scheduled subagent starts from minimal context and resolves the agent file’s purpose before falling back to the backend named `default`. With `fork_context: true`, it replays the chat history using that named default backend and fails if the history cannot be replayed. Both modes load the configured agent’s instructions and skills. See [tools and agents](tools-and-agents.md).

At a firing, the scheduler persists a pending run in bbolt and notifies the controller. Polling handles missed/full notifications. The controller executes due runs and records terminal status. This is a scheduled prompt, so the resulting wording depends on the model; it is not a literal-message delivery guarantee. Cron initialization can fail while the rest of the bot stays running. Check logs instead of assuming that a working chat proves cron is active.

## One-shot reminders

For example, ask: “Remind me in 30 minutes to check the oven.” The model can call `schedule_reminder` with:

```json
{"delay":"30m","message":"Remind me to check the oven.","run_as_subagent":false}
```

`delay` and `message` are required. The optional boolean defaults to false; true enables tool access when the run executes. Delays support standard Go durations such as `1h30m` and whole-day suffixes such as `2d`; fractional days are rejected. The allowed delay is positive and at most `8760h` (one year).

The chat ID comes from request context. The tool persists a one-shot pending run and returns its scheduled time and run ID. Its registration is independent of the cron enable flag: successful creation does not mean a controller is running. Keep `cron_tasks.enabled: true`, verify controller startup, and retain bbolt storage. Execution happens when the bot and controller are available and may be later than the requested time; this is unsuitable for time-critical alarms. No reminder management command or cancellation tool is documented here because this tool only creates runs.

## Run retention and archives

Terminal runs older than `archive_after` are written as per-chat JSONL archives under `archive_dir`. The archiver syncs the file before deleting the corresponding stored runs. A sync failure retains them for retry; a deletion failure can leave both the archived copy and the stored row, causing duplicates on a later archive attempt.

Archival moves run records out of active bbolt storage; it is not automatic deletion of old archive files. Plan disk retention and backups yourself. It is also separate from the conversation compaction archives consumed by [Wiki memory](memory.md#practical-example-wiki-memory).

## Dreaming

Dreaming captures compaction summaries for configured chats, combines selected inputs with a summary of the live conversation tail, and runs two agent passes: a consolidator, then a graph agent. It is silent: no chat response and no model-history entry. Its outcome is available through logs and the scheduled run status.

Enable working [graph memory](memory.md#practical-example-local-embedder-and-memgraph-in-docker), enable cron, and configure one Dreaming job per chat:

```yaml
dreaming:
  model: "" # Optional exact backend name for the graph agent.
  word_budget: 100000
  run_timeout: "2h"
  graph_agent_max_iterations: 64
  buffer_dir: "./dreaming_buffer"
  jobs:
    - chat_id: "123456789"
      schedule: "TZ=Europe/London 0 3 * * *"
```

There is no `dreaming.enabled` setting. An empty job list disables registration, capture, and execution. Jobs configured while cron is disabled produce a warning and remain disabled. Unlike ordinary cron jobs, Dreaming requires its own `TZ=` or `CRON_TZ=` prefix on every five-field schedule. `chat_id` must be the exact decimal string, without whitespace, leading zeros, or a plus sign; duplicates and zero are rejected.

The sample shows defaults for the non-job values. The graph agent checks its definition’s purpose, then the backend name in `dreaming.model`, then purpose `chat` and the backend named `default`. The consolidator checks its own definition’s purpose, then purpose `summarization` and the backend named `default`. Tail summarization continues to use its existing `summarization` routing. `word_budget` counts whitespace-separated words in the consolidator input; the default is provisional and may exceed your model's usable window. A load-time token estimate is advisory, not a runtime safety guarantee. `run_timeout` requests cooperative cancellation across the run; it does not guarantee completion within that wall-clock time. `graph_agent_max_iterations` bounds the graph agent's outer tool loop.

Capture occurs on later compactions for configured chats, including the static-context compaction path. It does not backfill previous compactions. Per-chat Markdown buffer files are published atomically, but the buffer makes no fsync/crash-durability guarantee. Preserve `buffer_dir` and allow enough disk space.

A run reads the live uncompacted tail and buffered files, summarizes the tail, and selects inputs within the word budget. The consolidator merges that selection, then the graph agent uses graph tools to apply it. A mutation-blocked chat is refused, including a second check before the graph pass. A pass that fails to complete retains inputs for a later occurrence. Pool saturation, provider errors, deadlines, and quarantined graph writes can all prevent completion.

After both passes complete, the coordinator attempts to purge the run-start snapshot, even when the graph agent's final summary reports skipped statements or unknown outcomes. Purge failures leave files behind and are logged per file. A completed run therefore does not prove that every candidate fact was saved or every buffer file was removed. Operation counts in the outcome summary are model-reported, not measured; inspect logs and graph state when outcomes matter.

See [operations](operations.md) for failures and recovery, [configuration](configuration.md) for other settings, and [deployment](deployment.md) for persistent paths. These examples describe source behavior and were not tested against a live scheduler or model service. Return to the [documentation home](README.md).
