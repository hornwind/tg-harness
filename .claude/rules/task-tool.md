# Task Tool Group

Four tools - `TaskCreate`, `TaskGet`, `TaskList`, `TaskUpdate` - manage one shared task list per chat. The main conversation, `delegate_task` leafs (fork and isolated), and `agent` orchestrator sessions with their dispatched leafs all see and modify the same list. State persists in the chat's BoltDB bucket under key `tasks` and survives restarts. The canonical LLM-facing descriptions and schemas live in `features/task-tool/tool-description.md`; the Go constants in `internal/ai/tools/tasktool/schemas.go` are dev-time verbatim transcriptions of that document - drift between them is a review finding.

## Behavior

- Per-chat scope: the chat is resolved only from the request context (`requeststate.GetChatIDFromContext`); no tool takes a chatID parameter, so a leaf cannot touch another chat's list.
- Persistence: versioned envelope `{"v":1,"next_id":N,"tasks":[...]}` under `ctxbuild.KeyTasks`; fail-closed decode - unsupported version or corrupt JSON returns an actionable error and never silently resets state.
- IDs: per-chat monotonic decimal strings, never reused after deletion. Manual deletion of the `tasks` key is the sole documented reset.
- Statuses: `pending` / `in_progress` / `completed` are live; `deleted` permanently removes the task and strips its ID from every other task's `blockedBy` (cascade).
- Dependencies: an edge is stored only as the blocked task's `blockedBy`; `blocks` is derived at read time and never persisted. Unknown-ID, self-reference, and cycle edges are rejected with distinct actionable errors. Edges onto completed tasks are accepted but never shown as open blockers.
- Cap: 100 live tasks per chat; a create past the cap errors with a cleanup hint suggesting `status: "deleted"`.
- Owner: free-form label, last-write-wins, no claim guard. Two parallel claimants can both believe they own a task; accepted v1 property.
- Actor attribution: every operation logs the acting identity from the context. Empty or absent reads as `"main"` (unattributed). Actor is telemetry only, never authorization.

## Actor Injection Sites

1. `delegateTaskTool.Call` - the leaf execution context gets actor = `cmp.Or(subagentType, "general_purpose")`, covering both fork and isolated construction (single wrap before the `pool.SubmitSync` timeout).
2. Orchestrator session context - actor = `Session.Key`, wrapped after Session construction, before the session goroutine.

Nested spawns always overwrite: the innermost agent wins. Orchestrator-intercepted `delegate_task` dispatches need no separate wrap - they forward into `delegateTaskTool.Call`, where site 1 injects. A new spawn path must add its own `requeststate.WithActor` wrap or it silently logs as `"main"`.

## Key Files

| File | Purpose |
|------|---------|
| `internal/ai/tools/tasktool/tasktool.go` | Four tool structs, input parsing, camelCase output rendering |
| `internal/ai/tools/tasktool/store.go` | Per-chat lock map, envelope load/save, CRUD, dependency validation |
| `internal/ai/tools/tasktool/schemas.go` | Verbatim-transcribed descriptions and parameter schemas |
| `internal/ai/tools/tasktool/actor.go` | Actor resolution with `"main"` fallback |
| `pkg/ctxbuild/keys.go` | `KeyTasks = "tasks"` storage key constant |
| `internal/ai/requeststate/state_manager.go` | `WithActor` / `ActorFromContext` |
| `internal/ai/tools/langchain_integration.go` | Registration in `initializeTools` (after the delegate_task block) |
| `internal/tgrouter/cron_adapters.go` | Cron schema filter excluding the four names |
| `internal/wiki/toolprovider/toolprovider.go` | `DefaultExcludedTools` includes the four names |
| `internal/wiki/query/query.go` | Query-local mirror of the exclusion list (import cycle) also includes the four names |
| `features/task-tool/tool-description.md` | Canonical contract document (review-time diff source) |

## Constraints

- Task tools MUST stay OUT of `lightweight.SubagentExcludedTools`, `orchestrator.orchestratorExcludedTools`, and the cron controller's guard list - leafs and orchestrator sessions keep them, and the cron guard list is shared with isolated-leaf filtering, so adding task tools there would strip them from leafs too. Exclusions are ONLY the cron adapter schema filter and the two wiki exclusion lists (`DefaultExcludedTools` plus the query-local mirror in `internal/wiki/query/query.go`), and all are schema-visibility only: schema hiding never blocks execution in this codebase.
- No system-prompt or context-prefix injection of task state; it would break provider prompt-cache reuse and merkle change detection. Agents discover state via TaskList.
- Tool names stay CamelCase (`TaskCreate` etc.) - the descriptions reference these exact names; `tasktool.ToolNames` is the canonical list.
- `activeForm` does not exist in this port; no surface renders it.
- Output JSON and the persisted envelope share one camelCase encoding; only the envelope framing keys (`v`, `next_id`, `tasks`) are internal.
