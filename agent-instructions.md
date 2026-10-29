# Agent Instructions

This document is a reference for people who write skills for the agents of this application. It describes the tools that an agent can call, and the systems that support the agents: skills, rules, wiki, and cron. It covers behavior that the agent sees, not the internal code.

## Tools

### Conversation tools

| Tool | What it does | Key parameters |
|------|--------------|----------------|
| `sequentialthinking` | Structured step-by-step reasoning for multistep analysis and planning. | `thought`, `thoughtNumber`, `totalThoughts`, `nextThoughtNeeded` |
| `websearch` | Searches the web. Returns up to 20 results. | `query`, `max_results` (1-20, default 5) |
| `image_generation` | Creates an image from a text prompt. The image goes to the chat when it is ready. | `prompt` (max 8000 characters), `aspectRatio`, `negativePrompt` |
| `vision_analyze` | Answers a question about one image. | exactly one of `image_path` or `image_url`, plus `question`. `image_path` accepts only files under `./images`. |
| `attach_files` | Attaches local files to the current response. | `files` (paths inside an allowed directory, default `./images`) |

### Delegation and orchestration

| Tool | What it does | Notes |
|------|--------------|-------|
| `delegate_task` | Runs a subagent and waits for its answer. | Blocks until the subagent finishes. Default timeout is 35 minutes. |
| `agent` | Starts an async orchestration session. | Returns a session key immediately. The final result arrives in the chat later. |
| `orchestrator_status` | Shows the state of the active session. | Read-only: elapsed time and prompts by state. |
| `orchestrator_stop` | Cancels the active session. | |

`delegate_task` parameters:

- `prompt`: required. The task for the subagent.
- `subagent_type`: optional. An unknown or empty value selects the default agent prompt.
- `fork_context`: optional. `false` is the default.

With `fork_context: false`, the subagent sees only your prompt. Make the prompt self-contained. With `fork_context: true`, the subagent starts from a copy of the current conversation.

Only one orchestration session can run per chat. A second `agent` call fails. The error message says to stop the first session with `orchestrator_stop`.

### Task list tools

The four task tools manage one shared task list per chat. The main conversation, subagents, and orchestrator sessions of the same chat see the same list. The list survives restarts.

| Tool | What it does |
|------|--------------|
| `TaskCreate` | Adds a task with status `pending`. |
| `TaskGet` | Returns one task by ID. |
| `TaskList` | Returns all tasks: ID, subject, status, owner, and blockers. |
| `TaskUpdate` | Updates one task: `subject`, `description`, `status`, `owner`, `metadata`, `addBlocks`, `addBlockedBy`. |

Notes:

- `TaskUpdate` accepts `status` values `pending`, `in_progress`, and `completed`. The value `deleted` removes the task and cleans up its dependency edges.
- `addBlocks` and `addBlockedBy` create dependency edges between tasks.
- A chat can hold a maximum of 100 live tasks.
- Task state never appears in the prompt. Call `TaskList` to see the current state.

### Knowledge and skill tools

| Tool | What it does |
|------|--------------|
| `load_skill` | Loads a skill by name and returns its Markdown body without the YAML frontmatter. |
| `wiki_query` | Answers a question from the wiki of the current chat. The answer cites pages as `[[wikilinks]]`. |
| `wiki_linter` | Runs health checks on the wiki of the current chat and returns a report. |

`wiki_query` takes one parameter: `question` (max 1000 characters). It answers only from wiki pages.

### Other tools

| Tool | What it does |
|------|--------------|
| `schedule_reminder` | Schedules a one-shot reminder for the current chat. Parameters: `delay`, `message`, optional `run_as_subagent`. `delay` accepts values such as `30m`, `48h`, and `2d` (days). The maximum delay is one year. |
| `aletheia_solve` | Multi-pass answer verification. Present only when the Aletheia feature is enabled in the configuration. |
| `context_compaction` | Compresses the long conversation history. |
| `mcp_<server>_<tool>` | Tools from MCP servers, for example filesystem or git tools. The name and schema of each tool come from its server. |

## Tool visibility

Not every surface sees every tool:

| Surface | Tool access |
|---------|-------------|
| Main chat | All tools. |
| `delegate_task` subagent | No delegation, orchestration, image, attach, compaction, or verification tools. Task list tools stay available. |
| Orchestrator session | Keeps `delegate_task`, but it cannot start another orchestration session. No image, attach, compaction, or verification tools. Task list tools stay available. |
| Cron run, subagent | No task list tools. The run-time guard also rejects the same tools as a subagent. |
| Wiki agent | No task list, delegation, orchestration, or verification tools. The MCP tool set is limited. |

In full, a subagent does not get: `delegate_task`, `agent`, `orchestrator_status`, `orchestrator_stop`, `aletheia_solve`, `image_generation`, `context_compaction`, `attach_files`. The system hides these tools, and it also rejects calls to them at run time.

A direct cron run (`run_as_subagent: false`, the default) does not start a subagent. The prompt enters the chat through the normal pipeline, and the main conversation answers it with the full toolset.

## Skills

A skill is a markdown instruction module that an agent loads on demand. Skills live in `./skills/<skill-name>/SKILL.md`.

### File format

The `SKILL.md` file starts with YAML frontmatter:

- `name`: required. Use only letters, digits, hyphens, and underscores. Use 64 characters or fewer.
- `description`: required. A one-line summary that says when to use the skill. The system cuts it at 2048 characters.
- `ephemeral`: optional. When `true`, the system does not record the skill in the loaded-skills list of the chat.

Other frontmatter fields are ignored. The body after the frontmatter holds the instructions. A skill directory can hold extra files next to `SKILL.md`.

### How skills load

1. The system lists all skills with name and description in a reminder message.
2. Before acting on a task that matches a listed description or names a skill, the agent calls `load_skill` with the exact name in `skill_name`, then follows the returned instructions. The listing contains summaries only.
3. The tool returns the skill's Markdown body without the YAML frontmatter.
4. The skill content stays in the context as part of the conversation history.
5. Context compaction replaces old history with a summary. A loaded skill can disappear with it.
6. Only permanently loaded skills (see the next section) return after compaction. Do not load a skill whose full content is already in the conversation, including a `<loaded_skill>` message. If such a skill is requested again anyway, the tool returns a short reminder stub, not the content. If the content is gone and still needed, call `load_skill` again; the next call returns the full content, or if it repeats the reminder, one more call returns it.

### Permanently loaded skills

A skill can stay in context permanently, without a `load_skill` call. The operator decides which skills these are: the configuration key `alwaysLoadedSkills` holds a list of skill names. The full body of each listed skill is injected into every conversation as a `<loaded_skill>` system message. These are the only skills that survive context compaction.

The default is an empty list, meaning no permanently loaded skills. The configuration is read at startup; changing the list requires a restart. A name that does not exist in the skills directory is skipped with a warning, and the conversation still builds without it.

### Skills in subagents

Agent definition files are markdown files in the agents directory (configuration key `AgentsDir`, default `./agents`). They can list skills in their frontmatter. A subagent then receives each listed skill as a pre-loaded `<loaded_skill>` message. The subagent does not call `load_skill` for them. An unknown skill name produces a warning, and the system skips that skill.

## Rules

Rules are plain markdown files in `./rules`. They have no frontmatter. The system appends every rule file to the system prompt of each conversation, in file-name order. Rules are always in context.

Use rules for permanent constraints. Use skills for procedures that the agent loads on demand. Orchestrator sessions can read rules from a separate directory (configuration key `orchestrator.rules_dir`).

## Wiki

The wiki is a knowledge base of compiled conversation knowledge, one per chat, under `./wiki/<chatID>/`:

- `index.md`: the catalog of all pages with one-line summaries.
- `concepts/`, `personas/`, `memories/`, `connections/`: the page directories.

Each page has frontmatter with `title`, `tags`, `sources`, `created`, and `updated`. The body stays under 200 words and links to other pages with `[[wikilinks]]`.

The system compiles the wiki by itself from chat archives. Compilation runs after context compaction, and also on a timer when the feature is enabled in the configuration (`chat_wiki.*`). Agents do not write wiki pages directly. After each compilation, the system puts the wiki index into the chat context.

To use the wiki, call `wiki_query` with a question. The tool reads the index and the linked pages, and answers only from them.

## Cron

Cron runs scheduled prompts in a chat. Recurring jobs are configuration-only. They live in the configuration file under `cron_tasks.jobs`. No tool can create, list, or delete them. Global settings under `cron_tasks` include `enabled` and `timezone` (default `UTC`).

Each job has these fields:

| Field | Meaning |
|-------|---------|
| `name` | Unique job name. |
| `schedule` | Standard five-field cron expression. |
| `chat_id` | The chat that receives the prompt. |
| `prompt` | The prompt text. |
| `timeout` | Run timeout. Default is 5 minutes. |
| `run_as_subagent` | `true` processes the prompt in a subagent instead of the main chat flow. |
| `agent` | Agent name for the subagent system prompt. |
| `fork_context` | `true` gives the subagent the full chat context. |
| `silent` | `true` delivers the result as an internal message instead of a cron message. |
| `enabled` | Turns the job on or off. |

At the scheduled time, the application sends the prompt to the chat as an internal cron message. With `run_as_subagent: true`, a subagent processes the prompt, and its final text goes to the chat.

The only agent-facing scheduling tool is `schedule_reminder`. It creates one-shot reminders, not recurring jobs.

## Add a new skill

1. Create the directory `./skills/<skill-name>/`.
2. Write `SKILL.md` with the frontmatter fields `name` and `description`.
3. Write the instructions in the body. Keep them short, specific, and self-contained.
4. Write the description so that it tells the agent when to use the skill.
5. Set `ephemeral: true` when the skill must not go into the loaded-skills list of the chat.

The skills reminder then lists the new skill together with its description.
