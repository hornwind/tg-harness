# tg-harness

A hands-on learning and experimental project for testing interesting hypotheses about agent harnesses and understanding how they work internally. A functioning, self-hosted Telegram bot provides the setting: conversations with models served through OpenAI-compatible APIs, tools, and delegated agents, with separate context for each chat.

## Highlights

- **Two approaches to memory.** [Graph memory](docs/memory.md#practical-example-local-embedder-and-memgraph-in-docker) uses Memgraph and local embeddings to retrieve entities and relationships. [Wiki memory](docs/memory.md#practical-example-wiki-memory) takes a different approach, compiling conversation archives into readable Markdown knowledge pages.
- **Subagents and background orchestration.** [Delegation](docs/tools-and-agents.md#delegated-subagents) waits for a subagent's result; [background orchestration](docs/tools-and-agents.md#background-orchestration) returns immediately and sends results later, with one active orchestration session per chat. This is useful for background research that can fan out to subagents. Delegated workers share a bounded pool; the orchestration loop itself runs outside it.
- **Aletheia-inspired answer verification.** The `aletheia` tool ([implementation](internal/ai/tools/aletheia), built on the graph-backed [`pkg/aletheia`](pkg/aletheia) solver) [generates, verifies, and revises answers](docs/tools-and-agents.md#aletheia-verification) in response to an explicit request. Inspired by [Google DeepMind's Aletheia](https://deepmind.google/blog/accelerating-mathematical-and-scientific-discovery-with-gemini-deep-think/); in experiments with small local models, it noticeably improved answer quality.
- **An interactive tool loop.** The model can [send progress messages](docs/tools-and-agents.md#search-analysis-images-and-delivery) with `send_message`, while [follow-up instructions](docs/usage.md#add-instructions-while-work-is-running) can steer an active turn between tool rounds.
- **Dynamic tool discovery.** With [opt-in tool search](docs/tools-and-agents.md#availability-and-discovery), the model searches scoped summaries of deferred tools, requests full schemas on demand, and invokes the selected tool through `call_tool`, keeping deferred definitions out of the initial tool list.
- **Opt-in shell access.** The [shell tools](docs/tools-and-agents.md#shell-tools) let the model discover and inspect configured environments with `shell_info` and run foreground or background commands with `execute_command`. The operator defines named host and/or CRI environments under `shell.environments`; a minimal enabled configuration provides the built-in `host` environment, and a host environment runs commands with the bot’s OS permissions. For containers, configure a shared global `shell.cri` block plus named CRI entries (see the [CRI guide](docs/cri-dockerd.md)). Each environment has its own sandbox, workspace, and lifetime, and all authorized chats share each environment. Each command starts a fresh shell.
- **Context-aware model parameters.** Optionally [scale temperature, top-p, and repetition penalties](docs/configuration.md#models) with context utilization, using reported token usage and the model's configured context capacity.
- **Minimal multi-tenancy.** One bot serves multiple Telegram chats with [chat-scoped conversation context and memory](docs/memory.md), while configuration, model providers, and the agent pool are shared.
- **Scheduled tasks and Dreaming.** Configure [recurring agent jobs and one-shot reminders](docs/scheduled-tasks.md); [Dreaming](docs/scheduled-tasks.md#dreaming) processes conversation summaries in two background passes to consolidate and update graph memory.
- **Prometheus metrics.** An optional [metrics endpoint](docs/operations.md#logs-and-metrics) exposes operational measurements for scraping.

Graph-memory episode payloads are [journaled in local BoltDB before asynchronous extraction](docs/memory.md#write-wait-then-query) into the graph. Acceptance means the payload was stored locally, not that extraction has finished.

## MCP

[External MCP servers](docs/tools-and-agents.md#mcp-and-memory-capabilities) can give the bot filesystem and browser access to the web, alongside its built-in web search. The recommended setup is `rust-mcp-filesystem` for filesystem tools and Lightpanda for browser tools. Configure and enable these servers separately. `rust-mcp-filesystem` lets you restrict the agent's filesystem access to specific paths.

## Start here

Follow [Getting started](docs/getting-started.md) to create a private bot with one model provider. You need the Go version in [go.mod](go.mod), native libvips build dependencies, a Telegram bot token, and provider credentials.

After creating `config.yaml`, its prompt file, and the database directory as described there:

```sh
go run ./cmd/main.go --config ./config.yaml
```

The [configuration template](config-template.yaml) contains examples for optional features; it is not a ready-to-run configuration. Replace credentials, model names, paths, and Telegram allowlists.

## Running on Orange Pi 5

The harness runs great on an Orange Pi 5 alongside a local BGE-M3 embedder and Memgraph. See [deployment](docs/deployment.md) and the [local embedder and Memgraph example](docs/memory.md#practical-example-local-embedder-and-memgraph-in-docker) for setup guidance.

## Guides

- [Documentation index](docs/README.md)
- [Configuration reference](docs/configuration.md)
- [Telegram usage](docs/usage.md)
- [Tools and agents](docs/tools-and-agents.md)
- [Memory: Wiki and graph database](docs/memory.md)
- [Scheduled tasks and Dreaming](docs/scheduled-tasks.md)
- [Deployment](docs/deployment.md)
- [Operations and troubleshooting](docs/operations.md)

Metrics are disabled by default. The optional endpoint has no built-in authentication or authorization; restrict network access before enabling it. See [Operations](docs/operations.md).

Contributor guidance: [Code standards](CODE_STANDARDS.md).
