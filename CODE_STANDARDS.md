# Code Standards

This guide collects the project's contributor-facing code standards from
[CLAUDE.md](CLAUDE.md) and the detailed rules linked below. It does not replace those
rules, establish new precedence, or describe agent orchestration. Use the linked sources
for the full contracts and check current code/configuration before applying an example.

## Scope and maintainability

- Read the affected implementation and relevant callers before editing. Make the smallest
  sufficient change and preserve existing behavior outside the requested scope.
- Match local conventions. Avoid unrelated cleanup, speculative features, compatibility
  shims, and abstractions that only make a simple change harder to understand.
- Respect existing layers and interfaces. Keep low-level mechanics behind their existing
  services; do not bypass them to make a feature easier to wire.
- Keep members private unless external access is required. Widening existing private access
  requires explicit user authorization. Preserve existing public and serialized contracts.
- Remove imports and declarations made unused by your change. Leave unrelated cleanup for
  separately authorized work.
- Prefer early returns, descriptive names, and named options over unclear boolean arguments.
  Use descriptive constants for meaningful repeated values and standard constants where
  available. Avoid unnecessary one-use wrappers.
- Write comments and documentation in English. Comments explain non-obvious intent or
  constraints; do not put ticket/task/requirement IDs or task links in code comments.
- Choose the smallest design that makes affected behavior, state ownership, and side effects
  easy to understand, test, and change. Keep related responsibilities together and avoid
  requiring callers to coordinate hidden flags across modules.

### State, boundaries, and experience

For affected stateful behavior, trace its owner, events, guards, transitions, invariants,
external effects, cancellation, persistence, and recovery through relevant callers. Distinguish
known failure from uncertain outcomes when retry safety depends on it. Make the model explicit
only as far as needed to understand and verify it; stateless changes need no model. A short
transition table may help, but enums, frameworks, durable journals, and tests for every modeled
transition are not automatic requirements.

Assess relevant user experience (predictability and recovery), developer experience
(readability and safe change), and agent experience (discoverable code/contracts, unambiguous
tool outcomes, and safe retries). Preserve unaffected behavior, state material tradeoffs,
and verify meaningful observable invariants and failure paths. Do not promise improvement
in every dimension or infer runtime safety from static checks.

Reuse existing boundaries first. Introduce a small consumer-needed interface or injected
function for a real responsibility, external effect, required variation, or deterministic test
boundary, even with one production implementation. Avoid layers for hypothetical reuse.
Consume existing validated configuration for genuine policy/deployment variation; do not
hardcode it away to simplify a call or turn every local constant into a setting.

Specs settle externally visible behavior, security and cross-component contracts,
persistence/recovery guarantees, and material dependencies. Implementers choose simple private
helpers, local representations, layout, and equivalent synchronization within those contracts.
Return material gaps for reconciliation; preserve protected/public API and write-ownership
limits when improving placement or structure.

## Go and context

[go.mod](go.mod) is authoritative for the Go version. Use compatible modern idioms,
including `maps.Copy` and `errors.AsType` when appropriate. A tool reporting an unknown
Go version does not override the module directive.

Never pass a nil `context.Context`. Propagate the appropriate parent context so deadlines
and cancellation remain connected to the operation. Use `context.TODO()` when no appropriate
context is available; do not replace a usable caller context with a detached one.

Confirm IDE diagnostics against actual builds, tests, and [.golangci.yml](.golangci.yml).
The configured linter disables `unused`; an IDE hint alone does not establish a required
cleanup or prove that a symbol is unused. Other valid diagnostics still need assessment.

## Architecture and boundaries

The message path is Telegram router → chat-isolated queue pool → worker/consumer → message
handler → configured AI backend → response. Preserve these boundaries and existing service
contracts. Useful entry points are:

| Area | Contract or implementation guide |
| --- | --- |
| Core data models | [internal/models/README.md](internal/models/README.md) |
| Message handling | [internal/ai/msghandler/doc.go](internal/ai/msghandler/doc.go) |
| Tools | [internal/ai/tools/README.md](internal/ai/tools/README.md) |
| Application agents | [internal/ai/agents/doc.go](internal/ai/agents/doc.go) |
| Configuration | [pkg/config/README.md](pkg/config/README.md) |
| Queue isolation | [internal/queuepool/queuepool.go](internal/queuepool/queuepool.go) |

### LLM integration

The main conversation's initial generation, empty-response retry, and post-tool continuations
must execute synchronously on the chat worker, outside `pkg/agentpool`, through a concrete
single-generation lightweight agent. These calls inherit the turn context and use the configured
backend's `request_timeout`. Pool admission and `agent_pool.task_timeout` apply only to pooled tasks.
All other application LLM generation, including auxiliary calls inside `msghandler`, must use concrete
agents from [pkg/lightweight-agent](pkg/lightweight-agent/doc.go) through the existing
[pkg/agentpool](pkg/agentpool). Extend these shared implementations compatibly when needed.
Do not introduce feature-specific substitutes, custom `Agent`-compatible implementations,
or direct feature-level generation bypasses.

Backend selection, provider, model, and generation options come from existing configuration
and the configured backend registry. Do not hardcode them or silently override configured
settings in application code.

Model API clients must use the in-tree [pkg/langchaingo](pkg/langchaingo/README.md).
Check this copy first when debugging its behavior; it can differ from upstream. Extend it
locally when needed. Importing or porting upstream langchaingo code requires prior user
approval. Treat the copy as vendored code: it is lint-excluded and must not be restyled.

## Logging and string construction

Use [pkg/logging](pkg/logging/logger.go) with chained typed fields, as specified in
[the logging rule](.claude/rules/logging.md). Keep log messages stable and put variable
values into fields; add errors with `WithError`.

```go
logging.GetLogger().
    WithString("component", "tgrouter").
    WithInt64("chatID", chatID).
    WithError(err).
    Warn("failed to process update")
```

Do not use inline key-value arguments such as `Warn("failed", "chatID", chatID)` or
`fmt.Sprintf` inside log messages. Use the typed methods instead.

**Never use `+` to concatenate strings, including split string literals.** This is a project
anti-pattern, not a style preference; see [the string construction rule](.claude/rules/no-string-concatenation.md).
Outside logging, `fmt.Sprintf` is permitted, for example `fmt.Sprintf("%s.md", path)`.

## Errors returned by LLM tools

Errors from `Call(ctx, input string) (string, error)` in `internal/ai/tools/` must tell
the model what failed, the operation/resource/parameter involved, the plain-language cause,
and how to recover: retry, correct input, ask the user, or try an alternative.

Wrapping an opaque error with only "tool call failed" is insufficient. `%w` may preserve
Go error identity, but the surrounding message must still be self-contained and actionable.
For the complete contract, see [tool error messages](.claude/rules/tool-error-messages.md).

## Tool-call history

Follow [the history rule](.claude/rules/tool-calls-history.md) when changing tool execution,
history assembly, or provider serialization:

- Append every assistant response exactly once. Append tool-calling responses before tool
  execution; append the final response after the tool loop exits.
- Each tool call gets exactly one `llms.ChatMessageTypeTool` response with a matching
  `ToolCallID`. Tool responses follow the calling assistant message before the next model
  or user turn; do not duplicate the assistant message between them.
- Preserve returned `ReasoningContent`, especially for tool-calling assistant messages.
  Store it in the separate `MessageContent.ReasoningContent` field, not `Parts`.
- In the history-mutation pattern covered by the rule, pass history by pointer so updates
  reach the caller. Do not mutate a detached slice header and lose appended messages.
- Preserve reasoning through request serialization when `llms.WithReturnThinking(true)`
  is set; losing it can make provider tool-call histories invalid.

### Application delegation tools

Bind `delegate_task` to the actual caller and its ordered declarations. A fork
copies the submitted prefix before the current assistant/tool block and inherits
the caller's backend and sampling. Never rebuild it from storage. Only missing or
empty history permits isolated fallback. Enforce inherited permissions on direct
and deferred calls even when fork declarations remain visible. Orchestration
controls remain excluded. Allow another delegation only with explicit caller
authority and remaining `delegate_task.max_depth` (default 1, zero disables it).

## bbolt chat buckets

Chat bucket names must be the exact decimal Telegram chat ID, including the negative sign
for group IDs. Do not add `chat_`, `user_`, or another prefix; features share this namespace.
For example, use `fmt.Sprintf("%d", chatID)`.

Prefixes are allowed only for nested buckets inside a chat bucket, such as `ctxA`, `ctxB`,
and `runs`. See [the bucket naming rule](.claude/rules/boltdb-bucket-naming.md).

## Verification

Use meaningful focused checks for affected behavior and run the checks explicitly required
by the task. Confirm changed concurrency and persistence boundaries when applicable.
Preserve full output and exit statuses; environmental or pre-existing failures remain failed
checks and must be reported with their limits. Do not infer runtime/provider correctness
from static checks alone. Code changes require independent review, including review fixes.

The [Makefile](Makefile) defines these commands; select the relevant targets rather than
assuming every target is a unit-test-only check:

| Command | What it runs |
| --- | --- |
| `make build` | Builds `./cmd/main.go` into `bin/openai-tgbot` |
| `make test` / `make test-unit` | `go test ./tests/unit/... -v -timeout=60s` |
| `make test-unit-race` | Unit suite with `-race -timeout=120s` |
| `make lint` | `golangci-lint run` |
| `make vet` | `go vet ./...` |
| `make fmt` | `go fmt ./...`, which writes files |
| `make check` | Formatting, vet, and lint; formatting writes files |

Package-local tests can live outside `tests/unit`; run the affected package tests as needed.
Use current [.golangci.yml](.golangci.yml) for enabled analyzers and exclusions, including
`pkg/langchaingo`, rather than applying a blanket restyle to vendored or generated code.
Inspect formatting changes so a broad write command does not sweep unrelated work into a diff.
Live-provider targets (`graphtools-e2e`, `graphmemory-*`) and fuzz targets have their own prerequisites; check the relevant Makefile target comments before running them.
