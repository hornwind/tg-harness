# Private Image Generation Tool (`image_generation_tool`)

`image_generation_tool` is the private raw generation tool that creates images
from text prompts through a configured image provider (OpenAI-compatible or
DashScope) and delivers them as files through the existing queue and router
pipeline. It is not registered in the process-wide tool registry; only the image
agent's executor in `internal/ai/tools/imageagent` invokes it under its held
token-guarded per-chat gate lease.

The main conversation sees the separate agent-facing `image_generation` tool in
`internal/ai/tools/imageagent`, which accepts a prompt plus optional reference
images, prepares references in the background, runs the image agent, and invokes
this raw tool once accepted. See that package and the [tools README](../README.md)
for the user-facing flow, schema, attempt budget, and exposure boundary.

## Policy exception: provider transports

Project policy requires model API clients to use the in-tree LangChain copy under
`pkg/langchaingo`. The user approved a narrow exception for this package: it uses
`github.com/openai/openai-go/v4` for the OpenAI-compatible transport and a
hand-written `net/http` adapter for DashScope. The exception is limited to
`internal/ai/tools/imagegeneration`; neither provider implementation may spread to
other features. The tool itself depends only on the local `ImageGenClientInterface`,
so provider types never reach the AI pipeline.

## Configuration

Provider settings live in the nested `image_generation` section:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Registers the main-facing `image_generation` tool backed by the image agent when true; constructs the raw tool for the agent without registering it. |
| `type` | `openai` | Backend: `openai` (default) or `dashscope`. Empty is treated as `openai`. |
| `endpoint` | empty | For OpenAI, the API base URL, for example `https://provider.example.com/v1`; the SDK appends `/images/generations`. For DashScope, the full generation URL used verbatim, for example `https://ap-southeast-1.maas.qwencloudapi.com/api/v1/services/aigc/multimodal-generation/generation`. |
| `api_key` | empty | Bearer credential. Never logged or rendered. Optional for OpenAI local providers; required for DashScope. |
| `model` | empty | Provider image model identifier. |
| `prompt_extend` | `false` | Value sent in the provider's `prompt_extend` field. |

The images directory remains the separate flat `images_dir` setting, defaulting to
`./images`. Environment-only configuration uses the dotted leaf spelling, for
example `TG_BOT_IMAGE_GENERATION.ENABLED`, `.TYPE`, `.ENDPOINT`, `.API_KEY`,
`.MODEL`, and `.PROMPT_EXTEND`.

When the section is enabled, startup configuration validation rejects an unknown
`type`; `openai` and an empty type require an absolute HTTP or HTTPS `endpoint` with
a host and a non-empty `model`. `dashscope` additionally requires an `https`
endpoint and a non-empty `api_key`. A missing or malformed value fails startup with
an error naming `image_generation.type`, `image_generation.endpoint`,
`image_generation.api_key`, or `image_generation.model`, before any subsystem
starts. A disabled section requires no provider fields.

The API key may be empty for a local OpenAI-compatible provider. The SDK refuses to
send credentials to a plain HTTP endpoint: an authenticated OpenAI request requires
HTTPS. DashScope validation requires both an HTTPS endpoint and a non-empty key. Do
not enable the SDK's unsafe plain-HTTP option.

## Exposure

The raw tool is never registered and cannot be resolved by any LLM surface,
including the main conversation, delegate-task leaves or fork mode, orchestrator
sessions, cron, wiki compiler/query, Aletheia, and summarization helpers. Its
only caller is the image agent's executor, which exposes it to the agent as
`image_generation_tool` alongside `sequentialthinking` and `context_status`.

The main-facing `image_generation` tool is registered when
`image_generation.enabled` is true and is available to the main conversation and
delegate-task fork mode. Orchestrator sessions, isolated delegate-task leaves,
cron, wiki compiler/query and deferred scope, Aletheia, and reply or compaction
summarization helpers exclude it. Fork-mode execution is intentional and bounded
only by the per-chat gate, so a fork can spend provider credits; isolated leaves
have no schema entry and cannot reach the private raw tool. Registration is
controlled by configuration, not by runtime health probing.

## Schema

This package exposes the raw agent-facing schema to the image agent; the main
conversation sees the separate `prompt` plus `references` schema in
`internal/ai/tools/imageagent`. The raw schema is built once at construction from
the configured model; changing the model requires a restart. The schema, allowed
ratios, and `n` bounds are the same for both backends.

| Parameter | Type | Rules |
|---|---|---|
| `prompt` | string | Required, non-empty. Whitespace-only text is accepted. |
| `negative_prompt` | string | Optional only when the configured model supports it. |
| `aspect_ratio` | string | One of `auto`, `9:16`, `4:5`, `1:1`, `4:3`, `3:2`, `16:9`, `21:9`. Defaults to `auto`, which lets the provider choose dimensions. Empty is treated as `auto`. |
| `n` | integer | Number of images, 1 through 4. Defaults to 1. Non-integral values are rejected. |

Model capability is matched by exact, case-sensitive ID:

- `qwen-image-2.1-pro` and `qwen-image-2.1-turbo` do not support `negative_prompt`.
  The parameter is omitted from their schema and a supplied value is rejected with
  an error naming the parameter and the model.
- `qwen-image-3.0`, `qwen-image-3.0-pro`, and unknown/generic models keep the
  parameter. The adapter sends it only when non-empty.

Unknown JSON fields are ignored. Malformed JSON, wrong field types, an unsupported
aspect ratio, a count outside 1 through 4, an empty prompt, and a supplied negative
prompt for an unsupported model all return actionable errors before any provider
call.

The combined `prompt` plus `negative_prompt` length is limited to 16384 Unicode
code points. The limit is not token-aware: CJK text or token-dense prompts can still
exceed the provider token limit. There is no operator-side length override; the
provider rejection is reported through the failure notice.

## Asynchronous behavior

The image agent calls `CallWithGateLease` under the chat gate lease acquired by
the main-facing `image_generation` tool. On acceptance, one gate critical section
verifies ownership, rotates the owner token to a fresh generation token, records
acceptance, and starts the generation on a detached 30-minute context; the
generation releases the rotated token on every exit path. The agent receives
acceptance text immediately and never waits for the provider.

The tool also retains the standalone `Call` path for its interface contract and
tests: it validates arguments before acquiring a fresh lease token, then transfers
and starts the generation. No production surface invokes the raw tool directly.

- At most one image pipeline runs per chat from the main `image_generation`
  acceptance through the detached generation's completion. A second same-chat
  main call fails fast with a "generation already in progress" error and recovery
  guidance.
- Gate leases are owner-token-guarded: stale, duplicate, non-owning, and
  post-transfer releases are no-ops, so a supervisor release cannot free another
  pipeline's or the generation's lease.
- Different chats are independent; total concurrent spend across chats is not
  capped. Provider-side quotas can bound overall spend.
- Caller cancellation after acceptance does not cancel the background generation.

## Delivery

Each adapter performs exactly one provider request per invocation with zero retries
and a 30-minute deadline. The adapter-owned HTTP client has no response-header
timeout, avoiding the SDK default's shorter header wait. The OpenAI adapter decodes
`b64_json` response payloads. The DashScope adapter sends `response_format=b64_json`
and decodes the returned Data URLs; it never polls or downloads provider URLs.

Images are validated again after decoding: each payload must be non-empty, at most
32 MiB decoded, and carry a PNG, JPEG, or WebP signature. The extension is chosen
from the content signature, never from provider metadata. Each file is created with
exclusive OS creation under a chat-scoped name
(`img_<chatID>_<unix-nanoseconds>_<index>.<ext>`), so two chats finishing in the same
millisecond cannot overwrite each other. Existing files are never overwritten.

When at least one file is saved:

1. One output carriage carrying every saved path is enqueued.
2. The success history note is enqueued with mention-type behavior, after the
   output carriage. The note states the delivered count and the saved file paths.

The mention-type success note may dispatch a reply turn; this is existing,
intentionally retained behavior. Partial save failures or rejected payloads still
count as success when at least one image remains: the success note reports the
delivered count and saved file paths, failures are logged, and no second notice is written. A response
with fewer images than requested delivers the valid images and logs the mismatch.

## Failure reporting

Background failures never create a user-facing carriage. Each failure produces:

- one structured audit log entry joining the chat ID, internal request ID, provider
  request ID when available, provider status when available, model, requested count,
  aspect ratio, duration, outcome class, and prompt length;
- one assistant-role history entry using the dedicated `tool_notice` message type.
  The consumer stores it in the main history bucket without dispatching a turn,
  setting a turn, touching accumulation state, or offering an output carriage. It is
  visible to subsequent main-context turns, including plain private messages.

The DashScope adapter parses the provider's `{request_id, code, message}` error
envelope. Its provider detail is `code: message`, redacted and capped like the
OpenAI detail; the `request_id` joins the audit log. An all-URL response or an
unusable 2xx body is `billed-undelivered`.

The notice repeats the generator identity `image_generator` in its text, names the
outcome class, and gives retry guidance. Provider error text is summarized and never
includes the API key or raw response bodies. Saved paths and the regeneration
warning are composed before the optional provider detail, so total-length
truncation drops detail before paths. Provider detail is truncated at 300 Unicode
code points, and the notice text is truncated at 1000 Unicode code points; a
truncation ellipsis adds three more code points.

| Class | Meaning | Guidance |
|---|---|---|
| `rejected` | A provider 4xx other than 429 refused the request before generation. | Adjust the prompt, model, or settings and retry. |
| `rate-limited` | The provider returned HTTP 429. | Wait before trying again. |
| `unknown` | Timeout, network failure, 5xx, or another unclassified outcome. | The request may still be processing or billed; check before retrying. |
| `billed-undelivered` | The provider processed the request but no usable image was delivered, or saved images could not be delivered. | The request may already be billed; saved paths are included when available, with a warning that regeneration may duplicate a billed request. |

A 30-minute timeout is an `unknown` outcome; the provider may have completed and
billed the request. No automatic retry is ever sent.

### Queue capacity and notice failures

Output-queue capacity is detected with the queue library's `queue.ErrQueueIsFull`
sentinel, not by comparing error strings. On capacity:

- a `billed-undelivered` notice carrying the saved paths is offered to the input
  queue;
- the files stay on disk for manual recovery;
- the user receives no escalation.

If the notice itself cannot be enqueued, the failure is logged only. There is no
retry and no alternative delivery path.

## Limits, memory, and shutdown

- The per-image decoded cap is 32 MiB. The OpenAI SDK may buffer the raw response
  body before decoding, and the DashScope adapter holds each Data URL string in
  memory before decoding, so the cap is not a complete memory bound.
- The DashScope success body is read through a 192 MiB limit; an oversized body is
  reported as `billed-undelivered`.
- The count bound (1 through 4) bounds decoded payloads in one invocation.
- Per-chat gating does not bound concurrent requests across chats.
- The background context is detached. During process shutdown, cancellation and
  completion are not guaranteed; delivery may be lost and no failure notice is
  guaranteed to be written. Normal exits still release the gate.

## Provider compatibility and manual acceptance check

Both adapters always send the configured `prompt_extend` value (default `false`)
because the provider's own default is the opposite. For the OpenAI-compatible
backend, a strict non-Qwen endpoint may reject this unknown field; the resulting
provider error is classified as `rejected` and surfaced actionably. The DashScope
native API accepts `prompt_extend` inside `parameters`. When `prompt_extend` is true,
the provider may enable its own thinking behavior; the tool does not send a thinking
field.

`negative_prompt` is sent only when non-empty and the configured model supports it.
The DashScope API documents `negative_prompt` for the 3.0 series and not the 2.1
series, matching the schema gate. DashScope limits `negative_prompt` to 500
characters; a longer value is rejected by the provider and surfaces as the
`rejected` outcome. The tool does not enforce this limit locally.

DashScope `response_format=b64_json` is documented for `qwen-image-3.0`,
`qwen-image-3.0-pro`, `qwen-image-2.1-pro`, and `qwen-image-2.1-turbo`. If the
configured model returns only image URLs instead (for example a 2.0-series model),
the tool reports `billed-undelivered` and names the supported models; it does not
download the URLs.

The automated suite uses local fake providers and never contacts a real model or
provider. The tests freeze request serialization and decode paths, but they cannot
prove that the real provider accepts the request. To verify a deployment, optionally
send one real request to the configured endpoint and model and check that:

1. the provider accepts the `prompt_extend` and `negative_prompt` fields where
   applicable;
2. the OpenAI-compatible backend returns `b64_json` payloads and an `x-request-id`
   header when available, and the DashScope backend returns Data URLs and a
   `request_id`.

This manual check is documentation only; do not add it to tests or CI.

## Operations and recovery

There is no health check, liveness probe, circuit breaker, or automatic retry.
Configuration validation at startup is the only readiness check.

Generated files remain in the flat images directory. Images saved before a queue
capacity failure, a partial save failure, a notice failure, a rollback, or process
shutdown stay on disk; they are not deleted automatically. Recover them manually
from the logged paths, then remove any orphaned files. Disabling
`image_generation.enabled` and restarting removes the main-facing tool and its
agent run without a database migration; existing image files remain until deleted
manually.