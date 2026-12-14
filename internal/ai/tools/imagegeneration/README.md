# Image Generation Tool

`image_generation` creates images from text prompts through an OpenAI-compatible
image provider and delivers them as files through the existing queue and router
pipeline. The tool accepts a request immediately and generates in the background.

## Policy exception: official OpenAI Go SDK

Project policy requires model API clients to use the in-tree LangChain copy under
`pkg/langchaingo`. The user approved a narrow exception for this package: it uses
`github.com/openai/openai-go/v4` for the provider transport. The exception is
limited to `internal/ai/tools/imagegeneration`; the SDK must not spread to other
features. The tool itself depends only on the local `ImageGenClientInterface`, so
provider types never reach the AI pipeline.

## Configuration

Provider settings live in the nested `image_generation` section:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Registers the tool when true. |
| `endpoint` | empty | Full API base URL, for example `https://provider.example.com/v1`. The SDK appends `/images/generations`. |
| `api_key` | empty | Bearer credential. Never logged or rendered. |
| `model` | empty | Provider image model identifier. |
| `prompt_extend` | `false` | Value sent in the provider's `prompt_extend` extension field. |

The images directory remains the separate flat `images_dir` setting, defaulting to
`./images`. Environment-only configuration uses the dotted leaf spelling, for
example `TG_BOT_IMAGE_GENERATION.ENABLED`, `.ENDPOINT`, `.API_KEY`, `.MODEL`, and
`.PROMPT_EXTEND`.

When the section is enabled, startup configuration validation requires an absolute
HTTP or HTTPS `endpoint` with a host and a non-empty `model`. A missing or malformed
value fails startup with an error naming `image_generation.endpoint` or
`image_generation.model`, before any subsystem starts. A disabled section requires
no provider fields.

The API key may be empty for a local provider. The SDK refuses to send credentials
to a plain HTTP endpoint: an authenticated request requires HTTPS. A plain HTTP base
URL therefore works only with an empty API key. Do not enable the SDK's unsafe
plain-HTTP option.

## Registration and exposure

The tool is registered only when `image_generation.enabled` is true. Registration
is controlled by configuration, not by runtime health probing.

The exposure boundary is:

- available to the main conversation and to delegate-task fork mode;
- excluded from orchestrator sessions, isolated delegate-task leaf schemas, cron,
  wiki compiler, wiki query, wiki deferred scope, Aletheia agents, and reply or
  compaction summarization helpers.

Fork-mode execution is intentional and bounded only by the per-chat gate, so a
fork can spend provider credits. Isolated leaves have no schema entry and no
execution guard; a hallucinated direct call can still start one billed generation.

## Schema

The schema is built once at construction from the configured model; changing the
model requires a restart.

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

A valid call acquires the chat's gate, starts a generation on a fresh detached
30-minute context, and returns acceptance text immediately. The tool-call loop never
waits for the provider.

- At most one generation runs per chat. A second same-chat request fails fast with
  a "generation already in progress" error and recovery guidance.
- Different chats are independent; total concurrent spend across chats is not
  capped. Provider-side quotas can bound overall spend.
- The gate is released on every exit path, including provider, save, and enqueue
  failures, and its map entry is deleted so idle chats leave no state behind.
- Caller cancellation after acceptance does not cancel the background generation.

## Delivery

The adapter performs exactly one provider request per invocation with zero retries
and a 30-minute deadline. The adapter-owned HTTP client has no response-header
timeout, avoiding the SDK default's shorter header wait.

Images are validated again after decoding: each payload must be non-empty, at most
32 MiB decoded, and carry a PNG, JPEG, or WebP signature. The extension is chosen
from the content signature, never from provider metadata. Each file is created with
exclusive OS creation under a chat-scoped name
(`img_<chatID>_<unix-nanoseconds>_<index>.<ext>`), so two chats finishing in the same
millisecond cannot overwrite each other. Existing files are never overwritten.

When at least one file is saved:

1. One output carriage carrying every saved path is enqueued.
2. The success history note is enqueued with mention-type behavior, after the
   output carriage. The note states the delivered count.

The mention-type success note may dispatch a reply turn; this is existing,
intentionally retained behavior. Partial save failures or rejected payloads still
count as success when at least one image remains: the success note reports the
delivered count, failures are logged, and no second notice is written. A response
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

- The per-image decoded cap is 32 MiB. The SDK may buffer the raw response body
  before decoding, so the cap is not a complete memory bound.
- The count bound (1 through 4) bounds decoded payloads in one invocation.
- Per-chat gating does not bound concurrent requests across chats.
- The background context is detached. During process shutdown, cancellation and
  completion are not guaranteed; delivery may be lost and no failure notice is
  guaranteed to be written. Normal exits still release the gate.

## Provider compatibility and manual acceptance check

The adapter always sends the configured `prompt_extend` extra field (default
`false`) because the provider's own default is the opposite. A strict non-Qwen
endpoint may reject this unknown field; the resulting provider error is classified
as `rejected` and surfaced actionably. When `prompt_extend` is true, the provider
may also enable its own thinking behavior; the tool does not send a thinking field.

`negative_prompt` is sent only when non-empty and the configured model supports it.

The test suite freezes SDK serialization against a local fake provider, but it
cannot prove that the real provider accepts the extra fields. Before enabling the
feature in production, send one real request to the configured endpoint and model
and verify that:

1. the provider accepts the `prompt_extend` and `negative_prompt` extra fields;
2. the provider returns `b64_json` image payloads and an `x-request-id` header when
   available.

## Operations and recovery

There is no health check, liveness probe, circuit breaker, or automatic retry.
Configuration validation at startup is the only readiness check.

Generated files remain in the flat images directory. Images saved before a queue
capacity failure, a partial save failure, a notice failure, a rollback, or process
shutdown stay on disk; they are not deleted automatically. Recover them manually
from the logged paths, then remove any orphaned files. Disabling
`image_generation.enabled` and restarting removes the tool without a database
migration; existing image files remain until deleted manually.