# pkg/langchaingo

Vendored copy of the `langchaingo` library. Do not edit, restyle, or reformat
the files in this directory.

## Provenance

- **Upstream origin**: `github.com/tmc/langchaingo`
- **Source state copied**: the local fork working tree at commit
  `6351d0d03286ba1f8be78b572d88c9b43ed6b869` PLUS the 10 staged (uncommitted)
  patch files, listed by name:
  - `llms/generatecontent.go`
  - `llms/marshaling.go`
  - `llms/openai/internal/openaiclient/chat.go`
  - `llms/openai/internal/openaiclient/chat_test.go`
  - `llms/openai/openaillm.go`
  - `llms/reasoning.go`
  - `llms/reasoning_test.go`
  - `textsplitter/markdown_splitter.go`
  - `textsplitter/markdown_splitter_test.go`
  - `textsplitter/testdata/example_markdown_header_512.md`
- **Copy date**: 2026-10-15
- **Import-prefix mapping** (applied to every copied file):

  `github.com/tmc/langchaingo/<path>` -> `github.com/hornwind/tg-harness/pkg/langchaingo/<path>`

- **Vendored code**: this tree is vendored upstream code. It is lint-excluded
  and is never restyled (see Decision 5 and FR-10 of the relocation spec).
  The only files here beyond the copied closure are this README and the
  LICENSE.
- **Scope**: 19-package dependency closure of the imports this project uses.
  The upstream tests carried are a self-contained subset (Decision 2);
  unreferenced upstream assets stay behind in the upstream repository.

## Bounded compatibility patch (graphmemory-adaptation)

A deliberate, bounded deviation from the vendored-copy rule (relocation
spec Decision 5), applied for the graphmemory adaptation feature. The
patch is additive: with the new options unset, request and error behavior
is byte-identical to the copied upstream state.

Changed files and their purpose:

- `llms/options.go` — new `CallOptions.RawResponseFormat` field
  (`json.RawMessage`, excluded from marshaling) and the generic
  `llms.WithRawResponseFormat(json.RawMessage)` call option.
- `llms/openai/openaillm_option.go` — per-call
  `openai.WithRawResponseFormat(json.RawMessage) llms.CallOption` (copies
  the bytes on every call), the `validateSingleJSONObject` helper, and
  re-exports of the openaiclient classification surface: `APIStatusError`,
  `TransportError`, `ErrInvalidEmbeddingIndex` (openaiclient is Go-internal
  to this subtree, so consumers match on the aliases).
- `llms/openai/openaillm.go` — `GenerateContent` resolves the response
  format in one precedence block: raw per-call format, then the
  construction-time client format, then JSONMode.
- `llms/openai/internal/openaiclient/chat.go` —
  `ChatRequest.ResponseFormat` widened to `any` so a typed
  `*ResponseFormat` and a verbatim `json.RawMessage` share one field
  (`nil` still omits the key); non-200 responses return `*APIStatusError`.
- `llms/openai/internal/openaiclient/embeddings.go` — non-200 responses
  return `*APIStatusError`; decoded embedding responses are validated
  (every index in range, unique, complete) and reordered into input order
  before returning.
- `llms/openai/internal/openaiclient/openaiclient.go` — `APIStatusError`
  (keeps the historical message text, adds `HTTPStatusCode()`),
  `TransportError` (sanitizeHTTPError now returns it: `Unwrap` preserves
  `errors.Is` on context errors, `Timeout()` marks timeout-class
  failures; message texts unchanged), and the `ErrInvalidEmbeddingIndex`
  sentinel.

Response-format precedence rule: raw per-call format over the
construction-time format over JSONMode. Combining the raw format with
JSONMode on one call is rejected before any HTTP request, as is a raw
payload that is not exactly one complete JSON object. With
`RawResponseFormat` unset, the wire bytes match the pre-patch behavior
exactly.

No structured-schema conversion or caching exists in this patch: raw
payloads are copied and forwarded verbatim, never parsed into the typed
`ResponseFormatJSONSchema` structures.
