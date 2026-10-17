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
