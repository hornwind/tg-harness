# graphtools-e2e runbook

## What this is

`tests/graphtools-e2e/` is a standalone verification command (`package main`),
not a test suite. It drives all nine graphtools tools through their real `Call`
entry point against a fresh Memgraph container and the real model, embedder, and
reranker, then writes a committed evidence record for the run.

`go test ./...` runs this package's offline glue unit tests and never executes
the command's `main`.

This is a deliberate deviation from every other live-verification target in the
`Makefile`, all of which are `go test`-based. The verification needs ordered
scenarios, process-global registries, and a per-run evidence directory, so it is
a command rather than a test binary.

## Prerequisites

- The deployed `bin/config-agent.yaml`. It is gitignored and secret-bearing. The
  command opens it read-only and never writes it; the override set is applied in
  memory only. Point `--config-path` (or `GRAPHTEST_CONFIG`) at it.
- `docker` with the `compose` plugin. The Makefile target owns the container
  lifecycle.
- A reachable embedder endpoint and, when `graph_memory.reranker_name` is set, a
  reachable reranker endpoint, both as configured in the deployed file.
- Loopback port `7687` free. A deployed Memgraph already listening there makes
  `docker compose up` fail loudly and the run never begins.
- The Go toolchain the repository declares (`go.mod`).

## Commands

Run from the repository root.

### The Makefile target (recommended)

    make graphtools-e2e

The target owns the whole lifecycle, in this order:

1. `docker compose ... --profile memgraph down -v` (pre-clean, every invocation)
2. `docker compose ... --profile memgraph up -d`
3. wait until the container answers a trivial `RETURN 1` query through
   `mgconsole` (bounded, each probe under `timeout`)
4. `go run ./tests/graphtools-e2e/` with the pinned image digest exported
5. `docker compose ... --profile memgraph down -v` (teardown, always)
6. `exit` with the command's captured exit status

The pre-clean is load-bearing: a leftover container from a crashed run is
destroyed before the new one starts, so the run never reuses stale data. The
captured status is load-bearing too: a failing run still tears the container
down and still exits nonzero. A failing teardown does not mask the command's
status, and the next invocation's pre-clean recovers.

The readiness wait is load-bearing as well. Memgraph binds port 7687 within
milliseconds of start but resets Bolt connections for roughly half a second
afterwards, so a warm build cache starts the command inside that window and it
aborts as `preflight-abort`. A failed compose step aborts the run before any
command starts, and the true exit status is preserved on every path.

The target is deliberately not part of any build or test target. It starts
containers and spends real model cost, so nothing runs it implicitly.

### Bare `go run` with a manual container lifecycle

For operators who want the command without the Makefile:

    docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph down -v
    docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph up -d
    GRAPHMEMORY_MEMGRAPH_DIGEST=<digest from the Makefile> go run ./tests/graphtools-e2e/
    docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph down -v

Use `go run`. Never build the command to a binary at the repository root.

`GRAPHMEMORY_MEMGRAPH_DIGEST` is optional. When it is unset, `provenance.json`
records `not captured: invoke via make graphtools-e2e` for the container image
digest. Copy the pinned value from the `GRAPHMEMORY_MEMGRAPH_DIGEST` variable in
the `Makefile`, which is sourced from
`features/graphmemory-db-backends/evidence/pins.md`.

For discoverability: `go run ./tests/graphtools-e2e/ --help` prints the option
list and exits zero.

### Options

Seven knobs. Precedence is: an explicitly passed flag, then a non-empty
environment variable, then the default. An environment variable set to an empty
string counts as unset.

| Flag | Environment variable | Type | Default |
|---|---|---|---|
| `--config-path` | `GRAPHTEST_CONFIG` | string | `bin/config-agent.yaml` |
| `--evidence-dir` | `GRAPHTEST_EVIDENCE_DIR` | string | `features/graphtools-testsuite/evidence` |
| `--strict-relevance` | `GRAPHTEST_STRICT_RELEVANCE` | boolean | `false` |
| `--scenarios` | `GRAPHTEST_SCENARIOS` | comma-separated list of scenario names | empty (run all) |
| `--inject-failure` | `GRAPHTEST_INJECT_FAILURE` | one fixture query ID | empty (inject nothing) |
| `--chat` | `GRAPHTEST_CHAT` | `primary` or `secondary` | `primary` |
| `--bolt-uri` | `GRAPHTEST_BOLT_URI` | string | `bolt://127.0.0.1:7687` |

Notes on individual knobs:

- `--config-path` is not `--config`. The production configuration loader already
  owns the name `--config`.
- `--strict-relevance` is a boolean flag: pass `--strict-relevance` or
  `--strict-relevance=true`.
- `--scenarios` filters the ordered roster. A filter that matches no name aborts
  nonzero before any setup, naming the available scenario names, so a mistyped
  filter can never produce a vacuous green run.
- `--inject-failure` takes exactly one fixture query ID with no whitespace. It
  forces that query's search to fail so the relevance path can be demonstrated.
- `--chat` selects which fixture chat the run drives.
- `--bolt-uri` points the verification connection at a specific target.
  `preflight` refuses a target that is not empty.

### Passing options through the Makefile target

`GRAPHTOOLS_E2E_ARGS` is appended to the `go run` line, and `GRAPHTEST_*`
variables are inherited by `make` and reach the command unchanged.

    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--strict-relevance"
    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--evidence-dir /tmp/graphtools-runs"
    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--config-path /path/to/config-agent.yaml"
    GRAPHTEST_STRICT_RELEVANCE=true make graphtools-e2e
    GRAPHTEST_CONFIG=/path/to/config-agent.yaml make graphtools-e2e

`GRAPHTOOLS_E2E_ARGS` is expanded unquoted, so several space-separated flags
split naturally. For values that need complex quoting, use the `GRAPHTEST_*`
environment route instead. A flag in `GRAPHTOOLS_E2E_ARGS` beats the matching
environment variable.

## Artifact layout

Every run writes one directory under the evidence root, named by the UTC start
time with the layout `20060102T150405Z`:

    features/graphtools-testsuite/evidence/<UTC timestamp>/
    ├── record.md                        canonical human-readable record
    ├── stdout.txt                       verbatim captured stdout
    ├── results.json                     machine-readable summary
    ├── provenance.json                  commit, config fingerprint, image digest
    ├── envelopes/<seq>-<tool>.json      one file per recorded tool Call
    ├── traffic/chat.jsonl               model traffic
    ├── traffic/reranker.jsonl           reranker traffic
    ├── pools/<query-id>-nodes.json      retained node pool per query
    ├── pools/<query-id>-facts.json      retained fact pool per query
    └── scores.jsonl                     captured pre-fusion channel scores

The subdirectories are created even when they stay empty. An unresolved
reranker leaves an empty `traffic/reranker.jsonl`, never a missing file.

`record.md` carries this fixed heading sequence, so the record is greppable:

1. `# Evidence: graphtools-e2e — memgraph — <run-id>`, then `Date (ISO 8601)` and `Environment`
2. `## Command`
3. `## Exit status and skips`
4. `## Provenance`
5. `## Verdict table`
6. `## Extraction gate`
7. `## Recall and compliance`
8. `## Floor sweep`
9. `## Framing comparison`
10. `## Raw output`
11. `## Per-query pools`
12. `## Score observations`
13. `## Findings`
14. `## Failed paths`
15. `## Sanitization`
16. `## Artifact inventory`

`## Extraction gate` and `## Per-query pools` are always present, even when no
episode or query is missing, so an empty report is never silent. They are
reported separately and are never folded into the aggregate
`not_applicable` count.

`results.json` carries `run_dir`, `outcome`, `exit_code`, `abort`, `summary`
(`total`, `contract_failed`, `relevance_flagged`, `not_applicable`),
`observations`, `extraction_gate`, `query_empty_classes`,
`recall_compliance`, `floor_sweep`, `framing_comparison`, and `note`. A
dated-corpus run also carries `temporal_measurements`.

Sanitization guarantee: every written artifact, plus the complete `stdout.txt`
record, is scanned against the deployed secrets captured before the override set
is applied. A hit removes the offending artifact from the tracked tree (a copy
is quarantined outside the repository), records the needle class label only, and
turns the run into `outcome=security-failure` with exit 1. No needle value is
ever written to an artifact. The one limit the scan cannot remove is text
already echoed to the terminal before a late hit, which is why a late stdout hit
forces exit 1 and prints `FAIL security-scan` on stderr.

A run that aborts a preflight still writes a record: the run directory is
created before `preflight`. A run that aborts on a missing configuration file
writes no evidence directory, because that check happens first.

## Verdict tiers and RESULT triage labels

Two tiers, with different exit semantics.

- **Contract tier.** A failure is a `FAIL` and always affects the exit code. It
  means the tool surface, the envelope contract, the database state, or an
  invariant broke.
- **Relevance tier.** A failed expectation is `FLAG`, never `FAIL`. It is
  recorded and counted in `relevance_flagged` and affects the exit code only
  under `--strict-relevance`. A relevance finding describes retrieval quality,
  not a contract regression.

Per-scenario stdout prefixes are `PASS`, `FAIL`, `FLAG`, `SKIP`, and `OBS`.
`SKIP` is a `not-applicable` verdict and never gates the exit, even under
strict.

The final line is always

    RESULT outcome=<label> failed=<n> total=<n> contract_failed=<n> relevance_flagged=<n> not_applicable=<n>

`failed=` counts exit-affecting failures: `contract_failed`, plus
`relevance_flagged` only under strict.

Six outcome labels, highest precedence first, and how to triage each:

| Label | Triage |
|---|---|
| `security-failure` | A deployed secret matched content in an artifact or in stdout. The offending artifact was removed. Rotate anything possibly exposed before committing evidence. |
| `preflight-abort` | An environment or dependency gate failed: configuration, database reachability or emptiness, embedder, reranker, or tier configuration. Fix the environment; the tool surface was never exercised. |
| `ingestion-insufficient` | The extraction gate breaker fired: too many episodes produced no nodes and no facts. The retrieval round could not be measured. Fix the corpus or the ingestion configuration, not the tools. |
| `contract-failure` | A tool, envelope, database, or invariant check failed. This is the tool-regression signal. |
| `relevance-failure` | Relevance verdicts were flagged and `--strict-relevance` was set. Triage as retrieval quality, distinct from a tool regression. |
| `passed` | No exit-affecting verdict. Exit 0 is not acceptance; see the English acceptance gate. |

Exit code 0 only for `passed`. Every other label exits 1.

`ingestion-insufficient` outranks `contract-failure` so a breaker abort keeps its
distinct label. On the same line, `contract_failed=` disambiguates whether
contract checks also failed.

## Rerun rule

Any later change of a relevant pin, a relevant profile, or a relevant semantic
decision reruns the affected evidence. Recorded evidence is only as current as
the inputs it names. This rule is carried forward from the canonical evidence
policy in `features/graphmemory-db-backends/evidence/README.md`.

## Expected wall time

Budget roughly 75 minutes for a worst-case run:

- Up to 65 minutes for the ingestion round. All six episodes use one chat
  identifier, and the scheduler admits at most one in-flight job per chat, so
  the six episodes run strictly sequentially. The worst case per episode is the
  five-minute job timeout times two attempts, which is ten minutes.
- About 4 minutes for the 32 search calls: 16 queries through both search tools.
- A few minutes for the mutation scenarios.

A typical run is far shorter, because the worst case requires every episode to
exhaust both attempts at the full ceiling. Lowering the attempt count or the job
ceiling shrinks the bound proportionally. Do not abandon a run that looks slow
while it is still inside this budget.

## Artifact size

Measured by the first live run (20261113T003011Z): 1372001 bytes, reported as
2.2M by `du -sh` because about 260 small files each occupy a whole allocation
block. The envelopes are the largest component (686491 bytes), followed by the
traffic logs (367200 bytes); the traffic logs are plain text and compressible by
git. Later runs compare against this baseline.

The size of a run directory is measured by the first live run and recorded at
the marker above. No number is stated until it is measured.

## Stable-versus-volatile stdout split

Committed stdout is meant to be diffable across runs.

- **Stable:** scenario names, their order, the verdict keys (`PASS`, `FAIL`,
  `FLAG`, `SKIP`, `OBS`), and the `RESULT` line format.
- **Volatile:** durations, episode UUIDs, counts, cluster labels, and margins.
  These appear only on `OBS` lines, whose values are single tokens in
  lexicographic key order.

So a diff of committed stdout is read through this split: a changed stable key is
a behaviour change, and a changed `OBS` value is a measurement.

Library logging goes to stderr and is not silenced.

The verbatim stdout record also captures the production configuration loader's
own stdout output, because the command tees stdout through an `os.Pipe`. The
command stats the configuration path itself before loading, because the loader
swallows file-not-found and would otherwise fall back to defaults silently.

## Stale-container recovery

If a run aborted before its teardown wipe, the next `preflight` fails on the
emptiness predicate: the target must report zero nodes of any label and none of
the four graph-memory text indexes (`ent_ft`, `epi_ft`, `com_ft`, `fact_ft`).
That refusal is intentional. It is not a tool regression.

Recovery is exactly what the Makefile target does on every invocation: destroy
the throwaway container and its anonymous volume, then start fresh.

    docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph down -v
    docker compose -f features/graphmemory-db-backends/servers/compose.yaml --profile memgraph up -d

Never wipe a deployed base to satisfy the predicate. Zero nodes with surviving
text indexes is the signature of an emptied deployed base, whose schema survives
a data drop, and preflight refuses it with that diagnosis.

## Sequential-scenario constraint

One container, one process, sequential scenarios. Process-global registries make
parallel scenarios unsafe. Do not run two copies of the command against the same
container, and do not add parallelism to the scenario table.

## Mandatory offline gates

These run without a container, credentials, or a model, and they are the
coverage for this package: the whole `tests/` tree is lint-excluded, so the
compiler and the vet pass are the static gates.

    gofmt -l tests/graphtools-e2e/
    go build ./...
    go vet ./...
    go test -race -count=1 ./tests/graphtools-e2e/

`gofmt -l` must print nothing. The other three must exit zero. The test command
runs only the offline glue tests; confirm the expected `PASS` lines are listed,
because a `-run` pattern that matches zero tests exits zero without testing
anything.

## Recording-reranker deviation

The recording reranker client is built by the command with an injected
transport, rather than taken from the reranker registry. The registry's own
client is constructed with no transport seam, so its traffic cannot be captured.

The transport is the only difference. The endpoint base URL, API key, model, and
protocol are copied from the resolved registry entry, and the timeout is copied
too. The injected client still applies that timeout as a per-call deadline, so
recording does not bypass it.

Embedder traffic is not recorded, because the embedder registry has no injection
point either.

## English acceptance gate

The acceptance run measures English extraction on the authored English corpus.
It is opt-in and operator-run: it contacts live models, a live embedder, and a
live Memgraph, none of which the offline suite touches.

### Invocation

    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--corpus english --chat primary --strict-relevance"

`--corpus english` selects the English fixture and its validation profile; the
`GRAPHTEST_CORPUS` environment variable provides the same selection when the flag
is omitted. `--chat primary` is the canary chat; the secondary cross-scope chat
is not part of the acceptance run. `--strict-relevance` makes relevance FLAGs
affect the exit code. The selected corpus is recorded in `provenance.json`
(`corpus_sha256` is the hash of the loaded file) and in the reproduction command
(`--corpus <selection>` is always appended).

Run both recipe variants and keep both records:

1. RRF default (no reranker configured).
2. Cross-encoder variant (`graph_memory.reranker_name` set), same corpus and
   flags.

### Bars and stop rules

Two measurements are rendered in the record's `## Recall and compliance`
section and in `results.json` under `recall_compliance`.

- **Recall** is a count-ratio. Per episode, stored facts over the
  corpus-declared `expected_statements`; the aggregate is
  `sum(stored facts) / sum(expected)` (micro-average). The bar is aggregate
  recall **≥ 0.85**. A truncated `get_episode_entities` read invalidates that
  episode's numerator: the row is rejected and excluded from both sums, and the
  report states `covered N of M episodes (K truncated)`. Ratios above 1 are
  surfaced as over-extraction, never capped.
- **Compliance** is a gate-side Unicode-range heuristic, not a production
  language detector. The item population is every extracted entity name, edge
  fact text, summary, and attribute value. An item is non-English when it
  contains any non-Latin-script character other than Common/Inherited scripts
  (digits, punctuation, symbols, combining marks) after removing verbatim,
  case-sensitive occurrences of the episode's declared `proper_names`. The bar
  is the **pooled** ratio of English items to total items across evaluated
  episodes, **≥ 0.95**. A declared proper name absent from that episode's items
  is a per-episode hard-fail, independent of the pooled ratio; a zero-item
  episode is excluded from the pooled sums but its declared anchors still
  hard-fail its row.

`RESULT outcome=passed` / exit 0 reflects scenario contracts and the relevance
policy, not acceptance; acceptance additionally requires recall PASS, compliance
PASS, a framing comparison that is not BELOW-TARGET, and the recorded spot-check
verdict.

Stop rules are rendered as outcomes; the harness never auto-passes or auto-acts.

- Recall below bar: `acceptance withheld`; investigate name-only embeddings
  (B3) as a hypothesis; the further extraction lever (the combined-extraction
  experiment or prompt tuning) returns to the user with this evidence.
- Compliance below bar or any missing declared name: investigate instruction
  placement/wording (A9).
- An original-corpus run declares no expected statements, so both bars render
  `NOT-EVALUABLE` rather than a verdict. The bars are evaluated on the English
  fixture only.

### Manual spot-check

The recall ratio is a quantity proxy: wrong statements can inflate it. After the
run, use the record's `### Manual spot-check` section: it lists the sampled
episode UUIDs and a verdict field. Read the sampled episodes' extracted facts
and confirm the RIGHT statements survive, then fill in the verdict by hand and
keep it with the gate record. The verdict field is empty in an automated run by
design.

### Gate configuration expectations

Prepare the deployed configuration before the run. The file is user-operated and
contains secrets, so this runbook names its path and keys only, never its
contents.

- Cosine floors use the normalized scale; omit them to inherit the builtin 0.6,
  or set them explicitly. BM25 floors default to 0. The reranker floor is 0
  unless fixture evidence says otherwise.
- Extraction temperature is 0 for a repeatable measurement.
- Native structured output is enabled per model with
  `models[].json_schema_response_format: true` on the extraction backend. When it
  is false or omitted, the byte-stable schema-as-prompt fallback is used. The
  capability is per model, so it can be flipped later without a code change.
- The deployed gate config is `bin/config-agent.yaml` (the harness's
  `defaultConfigPath`); its capability keys are present but commented. Enable
  the key on the extraction model entry before the gate run.

The harness records each model's framing mode (`native-json-schema` or
`schema-as-prompt`) in the per-model provenance rows; the framing comparison
reuses the provenance's default-tier row to join measured recall to the framing
that produced it. This is the D3-first evidence for whether the native framing
closes the recall gap.

### Combined-extraction run (C3)

The combined-extraction experiment runs from a dedicated runtime config copy,
`/tmp/graphtools-gate/config-c3-deepseek.yaml`, derived from the deployed
`bin/config-agent.yaml` (path only — the deployed file and the copy are
secret-bearing and never committed or reproduced). The copy activates
`single_episode_extraction: combined_english`, restores the commented-out
`ds-flash-graph` model entry with its deployed settings (`temperature: 0`,
`thinking_mode: "medium"`) plus an explicit `json_schema_response_format: false`,
binds both `graph_memory.llm_backends` tiers to that entry, pins
`language_instruction` to the built-in English instruction, and raises
`search.node_cap` to 50. The invocation is the standard target with the copy
supplied:

    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--config-path /tmp/graphtools-gate/config-c3-deepseek.yaml --evidence-dir /tmp/graphtools-gate/evidence-c3-deepseek --corpus english --chat primary --strict-relevance"

Experimental; validated only for English-source episodes via the dedicated gate. Do not enable for mixed-language bot traffic — custom instructions win on conflict and would force non-English episodes to English.

English-only scope: the harness preflight rejects `combined_english` for any
corpus selection other than `english` before any database contact, and the core
carries no language field, so that guard plus this documentation are the
boundary. Production activation on mixed-language bot traffic is out of scope.

Caps: `node_cap` is 50, comfortably above the profile bound of 9 expected
entities per episode (the default 10 can clip combined-mode reads). `facts_cap`
keeps the default 20: episodes declare at most 5 expected statements and the
profile bound is 19, so 20 cannot clip an honest extraction; 20 × 3 = 60 stays
far under the int32 candidate limit, and the default `result_budget_bytes` of
16384 covers the envelope floor at that product (the recorded baseline loaded
and ran at exactly these values). Any future `facts_cap` raise must recheck
both coupled rules: `facts_cap × overfetch_factor` must stay within the int32
bound, and `result_budget_bytes` must be at least the envelope floor computed
at the new product, or the loader rejects the file. Corpus-validation bounds
are keyed to the default caps and are unaffected by this runtime raise.

Framing: the C3 run deliberately uses the schema-as-prompt fallback
(`json_schema_response_format: false` explicit on the tier-bound entry) on every
stage including the combined call. This complements the native-framing guidance
in "Gate configuration expectations" above, which describes the capability
lever used by the prior gate, not this run's setting.

Acceptance checklist: a truncated episode read (`TruncatedRows > 0`) invalidates
that episode's recall numerator and the acceptance result. The report renders
truncation but does not fail on it, so this item is load-bearing operator
discipline this round, not a harness assertion.

### Floor sweep

Floor calibration is a separate, operator-run sequence of 4-5 gate runs. Each
value is one config copy passed with `--config-path` in which only the cosine
floor lines change; the make target wipes and re-ingests the corpus per run. The
BM25 floor stays 0, the reranker floor stays 0, and the RRF recipe stays the
default. The copies are runtime counterfactuals and are never committed.

Every copy sets BOTH cosine floors explicitly (`node_min_cosine_score` and
`facts_min_cosine_score`), including a 0.6 copy to represent the default; a run
with omitted floors does not participate in the sweep (it records no floor and
is ignored as a sibling). The aggregate comparison and the recall-first chosen
policy are rendered in the record's `## Floor sweep` section and in
`results.json` under `floor_sweep`.

### Wipe and re-ingest

The gate starts from an empty graph and expects English-only storage.

- **Harness base:** the `make graphtools-e2e` target already pre-cleans and tears
  down Memgraph with `docker compose ... down -v`; no manual step is needed.
- **Bot base:** clear the deployed graph directly on Memgraph with `mgconsole`
  (`MATCH (n) DETACH DELETE n;`), then re-ingest the episodes under the English
  extraction configuration. No migration code ships.

Safety premise and authority: this is safe because no production graph data
exists (user-confirmed); it was user-authorized on 2026-11-13. The earlier
"existing group purge" phrasing was imprecise: `DeleteGroup` is an uncalled
storage API, not an operator command. No production code, no `DeleteGroup` CLI,
and no migration code were added.

### Reading the two emptiness reports

`## Extraction gate` classifies an episode as `EXTRACTION-MISSING` when the
episode has zero associated nodes AND zero associated facts. `## Per-query
pools` classifies each query's pool separately and is pool-aware: a pool with
stored content that returns no rows is `RETRIEVAL-EMPTY`, while a pool with no
stored content is `EXTRACTION-MISSING`; the chain-wear exemption applies there.
The two sections measure different layers (storage content versus retrieval
outcome) and are never folded into one another or into the aggregate
`not_applicable` count.

## Temporal live gate

The temporal live gate is the operational smoke for the temporal filter
arguments. It runs the same command and the same container lifecycle as the
other gates, selects the dated corpus, and records three measurements. It makes
no set-completeness claims: the tier that compares admitted sets against a
reference predicate is the deterministic lane, which runs without a model.

### Precondition and fixed configuration

The gate is sequenced after the english-retrieval recipe and floor-policy
selection. Those changes must land before the gate runs, and the recipe and
floor configuration must be held fixed across compared runs; otherwise a
retrieval change and a filter change are confounded.

The gate records the precondition status and the configuration fingerprint in
its evidence. The fingerprint is the SHA-256 of the loaded configuration file's
bytes, recorded in `provenance.json` as the configuration fingerprint; the file
itself is opened read-only and never reproduced.

Authorized-run handling: on 2026-11-15 the specification owner directed that the
gate may run against a throwaway Memgraph container with the existing
configuration. When the english-retrieval selection has not landed, the run
records the precondition as `unmet — run authorized by spec owner` and never
claims the precondition landed.

### Runtime configuration copy

The deployed file carries `graph_memory.enabled: false`, which is its production
posture. The harness does not override that key, so a direct run aborts as
`preflight-abort` before any tool is exercised. The gate therefore loads a
runtime copy, the same pattern the C3 runbook entry uses: copy the deployed file
to `/tmp`, flip only `graph_memory.enabled` to true, and pass the copy with
`--config-path`.

The deployed file is never modified, and the copy is never committed. It
contains the same secrets as the deployed file, so treat it as secret-bearing
and keep it outside the repository.

The run records the deployed fingerprint, the loaded (copy) fingerprint, the
differing line numbers, and the one-field change, plus the fixed-configuration
guarantee: every search floor, model, embedder, reranker, endpoint, cap, and
budget is identical between the two files. The floors held fixed for this gate
are node and fact minimum normalized cosine 0.6, BM25 1.0, and reranker minimum
score 0.001. Verify the copy before the run with a line-number-only diff; it
must report exactly one line. Never print either file's content.

    diff --unchanged-line-format= --old-line-format=$'- %dn\n' --new-line-format=$'+ %dn\n' bin/config-agent.yaml /tmp/graphtools-gate/config-temporal.yaml

### Commands

    install -D -m 600 bin/config-agent.yaml /tmp/graphtools-gate/config-temporal.yaml
    # flip only graph_memory.enabled to true inside the graph_memory block, then:
    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--corpus temporal --config-path /tmp/graphtools-gate/config-temporal.yaml --evidence-dir features/graphmemory-temporal-filters/live-gate-evidence/temporal-mgconsole"

The Makefile target owns the lifecycle exactly as described under Commands above
(wiping pre-clean, start, readiness probe, `go run`, teardown wipe). The
container is down after the run by design.

### Options

`--corpus temporal` selects `tests/graphtools-e2e/testdata/corpus-temporal.yaml`
and its validation profile; the `GRAPHTEST_CORPUS` environment variable provides
the same selection when the flag is omitted. All other options are the shared
ones: `--config-path`, `--bolt-uri`, `--chat`, and `--evidence-dir` behave as
documented. The gate is Memgraph-only by the command's provider gate; no option
changes that.

The dated corpus holds three episodes with explicit reference times (two in the
past and one far in the future), eight search queries covering every temporal
parameter family, and three listing windows.

### Artifact layout

The run writes the same artifact set into the selected evidence root. A dated
corpus run additionally records the measurements in two places:

- `results.json` under `temporal_measurements` (machine-readable), including
  the precondition status, both configuration fingerprints, the differing line
  numbers, and any preserved earlier attempt
- `record.md` under `## Temporal measurements`, rendered between
  `## Score observations` and `## Findings` (human-readable)

The per-channel capture the lexical proxy is derived from is already in
`scores.jsonl`. A run of another corpus carries no `temporal_measurements` key
and renders no temporal section, so its record is unchanged.

### Assertion scope

The gate asserts operational properties only:

- all three tools accept the temporal arguments end to end;
- explicit-filter searches return results consistent with the seeded dated facts
  among the returned window;
- the listing windows are accepted, and every returned episode stays inside the
  requested bounds in newest-first order.

It deliberately does NOT assert completeness or a superset relation, and it does
NOT assert that a filtered search returns every matching fact. A search result
is a ranked sample; an empty or partial result means no fact matched within the
returned ranked window, never that no matching fact exists. Unconditional
visibility of history is not asserted here either: the reference-predicate lane
owns set-level properties.

### Measurements

Three measurements are recorded. They are counts, ratios, and identities only:
no prompt or fact content is recorded, and every artifact rides the credential
scan.

1. Lexical match volume, labeled in every artifact as `provider-window lexical
   count (proxy)`. The raw pre-join lexical match count is engine-internal and
   is not exposed to the harness, so it is not measured. The recorded count is
   the provider's post-limit candidate window size for the lexical channel, per
   temporal search call. The recorded limitation states both facts; the count is
   never relabeled as raw volume, and overflow and selectivity are read against
   window counts with that limit stated.
2. Overflow behavior: whether the Memgraph lexical-window overflow error
   surfaced during a temporal search call, with one row per occurrence naming
   the query, tool, and stage. The overflow remains possible regardless of
   filter selectivity and is recorded, never masked or worked around with a
   filter.
3. Extraction coverage: dated edges over total edges for the dated corpus. An
   edge is dated when the stored `valid_at` read back as non-null. The counts
   come from the extraction-gate `get_episode_entities` captures, deduplicated
   by edge UUID and taken before the mutation phase. The record shows the ratio
   and the raw counts, or states NOT-EVALUATED when no edge was read.

### Verdict tiers and triage

The gate uses the same verdict tiers and the same six outcome labels described
above. Operational failures are contract-tier; a relevance FLAG on the dated
corpus describes retrieval quality, not a filter defect.

| Symptom | Triage |
|---|---|
| `contract-failure` naming a temporal argument | The tool boundary rejected a fixture-authored instant or an interaction rule. Check the corpus row against the accepted grammar and the interaction contract; a fixture error is not a tool regression. |
| `contract-failure` from a listing window | A returned episode fell outside the requested window, or the ordering broke. Inspect the window observation rows and the shaper's window resolution. |
| Overflow occurrence recorded | Expected when the native match set exceeds the bounded lexical window. Record it; do not narrow the query with a date filter to hide it. |
| Empty or partial filtered result | Not a failure. The result is a ranked sample; report it as a measurement, never as proof of absence. |
| `preflight-abort` | Environment: configuration, container, embedder, or reranker. Fix the environment; no tool or filter behavior was exercised. |
| `security-failure` | A deployed secret matched an artifact. Rotate anything possibly exposed before committing evidence. |

### Rerun rule

A later change to a relevant pin, the corpus, the recipe or floor
configuration, or a semantic decision reruns the gate. The evidence records the
corpus hash and the configuration fingerprint it was measured on; keep both
fixed across any comparison.

A blocked or failed attempt is not deleted: each run directory is preserved, and
a later run lists every earlier run directory in the same evidence root with the
outcome it recorded, under its temporal measurements. The first temporal gate
produced three records so far: attempt 1 aborted at preflight because the
deployed configuration disables graphmemory; attempt 2 was the authorized
runtime-copy run and ended in a contract failure because the future-referenced
episode is invisible to the default listing window while the listing and limits
scenarios expected it; attempt 3 follows the listing-contract adaptation below.

### Listing contracts across harness revisions

The temporal corpus declares a covering bound for the reference-time window. The
listing contracts assert two different things: the default `get_episodes` window
is asserted as the visible population only, where a future-referenced episode is
legitimately absent, while the covering bound is passed explicitly to verify
that every submitted episode and its body are retrievable. The limits scenario
forwards the same bound, so a present future-referenced episode stays visible and
its window assertions execute. A record written before this adaptation reflects
the earlier default-window-only contracts.

## Scenario roster

<!-- The independent committed literal the roster pin parses. Authored by hand
     from the integrated scenario table; NEVER generated from the printing
     slice. One row per scenario, in table order, including roster-pin itself. -->

| # | Scenario | Purpose |
|---|----------|---------|
| 1 | contract-scope-guard | scope guard matrix (009) |
| 2 | contract-arg-validation | malformed/oversized argument rejection (009) |
| 3 | contract-schema-presence | OpenAI schema presence (009) |
| 4 | contract-no-model-call | zero chat traffic observable (009) |
| 5 | ingest-submit | six-episode acceptance (010) |
| 6 | ingest-drain | enumeration drain to terminal (010) |
| 7 | ingest-extraction-gate | per-episode gate + breaker (010) |
| 8 | ingest-episodes-listing | get_episodes newest-first (010) |
| 9 | ingest-db-verify | group-scoped DB verification (011) |
| 10 | ingest-cross-scope | second chat sees nothing (011) |
| 11 | search-retrieval | 16-query round, both tools (013) |
| 12 | search-non-emptiness | per-tool + union invariants (013) |
| 13 | search-query-divergence | differing-cluster pair differs (013) |
| 14 | mutate-triplet | triplet add + retained-UUID stability (016) |
| 15 | mutate-edge-delete | edge delete idempotency + cross-scope (016) |
| 16 | mutate-node-delete | node refusals + permitted delete (016) |
| 17 | mutate-episode-delete | refresh states + provenance removal (016) |
| 18 | mutate-episode-limits | listing limit contract (016) |
| 19 | mutate-post-delete-search | deleted-UUID absence (016) |
| 20 | roster-pin | independent roster comparison (019) |

The `roster-pin` scenario reads this table at runtime and compares it, name by
name and in order, against the full scenario table that drives printing. A
missing, extra, or reordered name is a contract failure.

On a filtered run (`--scenarios`) the pin performs no comparison at all: it
records not-applicable, because the pin applies to unfiltered runs only. When it
does compare, the observed side is always the full table, never the selected
subset.

The same literal-versus-table comparison also runs offline in
`TestParseRunbookRoster` on every `go test`, so roster drift fails without a live
run.

Adding, renaming, or removing a scenario therefore requires updating this table
in the same change. That is the point of the pin: a roster that silently drifts
away from the runbook cannot ship green.

## Liveness demonstrations

<!-- Copy-pasteable from the repository root. Filter names are the final committed
     roster names above. The injection EXAMPLE is q01, a non-exempt topical query.
     Eligible targets are topical q01..q12 EXCEPT q05/q11 when the chain-wear anchor
     is absent (their active exemption skips them, so injecting yields no Flagged
     row - a vacuous demo). c1/c2 (NONE off-topic) and p1/p2 (probes) are unsuitable.
     Each command states its expected RESULT and cost. -->

The checks are proven non-vacuous by making the command go red on demand. Each
demonstration below states its expected RESULT line and its cost.

### Relevance tier, default exit

Expect exit 0, `RESULT outcome=passed`, one injected relevance failure recorded
and `relevance_flagged` incremented. The filter includes the ingestion chain
(submit + drain + gate) so ingestion completes and the extraction gate runs and
does not abort, plus the retrieval round. Cost: a full live ingestion at real
model cost.

    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--scenarios ingest-submit,ingest-drain,ingest-extraction-gate,search-retrieval --inject-failure q01"

### Strict option

Expect exit nonzero, `RESULT outcome=relevance-failure`. Same ingestion cost as
the default-exit demonstration; the injected relevance observation is the only
failure in the run.

    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--scenarios ingest-submit,ingest-drain,ingest-extraction-gate,search-retrieval --inject-failure q01 --strict-relevance"

### Contract tier (secondary chat)

Expect exit 1 with `RESULT outcome=contract-failure`. The three non-emptiness
invariants are the sole exit cause. They are recorded as three contract
failures, and the scenario-level FAIL record the loop adds for the failing
scenario is counted in the same counter, so the RESULT line reports
`contract_failed=4`.

What each selected scenario does under `--chat secondary`:

- `ingest-extraction-gate` records not-applicable through the secondary-chat
  skip guard: nothing was submitted, so there is nothing to gate. It makes no
  model call and costs nothing.
- `search-retrieval` runs the round against a group that was never populated.
  Every envelope is empty by the group-scoping contract, so the round itself
  passes; it records non-gating relevance FLAGs, because an empty pool cannot
  satisfy a top-rank or cross-language rescue expectation.
- `search-non-emptiness` supplies the three contract failures: the nodes, facts,
  and union invariants.
- `search-query-divergence` records not-applicable: with every row-UUID set
  empty there is no qualifying differing-cluster pair (empty-vs-empty pairs are
  excluded), so the round carries no divergence evidence.

Cost: bounded to the retrieval round's embedder and reranker calls; search makes
no model call and ingestion is skipped.

    make graphtools-e2e GRAPHTOOLS_E2E_ARGS="--scenarios ingest-extraction-gate,search-retrieval,search-non-emptiness,search-query-divergence --chat secondary"

### Extraction-breaker deferral

If the extraction breaker fires on the re-authored corpus (more than two of the
six episodes extraction-missing), the relevance and strict demonstrations are
deferred until ingestion succeeds: revise the corpus and repeat the run. The
contract demonstration is unaffected because it skips ingestion entirely.
