# Session compaction offline integration suite

Deterministic, offline integration tests for the complete adaptive session
compaction lifecycle. The suite drives the real `pkg/lightweight-agent`,
`pkg/agentpool`, `internal/ai/sessionrewrite`, `internal/ai/summaryroute`,
`pkg/sessioncompact`, and `pkg/langchaingo/llms/openai` code paths against
scripted model responses and temporary directories.

Nothing in this suite uses external HTTP or a socket, tokenizers, credentials,
MCP servers, the Telegram bot runtime, or real chat storage. Model traffic runs
through an in-process fake `openaiclient.Doer` supplied with
`openai.WithHTTPClient`, and working model calls use an in-memory `llms.Model`.
Every test writes only below `t.TempDir()` and restores or isolates global test
state.

## Running the suite

The unit test Make targets (`test`, `test-unit`, `test-unit-race`,
`test-unit-coverage`, and `coverage-unit`) only cover `./tests/unit/...`.
`test-benchmark` and `coverage` traverse all packages, including this directory,
but the default test path does not. This suite must be run explicitly:

```sh
go test ./tests/session-compaction/... -count=1
go test -race ./tests/session-compaction/... -count=1
go test ./tests/session-compaction -run '^TestStress_' -count=1 -v
go test ./tests/session-compaction -run '^FuzzSessionCompaction$' -count=1
go test ./tests/session-compaction -run '^$' -fuzz '^FuzzSessionCompaction$' -fuzztime=30s
go test ./tests/context-estimator/... -count=1
go test ./pkg/config ./pkg/ctxbuild ./internal/ai/core -count=1
```

Related package checks:

```sh
go test -race ./pkg/sessioncompact ./pkg/lightweight-agent ./pkg/agentpool \
  ./internal/ai/sessionrewrite ./internal/ai/summaryroute \
  ./internal/ai/tools/orchestrator ./internal/ai/tools/delegatetask \
  ./internal/cron -count=1
go test ./internal/tgrouter -count=1
go test ./internal/ai/tools/delegatetask \
  -run 'TestDelegateTask_ForkLeafCompactionPreservesProtectedPrefix' -count=1
go build ./...
go vet ./tests/session-compaction/... \
  ./pkg/sessioncompact ./pkg/lightweight-agent ./pkg/agentpool \
  ./internal/ai/sessionrewrite ./internal/ai/summaryroute \
  ./internal/ai/tools/orchestrator ./internal/ai/tools/delegatetask \
  ./internal/cron
```

## Fixtures and scripted scenarios

- `harness_test.go` supplies the shared offline harness:
  - `scriptedModel` implements `llms.Model` with a strict script of responses.
    It records deep-cloned requests, generated tool declarations, usage maps,
    and optional per-call callbacks for barriers and dynamic tool arguments.
  - `summaryDoer` implements the OpenAI HTTP `Doer` interface directly. It
    returns scripted wire JSON, status codes, optional usage, and request
    callbacks with no HTTP server or network socket. It records the exact
    cleanup requests sent by the real summary route and OpenAI client.
  - `recordingExecutor` is a fake tool executor that records each tool effect
    exactly once and returns raw `[]byte` tool results when a test needs exact
    preview/result content.
  - `observedLogger` builds an isolated observer logger; tests assert that
    prompts, tool payloads, generated summaries, and canaries never appear in
    log messages or fields.
  - `newPool`, `newApplicationSession`, and `registerOfflineBackend` build real
    pools, `sessionrewrite.ApplicationSession` instances, and registered
    OpenAI-backed `core.Backend` values using temp archive directories.
- Fixture histories and context limits are sized so cold-start density and
  proportional working usage trigger the intended planner paths. Offload
  previews are sized near the input limit, so adding another tool batch can
  legitimately trigger ordinary compaction before the next working call; the
  offload scenario asserts that behavior explicitly.
- Pool tests use explicit channels and barriers for concurrency ordering; only
  the forced task-timeout test relies on a short deadline.

## Scenario coverage

### Complete lifecycle

- `lifecycle_test.go`
  - `TestLifecycle_RepeatedToolBatchesCompactionFallbackAndFinalAnswer`:
    initial preflight compaction, three real tool rounds, repeated ordinary
    compactions, configured summary failure followed by running-backend
    fallback, final answer, archive placement/content/modes, exact tool
    effects, summary-only cleanup requests, usage ownership and totals,
    canary-free logs, and no temporary files.
  - `TestLifecycle_OffloadAndBoundedMCPRead`: oversized raw tool output is
    published verbatim once as a mode-0600 result file; the live request gets
    an exact head/tail preview and full result path without the middle canary;
    a simulated MCP `mcp_filesystem_read_text_file` call parses and validates the requested
    `offset`/`length` and reads that bounded fragment; later ordinary
    compaction fails once on the configured summarizer. The indivisible
    preview exceeds the working backend's cleanup window, so the default
    backend summarizes it. The archive retains the preview reference and
    the final answer references the bounded fragment.
- `fork_lifecycle_test.go`
  - `TestLifecycle_ForkMixedRegionsEmptyInheritedTailAndRepeatedCuts`: fork
    layout with protected static messages, pinned memory, prior summary,
    protected examples, inherited history with an empty tail, protected task
    suffix, and open working history. Verifies separate inherited/working
    archives, repeated working cuts, byte-identical protected prefix, exactly
    one user-role summary/archive reference adjacent to the first retained
    message of each rebuilt region, region-specific cleanup prompts and
    transcripts, and accurate totals.
- `reminder_test.go`
  - `TestLifecycle_ReminderOnlyRecovery`: failed summary over the input limit
    commits archive reminders without generated summary text, both before a
    retained tail and with an empty tail; static/task content stays live and
    unarchived, and the running fallback is not called.

### Regression and failure boundaries

- `regression_test.go`
  - `TestRegression_RepeatedRebuildArchivesWholeRemovedGroupAndAvoidsStorm`:
    a second rebuild archives the first tool batch and previous summary while
    progressing without a storm.
  - `TestRegression_MultiCallGroupAndReasoningAreIndivisible`: a parallel
    multi-call assistant message and its responses plus reasoning content are
    archived as one complete group; the live request has valid tool-response
    protocol, no orphaned responses, and cleanup input omits reasoning.
  - `TestRegression_ForkProtectedPrefixWithPinnedFirstHuman`: compiled fork
    layout keeps protected static content, pinned first human, protected task
    suffix, and ordering across inherited preflight compaction, three tool
    rounds, and two midpoint working-region cuts while removing only eligible
    inherited and working material.
  - `TestRegression_FirstCallOversizedForkAndMandatoryContent`: cold-start
    exception dispatches exactly one oversized fork request when central
    estimate fits, while protected mandatory content above the central input
    limit fails with `ErrMandatoryBudgetExceeded` before generation or archive
    writes.
  - `TestRegression_AllUsageMissingRunKeepsEstimatorUnknownAndProgresses`:
    missing working and summary usage leaves every observation `missing` with
    no anchor, still progresses through compaction, and reports missing summary
    usage statuses without a storm.
- `failure_test.go`
  - `TestRegression_CancellationDuringSummaryStopsTimelyWithoutGeneration`:
    cancellation while summary cleanup is blocked returns promptly, emits
    cancellation totals, leaves history unchanged, and makes no working model
    call.
  - `TestRegression_AllBackendsUnavailableNeverFormsStorm`: unavailable summary
    and fallback backends defer a fitting history untouched and recover an
    over-limit history with an archive reminder, with no summary call and no
    storm.
  - `TestRegression_RecoveredSummaryFailureAfterSuppressedAttempt`: a failed
    summary attempt suppresses rewriting while the original fits; after new
    eligible work arrives, the next attempt succeeds, replaces history, and
    reports deferred and effective attempts distinctly.
  - `TestRegression_TwoIneffectiveAttemptsFormRealStormAndStopGeneration`:
    two genuinely ineffective rewrite attempts (oversized summary candidates)
    form `ErrCompactionStorm`, stop before the next model call, archive each
    attempted region, and report ineffective attempts accurately.
  - `TestRegression_ArchiveFailureDefersWhenFittingAndTerminatesWhenOverLimit`:
    an unwritable archive path defers when the original fits and returns
    `ErrCompactionStorageFailed` before generation when over the input limit.
  - `TestRegression_NoSummaryBackendKeepsUsageStatusMissing`: a fitting
    history with no available summary candidate defers with zero summary calls
    and missing prompt/completion/total statuses.

### Pools, concurrency, and shutdown

- `pool_test.go`
  - `TestPool_OneWorkerInlineSummaryAndSingleCompletion`: a one-worker pool
    runs a real lightweight agent task whose summary cleanup executes inline on
    the active worker without a second submission or deadlock and completes
    once. The pool tests in `pkg/agentpool/single_generation_test.go` check
    revocation during completion and after return.
  - `TestPool_SaturatedPoolsProcessIndependentHistories`: capacity-one and
    capacity-two pools run multiple independent histories with a start barrier.
    Queued tasks cannot cross the barrier until occupied workers release; every
    task completes once with its own final response, archive, summary, and
    history with no cross-talk, no extra submissions for inline summaries, and
    no leaked callbacks.
  - `TestPool_CancellationStopsBlockedTaskAndReleasesWorker`: canceling the
    blocked task's context fires one terminal error callback without a
    response; the queued task then completes successfully on the released
    worker.
  - `TestPool_TaskTimeoutStopsBlockedGeneration`: a per-task timeout forces
    cancellation of a blocked generation with one terminal error callback.
  - `TestPool_ShutdownDrainsAcceptedTasksAndRejectsNewSubmissions`: `Stop`
    rejects new submissions and queued tasks wait until the active worker
    releases, then accepted tasks drain with one callback each and accurate
    pool statistics.

### Stress and fuzz history integrity

- `stress_test.go`
  - `TestStress_256WorkingIterationsBoundedHistoryWithoutFalseStorm`: a
    deterministic 256-tool-round execution with a valid terminal response
    under the production 256-iteration cap. It combines repeated growth,
    summary failures with working and default fallback, intermittent missing
    working usage, missing summary usage, periodic oversized tool results with
    offloading, and repeated ordinary reductions. It asserts the protected
    static/task prefix is unchanged and appears once per request, live message
    count and full independently rendered request bytes (including tool
    arguments, reasoning, framing, and tool schemas; observed maximum about
    9.3 KB, asserted at 12 KiB) remain bounded, tool groups and call IDs stay
    complete, every live tool-call group retains its expected provider
    reasoning marker while cleanup requests exclude reasoning, each reasoning
    marker survives exactly once across live history and archives, each tool
    effect executes exactly once in order, every admitted working request
    agrees with its logged prediction (or the single initial cold-start
    exception), the stream has no ineffective attempts or false storm, every
    oversized body is published once with exact bytes and mode `0600`,
    archives exclude protected segments and offloaded middle bytes, and logs
    and temporary files contain no canaries or leftovers. Every
    admitted working call is also checked against an independent hidden
    synthetic token oracle; misses and underestimation are tracked separately
    from observed provider usage and documented below.
  - `TestStress_ProductionIterationLimitsRemainEnforced`: asserts the
    orchestrator default remains 256 iterations and exercises the actual
    lightweight-agent limit behavior for 256 and 180 iterations: a terminal
    response after exactly that many tool rounds succeeds, while the next tool
    round returns `ErrMaxIterationsExceeded`. The delegate package's 180
    default is pinned by its colocated `TestPackageDefaults` test.
- `fuzz_test.go`
  - `FuzzSessionCompaction` has a deterministic seed corpus for boundary
    splits, multi-call replies, repeated call IDs in distinct turns, empty
    bodies, Unicode content, missing or unexpected tool responses, tiny and
    huge budgets, zero/one group histories, repeated identical text, large
    inputs, repeated rewrites, archive publication failure, result publication
    failure, and offload externalization. Input payloads are capped at 2048
    bytes and oversized bodies at 8192 bytes; the fuzz target uses an in-memory
    archive/result store that records exact removed messages and result bytes,
    so fuzz execution performs no filesystem I/O. For valid inputs it asserts
    complete tool groups, preserved role/order/IDs, an unchanged protected
    prefix, that live working history is a suffix of the canonical source, that
    every removed original message is recoverable in original order from
    externalized working-region archive records after generated summaries are
    filtered out, and that live summaries reference exactly one published
    archive path. Malformed groups are rejected without mutation or writes; failed
    archive or result publication leaves history unchanged; offload replaces
    only the response body with a preview while preserving identity and exact
    result bytes; extreme tiny budgets terminate as mandatory-budget failures.

## Application wiring coverage

The suite complements colocated application tests that exercise the same
wiring through public entry points:

- `internal/ai/tools/orchestrator/compaction_layout_test.go`: orchestrator
  compaction enabled, both switches enabled, leaf-only (disabled orchestrator)
  does not compact, minimal prefix preservation, and terminal storage-failure
  envelope with no transcript leak.
- `internal/ai/tools/delegatetask/leaf_compaction_test.go`: isolated leaf
  adaptive compaction, both switches, leaf/orchestrator switch independence,
  canary scrubbing and totals, cancellation, provider deadline classification,
  and `TestDelegateTask_ForkLeafCompactionPreservesProtectedPrefix` for fork
  delegation (protected static/pinned/task prefix survives inherited and
  working compaction, inline summary adds no pool submission, no bucket
  writes, two region-scoped transcript archives hold only their own region's
  removed messages, and the working summary is a user-role message carrying
  its archive reference directly before the retained second tool-call/response
  tail).
- `internal/cron/compaction_layout_test.go`: scheduled subagent execution for
  fork and isolated modes, both switches, disabled compaction, cancellation
  without replay, summary fallback to running backend, provider failure
  scrubbing/totals, storage failure terminal path, and fork layout parity.
- `internal/tgrouter/cron_adapters_test.go` and
  `internal/tgrouter/cron_adapter_capacity_test.go`: the cron adapter preserves
  the concrete worker agent and backend capacity, reports queue rejection
  without a callback, and accepts a later retry.

## Hidden synthetic truth and residual estimate error

The stress fixture computes a hidden synthetic prompt-token truth from an
independent byte rendering of each actual working request and a fixed hidden
density of `0.42` tokens per byte. That oracle is scoring data only: it is
never passed to the planner or estimator, and it remains recorded on calls
where the scripted provider omits the usage map. The estimator only sees the
scripted provider usage map on calls where it is present (the usage map is
derived from the same hidden truth in this simulation); on missing calls it
receives no usage and reports `actual_prompt_tokens=0` with `usage_present=false`.
The test keeps these concepts separate: observed provider usage is checked
against the log's `actual_prompt_tokens`, while budget admission misses are
counted from the hidden oracle against the configured input limit.

This controlled run deliberately exposes residual estimate error rather than
claiming provider safety. The independent oracle's fixed per-message and
per-group framing differs from the production request measure, so the learned
incremental density tracks ordinary growth closely but underestimates the
full-request average after an offload rebuild changes request composition. Across
varied temporary archive-path lengths, observed residuals ranged from 0 up to
approximately **5 hidden-oracle misses** on offload-rebuild transitions
(asserted bound 7), 0 up to approximately **56 tokens** of safe-prediction
underestimation (asserted bound 96), and roughly **709-755 tokens** of
central-prediction underestimation (logged only, not asserted). Exact values
vary with path length because absolute archive paths and temporary-directory
lengths slightly change request byte lengths and learned density; the test
logs all three values. All admitted requests still satisfied the production
prediction/fit rule, and no storm or storage failure occurred. The independent
oracle approximates provider tokenization with a fixed byte density; it does
not reproduce tokenizer boundaries or provider serialization, so these figures
are residual approximation error rather than exact provider token counts.
This is synthetic offline evidence only: fixed density, fixed scripts, no
tokenizer, no live providers, and no real chat data. It establishes no
live-provider guarantee, especially for post-rebuild composition changes,
provider-specific serialization, or tokenizer drift.

## Offline limitations

- The OpenAI client and summary route are real, but responses come from
  scripted in-process fixtures. Provider formatting drift, retry timing, and
  live model behavior are outside this suite.
- Token counts are scripted rather than tokenizer-derived. Estimator behavior
  is exercised through realistic proportional usage values and missing/invalid
  cases; tokenizer calibration and live provider acceptance are not covered
  here.
- Tool execution is simulated, including the bounded MCP fragment read.
- The fuzz target uses an in-memory archive/result store, so it does not
  exercise archive rendering or atomic publication and performs no filesystem
  I/O; those paths are covered by the lifecycle, regression, and failure
  suites plus the `pkg/sessioncompact` publication and offload tests.
- No real credentials, network, MCP process, bot runtime, or chat data are
  touched.
- These tests verify lifecycle, stress, fuzz, state ownership, ordering,
  archive, pool, and error-boundary contracts. They do not cover benchmarks,
  live end-to-end runs, real provider tokenization, or deployed MCP server
  range behavior; schedule those separately.
