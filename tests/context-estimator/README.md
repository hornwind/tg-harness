# Context estimator offline experiment

Deterministic, offline comparison harness for prompt-cost density estimators.
It uses only the Go standard library and seeded synthetic workloads; it does
not call a tokenizer, network, model API, credentials, recorded chat, or
external math package. The promoted ordinary scalar Kalman estimator lives in
`pkg/contextestimator` and this harness runs it directly. The asymmetric EWMA
and innovation-adaptive scalar Kalman candidates remain test-only in `_test.go`
files.

## Layout

- `harness.go` — shared workload generator, hidden oracle, measurement
  lifecycle, budget policy, forecast arithmetic, and metrics aggregation for
  test-only candidates.
- `production_test.go` — adapter that runs `pkg/contextestimator` over
  generated traces, maps its outcomes into harness scoring, and checks
  forecast purity.
- `estimators_test.go` — test-only asymmetric EWMA and innovation-adaptive
  scalar Kalman candidates; the scalar Kalman specification delegates to the
  production estimator runner.
- `harness_test.go` — unit tests for usage extraction, forecast bounds and
  rounding, lifecycle/invalidation, anchor behavior, purity, look-ahead,
  malformed and non-finite inputs, policy scoring, and scenario coverage.
- `experiment_test.go` — held-out evaluation and calibration summaries,
  safety-first ranking with practical equivalence, worst-failure reporting,
  and a frozen regression test for the evaluation metrics in the approved
  comparison report.
- `benchmark_test.go` — trace-run benchmarks for all candidates, per-update
  benchmarks for the test-only alternatives, and a production estimator
  update benchmark.
- `../../.thoughts/features/adaptive-session-compaction/experiments/comparison.md`
  — approved comparison report with parameters, results, and recommendation.

## Seeds

Calibration seeds: `1001`, `1002`, `1003`.

Evaluation seeds (held out): `2001`, `2002`, `2003`, `2004`, `2005`.

The generator takes a scenario and seed only; it does not inspect candidate
estimators. Estimators receive rendered byte counts, provider usage
observations, and baseline-invalidation events, never hidden densities,
future usage, or scenario labels.

## Commands

Run from the repository root:

```sh
go test ./pkg/contextestimator ./tests/context-estimator/... -count=1
go test -race ./pkg/contextestimator ./tests/context-estimator/... -count=1
go test ./tests/context-estimator/... -run '^$' -bench=. -benchmem
go build ./...
go vet ./pkg/contextestimator/... ./tests/context-estimator/...
```

The verbose test output includes `TestEvaluationSummary` and
`TestCalibrationSeedsSummary` tables used by the report. Running the same
offline traces against `pkg/contextestimator` reproduces the approved report's
deterministic trace metrics with no differences; `TestFrozenEvaluationOutcomes`
pins the held-out evaluation aggregate counts, metrics, rank order and
practical-equivalence groups. Elapsed benchmark time is reported separately and
is never asserted by deterministic tests.

## Differences from the approved report

The approved parameters and decision are unchanged. The "no differences"
statement applies only to deterministic trace metrics, not to benchmark
composition, wall-clock time, or allocation counts.

- The report's `BenchmarkFilterUpdates/scalar-kalman` row (3484 ns/op,
  64 B/op, 1 alloc/op for 256 steps) measured the removed test-only scalar
  clone. It is superseded by `BenchmarkProductionEstimatorUpdates` (~45 ns/step,
  ~14336 B/op, 512 allocs/op for 256 steps). The two allocations per step are
  one heap-allocated production `Diagnostic` pointer and the benchmark's
  `Usage` map literal; this benchmark exercises Forecast+Observe rather than
  Snapshot+Advance.
- `BenchmarkFilterUpdates` now measures only the test-only EWMA and adaptive
  candidates.
- `BenchmarkRunTrace/scalar-kalman` now runs the production estimator directly.
  Allocations dropped from 149 to 80 per 80-round trace: production keeps the
  anchor inline and avoids the generic harness's separate anchor and
  sample-pointer allocations, while adding one `Diagnostic` pointer allocation
  per valid observation.
- Because the production benchmark measures a different lifecycle and includes
  those allocations, the report's "adaptive > Kalman > EWMA" per-step
  complexity narrative no longer describes the production path; benchmark
  timings are host-dependent and are not used for deterministic acceptance.

The approved report file is left unchanged as the accepted decision artifact.
