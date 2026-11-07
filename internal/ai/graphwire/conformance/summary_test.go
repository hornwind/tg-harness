package conformance

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// The evidence recorder accumulates one row per (gate, provider) and writes a
// machine-readable summary when an evidence directory is configured. Skip
// accounting is the point of the whole exercise: in the acceptance posture a
// row that ran nothing, or that skipped any of its live cases, is a failure,
// because a green command whose live cases skipped is not a passed live gate.

// Gate identifiers recorded by this package. The corpus gate proves the shared
// corpus travels the real factory on every provider; the acceptance gates are
// the per-row matrix obligations.
const (
	gateCorpus = "corpus"
	gateAC01   = "AC-01"
	gateAC02   = "AC-02"
	gateAC03   = "AC-03"
	gateAC04   = "AC-04"
	gateAC05   = "AC-05"
	gateAC06   = "AC-06"
	gateAC07   = "AC-07"
	gateAC08   = "AC-08"
	gateG3     = "G3"
)

// requiredGates is the acceptance roster: every one of these rows must exist
// for every provider with a non-zero run count and no skips before the suite
// may report success in the acceptance posture.
var requiredGates = []string{
	gateCorpus,
	gateAC01,
	gateAC02,
	gateAC03,
	gateAC04,
	gateAC05,
	gateAC06,
	gateAC07,
	gateAC08,
	gateG3,
}

// gateRow is one machine-readable (gate, provider) outcome.
type gateRow struct {
	Provider string `json:"provider"`
	Gate     string `json:"gate"`
	TestsRun int    `json:"tests_run"`
	Passed   int    `json:"passed"`
	Failed   int    `json:"failed"`
	Skipped  int    `json:"skipped"`
	Endpoint string `json:"endpoint"`
	Digest   string `json:"digest"`
	Command  string `json:"command"`
}

// gateKey identifies one row.
type gateKey struct {
	provider string
	gate     string
}

// gateRecorder is the shared, mutex-guarded row store.
type gateRecorder struct {
	mu   sync.Mutex
	rows map[gateKey]*gateRow
}

var gateLog = &gateRecorder{rows: make(map[gateKey]*gateRow)}

// recordGate adds one test's outcome to its (gate, provider) row. Counters
// accumulate so a gate split across several tests reports its whole.
func recordGate(t *testing.T, tgt target, gate string, run, passed, failed, skipped int) {
	t.Helper()
	gateLog.mu.Lock()
	defer gateLog.mu.Unlock()
	key := gateKey{provider: tgt.provider, gate: gate}
	row, ok := gateLog.rows[key]
	if !ok {
		row = &gateRow{
			Provider: tgt.provider,
			Gate:     gate,
			Endpoint: tgt.endpoint,
			Digest:   tgt.digest,
			Command:  strings.Join(os.Args, " "),
		}
		gateLog.rows[key] = row
	}
	row.TestsRun += run
	row.Passed += passed
	row.Failed += failed
	row.Skipped += skipped
}

// rows returns a stable, sorted snapshot.
func (r *gateRecorder) snapshot() []gateRow {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]gateRow, 0, len(r.rows))
	for _, row := range r.rows {
		out = append(out, *row)
	}
	slices.SortFunc(out, func(a, b gateRow) int {
		if a.Provider != b.Provider {
			return strings.Compare(a.Provider, b.Provider)
		}
		return strings.Compare(a.Gate, b.Gate)
	})
	return out
}

// accountingFailures enforces the skip accounting: in the acceptance posture
// every required gate row must exist for every selected provider, must have
// run at least one case, must not have skipped, and must not have failed. A
// provider outside the selection is not part of the run, so it is never
// reported as missing.
func (r *gateRecorder) accountingFailures(acceptance bool, providers []string) []string {
	if !acceptance {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	var failures []string
	for _, provider := range providers {
		for _, gate := range requiredGates {
			row, ok := r.rows[gateKey{provider: provider, gate: gate}]
			if !ok {
				failures = append(failures, fmt.Sprintf(
					"provider %s gate %s recorded no outcome: a required live gate that did not run is not a pass", provider, gate))
				continue
			}
			if row.TestsRun == 0 {
				failures = append(failures, fmt.Sprintf(
					"provider %s gate %s ran no test", provider, gate))
			}
			if row.Skipped > 0 {
				failures = append(failures, fmt.Sprintf(
					"provider %s gate %s skipped %d case(s): a skipped live case is not a pass", provider, gate, row.Skipped))
			}
			if row.Failed > 0 {
				failures = append(failures, fmt.Sprintf(
					"provider %s gate %s failed %d case(s)", provider, gate, row.Failed))
			}
		}
	}
	return failures
}

// printTally writes the per-row tally to stdout so a run's outcome is visible
// without opening the summary file.
func (r *gateRecorder) printTally() {
	rows := r.snapshot()
	if len(rows) == 0 {
		_, _ = fmt.Fprintln(os.Stdout, "conformance: no gate rows were recorded in this run")
		return
	}
	_, _ = fmt.Fprintf(os.Stdout, "conformance: %d gate row(s)\n", len(rows))
	for _, row := range rows {
		_, _ = fmt.Fprintf(os.Stdout, "conformance: provider=%s gate=%s run=%d passed=%d failed=%d skipped=%d\n",
			row.Provider, row.Gate, row.TestsRun, row.Passed, row.Failed, row.Skipped)
	}
}

// summaryDocument is the on-disk shape of one written summary. Providers names
// the set the run covered, so a single-provider run is readable later without
// trusting which files happen to exist next to it.
type summaryDocument struct {
	GeneratedAt string    `json:"generated_at"`
	Acceptance  bool      `json:"acceptance"`
	Providers   []string  `json:"providers"`
	Command     string    `json:"command"`
	Rows        []gateRow `json:"rows"`
}

// write dumps the run record under dir: one aggregate summary.json and one
// per-provider summary.json. Only the selected providers get a file. The
// servers are no-auth loopback instances and the rows carry no credentials,
// only the endpoint and the pinned image digest.
func (r *gateRecorder) write(dir string, providers []string) error {
	rows := r.snapshot()
	document := summaryDocument{
		GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		Acceptance:  acceptanceMode(),
		Providers:   providers,
		Command:     strings.Join(os.Args, " "),
		Rows:        rows,
	}
	if err := writeSummaryFile(dir, document); err != nil {
		return err
	}
	for _, provider := range providers {
		perProvider := summaryDocument{
			GeneratedAt: document.GeneratedAt,
			Acceptance:  document.Acceptance,
			Providers:   []string{provider},
			Command:     document.Command,
		}
		for _, row := range rows {
			if row.Provider == provider {
				perProvider.Rows = append(perProvider.Rows, row)
			}
		}
		if err := writeSummaryFile(filepath.Join(dir, provider), perProvider); err != nil {
			return err
		}
	}
	return nil
}

// writeSummaryFile renders one summary document into dir/summary.json.
func writeSummaryFile(dir string, document summaryDocument) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("creating the evidence directory %q failed: %w", dir, err)
	}
	body, err := json.MarshalIndent(document, "", "  ")
	if err != nil {
		return fmt.Errorf("rendering the summary document failed: %w", err)
	}
	path := filepath.Join(dir, "summary.json")
	if err := os.WriteFile(path, append(body, '\n'), 0o644); err != nil {
		return fmt.Errorf("writing %q failed: %w", path, err)
	}
	return nil
}

// TestMain runs the suite, prints the tally, enforces the acceptance skip
// accounting, and writes the run record when an evidence directory is set. The
// exit status is the worst of the suite status and the accounting verdict. A
// malformed provider selection stops the run before any suite work: every
// test would otherwise fail with the same configuration error.
func TestMain(m *testing.M) {
	providers, err := matrixProviders()
	if err != nil {
		fmt.Fprintf(os.Stderr, "conformance configuration: %v\n", err)
		os.Exit(1)
	}

	status := m.Run()

	gateLog.printTally()

	failures := gateLog.accountingFailures(acceptanceMode(), providers)
	for _, failure := range failures {
		fmt.Fprintf(os.Stderr, "conformance accounting: %s\n", failure)
	}
	if len(failures) > 0 && status == 0 {
		status = 1
	}

	if dir := os.Getenv(envEvidenceDir); dir != "" {
		if err := gateLog.write(dir, providers); err != nil {
			fmt.Fprintf(os.Stderr, "conformance evidence: %v\n", err)
			status = 1
		}
	}

	os.Exit(status)
}

// TestGateRecorderAccounting pins the recorder's own semantics, which the
// acceptance posture depends on: rows accumulate, a missing row is reported,
// a skipped row is reported, and the baseline posture is never failed by
// absent rows.
func TestGateRecorderAccounting(t *testing.T) {
	saved := gateLog
	gateLog = &gateRecorder{rows: make(map[gateKey]*gateRow)}
	t.Cleanup(func() { gateLog = saved })

	provider := providerFalkorDB
	tgt := target{provider: provider, endpoint: "127.0.0.1:1", digest: pinnedFalkorDigest}

	recordGate(t, tgt, gateCorpus, 1, 1, 0, 0)
	recordGate(t, tgt, gateCorpus, 1, 1, 0, 0)

	rows := gateLog.snapshot()
	if len(rows) != 1 {
		t.Fatalf("the recorder holds %d rows after two records of one gate, want 1", len(rows))
	}
	if rows[0].TestsRun != 2 || rows[0].Passed != 2 {
		t.Fatalf("the recorder did not accumulate: run=%d passed=%d", rows[0].TestsRun, rows[0].Passed)
	}

	if failures := gateLog.accountingFailures(false, providerRoster()); len(failures) != 0 {
		t.Fatalf("the baseline posture fails on absent rows: %v", failures)
	}
	if failures := gateLog.accountingFailures(true, providerRoster()); len(failures) == 0 {
		t.Fatalf("the acceptance posture accepted an incomplete roster")
	}

	// A skipped row is a failure even when it ran.
	gateLog = &gateRecorder{rows: map[gateKey]*gateRow{
		{provider: provider, gate: gateCorpus}: {Provider: provider, Gate: gateCorpus, TestsRun: 1, Skipped: 1},
	}}
	failures := gateLog.accountingFailures(true, providerRoster())
	if !slices.ContainsFunc(failures, func(f string) bool {
		return strings.Contains(f, "skipped 1 case")
	}) {
		t.Fatalf("the acceptance posture did not report a skipped case: %v", failures)
	}
}
