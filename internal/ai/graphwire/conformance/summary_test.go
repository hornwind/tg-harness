package conformance

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// The evidence recorder accumulates one row per (provider, case key) and writes
// a machine-readable summary when an evidence directory is configured. Skip
// accounting is the point of the whole exercise: in the acceptance posture a
// row that ran nothing, or that skipped any of its live cases, is a failure,
// because a green command whose live cases skipped is not a passed live gate.
// The manifest, never a hand-written gate list, is the roster the accounting
// enforces.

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

// caseOutcome is one recorded result of a case on one provider.
type caseOutcome string

const (
	outcomePassed  caseOutcome = "passed"
	outcomeFailed  caseOutcome = "failed"
	outcomeSkipped caseOutcome = "skipped"
)

// caseRow is one recorded outcome. The case key, not the row's position, is
// the identity: two rows for one provider and gate are distinguished only by
// their keys.
type caseRow struct {
	Provider string `json:"provider"`
	Case     string `json:"case"`
	Gate     string `json:"gate"`
	Stage    string `json:"stage"`
	Scope    string `json:"scope"`
	Outcome  string `json:"outcome"`
	Detail   string `json:"detail,omitempty"`
	Endpoint string `json:"endpoint"`
	Digest   string `json:"digest"`
}

// caseRecordKey identifies one row.
type caseRecordKey struct {
	provider string
	key      string
}

// gateRecorder is the shared, mutex-guarded row store. fault keeps the first
// rejection message per key, so a row the recorder refused is still visible to
// the accounting instead of vanishing from the run's record. fixtures keeps
// the instant each provider's footprint was recreated, keyed by provider.
type gateRecorder struct {
	mu       sync.Mutex
	rows     map[caseRecordKey]*caseRow
	fault    map[caseRecordKey]string
	fixtures map[string]string
}

// newGateRecorder returns an empty recorder.
func newGateRecorder() *gateRecorder {
	return &gateRecorder{
		rows:     make(map[caseRecordKey]*caseRow),
		fault:    make(map[caseRecordKey]string),
		fixtures: make(map[string]string),
	}
}

var gateLog = newGateRecorder()

// record adds one case outcome. It rejects an unknown key (no manifest entry),
// a duplicate (provider, key) pair, and a key that the run's stage or scope did
// not select. A rejection is returned, never swallowed: the caller attaches it
// to the running test so a rejected row cannot read as a pass.
func (r *gateRecorder) record(row caseRow) error {
	r.mu.Lock()
	defer r.mu.Unlock()

	key := caseRecordKey{provider: row.Provider, key: row.Case}
	reject := func(format string, args ...any) error {
		err := fmt.Errorf(format, args...)
		if _, recorded := r.fault[key]; !recorded {
			r.fault[key] = err.Error()
		}
		return err
	}

	entry, ok := caseByKey(row.Case)
	if !ok {
		return reject("provider %s recorded the case key %q, which has no manifest entry; every recorded row must name a case key from the manifest",
			row.Provider, row.Case)
	}
	sel, err := stageSelectionFromEnv()
	if err != nil {
		return reject("provider %s cannot record the case %q: %v", row.Provider, row.Case, err)
	}
	if !sel.includes(entry.Stage) {
		return reject("provider %s recorded the case %q, which belongs to the %s stage; the %s stage selection records only its own cases",
			row.Provider, row.Case, entry.Stage, sel)
	}
	representative, err := representativeProvider()
	if err != nil {
		return reject("provider %s cannot record the case %q: %v", row.Provider, row.Case, err)
	}
	if !scopeCovers(entry.Scope, row.Provider, representative) {
		return reject("case %q has scope %s, which does not cover provider %s with the Bolt representative %s; a provider outside a case's scope owes no row for it",
			row.Case, entry.Scope, row.Provider, representative)
	}
	if _, exists := r.rows[key]; exists {
		return reject("provider %s already recorded the case %q; each case is recorded exactly once per provider", row.Provider, row.Case)
	}
	r.rows[key] = &row
	return nil
}

// recordCase resolves the manifest entry and records one outcome for this
// provider. It fails the test on a rejection.
func recordCase(t *testing.T, tgt target, key string, outcome caseOutcome, detail string) {
	t.Helper()
	entry, ok := caseByKey(key)
	if !ok {
		t.Fatalf("provider %s cannot record the case key %q, which has no manifest entry; every recorded row must name a case key from the manifest",
			tgt.provider, key)
	}
	row := caseRow{
		Provider: tgt.provider,
		Case:     entry.Key,
		Gate:     entry.Gate,
		Stage:    string(entry.Stage),
		Scope:    string(entry.Scope),
		Outcome:  string(outcome),
		Detail:   detail,
		Endpoint: tgt.endpoint,
		Digest:   tgt.digest,
	}
	if err := gateLog.record(row); err != nil {
		t.Errorf("the recorder rejected a row: %v", err)
	}
}

// snapshot returns a stable snapshot sorted by provider, gate and case key, so
// a reader never depends on the order tests happened to run in.
func (r *gateRecorder) snapshot() []caseRow {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]caseRow, 0, len(r.rows))
	for _, row := range r.rows {
		out = append(out, *row)
	}
	slices.SortFunc(out, func(a, b caseRow) int {
		if a.Provider != b.Provider {
			return strings.Compare(a.Provider, b.Provider)
		}
		if a.Gate != b.Gate {
			return strings.Compare(a.Gate, b.Gate)
		}
		return strings.Compare(a.Case, b.Case)
	})
	return out
}

// setFixtureGeneration stores the instant the fixtures of one provider were
// recreated, as RFC 3339 UTC.
func (r *gateRecorder) setFixtureGeneration(provider string, at time.Time) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.fixtures[provider] = at.UTC().Format(time.RFC3339)
}

// fixtureSnapshot returns a copy of the recorded generation instants, so the
// summary can be encoded without holding the recorder lock.
func (r *gateRecorder) fixtureSnapshot() map[string]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make(map[string]string, len(r.fixtures))
	maps.Copy(out, r.fixtures)
	return out
}

// countsFor returns how many rows the run recorded for one provider and stage.
// This is the row-count authority of the acceptance split: 34 for the core
// stage.
func (r *gateRecorder) countsFor(provider string, stage caseStage) (total, passed, failed, skipped int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for key, row := range r.rows {
		if key.provider != provider || row.Stage != string(stage) {
			continue
		}
		total++
		switch caseOutcome(row.Outcome) {
		case outcomePassed:
			passed++
		case outcomeFailed:
			failed++
		case outcomeSkipped:
			skipped++
		}
	}
	return total, passed, failed, skipped
}

// accountingFailures enforces the stage roster: every manifest case selected
// for a provider must be recorded exactly once, must not be skipped, and must
// not have failed. A recorded row outside the selection, and a row the
// recorder refused, are defects too: a row that never reached the store must
// not disappear from the run's record.
func (r *gateRecorder) accountingFailures(acceptance bool, providers []string, representative string, sel stageSelection) []string {
	if !acceptance {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	var failures []string
	required := make(map[caseRecordKey]struct{}, len(r.rows))
	for _, provider := range providers {
		for _, entry := range caseManifest {
			if !sel.includes(entry.Stage) || !scopeCovers(entry.Scope, provider, representative) {
				continue
			}
			key := caseRecordKey{provider: provider, key: entry.Key}
			required[key] = struct{}{}
			row, ok := r.rows[key]
			if !ok {
				failures = append(failures, fmt.Sprintf(
					"provider %s case %s recorded no outcome: a case the stage requires that did not run is not a pass", provider, entry.Key))
				continue
			}
			switch caseOutcome(row.Outcome) {
			case outcomePassed:
			case outcomeSkipped:
				failures = append(failures, fmt.Sprintf(
					"provider %s case %s skipped: a skipped live case is not a pass", provider, entry.Key))
			case outcomeFailed:
				failure := fmt.Sprintf("provider %s case %s failed", provider, entry.Key)
				if row.Detail != "" {
					failure = fmt.Sprintf("%s: %s", failure, row.Detail)
				}
				failures = append(failures, failure)
			default:
				failures = append(failures, fmt.Sprintf(
					"provider %s case %s recorded the outcome %q, which is not a pass", provider, entry.Key, row.Outcome))
			}
		}
	}

	recorded := make([]caseRecordKey, 0, len(r.rows))
	for key := range r.rows {
		recorded = append(recorded, key)
	}
	slices.SortFunc(recorded, compareCaseRecordKey)
	for _, key := range recorded {
		if _, ok := required[key]; ok {
			continue
		}
		failures = append(failures, fmt.Sprintf(
			"provider %s case %s recorded an outcome outside the run's selection; the stage and scope of a case come from the manifest", key.provider, key.key))
	}

	rejected := make([]caseRecordKey, 0, len(r.fault))
	for key := range r.fault {
		rejected = append(rejected, key)
	}
	slices.SortFunc(rejected, compareCaseRecordKey)
	for _, key := range rejected {
		failures = append(failures, fmt.Sprintf(
			"provider %s case %s was rejected by the recorder: %s", key.provider, key.key, r.fault[key]))
	}
	return failures
}

// compareCaseRecordKey orders the recorder's internal keys for stable output.
func compareCaseRecordKey(a, b caseRecordKey) int {
	if a.provider != b.provider {
		return strings.Compare(a.provider, b.provider)
	}
	return strings.Compare(a.key, b.key)
}

// gateTally is one aggregated provider/gate line of the printed tally.
type gateTally struct {
	provider string
	gate     string
	run      int
	passed   int
	failed   int
	skipped  int
}

// printTally writes the per-gate tally to stdout so a run's outcome is visible
// without opening the summary file. Case rows aggregate into the committed
// provider/gate vocabulary of earlier run records, and the header names the
// stage the run selected even when the stage recorded nothing.
func (r *gateRecorder) printTally(sel stageSelection, representative string) {
	_, _ = fmt.Fprintf(os.Stdout, "conformance: stage=%s representative=%s\n", sel, representative)
	fixtures := r.fixtureSnapshot()
	fixtureProviders := make([]string, 0, len(fixtures))
	for provider := range fixtures {
		fixtureProviders = append(fixtureProviders, provider)
	}
	slices.Sort(fixtureProviders)
	for _, provider := range fixtureProviders {
		_, _ = fmt.Fprintf(os.Stdout, "conformance: provider=%s fixture_generation=%s\n", provider, fixtures[provider])
	}
	rows := r.snapshot()
	if len(rows) == 0 {
		_, _ = fmt.Fprintln(os.Stdout, "conformance: no gate rows were recorded in this run")
		return
	}
	lines := make([]gateTally, 0, len(rows))
	for _, row := range rows {
		last := len(lines) - 1
		if last < 0 || lines[last].provider != row.Provider || lines[last].gate != row.Gate {
			lines = append(lines, gateTally{provider: row.Provider, gate: row.Gate})
			last = len(lines) - 1
		}
		line := &lines[last]
		line.run++
		switch caseOutcome(row.Outcome) {
		case outcomePassed:
			line.passed++
		case outcomeFailed:
			line.failed++
		case outcomeSkipped:
			line.skipped++
		}
	}
	_, _ = fmt.Fprintf(os.Stdout, "conformance: %d gate row(s)\n", len(lines))
	for _, line := range lines {
		_, _ = fmt.Fprintf(os.Stdout, "conformance: provider=%s gate=%s run=%d passed=%d failed=%d skipped=%d\n",
			line.provider, line.gate, line.run, line.passed, line.failed, line.skipped)
	}
}

// summaryDocument is the on-disk shape of one written summary. Providers names
// the set the run covered, so a single-provider run is readable later without
// trusting which files happen to exist next to it. Stage stores the selector's
// own rendering, so an "all" run is distinguishable from a "core" run by its
// record rather than by inference.
type summaryDocument struct {
	GeneratedAt    string    `json:"generated_at"`
	Acceptance     bool      `json:"acceptance"`
	Stage          string    `json:"stage"`
	Representative string    `json:"representative"`
	Providers      []string  `json:"providers"`
	Command        string    `json:"command"`
	SkipCount      int       `json:"skip_count"`
	Rows           []caseRow `json:"rows"`
	// FixtureGeneration records the instant each provider's fixture footprint
	// was recreated, as RFC 3339 UTC, keyed by provider.
	FixtureGeneration map[string]string `json:"fixture_generation"`
	// ExitCode is the status TestMain is about to exit with. It is assigned
	// after the accounting verdict and before the summary is written, so a run
	// that failed without recording a failed row still says so on disk. The
	// Makefile guard reads it to decide whether a shared stage may start.
	ExitCode int `json:"exit_code"`
}

// write dumps the run record under dir: one aggregate summary.json and one
// per-provider summary.json. Only the selected providers get a file. The
// servers are no-auth loopback instances and the rows carry no credentials,
// only the endpoint and the pinned image digest.
func (r *gateRecorder) write(dir string, providers []string, representative string, sel stageSelection, exitCode int) error {
	rows := r.snapshot()
	document := summaryDocument{
		GeneratedAt:       time.Now().UTC().Format(time.RFC3339),
		Acceptance:        acceptanceMode(),
		Stage:             sel.String(),
		Representative:    representative,
		Providers:         providers,
		Command:           strings.Join(os.Args, " "),
		SkipCount:         countOutcome(rows, outcomeSkipped),
		Rows:              rows,
		FixtureGeneration: r.fixtureSnapshot(),
		ExitCode:          exitCode,
	}
	if err := writeSummaryFile(dir, document); err != nil {
		return err
	}
	for _, provider := range providers {
		perProvider := summaryDocument{
			GeneratedAt:       document.GeneratedAt,
			Acceptance:        document.Acceptance,
			Stage:             document.Stage,
			Representative:    document.Representative,
			Providers:         []string{provider},
			Command:           document.Command,
			FixtureGeneration: map[string]string{},
			ExitCode:          document.ExitCode,
		}
		if at, ok := document.FixtureGeneration[provider]; ok {
			perProvider.FixtureGeneration[provider] = at
		}
		for _, row := range rows {
			if row.Provider == provider {
				perProvider.Rows = append(perProvider.Rows, row)
			}
		}
		perProvider.SkipCount = countOutcome(perProvider.Rows, outcomeSkipped)
		if err := writeSummaryFile(filepath.Join(dir, provider), perProvider); err != nil {
			return err
		}
	}
	return nil
}

// countOutcome counts the rows carrying one outcome.
func countOutcome(rows []caseRow, outcome caseOutcome) int {
	count := 0
	for _, row := range rows {
		if row.Outcome == string(outcome) {
			count++
		}
	}
	return count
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
// malformed provider, stage or representative selection stops the run before
// any suite work: every test would otherwise fail with the same configuration
// error, or, worse, silently cover a different set of cases than the command
// promised. The isolation preflight is the other early stop: a reachable
// unselected provider means another server is running, so no test starts.
func TestMain(m *testing.M) {
	providers, err := matrixProviders()
	if err != nil {
		fmt.Fprintf(os.Stderr, "conformance configuration: %v\n", err)
		os.Exit(1)
	}
	sel, err := stageSelectionFromEnv()
	if err != nil {
		fmt.Fprintf(os.Stderr, "conformance configuration: %v\n", err)
		os.Exit(1)
	}
	representative, err := representativeProvider()
	if err != nil {
		fmt.Fprintf(os.Stderr, "conformance configuration: %v\n", err)
		os.Exit(1)
	}

	if err := runPreflight(); err != nil {
		fmt.Fprintf(os.Stderr, "conformance preflight: %v\n", err)
		os.Exit(1)
	}

	status := m.Run()

	gateLog.printTally(sel, representative)

	failures := gateLog.accountingFailures(acceptanceMode(), providers, representative, sel)
	for _, failure := range failures {
		fmt.Fprintf(os.Stderr, "conformance accounting: %s\n", failure)
	}
	if len(failures) > 0 && status == 0 {
		status = 1
	}

	if dir := os.Getenv(envEvidenceDir); dir != "" {
		if err := gateLog.write(dir, providers, representative, sel, status); err != nil {
			fmt.Fprintf(os.Stderr, "conformance evidence: %v\n", err)
			status = 1
		}
	}

	os.Exit(status)
}

// TestCaseRecorder pins the recorder's own semantics, which the stage
// accounting depends on: a row is identified by its case key, a duplicate,
// unknown or unselected key is rejected, the accounting reports a missing,
// skipped or failed case by key, and the summary document carries the stage,
// the representative and the skip count.
func TestCaseRecorder(t *testing.T) {
	t.Setenv(envAcceptance, "")
	t.Setenv(envStage, "")

	saved := gateLog
	gateLog = newGateRecorder()
	t.Cleanup(func() { gateLog = saved })

	provider := providerFalkorDB
	representative := providerMemgraph
	tgt := target{provider: provider, endpoint: "127.0.0.1:1", digest: pinnedFalkorDigest}

	// rowFor renders the row a caller would build from the manifest; the
	// subtests that exercise record directly must do the lookup a caller
	// otherwise gets from recordCase.
	rowFor := func(t *testing.T, key string, outcome caseOutcome) caseRow {
		t.Helper()
		entry, ok := caseByKey(key)
		if !ok {
			t.Fatalf("the test names the case key %q, which has no manifest entry", key)
		}
		return caseRow{
			Provider: provider,
			Case:     entry.Key,
			Gate:     entry.Gate,
			Stage:    string(entry.Stage),
			Scope:    string(entry.Scope),
			Outcome:  string(outcome),
			Endpoint: tgt.endpoint,
			Digest:   tgt.digest,
		}
	}
	rowOf := func(rows []caseRow, key string) (caseRow, bool) {
		for _, row := range rows {
			if row.Case == key && row.Provider == provider {
				return row, true
			}
		}
		return caseRow{}, false
	}

	// summaryShape pins the on-disk names of the fields the stage summary owns,
	// so a changed JSON tag is caught even though the encoder and decoder agree.
	type summaryShape struct {
		Stage          string    `json:"stage"`
		Representative string    `json:"representative"`
		SkipCount      int       `json:"skip_count"`
		Rows           []caseRow `json:"rows"`
		ExitCode       *int      `json:"exit_code"`
	}
	readSummary := func(t *testing.T, path string) summaryShape {
		t.Helper()
		body, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("reading the summary %q failed: %v", path, err)
		}
		var document summaryShape
		if err := json.Unmarshal(body, &document); err != nil {
			t.Fatalf("decoding the summary %q failed: %v", path, err)
		}
		return document
	}

	t.Run("records_one_row_per_case_key", func(t *testing.T) {
		gateLog = newGateRecorder()
		keys := []string{caseAC01ConstructionPerProvider, caseAC02ConcurrentFirstUse}
		for _, key := range keys {
			if err := gateLog.record(rowFor(t, key, outcomePassed)); err != nil {
				t.Fatalf("recording the case %q failed: %v", key, err)
			}
		}
		rows := gateLog.snapshot()
		if len(rows) != 2 {
			t.Fatalf("two distinct case keys produced %d rows, want 2", len(rows))
		}
		for _, key := range keys {
			want, ok := caseByKey(key)
			if !ok {
				t.Fatalf("the test names the case key %q, which has no manifest entry", key)
			}
			row, ok := rowOf(rows, key)
			if !ok {
				t.Fatalf("the recorder holds no row for the case key %q", key)
			}
			if row.Gate != want.Gate || row.Stage != string(want.Stage) || row.Scope != string(want.Scope) {
				t.Fatalf("the row for %q carries gate=%q stage=%q scope=%q, want %q, %q, %q",
					key, row.Gate, row.Stage, row.Scope, want.Gate, want.Stage, want.Scope)
			}
		}
	})

	t.Run("duplicate_key_is_rejected", func(t *testing.T) {
		gateLog = newGateRecorder()
		if err := gateLog.record(rowFor(t, caseAC02ConcurrentFirstUse, outcomePassed)); err != nil {
			t.Fatalf("the first record of %q failed: %v", caseAC02ConcurrentFirstUse, err)
		}
		err := gateLog.record(rowFor(t, caseAC02ConcurrentFirstUse, outcomePassed))
		if err == nil {
			t.Fatalf("a second row for the same provider and case key was accepted")
		}
		if !strings.Contains(err.Error(), caseAC02ConcurrentFirstUse) || !strings.Contains(err.Error(), provider) {
			t.Fatalf("the duplicate rejection names neither the key nor the provider: %v", err)
		}
		if rows := gateLog.snapshot(); len(rows) != 1 {
			t.Fatalf("the rejected duplicate left %d rows, want the single original", len(rows))
		}
	})

	t.Run("unknown_key_is_rejected", func(t *testing.T) {
		gateLog = newGateRecorder()
		unknown := "AC-01/does-not-exist"
		err := gateLog.record(caseRow{
			Provider: provider,
			Case:     unknown,
			Outcome:  string(outcomePassed),
			Endpoint: tgt.endpoint,
			Digest:   tgt.digest,
		})
		if err == nil {
			t.Fatalf("the key %q, which has no manifest entry, was accepted", unknown)
		}
		if !strings.Contains(err.Error(), unknown) {
			t.Fatalf("the unknown-key rejection does not name the key: %v", err)
		}
	})

	t.Run("outcomes_are_recorded_verbatim", func(t *testing.T) {
		gateLog = newGateRecorder()
		cases := []struct {
			key     string
			outcome caseOutcome
		}{
			{key: caseAC01ConstructionPerProvider, outcome: outcomePassed},
			{key: caseAC01NoFallbackOnUnavailable, outcome: outcomeFailed},
			{key: caseAC01DisabledCreatesNothing, outcome: outcomeSkipped},
		}
		for _, tc := range cases {
			if err := gateLog.record(rowFor(t, tc.key, tc.outcome)); err != nil {
				t.Fatalf("recording the case %q failed: %v", tc.key, err)
			}
		}
		rows := gateLog.snapshot()
		for _, tc := range cases {
			row, ok := rowOf(rows, tc.key)
			if !ok {
				t.Fatalf("the recorder holds no row for the case %q", tc.key)
			}
			if row.Outcome != string(tc.outcome) {
				t.Fatalf("the row for %q records the outcome %q, want %q", tc.key, row.Outcome, tc.outcome)
			}
		}
	})

	t.Run("accounting_requires_every_selected_case", func(t *testing.T) {
		gateLog = newGateRecorder()
		missing := caseAC05ThresholdStrictExclusion
		for _, entry := range caseManifest {
			if entry.Stage != stageCore || entry.Key == missing {
				continue
			}
			if err := gateLog.record(rowFor(t, entry.Key, outcomePassed)); err != nil {
				t.Fatalf("recording the core case %q failed: %v", entry.Key, err)
			}
		}
		sel := stageSelection{core: true}
		failures := gateLog.accountingFailures(true, []string{provider}, representative, sel)
		if len(failures) != 1 || !strings.Contains(failures[0], missing) {
			t.Fatalf("the accounting reports %v, want exactly the missing case %q", failures, missing)
		}
		if failures := gateLog.accountingFailures(false, []string{provider}, representative, sel); len(failures) != 0 {
			t.Fatalf("the baseline posture failed an incomplete roster: %v", failures)
		}
	})

	t.Run("accounting_reports_a_skipped_case", func(t *testing.T) {
		gateLog = newGateRecorder()
		if err := gateLog.record(rowFor(t, caseAC02PerStatementTimeout, outcomeSkipped)); err != nil {
			t.Fatalf("recording the skipped case failed: %v", err)
		}
		failures := gateLog.accountingFailures(true, []string{provider}, representative, stageSelection{core: true})
		if !slices.ContainsFunc(failures, func(failure string) bool {
			return strings.Contains(failure, caseAC02PerStatementTimeout) && strings.Contains(failure, "skipped")
		}) {
			t.Fatalf("the accounting did not report the skipped case %q: %v", caseAC02PerStatementTimeout, failures)
		}
	})

	t.Run("accounting_reports_a_failed_case", func(t *testing.T) {
		gateLog = newGateRecorder()
		if err := gateLog.record(rowFor(t, caseAC03NumericBoundaries, outcomeFailed)); err != nil {
			t.Fatalf("recording the failed case failed: %v", err)
		}
		failures := gateLog.accountingFailures(true, []string{provider}, representative, stageSelection{core: true})
		if !slices.ContainsFunc(failures, func(failure string) bool {
			return strings.Contains(failure, caseAC03NumericBoundaries) && strings.Contains(failure, "failed")
		}) {
			t.Fatalf("the accounting did not report the failed case %q: %v", caseAC03NumericBoundaries, failures)
		}
	})

	t.Run("accounting_reports_a_case_outside_the_selection", func(t *testing.T) {
		t.Setenv(envStage, stageNameCore)
		gateLog = newGateRecorder()
		err := gateLog.record(rowFor(t, caseAC06BulkParity, outcomePassed))
		if err == nil {
			t.Fatalf("the recorder accepted the shared case %q during a core run", caseAC06BulkParity)
		}
		if !strings.Contains(err.Error(), caseAC06BulkParity) || !strings.Contains(err.Error(), stageNameCore) {
			t.Fatalf("the out-of-selection rejection names neither the case nor the selected stage: %v", err)
		}
		sel, selErr := stageSelectionFromEnv()
		if selErr != nil {
			t.Fatalf("parsing the core stage selection failed: %v", selErr)
		}
		failures := gateLog.accountingFailures(true, []string{provider}, representative, sel)
		if !slices.ContainsFunc(failures, func(failure string) bool {
			return strings.Contains(failure, caseAC06BulkParity) && strings.Contains(failure, "rejected")
		}) {
			t.Fatalf("the accounting did not report the rejected case %q: %v", caseAC06BulkParity, failures)
		}
	})

	t.Run("summary_carries_stage_keys_and_skip_count", func(t *testing.T) {
		t.Setenv(envStage, stageNameCore)
		gateLog = newGateRecorder()
		for _, key := range []string{caseAC01ConstructionPerProvider, caseAC01NoFallbackOnUnavailable} {
			if err := gateLog.record(rowFor(t, key, outcomePassed)); err != nil {
				t.Fatalf("recording %q on %s failed: %v", key, provider, err)
			}
		}
		neo4jRow := func(key string, outcome caseOutcome) caseRow {
			row := rowFor(t, key, outcome)
			row.Provider = providerNeo4j
			return row
		}
		if err := gateLog.record(neo4jRow(caseAC01ConstructionPerProvider, outcomePassed)); err != nil {
			t.Fatalf("recording the %s pass failed: %v", providerNeo4j, err)
		}
		if err := gateLog.record(neo4jRow(caseAC01NoFallbackOnUnavailable, outcomeSkipped)); err != nil {
			t.Fatalf("recording the %s skip failed: %v", providerNeo4j, err)
		}

		dir := t.TempDir()
		sel, selErr := stageSelectionFromEnv()
		if selErr != nil {
			t.Fatalf("parsing the core stage selection failed: %v", selErr)
		}
		if err := gateLog.write(dir, []string{provider, providerNeo4j}, representative, sel, 0); err != nil {
			t.Fatalf("writing the summary under %q failed: %v", dir, err)
		}

		aggregate := readSummary(t, filepath.Join(dir, "summary.json"))
		if aggregate.ExitCode == nil || *aggregate.ExitCode != 0 {
			t.Fatalf("the aggregate summary records exit_code=%v, want a present zero", aggregate.ExitCode)
		}
		if aggregate.Stage != stageNameCore || aggregate.Representative != representative {
			t.Fatalf("the aggregate summary records stage=%q representative=%q, want %q and %q",
				aggregate.Stage, aggregate.Representative, stageNameCore, representative)
		}
		if aggregate.SkipCount != 1 {
			t.Fatalf("the aggregate summary records skip_count=%d, want 1", aggregate.SkipCount)
		}
		if len(aggregate.Rows) != 4 {
			t.Fatalf("the aggregate summary holds %d rows, want one per provider and case key (4)", len(aggregate.Rows))
		}
		seen := make(map[string]struct{}, len(aggregate.Rows))
		for _, row := range aggregate.Rows {
			seen[fmt.Sprintf("%s/%s", row.Provider, row.Case)] = struct{}{}
		}
		if len(seen) != len(aggregate.Rows) {
			t.Fatalf("the aggregate summary repeats a provider and case key: %d rows, %d unique keys", len(aggregate.Rows), len(seen))
		}

		perProvider := readSummary(t, filepath.Join(dir, provider, "summary.json"))
		if perProvider.ExitCode == nil || *perProvider.ExitCode != 0 {
			t.Fatalf("the %s summary records exit_code=%v, want a present zero: the Makefile guard reads this file", provider, perProvider.ExitCode)
		}
		if len(perProvider.Rows) != 2 {
			t.Fatalf("the %s summary holds %d rows, want its own 2", provider, len(perProvider.Rows))
		}
		if perProvider.Stage != stageNameCore || perProvider.Representative != representative {
			t.Fatalf("the %s summary records stage=%q representative=%q, want %q and %q",
				provider, perProvider.Stage, perProvider.Representative, stageNameCore, representative)
		}
		for _, row := range perProvider.Rows {
			if row.Provider != provider {
				t.Fatalf("the %s summary holds a row for provider %s", provider, row.Provider)
			}
		}
	})
}
