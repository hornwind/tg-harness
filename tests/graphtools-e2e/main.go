// Command graphtools-e2e drives all nine graphtools tools through their real
// Call entry point against a fresh Memgraph container and the real model,
// embedder, and reranker, and writes a committed evidence record per run.
//
// It is a standalone verification command, not a test: go test ./... never
// runs it. Invoke it from the repository root with
//
//	go run ./tests/graphtools-e2e/
//
// or through the Makefile target that owns the container lifecycle.
//
// Stdout is the run record: fixed PASS/FAIL/FLAG/SKIP/OBS keys per scenario and
// one final RESULT line. Scenario names, their order, verdict keys, and the
// RESULT format are stable; durations, UUIDs, counts, cluster labels, and
// margins are volatile and appear only on OBS lines. Library logging goes to
// stderr and is not silenced.
//
// Exit code is 0 only when RESULT outcome=passed. A contract failure, an
// ingestion-insufficient abort, a preflight abort, a security failure, or a
// relevance failure under --strict-relevance all exit 1.
package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/ai/rerankers"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/neo4j/neo4j-go-driver/v5/neo4j"
)

const (
	defaultConfigPath  = "bin/config-agent.yaml"
	defaultEvidenceDir = "features/graphtools-testsuite/evidence"
	defaultBoltURI     = "bolt://127.0.0.1:7687"

	// SEC-5: tmpBoltDir is the overridden dbPath inside the gitignored temporary directory,
	// tree, created at run start, removed on every exit path.
	tmpBoltDir = "./bin/tmpbolt"

	// runDirLayout is the UTC timestamp naming one run's evidence directory.
	runDirLayout = "20060102T150405Z"
)

type options struct {
	ConfigPath      string
	EvidenceDir     string
	StrictRelevance bool
	KeepData        bool
	ScenarioFilter  []string
	InjectFailure   string
	ChatSelection   string
	CorpusSelection string
	BoltURI         string
}

// scenario is one named check in the ordered table. run returns an error for a
// failed check; relevance verdicts and measurements are appended to r.observations.
type scenario struct {
	name string
	run  func(ctx context.Context, r *run) error
}

// scenarioTable is the ordered roster. TASK-001 shipped it empty; the four
// TASK-009 contract entries below are the first landed rows, and TASK-010,
// 011, 013, 016, 019 append their entries additively after them (INDEX erratum
// E7 serializes those edits; E27 approves the roster-pin entry).
//
// PURITY CONSTRAINT: scenarioTable is called at Step 2b, before configuration,
// assembly, and preflight, so it must only CONSTRUCT closures. It must not read
// r's stack, fixture, or traffic fields at build time, and must perform no I/O.
// Those fields are nil until later steps fill them; a scenario body may read
// them when it RUNS, not when the table is built.
//
// The hook stubs still abort at Step 6 until their owning tasks land, so this
// roster can never print RESULT outcome=passed by accident.
func scenarioTable(r *run) []scenario {
	return []scenario{
		{name: "contract-scope-guard", run: runContractScopeGuard},
		{name: "contract-arg-validation", run: runContractArgValidation},
		{name: "contract-schema-presence", run: runContractSchemaPresence},
		{name: "contract-no-model-call", run: runContractNoModelCall},
		{name: "ingest-submit", run: runIngestSubmit},
		{name: "ingest-drain", run: runIngestDrain},
		{name: "ingest-extraction-gate", run: runIngestExtractionGate},
		{name: "ingest-episodes-listing", run: runIngestEpisodesListing},
		{name: "ingest-db-verify", run: runIngestDBVerify},
		{name: "ingest-cross-scope", run: runIngestCrossScope},
		{name: scenarioNameSearchRetrieval, run: scenarioSearchRetrieval},
		{name: scenarioNameSearchNonEmptiness, run: scenarioSearchNonEmptiness},
		{name: scenarioNameSearchDivergence, run: scenarioSearchQueryDivergence},
		{name: scenarioNameMutateTriplet, run: scenarioMutateTriplet},
		{name: scenarioNameMutateEdgeDelete, run: scenarioMutateEdgeDelete},
		{name: scenarioNameMutateNodeDelete, run: scenarioMutateNodeDelete},
		{name: scenarioNameMutateEpisodeDelete, run: scenarioMutateEpisodeDelete},
		{name: scenarioNameMutateEpisodeLimits, run: scenarioMutateEpisodeLimits},
		{name: scenarioNameMutatePostDeleteSearch, run: scenarioMutatePostDeleteSearch},
		{name: scenarioNameRosterPin, run: scenarioRosterPin},
	}
}

type Tier string

const (
	TierContract  Tier = "contract"
	TierRelevance Tier = "relevance"
)

type Verdict string

const (
	VerdictPass          Verdict = "pass"
	VerdictFail          Verdict = "fail"
	VerdictFlagged       Verdict = "flagged"
	VerdictNotApplicable Verdict = "not-applicable"
)

// Observation is one scenario's recorded outcome. Values carries measured
// values only (counts, durations, cluster labels, deciding key, rank gaps,
// channel extrema). Every value MUST be a single token with no whitespace;
// free text belongs in Reason. Keys are printed in lexicographic order.
type Observation struct {
	Scenario string
	Tier     Tier
	Verdict  Verdict
	Reason   string
	Values   map[string]string
}

type Outcome string

const (
	OutcomePassed                Outcome = "passed"
	OutcomeContractFailure       Outcome = "contract-failure"
	OutcomeRelevanceFailure      Outcome = "relevance-failure"
	OutcomeIngestionInsufficient Outcome = "ingestion-insufficient"
	OutcomePreflightAbort        Outcome = "preflight-abort"
	OutcomeSecurityFailure       Outcome = "security-failure"
)

type abortKind string

const (
	abortNone                  abortKind = ""
	abortPreflight             abortKind = "preflight"
	abortIngestionInsufficient abortKind = "ingestion-insufficient"
	abortSecurity              abortKind = "security"
)

type runSummary struct {
	Total            int
	ContractFailed   int
	RelevanceFlagged int
	NotApplicable    int
	Abort            abortKind
}

type cleanupStep struct {
	name string
	fn   func() error
}

type run struct {
	opts         options
	observations []Observation
	cleanups     []cleanupStep
	runDir       string
	abort        abortKind
	tee          *stdoutTee

	// Frozen INDEX R6 fields, written by loadAndOverrideConfig (TASK-002)
	// and read by TASK-005/007/017 without re-declaring them. secrets is the
	// pre-override needle set: never serialized, printed, or logged, and
	// only its Labels (class names) are reportable. provenance holds only
	// redacted values. cfg is the loaded, overridden pointer — the same
	// pointer InitConfig installed as the global singleton, never a copy.
	secrets    secretSet
	provenance configProvenance
	cfg        *config.Config

	// filtered is true when --scenarios / GRAPHTEST_SCENARIOS named a subset.
	// TASK-019 reads it to apply the roster-pin exemption (a filtered run is
	// exempt; an unfiltered run is pinned). Set once in main Step 8.
	filtered bool

	// stack, fixture, and trafficLog are TASK-007's to construct inside
	// preflight; the fields are declared ahead of that task under their
	// pinned names so the TASK-009 scenarios compile against them. They stay
	// nil until preflight fills them, and the scenario table runs only after
	// preflight succeeds, so no scenario can dereference them early.
	stack      *stack
	fixture    *fixture
	trafficLog *trafficLog

	// chatTransport and rerankTransport are the two recording transports
	// (TASK-004's types) feeding every HTTP seam: the preflight probes, the
	// assembled chat and reranker clients, and both directions of the traffic
	// log. Declared and constructed exactly once by preflight; assembly.go
	// receives them as parameters and never constructs its own pair.
	chatTransport   http.RoundTripper
	rerankTransport http.RoundTripper

	// envelopeLog is every tool Call's verbatim envelope capture (FR-18),
	// introduced by TASK-009 (E26). It is initialized at run construction
	// because scenarios reach calls only through callTool, which records
	// here; TASK-017 writes snapshot() into the evidence record.
	envelopeLog *envelopeSink

	// ingest is the write path's shared output (TASK-010): the accepted
	// episode map in fixture order, the drain records, and the per-episode
	// extraction gate counts. TASK-011 consumes episodes and order;
	// TASK-013 the episodes/extraction maps and bikeChainWearPresent;
	// TASK-016 the same maps (INDEX R1/R4). Nil until ingest-submit runs.
	ingest *ingestionState

	// searchRound is the retrieval round's shared output (TASK-013): the
	// selected chat identifier, every query-through-tool pool retained verbatim,
	// the per-tool row counts the round invariants consume, and the per-query
	// row-UUID unions the divergence check reads. TASK-017 writes the pools into
	// the evidence record. Nil until search-retrieval runs.
	searchRound *searchRoundState

	// mutationState is the mutation phase's working set (TASK-016): the two
	// deletion episodes, the disposable and anchor triplets, and the fact and
	// node UUIDs the post-delete absence checks exclude. TASK-017 reads it for
	// the evidence record. Initialized at run construction, before the
	// scenario table is built, so no mutation scenario can see a nil pointer.
	mutationState *mutateState

	// stdoutRecord is the complete captured stdout (TASK-017): main stores
	// tee.stop()'s bytes here so the finalize step can write, scan, and embed
	// the verbatim record including the RESULT line.
	stdoutRecord []byte

	// scanOutcome is the credential scan's accumulated result (TASK-017),
	// written by writeEvidence and completed by finalizeStdoutEvidence. It
	// carries needle labels, artifact names, and remediation paths only —
	// never a needle value.
	scanOutcome *scanOutcome
}

func (r *run) registerCleanup(name string, fn func() error) {
	r.cleanups = append(r.cleanups, cleanupStep{name: name, fn: fn})
}

// runCleanups executes registered steps in reverse registration order. A
// failing step is collected, never allowed to skip a later step (FR-16, FR-17).
func (r *run) runCleanups() []error {
	var errs []error
	for _, step := range slices.Backward(r.cleanups) {
		if err := step.fn(); err != nil {
			errs = append(errs, fmt.Errorf("cleanup %s failed: %w", step.name, err))
		}
	}
	return errs
}

// addObservation is the ONLY append seam for observations. It validates the
// frozen single-token Values constraint before appending, so a multi-word
// value can never reach the OBS line and break the record's diffability.
// Scenarios in every later batch append through this method, never by
// touching r.observations directly.
func (r *run) addObservation(o Observation) error {
	if err := validateObservation(o); err != nil {
		return err
	}
	r.observations = append(r.observations, o)
	return nil
}

// validateObservation is the enforcement point: it rejects any Values entry
// whose value contains whitespace, and any empty Scenario name. Reason is
// free text and is not constrained.
func validateObservation(o Observation) error {
	if o.Scenario == "" {
		return fmt.Errorf("validate observation: the Scenario name is empty; set it to the scenario that produced the observation and rerun")
	}
	for k, v := range o.Values {
		if strings.ContainsFunc(v, unicode.IsSpace) {
			return fmt.Errorf("validate observation: Values[%q]=%q contains whitespace; OBS values must be single tokens, put free text in Reason and rerun", k, v)
		}
	}
	return nil
}

// filterScenarios returns the entries whose name is in names, preserving table
// order. An empty names slice returns all entries. This is the seam
// TestScenarioFilterZeroMatchAborts exercises: main aborts nonzero when
// names is non-empty and the result is empty.
func filterScenarios(all []scenario, names []string) []scenario {
	if len(names) == 0 {
		return all
	}
	want := make(map[string]bool, len(names))
	for _, n := range names {
		want[n] = true
	}
	var out []scenario
	for _, sc := range all {
		if want[sc.name] {
			out = append(out, sc)
		}
	}
	return out
}

// selectScenarios applies the parsed filter to the roster. A non-empty filter
// that matches nothing is the zero-match abort of main Step 2b: it returns an
// error so the command exits nonzero before any setup, because a zero-match
// filter would otherwise produce a vacuous green run.
func selectScenarios(all []scenario, names []string) ([]scenario, error) {
	selected := filterScenarios(all, names)
	if len(names) > 0 && len(selected) == 0 {
		return nil, zeroMatchFilterError(names, all)
	}
	return selected, nil
}

// zeroMatchFilterError names the operation context, the offending filter
// value, and every available scenario name as the recovery clause.
func zeroMatchFilterError(names []string, all []scenario) error {
	available := "none are registered in this build"
	if len(all) > 0 {
		roster := make([]string, 0, len(all))
		for _, sc := range all {
			roster = append(roster, sc.name)
		}
		available = strings.Join(roster, ",")
	}
	return fmt.Errorf(
		"scenario filter %q matched no scenario; available scenarios: %s; pass one or more of the listed names via --scenarios or GRAPHTEST_SCENARIOS, or clear the option to run all scenarios, and rerun",
		strings.Join(names, ","), available)
}

// parseOptions resolves flag-over-env-over-default for every frozen knob and
// validates the chat enum and the filter shape. It returns an error whose text
// names the operation, the offending option and value, and a recovery clause.
func parseOptions(args []string, getenv func(string) string) (options, error) {
	fs := flag.NewFlagSet("graphtools-e2e", flag.ContinueOnError)
	configPath := fs.String("config-path", defaultConfigPath, "path to the deployed agent configuration file (env GRAPHTEST_CONFIG)")
	evidenceDir := fs.String("evidence-dir", defaultEvidenceDir, "directory that receives one evidence record per run (env GRAPHTEST_EVIDENCE_DIR)")
	strictRelevance := fs.Bool("strict-relevance", false, "exit nonzero when relevance verdicts are flagged (env GRAPHTEST_STRICT_RELEVANCE)")
	keepData := fs.Bool("keep-data", false, "preserve the graph data and indexes after the run for inspection; skips the teardown wipe and emptiness assertion (env GRAPHTEST_KEEP_DATA)")
	scenarios := fs.String("scenarios", "", "comma-separated scenario names to run; empty runs all of them (env GRAPHTEST_SCENARIOS)")
	injectFailure := fs.String("inject-failure", "", "fixture query ID whose search is forced to fail; empty injects none (env GRAPHTEST_INJECT_FAILURE)")
	chat := fs.String("chat", "primary", "chat under test: primary or secondary (env GRAPHTEST_CHAT)")
	corpus := fs.String("corpus", "original", "corpus under test: original, english, or temporal (env GRAPHTEST_CORPUS)")
	boltURI := fs.String("bolt-uri", defaultBoltURI, "bolt target for the verification run (env GRAPHTEST_BOLT_URI)")

	if err := fs.Parse(args); err != nil {
		return options{}, fmt.Errorf("parse options: %w; run with --help to see the accepted flags and rerun", err)
	}

	set := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })

	optConfigPath := *configPath
	if !set["config-path"] {
		if v := getenv("GRAPHTEST_CONFIG"); v != "" {
			optConfigPath = v
		}
	}
	optEvidenceDir := *evidenceDir
	if !set["evidence-dir"] {
		if v := getenv("GRAPHTEST_EVIDENCE_DIR"); v != "" {
			optEvidenceDir = v
		}
	}
	optStrict := *strictRelevance
	if !set["strict-relevance"] {
		if v := getenv("GRAPHTEST_STRICT_RELEVANCE"); v != "" {
			b, err := strconv.ParseBool(v)
			if err != nil {
				return options{}, fmt.Errorf("parse options: GRAPHTEST_STRICT_RELEVANCE value %q is not a boolean; pass true or false and rerun", v)
			}
			optStrict = b
		}
	}
	optKeepData := *keepData
	if !set["keep-data"] {
		if v := getenv("GRAPHTEST_KEEP_DATA"); v != "" {
			b, err := strconv.ParseBool(v)
			if err != nil {
				return options{}, fmt.Errorf("parse options: GRAPHTEST_KEEP_DATA value %q is not a boolean; pass true or false and rerun", v)
			}
			optKeepData = b
		}
	}
	optScenarios := *scenarios
	if !set["scenarios"] {
		if v := getenv("GRAPHTEST_SCENARIOS"); v != "" {
			optScenarios = v
		}
	}
	optInject := *injectFailure
	if !set["inject-failure"] {
		if v := getenv("GRAPHTEST_INJECT_FAILURE"); v != "" {
			optInject = v
		}
	}
	optChat := *chat
	if !set["chat"] {
		if v := getenv("GRAPHTEST_CHAT"); v != "" {
			optChat = v
		}
	}
	optCorpus := *corpus
	if !set["corpus"] {
		if v := getenv("GRAPHTEST_CORPUS"); v != "" {
			optCorpus = v
		}
	}
	optBoltURI := *boltURI
	if !set["bolt-uri"] {
		if v := getenv("GRAPHTEST_BOLT_URI"); v != "" {
			optBoltURI = v
		}
	}

	if optChat != "primary" && optChat != "secondary" {
		return options{}, fmt.Errorf("validate chat selection: --chat (GRAPHTEST_CHAT) accepts only primary or secondary, got %q; pass --chat primary or --chat secondary and rerun", optChat)
	}
	if optCorpus != "original" && optCorpus != "english" && optCorpus != "temporal" {
		return options{}, fmt.Errorf("validate corpus selection: --corpus (GRAPHTEST_CORPUS) accepts only original, english, or temporal, got %q; pass --corpus original, --corpus english, or --corpus temporal and rerun", optCorpus)
	}

	var filter []string
	for part := range strings.SplitSeq(optScenarios, ",") {
		if part = strings.TrimSpace(part); part != "" {
			filter = append(filter, part)
		}
	}

	if strings.ContainsFunc(optInject, unicode.IsSpace) {
		return options{}, fmt.Errorf("validate inject-failure: --inject-failure must be a single fixture query ID with no whitespace, got %q; pass exactly one ID such as q01 and rerun", optInject)
	}

	return options{
		ConfigPath:      optConfigPath,
		EvidenceDir:     optEvidenceDir,
		StrictRelevance: optStrict,
		KeepData:        optKeepData,
		ScenarioFilter:  filter,
		InjectFailure:   optInject,
		ChatSelection:   optChat,
		CorpusSelection: optCorpus,
		BoltURI:         optBoltURI,
	}, nil
}

// stdoutTee captures everything written to stdout, including the production
// loader's own fmt.Println, so the evidence record is verbatim (FR-18).
type stdoutTee struct {
	original *os.File
	pipeR    *os.File
	pipeW    *os.File
	buf      bytes.Buffer
	done     chan struct{}
	stopped  bool
}

func startStdoutTee() (*stdoutTee, error) {
	pipeR, pipeW, err := os.Pipe()
	if err != nil {
		return nil, fmt.Errorf("capture stdout: could not create the capture pipe: %v; check the process file-descriptor limit and rerun", err)
	}
	t := &stdoutTee{
		original: os.Stdout,
		pipeR:    pipeR,
		pipeW:    pipeW,
		done:     make(chan struct{}),
	}
	os.Stdout = pipeW
	go func() {
		_, _ = io.Copy(io.MultiWriter(t.original, &t.buf), t.pipeR)
		close(t.done)
	}()
	return t, nil
}

// stop restores os.Stdout, closes the write-end, waits for the drain, and
// returns the captured bytes.
//
// It is IDEMPOTENT: a second call returns the same bytes without re-closing
// the pipe or re-waiting. The stopped field guards it.
//
// CRITICAL Go semantics: a deferred stop() does NOT run on os.Exit. Every exit
// path after startStdoutTee must call stop() EXPLICITLY before os.Exit, or
// everything printed into the pipe is lost — including the missing-config
// abort line, which is the spec's headline acceptance for task 1.1. The
// deferred call in main is only a panic-path safety net; because stop is
// idempotent, the explicit call plus the defer is safe.
func (t *stdoutTee) stop() []byte {
	if t.stopped {
		return t.buf.Bytes()
	}
	t.stopped = true
	os.Stdout = t.original
	_ = t.pipeW.Close() // EOF for the copying goroutine
	<-t.done            // wait for the drain; happens-before the buffer read
	_ = t.pipeR.Close()
	return t.buf.Bytes()
}

// missingConfigError builds the three-part abort error for an absent config
// file: the operation context, the resolved absolute path, and a recovery
// clause. This is the seam TestMissingConfigAbortLineIsEmitted exercises.
func missingConfigError(path string) error {
	return fmt.Errorf("configuration file %q does not exist; point --config-path or GRAPHTEST_CONFIG at the deployed agent file (default bin/config-agent.yaml) and rerun", path)
}

// runScenario executes one scenario with panic recovery at the boundary. A
// panic becomes a contract-tier failure so the run continues (Edge Cases).
func runScenario(ctx context.Context, r *run, sc scenario) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("scenario %q panicked: %v; this is a harness defect, inspect the scenario body and rerun", sc.name, p)
		}
	}()
	return sc.run(ctx, r)
}

// runOneScenario executes one table entry, prints its scenario line and the
// record lines for the observations it appended, and continues on failure.
// The returned error of a scenario is its contract-tier failure: main records
// it as a VerdictFail observation so it reaches the exit decision even though
// the loop never breaks.
func runOneScenario(ctx context.Context, r *run, sc scenario) {
	start := len(r.observations)
	err := runScenario(ctx, r, sc)
	if err != nil {
		fmt.Printf("FAIL %s: %v\n", sc.name, err)
		recErr := r.addObservation(Observation{
			Scenario: sc.name,
			Tier:     TierContract,
			Verdict:  VerdictFail,
			Reason:   err.Error(),
		})
		if recErr != nil {
			fmt.Printf("FAIL %s: could not record the failure observation: %v\n", sc.name, recErr)
		}
	} else {
		fmt.Printf("PASS %s\n", sc.name)
	}
	for _, o := range r.observations[start:] {
		printObservation(o)
	}
}

// printObservation emits the per-observation record lines: FLAG or SKIP for
// the verdicts that carry a reason, and one OBS line with the single-token
// values in lexicographic key order. A contract failure surfaces as the
// scenario-level FAIL line, not here.
func printObservation(o Observation) {
	switch o.Verdict {
	case VerdictFlagged:
		fmt.Printf("FLAG %s: %s\n", o.Scenario, o.Reason)
	case VerdictNotApplicable:
		fmt.Printf("SKIP %s: %s\n", o.Scenario, o.Reason)
	}
	if len(o.Values) == 0 {
		return
	}
	keys := make([]string, 0, len(o.Values))
	for k := range o.Values {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%s=%s", k, o.Values[k]))
	}
	fmt.Printf("OBS  %s: %s\n", o.Scenario, strings.Join(parts, " "))
}

// summarize projects the observation list into the frozen counters.
// Total counts EVERY observation, including not-applicable ones. The three
// verdict counters are mutually exclusive: a not-applicable observation is
// neither a contract failure nor a relevance flag.
//
// IMPLEMENTED IN TASK-001 (ratified E16). This is not a stub.
func summarize(obs []Observation, abort abortKind) runSummary {
	s := runSummary{Total: len(obs), Abort: abort}
	for _, o := range obs {
		switch {
		case o.Verdict == VerdictNotApplicable:
			s.NotApplicable++
		case o.Tier == TierContract && o.Verdict == VerdictFail:
			s.ContractFailed++
		case o.Tier == TierRelevance && o.Verdict == VerdictFlagged:
			s.RelevanceFlagged++
		}
	}
	return s
}

// decideOutcome applies the frozen precedence table and returns the label and
// the process exit code. Exit is 0 only for OutcomePassed.
//
// IMPLEMENTED IN TASK-001 (ratified E16). This is not a stub. A placeholder
// returning ("", 0) would let an abort run exit 0 with an empty label — a
// vacuous green that defeats the no-passed review item. TASK-014 owns the
// policy TESTS and verifies the relevance-count wiring; it does not own this
// body and must not change the signature, the labels, or the precedence.
func decideOutcome(s runSummary, strictRelevance bool) (Outcome, int) {
	switch {
	case s.Abort == abortSecurity:
		return OutcomeSecurityFailure, 1
	case s.Abort == abortPreflight:
		return OutcomePreflightAbort, 1
	case s.Abort == abortIngestionInsufficient:
		return OutcomeIngestionInsufficient, 1
	case s.ContractFailed > 0:
		return OutcomeContractFailure, 1
	case strictRelevance && s.RelevanceFlagged > 0:
		return OutcomeRelevanceFailure, 1
	default:
		return OutcomePassed, 0
	}
}

// printResult emits the frozen RESULT line. Keys and their order never change.
// failed= counts exit-affecting failures under the current policy.
func printResult(w io.Writer, outcome Outcome, s runSummary, strictRelevance bool) {
	failed := s.ContractFailed
	if strictRelevance {
		failed += s.RelevanceFlagged
	}
	fmt.Fprintf(w, "RESULT outcome=%s failed=%d total=%d contract_failed=%d relevance_flagged=%d not_applicable=%d\n",
		outcome, failed, s.Total, s.ContractFailed, s.RelevanceFlagged, s.NotApplicable)
}

func main() {
	// EXIT RULE (F1): a defer does NOT run on os.Exit. After Step 2 installs the
	// tee, EVERY exit path must call tee.stop() EXPLICITLY before os.Exit, or the
	// printed line never reaches the terminal. stop() is idempotent, so the
	// Step 2 defer is a panic-path net only and double-stopping is safe.

	// Step 1: parse options. The tee is not installed yet, so stderr is the
	// only correct stream for this abort.
	opts, err := parseOptions(os.Args[1:], os.Getenv)
	if err != nil {
		// --help and -h already printed the usage; exit cleanly with no
		// FAIL line. The tee does not exist yet at Step 1, so there is
		// nothing to drain before exiting.
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintf(os.Stderr, "FAIL parse: %v\n", err)
		os.Exit(1)
	}

	// Step 2: install the stdout tee; the deferred stop is a panic net only.
	tee, err := startStdoutTee()
	if err != nil {
		fmt.Fprintf(os.Stderr, "FAIL stdout-tee: %v\n", err)
		os.Exit(1)
	}
	defer func() { _ = tee.stop() }()

	r := &run{opts: opts, tee: tee, envelopeLog: &envelopeSink{}, mutationState: &mutateState{}}
	ctx := context.TODO()

	// Step 2b: validate the scenario filter against the roster BEFORE any
	// setup, so a bad filter fails fast and the check stays offline.
	all := scenarioTable(r)
	selected, err := selectScenarios(all, opts.ScenarioFilter)
	if err != nil {
		fmt.Printf("FAIL scenario-filter: %v\n", err)
		_ = tee.stop()
		os.Exit(1)
	}

	// Step 3: stat the configuration ourselves; the production loader silently
	// falls back to defaults when no explicit path is set. No evidence run
	// directory exists yet, so this abort is stdout-only by design.
	absConfig, err := filepath.Abs(opts.ConfigPath)
	if err != nil {
		fmt.Printf("FAIL load-config: could not resolve configuration path %q: %v; pass an absolute or repository-relative path and rerun\n", opts.ConfigPath, err)
		_ = tee.stop()
		os.Exit(1)
	}
	if _, err := os.Stat(absConfig); err != nil {
		fmt.Printf("FAIL load-config: %v\n", missingConfigError(absConfig))
		_ = tee.stop()
		os.Exit(1)
	}

	// Step 4: create the evidence run directory before preflight, so an
	// aborted preflight still produces a record. A run that cannot record is
	// not a run.
	r.runDir = filepath.Join(opts.EvidenceDir, time.Now().UTC().Format(runDirLayout))
	if err := os.MkdirAll(r.runDir, 0o755); err != nil {
		fmt.Printf("FAIL evidence-dir: could not create evidence run directory %q: %v; check that %q is writable and rerun\n", r.runDir, err, opts.EvidenceDir)
		_ = tee.stop()
		os.Exit(1)
	}

	// Step 5: create the temporary bbolt directory and register its removal in the SAME step,
	// so no later abort can leak the directory (SEC-5). os.RemoveAll returns
	// nil for a missing path, so the cleanup is idempotent.
	if err := os.MkdirAll(tmpBoltDir, 0o755); err != nil {
		fmt.Printf("FAIL tmpbolt-dir: could not create the temporary bbolt directory %q: %v; check permissions under bin/ and rerun\n", tmpBoltDir, err)
		_ = tee.stop()
		os.Exit(1)
	}
	r.registerCleanup("tmpbolt-dir", func() error {
		return os.RemoveAll(tmpBoltDir)
	})

	// Steps 6-8: configuration, preflight, then the scenario table. Any
	// dependency abort skips the table and lands on the Step 9 ordering.
	if err := loadAndOverrideConfig(ctx, r); err != nil {
		r.abort = abortPreflight
		fmt.Printf("FAIL load-config: %v\n", err)
	} else if err := preflight(ctx, r); err != nil {
		r.abort = abortPreflight
		fmt.Printf("FAIL preflight: %v\n", err)
	} else {
		// Step 8: reuse the Step 2b selection; the zero-match case already
		// aborted there. filtered is set once here; TASK-019 reads it for the
		// roster-pin exemption and never re-derives it.
		r.filtered = len(opts.ScenarioFilter) > 0
		for _, sc := range selected {
			runOneScenario(ctx, r, sc)
		}
	}

	// Step 9 (ADJUDICATED lifecycle order): teardown FIRST, then cleanups, then
	// evidence. Teardown closes the repository last (FR-17); only after it
	// returns may runCleanups remove the temporary bbolt directory. Each step's failure is
	// recorded without skipping the later steps.
	if err := teardown(ctx, r); err != nil {
		fmt.Printf("FAIL teardown: %v\n", err)
	}
	for _, cerr := range r.runCleanups() {
		fmt.Printf("FAIL cleanup: %v\n", cerr)
	}
	if err := writeEvidence(ctx, r); err != nil {
		fmt.Printf("FAIL write-evidence: %v\n", err)
	}

	// Step 10: summarize, decide, print, drain, finalize the evidence record,
	// exit. The finalize error MUST override the exit code (TASK-017 R2): a
	// credential hit discovered only after the RESULT line printed would
	// otherwise exit 0, the exact false green the scan exists to prevent.
	s := summarize(r.observations, r.abort)
	outcome, code := decideOutcome(s, opts.StrictRelevance)
	printResult(os.Stdout, outcome, s, opts.StrictRelevance)
	r.stdoutRecord = tee.stop()
	if err := finalizeStdoutEvidence(ctx, r); err != nil {
		fmt.Fprintf(os.Stderr, "FAIL security-scan: %v\n", err)
		code = 1
	}
	os.Exit(code)
}

func loadAndOverrideConfig(ctx context.Context, r *run) error {
	if r.opts.ConfigPath == "" {
		return fmt.Errorf("load configuration: the configuration path is empty; the TASK-002 loader consumes the TASK-001 parsed options, so pass --config-path or GRAPHTEST_CONFIG pointing at the deployed agent file and rerun")
	}
	beforeMod, beforeHash, err := configFileFingerprint(r.opts.ConfigPath)
	if err != nil {
		return err
	}
	cfg, err := loadConfigFile(r.opts.ConfigPath)
	if err != nil {
		return err
	}
	// The needle set is the PRE-override deployed secrets: override row 3
	// empties the bolt password, and an empty needle would match every
	// artifact in the TASK-017 credential scan.
	r.secrets = captureSecrets(cfg)
	records := applyOverrides(cfg, r.opts.BoltURI)
	r.provenance = buildConfigProvenance(cfg, records, beforeHash)
	// The same pointer InitConfig installed: mutating it in place is what
	// keeps later consumers (agent pool options) config-derived.
	r.cfg = cfg
	afterMod, afterHash, err := configFileFingerprint(r.opts.ConfigPath)
	if err != nil {
		return fmt.Errorf("read-only proof: the configuration file %q could not be re-fingerprinted after loading: %v; the run must not proceed without proving the file unchanged, check the file and rerun", r.opts.ConfigPath, err)
	}
	if !afterMod.Equal(beforeMod) || afterHash != beforeHash {
		return fmt.Errorf("read-only proof: the configuration file %q changed during the load (modification time or content hash differs); the harness must never write the deployed configuration, restore the file and rerun", r.opts.ConfigPath)
	}
	return nil
}

// preflight is the FROZEN TASK-001 hook (contract 5 hook table): it takes the
// run state and returns only an error. It runs every dependency gate before
// any scenario, builds the stack through TASK-005's assembleStack, and stores
// it on the run state. It never returns the stack and never calls os.Exit:
// main's Step 7 owns the abort kind, the FAIL line, and the exit decision, and
// the evidence record already started before this call.
func preflight(ctx context.Context, r *run) error {
	// Entry guard: the effective configuration must already be on the run
	// state, because main runs loadAndOverrideConfig (Step 6) before this
	// hook (Step 7). It also keeps the frozen TASK-001 hook contract testable
	// — a hook invoked on a bare run must return an error, never panic.
	if r.cfg == nil {
		return fmt.Errorf(
			"preflight (TASK-007) found no effective configuration on the run state: the loadAndOverrideConfig hook must run first; this is a lifecycle-order defect, not a configuration problem, check that main runs Step 6 before Step 7")
	}
	g := r.cfg.GetGraphMemoryConfig()

	// Step 0: the recording infrastructure, before any gate that could make a
	// network call. One shared traffic log carries both directions, which is
	// what the evidence writer filters on. This is the only construction site.
	r.trafficLog = &trafficLog{}
	r.chatTransport = newRecordingTransport(nil, r.trafficLog, directionChat)
	r.rerankTransport = newRecordingTransport(nil, r.trafficLog, directionReranker)

	// Step 0b: the ONE runtime corpus load. The selection registry binds the
	// chosen name to its data file and validation profile; the load is a local
	// file read with strict validation, so it is the cheapest gate and aborts
	// before any database, embedder, reranker, or model contact. The registry
	// paths are repo-root-relative because the command runs from the repository
	// root; go test resolves its own package-relative paths instead.
	sel, err := resolveCorpus(r.opts.CorpusSelection)
	if err != nil {
		return err
	}
	f, err := loadCorpus(sel.path, sel.profile)
	if err != nil {
		return err
	}
	r.fixture = f

	// Step 1: configuration validity. The accessor is used, not the raw
	// field: an empty database_backend resolves to falkordb, so a raw
	// comparison would let an omitted provider through.
	if !g.Enabled {
		return fmt.Errorf("graph_memory.enabled is false; the verification run drives graph memory end to end, enable the graph_memory section in the deployed configuration and rerun")
	}
	if g.ResolvedDatabaseBackend() != config.GraphMemoryBackendMemgraph {
		return fmt.Errorf(
			"graph_memory.database_backend resolves to %q; this verification run targets Memgraph only, set database_backend: memgraph in the deployed configuration and rerun",
			g.ResolvedDatabaseBackend())
	}

	// Step 1b: extraction-mode corpus scope. The English fixture's profile
	// validation has already established every episode's language, so this
	// check keys on the selection and must run before any database contact.
	if err := checkExtractionModeScope(g, r.opts.CorpusSelection); err != nil {
		return err
	}

	// Step 2: the verification connection and its reachability. Both-empty
	// credentials select no authentication, which is what the override set
	// installed for the throwaway container.
	driver, err := openVerificationDriver(ctx, g.Bolt)
	if err != nil {
		return err
	}
	// From here until the stack is stored on the run state, every abort path
	// must close the driver here: preflight owns it until the teardown hook
	// takes over, and a leaked driver holds connections past the abort. Once
	// the stack is stored, the teardown hook owns the close; no cleanup step
	// is registered for it because main runs cleanups AND teardown on every
	// path and the driver would be closed twice.
	stackStored := false
	defer func() {
		if !stackStored {
			_ = driver.Close(ctx)
		}
	}()
	if err := driver.VerifyConnectivity(ctx); err != nil {
		return fmt.Errorf(
			"the Memgraph database at %s is unreachable: %v; start the throwaway container with 'docker compose -f deployments/graphmemory/compose.yaml --profile memgraph up -d' and rerun",
			g.Bolt.URI, err)
	}

	// Step 3: the unified emptiness predicate, BEFORE any write. Either half
	// refusing aborts the run; the predicate itself reports the observable
	// cause-neutrally, and THIS call site supplies the preflight diagnosis.
	st, err := readGraphState(ctx, driver, verificationDatabaseName(g))
	if err != nil {
		return fmt.Errorf(
			"observing the target at %s failed: %v; a failed observation must never be treated as an empty database, check the bolt target and the container, and rerun",
			g.Bolt.URI, err)
	}
	if err := evaluateEmptiness(st); err != nil {
		if st.NodeCount > 0 {
			return fmt.Errorf(
				"preflight refuses the target at %s (database %q): %v; a base with data is not this run's. Point --bolt-uri / GRAPHTEST_BOLT_URI at the throwaway container, or destroy that container and its volume and start fresh; never run against a populated base",
				g.Bolt.URI, verificationDatabaseName(g), err)
		}
		return fmt.Errorf(
			"preflight refuses the target at %s (database %q): %v; zero nodes with surviving graph-memory text indexes is an EMPTIED DEPLOYED BASE, not a throwaway container: a deployed base keeps its schema after its data is dropped. Destroy the throwaway container and its volume and start fresh; never wipe a deployed base",
			g.Bolt.URI, verificationDatabaseName(g), err)
	}

	// Step 4: embedder reachability and sanity. The probe registry is
	// constructed here and again inside assembleStack; the package is
	// explicitly not a singleton and construction performs no network I/O.
	// The embedder probe is NOT recording-wrapped: embedders.Register builds
	// its own http.Client with only a Timeout, so there is no transport seam
	// to inject. Only the reranker probe (Step 5) reuses this run's recording
	// transport.
	embedderReg, err := embedders.InitFromConfig(r.cfg.Embedders)
	if err != nil {
		return err
	}
	if err := checkEmbedderSanity(ctx, embedderReg, g); err != nil {
		return err
	}

	// Step 5: reranker reachability, only when configured. An empty name
	// skips the probe; a configured dependency is mandatory, so an
	// unreachable or unresolvable one aborts and is never silently disabled.
	// Resolution goes through the assembly helper so exactly one resolution
	// implementation exists, and the recording client reuses this run's
	// reranker transport, so the probe's traffic is captured too.
	if g.RerankerName != "" {
		rerankerReg, err := rerankers.InitFromConfig(r.cfg.Rerankers)
		if err != nil {
			return err
		}
		ce, entry, err := resolveRecordingReranker(g, rerankerReg, r.rerankTransport,
			logging.GetLogger().WithString("component", "graphtools-e2e"))
		if err != nil {
			return err
		}
		if err := checkRerankerReachability(ctx, ce, entry); err != nil {
			return err
		}
	}

	// Step 6: the CONFIG-side tier check. Backends are registered inside
	// assembleStack, so a registry query here would hit an empty registry;
	// the runtime half is the builder's own re-resolution, whose error the
	// assembly wrap below carries.
	if err := checkTierConfiguration(r.cfg, g); err != nil {
		return err
	}

	// Step 7: assembly as a CALL inside this hook (spec lifecycle step 4):
	// repository creation, assembly, and tool registration. Its errors
	// already name the failed dependency and the remedy.
	assembled, err := assembleStack(ctx, r.cfg, r.chatTransport, r.rerankTransport)
	if err != nil {
		return fmt.Errorf(
			"preflight assembly failed: %v; the message above names the failed dependency and its remedy, fix it and rerun",
			err)
	}

	// Step 8: hand the verification connection and database to the teardown
	// hook through the stack, then store the completed stack. The driver
	// stays open: teardown closes it (TASK-006 step 4).
	assembled.verifyDriver = driver
	assembled.verifyDatabase = verificationDatabaseName(g)
	assembled.keepData = r.opts.KeepData
	r.stack = assembled
	stackStored = true
	return nil
}

// teardown is the FROZEN TASK-001 hook. It runs unconditionally at main's
// Step 9, regardless of scenario outcomes, and delegates to the stack closure
// built in assembly.go. It never sets r.abort, never prints a FAIL or RESULT
// line, and never calls os.Exit: main's loop owns the exit decision.
func teardown(ctx context.Context, r *run) error {
	// Preflight aborted before assembly, so this hook owns nothing. The
	// cleanup registered at main Step 5 is then the only tmpbolt remover, and
	// preflight already closed the verification driver on that path.
	if r.stack == nil {
		return nil
	}
	// The closure has already run every step in LIFO order and recorded the
	// close sequence on the stack. errors.Join keeps each per-step error
	// inspectable and renders one line per cause, so FR-17's per-step
	// reporting survives the aggregation. Nil when every step succeeded.
	return errors.Join(r.stack.teardown(ctx)...)
}

// ---------------------------------------------------------------------------
// Preflight internals (TASK-007): the unified emptiness predicate shared by
// preflight, the teardown wipe's authorization, and the post-wipe assertion
// (SEC-4), plus the pure decision halves of the dependency gates. TASK-006
// consumes evaluateEmptiness and graphMemoryTextIndexes; neither is
// re-declared there.
// ---------------------------------------------------------------------------

// graphMemoryTextIndexes is the SINGLE authoritative index-name list, taken
// from the production Memgraph DDL plan (memgraphPlan in
// internal/graphmemory/bolt/memgraph_dialect.go). TASK-006's drops consume
// this slice; neither task may re-declare or narrow it. An index outside
// these four names neither satisfies nor fails the predicate.
var graphMemoryTextIndexes = []string{"ent_ft", "epi_ft", "com_ft", "fact_ft"}

// rerankerProbeTexts is the two-document probe: two inputs make the returned
// scored-index count checkable.
var rerankerProbeTexts = []string{"alpha", "beta"}

const (
	// nodeCountCypher observes the data half of the predicate: every node of
	// every label.
	nodeCountCypher = "MATCH (n) RETURN count(n) AS nodes"
	// indexCatalogCypher observes the schema half: the server's whole index
	// inventory.
	indexCatalogCypher = "SHOW INDEX INFO"

	// Catalog columns the pinned server reports, spelled as it spells them
	// (the index-type column name contains a space).
	catalogTypeColumn = "index type"
	// A text index is recognized by the pinned server's rendering
	// "label_text (name: <index>)": the type token, the name clause, and a
	// closing parenthesis. Rows of any other index type are skipped.
	textIndexTypePrefix = "label_text"
	textIndexNameOpen   = " (name: "

	// embedderProbeText is arbitrary non-empty ASCII: the sanity gate checks
	// the returned vector's shape, not the text's semantics.
	embedderProbeText = "connectivity probe"
	// normTolerance is the absolute deviation allowed from a unit norm.
	// float32 accumulation over 1024 dimensions is ~1e-6, so this is loose
	// enough to avoid false aborts and tight enough to catch an unnormalized
	// vector.
	normTolerance = 1e-3
)

// graphState is the observed data-and-schema state of the target database.
// Both halves are observables only; none of this is a diagnosis.
type graphState struct {
	NodeCount   int64
	TextIndexes []string // names decoded from the catalog, any label
}

// textIndexNames decodes catalog rows into text-index names. Pure, so the
// dialect parsing is unit-testable without a server. A row whose index-type
// value is not the pinned server's text-index rendering is skipped, never
// guessed at: it can neither satisfy nor fail the predicate.
func textIndexNames(rows []map[string]any) []string {
	var names []string
	for _, row := range rows {
		typeText, ok := row[catalogTypeColumn].(string)
		if !ok {
			continue
		}
		rest, ok := strings.CutPrefix(typeText, textIndexTypePrefix)
		if !ok {
			continue
		}
		rest, ok = strings.CutPrefix(rest, textIndexNameOpen)
		if !ok {
			continue
		}
		name, ok := strings.CutSuffix(rest, ")")
		if !ok || name == "" {
			continue
		}
		names = append(names, name)
	}
	return names
}

// readGraphState observes both halves of the predicate over the verification
// connection. It runs statements only: no readiness probe, no schema
// installation. A query failure is an error naming the statement and the
// database, never a silently empty observation — treating a failed read as
// "no indexes" would authorize a wipe of an unobserved base.
func readGraphState(ctx context.Context, driver neo4j.DriverWithContext, database string) (graphState, error) {
	nodeRows, err := queryRecords(ctx, driver, database, nodeCountCypher, nil)
	if err != nil {
		return graphState{}, fmt.Errorf(
			"the node-count statement %q failed against database %q: %v; check the bolt target and the container, and rerun",
			nodeCountCypher, database, err)
	}
	if len(nodeRows) != 1 {
		return graphState{}, fmt.Errorf(
			"the node-count statement %q returned %d rows against database %q, want exactly one; check the bolt target and rerun",
			nodeCountCypher, len(nodeRows), database)
	}
	rawCount, ok := nodeRows[0].Get("nodes")
	if !ok {
		return graphState{}, fmt.Errorf(
			"the node-count statement %q returned a row without the %q column against database %q; check the bolt target and rerun",
			nodeCountCypher, "nodes", database)
	}
	nodeCount, ok := rawCount.(int64)
	if !ok {
		return graphState{}, fmt.Errorf(
			"the node-count statement %q returned a %T where an integer was expected against database %q; check the bolt target and rerun",
			nodeCountCypher, rawCount, database)
	}

	catalogRows, err := queryRecords(ctx, driver, database, indexCatalogCypher, nil)
	if err != nil {
		return graphState{}, fmt.Errorf(
			"the index-catalog statement %q failed against database %q: %v; check the bolt target and the container, and rerun",
			indexCatalogCypher, database, err)
	}
	rowMaps := make([]map[string]any, 0, len(catalogRows))
	for _, rec := range catalogRows {
		m := make(map[string]any, len(rec.Keys))
		for i, key := range rec.Keys {
			m[key] = rec.Values[i]
		}
		rowMaps = append(rowMaps, m)
	}
	return graphState{NodeCount: nodeCount, TextIndexes: textIndexNames(rowMaps)}, nil
}

// evaluateEmptiness is THE predicate. Preflight, the teardown wipe's
// authorization, and the post-wipe assertion all call this one function;
// their scopes cannot be allowed to diverge. Either half failing is a
// refusal.
//
// The message reports the OBSERVABLE, cause-neutrally: it names the node
// count or the surviving index names and never asserts WHY they are present.
// The cause differs by call site — an emptied deployed base at preflight, a
// failed drop after the wipe — so each call site adds its own diagnosis and
// operator action.
func evaluateEmptiness(st graphState) error {
	if st.NodeCount != 0 {
		return fmt.Errorf(
			"the database is not empty: %d node(s) are present",
			st.NodeCount)
	}
	var survivors []string
	for _, name := range graphMemoryTextIndexes {
		if slices.Contains(st.TextIndexes, name) {
			survivors = append(survivors, name)
		}
	}
	if len(survivors) > 0 {
		return fmt.Errorf(
			"graph-memory text indexes are present: %s",
			strings.Join(survivors, ", "))
	}
	return nil
}

// checkEmbedderSanity probes the configured embedder and applies the vector
// gate: the returned dimension equals the configured vector dimension, no
// returned vector is all-zero, and norms are approximately one.
func checkEmbedderSanity(ctx context.Context, reg *embedders.Registry, g *config.GraphMemoryConfig) error {
	registered, err := reg.Get(g.EmbedderName)
	if err != nil {
		return fmt.Errorf(
			"graph_memory.embedder_name %q does not resolve: %v; fix the graph_memory.embedder_name reference or add the entry to the embedders config section, and rerun",
			g.EmbedderName, err)
	}
	vectors, err := registered.Client.CreateEmbedding(ctx, []string{embedderProbeText})
	if err != nil {
		host := endpointHost(registered.Entry.BaseURL)
		// The version-path hint applies ONLY to a decode failure: the
		// endpoint answered the request but the body is not the embeddings
		// JSON shape, which is the observable for a base URL missing its
		// version path segment. Detected structurally against the JSON
		// decode error types, never by substring: a dial, transport,
		// timeout, or HTTP-status failure is a reachability problem, and an
		// unconditional hint would send the operator to fix a URL that is
		// already correct.
		var syntaxErr *json.SyntaxError
		var typeErr *json.UnmarshalTypeError
		if errors.As(err, &syntaxErr) || errors.As(err, &typeErr) {
			return fmt.Errorf(
				"embedder %q at %s failed the probe with a decode failure: the endpoint answered but the response is not the embeddings JSON shape (%v); this is the observable for a base URL missing its version path segment (for example a trailing /v1), check the embedder entry's baseURL and rerun",
				g.EmbedderName, host, err)
		}
		return fmt.Errorf(
			"embedder %q at %s is unreachable: the probe embedding failed (%v); start the embedder endpoint or fix the embedder entry's baseURL, and rerun",
			g.EmbedderName, host, err)
	}
	return evaluateEmbedderVectors(vectors, g.VectorDimension)
}

// evaluateEmbedderVectors is the pure decision half of the sanity gate. It
// never inspects and never reports a vector's contents, only its shape.
func evaluateEmbedderVectors(vectors [][]float32, wantDim int) error {
	if len(vectors) == 0 {
		return fmt.Errorf(
			"the embedder returned no vectors for the probe; every later verdict would be meaningless, check the embedder endpoint and rerun")
	}
	for _, vec := range vectors {
		if len(vec) != wantDim {
			return fmt.Errorf(
				"the embedder returned a %d-dimensional vector where graph_memory.vector_dimension is %d; the configured dimension and the served model must agree, fix one of them and rerun",
				len(vec), wantDim)
		}
		allZero := true
		var sumSquares float64
		for _, c := range vec {
			if c != 0 {
				allZero = false
			}
			sumSquares += float64(c) * float64(c)
		}
		if allZero {
			return fmt.Errorf(
				"the embedder returned an all-zero vector; a zero vector produces valid empty envelopes that pass every later check, check the embedder endpoint and rerun")
		}
		norm := math.Sqrt(sumSquares)
		if math.Abs(norm-1) > normTolerance {
			return fmt.Errorf(
				"the embedder returned a vector whose norm is %.6f, outside the tolerance %.4f around 1.0; the served model must emit unit-norm vectors, check the embedder endpoint and rerun",
				norm, normTolerance)
		}
	}
	return nil
}

// checkRerankerReachability probes a configured reranker. A configured
// dependency is mandatory: unreachable aborts, it never silently disables.
// The entry carries the endpoint host, model, and protocol the abort names;
// the empty protocol means TEI.
func checkRerankerReachability(ctx context.Context, ce crossencoder.CrossEncoder, entry *rerankers.Entry) error {
	scored, err := ce.Rerank(ctx, embedderProbeText, rerankerProbeTexts)
	if err != nil {
		return fmt.Errorf(
			"reranker %q at %s (model %q, protocol %s) is unreachable: the probe rerank failed (%v); start the reranker endpoint or clear graph_memory.reranker_name, and rerun",
			entry.Name, endpointHost(entry.BaseURL), entry.Model,
			cmp.Or(entry.Protocol, config.RerankerProtocolTEI), err)
	}
	if len(scored) != len(rerankerProbeTexts) {
		return fmt.Errorf(
			"reranker %q answered the probe with %d scored documents for %d inputs; the endpoint must score every input exactly once, check the reranker endpoint and rerun",
			entry.Name, len(scored), len(rerankerProbeTexts))
	}
	return nil
}

// checkTierConfiguration is the CONFIG-side tier check: both tier values must
// be non-empty and name an entry in models[]. The runtime half is the
// builder's own re-resolution, whose error the assembly wrap carries, so
// there is no double registration here.
func checkTierConfiguration(cfg *config.Config, g *config.GraphMemoryConfig) error {
	for _, tier := range []struct{ field, value string }{
		{"llm_backends.default", g.LLMBackends.Default},
		{"llm_backends.small", g.LLMBackends.Small},
	} {
		if tier.value == "" {
			return fmt.Errorf(
				"graph_memory.%s is empty; the verification run needs both tiers to name a configured models[] entry, set the tier and rerun",
				tier.field)
		}
		if _, ok := findModelEntry(cfg, tier.value); !ok {
			return fmt.Errorf(
				"graph_memory.%s %q does not name a configured models[] entry; set the tier to one of the configured model names and rerun",
				tier.field, tier.value)
		}
	}
	return nil
}

// checkExtractionModeScope is the corpus-scope half of the combined-extraction
// preflight gate. The combined_english mode is validated only against the
// authored English corpus, whose profile validation has already established
// every episode's language as English; any other corpus selection under that
// mode is a configuration error and must abort before any database contact or
// engine construction. The check keys on the selection name only: it never
// inspects episode text, and the core request carries no language field.
func checkExtractionModeScope(g *config.GraphMemoryConfig, corpusSelection string) error {
	mode := g.ResolvedSingleEpisodeExtraction()
	if mode != config.GraphMemoryExtractionCombinedEnglish {
		return nil
	}
	if corpusSelection == "english" {
		return nil
	}
	return fmt.Errorf(
		"graph_memory.single_episode_extraction resolves to %q but the selected corpus is %q; the combined mode is validated only for the authored English corpus, rerun with --corpus english or set graph_memory.single_episode_extraction: separate and rerun",
		mode, corpusSelection)
}
