// TASK-017: the per-run evidence record and the in-process credential scan
// that enforces SEC-1. Every artifact the run writes, and the complete stdout
// record, is scanned against the PRE-OVERRIDE deployed secrets before the run
// is finalized. A hit removes the whole offending artifact (the writer never
// redacts captured content), records the needle LABEL only, and turns the run
// into a security failure with a nonzero exit.
//
// The two-phase ordering preserves TASK-001's frozen lifecycle. writeEvidence
// is Step 9 and cannot see the RESULT line (Step 10 prints it after tee.stop),
// while the scan must cover that line. Phase 1 therefore writes every artifact
// except stdout.txt and record.md, scans each, writes results.json AFTER the
// scan so a hit cannot freeze a pre-scan "passed" into the machine record, and
// scans results.json last. finalizeStdoutEvidence runs after tee.stop, writes
// and scans stdout.txt, renders and scans record.md, rewrites results.json on a
// late hit, and returns a non-nil error so main's exit override fires.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/rerankers"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
)

const (
	// quarantinePrefix names the temp directory that receives a leaked
	// artifact. It is created with os.MkdirTemp, outside the repository by
	// construction: a secret must never stay on a tracked path.
	quarantinePrefix = "graphtools-e2e-quarantine-"

	// minNeedleLength is the shortest needle VALUE the scan searches for.
	// Deployed secrets are long; the only short values are placeholder words
	// for internal services that require no auth, and those words also occur
	// in ordinary safe text (model names, artifact names), so searching for
	// them would quarantine every artifact that mentions them.
	minNeedleLength = 12

	evidenceRecordName   = "record.md"
	stdoutArtifactName   = "stdout.txt"
	resultsArtifactName  = "results.json"
	provenanceArtifact   = "provenance.json"
	scoresArtifactName   = "scores.jsonl"
	envelopesDirName     = "envelopes"
	trafficDirName       = "traffic"
	poolsDirName         = "pools"
	chatTrafficName      = "traffic/chat.jsonl"
	rerankerTrafficName  = "traffic/reranker.jsonl"
	evidenceProviderName = "memgraph"

	// emptyClassExtractionMissing and emptyClassRetrievalEmpty mirror the two
	// per-query emptiness classes TASK-013 records in Values["empty_class"].
	emptyClassExtractionMissing = "EXTRACTION-MISSING"
	emptyClassRetrievalEmpty    = "RETRIEVAL-EMPTY"

	// poolKindNodes and poolKindFacts are the two pool roles, used for the
	// pool artifact names and the per-query emptiness table.
	poolKindNodes = "nodes"
	poolKindFacts = "facts"

	// digestNotCaptured is the provenance value for a bare `go run` with no
	// exported container pin. The TASK-018 target always exports the pin.
	digestNotCaptured = "not captured: invoke via make graphtools-e2e"

	// configReadOnlyStatement is the SEC-2 evidence statement.
	configReadOnlyStatement = "the configuration file was opened read-only; the override set was applied in memory only; the deployed file was never written"

	// terminalEchoLimit states the one limit the scan cannot remove: bytes
	// already echoed to the terminal before the RESULT line.
	terminalEchoLimit = "the scan covers every committed artifact and the complete stdout record; lines already echoed to the terminal before a late hit cannot be retracted, which is why a late stdout hit forces exit 1 and prints FAIL security-scan to stderr"

	// probeTimeout bounds the best-effort environment probes so an absent
	// docker daemon delays the record instead of hanging it.
	probeTimeout = 3 * time.Second
)

// scanHit names one detected leak by artifact and needle LABEL only. The
// needle VALUE is never carried, printed, or serialized (SEC-1).
type scanHit struct {
	Artifact    string `json:"artifact"`
	NeedleLabel string `json:"needle_label"`
	Remediation string `json:"remediation,omitempty"`
}

// scanOutcome is the recorded result of the whole scan, rendered under the
// Sanitization heading. It carries labels and paths, never values.
type scanOutcome struct {
	NeedlesChecked   int       `json:"needles_checked"`
	EmptySkipped     int       `json:"empty_skipped"`
	ShortSkipped     int       `json:"short_skipped"`
	NeedleLabels     []string  `json:"needle_labels"`
	ArtifactsScanned []string  `json:"artifacts_scanned"`
	StdoutScanned    bool      `json:"stdout_scanned"`
	Hits             []scanHit `json:"hits"`
	QuarantineDir    string    `json:"quarantine_dir,omitempty"`
	ConfigReadOnly   bool      `json:"config_read_only"` // SEC-2 statement

	// Phase1Complete is true only after writeEvidence wrote and scanned every
	// phase-1 artifact, including results.json. finalizeStdoutEvidence refuses
	// to finish a run whose machine record is missing, so a phase-1 write
	// failure cannot exit 0 with no evidence.
	Phase1Complete bool `json:"phase1_complete"`
}

// episodeGateRow is one episode's extraction-gate report (TASK-010). Missing is
// true exactly when Nodes == 0 && Facts == 0 (EXTRACTION-MISSING).
type episodeGateRow struct {
	EpisodeUUID string `json:"episode_uuid"`
	Topic       string `json:"topic"`
	Nodes       int    `json:"nodes"`
	Facts       int    `json:"facts"`
	Missing     bool   `json:"extraction_missing"`
}

// queryEmptyClass is one query's emptiness disambiguation (TASK-013). Class is
// "EXTRACTION-MISSING", "RETRIEVAL-EMPTY", or "" when the query returned rows.
type queryEmptyClass struct {
	QueryID string `json:"query_id"`
	Pool    string `json:"pool"` // nodes | facts
	Class   string `json:"empty_class"`
}

// artifactEntry is one file in the run directory and its byte size.
type artifactEntry struct {
	Path string `json:"path"`
	Size int64  `json:"bytes"`
}

// provenance mirrors provenance.json. The config-derived block is TASK-002's
// landed configProvenance (r.provenance), consumed not redeclared. Endpoint
// entries carry host and model only, never a key (SEC-1).
type provenance struct {
	Config          configProvenance `json:"config"`
	Commit          string           `json:"commit"`
	Branch          string           `json:"branch"`
	Timestamp       string           `json:"timestamp"`
	RunDir          string           `json:"run_dir"`
	Command         string           `json:"command"`
	ContainerDigest string           `json:"container_image_digest"`
	Tiers           []tierProvenance `json:"tiers"`
	JournalPath     string           `json:"journal_path"`
	CorpusSHA256    string           `json:"corpus_sha256"`
	Environment     string           `json:"environment"`
}

// observationRecord is the machine-readable projection of one Observation.
type observationRecord struct {
	Scenario string            `json:"scenario"`
	Tier     string            `json:"tier"`
	Verdict  string            `json:"verdict"`
	Reason   string            `json:"reason,omitempty"`
	Values   map[string]string `json:"values,omitempty"`
}

// summaryRecord is the machine-readable projection of runSummary. The
// extraction gate and the per-query empty classes are DISTINCT fields of
// resultsRecord: they are never folded into NotApplicable.
type summaryRecord struct {
	Total            int `json:"total"`
	ContractFailed   int `json:"contract_failed"`
	RelevanceFlagged int `json:"relevance_flagged"`
	NotApplicable    int `json:"not_applicable"`
}

// resultsRecord is results.json: observations, summary, outcome, exit code,
// abort kind, and the two separately reported emptiness projections.
type resultsRecord struct {
	RunDir            string              `json:"run_dir"`
	Outcome           string              `json:"outcome"`
	ExitCode          int                 `json:"exit_code"`
	Abort             string              `json:"abort"`
	Summary           summaryRecord       `json:"summary"`
	Observations      []observationRecord `json:"observations"`
	ExtractionGate    []episodeGateRow    `json:"extraction_gate"`
	QueryEmptyClasses []queryEmptyClass   `json:"query_empty_classes"`
	Note              string              `json:"note,omitempty"`
}

// envelopeArtifact is one envelopes/<seq>-<tool>.json file. Raw and Error are
// the verbatim sink fields: raw means raw.
type envelopeArtifact struct {
	Seq        int    `json:"seq"`
	Tool       string `json:"tool"`
	Args       string `json:"args"`
	Raw        string `json:"raw,omitempty"`
	Error      string `json:"error,omitempty"`
	DurationMS int64  `json:"duration_ms"`
}

// scoreArtifact is one scores.jsonl line: a captured pre-fusion channel row.
type scoreArtifact struct {
	Tool            string  `json:"tool"`
	Group           string  `json:"group"`
	Method          string  `json:"method"`
	Count           int     `json:"count"`
	Min             float64 `json:"min"`
	Max             float64 `json:"max"`
	CosineConverted bool    `json:"cosine_converted"`
	HasThreshold    bool    `json:"has_threshold"`
}

// shortNeedle reports whether the scan skips a needle for length alone. Both
// the outcome counters and the content scan ask this one predicate, so a needle
// is never counted as checked while being skipped, or the reverse.
func shortNeedle(n secretNeedle) bool {
	return n.Value != "" && utf8.RuneCountInString(n.Value) < minNeedleLength
}

// newScanOutcome classifies the needle set once: the count of searched
// needles, the counts of empty and short ones skipped, and the distinct label
// classes of the searched needles. Labels are class names and safe to render;
// Values never are.
func newScanOutcome(needles []secretNeedle) *scanOutcome {
	out := &scanOutcome{ConfigReadOnly: true}
	seen := make(map[string]bool, len(needles))
	for _, n := range needles {
		if n.Value == "" {
			out.EmptySkipped++
			continue
		}
		if shortNeedle(n) {
			out.ShortSkipped++
			continue
		}
		out.NeedlesChecked++
		if !seen[n.Label] {
			seen[n.Label] = true
			out.NeedleLabels = append(out.NeedleLabels, n.Label)
		}
	}
	slices.Sort(out.NeedleLabels)
	return out
}

// scanContent reports every needle present in content. Empty-valued and short
// needles are skipped: an empty needle matches every artifact, and a short one
// matches ordinary safe text, so either would abort every run. Pure: no I/O, no
// printing. The Artifact field is filled by the caller that knows the path.
func scanContent(content []byte, needles []secretNeedle) []scanHit {
	var hits []scanHit
	for _, n := range needles {
		if n.Value == "" || shortNeedle(n) {
			continue
		}
		if bytes.Contains(content, []byte(n.Value)) {
			hits = append(hits, scanHit{NeedleLabel: n.Label})
		}
	}
	return hits
}

// evidenceWriter owns the run directory, the needle set, and the outcome that
// every write feeds. writeFile is the ONLY write path, so no artifact can
// reach the tracked tree unscanned.
type evidenceWriter struct {
	runDir  string
	needles []secretNeedle
	outcome *scanOutcome
}

// writeFile writes one artifact and immediately scans the bytes it wrote.
func (w *evidenceWriter) writeFile(rel string, data []byte) error {
	path := filepath.Join(w.runDir, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf(
			"write evidence: could not create the directory for artifact %q: %v; check that the evidence run directory is writable and has space, then rerun the evidence write",
			rel, err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf(
			"write evidence: could not write artifact %q: %v; check that the evidence run directory is writable and has space, then rerun the evidence write",
			rel, err)
	}
	return scanAndRemediateFile(path, w.needles, w.outcome)
}

// writeJSON serializes one artifact and writes it through writeFile. A
// serialization failure names the artifact: captured values come from the model
// and the database, so an unsupported value is a record failure, never a panic.
func (w *evidenceWriter) writeJSON(rel string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf(
			"write evidence: could not serialize artifact %q: %v; a captured value is not representable as JSON, report this as a harness defect with the record section and rerun",
			rel, err)
	}
	return w.writeFile(rel, append(data, '\n'))
}

// ensureDir creates an artifact subdirectory even when it stays empty, so the
// inventory and the layout always show it.
func (w *evidenceWriter) ensureDir(rel string) error {
	path := filepath.Join(w.runDir, filepath.FromSlash(rel))
	if err := os.MkdirAll(path, 0o755); err != nil {
		return fmt.Errorf(
			"write evidence: could not create the artifact directory %q: %v; check that the evidence run directory is writable and has space, then rerun the evidence write",
			rel, err)
	}
	return nil
}

// scanAndRemediateFile scans one written artifact. On a hit it removes the
// whole file from the tracked tree (quarantine copy plus delete, or delete as
// the fallback) and records the hits. The returned error is reserved for I/O
// failures: an unreadable artifact cannot be certified secret-free, and a file
// that cannot be removed would leave the secret on a tracked path.
func scanAndRemediateFile(path string, needles []secretNeedle, outcome *scanOutcome) error {
	content, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf(
			"credential scan: could not read artifact %q: %v; an unreadable artifact cannot be certified secret-free, so the evidence write is incomplete; check the evidence directory permissions and free space, then rerun the evidence write",
			displayPath(path), err)
	}
	artifact := displayPath(path)
	outcome.ArtifactsScanned = append(outcome.ArtifactsScanned, artifact)

	hits := scanContent(content, needles)
	if len(hits) == 0 {
		return nil
	}
	for i := range hits {
		hits[i].Artifact = artifact
	}
	start := len(outcome.Hits)
	outcome.Hits = append(outcome.Hits, hits...)
	remediation, err := quarantineFile(path, content, outcome)
	for i := start; i < len(outcome.Hits); i++ {
		outcome.Hits[i].Remediation = remediation
	}
	return err
}

// quarantineFile removes a leaked artifact from the tracked tree. It copies the
// bytes to a temp directory outside the repository and deletes the original; a
// copy failure falls back to deleting the original outright, because the secret
// must not remain on a tracked path either way. The returned string is the
// remediation note recorded under the Sanitization heading.
func quarantineFile(path string, content []byte, outcome *scanOutcome) (string, error) {
	note := "deleted (quarantine directory unavailable)"
	if dir, ok := ensureQuarantineDir(outcome); ok {
		copyPath := filepath.Join(dir, fmt.Sprintf("%03d-%s", len(outcome.Hits), filepath.Base(path)))
		if err := os.WriteFile(copyPath, content, 0o600); err == nil {
			note = fmt.Sprintf("quarantined at %s", copyPath)
		} else {
			note = fmt.Sprintf("deleted (quarantine copy failed: %v)", err)
		}
	}
	if err := os.Remove(path); err != nil {
		return "", fmt.Errorf(
			"credential scan: artifact %q contains a credential (%s) and could not be removed: %v; a leaked secret must never stay on a tracked path, remove the file by hand and rerun",
			displayPath(path), hitLabels(outcome.Hits), err)
	}
	return note, nil
}

// ensureQuarantineDir creates the run's quarantine directory once. A directory
// that resolves inside the repository is refused: the point of quarantine is to
// move the secret off every tracked path.
func ensureQuarantineDir(outcome *scanOutcome) (string, bool) {
	if outcome.QuarantineDir != "" {
		return outcome.QuarantineDir, true
	}
	dir, err := os.MkdirTemp("", quarantinePrefix)
	if err != nil {
		return "", false
	}
	if !outsideWorkingDir(dir) {
		_ = os.RemoveAll(dir)
		return "", false
	}
	outcome.QuarantineDir = dir
	return dir, true
}

// outsideWorkingDir reports whether dir resolves outside the process working
// directory, which is the repository root for this command.
func outsideWorkingDir(dir string) bool {
	wd, err := os.Getwd()
	if err != nil {
		return true
	}
	rel, err := filepath.Rel(wd, dir)
	if err != nil {
		return true
	}
	// A relative path that starts with a parent segment lies outside the
	// working directory; anything else is inside it.
	return rel == ".." || strings.HasPrefix(rel, fmt.Sprintf("..%c", os.PathSeparator))
}

// hitLabels renders the distinct needle labels of the given hits. Values are
// never read here.
func hitLabels(hits []scanHit) string {
	labels := make([]string, 0, len(hits))
	for _, h := range hits {
		if !slices.Contains(labels, h.NeedleLabel) {
			labels = append(labels, h.NeedleLabel)
		}
	}
	slices.Sort(labels)
	return strings.Join(labels, ",")
}

// displayPath renders a repository-relative path when the path lives under the
// working directory, so committed evidence carries no absolute host paths.
func displayPath(path string) string {
	wd, err := os.Getwd()
	if err != nil {
		return path
	}
	rel, err := filepath.Rel(wd, path)
	if err != nil || strings.HasPrefix(rel, fmt.Sprintf("..%c", os.PathSeparator)) {
		return path
	}
	return filepath.ToSlash(rel)
}

// writeEvidence fills the frozen TASK-001 hook. Phase 1: every artifact except
// the stdout record and the canonical record (both need the complete stdout).
// ORDER IS LOAD-BEARING (R1): results.json is written AFTER the artifact scan
// so its outcome reflects abortSecurity.
func writeEvidence(ctx context.Context, r *run) error {
	if r.runDir == "" {
		return fmt.Errorf(
			"write evidence: the run state carries no evidence run directory; main creates it at Step 4 before this hook runs, so this is a lifecycle-order defect rather than an operator error; fix the call order and rerun")
	}
	needles := r.secrets.Needles()
	out := newScanOutcome(needles)
	r.scanOutcome = out
	w := &evidenceWriter{runDir: r.runDir, needles: needles, outcome: out}

	if err := w.writeJSON(provenanceArtifact, buildProvenance(r)); err != nil {
		return err
	}
	if err := w.writeEnvelopes(r); err != nil {
		return err
	}
	if err := w.writeTraffic(r); err != nil {
		return err
	}
	if err := w.writePools(r); err != nil {
		return err
	}
	if err := w.writeScores(r); err != nil {
		return err
	}

	// R1: a hit in any artifact above is a security abort BEFORE the machine
	// record is built, so results.json states security-failure / exit 1.
	if len(out.Hits) > 0 {
		r.abort = abortSecurity
	}
	if err := w.writeJSON(resultsArtifactName, buildResultsRecord(r)); err != nil {
		return err
	}
	// An observation Reason can echo a seam error carrying a needle: the
	// machine record is scanned last and remediated on a hit.
	if len(out.Hits) > 0 {
		r.abort = abortSecurity
	}
	// Set LAST: every artifact above, results.json included, is written and
	// scanned. Any earlier return leaves the flag false, which finalize treats
	// as a run with no machine record.
	out.Phase1Complete = true
	return nil
}

// finalizeStdoutEvidence runs after tee.stop and before os.Exit (the additive
// main.go call). Phase 2: the complete stdout record and the canonical record.
// A non-nil return makes main override the exit code: a late credential hit
// must never exit 0 just because the RESULT line printed first.
func finalizeStdoutEvidence(ctx context.Context, r *run) error {
	if r.runDir == "" {
		return fmt.Errorf(
			"finalize evidence: the run state carries no evidence run directory; main creates it at Step 4 before the record is finalized, so this is a lifecycle-order defect rather than an operator error; fix the call order and rerun")
	}
	needles := r.secrets.Needles()
	out := r.scanOutcome
	if out == nil {
		out = newScanOutcome(needles)
		r.scanOutcome = out
	}
	// A phase-1 pass that did not finish left the evidence directory without
	// a machine record. Finishing the record now would certify a partial run,
	// so refuse and let main's exit override turn the failure nonzero.
	if !out.Phase1Complete {
		return fmt.Errorf(
			"finalize evidence: the phase-1 evidence pass did not complete, so the evidence directory is incomplete and no machine-readable record was written; the earlier FAIL write-evidence line names the failed artifact; check the evidence directory's free space and permissions, fix the cause, and rerun the verification")
	}
	w := &evidenceWriter{runDir: r.runDir, needles: needles, outcome: out}
	priorHits := len(out.Hits)

	if err := w.writeFile(stdoutArtifactName, r.stdoutRecord); err != nil {
		return err
	}
	out.StdoutScanned = true
	afterStdout := len(out.Hits)
	stdoutHit := afterStdout > priorHits
	if len(out.Hits) > 0 {
		r.abort = abortSecurity
	}

	summary := summarize(r.observations, r.abort)
	outcome, exitCode := decideOutcome(summary, r.opts.StrictRelevance)
	embedded := r.stdoutRecord
	if stdoutHit {
		// The quarantined stdout is not reproduced: record.md quotes nothing
		// from removed content.
		embedded = nil
	}
	inventory, err := buildInventory(r.runDir)
	if err != nil {
		return err
	}
	record := renderRecord(buildProvenance(r), r.observations, summary, outcome, exitCode,
		embedded, *out, inventory, episodeGateRows(r), queryEmptyClasses(r.observations))
	if err := w.writeFile(evidenceRecordName, []byte(record)); err != nil {
		return err
	}
	// lateHit covers the whole phase (stdout or record); recordHit is the
	// narrower case where the rendered record itself leaked and must be
	// replaced. A stdout-only hit keeps the rendered record, which already
	// omits the quarantined stdout.
	lateHit := len(out.Hits) > priorHits
	recordHit := len(out.Hits) > afterStdout
	if recordHit {
		r.abort = abortSecurity
		// The record itself leaked: replace it with a skeleton that keeps the
		// canonical headings, quotes nothing from the removed content, and
		// carries the scan outcome.
		remaining, invErr := buildInventory(r.runDir)
		if invErr != nil {
			return invErr
		}
		replacement := renderSecurityReplacementRecord(buildProvenance(r), *out, remaining)
		if err := w.writeFile(evidenceRecordName, []byte(replacement)); err != nil {
			return err
		}
	}

	if lateHit || (len(out.Hits) > 0 && !fileExists(filepath.Join(r.runDir, resultsArtifactName))) {
		// R1: never leave a stale pre-scan "passed" in the machine record.
		if err := w.writeJSON(resultsArtifactName, securityResultsRecord(r.runDir)); err != nil {
			return err
		}
	}

	if len(out.Hits) > 0 {
		return fmt.Errorf(
			"credential scan: %d hit(s) across the recorded artifacts (needle classes: %s); the offending artifacts were removed from the evidence directory and results.json records outcome=security-failure; rotate the exposed credential before committing any evidence, then rerun",
			len(out.Hits), hitLabels(out.Hits))
	}
	return nil
}

// buildResultsRecord projects the run into results.json. The extraction gate
// and the per-query empty classes are distinct fields, never folded into the
// aggregate not-applicable count.
func buildResultsRecord(r *run) resultsRecord {
	summary := summarize(r.observations, r.abort)
	outcome, exitCode := decideOutcome(summary, r.opts.StrictRelevance)
	observations := make([]observationRecord, 0, len(r.observations))
	for _, o := range r.observations {
		observations = append(observations, observationRecord{
			Scenario: o.Scenario,
			Tier:     string(o.Tier),
			Verdict:  string(o.Verdict),
			Reason:   o.Reason,
			Values:   o.Values,
		})
	}
	return resultsRecord{
		RunDir:   r.runDir,
		Outcome:  string(outcome),
		ExitCode: exitCode,
		Abort:    string(r.abort),
		Summary: summaryRecord{
			Total:            summary.Total,
			ContractFailed:   summary.ContractFailed,
			RelevanceFlagged: summary.RelevanceFlagged,
			NotApplicable:    summary.NotApplicable,
		},
		Observations:      observations,
		ExtractionGate:    episodeGateRows(r),
		QueryEmptyClasses: queryEmptyClasses(r.observations),
	}
}

// securityResultsRecord is the minimal replacement written after a late scan
// hit. It quotes nothing captured, because the capture that left the evidence
// directory is exactly the content that carried the needle.
func securityResultsRecord(runDir string) resultsRecord {
	return resultsRecord{
		RunDir:   runDir,
		Outcome:  string(OutcomeSecurityFailure),
		ExitCode: 1,
		Abort:    string(abortSecurity),
		Note:     "observations, extraction gate, and per-query classes were omitted: a credential-scan hit removed the original record; see record.md under the Sanitization heading",
	}
}

// episodeGateRows renders TASK-010's extraction map in fixture order. An empty
// list means the gate never ran; the record states that explicitly.
func episodeGateRows(r *run) []episodeGateRow {
	if r.ingest == nil {
		// An empty slice, not nil: the machine record states "no episode
		// reached the gate" rather than leaving the field absent.
		return []episodeGateRow{}
	}
	rows := make([]episodeGateRow, 0, len(r.ingest.order))
	for _, uuid := range r.ingest.order {
		counts := r.ingest.extraction[uuid]
		ref := r.ingest.episodes[uuid]
		rows = append(rows, episodeGateRow{
			EpisodeUUID: uuid,
			Topic:       ref.Topic,
			Nodes:       counts.Nodes,
			Facts:       counts.Facts,
			Missing:     counts.Missing,
		})
	}
	return rows
}

// queryEmptyClasses collects the per-query emptiness disambiguation TASK-013
// records, in observation order.
func queryEmptyClasses(obs []Observation) []queryEmptyClass {
	rows := make([]queryEmptyClass, 0)
	for _, o := range obs {
		class := o.Values["empty_class"]
		if class == "" {
			continue
		}
		rows = append(rows, queryEmptyClass{
			QueryID: o.Values["query"],
			Pool:    poolKind(o.Values["tool"]),
			Class:   class,
		})
	}
	return rows
}

// poolKind maps a tool name to its pool role.
func poolKind(tool string) string {
	switch tool {
	case graphtools.ToolNameSearchNodes:
		return poolKindNodes
	case graphtools.ToolNameSearchMemoryFacts:
		return poolKindFacts
	default:
		return tool
	}
}

// writeEnvelopes writes one file per recorded Call, verbatim.
func (w *evidenceWriter) writeEnvelopes(r *run) error {
	if err := w.ensureDir(envelopesDirName); err != nil {
		return err
	}
	if r.envelopeLog == nil {
		return nil
	}
	for _, rec := range r.envelopeLog.snapshot() {
		artifact := envelopeArtifact{
			Seq:        rec.Seq,
			Tool:       rec.Tool,
			Args:       rec.Args,
			Raw:        rec.Raw,
			Error:      rec.Err,
			DurationMS: rec.Duration.Milliseconds(),
		}
		name := fmt.Sprintf("%s/%d-%s.json", envelopesDirName, rec.Seq, rec.Tool)
		if err := w.writeJSON(name, artifact); err != nil {
			return err
		}
	}
	return nil
}

// writeTraffic writes both direction logs through TASK-004's landed writer
// (R9). No replacement helper exists: the direction strings are 004's frozen
// constants. An unresolved reranker leaves an empty reranker.jsonl, never a
// missing file.
func (w *evidenceWriter) writeTraffic(r *run) error {
	if err := w.ensureDir(trafficDirName); err != nil {
		return err
	}
	for _, target := range []struct {
		name      string
		direction string
	}{
		{name: chatTrafficName, direction: directionChat},
		{name: rerankerTrafficName, direction: directionReranker},
	} {
		if err := w.writeTrafficFile(r, target.name, target.direction); err != nil {
			return err
		}
	}
	return nil
}

// writeTrafficFile writes one direction's JSONL and scans it.
func (w *evidenceWriter) writeTrafficFile(r *run, rel, direction string) error {
	var buf bytes.Buffer
	if r.trafficLog != nil {
		if err := r.trafficLog.WriteJSONLFor(&buf, direction); err != nil {
			return fmt.Errorf(
				"write evidence: could not render the %s traffic log: %v; the traffic log captures the run's real model traffic, fix the capture and rerun the evidence write",
				direction, err)
		}
	}
	return w.writeFile(rel, buf.Bytes())
}

// writePools writes one UUID-keyed pool file per query and tool, so every
// cluster verdict in the record is re-derivable from the verbatim rows.
func (w *evidenceWriter) writePools(r *run) error {
	if err := w.ensureDir(poolsDirName); err != nil {
		return err
	}
	if r.searchRound == nil {
		return nil
	}
	for _, pool := range r.searchRound.Pools {
		rows, err := poolRows(pool)
		if err != nil {
			return err
		}
		name := fmt.Sprintf("%s/%s-%s.json", poolsDirName, pool.QueryID, poolKind(pool.Tool))
		if err := w.writeJSON(name, rows); err != nil {
			return err
		}
	}
	return nil
}

// poolRows decodes one envelope's rows into a UUID -> verbatim-row map. The row
// bytes are kept exactly as the envelope carried them.
func poolRows(pool poolResult) (map[string]json.RawMessage, error) {
	rows := make(map[string]json.RawMessage)
	if pool.RawEnvelope == "" {
		return rows, nil
	}
	var env struct {
		Results []json.RawMessage `json:"results"`
	}
	if err := json.Unmarshal([]byte(pool.RawEnvelope), &env); err != nil {
		return nil, fmt.Errorf(
			"write evidence: the retained %s envelope for query %s is not the search contract (no decodable results array): %v; the pool could not be keyed by row UUID, inspect the envelope artifact and rerun",
			pool.Tool, pool.QueryID, err)
	}
	for _, raw := range env.Results {
		var key struct {
			UUID string `json:"uuid"`
		}
		if err := json.Unmarshal(raw, &key); err != nil {
			return nil, fmt.Errorf(
				"write evidence: a retained %s row for query %s has no decodable uuid: %v; the pool could not be keyed by row UUID, inspect the envelope artifact and rerun",
				pool.Tool, pool.QueryID, err)
		}
		rows[key.UUID] = raw
	}
	return rows, nil
}

// writeScores writes TASK-005's captured channel rows as JSONL.
func (w *evidenceWriter) writeScores(r *run) error {
	var rows []scoreRow
	if r.stack != nil && r.stack.scores != nil {
		rows = r.stack.scores.snapshot()
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	for _, row := range rows {
		artifact := scoreArtifact{
			Tool:            row.Tool,
			Group:           row.Group,
			Method:          row.Method,
			Count:           row.Count,
			Min:             row.Min,
			Max:             row.Max,
			CosineConverted: row.CosineConverted,
			HasThreshold:    row.HasThreshold,
		}
		if err := enc.Encode(artifact); err != nil {
			return fmt.Errorf(
				"write evidence: could not serialize a captured score row: %v; the score capture is in-memory and lossless, report this as a harness defect and rerun",
				err)
		}
	}
	return w.writeFile(scoresArtifactName, buf.Bytes())
}

// buildProvenance assembles the runtime half of provenance.json. Every probe is
// best-effort: missing git metadata or an absent docker daemon is recorded with
// its cause and never aborts the record.
func buildProvenance(r *run) provenance {
	commit, branch := gitIdentity()
	p := provenance{
		Config:          r.provenance,
		Commit:          commit,
		Branch:          branch,
		Timestamp:       time.Now().UTC().Format(time.RFC3339),
		RunDir:          r.runDir,
		Command:         evidenceCommandLine(r.opts),
		ContainerDigest: containerDigest(),
		CorpusSHA256:    corpusFingerprint(),
		Environment:     probeEnvironment(),
	}
	if r.stack != nil {
		p.Tiers = r.stack.tiers
		p.JournalPath = r.stack.journalAbsPath
		// The config listing names every configured entry; the assembled stack
		// names the ONE reranker that was actually resolved. Recording the
		// resolved set keeps a disabled reranker from looking enabled.
		p.Config.Rerankers = resolvedRerankers(r.stack.rerankerEntry)
	}
	return p
}

// resolvedRerankers renders the reranker the run actually used, or nothing when
// none resolved. The host is scheme://host only: never a key.
func resolvedRerankers(entry *rerankers.Entry) []endpointProvenance {
	if entry == nil {
		return nil
	}
	return []endpointProvenance{{
		Name:     entry.Name,
		Host:     endpointHost(entry.BaseURL),
		Model:    entry.Model,
		Protocol: entry.Protocol,
	}}
}

// gitIdentity reads the commit and branch read-only. A failure is recorded with
// its cause, never fatal.
func gitIdentity() (string, string) {
	commit, err := probeOutput(probeTimeout, "git", "rev-parse", "HEAD")
	if err != nil {
		commit = fmt.Sprintf("unknown (%v)", err)
	}
	branch, err := probeOutput(probeTimeout, "git", "rev-parse", "--abbrev-ref", "HEAD")
	if err != nil {
		branch = fmt.Sprintf("unknown (%v)", err)
	}
	return commit, branch
}

// containerDigest reads the TASK-018 target's exported pin. A bare `go run` has
// no export, which the placeholder states.
func containerDigest() string {
	if v := os.Getenv("GRAPHMEMORY_MEMGRAPH_DIGEST"); v != "" {
		return v
	}
	return digestNotCaptured
}

// corpusFingerprint is the SHA-256 of the corpus fixture bytes. A read failure
// is recorded with its cause; tests run from the package directory, where the
// repository-root-relative path does not resolve.
func corpusFingerprint() string {
	data, err := os.ReadFile(corpusFixturePath)
	if err != nil {
		return fmt.Sprintf("not captured (%v)", err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// probeEnvironment renders the one-line environment facts. Docker probes are
// best-effort and named when they fail.
func probeEnvironment() string {
	docker := probeVersion("docker", "version", "--format", "{{.Server.Version}}")
	compose := probeVersion("docker", "compose", "version", "--short")
	return fmt.Sprintf("docker %s, compose %s, %s/%s, %s",
		docker, compose, runtime.GOOS, runtime.GOARCH, runtime.Version())
}

// probeVersion returns the trimmed probe output or a named failure.
func probeVersion(name string, args ...string) string {
	out, err := probeOutput(probeTimeout, name, args...)
	if err != nil {
		return "unknown (probe failed)"
	}
	return out
}

// probeOutput runs a read-only probe with a bounded timeout.
func probeOutput(timeout time.Duration, name string, args ...string) (string, error) {
	if _, err := exec.LookPath(name); err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	out, err := exec.CommandContext(ctx, name, args...).Output()
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

// evidenceCommandLine reconstructs the invocation with its option set, so the
// record's Command heading is copy-pasteable.
func evidenceCommandLine(o options) string {
	args := []string{"go", "run", "./tests/graphtools-e2e/"}
	args = append(args,
		"--config-path", o.ConfigPath,
		"--evidence-dir", o.EvidenceDir,
		"--chat", o.ChatSelection,
		"--bolt-uri", o.BoltURI)
	if o.StrictRelevance {
		args = append(args, "--strict-relevance")
	}
	if len(o.ScenarioFilter) > 0 {
		args = append(args, "--scenarios", strings.Join(o.ScenarioFilter, ","))
	}
	if o.InjectFailure != "" {
		args = append(args, "--inject-failure", o.InjectFailure)
	}
	return strings.Join(args, " ")
}

// fileExists reports whether path is a regular file.
func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

// buildInventory lists every file already in the run directory with its byte
// size, in path order. A walk failure is reported: a partial inventory would
// silently understate what the record certifies.
func buildInventory(runDir string) ([]artifactEntry, error) {
	var entries []artifactEntry
	err := filepath.WalkDir(runDir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, relErr := filepath.Rel(runDir, path)
		if relErr != nil {
			return relErr
		}
		info, infoErr := d.Info()
		if infoErr != nil {
			return infoErr
		}
		entries = append(entries, artifactEntry{Path: filepath.ToSlash(rel), Size: info.Size()})
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf(
			"write evidence: could not inventory the run directory %q: %v; the artifact inventory is part of the record, so check the evidence directory permissions and rerun",
			runDir, err)
	}
	slices.SortFunc(entries, func(a, b artifactEntry) int {
		return strings.Compare(a.Path, b.Path)
	})
	return entries, nil
}

// renderRecord produces the canonical markdown. Pure given its inputs, so the
// heading-presence test runs offline. The extraction gate and per-query
// emptiness are passed explicitly so they render as DISTINCT sections, never
// absorbed into the aggregate not_applicable count (spec FR-9/FR-13).
func renderRecord(p provenance, obs []Observation, summary runSummary, outcome Outcome, exitCode int, stdout []byte, scan scanOutcome, inventory []artifactEntry, gate []episodeGateRow, emptyClasses []queryEmptyClass) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Evidence: graphtools-e2e — %s — %s\n\n", evidenceProviderName, filepath.Base(p.RunDir))
	fmt.Fprintf(&b, "- Date (ISO 8601): %s\n", p.Timestamp)
	fmt.Fprintf(&b, "- Environment: %s\n\n", p.Environment)

	renderCommand(&b, p.Command)
	renderExitStatus(&b, summary, outcome, exitCode, stdout)
	renderProvenance(&b, p)
	renderVerdictTable(&b, obs)
	renderExtractionGate(&b, gate)
	renderRawOutput(&b, stdout)
	renderPerQueryPools(&b, emptyClasses)
	renderScoreObservations(&b)
	renderFindings(&b, obs)
	renderFailedPaths(&b)
	renderSanitization(&b, scan)
	renderInventory(&b, inventory)
	return b.String()
}

// renderSecurityReplacementRecord is the record written after a late hit
// removed the rendered record. It keeps every canonical heading greppable and
// quotes nothing from the removed content.
func renderSecurityReplacementRecord(p provenance, scan scanOutcome, inventory []artifactEntry) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Evidence: graphtools-e2e — %s — %s\n\n", evidenceProviderName, filepath.Base(p.RunDir))
	fmt.Fprintf(&b, "- Date (ISO 8601): %s\n", p.Timestamp)
	fmt.Fprintf(&b, "- Environment: %s\n\n", p.Environment)

	b.WriteString("## Command\n\n")
	b.WriteString("See the FAIL security-scan line on stderr; the original record was removed.\n\n")
	b.WriteString("## Exit status and skips\n\n")
	b.WriteString("- exit code: 1\n- outcome: security-failure\n- abort: security\n\n")
	b.WriteString("## Provenance\n\n")
	b.WriteString("See provenance.json; it is not reproduced here.\n\n")
	b.WriteString("## Verdict table\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Extraction gate\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Raw output\n\n")
	b.WriteString("stdout.txt and the original record were removed by the credential scan; nothing is reproduced here.\n\n")
	b.WriteString("## Per-query pools\n\n")
	b.WriteString("See pools/; the rows are not reproduced here.\n\n")
	b.WriteString("## Score observations\n\n")
	b.WriteString("See scores.jsonl; the rows are not reproduced here.\n\n")
	b.WriteString("## Findings\n\n")
	b.WriteString("Omitted: the original record was removed by the credential scan.\n\n")
	b.WriteString("## Failed paths\n\n")
	b.WriteString("The original record was removed by the credential scan after a needle hit.\n\n")
	renderSanitization(&b, scan)
	renderInventory(&b, inventory)
	return b.String()
}

func renderCommand(b *strings.Builder, command string) {
	b.WriteString("## Command\n\n")
	if command == "" {
		b.WriteString("Not captured for this run.\n\n")
		return
	}
	fence := fenceFor([]byte(command))
	fmt.Fprintf(b, "%stext\n", fence)
	b.WriteString(command)
	b.WriteString("\n")
	fmt.Fprintf(b, "%s\n\n", fence)
}

func renderExitStatus(b *strings.Builder, summary runSummary, outcome Outcome, exitCode int, stdout []byte) {
	b.WriteString("## Exit status and skips\n\n")
	fmt.Fprintf(b, "- exit code: %d\n", exitCode)
	fmt.Fprintf(b, "- outcome: %s\n", outcome)
	abort := "none"
	if summary.Abort != abortNone {
		abort = string(summary.Abort)
	}
	fmt.Fprintf(b, "- abort: %s\n", abort)
	fmt.Fprintf(b, "- RESULT line: %s\n", resultLine(stdout))
	fmt.Fprintf(b, "- not-applicable verdicts: %d (aggregate only; extraction-missing episodes and per-query emptiness are reported separately below, never folded into this count)\n\n",
		summary.NotApplicable)
}

func resultLine(stdout []byte) string {
	for line := range bytes.SplitSeq(stdout, []byte("\n")) {
		if bytes.HasPrefix(line, []byte("RESULT ")) {
			return string(line)
		}
	}
	return "not captured"
}

func renderProvenance(b *strings.Builder, p provenance) {
	b.WriteString("## Provenance\n\n")
	fmt.Fprintf(b, "- commit: %s\n", p.Commit)
	fmt.Fprintf(b, "- branch: %s\n", p.Branch)
	fmt.Fprintf(b, "- run timestamp: %s\n", p.Timestamp)
	fmt.Fprintf(b, "- run directory: %s\n", p.RunDir)
	fmt.Fprintf(b, "- container image digest: %s\n", p.ContainerDigest)
	fmt.Fprintf(b, "- resolved journal path: %s\n", orNotCaptured(p.JournalPath))
	fmt.Fprintf(b, "- corpus fixture sha256: %s\n", p.CorpusSHA256)
	fmt.Fprintf(b, "- configuration fingerprint: %s\n", p.Config.ConfigFingerprint)
	fmt.Fprintf(b, "- tiers: default=%s small=%s\n", p.Config.TierDefault, p.Config.TierSmall)
	for _, tier := range p.Tiers {
		fmt.Fprintf(b, "- tier %s effective: backend=%s model=%s temperature=%g thinking=%s schema=%s\n",
			tier.Tier, tier.BackendName, tier.Model, tier.Temperature, tier.ThinkingMode, schemaFraming(tier.JSONSchema))
	}
	for _, m := range p.Config.Models {
		fmt.Fprintf(b, "- model %s: id=%s endpoint=%s temperature=%g thinking=%s schema=%s\n",
			m.Name, m.ModelID, orNotCaptured(m.EndpointHost), m.Temperature, m.ThinkingMode, m.SchemaFraming)
	}
	for _, e := range p.Config.Embedders {
		fmt.Fprintf(b, "- embedder %s: host=%s model=%s dimensions=%d\n",
			e.Name, orNotCaptured(e.Host), e.Model, e.Dimensions)
	}
	if len(p.Config.Rerankers) == 0 {
		b.WriteString("- reranker: no reranker resolved\n")
	}
	for _, e := range p.Config.Rerankers {
		fmt.Fprintf(b, "- reranker %s: host=%s model=%s protocol=%s\n",
			e.Name, orNotCaptured(e.Host), e.Model, orNotCaptured(e.Protocol))
	}
	fmt.Fprintf(b, "- caps: node_cap=%d facts_cap=%d result_budget=%d episodes_default_limit=%d episodes_max_limit=%d\n",
		p.Config.NodeCap, p.Config.FactsCap, p.Config.ResultBudget,
		p.Config.EpisodesDefaultLimit, p.Config.EpisodesMaxLimit)
	fmt.Fprintf(b, "- floors: node_min_cosine=%s facts_min_cosine=%s reranker_min_score=%s reranker_name=%s vector_dimension=%d\n",
		optionalFloat(p.Config.NodeMinCosine), optionalFloat(p.Config.FactsMinCosine),
		optionalFloat(p.Config.RerankerMinScore), orNone(p.Config.RerankerName), p.Config.VectorDimension)
	for _, o := range p.Config.Overrides {
		fmt.Fprintf(b, "- override %s: %s -> %s\n", o.Field, o.Deployed, o.Effective)
	}
	b.WriteString("\n")
}

// schemaFraming renders the effective schema mode read back from the registry.
func schemaFraming(native bool) string {
	if native {
		return "native-json-schema"
	}
	return "schema-as-prompt"
}

func orNotCaptured(v string) string {
	if v == "" {
		return "not captured"
	}
	return v
}

func orNone(v string) string {
	if v == "" {
		return "none"
	}
	return v
}

func optionalFloat(v *float64) string {
	if v == nil {
		return "unset"
	}
	return strconv.FormatFloat(*v, 'g', -1, 64)
}

func renderVerdictTable(b *strings.Builder, obs []Observation) {
	b.WriteString("## Verdict table\n\n")
	if len(obs) == 0 {
		b.WriteString("No observation was recorded in this run.\n\n")
		return
	}
	b.WriteString("| scenario | tier | verdict | reason |\n")
	b.WriteString("|---|---|---|---|\n")
	for _, o := range obs {
		fmt.Fprintf(b, "| %s | %s | %s | %s |\n",
			mdCell(o.Scenario), mdCell(string(o.Tier)), mdCell(string(o.Verdict)), mdCell(o.Reason))
	}
	b.WriteString("\nMeasured values:\n\n")
	for _, o := range obs {
		if len(o.Values) == 0 {
			continue
		}
		fmt.Fprintf(b, "- %s: %s\n", o.Scenario, renderValues(o.Values))
	}
	b.WriteString("\n")
}

// renderValues renders a Values map in lexicographic key order.
func renderValues(values map[string]string) string {
	keys := make([]string, 0, len(values))
	for k := range values {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, fmt.Sprintf("%s=%s", k, values[k]))
	}
	return strings.Join(parts, " ")
}

// mdCell escapes a table cell: a pipe would split the row and a newline would
// break the table.
func mdCell(s string) string {
	return strings.NewReplacer("|", "\\|", "\n", " ", "\r", " ").Replace(s)
}

func renderExtractionGate(b *strings.Builder, gate []episodeGateRow) {
	b.WriteString("## Extraction gate\n\n")
	if len(gate) == 0 {
		b.WriteString("No episode reached the extraction gate in this run, so the per-episode report is empty. This section is present even when no episode is missing; its absence is never silent.\n\n")
		return
	}
	b.WriteString("| episode | topic | nodes | facts | class |\n")
	b.WriteString("|---|---|---|---|---|\n")
	missing := 0
	for _, row := range gate {
		class := "extracted"
		if row.Missing {
			class = emptyClassExtractionMissing
			missing++
		}
		fmt.Fprintf(b, "| %s | %s | %d | %d | %s |\n",
			mdCell(row.EpisodeUUID), mdCell(row.Topic), row.Nodes, row.Facts, class)
	}
	breaker := "not triggered"
	if missing > extractionMissingBreaker {
		breaker = "triggered: the retrieval round was aborted because its emptiness verdicts could not be attributed"
	}
	fmt.Fprintf(b, "\nBreaker outcome: %d of %d episode(s) are %s, threshold is more than %d; %s.\n\n",
		missing, len(gate), emptyClassExtractionMissing, extractionMissingBreaker, breaker)
}

func renderRawOutput(b *strings.Builder, stdout []byte) {
	b.WriteString("## Raw output\n\n")
	if stdout == nil {
		b.WriteString("stdout.txt was removed by the credential scan; its content is not reproduced here.\n\n")
		return
	}
	fence := fenceFor(stdout)
	fmt.Fprintf(b, "%stext\n", fence)
	b.Write(stdout)
	if len(stdout) > 0 && stdout[len(stdout)-1] != '\n' {
		b.WriteString("\n")
	}
	fmt.Fprintf(b, "%s\n\n", fence)
}

// fenceFor picks a backtick fence longer than any run inside the content, so a
// captured line that itself contains a fence cannot break the block.
func fenceFor(content []byte) string {
	longest, run := 0, 0
	for _, c := range content {
		if c == '`' {
			run++
			if run > longest {
				longest = run
			}
			continue
		}
		run = 0
	}
	return strings.Repeat("`", max(3, longest+1))
}

func renderPerQueryPools(b *strings.Builder, emptyClasses []queryEmptyClass) {
	b.WriteString("## Per-query pools\n\n")
	fmt.Fprintf(b, "Every retained pool is in %s/ as <query-id>-nodes.json and <query-id>-facts.json, each a JSON object mapping row UUID to the verbatim row from the envelope, so every cluster verdict is re-derivable from the record.\n\n", poolsDirName)
	if len(emptyClasses) == 0 {
		b.WriteString("No query recorded a per-query emptiness class in this run.\n\n")
		return
	}
	b.WriteString("| query | pool | empty_class |\n")
	b.WriteString("|---|---|---|\n")
	for _, row := range emptyClasses {
		fmt.Fprintf(b, "| %s | %s | %s |\n", mdCell(row.QueryID), mdCell(row.Pool), mdCell(row.Class))
	}
	b.WriteString("\nThese classes are reported separately here and in the extraction gate record; they are NOT absorbed into the aggregate not_applicable count.\n\n")
}

func renderScoreObservations(b *strings.Builder) {
	b.WriteString("## Score observations\n\n")
	fmt.Fprintf(b, "Every captured pre-fusion channel measurement is in %s, one JSON object per row: tool, group, method, count, min, max, cosine_converted, has_threshold. The extrema are recorded per channel at capture time rather than re-aggregated here.\n\n", scoresArtifactName)
}

func renderFindings(b *strings.Builder, obs []Observation) {
	b.WriteString("## Findings\n\n")
	flagged := 0
	for _, o := range obs {
		if o.Verdict != VerdictFlagged {
			continue
		}
		flagged++
		fmt.Fprintf(b, "- FLAG %s (%s): %s\n", o.Scenario, o.Tier, o.Reason)
		if len(o.Values) > 0 {
			fmt.Fprintf(b, "  - measured: %s\n", renderValues(o.Values))
		}
	}
	if flagged == 0 {
		b.WriteString("No finding: no observation was flagged in this run.\n")
	}
	b.WriteString("\n")
}

func renderFailedPaths(b *strings.Builder) {
	b.WriteString("## Failed paths\n\n")
	b.WriteString("none — no command was tried and abandoned in this run.\n\n")
}

func renderSanitization(b *strings.Builder, scan scanOutcome) {
	b.WriteString("## Sanitization\n\n")
	labels := "none"
	if len(scan.NeedleLabels) > 0 {
		labels = strings.Join(scan.NeedleLabels, ", ")
	}
	fmt.Fprintf(b, "- needle classes checked: %d (%s)\n", len(scan.NeedleLabels), labels)
	fmt.Fprintf(b, "- needles checked (non-empty): %d\n", scan.NeedlesChecked)
	fmt.Fprintf(b, "- empty-valued needles skipped: %d\n", scan.EmptySkipped)
	fmt.Fprintf(b, "- short-valued needles skipped (under %d characters): %d\n", minNeedleLength, scan.ShortSkipped)
	fmt.Fprintf(b, "- artifacts scanned: %d\n", len(scan.ArtifactsScanned))
	for _, artifact := range scan.ArtifactsScanned {
		fmt.Fprintf(b, "  - %s\n", artifact)
	}
	fmt.Fprintf(b, "- stdout scanned: %s\n", yesNo(scan.StdoutScanned))
	if len(scan.Hits) == 0 {
		b.WriteString("- hits: none\n")
	} else {
		fmt.Fprintf(b, "- hits: %d\n", len(scan.Hits))
		for _, hit := range scan.Hits {
			fmt.Fprintf(b, "  - %s — needle class %s — %s\n", hit.Artifact, hit.NeedleLabel, hit.Remediation)
		}
	}
	if scan.QuarantineDir != "" {
		fmt.Fprintf(b, "- quarantine directory: %s\n", scan.QuarantineDir)
	}
	configStatement := "not asserted for this run"
	if scan.ConfigReadOnly {
		configStatement = configReadOnlyStatement
	}
	fmt.Fprintf(b, "- SEC-2: %s\n", configStatement)
	fmt.Fprintf(b, "- terminal echo limit: %s\n\n", terminalEchoLimit)
}

func yesNo(v bool) string {
	if v {
		return "yes"
	}
	return "no"
}

func renderInventory(b *strings.Builder, inventory []artifactEntry) {
	b.WriteString("## Artifact inventory\n\n")
	if len(inventory) == 0 {
		b.WriteString("No artifact was written before this record.\n\n")
		return
	}
	b.WriteString("| artifact | bytes |\n")
	b.WriteString("|---|---|\n")
	for _, entry := range inventory {
		fmt.Fprintf(b, "| %s | %d |\n", mdCell(entry.Path), entry.Size)
	}
	fmt.Fprintf(b, "\n- %s — this record (not listed above: an artifact's size cannot include the table that names it)\n\n", evidenceRecordName)
}
