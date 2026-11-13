// TASK-017 offline tests: the credential scan, quarantine remediation, the
// canonical record's heading order, the distinct extraction-gate and per-query
// emptiness rendering, and the results.json security-abort ordering.
//
// Everything here is synthetic: the planted values appear in no configuration,
// nothing reads the deployed agent config, and no test writes outside its own temp
// directory. A needle VALUE is never rendered in a failure message.
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// testNeedles is the synthetic needle set. The empty entry must be skipped by
// every scan path.
var testNeedles = []secretNeedle{
	{Label: "bot-token", Value: "PLANTED-TOKEN-9f3c"},
	{Label: "model-key", Value: "PLANTED-KEY-77ab"},
	{Label: "empty-key", Value: ""},
}

func TestScanDetectsPlantedSecret(t *testing.T) {
	content := []byte("an envelope body that leaked PLANTED-KEY-77ab into the raw field")
	hits := scanContent(content, testNeedles)
	if len(hits) != 1 {
		t.Fatalf("scanContent found %d hit(s), want exactly one", len(hits))
	}
	if hits[0].NeedleLabel != "model-key" {
		t.Fatalf("hit label = %q, want model-key", hits[0].NeedleLabel)
	}
	if strings.Contains(hits[0].Artifact, "PLANTED-KEY-77ab") {
		t.Error("the hit artifact field carries the planted value")
	}
	if strings.Contains(hits[0].NeedleLabel, "PLANTED-KEY-77ab") {
		t.Error("the hit label field carries the planted value")
	}
	rendered := strings.Join([]string{hits[0].Artifact, hits[0].NeedleLabel, hits[0].Remediation}, "|")
	if strings.Contains(rendered, "PLANTED-KEY-77ab") {
		t.Error("the rendered hit carries the planted value")
	}

	if clean := scanContent([]byte("no credential here"), testNeedles); len(clean) != 0 {
		t.Fatalf("scanContent on clean content found %d hit(s), want none", len(clean))
	}
}

func TestScanSkipsEmptyNeedles(t *testing.T) {
	out := newScanOutcome(testNeedles)
	if out.NeedlesChecked != 2 {
		t.Fatalf("NeedlesChecked = %d, want 2", out.NeedlesChecked)
	}
	if out.EmptySkipped != 1 {
		t.Fatalf("EmptySkipped = %d, want 1", out.EmptySkipped)
	}
	if !reflect.DeepEqual(out.NeedleLabels, []string{"bot-token", "model-key"}) {
		t.Fatalf("NeedleLabels = %v, want the two non-empty class names in sorted order", out.NeedleLabels)
	}

	// An empty needle would match every artifact, including empty content.
	for _, content := range [][]byte{nil, []byte(""), []byte("arbitrary text")} {
		if hits := scanContent(content, testNeedles); len(hits) != 0 {
			t.Fatalf("scanContent on %d-byte content found %d hit(s); an empty-valued needle must never match", len(content), len(hits))
		}
	}
}

// TestScanContentLengthFloor proves the scan's length floor: a needle one
// character below it never matches even when it appears verbatim, a needle
// exactly at it still matches, and a long secret still reports its label only.
func TestScanContentLengthFloor(t *testing.T) {
	belowFloor := strings.Repeat("k", minNeedleLength-1)
	atFloor := strings.Repeat("f", minNeedleLength)
	longSecret := "PLANTED-LONG-SECRET-2f19c7d4e8"
	needles := []secretNeedle{
		{Label: "below-floor", Value: belowFloor},
		{Label: "at-floor", Value: atFloor},
		{Label: "long-secret", Value: longSecret},
	}

	// A short needle embedded verbatim in ordinary safe text is not a hit.
	shortContent := fmt.Appendf(nil, "the model bge-%s appears in a filename", belowFloor)
	if hits := scanContent(shortContent, needles); len(hits) != 0 {
		t.Fatalf("scanContent found %d hit(s) for a needle below the %d-character floor; a short placeholder must never quarantine safe text", len(hits), minNeedleLength)
	}

	// A needle exactly at the floor is searched normally.
	floorHits := scanContent(fmt.Appendf(nil, "leak %s here", atFloor), needles)
	if len(floorHits) != 1 || floorHits[0].NeedleLabel != "at-floor" {
		t.Fatalf("hits = %+v, want exactly one at-floor hit for a needle at the floor length", floorHits)
	}

	// A long secret still matches and carries its label only.
	longHits := scanContent(fmt.Appendf(nil, "raw field carried %s verbatim", longSecret), needles)
	if len(longHits) != 1 || longHits[0].NeedleLabel != "long-secret" {
		t.Fatalf("hits = %+v, want exactly one long-secret hit for a long planted secret", longHits)
	}
	if strings.Contains(longHits[0].NeedleLabel, longSecret) || strings.Contains(longHits[0].Artifact, longSecret) {
		t.Error("the hit carries the planted value instead of its label")
	}
}

// TestScanOutcomeLengthFloor proves the counters agree with the scan: short
// needles are counted apart, never as checked and never as label classes.
func TestScanOutcomeLengthFloor(t *testing.T) {
	belowFloor := strings.Repeat("k", minNeedleLength-1)
	needles := []secretNeedle{
		{Label: "bot-token", Value: "PLANTED-TOKEN-9f3c"},
		{Label: "short-placeholder", Value: belowFloor},
		{Label: "empty-key", Value: ""},
	}
	out := newScanOutcome(needles)

	if out.ShortSkipped != 1 {
		t.Fatalf("ShortSkipped = %d, want 1", out.ShortSkipped)
	}
	if out.NeedlesChecked != 1 {
		t.Fatalf("NeedlesChecked = %d, want 1: a skipped short needle must not count as checked", out.NeedlesChecked)
	}
	if out.EmptySkipped != 1 {
		t.Fatalf("EmptySkipped = %d, want 1: the empty needle keeps its own counter", out.EmptySkipped)
	}
	if !reflect.DeepEqual(out.NeedleLabels, []string{"bot-token"}) {
		t.Fatalf("NeedleLabels = %v, want only the searched class name", out.NeedleLabels)
	}

	rendered := renderScanOnly(out)
	want := fmt.Sprintf("- short-valued needles skipped (under %d characters): 1\n", minNeedleLength)
	if !strings.Contains(rendered, want) {
		t.Fatalf("the Sanitization section does not state the length floor: want a line containing %q", want)
	}
}

func TestScanNeverPrintsNeedle(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "envelopes", "1-search_nodes.json")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("temp setup: %v", err)
	}
	if err := os.WriteFile(path, []byte(`{"raw":"PLANTED-KEY-77ab"}`), 0o644); err != nil {
		t.Fatalf("temp setup: %v", err)
	}

	out := newScanOutcome(testNeedles)
	out.QuarantineDir = filepath.Join(dir, "quarantine")
	if err := os.MkdirAll(out.QuarantineDir, 0o755); err != nil {
		t.Fatalf("temp setup: %v", err)
	}
	if err := scanAndRemediateFile(path, testNeedles, out); err != nil {
		t.Fatalf("scanAndRemediateFile returned an error on a readable planted artifact: %v", err)
	}

	if len(out.Hits) != 1 || out.Hits[0].NeedleLabel != "model-key" {
		t.Fatalf("hits = %+v, want one model-key hit", out.Hits)
	}
	serialized, err := json.Marshal(out)
	if err != nil {
		t.Fatalf("serialize scan outcome: %v", err)
	}
	if !strings.Contains(string(serialized), "model-key") {
		t.Error("the serialized scan outcome does not carry the needle label")
	}
	if strings.Contains(string(serialized), "PLANTED-KEY-77ab") {
		t.Error("the serialized scan outcome carries the planted value")
	}
	rendered := renderScanOnly(out)
	if !strings.Contains(rendered, "model-key") {
		t.Error("the rendered sanitization text does not carry the needle label")
	}
	if strings.Contains(rendered, "PLANTED-KEY-77ab") {
		t.Error("the rendered sanitization text carries the planted value")
	}
}

func TestQuarantineOutsideTrackedTree(t *testing.T) {
	root := t.TempDir()
	evidenceDir := filepath.Join(root, "evidence")
	if err := os.MkdirAll(evidenceDir, 0o755); err != nil {
		t.Fatalf("temp setup: %v", err)
	}
	path := filepath.Join(evidenceDir, "traffic-chat.jsonl")
	content := []byte("leak PLANTED-TOKEN-9f3c")
	if err := os.WriteFile(path, content, 0o644); err != nil {
		t.Fatalf("temp setup: %v", err)
	}

	out := newScanOutcome(testNeedles)
	if err := scanAndRemediateFile(path, testNeedles, out); err != nil {
		t.Fatalf("scanAndRemediateFile returned an error: %v", err)
	}
	t.Cleanup(func() {
		if out.QuarantineDir != "" {
			_ = os.RemoveAll(out.QuarantineDir)
		}
	})

	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("the offending artifact still exists at its original path (stat error: %v)", err)
	}
	if out.QuarantineDir == "" {
		t.Fatal("the outcome did not record a quarantine directory")
	}
	if strings.HasPrefix(out.QuarantineDir, root) || strings.HasPrefix(out.QuarantineDir, evidenceDir) {
		t.Fatalf("the quarantine directory %q is inside the tracked tree %q", out.QuarantineDir, root)
	}

	entries, err := os.ReadDir(out.QuarantineDir)
	if err != nil {
		t.Fatalf("read the quarantine directory: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("quarantine holds %d file(s), want 1", len(entries))
	}
	copied, err := os.ReadFile(filepath.Join(out.QuarantineDir, entries[0].Name()))
	if err != nil {
		t.Fatalf("read the quarantined copy: %v", err)
	}
	if string(copied) != string(content) {
		t.Error("the quarantined copy does not hold the original bytes")
	}
	if len(out.Hits) != 1 || !strings.Contains(out.Hits[0].Remediation, "quarantined") {
		t.Fatalf("hits = %+v, want one hit naming the quarantine remediation", out.Hits)
	}
}

// renderScanOnly renders the sanitization section alone, so the never-print
// property is exercised on exactly the text the record carries.
func renderScanOnly(out *scanOutcome) string {
	var b strings.Builder
	renderSanitization(&b, *out)
	return b.String()
}

func TestRenderRecordCanonicalHeadings(t *testing.T) {
	prov := provenance{
		RunDir:      "/repo/features/graphtools-testsuite/evidence/20260101T000000Z",
		Timestamp:   "2026-01-01T00:00:00Z",
		Environment: "docker 27.0.0, compose 2.29.0, linux/amd64, go1.27.1",
		Command:     "go run ./tests/graphtools-e2e/ --config-path bin/config-agent.yaml",
	}
	obs := []Observation{
		{Scenario: "contract-scope-guard", Tier: TierContract, Verdict: VerdictPass},
		{Scenario: "mutate-node-delete", Tier: TierRelevance, Verdict: VerdictFlagged,
			Reason: "rebuild produced an empty summary", Values: map[string]string{"rebuild": "empty"}},
	}
	summary := runSummary{Total: 2, RelevanceFlagged: 1}
	stdout := []byte("PASS contract-scope-guard\nFLAG mutate-node-delete: rebuild produced an empty summary\nRESULT outcome=passed failed=0 total=2 contract_failed=0 relevance_flagged=1 not_applicable=0\n")
	scan := newScanOutcome(testNeedles)
	scan.StdoutScanned = true

	record := renderRecord(prov, obs, summary, OutcomePassed, 0, stdout, *scan,
		[]artifactEntry{{Path: "results.json", Size: 42}}, nil, nil, nil, nil, nil)

	// Canonical relative order first, then the feature sections interleaved.
	order := []string{
		"# Evidence: graphtools-e2e — memgraph — 20260101T000000Z",
		"## Command",
		"## Exit status and skips",
		"## Provenance",
		"## Verdict table",
		"## Extraction gate",
		"## Raw output",
		"## Per-query pools",
		"## Score observations",
		"## Findings",
		"## Failed paths",
		"## Sanitization",
		"## Artifact inventory",
	}
	last := -1
	for _, heading := range order {
		idx := strings.Index(record, fmt.Sprintf("%s\n", heading))
		if idx < 0 {
			t.Fatalf("heading %q is missing from the record", heading)
		}
		if idx <= last {
			t.Fatalf("heading %q appears out of order", heading)
		}
		last = idx
	}

	// The canonical subset keeps its relative order explicitly.
	canonical := []string{"## Command", "## Exit status and skips", "## Raw output", "## Failed paths", "## Sanitization"}
	last = -1
	for _, heading := range canonical {
		idx := strings.Index(record, fmt.Sprintf("%s\n", heading))
		if idx <= last {
			t.Fatalf("canonical heading %q is out of order", heading)
		}
		last = idx
	}

	if !strings.Contains(record, string(stdout)) {
		t.Error("the Raw output section does not embed the stdout verbatim")
	}
	if !strings.Contains(record, "RESULT outcome=passed") {
		t.Error("the RESULT line is not carried into the record")
	}
	if !strings.Contains(record, "FLAG mutate-node-delete") {
		t.Error("the flagged observation is not rendered under Findings")
	}
}

func TestRenderRecordExtractionGate(t *testing.T) {
	gate := []episodeGateRow{
		{EpisodeUUID: "ep-1", Topic: "bike", Nodes: 0, Facts: 0, Missing: true},
		{EpisodeUUID: "ep-2", Topic: "garden", Nodes: 3, Facts: 2, Missing: false},
		{EpisodeUUID: "ep-3", Topic: "attic", Nodes: 5, Facts: 3, Missing: false, Truncated: true},
	}
	emptyClasses := []queryEmptyClass{
		{QueryID: "q1", Pool: poolKindFacts, Class: emptyClassExtractionMissing},
		{QueryID: "q2", Pool: poolKindNodes, Class: emptyClassRetrievalEmpty},
	}
	summary := runSummary{Total: 4, NotApplicable: 2}
	prov := provenance{RunDir: "/repo/features/graphtools-testsuite/evidence/20260101T000000Z", Timestamp: "2026-01-01T00:00:00Z"}
	scan := newScanOutcome(nil)

	record := renderRecord(prov, nil, summary, OutcomePassed, 0, []byte("RESULT outcome=passed\n"), *scan, nil, gate, emptyClasses, nil, nil, nil)

	gateIdx := strings.Index(record, "## Extraction gate\n")
	rawIdx := strings.Index(record, "## Raw output\n")
	if gateIdx < 0 || rawIdx < 0 || gateIdx > rawIdx {
		t.Fatal("the distinct Extraction gate section is missing or misplaced")
	}
	gateSection := record[gateIdx:rawIdx]
	for _, want := range []string{"ep-1", "bike", "EXTRACTION-MISSING", "ep-2", "garden", "extracted", "ep-3", "attic", "(truncated)", "Breaker outcome"} {
		if !strings.Contains(gateSection, want) {
			t.Fatalf("the Extraction gate section does not contain %q", want)
		}
	}

	poolsIdx := strings.Index(record, "## Per-query pools\n")
	scoresIdx := strings.Index(record, "## Score observations\n")
	if poolsIdx < 0 || scoresIdx < 0 || poolsIdx > scoresIdx {
		t.Fatal("the Per-query pools section is missing or misplaced")
	}
	poolsSection := record[poolsIdx:scoresIdx]
	for _, want := range []string{"q1", "q2", emptyClassExtractionMissing, emptyClassRetrievalEmpty, "NOT absorbed"} {
		if !strings.Contains(poolsSection, want) {
			t.Fatalf("the Per-query pools section does not contain %q", want)
		}
	}

	// The aggregate count is the caller's summary untouched: the per-query
	// classes never increment it.
	if !strings.Contains(record, "not-applicable verdicts: 2 ") {
		t.Fatal("the aggregate not-applicable count is not the summary's own value")
	}
	if strings.Contains(record, "not-applicable verdicts: 4 ") || strings.Contains(record, "not-applicable verdicts: 6 ") {
		t.Fatal("the per-query classes were folded into the aggregate not-applicable count")
	}
}

func TestResultsJSONRoundTrip(t *testing.T) {
	original := resultsRecord{
		RunDir:   "/repo/features/graphtools-testsuite/evidence/20260101T000000Z",
		Outcome:  string(OutcomePassed),
		ExitCode: 0,
		Abort:    string(abortNone),
		Summary:  summaryRecord{Total: 3, ContractFailed: 1, RelevanceFlagged: 1, NotApplicable: 1},
		Observations: []observationRecord{
			{Scenario: "search-retrieval", Tier: string(TierRelevance), Verdict: string(VerdictFlagged),
				Reason: "empty pool", Values: map[string]string{"query": "q01", "empty_class": "RETRIEVAL-EMPTY"}},
		},
		ExtractionGate: []episodeGateRow{
			{EpisodeUUID: "ep-1", Topic: "bike", Nodes: 0, Facts: 0, Missing: true},
		},
		QueryEmptyClasses: []queryEmptyClass{
			{QueryID: "q01", Pool: poolKindFacts, Class: emptyClassRetrievalEmpty},
		},
	}

	data, err := json.Marshal(original)
	if err != nil {
		t.Fatalf("marshal results: %v", err)
	}
	var decoded resultsRecord
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("unmarshal results: %v", err)
	}
	if !reflect.DeepEqual(decoded, original) {
		t.Fatalf("round trip changed the record:\n got %+v\nwant %+v", decoded, original)
	}

	// Stable keys: a machine reader sees the distinct fields under their names.
	for _, key := range []string{"run_dir", "outcome", "exit_code", "abort", "summary", "observations", "extraction_gate", "query_empty_classes"} {
		if !strings.Contains(string(data), `"`+key+`"`) {
			t.Fatalf("results.json is missing the stable key %q", key)
		}
	}
}

func TestResultsJSONReflectsSecurityAbort(t *testing.T) {
	runDir := t.TempDir()
	r := &run{
		runDir:      runDir,
		secrets:     secretSet{needles: testNeedles},
		envelopeLog: &envelopeSink{},
	}
	r.envelopeLog.record("search_nodes", `{"query":"q01"}`, "raw envelope that leaked PLANTED-KEY-77ab", nil, 0)

	if err := writeEvidence(context.TODO(), r); err != nil {
		t.Fatalf("writeEvidence returned an error; a scan hit is recorded as an abort, not a write failure: %v", err)
	}
	t.Cleanup(func() {
		if r.scanOutcome != nil && r.scanOutcome.QuarantineDir != "" {
			_ = os.RemoveAll(r.scanOutcome.QuarantineDir)
		}
	})

	if r.abort != abortSecurity {
		t.Fatalf("r.abort = %q after a planted-needle hit, want %q", r.abort, abortSecurity)
	}
	results, err := readResults(t, runDir)
	if err != nil {
		t.Fatal(err)
	}
	if results.Outcome != string(OutcomeSecurityFailure) || results.ExitCode != 1 {
		t.Fatalf("results.json = outcome %q exit %d, want security-failure / 1 (results.json must be written after the scan)", results.Outcome, results.ExitCode)
	}
	// The leaking envelope must not remain on a tracked path.
	if _, err := os.Stat(filepath.Join(runDir, envelopesDirName, "1-search_nodes.json")); !os.IsNotExist(err) {
		t.Fatalf("the leaking envelope still exists in the run directory (stat error: %v)", err)
	}
}

func TestFinalizeStdoutHitForcesExit(t *testing.T) {
	runDir := t.TempDir()
	r := &run{
		runDir:      runDir,
		secrets:     secretSet{needles: testNeedles},
		envelopeLog: &envelopeSink{},
	}
	if err := writeEvidence(context.TODO(), r); err != nil {
		t.Fatalf("writeEvidence returned an error before the late hit: %v", err)
	}
	r.stdoutRecord = []byte("PASS contract-scope-guard\nOBS  search-retrieval: query=q01\nleaked PLANTED-KEY-77ab\nRESULT outcome=passed failed=0 total=1 contract_failed=0 relevance_flagged=0 not_applicable=0\n")

	err := finalizeStdoutEvidence(context.TODO(), r)
	t.Cleanup(func() {
		if r.scanOutcome != nil && r.scanOutcome.QuarantineDir != "" {
			_ = os.RemoveAll(r.scanOutcome.QuarantineDir)
		}
	})

	if err == nil {
		t.Fatal("finalizeStdoutEvidence returned nil after a late stdout needle hit; main's exit override would then exit 0")
	}
	if !strings.Contains(err.Error(), "model-key") {
		t.Errorf("the security error does not name the needle class: %v", err)
	}
	if strings.Contains(err.Error(), "PLANTED-KEY-77ab") {
		t.Error("the security error carries the planted value")
	}
	if _, statErr := os.Stat(filepath.Join(runDir, stdoutArtifactName)); !os.IsNotExist(statErr) {
		t.Fatalf("stdout.txt was not remediated (stat error: %v)", statErr)
	}

	results, readErr := readResults(t, runDir)
	if readErr != nil {
		t.Fatal(readErr)
	}
	if results.Outcome != string(OutcomeSecurityFailure) || results.ExitCode != 1 {
		t.Fatalf("results.json = outcome %q exit %d after the late hit, want security-failure / 1", results.Outcome, results.ExitCode)
	}

	record, readRecordErr := os.ReadFile(filepath.Join(runDir, evidenceRecordName))
	if readRecordErr != nil {
		t.Fatalf("the replacement record is missing: %v", readRecordErr)
	}
	if strings.Contains(string(record), "PLANTED-KEY-77ab") {
		t.Error("the committed record contains the planted value")
	}
	if !strings.Contains(string(record), "## Sanitization") {
		t.Error("the replacement record does not keep the canonical headings")
	}
}

func TestFinalizeRefusesIncompletePhaseOne(t *testing.T) {
	runDir := t.TempDir()
	// Inject a phase-1 failure that leaves the run directory writable: the
	// chat traffic artifact's path is a directory, so its write fails while
	// every later path (stdout.txt, record.md) would still succeed. That keeps
	// the flag check the ONLY reason finalize can refuse here.
	blocked := filepath.Join(runDir, trafficDirName, "chat.jsonl")
	if err := os.MkdirAll(blocked, 0o755); err != nil {
		t.Fatalf("inject a phase-1 failure: %v", err)
	}
	r := &run{
		runDir:      runDir,
		secrets:     secretSet{needles: testNeedles},
		envelopeLog: &envelopeSink{},
	}
	if err := writeEvidence(context.TODO(), r); err == nil {
		t.Fatal("writeEvidence returned nil although the chat traffic artifact could not be written")
	}
	if r.scanOutcome == nil || r.scanOutcome.Phase1Complete {
		t.Fatal("the phase-1 flag is set although the phase-1 pass failed")
	}

	r.stdoutRecord = []byte("RESULT outcome=passed failed=0 total=0 contract_failed=0 relevance_flagged=0 not_applicable=0\n")
	err := finalizeStdoutEvidence(context.TODO(), r)
	t.Cleanup(func() {
		if r.scanOutcome != nil && r.scanOutcome.QuarantineDir != "" {
			_ = os.RemoveAll(r.scanOutcome.QuarantineDir)
		}
	})
	if err == nil {
		t.Fatal("finalizeStdoutEvidence returned nil after an incomplete phase-1 pass; main's exit override would then exit 0 with no machine record")
	}
	for _, want := range []string{"did not complete", "rerun"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("the phase-1 error does not contain %q: %v", want, err)
		}
	}
}

func TestFinalizeCleanPhaseOneReturnsNil(t *testing.T) {
	runDir := t.TempDir()
	r := &run{
		runDir:      runDir,
		secrets:     secretSet{needles: testNeedles},
		envelopeLog: &envelopeSink{},
	}
	r.envelopeLog.record("search_nodes", `{"query":"q01"}`, `{"results":[]}`, nil, 0)
	if err := writeEvidence(context.TODO(), r); err != nil {
		t.Fatalf("writeEvidence returned an error on a clean phase-1 pass: %v", err)
	}
	if r.scanOutcome == nil || !r.scanOutcome.Phase1Complete {
		t.Fatal("the phase-1 flag is not set after a complete phase-1 pass")
	}
	r.stdoutRecord = []byte("PASS search-retrieval\nRESULT outcome=passed failed=0 total=1 contract_failed=0 relevance_flagged=0 not_applicable=0\n")

	if err := finalizeStdoutEvidence(context.TODO(), r); err != nil {
		t.Fatalf("finalizeStdoutEvidence returned %v on a clean run; the phase-1 check must not fire on the normal path", err)
	}
	results, err := readResults(t, runDir)
	if err != nil {
		t.Fatal(err)
	}
	if results.Outcome != string(OutcomePassed) || results.ExitCode != 0 {
		t.Fatalf("results.json = outcome %q exit %d on a clean run, want passed / 0", results.Outcome, results.ExitCode)
	}
	if _, err := os.Stat(filepath.Join(runDir, evidenceRecordName)); err != nil {
		t.Fatalf("the canonical record is missing on a clean run: %v", err)
	}
}

// readResults loads results.json from a run directory.
func readResults(t *testing.T, runDir string) (resultsRecord, error) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(runDir, resultsArtifactName))
	if err != nil {
		return resultsRecord{}, err
	}
	var results resultsRecord
	if err := json.Unmarshal(data, &results); err != nil {
		return resultsRecord{}, err
	}
	return results, nil
}

// TestWriteCandidatesArtifactJoinAndShape pins the candidates.jsonl contract:
// one line per observed candidate, identity fields originating from the
// harness pool, cosine_raw on cosine legs only, and no content fields.
func TestWriteCandidatesArtifactJoinAndShape(t *testing.T) {
	const decoyName = "Decoy Leaked Name"
	const decoyFact = "decoy fact text that must never reach an artifact"

	// The decoys ride in content-bearing pool fields the candidate writer
	// does not read (the raw envelope and cluster assignments), so an
	// implementation that over-serializes the pool would leak them.
	r := &run{searchRound: &searchRoundState{
		Ran: true,
		Pools: []poolResult{
			{
				QueryID:     "q03",
				Tool:        "search_nodes",
				SinkSeq:     7,
				RawEnvelope: `{"results":[{"uuid":"node-cos","fact":"` + decoyFact + `"}]}`,
				Assignments: []ClusterAssignment{{Topic: decoyName}},
				Scores: []scoreRow{
					{
						Tool:   "search_nodes",
						Group:  "42",
						Method: "bm25",
						Count:  1,
						Candidates: []candidateRow{
							{Method: "bm25", UUID: "node-below", Score: 0.25, Admitted: false},
						},
					},
					{
						Tool:   "search_nodes",
						Group:  "42",
						Method: "cosine_similarity",
						Count:  1,
						Candidates: []candidateRow{
							{Method: "cosine_similarity", UUID: "node-cos", Score: 0.8, CosineRaw: 0.6, Admitted: true},
						},
					},
				},
			},
			{
				QueryID:     "q05",
				Tool:        "search_memory_facts",
				SinkSeq:     8,
				RawEnvelope: `{"results":[{"uuid":"fact-cos","name":"` + decoyName + `"}]}`,
				Scores: []scoreRow{
					{
						Tool:   "search_memory_facts",
						Group:  "42",
						Method: "bm25",
						Count:  1,
						Candidates: []candidateRow{
							{Method: "bm25", UUID: "fact-below", Score: 0.4, Admitted: false},
						},
					},
					{
						Tool:   "search_memory_facts",
						Group:  "42",
						Method: "cosine_similarity",
						Count:  1,
						Candidates: []candidateRow{
							{Method: "cosine_similarity", UUID: "fact-cos", Score: 0.7, CosineRaw: 0.4, Admitted: true},
						},
					},
				},
			},
		},
	}}

	w := &evidenceWriter{runDir: t.TempDir(), outcome: newScanOutcome(nil)}
	if err := w.writeCandidates(r); err != nil {
		t.Fatalf("writeCandidates: %v", err)
	}
	data, err := os.ReadFile(filepath.Join(w.runDir, candidatesArtifactName))
	if err != nil {
		t.Fatalf("candidates artifact is missing: %v", err)
	}
	if len(data) == 0 {
		t.Fatal("candidates artifact is empty, want one line per observed candidate")
	}
	if strings.Contains(string(data), decoyName) || strings.Contains(string(data), decoyFact) {
		t.Error("a decoy content string reached candidates.jsonl; the artifact must carry identities and counts only")
	}

	lines := strings.Split(strings.TrimSuffix(string(data), "\n"), "\n")
	if len(lines) != 4 {
		t.Fatalf("candidates.jsonl has %d lines, want 4 (two pools, one lexical and one cosine candidate each)", len(lines))
	}

	allowedKeys := map[string]bool{
		"query": true, "tool": true, "seq": true, "leg": true,
		"uuid": true, "score": true, "cosine_raw": true, "admitted": true,
	}
	want := []candidateArtifact{
		{Query: "q03", Tool: "search_nodes", Seq: 7, Leg: "bm25", UUID: "node-below", Score: 0.25, Admitted: false},
		{Query: "q03", Tool: "search_nodes", Seq: 7, Leg: "cosine_similarity", UUID: "node-cos", Score: 0.8, CosineRaw: 0.6, Admitted: true},
		{Query: "q05", Tool: "search_memory_facts", Seq: 8, Leg: "bm25", UUID: "fact-below", Score: 0.4, Admitted: false},
		{Query: "q05", Tool: "search_memory_facts", Seq: 8, Leg: "cosine_similarity", UUID: "fact-cos", Score: 0.7, CosineRaw: 0.4, Admitted: true},
	}
	for i, line := range lines {
		var keys map[string]json.RawMessage
		if err := json.Unmarshal([]byte(line), &keys); err != nil {
			t.Fatalf("line %d is not a JSON object: %v", i, err)
		}
		for key := range keys {
			if !allowedKeys[key] {
				t.Errorf("line %d carries the unexpected key %q", i, key)
			}
		}
		_, hasCosineRaw := keys["cosine_raw"]
		if want[i].Leg == "bm25" && hasCosineRaw {
			t.Errorf("line %d is a lexical line but carries cosine_raw", i)
		}
		if want[i].Leg == "cosine_similarity" && !hasCosineRaw {
			t.Errorf("line %d is a cosine line but carries no cosine_raw", i)
		}

		var got candidateArtifact
		if err := json.Unmarshal([]byte(line), &got); err != nil {
			t.Fatalf("line %d does not decode as a candidate row: %v", i, err)
		}
		if got != want[i] {
			t.Errorf("line %d = %+v, want %+v (identity must come from the pool)", i, got, want[i])
		}
	}
	if want[0].Admitted || want[2].Admitted {
		t.Fatal("fixture error: the below-floor lexical rows must be rejected")
	}

	// An absent round still writes the artifact, empty rather than missing.
	t.Run("absent round writes an empty file", func(t *testing.T) {
		emptyWriter := &evidenceWriter{runDir: t.TempDir(), outcome: newScanOutcome(nil)}
		if err := emptyWriter.writeCandidates(&run{}); err != nil {
			t.Fatalf("writeCandidates on an absent round: %v", err)
		}
		empty, err := os.ReadFile(filepath.Join(emptyWriter.runDir, candidatesArtifactName))
		if err != nil {
			t.Fatalf("an absent round left no candidates artifact: %v", err)
		}
		if len(empty) != 0 {
			t.Fatalf("an absent round wrote %d bytes, want an empty file", len(empty))
		}
	})
}

// --- Acceptance measurement reports (recall count-ratio, compliance
// heuristic, provenance/selection). Fakes only: synthetic rows and items.

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func latinItems(n int) []string {
	items := make([]string, n)
	for i := range items {
		items[i] = fmt.Sprintf("English item %d", i+1)
	}
	return items
}

const cyrillicItem = "Привет мир"

func TestRecallMicroAverage(t *testing.T) {
	report := buildRecallReport([]recallInput{
		{EpisodeUUID: "ep-1", Topic: "alpha", StoredFacts: 8, Expected: 10},
		{EpisodeUUID: "ep-2", Topic: "beta", StoredFacts: 9, Expected: 10},
		{EpisodeUUID: "ep-3", Topic: "gamma", StoredFacts: 10, Expected: 10},
	})
	wantRatios := []float64{0.8, 0.9, 1.0}
	for i, want := range wantRatios {
		if math.Abs(report.Rows[i].Ratio-want) > 1e-12 {
			t.Errorf("row %d ratio = %v, want %v", i, report.Rows[i].Ratio, want)
		}
	}
	if !report.Evaluated || math.Abs(report.Aggregate-(27.0/30.0)) > 1e-12 {
		t.Fatalf("aggregate = %v (evaluated %t), want the micro-average 27/30", report.Aggregate, report.Evaluated)
	}
	if report.StoredFacts != 27 || report.Expected != 30 || report.Covered != 3 {
		t.Errorf("sums = %d/%d covered %d, want 27/30 covered 3", report.StoredFacts, report.Expected, report.Covered)
	}
	if !report.Passed {
		t.Error("27/30 = 0.9 is above the 0.85 bar but the report is not PASS")
	}
	var b strings.Builder
	renderRecallReport(&b, report)
	for _, want := range []string{"recall: PASS", "27/30", "0.9000"} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("the rendered recall report is missing %q", want)
		}
	}

	t.Run("below target names the B3 investigation and the lever decision", func(t *testing.T) {
		report := buildRecallReport([]recallInput{
			{EpisodeUUID: "ep-1", Topic: "alpha", StoredFacts: 5, Expected: 10},
			{EpisodeUUID: "ep-2", Topic: "beta", StoredFacts: 6, Expected: 10},
		})
		if report.Passed {
			t.Fatal("11/20 = 0.55 is below the 0.85 bar but the report passed")
		}
		var b strings.Builder
		renderRecallReport(&b, report)
		for _, want := range []string{"BELOW-TARGET", "B3", "C3", "prompt tuning", "acceptance withheld", "returns to the user"} {
			if !strings.Contains(b.String(), want) {
				t.Errorf("the BELOW-TARGET rendering is missing %q", want)
			}
		}
	})
}

func TestRecallTruncatedRejectsNumerator(t *testing.T) {
	report := buildRecallReport([]recallInput{
		{EpisodeUUID: "ep-1", Topic: "alpha", StoredFacts: 8, Expected: 10},
		{EpisodeUUID: "ep-2", Topic: "beta", StoredFacts: 9, Expected: 10},
		{EpisodeUUID: "ep-3", Topic: "gamma", StoredFacts: 4, Expected: 10, Truncated: true},
	})
	if report.StoredFacts != 17 || report.Expected != 20 {
		t.Fatalf("sums = %d/%d, want the valid rows only 17/20", report.StoredFacts, report.Expected)
	}
	if math.Abs(report.Aggregate-(17.0/20.0)) > 1e-12 {
		t.Errorf("aggregate = %v, want 0.85 from the valid rows", report.Aggregate)
	}
	if report.Covered != 2 || report.TruncatedRows != 1 || report.TotalEpisodes != 3 {
		t.Errorf("covered %d, truncated %d, total %d; want 2, 1, 3", report.Covered, report.TruncatedRows, report.TotalEpisodes)
	}
	if !report.Rows[2].Truncated || report.Rows[2].Evaluated {
		t.Error("the truncated row must be marked rejected and unevaluated")
	}
	// Counter-case: counting the clamped numerator (17+4 over 20+10) would
	// yield 21/30 = 0.7 instead of 0.85. The rejection is therefore real.
	if math.Abs(report.Aggregate-(21.0/30.0)) < 1e-12 {
		t.Fatal("the aggregate equals the clamped-numerator value: the truncated row was counted")
	}
	var b strings.Builder
	renderRecallReport(&b, report)
	for _, want := range []string{"REJECTED", "covered 2 of 3 episodes (1 truncated)"} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("the rendered report is missing %q", want)
		}
	}
}

func TestRecallOverExtractionSurfaced(t *testing.T) {
	report := buildRecallReport([]recallInput{
		{EpisodeUUID: "ep-1", Topic: "alpha", StoredFacts: 12, Expected: 10},
	})
	row := report.Rows[0]
	if math.Abs(row.Ratio-1.2) > 1e-12 || !row.OverExtracted {
		t.Fatalf("ratio = %v over_extracted = %t, want the uncapped 1.2 and true", row.Ratio, row.OverExtracted)
	}
	if math.Abs(report.Aggregate-1.2) > 1e-12 {
		t.Errorf("aggregate = %v, want the uncapped 1.2", report.Aggregate)
	}
	var b strings.Builder
	renderRecallReport(&b, report)
	if !strings.Contains(b.String(), "OVER-EXTRACTED") || !strings.Contains(b.String(), "1.2000") {
		t.Error("the rendered report does not surface the uncapped over-extraction")
	}
}

func TestRecallNotEvaluableWithoutDeclaration(t *testing.T) {
	report := buildRecallReport([]recallInput{
		{EpisodeUUID: "ep-1", Topic: "alpha", StoredFacts: 5, Expected: 0},
		{EpisodeUUID: "ep-2", Topic: "beta", StoredFacts: 3, Expected: 0},
	})
	if report.Evaluated {
		t.Fatal("a corpus with no declared expected statements must be NOT-EVALUABLE, not evaluated")
	}
	if report.Aggregate != 0 || report.Passed {
		t.Errorf("aggregate = %v passed = %t, want the NOT-EVALUABLE zero state", report.Aggregate, report.Passed)
	}
	var b strings.Builder
	renderRecallReport(&b, report)
	if !strings.Contains(b.String(), "recall: NOT-EVALUABLE (corpus declares no expected statements") {
		t.Error("the rendered report does not carry the NOT-EVALUABLE line")
	}
	if strings.Contains(b.String(), "recall: PASS") || strings.Contains(b.String(), "recall: BELOW-TARGET") {
		t.Error("a bar verdict was rendered without declared expectations")
	}
	// The 0/0 guard is load-bearing: writeJSON aborts on NaN, so the
	// serialized record must marshal and carry no NaN.
	data, err := json.Marshal(resultsRecord{RecallCompliance: &recallComplianceReport{Recall: report}})
	if err != nil {
		t.Fatalf("the results record does not marshal: %v", err)
	}
	if strings.Contains(string(data), "NaN") {
		t.Error("the serialized results record carries NaN")
	}
}

func TestRecallEpisodeMismatch(t *testing.T) {
	report := buildRecallReport([]recallInput{
		{EpisodeUUID: "ep-ok", Topic: "alpha", StoredFacts: 8, Expected: 10},
		{EpisodeUUID: "ep-ghost", Topic: "ghost", Mismatch: true},
	})
	if len(report.MismatchedUUIDs) != 1 || report.MismatchedUUIDs[0] != "ep-ghost" {
		t.Fatalf("mismatches = %v, want ep-ghost", report.MismatchedUUIDs)
	}
	if report.TotalEpisodes != 1 {
		t.Errorf("total episodes = %d, want the fixture side only", report.TotalEpisodes)
	}
	var b strings.Builder
	renderRecallReport(&b, report)
	if !strings.Contains(b.String(), "MISMATCH") || !strings.Contains(b.String(), "ep-ghost") {
		t.Error("the rendered report does not name the mismatched UUID")
	}
}

func TestIsEnglishItem(t *testing.T) {
	cases := []struct {
		name     string
		item     string
		declared []string
		want     bool
	}{
		{"latin digits punctuation", "Docker Compose v2.1 (2026)", nil, true},
		{"cyrillic mixed", "Привет world", nil, false},
		{"declared cyrillic name exempt", "Москва", []string{"Москва"}, true},
		{"undeclared cyrillic word fails", "стойка Москва", []string{"Москва"}, false},
		{"both cyrillic words declared exempt", "стойка Москва", []string{"стойка", "Москва"}, true},
		{"case sensitive not exempt", "москва", []string{"Москва"}, false},
		{"cjk fails", "中本聪", nil, false},
		{"combining acute inherited", "café", nil, true},
		{"declared substring removed", "AМоскваB", []string{"Москва"}, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := isEnglishItem(c.item, c.declared); got != c.want {
				t.Errorf("isEnglishItem(%q, %v) = %t, want %t", c.item, c.declared, got, c.want)
			}
		})
	}
}

func TestMissingDeclaredNames(t *testing.T) {
	items := []string{"ledger", "Moscow office"}
	missing := missingDeclaredNames(items, []string{"Москва", "office"})
	if len(missing) != 1 || missing[0] != "Москва" {
		t.Fatalf("missing = %v, want [Москва]", missing)
	}
	// A missing anchor hard-fails the episode even when the pooled ratio is 1.0.
	report := buildComplianceReport([]complianceInput{
		{EpisodeUUID: "ep-1", Topic: "alpha", Items: items, Declared: []string{"Москва", "office"}},
	}, true)
	if math.Abs(report.Aggregate-1.0) > 1e-12 {
		t.Fatalf("aggregate = %v, want 1.0 (both items are English)", report.Aggregate)
	}
	if !report.HardFailed || report.Passed {
		t.Fatalf("hard_failed = %t passed = %t; a missing declared name must fail at pooled 1.0", report.HardFailed, report.Passed)
	}
	var b strings.Builder
	renderComplianceReport(&b, report)
	if !strings.Contains(b.String(), "MISSING DECLARED NAME") || !strings.Contains(b.String(), "A9") {
		t.Error("the rendered report does not surface the anchor hard-fail and the A9 investigation")
	}
}

func TestComplianceAggregateBar(t *testing.T) {
	t.Run("38 of 40 pooled is PASS", func(t *testing.T) {
		report := buildComplianceReport([]complianceInput{
			{EpisodeUUID: "ep-a", Topic: "alpha", Items: append(latinItems(19), cyrillicItem)},
			{EpisodeUUID: "ep-b", Topic: "beta", Items: append(latinItems(19), cyrillicItem)},
		}, true)
		if report.EnglishItems != 38 || report.TotalItems != 40 {
			t.Fatalf("pooled = %d/%d, want 38/40", report.EnglishItems, report.TotalItems)
		}
		if math.Abs(report.Aggregate-0.95) > 1e-12 || !report.Passed {
			t.Fatalf("aggregate = %v passed = %t, want 0.95 PASS", report.Aggregate, report.Passed)
		}
		var b strings.Builder
		renderComplianceReport(&b, report)
		if !strings.Contains(b.String(), "compliance: PASS") {
			t.Error("the rendered report does not carry compliance: PASS")
		}
	})

	t.Run("37 of 40 pooled is BELOW-TARGET", func(t *testing.T) {
		report := buildComplianceReport([]complianceInput{
			{EpisodeUUID: "ep-a", Topic: "alpha", Items: append(append(latinItems(18), cyrillicItem), cyrillicItem)},
			{EpisodeUUID: "ep-b", Topic: "beta", Items: append(latinItems(19), cyrillicItem)},
		}, true)
		if report.EnglishItems != 37 || report.TotalItems != 40 {
			t.Fatalf("pooled = %d/%d, want 37/40", report.EnglishItems, report.TotalItems)
		}
		if report.Passed {
			t.Fatal("37/40 = 0.925 is below the 0.95 bar but the report passed")
		}
		var b strings.Builder
		renderComplianceReport(&b, report)
		if !strings.Contains(b.String(), "BELOW-TARGET") || !strings.Contains(b.String(), "A9") || !strings.Contains(b.String(), "instruction placement/wording") {
			t.Error("the BELOW-TARGET rendering does not name the A9 investigation")
		}
	})

	t.Run("a missing anchor fails the gate at pooled 1.0", func(t *testing.T) {
		report := buildComplianceReport([]complianceInput{
			{EpisodeUUID: "ep-a", Topic: "alpha", Items: latinItems(10), Declared: []string{"Москва"}},
		}, true)
		if math.Abs(report.Aggregate-1.0) > 1e-12 {
			t.Fatalf("aggregate = %v, want 1.0", report.Aggregate)
		}
		if !report.HardFailed || report.Passed {
			t.Fatal("a missing declared name must fail the gate independently of the pooled ratio")
		}
	})
}

func TestComplianceZeroItemEpisode(t *testing.T) {
	report := buildComplianceReport([]complianceInput{
		{EpisodeUUID: "ep-zero", Topic: "zero", Items: nil, Declared: []string{"Москва"}},
		{EpisodeUUID: "ep-one", Topic: "one", Items: []string{"English item"}, Declared: nil},
	}, true)
	if report.ZeroItemEpisodes != 1 {
		t.Fatalf("zero-item episodes = %d, want 1", report.ZeroItemEpisodes)
	}
	if !report.Rows[0].ZeroItems {
		t.Error("the zero-item row is not marked ZERO-ITEMS")
	}
	if !report.Rows[0].HardFailed {
		t.Error("a zero-item episode with a declared anchor must hard-fail its row")
	}
	// The zero-item episode contributes nothing to the pooled sums.
	if report.EnglishItems != 1 || report.TotalItems != 1 {
		t.Errorf("pooled = %d/%d, want the zero-item episode excluded (1/1)", report.EnglishItems, report.TotalItems)
	}
	if report.Passed {
		t.Error("the gate passed despite the zero-item episode's missing anchor")
	}
	var b strings.Builder
	renderComplianceReport(&b, report)
	if !strings.Contains(b.String(), "ZERO-ITEMS") {
		t.Error("the rendered report does not carry the ZERO-ITEMS state")
	}

	// A zero-item episode with no declared anchors is excluded without a
	// hard fail.
	clean := buildComplianceReport([]complianceInput{
		{EpisodeUUID: "ep-zero", Topic: "zero", Items: nil},
		{EpisodeUUID: "ep-one", Topic: "one", Items: []string{"English item"}},
	}, true)
	if clean.HardFailed || !clean.Passed {
		t.Errorf("hard_failed = %t passed = %t; a zero-item episode without anchors must not fail", clean.HardFailed, clean.Passed)
	}
}

// A corpus without declared English-gate expectations renders both bars
// NOT-EVALUABLE even when extraction produced mixed-language items: the bars
// are scoped to the English fixture's declarations. Declarations restore
// normal evaluation, including the anchor hard-fail.
func TestComplianceNotEvaluableWithoutDeclaration(t *testing.T) {
	items := []string{"Moscow office", cyrillicItem, "ledger entry"}
	makeRun := func(ep episode, items []string) *run {
		return &run{
			opts:    options{CorpusSelection: "original"},
			fixture: &fixture{Episodes: []episode{ep}},
			ingest: &ingestionState{
				episodes:   map[string]episodeRef{"uuid-1": {Name: ep.Name, Topic: ep.Topic}},
				order:      []string{"uuid-1"},
				extraction: map[string]extractionCounts{"uuid-1": {Facts: 4, Nodes: 3}},
				items:      map[string][]string{"uuid-1": items},
			},
		}
	}

	t.Run("no declaration renders both bars not evaluable", func(t *testing.T) {
		rc := buildRecallCompliance(makeRun(episode{Name: "ru-episode", Topic: "alpha"}, items))
		if rc.Recall.Evaluated {
			t.Error("recall evaluated on a corpus that declares no expected statements")
		}
		if rc.Compliance.Evaluated || rc.Compliance.Passed || rc.Compliance.Aggregate != 0 {
			t.Errorf("compliance evaluated = %t passed = %t aggregate = %v; want NOT-EVALUABLE on a corpus with no declarations",
				rc.Compliance.Evaluated, rc.Compliance.Passed, rc.Compliance.Aggregate)
		}
		if rc.Compliance.TotalItems != len(items) {
			t.Errorf("total items = %d, want %d: extracted items are still classified for the record", rc.Compliance.TotalItems, len(items))
		}
		var b strings.Builder
		renderRecallCompliance(&b, rc)
		rendered := b.String()
		if !strings.Contains(rendered, "recall: NOT-EVALUABLE") {
			t.Error("recall does not render NOT-EVALUABLE")
		}
		if !strings.Contains(rendered, "compliance: NOT-EVALUABLE") {
			t.Error("compliance does not render NOT-EVALUABLE")
		}
		if strings.Contains(rendered, "compliance: PASS") || strings.Contains(rendered, "compliance: BELOW-TARGET") {
			t.Error("compliance renders a bar verdict on a corpus that declares no expectations")
		}
		data, err := json.Marshal(resultsRecord{RecallCompliance: rc})
		if err != nil {
			t.Fatalf("the results record does not marshal: %v", err)
		}
		if strings.Contains(string(data), "NaN") {
			t.Error("the serialized results record carries NaN")
		}
	})

	t.Run("declarations restore evaluation and the anchor hard-fail", func(t *testing.T) {
		declared := episode{Name: "en-episode", Topic: "alpha", ExpectedStatements: 10, ProperNames: []string{"Москва"}}
		rc := buildRecallCompliance(makeRun(declared, items))
		if !rc.Recall.Evaluated {
			t.Error("recall did not evaluate on a corpus that declares expected statements")
		}
		if !rc.Compliance.Evaluated || !rc.Compliance.HardFailed || rc.Compliance.Passed {
			t.Errorf("evaluated = %t hard_failed = %t passed = %t; a declared corpus must evaluate and still hard-fail a missing anchor",
				rc.Compliance.Evaluated, rc.Compliance.HardFailed, rc.Compliance.Passed)
		}
		var b strings.Builder
		renderRecallCompliance(&b, rc)
		if !strings.Contains(b.String(), "compliance: BELOW-TARGET") || !strings.Contains(b.String(), "MISSING DECLARED NAME") {
			t.Error("the declared-corpus report does not surface the anchor hard-fail verdict")
		}
	})
}

func TestReportCarriesNoItemText(t *testing.T) {
	const sentinel = "SENTINEL-EXTRACTED-ITEM-TEXT-9q4"
	items := []string{sentinel, "Привет " + sentinel}
	compliance := buildComplianceReport([]complianceInput{
		{EpisodeUUID: "ep-1", Topic: "alpha", Items: items, Declared: []string{"Москва"}},
	}, true)
	rc := &recallComplianceReport{
		CorpusSelection: "english",
		Recall:          buildRecallReport([]recallInput{{EpisodeUUID: "ep-1", Topic: "alpha", StoredFacts: 1, Expected: 1}}),
		Compliance:      compliance,
		SpotCheck:       buildSpotCheck([]recallInput{{EpisodeUUID: "ep-1", Topic: "alpha", StoredFacts: 1, Expected: 1}}),
	}
	data, err := json.Marshal(resultsRecord{RecallCompliance: rc})
	if err != nil {
		t.Fatalf("the results record does not marshal: %v", err)
	}
	if strings.Contains(string(data), sentinel) {
		t.Error("the serialized results record carries extracted item text")
	}
	var b strings.Builder
	renderRecallCompliance(&b, rc)
	if strings.Contains(b.String(), sentinel) {
		t.Error("the rendered report carries extracted item text")
	}
	if !strings.Contains(b.String(), "## Recall and compliance") {
		t.Error("the report heading is missing")
	}
}

func TestProvenanceCorpusHashFollowsSelectedCorpus(t *testing.T) {
	firstBytes := []byte("synthetic corpus bytes that exist only in this test")
	first := &fixture{raw: firstBytes}
	prov := buildProvenance(&run{fixture: first})
	if prov.CorpusSHA256 != sha256Hex(firstBytes) {
		t.Fatalf("CorpusSHA256 = %q, want the loaded fixture's hash", prov.CorpusSHA256)
	}
	original, err := os.ReadFile(filepath.Join("testdata", "corpus.yaml"))
	if err != nil {
		t.Fatalf("read the package-relative original corpus: %v", err)
	}
	if prov.CorpusSHA256 == sha256Hex(original) {
		t.Error("the recorded hash is the default corpus's, not the loaded fixture's")
	}

	secondBytes := []byte("a different selected corpus")
	if got := corpusHash(&run{fixture: &fixture{raw: secondBytes}}); got != sha256Hex(secondBytes) {
		t.Errorf("the second fixture's hash = %q, want its own bytes' hash", got)
	}

	nilHash := corpusHash(&run{})
	if !strings.HasPrefix(nilHash, "not captured") {
		t.Errorf("a nil fixture hash = %q, want the not-captured fallback", nilHash)
	}
}

func TestCommandRecordsCorpusSelection(t *testing.T) {
	base := options{
		ConfigPath:      "bin/config-agent.yaml",
		EvidenceDir:     "/tmp/evidence",
		ChatSelection:   "primary",
		CorpusSelection: "english",
		BoltURI:         "bolt://127.0.0.1:7687",
	}
	if cmd := evidenceCommandLine(base); !strings.Contains(cmd, "--corpus english") {
		t.Errorf("the recorded command does not carry the English corpus selection: %s", cmd)
	}
	base.CorpusSelection = "original"
	if cmd := evidenceCommandLine(base); !strings.Contains(cmd, "--corpus original") {
		t.Errorf("the recorded command does not carry the original corpus selection: %s", cmd)
	}
}

func TestSweepPrecisionRecall(t *testing.T) {
	first := sweepRow{Floor: 0.6, QueryID: "q1", Returned: 5, RelevantReturned: 3, RelevantSet: 4}
	if got := sweepPrecision(first); math.Abs(got-0.6) > 1e-12 {
		t.Errorf("sweepPrecision = %v, want 0.6", got)
	}
	if got := sweepRecall(first); math.Abs(got-0.75) > 1e-12 {
		t.Errorf("sweepRecall = %v, want 0.75", got)
	}

	// The second query returned two rows that match no expected cluster: they
	// enter the returned denominator and the micro-average, and never the
	// relevant numerator.
	second := sweepRow{Floor: 0.6, QueryID: "q2", Returned: 2, RelevantReturned: 0, RelevantSet: 3}
	floors := aggregateSweepRuns([]sweepRun{{Floor: 0.6, Rows: []sweepRow{first, second}}})
	if len(floors) != 1 {
		t.Fatalf("floors = %d, want 1", len(floors))
	}
	floor := floors[0]
	if floor.Returned != 7 || floor.RelevantReturned != 3 || floor.RelevantSet != 7 {
		t.Fatalf("micro sums = returned %d, relevant returned %d, relevant set %d; want 7/3/7",
			floor.Returned, floor.RelevantReturned, floor.RelevantSet)
	}
	if math.Abs(floor.Precision-3.0/7.0) > 1e-12 {
		t.Errorf("micro precision = %v, want 3/7", floor.Precision)
	}
	if math.Abs(floor.Recall-3.0/7.0) > 1e-12 {
		t.Errorf("micro recall = %v, want 3/7", floor.Recall)
	}

	var b strings.Builder
	renderFloorSweep(&b, &floorSweepReport{CurrentFloor: 0.6, Floors: floors, Chosen: chooseSweepPolicy(floors)})
	rendered := b.String()
	for _, id := range []string{"q1", "q2"} {
		if !strings.Contains(rendered, id) {
			t.Errorf("query %q has no printed sweep row", id)
		}
	}
}

func TestSweepRecallUsesStoredInventory(t *testing.T) {
	r := &run{
		runDir: "/evidence/run",
		fixture: &fixture{
			Episodes: []episode{{Topic: "bike", Name: "bike-episode"}},
			Queries:  []queryRow{{ID: "q1", Expect: "bike"}},
		},
		ingest: &ingestionState{
			episodes:   map[string]episodeRef{"uuid-1": {Name: "bike-episode", Topic: "bike"}},
			order:      []string{"uuid-1"},
			extraction: map[string]extractionCounts{"uuid-1": {Nodes: 2, Facts: 1, Truncated: true}},
		},
		searchRound: &searchRoundState{Ran: true, Pools: []poolResult{{
			QueryID:     "q1",
			RowVerdicts: []RowVerdict{RowExpected, RowExpected},
		}}},
	}
	run := currentSweepRun(r, 0.6)
	if len(run.Rows) != 1 {
		t.Fatalf("rows = %d, want 1", len(run.Rows))
	}
	// A truncated storage read makes the cluster inventory incomplete; the
	// count is still reported, flagged rather than trusted.
	if run.TruncatedEpisodes != 1 {
		t.Errorf("truncated episodes = %d, want the episode flagged", run.TruncatedEpisodes)
	}
	row := run.Rows[0]
	// The stored cluster holds three rows and only two were returned, so
	// recall is below one at perfect precision. A returned-rows denominator
	// would hide this.
	if row.RelevantSet != 3 || row.Returned != 2 || row.RelevantReturned != 2 {
		t.Fatalf("row = returned %d, relevant returned %d, relevant set %d; want 2/2/3",
			row.Returned, row.RelevantReturned, row.RelevantSet)
	}
	if got := sweepPrecision(row); math.Abs(got-1.0) > 1e-12 {
		t.Errorf("precision = %v, want 1.0", got)
	}
	if got := sweepRecall(row); math.Abs(got-2.0/3.0) > 1e-12 {
		t.Errorf("recall = %v, want 2/3", got)
	}
}

func TestSweepUnjoinableRowsHitPrecision(t *testing.T) {
	r := &run{
		runDir: "/evidence/run",
		fixture: &fixture{
			Episodes: []episode{{Topic: "bike", Name: "bike-episode"}},
			Queries:  []queryRow{{ID: "q1", Expect: "bike"}},
		},
		ingest: &ingestionState{
			episodes:   map[string]episodeRef{"uuid-1": {Name: "bike-episode", Topic: "bike"}},
			order:      []string{"uuid-1"},
			extraction: map[string]extractionCounts{"uuid-1": {Nodes: 2, Facts: 1}},
		},
		searchRound: &searchRoundState{Ran: true, Pools: []poolResult{{
			QueryID:     "q1",
			RowVerdicts: []RowVerdict{RowExpected, RowExpected, RowUnclusterable, RowWrong},
		}}},
	}
	run := currentSweepRun(r, 0.6)
	if len(run.Rows) != 1 {
		t.Fatalf("rows = %d, want 1", len(run.Rows))
	}
	row := run.Rows[0]
	if row.Returned != 4 || row.RelevantReturned != 2 {
		t.Fatalf("row = returned %d, relevant returned %d; want 4/2", row.Returned, row.RelevantReturned)
	}
	if got := sweepPrecision(row); math.Abs(got-0.5) > 1e-12 {
		t.Errorf("precision = %v, want 0.5: rows matching no expected cluster must count against it", got)
	}
}

func TestSweepNoRowsRender(t *testing.T) {
	floors := aggregateSweepRuns([]sweepRun{{Floor: 0.6, Rows: []sweepRow{
		{Floor: 0.6, QueryID: "q-empty", Returned: 0, RelevantReturned: 0, RelevantSet: 4},
		{Floor: 0.6, QueryID: "q-noinventory", Returned: 2, RelevantReturned: 0, RelevantSet: 0},
	}}})
	if len(floors) != 1 {
		t.Fatalf("floors = %d, want 1", len(floors))
	}
	if got := sweepPrecision(floors[0].Rows[0]); got != 0 {
		t.Errorf("precision with no returned rows = %v, want 0", got)
	}
	if got := sweepRecall(floors[0].Rows[0]); got != 0 {
		t.Errorf("recall with no relevant returned rows = %v, want 0", got)
	}

	var b strings.Builder
	renderFloorSweep(&b, &floorSweepReport{CurrentFloor: 0.6, Floors: floors, Chosen: chooseSweepPolicy(floors)})
	rendered := b.String()
	if !strings.Contains(rendered, "no rows returned") {
		t.Error("a zero-return query does not render \"no rows returned\"")
	}
	if !strings.Contains(rendered, "no stored cluster rows") {
		t.Error("a zero relevant-set query does not render \"no stored cluster rows\"")
	}
	if strings.Contains(rendered, "NaN") || strings.Contains(rendered, "Inf") {
		t.Error("a zero denominator reached the rendered ratios")
	}
}

func TestSweepSiblingDiscovery(t *testing.T) {
	dir := t.TempDir()
	corpus := []byte("sweep corpus bytes")
	currentHash := sha256Hex(corpus)
	writeRun := func(name string, prov provenance, own *sweepOwnRun, candidates []string) {
		t.Helper()
		runDir := filepath.Join(dir, name)
		if err := os.MkdirAll(runDir, 0o755); err != nil {
			t.Fatalf("create fake sibling %q: %v", name, err)
		}
		provData, err := json.Marshal(prov)
		if err != nil {
			t.Fatalf("marshal fake provenance %q: %v", name, err)
		}
		if err := os.WriteFile(filepath.Join(runDir, provenanceArtifact), provData, 0o644); err != nil {
			t.Fatalf("write fake provenance %q: %v", name, err)
		}
		if own != nil {
			var record struct {
				FloorSweep struct {
					Own sweepOwnRun `json:"own"`
				} `json:"floor_sweep"`
			}
			record.FloorSweep.Own = *own
			data, err := json.Marshal(record)
			if err != nil {
				t.Fatalf("marshal fake results %q: %v", name, err)
			}
			if err := os.WriteFile(filepath.Join(runDir, resultsArtifactName), data, 0o644); err != nil {
				t.Fatalf("write fake results %q: %v", name, err)
			}
		}
		if candidates != nil {
			if err := os.WriteFile(filepath.Join(runDir, candidatesArtifactName), []byte(strings.Join(candidates, "\n")+"\n"), 0o644); err != nil {
				t.Fatalf("write fake candidates %q: %v", name, err)
			}
		}
	}

	// (a) same corpus, different floor: admitted.
	writeRun("20260101T000000Z",
		provenance{CorpusSHA256: currentHash, Config: configProvenance{NodeMinCosine: new(0.5)}},
		&sweepOwnRun{Floor: 0.5, Rows: []sweepRow{{Floor: 0.5, QueryID: "q1", Returned: 4, RelevantReturned: 3, RelevantSet: 4}}},
		[]string{
			`{"query":"q1","tool":"search_nodes","seq":1,"leg":"cosine_similarity","uuid":"node-1","score":0.8,"admitted":true}`,
			`{"query":"q1","tool":"search_nodes","seq":1,"leg":"bm25","uuid":"node-2","score":9.5,"admitted":false}`,
		})
	// (b) a different corpus: ignored.
	writeRun("20260101T000001Z",
		provenance{CorpusSHA256: "a different corpus", Config: configProvenance{NodeMinCosine: new(0.5)}}, nil, nil)
	// (c) the same corpus at the current run's floor: ignored.
	writeRun("20260101T000002Z",
		provenance{CorpusSHA256: currentHash, Config: configProvenance{NodeMinCosine: new(0.6)}}, nil, nil)

	r := &run{
		opts:       options{EvidenceDir: dir},
		runDir:     filepath.Join(dir, "20260101T000003Z"),
		fixture:    &fixture{raw: corpus},
		provenance: configProvenance{NodeMinCosine: new(0.6)},
	}
	report := buildFloorSweep(r)
	if report == nil {
		t.Fatal("buildFloorSweep returned nil for a run with a recorded floor")
	}
	if report.AdmittedSiblings != 1 || report.IgnoredSiblings != 2 {
		t.Fatalf("siblings = %d admitted / %d ignored, want 1/2", report.AdmittedSiblings, report.IgnoredSiblings)
	}
	var admitted *sweepFloor
	for i := range report.Floors {
		if report.Floors[i].Floor == 0.5 {
			admitted = &report.Floors[i]
		}
	}
	if admitted == nil {
		t.Fatal("the admitted sibling's floor is absent from the comparison")
	}
	if admitted.Returned != 4 || admitted.RelevantReturned != 3 || admitted.RelevantSet != 4 {
		t.Errorf("admitted rows = %d/%d/%d, want 4/3/4", admitted.Returned, admitted.RelevantReturned, admitted.RelevantSet)
	}
	if admitted.Scores.Count != 1 || math.Abs(admitted.Scores.Median-0.8) > 1e-12 {
		t.Errorf("admitted cosine distribution = %+v, want one score at 0.8", admitted.Scores)
	}

	var b strings.Builder
	renderFloorSweep(&b, report)
	rendered := b.String()
	if !strings.Contains(rendered, "2 sibling run(s) ignored") {
		t.Error("the record does not report the two ignored siblings")
	}
	if !strings.Contains(rendered, "| 0.5 | q1 | 4 | 3 | 4 |") {
		t.Error("the admitted sibling's row is not printed")
	}
}

func TestChooseFloorRecallFirst(t *testing.T) {
	rowsFor := func() []sweepRow {
		return []sweepRow{
			{Floor: 0.7, QueryID: "q1", Returned: 5, RelevantReturned: 3, RelevantSet: 5},
			{Floor: 0.6, QueryID: "q1", Returned: 4, RelevantReturned: 4, RelevantSet: 5},
			{Floor: 0.5, QueryID: "q1", Returned: 5, RelevantReturned: 4, RelevantSet: 5},
		}
	}
	floor, ok := chooseFloorRecallFirst(rowsFor())
	if !ok || floor != 0.5 {
		t.Fatalf("chosen = %g ok = %t, want 0.5 (tie at max recall prefers the lower floor)", floor, ok)
	}

	runs := make([]sweepRun, 0, 3)
	for _, row := range rowsFor() {
		runs = append(runs, sweepRun{Floor: row.Floor, Rows: []sweepRow{row}})
	}
	policy := chooseSweepPolicy(aggregateSweepRuns(runs))
	if !policy.Chosen || policy.Floor != 0.5 {
		t.Fatalf("policy = %+v, want the 0.5 floor chosen", policy)
	}
	if math.Abs(policy.Recall-0.8) > 1e-12 || math.Abs(policy.Precision-0.8) > 1e-12 {
		t.Errorf("chosen recall/precision = %v/%v, want 0.8/0.8", policy.Recall, policy.Precision)
	}
	if !policy.AlternativeSet || policy.AlternativeFloor != 0.6 || math.Abs(policy.AlternativePrecision-1.0) > 1e-12 {
		t.Errorf("alternative = %+v, want floor 0.6 at precision 1.0", policy)
	}
	if math.Abs(policy.PrecisionDelta-(-0.2)) > 1e-12 {
		t.Errorf("precision delta = %v, want -0.2 against the 0.6 floor", policy.PrecisionDelta)
	}

	floors := aggregateSweepRuns(runs)
	var b strings.Builder
	renderFloorSweep(&b, &floorSweepReport{CurrentFloor: 0.6, Floors: floors, Chosen: policy})
	if !strings.Contains(b.String(), "precision delta versus the highest-precision alternative floor 0.6") {
		t.Error("the rendered policy does not document the precision tradeoff against 0.6")
	}
	if !strings.Contains(b.String(), "Recall-first") {
		t.Error("the rendered policy does not carry the recall-first rationale")
	}

	undecidable := chooseSweepPolicy(aggregateSweepRuns([]sweepRun{{Floor: 0.5, Rows: []sweepRow{
		{Floor: 0.5, QueryID: "q1", Returned: 3, RelevantReturned: 0, RelevantSet: 0},
	}}}))
	if undecidable.Chosen {
		t.Error("a table with no decidable recall chose a floor")
	}
	if !strings.Contains(undecidable.Rationale, "no floor has a decidable recall") {
		t.Errorf("undecidable rationale = %q", undecidable.Rationale)
	}
}

func TestSweepAggregatesAcrossRuns(t *testing.T) {
	runs := []sweepRun{
		{Floor: 0.5, Rows: []sweepRow{{Floor: 0.5, QueryID: "q1", Returned: 5, RelevantReturned: 3, RelevantSet: 4}}, Scores: []float64{0.7}},
		{Floor: 0.5, Rows: []sweepRow{{Floor: 0.5, QueryID: "q1", Returned: 5, RelevantReturned: 4, RelevantSet: 4}}, Scores: []float64{0.9}},
		{Floor: 0.6, Rows: []sweepRow{{Floor: 0.6, QueryID: "q1", Returned: 4, RelevantReturned: 3, RelevantSet: 4}}},
	}
	floors := aggregateSweepRuns(runs)
	if len(floors) != 2 {
		t.Fatalf("floors = %d, want 2", len(floors))
	}
	if floors[0].Floor != 0.5 {
		t.Fatalf("floors are not sorted ascending: %g first", floors[0].Floor)
	}
	merged := floors[0]
	if merged.Runs != 2 || merged.Returned != 10 || merged.RelevantReturned != 7 || merged.RelevantSet != 8 {
		t.Fatalf("merged = runs %d, returned %d, relevant returned %d, relevant set %d; want 2/10/7/8",
			merged.Runs, merged.Returned, merged.RelevantReturned, merged.RelevantSet)
	}
	if math.Abs(merged.Precision-0.7) > 1e-12 || math.Abs(merged.Recall-0.875) > 1e-12 {
		t.Errorf("merged precision/recall = %v/%v, want 0.7/0.875", merged.Precision, merged.Recall)
	}
	if len(merged.Rows) != 1 {
		t.Fatalf("per-query rows = %d, want one merged q1 row", len(merged.Rows))
	}
	if row := merged.Rows[0]; row.Returned != 10 || row.RelevantReturned != 7 || row.RelevantSet != 8 {
		t.Errorf("merged q1 row = %d/%d/%d, want 10/7/8", row.Returned, row.RelevantReturned, row.RelevantSet)
	}
	if merged.Scores.Count != 2 || math.Abs(merged.Scores.Min-0.7) > 1e-12 ||
		math.Abs(merged.Scores.Max-0.9) > 1e-12 || math.Abs(merged.Scores.Median-0.8) > 1e-12 {
		t.Errorf("merged score summary = %+v, want min 0.7 median 0.8 max 0.9 (n=2)", merged.Scores)
	}
	if floors[1].Runs != 1 || floors[1].Returned != 4 {
		t.Errorf("the 0.6 floor = %+v, want one run with 4 returned rows", floors[1])
	}
}

func TestSweepReportCarriesNoContent(t *testing.T) {
	const (
		queryText   = "SENTINEL-QUERY-TEXT-4v7"
		episodeName = "SENTINEL-EPISODE-NAME-4v7"
		rowContent  = "SENTINEL-ROW-CONTENT-4v7"
	)
	r := &run{
		runDir: "/evidence/run",
		opts:   options{CorpusSelection: "english"},
		fixture: &fixture{
			Episodes: []episode{{Topic: "bike", Name: episodeName, Body: rowContent}},
			Queries:  []queryRow{{ID: "q1", Text: queryText, Expect: "bike"}},
		},
		ingest: &ingestionState{
			episodes:   map[string]episodeRef{"uuid-1": {Name: episodeName, Topic: "bike"}},
			order:      []string{"uuid-1"},
			extraction: map[string]extractionCounts{"uuid-1": {Nodes: 1, Facts: 1}},
		},
		searchRound: &searchRoundState{Ran: true, Pools: []poolResult{{
			QueryID:     "q1",
			RowVerdicts: []RowVerdict{RowExpected},
			Scores: []scoreRow{{Method: "cosine_similarity", Candidates: []candidateRow{
				{Method: "cosine_similarity", UUID: "uuid-1", Score: 0.8, Admitted: true},
			}}},
		}}},
		provenance: configProvenance{NodeMinCosine: new(0.6)},
	}
	report := buildFloorSweep(r)
	if report == nil {
		t.Fatal("buildFloorSweep returned nil for a run with a recorded floor")
	}
	if buildResultsRecord(r).FloorSweep == nil {
		t.Error("results.json omits the floor-sweep field")
	}

	var b strings.Builder
	renderFloorSweep(&b, report)
	rendered := b.String()
	data, err := json.Marshal(resultsRecord{FloorSweep: report})
	if err != nil {
		t.Fatalf("the results record does not marshal: %v", err)
	}
	for _, sentinel := range []string{queryText, episodeName, rowContent} {
		if strings.Contains(rendered, sentinel) {
			t.Errorf("the rendered section carries content %q", sentinel)
		}
		if strings.Contains(string(data), sentinel) {
			t.Errorf("the serialized results record carries content %q", sentinel)
		}
	}
	for _, phrase := range []string{"## Floor sweep", "Procedure:", "Censored rejects:", "### Per-floor aggregate", "admitted cosine median", "chosen floor", "sibling run(s) ignored"} {
		if !strings.Contains(rendered, phrase) {
			t.Errorf("the rendered section is missing %q", phrase)
		}
	}
}

// framingTestProvenance is a sibling's provenance. The small tier and the
// model row carry the opposite framing on purpose: only the default tier
// carried extraction, so only its row may decide the pair.
func framingTestProvenance(corpusHash string, native bool) provenance {
	decoy := schemaFramingNative
	if native {
		decoy = schemaFramingPrompt
	}
	return provenance{
		CorpusSHA256: corpusHash,
		Config: configProvenance{
			TierDefault: "extract",
			TierSmall:   "small",
			Models:      []modelProvenance{{Name: "extract", SchemaFraming: decoy}},
		},
		Tiers: []tierProvenance{
			{Tier: "default", BackendName: "extract", JSONSchema: native},
			{Tier: "small", BackendName: "small", JSONSchema: !native},
		},
	}
}

// framingTestRun is this run's side: a recorded default tier and a loaded
// corpus, with no evidence siblings unless the test writes them.
func framingTestRun(evidenceDir string, corpus []byte, native bool) *run {
	return &run{
		opts:    options{EvidenceDir: evidenceDir},
		runDir:  filepath.Join(evidenceDir, "20260101T000003Z"),
		fixture: &fixture{raw: corpus},
		stack: &stack{tiers: []tierProvenance{
			{Tier: "default", BackendName: "extract", JSONSchema: native},
			{Tier: "small", BackendName: "small", JSONSchema: !native},
		}},
	}
}

// writeFramingSibling writes one fake sibling's provenance and, when given,
// its recall and gate sections.
func writeFramingSibling(t *testing.T, dir, name string, prov provenance, rows []recallRow, gate []episodeGateRow) {
	t.Helper()
	runDir := filepath.Join(dir, name)
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		t.Fatalf("create fake sibling %q: %v", name, err)
	}
	provData, err := json.Marshal(prov)
	if err != nil {
		t.Fatalf("marshal fake provenance %q: %v", name, err)
	}
	if err := os.WriteFile(filepath.Join(runDir, provenanceArtifact), provData, 0o644); err != nil {
		t.Fatalf("write fake provenance %q: %v", name, err)
	}
	if rows == nil && gate == nil {
		return
	}
	record := map[string]any{
		"recall_compliance": map[string]any{"recall": map[string]any{"rows": rows}},
		"extraction_gate":   gate,
	}
	data, err := json.Marshal(record)
	if err != nil {
		t.Fatalf("marshal fake results %q: %v", name, err)
	}
	if err := os.WriteFile(filepath.Join(runDir, resultsArtifactName), data, 0o644); err != nil {
		t.Fatalf("write fake results %q: %v", name, err)
	}
}

func TestFramingPairRejectsWrongCorpus(t *testing.T) {
	dir := t.TempDir()
	corpus := []byte("framing comparison corpus")
	currentHash := sha256Hex(corpus)
	writeFramingSibling(t, dir, "20260101T000000Z", framingTestProvenance("a different corpus", false), nil, nil)

	report := buildFramingComparison(framingTestRun(dir, corpus, true))
	if report == nil {
		t.Fatal("buildFramingComparison returned nil for a run with a recorded default tier")
	}
	if report.Comparison != nil {
		t.Fatalf("a wrong-corpus sibling was paired: %+v", report.Comparison)
	}
	wantReason := "no opposite-framing run found for corpus " + currentHash
	if !strings.Contains(report.NotEvaluable, wantReason) {
		t.Errorf("not-evaluable reason = %q, want %q", report.NotEvaluable, wantReason)
	}

	var b strings.Builder
	renderFramingComparison(&b, report)
	rendered := b.String()
	if !strings.Contains(rendered, "comparison not evaluable:") {
		t.Error("the rendered section does not state that the comparison is not evaluable")
	}
	if !strings.Contains(rendered, "different corpus fixture") {
		t.Error("the rejected candidate is not named with the wrong-corpus reason")
	}
	if strings.Contains(rendered, "framing comparison: PASS") || strings.Contains(rendered, "BELOW-TARGET") {
		t.Error("an unpaired comparison rendered a verdict")
	}
}

func TestFramingPairRejectsSameFraming(t *testing.T) {
	dir := t.TempDir()
	corpus := []byte("framing comparison corpus")
	currentHash := sha256Hex(corpus)
	sibling := framingTestProvenance(currentHash, true) // same framing on the default tier
	// The decoys are deliberately opposite: the small tier and the model row
	// must NOT satisfy the pairing rule.
	if got, ok := defaultTierFraming(sibling.Tiers); !ok || got != schemaFramingNative {
		t.Fatalf("defaultTierFraming = %q ok=%t, want the native default tier", got, ok)
	}
	if sibling.Tiers[1].JSONSchema != false || sibling.Config.Models[0].SchemaFraming != schemaFramingPrompt {
		t.Fatal("the fixture's decoy rows are not opposite-framing")
	}
	writeFramingSibling(t, dir, "20260101T000000Z", sibling, nil, nil)

	report := buildFramingComparison(framingTestRun(dir, corpus, true))
	if report == nil {
		t.Fatal("buildFramingComparison returned nil for a run with a recorded default tier")
	}
	if report.Comparison != nil {
		t.Fatalf("a same-framing sibling (with opposite-framing decoys) was paired: %+v", report.Comparison)
	}
	if !strings.Contains(report.NotEvaluable, "no opposite-framing run found for corpus") {
		t.Errorf("not-evaluable reason = %q", report.NotEvaluable)
	}
	joined := strings.Join(report.Rejected, "\n")
	if !strings.Contains(joined, "same framing on the default tier (native-json-schema)") {
		t.Errorf("the same-framing candidate is not rejected by name: %q", joined)
	}
}

func TestFramingComparisonPass(t *testing.T) {
	native := framingPeer{
		RunDir:  "/evidence/20260101T000000Z",
		Framing: schemaFramingNative,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 8, Expected: 10, Ratio: 0.8, Evaluated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 9, Expected: 10, Ratio: 0.9, Evaluated: true},
		},
	}
	prompt := framingPeer{
		RunDir:  "/evidence/20260101T000001Z",
		Framing: schemaFramingPrompt,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 6, Expected: 10, Ratio: 0.6, Evaluated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 7, Expected: 10, Ratio: 0.7, Evaluated: true},
		},
	}
	report := assembleFramingComparison(native, prompt, nil)
	if report.Comparison == nil {
		t.Fatalf("the comparison is absent: %s", report.NotEvaluable)
	}
	if math.Abs(report.Comparison.Native.Aggregate-0.85) > 1e-12 {
		t.Errorf("native aggregate = %v, want 0.85", report.Comparison.Native.Aggregate)
	}
	if math.Abs(report.Comparison.Prompt.Aggregate-0.65) > 1e-12 {
		t.Errorf("prompt aggregate = %v, want 0.65", report.Comparison.Prompt.Aggregate)
	}
	if report.Comparison.BelowTarget {
		t.Error("an 0.85 native aggregate is at the bar and must not be below target")
	}
	if report.Delta == nil || math.Abs(*report.Delta-0.2) > 1e-12 {
		t.Fatalf("delta = %v, want +0.20", report.Delta)
	}

	var b strings.Builder
	renderFramingComparison(&b, report)
	rendered := b.String()
	for _, phrase := range []string{
		"framing comparison: PASS — native aggregate 0.8500 vs prompt baseline 0.6500",
		"delta (native - prompt): +0.2000",
		schemaFramingNative,
		schemaFramingPrompt,
		"e1",
		"e2",
	} {
		if !strings.Contains(rendered, phrase) {
			t.Errorf("the rendered comparison is missing %q", phrase)
		}
	}
}

func TestFramingComparisonBelowTargetWithholds(t *testing.T) {
	native := framingPeer{
		RunDir:  "/evidence/20260101T000000Z",
		Framing: schemaFramingNative,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 6, Expected: 10, Ratio: 0.6, Evaluated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 6, Expected: 10, Ratio: 0.6, Evaluated: true},
		},
	}
	prompt := framingPeer{
		RunDir:  "/evidence/20260101T000001Z",
		Framing: schemaFramingPrompt,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 7, Expected: 10, Ratio: 0.7, Evaluated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 7, Expected: 10, Ratio: 0.7, Evaluated: true},
		},
	}
	report := assembleFramingComparison(native, prompt, nil)
	if report.Comparison == nil || !report.Comparison.BelowTarget {
		t.Fatalf("comparison = %+v, want below target", report.Comparison)
	}

	var b strings.Builder
	renderFramingComparison(&b, report)
	rendered := b.String()
	for _, phrase := range []string{
		"framing comparison: BELOW-TARGET",
		"acceptance withheld",
		"name-only embeddings (B3)",
		"C3 combined-extraction experiment",
		"prompt-effectiveness tuning",
		"No lever is auto-selected.",
	} {
		if !strings.Contains(rendered, phrase) {
			t.Errorf("the below-target state is missing %q", phrase)
		}
	}
	if strings.Contains(rendered, "framing comparison: PASS") {
		t.Error("a below-target comparison rendered a PASS line")
	}
}

func TestFramingComparisonJoinsGateCounts(t *testing.T) {
	rows := []recallRow{
		{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 9, Expected: 10, Ratio: 0.9, Evaluated: true},
	}
	gate := []episodeGateRow{{EpisodeUUID: "e1", Topic: "alpha", Facts: 8}}
	joined, mismatches := joinGateCounts(rows, gate)
	if len(mismatches) != 1 {
		t.Fatalf("join mismatches = %v, want one flag", mismatches)
	}
	if !strings.Contains(mismatches[0], "e1") || !strings.Contains(mismatches[0], "stored facts 9 vs gate counts 8") {
		t.Errorf("join mismatch = %q", mismatches[0])
	}
	if len(joined) != 1 || joined[0].StoredFacts != 8 {
		t.Fatalf("joined row = %+v, want the gate count 8", joined)
	}
	if math.Abs(joined[0].Ratio-0.8) > 1e-12 {
		t.Errorf("joined ratio = %v, want 0.8 from the gate count", joined[0].Ratio)
	}

	// The flagged discrepancy renders; it is never silently absorbed.
	report := assembleFramingComparison(
		framingPeer{RunDir: "/evidence/native", Framing: schemaFramingNative, Rows: joined, JoinMismatches: mismatches},
		framingPeer{RunDir: "/evidence/prompt", Framing: schemaFramingPrompt, Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 8, Expected: 10, Ratio: 0.8, Evaluated: true},
		}},
		nil)
	var b strings.Builder
	renderFramingComparison(&b, report)
	if !strings.Contains(b.String(), "Gate-count join mismatches") || !strings.Contains(b.String(), "the gate count is used") {
		t.Error("the rendered comparison does not surface the gate-count join mismatch")
	}
}

func TestFramingComparisonEpisodeMismatch(t *testing.T) {
	native := framingPeer{
		RunDir:  "/evidence/native",
		Framing: schemaFramingNative,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 8, Expected: 10, Ratio: 0.8, Evaluated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 6, Expected: 10, Ratio: 0.6, Evaluated: true},
		},
	}
	prompt := framingPeer{
		RunDir:  "/evidence/prompt",
		Framing: schemaFramingPrompt,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 6, Expected: 10, Ratio: 0.6, Evaluated: true},
			{EpisodeUUID: "e3", Topic: "gamma", StoredFacts: 8, Expected: 10, Ratio: 0.8, Evaluated: true},
		},
	}
	report := assembleFramingComparison(native, prompt, nil)
	if report.Comparison == nil {
		t.Fatalf("the comparison is absent: %s", report.NotEvaluable)
	}
	want := []string{"e2", "e3"}
	if !reflect.DeepEqual(report.Comparison.EpisodeMismatch, want) {
		t.Errorf("episode mismatch = %v, want %v", report.Comparison.EpisodeMismatch, want)
	}
	// Each side's aggregate uses its own valid rows.
	if math.Abs(report.Comparison.Native.Aggregate-0.7) > 1e-12 {
		t.Errorf("native aggregate = %v, want 14/20 = 0.7", report.Comparison.Native.Aggregate)
	}
	if math.Abs(report.Comparison.Prompt.Aggregate-0.7) > 1e-12 {
		t.Errorf("prompt aggregate = %v, want 14/20 = 0.7", report.Comparison.Prompt.Aggregate)
	}

	var b strings.Builder
	renderFramingComparison(&b, report)
	rendered := b.String()
	if !strings.Contains(rendered, "episodes present under one framing only") {
		t.Error("the rendered comparison does not flag the episode-set mismatch")
	}
	for _, uuid := range want {
		if !strings.Contains(rendered, uuid) {
			t.Errorf("mismatched episode %q is not printed", uuid)
		}
	}
}

func TestFramingComparisonOneSidedNotEvaluable(t *testing.T) {
	dir := t.TempDir()
	corpus := []byte("framing comparison corpus")
	report := buildFramingComparison(framingTestRun(dir, corpus, true))
	if report == nil {
		t.Fatal("buildFramingComparison returned nil for a run with a recorded default tier")
	}
	if report.Comparison != nil {
		t.Fatalf("a one-sided run produced a comparison: %+v", report.Comparison)
	}
	if !strings.Contains(report.NotEvaluable, "no opposite-framing run found for corpus") {
		t.Errorf("not-evaluable reason = %q", report.NotEvaluable)
	}
	var b strings.Builder
	renderFramingComparison(&b, report)
	rendered := b.String()
	if !strings.Contains(rendered, "comparison not evaluable:") {
		t.Error("the rendered section does not state that the comparison is not evaluable")
	}
	if strings.Contains(rendered, "framing comparison: PASS") || strings.Contains(rendered, "BELOW-TARGET") {
		t.Error("a one-sided comparison rendered a verdict")
	}
}

// An undecidable native side must never be read as a below-target native
// aggregate: the stop rule has no measurement to evaluate.
func TestFramingComparisonNativeUndecidableNotEvaluable(t *testing.T) {
	native := framingPeer{
		RunDir:  "/evidence/native",
		Framing: schemaFramingNative,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 0, Expected: 10, Truncated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 3, Expected: 0},
		},
	}
	prompt := framingPeer{
		RunDir:  "/evidence/prompt",
		Framing: schemaFramingPrompt,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 6, Expected: 10, Ratio: 0.6, Evaluated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 7, Expected: 10, Ratio: 0.7, Evaluated: true},
		},
	}
	report := assembleFramingComparison(native, prompt, nil)
	if report.Comparison != nil {
		t.Fatalf("an undecidable native side produced a comparison: %+v", report.Comparison)
	}
	if report.NativeEvaluated {
		t.Error("the undecidable native side is marked evaluated")
	}
	if !strings.Contains(report.NotEvaluable, "native framing aggregate is not decidable") {
		t.Errorf("not-evaluable reason = %q", report.NotEvaluable)
	}

	var b strings.Builder
	renderFramingComparison(&b, report)
	rendered := b.String()
	if !strings.Contains(rendered, "comparison not evaluable:") {
		t.Error("the rendered section does not state that the comparison is not evaluable")
	}
	if strings.Contains(rendered, "framing comparison: PASS") || strings.Contains(rendered, "framing comparison: BELOW-TARGET") {
		t.Error("an undecidable native side rendered a stop-rule verdict")
	}
}

// A decidable native aggregate still renders its verdict when the prompt
// baseline is undecidable; the baseline is stated as not evaluable and no
// delta value is produced.
func TestFramingComparisonPromptUndecidableBaseline(t *testing.T) {
	native := framingPeer{
		RunDir:  "/evidence/native",
		Framing: schemaFramingNative,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 9, Expected: 10, Ratio: 0.9, Evaluated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 8, Expected: 10, Ratio: 0.8, Evaluated: true},
		},
	}
	prompt := framingPeer{
		RunDir:  "/evidence/prompt",
		Framing: schemaFramingPrompt,
		Rows: []recallRow{
			{EpisodeUUID: "e1", Topic: "alpha", StoredFacts: 0, Expected: 10, Truncated: true},
			{EpisodeUUID: "e2", Topic: "beta", StoredFacts: 3, Expected: 0},
		},
	}
	report := assembleFramingComparison(native, prompt, nil)
	if report.Comparison == nil {
		t.Fatalf("the comparison is absent: %s", report.NotEvaluable)
	}
	if !report.NativeEvaluated || report.PromptEvaluated {
		t.Errorf("evaluated flags = native %t prompt %t, want native evaluated and prompt not", report.NativeEvaluated, report.PromptEvaluated)
	}
	if report.Delta != nil {
		t.Errorf("delta = %v, want none for an undecidable prompt baseline", *report.Delta)
	}
	if report.Comparison.BelowTarget {
		t.Error("a 0.85 native aggregate is at the bar and must not be below target")
	}

	var b strings.Builder
	renderFramingComparison(&b, report)
	rendered := b.String()
	if !strings.Contains(rendered, "framing comparison: PASS — native aggregate 0.8500") {
		t.Error("the decidable native side does not render its PASS verdict")
	}
	if !strings.Contains(rendered, "the prompt baseline is not evaluable") {
		t.Error("the undecidable prompt baseline is not stated")
	}
	if strings.Contains(rendered, "delta (native - prompt): +") || strings.Contains(rendered, "delta (native - prompt): -") {
		t.Error("a delta value is rendered for an undecidable baseline")
	}
}

func TestFramingComparisonCarriesNoContent(t *testing.T) {
	const (
		episodeContent = "SENTINEL-FRAMING-EPISODE-8k2"
		queryText      = "SENTINEL-FRAMING-QUERY-8k2"
		modelID        = "SENTINEL-FRAMING-MODEL-8k2"
	)
	dir := t.TempDir()
	corpus := []byte("framing content corpus")
	currentHash := sha256Hex(corpus)

	sibling := framingTestProvenance(currentHash, false)
	sibling.Config.Models = []modelProvenance{{Name: "extract", ModelID: modelID, SchemaFraming: schemaFramingNative}}
	writeFramingSibling(t, dir, "20260101T000000Z", sibling,
		[]recallRow{{EpisodeUUID: "uuid-1", Topic: "alpha", StoredFacts: 4, Expected: 5, Ratio: 0.8, Evaluated: true}},
		[]episodeGateRow{{EpisodeUUID: "uuid-1", Topic: "alpha", Facts: 4}})

	r := framingTestRun(dir, corpus, true)
	r.fixture.Episodes = []episode{{Topic: "alpha", Name: episodeContent, Body: episodeContent, ExpectedStatements: 5}}
	r.fixture.Queries = []queryRow{{ID: "q1", Text: queryText, Expect: "alpha"}}
	r.ingest = &ingestionState{
		episodes:   map[string]episodeRef{"uuid-1": {Name: episodeContent, Topic: "alpha"}},
		order:      []string{"uuid-1"},
		extraction: map[string]extractionCounts{"uuid-1": {Facts: 5}},
	}

	report := buildFramingComparison(r)
	if report == nil || report.Comparison == nil {
		t.Fatalf("the comparison is absent: %+v", report)
	}

	var b strings.Builder
	renderFramingComparison(&b, report)
	rendered := b.String()
	data, err := json.Marshal(resultsRecord{FramingComparison: report})
	if err != nil {
		t.Fatalf("the results record does not marshal: %v", err)
	}
	for _, sentinel := range []string{episodeContent, queryText, modelID} {
		if strings.Contains(rendered, sentinel) {
			t.Errorf("the rendered section carries content %q", sentinel)
		}
		if strings.Contains(string(data), sentinel) {
			t.Errorf("the serialized results record carries content %q", sentinel)
		}
	}
	for _, phrase := range []string{
		"## Framing comparison",
		"### native-json-schema",
		"### schema-as-prompt",
		"framing comparison: PASS",
		"delta (native - prompt)",
		"run 20260101T000000Z",
	} {
		if !strings.Contains(rendered, phrase) {
			t.Errorf("the rendered section is missing %q", phrase)
		}
	}
}
