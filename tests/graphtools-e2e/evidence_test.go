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
	"encoding/json"
	"fmt"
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
		[]artifactEntry{{Path: "results.json", Size: 42}}, nil, nil)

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
	}
	emptyClasses := []queryEmptyClass{
		{QueryID: "q1", Pool: poolKindFacts, Class: emptyClassExtractionMissing},
		{QueryID: "q2", Pool: poolKindNodes, Class: emptyClassRetrievalEmpty},
	}
	summary := runSummary{Total: 4, NotApplicable: 2}
	prov := provenance{RunDir: "/repo/features/graphtools-testsuite/evidence/20260101T000000Z", Timestamp: "2026-01-01T00:00:00Z"}
	scan := newScanOutcome(nil)

	record := renderRecord(prov, nil, summary, OutcomePassed, 0, []byte("RESULT outcome=passed\n"), *scan, nil, gate, emptyClasses)

	gateIdx := strings.Index(record, "## Extraction gate\n")
	rawIdx := strings.Index(record, "## Raw output\n")
	if gateIdx < 0 || rawIdx < 0 || gateIdx > rawIdx {
		t.Fatal("the distinct Extraction gate section is missing or misplaced")
	}
	gateSection := record[gateIdx:rawIdx]
	for _, want := range []string{"ep-1", "bike", "EXTRACTION-MISSING", "ep-2", "garden", "extracted", "Breaker outcome"} {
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
