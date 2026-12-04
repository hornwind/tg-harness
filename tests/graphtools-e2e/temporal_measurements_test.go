// Offline tests for the temporal gate's measurement recording: the
// provider-window lexical proxy rows, the overflow occurrences, the dated-edge
// coverage ratio, and the guarantee that the measurements ride the existing
// evidence ordering and credential scan without carrying captured error text.
//
// Everything here is synthetic: no test reads a real configuration, contacts a
// database, or calls a model.
package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
)

// temporalTestFixture is the minimal dated fixture: one query row with a
// temporal filter and one without.
func temporalTestFixture() *fixture {
	return &fixture{
		Queries: []queryRow{
			{ID: "t01", Text: "orchard cider press", ValidAtAfter: "2024-04-01T00:00:00Z"},
			{ID: "t02", Text: "harbor ferry channel"},
		},
	}
}

func TestTemporalMeasurements(t *testing.T) {
	t.Run("not recorded for another corpus", func(t *testing.T) {
		r := &run{opts: options{CorpusSelection: "english"}}
		if got := buildTemporalMeasurements(r); got != nil {
			t.Fatalf("buildTemporalMeasurements = %+v for the english corpus, want nil", got)
		}
	})

	t.Run("lexical rows and overflow occurrences", func(t *testing.T) {
		const overflowText = "the fact lexical window reached 67108864 matching documents and cannot double again without overflowing"
		r := &run{
			opts:    options{CorpusSelection: "temporal"},
			fixture: temporalTestFixture(),
			searchRound: &searchRoundState{
				Ran: true,
				Pools: []poolResult{
					{
						QueryID: "t01",
						Tool:    graphtools.ToolNameSearchMemoryFacts,
						Scores: []scoreRow{
							{Method: "bm25", Count: 37},
							{Method: "cosine_similarity", Count: 12},
						},
					},
					{
						QueryID: "t02",
						Tool:    graphtools.ToolNameSearchMemoryFacts,
						Scores:  []scoreRow{{Method: "bm25", Count: 5}},
					},
					{
						QueryID: "t01",
						Tool:    graphtools.ToolNameSearchNodes,
						Scores:  []scoreRow{{Method: "bm25", Count: 99}},
					},
					{
						QueryID: "t01",
						Tool:    graphtools.ToolNameSearchMemoryFacts,
						CallErr: errors.New(overflowText),
					},
					{
						QueryID: "t01",
						Tool:    graphtools.ToolNameSearchMemoryFacts,
						CallErr: errors.New("the database is unreachable"),
					},
				},
			},
		}

		m := buildTemporalMeasurements(r)
		if m == nil {
			t.Fatal("buildTemporalMeasurements returned nil for the dated corpus")
		}
		if len(m.Lexical) != 1 {
			t.Fatalf("lexical rows = %d, want exactly the one temporal fact-search bm25 channel", len(m.Lexical))
		}
		row := m.Lexical[0]
		if row.QueryID != "t01" || row.Parameters != "valid_at_after" || row.Method != "bm25" || row.ProviderWindow != 37 {
			t.Fatalf("lexical row = %+v, want t01/valid_at_after/bm25/37", row)
		}
		if m.Overflow.CallsObserved != 3 {
			t.Fatalf("overflow calls observed = %d, want the three temporal fact-search calls", m.Overflow.CallsObserved)
		}
		if m.Overflow.Occurrences != 1 || len(m.Overflow.Rows) != 1 {
			t.Fatalf("overflow occurrences = %d (rows %d), want exactly the one marked call", m.Overflow.Occurrences, len(m.Overflow.Rows))
		}
		if got := m.Overflow.Rows[0]; got.QueryID != "t01" || got.Stage != "call" {
			t.Fatalf("overflow row = %+v, want t01/call", got)
		}
		if m.LexicalLabel != temporalLexicalLabel {
			t.Fatalf("lexical label = %q, want %q", m.LexicalLabel, temporalLexicalLabel)
		}
		for _, want := range []string{"unmet", "authorized by spec owner"} {
			if !strings.Contains(m.Precondition, want) {
				t.Fatalf("precondition %q does not state %q; the evidence must never claim the precondition landed", m.Precondition, want)
			}
		}
	})

	t.Run("dated-edge ratio deduplicates by edge UUID", func(t *testing.T) {
		env := &envelopeSink{}
		env.record(graphtools.ToolNameGetEpisodeEntities, `{"episode_uuids":["e1"]}`,
			`{"edges":[{"uuid":"a","valid_at":"2024-03-01T09:00:00Z"},{"uuid":"b"}]}`, nil, 0)
		// A later re-read of the same episode must not change the coverage
		// population: the gate's first capture is the one measured.
		env.record(graphtools.ToolNameGetEpisodeEntities, `{"episode_uuids":["e1"]}`,
			`{"edges":[{"uuid":"a","valid_at":"2024-03-01T09:00:00Z"},{"uuid":"b"},{"uuid":"z"}]}`, nil, 0)
		env.record(graphtools.ToolNameGetEpisodeEntities, `{"episode_uuids":["e2"]}`,
			`{"edges":[{"uuid":"b"},{"uuid":"c","valid_at":"2025-06-15T12:00:00Z"}]}`, nil, 0)

		r := &run{
			opts:        options{CorpusSelection: "temporal"},
			ingest:      &ingestionState{order: []string{"e1", "e2"}},
			envelopeLog: env,
		}

		got := measureExtractionCoverage(r)
		if !got.Evaluated {
			t.Fatalf("coverage not evaluated although three edges were read: %+v", got)
		}
		if got.TotalEdges != 3 || got.DatedEdges != 2 {
			t.Fatalf("coverage = %d dated of %d edges, want 2 of 3 (deduplicated by UUID)", got.DatedEdges, got.TotalEdges)
		}
		if diff := got.Ratio - (2.0 / 3.0); diff > 1e-9 || diff < -1e-9 {
			t.Fatalf("coverage ratio = %v, want 2/3", got.Ratio)
		}
		if got.EpisodesMatched != 2 || got.EpisodesExpected != 2 {
			t.Fatalf("episodes matched = %d of %d, want 2 of 2", got.EpisodesMatched, got.EpisodesExpected)
		}
	})

	t.Run("coverage without a denominator is not evaluated", func(t *testing.T) {
		r := &run{
			opts:        options{CorpusSelection: "temporal"},
			ingest:      &ingestionState{order: []string{"e1"}},
			envelopeLog: &envelopeSink{},
		}
		got := measureExtractionCoverage(r)
		if got.Evaluated || got.Ratio != 0 {
			t.Fatalf("coverage = %+v, want not evaluated with no ratio", got)
		}
		if !strings.Contains(got.Note, "not measured") {
			t.Fatalf("coverage note %q does not state that nothing was measured", got.Note)
		}
	})

	t.Run("runtime copy comparison names the differing line", func(t *testing.T) {
		dir := t.TempDir()
		deployed := filepath.Join(dir, "deployed.yaml")
		copied := filepath.Join(dir, "copy.yaml")
		writeTemporalTestFile(t, deployed, "graph_memory:\n  enabled: false\n  database_backend: \"memgraph\"\nsearch:\n  node_cap: 10\n")
		writeTemporalTestFile(t, copied, "graph_memory:\n  enabled: true\n  database_backend: \"memgraph\"\nsearch:\n  node_cap: 10\n")

		got := compareConfigFiles(deployed, copied, "")
		if want := []int{2}; !slices.Equal(got.DifferingLines, want) {
			t.Fatalf("differing lines = %v, want %v", got.DifferingLines, want)
		}
		if want := "line 2: graph_memory.enabled: false -> true"; got.FieldChange != want {
			t.Fatalf("field change = %q, want %q", got.FieldChange, want)
		}
		if got.DeployedFingerprint == "" || got.LoadedFingerprint == "" {
			t.Fatal("a fingerprint is missing from the copy comparison")
		}
		if got.DeployedFingerprint == got.LoadedFingerprint {
			t.Fatal("the two fingerprints are equal although the files differ")
		}
		if got.HeldFixed == "" {
			t.Fatal("the fixed-configuration guarantee is not recorded")
		}
	})

	t.Run("load-time fingerprint survives a post-load edit", func(t *testing.T) {
		dir := t.TempDir()
		deployed := filepath.Join(dir, "deployed.yaml")
		copied := filepath.Join(dir, "copy.yaml")
		writeTemporalTestFile(t, deployed, "graph_memory:\n  enabled: false\nsearch:\n  node_cap: 10\n")
		writeTemporalTestFile(t, copied, "graph_memory:\n  enabled: true\nsearch:\n  node_cap: 10\n")
		_, loadTime, err := configFileFingerprint(copied)
		if err != nil {
			t.Fatal(err)
		}
		// The copy is edited after the run loaded it: two lines now differ from
		// the deployed file, and the edit must not be adopted as the loaded bytes.
		writeTemporalTestFile(t, copied, "graph_memory:\n  enabled: true\nsearch:\n  node_cap: 20\n")

		got := compareConfigFiles(deployed, copied, loadTime)
		if got.LoadedFingerprint != loadTime {
			t.Fatalf("loaded fingerprint = %q, want the load-time %q", got.LoadedFingerprint, loadTime)
		}
		if !got.PostLoadChange {
			t.Fatal("the post-load change is not flagged")
		}
		for _, want := range []string{"changed on disk after it was loaded", loadTime} {
			if !strings.Contains(got.Note, want) {
				t.Fatalf("note %q does not contain %q", got.Note, want)
			}
		}
		if !strings.Contains(got.HeldFixed, "not verified") {
			t.Fatalf("held-fixed statement %q does not withdraw the guarantee", got.HeldFixed)
		}
		if !strings.Contains(got.FieldChange, "current-disk comparison only") || !strings.Contains(got.FieldChange, "single-field guarantee does not hold") {
			t.Fatalf("field change %q does not mark the comparison as current-disk and multi-line", got.FieldChange)
		}
		if strings.Contains(got.FieldChange, "20") {
			t.Fatal("a non-boolean configuration value reached the comparison text")
		}
	})

	t.Run("non-boolean differing value is not reported", func(t *testing.T) {
		const secretA, secretB = "placeholder-a", "placeholder-b"
		dir := t.TempDir()
		deployed := filepath.Join(dir, "deployed.yaml")
		copied := filepath.Join(dir, "copy.yaml")
		writeTemporalTestFile(t, deployed, fmt.Sprintf("graph_memory:\n  api_token: %s\n", secretA))
		writeTemporalTestFile(t, copied, fmt.Sprintf("graph_memory:\n  api_token: %s\n", secretB))

		got := compareConfigFiles(deployed, copied, "")
		if strings.Contains(got.FieldChange, secretA) || strings.Contains(got.FieldChange, secretB) {
			t.Fatal("the field change carries a non-boolean value")
		}
		if !strings.Contains(got.FieldChange, "graph_memory.api_token") || !strings.Contains(got.FieldChange, "value omitted") {
			t.Fatalf("field change = %q, want the key named with its value omitted", got.FieldChange)
		}
	})

	t.Run("direct load records no runtime copy", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "deployed.yaml")
		writeTemporalTestFile(t, path, "graph_memory:\n  enabled: true\n")

		got := compareConfigFiles(path, path, "")
		if len(got.DifferingLines) != 0 {
			t.Fatalf("differing lines = %v for a direct load, want none", got.DifferingLines)
		}
		if got.DeployedFingerprint == "" || got.DeployedFingerprint != got.LoadedFingerprint {
			t.Fatalf("fingerprints = %q and %q for a direct load, want one shared value", got.DeployedFingerprint, got.LoadedFingerprint)
		}
		if !strings.Contains(got.Note, "no runtime copy") {
			t.Fatalf("note %q does not state that no runtime copy was used", got.Note)
		}
	})

	t.Run("prior attempts are listed with their outcomes", func(t *testing.T) {
		root := t.TempDir()
		currentDir := filepath.Join(root, "20260103T000000Z")
		if err := os.MkdirAll(currentDir, 0o755); err != nil {
			t.Fatal(err)
		}
		for name, outcome := range map[string]string{
			"20260101T000000Z": string(OutcomePreflightAbort),
			"20251231T000000Z": string(OutcomePassed),
		} {
			dir := filepath.Join(root, name)
			if err := os.MkdirAll(dir, 0o755); err != nil {
				t.Fatal(err)
			}
			writeTemporalTestFile(t, filepath.Join(dir, resultsArtifactName), fmt.Sprintf(`{"outcome":%q}`, outcome))
		}
		// A run directory with no machine record is listed, never omitted.
		if err := os.MkdirAll(filepath.Join(root, "20260102T000000Z"), 0o755); err != nil {
			t.Fatal(err)
		}

		got := priorAttempts(root, currentDir)
		want := []temporalPriorAttempt{
			{Name: "20251231T000000Z", Outcome: string(OutcomePassed)},
			{Name: "20260101T000000Z", Outcome: string(OutcomePreflightAbort)},
			{Name: "20260102T000000Z", Outcome: "no-record"},
		}
		if !slices.Equal(got, want) {
			t.Fatalf("prior attempts = %v, want %v", got, want)
		}
	})

	t.Run("artifacts carry counts only and keep the scan ordering", func(t *testing.T) {
		const decoy = "DECOY-ERROR-TEXT"
		runDir := t.TempDir()
		r := &run{
			opts:        options{CorpusSelection: "temporal", EvidenceDir: t.TempDir()},
			runDir:      runDir,
			secrets:     secretSet{needles: testNeedles},
			envelopeLog: &envelopeSink{},
			fixture:     temporalTestFixture(),
			ingest:      &ingestionState{order: []string{"e1"}},
			searchRound: &searchRoundState{
				Ran: true,
				Pools: []poolResult{{
					QueryID: "t01",
					Tool:    graphtools.ToolNameSearchMemoryFacts,
					CallErr: fmt.Errorf("the fact lexical window reached 67108864 matching documents %s", decoy),
				}},
			},
		}
		if err := writeEvidence(t.Context(), r); err != nil {
			t.Fatalf("writeEvidence returned %v on a clean temporal run", err)
		}
		t.Cleanup(func() {
			if r.scanOutcome != nil && r.scanOutcome.QuarantineDir != "" {
				_ = os.RemoveAll(r.scanOutcome.QuarantineDir)
			}
		})
		if r.scanOutcome == nil || !r.scanOutcome.Phase1Complete {
			t.Fatal("the phase-1 pass did not complete")
		}
		if len(r.scanOutcome.Hits) != 0 {
			t.Fatalf("the scan recorded %d hit(s) on a synthetically clean run", len(r.scanOutcome.Hits))
		}
		scanned := r.scanOutcome.ArtifactsScanned
		if len(scanned) == 0 || !strings.HasSuffix(scanned[len(scanned)-1], resultsArtifactName) {
			t.Fatalf("results.json is not the last artifact scanned (order: %v); the machine record must be written after the scan", scanned)
		}

		results, err := readResults(t, runDir)
		if err != nil {
			t.Fatal(err)
		}
		if results.TemporalMeasurements == nil {
			t.Fatal("results.json carries no temporal_measurements section on a dated-corpus run")
		}
		if results.TemporalMeasurements.Overflow.Occurrences != 1 {
			t.Fatalf("overflow occurrences = %d, want 1", results.TemporalMeasurements.Overflow.Occurrences)
		}
		if !strings.Contains(results.TemporalMeasurements.Precondition, "unmet") {
			t.Fatal("results.json does not record the precondition as unmet")
		}
		if !strings.Contains(results.TemporalMeasurements.ListingContracts, "covering bound") {
			t.Fatal("results.json does not record the listing contracts the run asserts")
		}
		raw := readArtifact(t, runDir, resultsArtifactName)
		if strings.Contains(raw, decoy) {
			t.Fatal("results.json carries captured error text; measurements must record counts and identities only")
		}

		r.stdoutRecord = []byte("RESULT outcome=passed failed=0 total=0 contract_failed=0 relevance_flagged=0 not_applicable=0\n")
		if err := finalizeStdoutEvidence(t.Context(), r); err != nil {
			t.Fatalf("finalizeStdoutEvidence returned %v on a clean run", err)
		}
		record := readArtifact(t, runDir, evidenceRecordName)
		for _, want := range []string{"## Temporal measurements", temporalLexicalLabel, "Overflow behavior", "Extraction coverage"} {
			if !strings.Contains(record, want) {
				t.Fatalf("record.md does not contain %q", want)
			}
		}
		if strings.Contains(record, decoy) {
			t.Fatal("record.md carries captured error text")
		}
	})
}

// writeTemporalTestFile writes one synthetic fixture file.
func writeTemporalTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

// readArtifact returns one artifact's bytes.
func readArtifact(t *testing.T, runDir, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(runDir, name))
	if err != nil {
		t.Fatalf("read artifact %s: %v", name, err)
	}
	return string(data)
}
