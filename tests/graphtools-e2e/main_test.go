// TASK-001 contract-shape tests only (approved erratum E14). Exit BEHAVIOR
// and policy tests (TestDecideOutcome, TestPrintResultFailedCount, the strict
// gating table) belong to TASK-014's exit_test.go; the two files' test names
// are disjoint. Everything here is offline: no container, credentials, model,
// or network.
package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
)

func TestParseOptionsPrecedence(t *testing.T) {
	envAll := map[string]string{
		"GRAPHTEST_CONFIG":           "/env/agent.yaml",
		"GRAPHTEST_EVIDENCE_DIR":     "/env/evidence",
		"GRAPHTEST_STRICT_RELEVANCE": "true",
		"GRAPHTEST_SCENARIOS":        "env-one, env-two",
		"GRAPHTEST_INJECT_FAILURE":   "q99",
		"GRAPHTEST_CHAT":             "secondary",
		"GRAPHTEST_BOLT_URI":         "bolt://env:7687",
	}
	tests := []struct {
		name string
		args []string
		env  map[string]string
		want options
	}{
		{
			name: "defaults when no flag and no env",
			args: nil,
			env:  map[string]string{},
			want: options{
				ConfigPath:      defaultConfigPath,
				EvidenceDir:     defaultEvidenceDir,
				ChatSelection:   "primary",
				CorpusSelection: "original",
				BoltURI:         defaultBoltURI,
			},
		},
		{
			name: "env beats default for every knob",
			args: nil,
			env:  envAll,
			want: options{
				ConfigPath:      "/env/agent.yaml",
				EvidenceDir:     "/env/evidence",
				StrictRelevance: true,
				ScenarioFilter:  []string{"env-one", "env-two"},
				InjectFailure:   "q99",
				ChatSelection:   "secondary",
				CorpusSelection: "original",
				BoltURI:         "bolt://env:7687",
			},
		},
		{
			name: "flag beats env for every knob",
			args: []string{
				"--config-path", "/flag/agent.yaml",
				"--evidence-dir", "/flag/evidence",
				"--strict-relevance=false",
				"--scenarios", "flag-one,flag-two",
				"--inject-failure", "q01",
				"--chat", "primary",
				"--bolt-uri", "bolt://flag:7687",
			},
			env: envAll,
			want: options{
				ConfigPath:      "/flag/agent.yaml",
				EvidenceDir:     "/flag/evidence",
				StrictRelevance: false,
				ScenarioFilter:  []string{"flag-one", "flag-two"},
				InjectFailure:   "q01",
				ChatSelection:   "primary",
				CorpusSelection: "original",
				BoltURI:         "bolt://flag:7687",
			},
		},
		{
			name: "explicit true flag beats env false",
			args: []string{"--strict-relevance"},
			env: map[string]string{
				"GRAPHTEST_STRICT_RELEVANCE": "false",
			},
			want: options{
				ConfigPath:      defaultConfigPath,
				EvidenceDir:     defaultEvidenceDir,
				StrictRelevance: true,
				ChatSelection:   "primary",
				CorpusSelection: "original",
				BoltURI:         defaultBoltURI,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string { return tt.env[k] }
			got, err := parseOptions(tt.args, getenv)
			if err != nil {
				t.Fatalf("parseOptions(%v) returned an error: %v", tt.args, err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("parseOptions(%v) = %+v, want %+v", tt.args, got, tt.want)
			}
		})
	}
}

func TestParseOptionsKeepDataPrecedence(t *testing.T) {
	tests := []struct {
		name string
		args []string
		env  map[string]string
		want options
	}{
		{
			// Discriminating: if the env value wins over the explicit flag,
			// KeepData becomes true.
			name: "flag false beats env true",
			args: []string{"--keep-data=false"},
			env:  map[string]string{"GRAPHTEST_KEEP_DATA": "true"},
			want: options{
				ConfigPath:      defaultConfigPath,
				EvidenceDir:     defaultEvidenceDir,
				ChatSelection:   "primary",
				CorpusSelection: "original",
				BoltURI:         defaultBoltURI,
			},
		},
		{
			// Discriminating: if the env value wins over the explicit flag,
			// KeepData becomes false.
			name: "flag true beats env false",
			args: []string{"--keep-data"},
			env:  map[string]string{"GRAPHTEST_KEEP_DATA": "false"},
			want: options{
				ConfigPath:      defaultConfigPath,
				EvidenceDir:     defaultEvidenceDir,
				KeepData:        true,
				ChatSelection:   "primary",
				CorpusSelection: "original",
				BoltURI:         defaultBoltURI,
			},
		},
		{
			// Discriminating: if the env fallback is not read, KeepData
			// stays false.
			name: "env true beats default",
			args: nil,
			env:  map[string]string{"GRAPHTEST_KEEP_DATA": "true"},
			want: options{
				ConfigPath:      defaultConfigPath,
				EvidenceDir:     defaultEvidenceDir,
				KeepData:        true,
				ChatSelection:   "primary",
				CorpusSelection: "original",
				BoltURI:         defaultBoltURI,
			},
		},
		{
			name: "default with neither",
			args: nil,
			env:  map[string]string{},
			want: options{
				ConfigPath:      defaultConfigPath,
				EvidenceDir:     defaultEvidenceDir,
				ChatSelection:   "primary",
				CorpusSelection: "original",
				BoltURI:         defaultBoltURI,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string { return tt.env[k] }
			got, err := parseOptions(tt.args, getenv)
			if err != nil {
				t.Fatalf("parseOptions(%v) returned an error: %v", tt.args, err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("parseOptions(%v) = %+v, want %+v", tt.args, got, tt.want)
			}
		})
	}
}

func TestParseOptionsKeepDataRefusal(t *testing.T) {
	tests := []struct {
		name     string
		envValue string
		wantErr  bool
		wantKeep bool
	}{
		{name: "yes is refused", envValue: "yes", wantErr: true},
		{name: "maybe true is refused", envValue: "maybe true", wantErr: true},
		{name: "false parses cleanly", envValue: "false", wantKeep: false},
		{name: "true parses cleanly", envValue: "true", wantKeep: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string {
				if k == "GRAPHTEST_KEEP_DATA" {
					return tt.envValue
				}
				return ""
			}
			got, err := parseOptions(nil, getenv)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("parseOptions accepted GRAPHTEST_KEEP_DATA=%q; want a refusal error", tt.envValue)
				}
				for _, want := range []string{"GRAPHTEST_KEEP_DATA", fmt.Sprintf("%q", tt.envValue), "not a boolean"} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("error %q does not contain %q", err.Error(), want)
					}
				}
				return
			}
			if err != nil {
				t.Fatalf("parseOptions rejected GRAPHTEST_KEEP_DATA=%q: %v", tt.envValue, err)
			}
			if got.KeepData != tt.wantKeep {
				t.Errorf("KeepData = %t, want %t for env value %q", got.KeepData, tt.wantKeep, tt.envValue)
			}
		})
	}
}

func TestParseOptionsRejectsUnknownChat(t *testing.T) {
	tests := []struct {
		name     string
		args     []string
		env      map[string]string
		offender string
	}{
		{
			name:     "offending flag value",
			args:     []string{"--chat", "tertiary"},
			env:      map[string]string{},
			offender: "tertiary",
		},
		{
			name:     "offending env value",
			args:     nil,
			env:      map[string]string{"GRAPHTEST_CHAT": "chat-3"},
			offender: "chat-3",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string { return tt.env[k] }
			_, err := parseOptions(tt.args, getenv)
			if err == nil {
				t.Fatalf("parseOptions(%v) accepted an invalid chat selection; want a validation error", tt.args)
			}
			for _, want := range []string{"--chat", tt.offender, "primary", "secondary"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err.Error(), want)
				}
			}
		})
	}
}

func TestCorpusSelectionPrecedence(t *testing.T) {
	tests := []struct {
		name string
		args []string
		env  map[string]string
		want string
	}{
		{
			name: "defaults to original with no flag and no env",
			args: nil,
			env:  map[string]string{},
			want: "original",
		},
		{
			name: "env selects english when the flag is absent",
			args: nil,
			env:  map[string]string{"GRAPHTEST_CORPUS": "english"},
			want: "english",
		},
		{
			name: "flag original beats env english",
			args: []string{"--corpus", "original"},
			env:  map[string]string{"GRAPHTEST_CORPUS": "english"},
			want: "original",
		},
		{
			name: "flag english with env english",
			args: []string{"--corpus", "english"},
			env:  map[string]string{"GRAPHTEST_CORPUS": "english"},
			want: "english",
		},
		{
			name: "env selects temporal when the flag is absent",
			args: nil,
			env:  map[string]string{"GRAPHTEST_CORPUS": "temporal"},
			want: "temporal",
		},
		{
			name: "flag temporal beats env english",
			args: []string{"--corpus", "temporal"},
			env:  map[string]string{"GRAPHTEST_CORPUS": "english"},
			want: "temporal",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string { return tt.env[k] }
			got, err := parseOptions(tt.args, getenv)
			if err != nil {
				t.Fatalf("parseOptions(%v) returned an error: %v", tt.args, err)
			}
			if got.CorpusSelection != tt.want {
				t.Errorf("CorpusSelection = %q, want %q", got.CorpusSelection, tt.want)
			}
		})
	}

	// The default selection resolves to the original file and profile, so a
	// run that never passes the flag behaves exactly as before the split.
	sel, err := resolveCorpus("original")
	if err != nil {
		t.Fatalf("resolveCorpus(original) failed: %v", err)
	}
	if sel.path != corpusFixturePath {
		t.Errorf("resolveCorpus(original).path = %q, want %q", sel.path, corpusFixturePath)
	}
	if !reflect.DeepEqual(sel.profile, originalProfile()) {
		t.Error("resolveCorpus(original).profile is not the original profile")
	}

	// The temporal selection resolves to the dated corpus's file and profile.
	temporalSel, err := resolveCorpus("temporal")
	if err != nil {
		t.Fatalf("resolveCorpus(temporal) failed: %v", err)
	}
	if temporalSel.path != temporalCorpusPath {
		t.Errorf("resolveCorpus(temporal).path = %q, want %q", temporalSel.path, temporalCorpusPath)
	}
	if !reflect.DeepEqual(temporalSel.profile, temporalProfile()) {
		t.Error("resolveCorpus(temporal).profile is not the temporal profile")
	}
}

func TestParseOptionsRejectsUnknownCorpus(t *testing.T) {
	tests := []struct {
		name     string
		args     []string
		env      map[string]string
		offender string
	}{
		{
			name:     "offending flag value",
			args:     []string{"--corpus", "bogus"},
			env:      map[string]string{},
			offender: "bogus",
		},
		{
			name:     "offending env value",
			args:     nil,
			env:      map[string]string{"GRAPHTEST_CORPUS": "bogus"},
			offender: "bogus",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string { return tt.env[k] }
			_, err := parseOptions(tt.args, getenv)
			if err == nil {
				t.Fatalf("parseOptions(%v) accepted an invalid corpus selection; want a validation error", tt.args)
			}
			for _, want := range []string{"--corpus", tt.offender, "original", "english", "temporal"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err.Error(), want)
				}
			}
		})
	}

	// The resolver refuses unknown names independently of the parser.
	if _, err := resolveCorpus("bogus"); err == nil {
		t.Error("resolveCorpus accepted an unknown corpus name; the resolver must refuse it too")
	} else {
		for _, want := range []string{"bogus", "original", "english", "temporal"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("resolveCorpus error %q does not name %q", err.Error(), want)
			}
		}
	}
}

func TestParseOptionsFilterSplitAndTrim(t *testing.T) {
	tests := []struct {
		name string
		args []string
		env  map[string]string
		want []string
	}{
		{
			name: "empty filter means all scenarios",
			args: nil,
			env:  map[string]string{},
			want: nil,
		},
		{
			name: "split on comma, trim, drop empties",
			args: []string{"--scenarios", "a, b ,,c,"},
			env:  map[string]string{},
			want: []string{"a", "b", "c"},
		},
		{
			name: "single name is trimmed",
			args: []string{"--scenarios", " ingest-drain "},
			env:  map[string]string{},
			want: []string{"ingest-drain"},
		},
		{
			name: "env filter is split the same way",
			args: nil,
			env:  map[string]string{"GRAPHTEST_SCENARIOS": "x, y"},
			want: []string{"x", "y"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string { return tt.env[k] }
			got, err := parseOptions(tt.args, getenv)
			if err != nil {
				t.Fatalf("parseOptions(%v) returned an error: %v", tt.args, err)
			}
			if !reflect.DeepEqual(got.ScenarioFilter, tt.want) {
				t.Errorf("ScenarioFilter = %v, want %v", got.ScenarioFilter, tt.want)
			}
		})
	}
}

func TestParseOptionsRejectsWhitespaceInjection(t *testing.T) {
	tests := []struct {
		name string
		args []string
		env  map[string]string
	}{
		{
			name: "flag value with a space",
			args: []string{"--inject-failure", "q0 1"},
			env:  map[string]string{},
		},
		{
			name: "flag value with a newline",
			args: []string{"--inject-failure", "q01\nx"},
			env:  map[string]string{},
		},
		{
			name: "env value with a tab",
			args: nil,
			env:  map[string]string{"GRAPHTEST_INJECT_FAILURE": "q0\t1"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getenv := func(k string) string { return tt.env[k] }
			_, err := parseOptions(tt.args, getenv)
			if err == nil {
				t.Fatalf("parseOptions(%v) accepted a multi-token inject-failure value; want a validation error", tt.args)
			}
			if !strings.Contains(err.Error(), "inject-failure") {
				t.Errorf("error %q does not name the --inject-failure option", err.Error())
			}
		})
	}
	// Control: a single token passes through verbatim.
	got, err := parseOptions([]string{"--inject-failure", "q01"}, func(string) string { return "" })
	if err != nil {
		t.Fatalf("parseOptions rejected the single-token value q01: %v", err)
	}
	if got.InjectFailure != "q01" {
		t.Errorf("InjectFailure = %q, want %q", got.InjectFailure, "q01")
	}
}

func TestObservationValuesAreSingleToken(t *testing.T) {
	tests := []struct {
		name      string
		obs       Observation
		wantErr   bool
		wantField string
	}{
		{
			name: "single-token values pass",
			obs: Observation{
				Scenario: "search-retrieval",
				Tier:     TierRelevance,
				Verdict:  VerdictPass,
				Reason:   "a reason with free text",
				Values:   map[string]string{"count": "3", "label": "A-1", "gap": "0.42"},
			},
			wantErr: false,
		},
		{
			name: "value with an inner space is rejected",
			obs: Observation{
				Scenario: "s",
				Values:   map[string]string{"k": "two words"},
			},
			wantErr:   true,
			wantField: "two words",
		},
		{
			name: "value with a tab is rejected",
			obs: Observation{
				Scenario: "s",
				Values:   map[string]string{"k": "a\tb"},
			},
			wantErr: true,
		},
		{
			name: "value with trailing whitespace is rejected",
			obs: Observation{
				Scenario: "s",
				Values:   map[string]string{"k": "x "},
			},
			wantErr: true,
		},
		{
			name:    "empty scenario name is rejected",
			obs:     Observation{Scenario: "", Values: map[string]string{"k": "v"}},
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validateObservation(tt.obs)
			if tt.wantErr && err == nil {
				t.Fatalf("validateObservation accepted %+v; want an error", tt.obs)
			}
			if !tt.wantErr && err != nil {
				t.Fatalf("validateObservation rejected %+v: %v", tt.obs, err)
			}
			if tt.wantErr && tt.wantField != "" && !strings.Contains(err.Error(), tt.wantField) {
				t.Errorf("error %q does not name the offending value %q", err.Error(), tt.wantField)
			}
		})
	}
}

func TestAddObservationRejectsMultiTokenValues(t *testing.T) {
	r := &run{}
	err := r.addObservation(Observation{
		Scenario: "search-retrieval",
		Tier:     TierRelevance,
		Verdict:  VerdictFlagged,
		Reason:   "reason text may contain spaces",
		Values:   map[string]string{"margin": "two words"},
	})
	if err == nil {
		t.Fatal("addObservation accepted a multi-token value; want a validation error")
	}
	if len(r.observations) != 0 {
		t.Errorf("addObservation appended %d observation(s) despite the validation error; the seam must reject before appending", len(r.observations))
	}
	err = r.addObservation(Observation{
		Scenario: "search-retrieval",
		Tier:     TierRelevance,
		Verdict:  VerdictFlagged,
		Reason:   "reason text may contain spaces",
		Values:   map[string]string{"margin": "0.31"},
	})
	if err != nil {
		t.Fatalf("addObservation rejected a single-token value: %v", err)
	}
	if len(r.observations) != 1 {
		t.Errorf("observations length = %d, want 1", len(r.observations))
	}
}

func TestSummarizeCounts(t *testing.T) {
	obs := []Observation{
		{Scenario: "a", Tier: TierContract, Verdict: VerdictPass},
		{Scenario: "b", Tier: TierContract, Verdict: VerdictFail},
		{Scenario: "c", Tier: TierRelevance, Verdict: VerdictPass},
		{Scenario: "d", Tier: TierRelevance, Verdict: VerdictFlagged},
		{Scenario: "e", Tier: TierContract, Verdict: VerdictNotApplicable},
		{Scenario: "f", Tier: TierRelevance, Verdict: VerdictNotApplicable},
	}
	s := summarize(obs, abortIngestionInsufficient)
	if s.Total != len(obs) {
		t.Errorf("Total = %d, want %d; not-applicable observations count toward Total", s.Total, len(obs))
	}
	if s.ContractFailed != 1 {
		t.Errorf("ContractFailed = %d, want 1", s.ContractFailed)
	}
	if s.RelevanceFlagged != 1 {
		t.Errorf("RelevanceFlagged = %d, want 1", s.RelevanceFlagged)
	}
	if s.NotApplicable != 2 {
		t.Errorf("NotApplicable = %d, want 2", s.NotApplicable)
	}
	if s.Abort != abortIngestionInsufficient {
		t.Errorf("Abort = %q, want %q; summarize passes the abort kind through", s.Abort, abortIngestionInsufficient)
	}
	empty := summarize(nil, abortNone)
	if empty != (runSummary{Abort: abortNone}) {
		t.Errorf("summarize(nil) = %+v, want the zero summary", empty)
	}
}

func TestAbortObservationExitsNonzero(t *testing.T) {
	// The E16 regression: a ("", 0) placeholder fails every case below.
	tests := []struct {
		name        string
		obs         []Observation
		abort       abortKind
		wantOutcome Outcome
		wantExit    int
	}{
		{"preflight abort", []Observation{{Scenario: "preflight", Tier: TierContract, Verdict: VerdictFail}},
			abortPreflight, OutcomePreflightAbort, 1},
		{"breaker abort", []Observation{{Scenario: "ingest-submit", Tier: TierContract, Verdict: VerdictFail}},
			abortIngestionInsufficient, OutcomeIngestionInsufficient, 1},
		{"security abort", nil, abortSecurity, OutcomeSecurityFailure, 1},
		{"no abort, no failure", []Observation{{Scenario: "s", Tier: TierContract, Verdict: VerdictPass}},
			abortNone, OutcomePassed, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := summarize(tt.obs, tt.abort)
			got, exit := decideOutcome(s, false)
			if got != tt.wantOutcome || exit != tt.wantExit {
				t.Errorf("decideOutcome(%+v) = (%q, %d), want (%q, %d)", s, got, exit, tt.wantOutcome, tt.wantExit)
			}
			if s.Total != len(tt.obs) {
				t.Errorf("Total = %d, want %d", s.Total, len(tt.obs))
			}
		})
	}
}

func TestPrintResultKeyOrder(t *testing.T) {
	s := runSummary{Total: 6, ContractFailed: 1, RelevanceFlagged: 2, NotApplicable: 2}
	var buf bytes.Buffer
	printResult(&buf, OutcomeContractFailure, s, false)
	want := "RESULT outcome=contract-failure failed=1 total=6 contract_failed=1 relevance_flagged=2 not_applicable=2\n"
	if buf.String() != want {
		t.Errorf("printResult line = %q, want %q", buf.String(), want)
	}
	buf.Reset()
	printResult(&buf, OutcomeRelevanceFailure, s, true)
	want = "RESULT outcome=relevance-failure failed=3 total=6 contract_failed=1 relevance_flagged=2 not_applicable=2\n"
	if buf.String() != want {
		t.Errorf("printResult line = %q, want %q", buf.String(), want)
	}
}

func TestOutcomeLabelConstants(t *testing.T) {
	tests := []struct {
		got  string
		want string
	}{
		{string(OutcomePassed), "passed"},
		{string(OutcomeContractFailure), "contract-failure"},
		{string(OutcomeRelevanceFailure), "relevance-failure"},
		{string(OutcomeIngestionInsufficient), "ingestion-insufficient"},
		{string(OutcomePreflightAbort), "preflight-abort"},
		{string(OutcomeSecurityFailure), "security-failure"},
		{string(TierContract), "contract"},
		{string(TierRelevance), "relevance"},
		{string(VerdictPass), "pass"},
		{string(VerdictFail), "fail"},
		{string(VerdictFlagged), "flagged"},
		{string(VerdictNotApplicable), "not-applicable"},
		{string(abortPreflight), "preflight"},
		{string(abortIngestionInsufficient), "ingestion-insufficient"},
		{string(abortSecurity), "security"},
	}
	for _, tt := range tests {
		if tt.got != tt.want {
			t.Errorf("frozen label = %q, want %q", tt.got, tt.want)
		}
	}
	var none abortKind
	if none != abortNone || string(abortNone) != "" {
		t.Errorf("abortNone = %q, want the empty abort kind", string(abortNone))
	}
}

func TestRunScenarioRecoversPanic(t *testing.T) {
	panicky := scenario{name: "boom-check", run: func(context.Context, *run) error {
		panic("kaboom")
	}}
	err := runScenario(context.TODO(), &run{}, panicky)
	if err == nil {
		t.Fatal("runScenario returned nil for a panicking scenario; the boundary must convert the panic into an error")
	}
	for _, want := range []string{"boom-check", "panicked", "kaboom"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not contain %q", err.Error(), want)
		}
	}
	plain := errors.New("plain scenario failure")
	failing := scenario{name: "plain", run: func(context.Context, *run) error { return plain }}
	err = runScenario(context.TODO(), &run{}, failing)
	if !errors.Is(err, plain) {
		t.Errorf("runScenario altered a plain failure: %v", err)
	}
	passing := scenario{name: "ok", run: func(context.Context, *run) error { return nil }}
	if err = runScenario(context.TODO(), &run{}, passing); err != nil {
		t.Errorf("runScenario returned %v for a passing scenario; want nil", err)
	}
}

func TestRunCleanupsLIFOAndContinues(t *testing.T) {
	var order []string
	r := &run{}
	r.registerCleanup("first", func() error {
		order = append(order, "first")
		return nil
	})
	r.registerCleanup("second", func() error {
		order = append(order, "second")
		return errors.New("second exploded")
	})
	r.registerCleanup("third", func() error {
		order = append(order, "third")
		return nil
	})
	errs := r.runCleanups()
	if want := []string{"third", "second", "first"}; !reflect.DeepEqual(order, want) {
		t.Errorf("cleanup order = %v, want %v (LIFO)", order, want)
	}
	if len(errs) != 1 {
		t.Fatalf("runCleanups collected %d errors, want 1: %v", len(errs), errs)
	}
	for _, want := range []string{"second", "second exploded"} {
		if !strings.Contains(errs[0].Error(), want) {
			t.Errorf("cleanup error %q does not contain %q", errs[0].Error(), want)
		}
	}
}

func TestFilterScenarios(t *testing.T) {
	all := []scenario{{name: "a"}, {name: "b"}, {name: "c"}}
	if got := filterScenarios(all, nil); !reflect.DeepEqual(got, all) {
		t.Errorf("filterScenarios(all, nil) = %v, want all three in order", got)
	}
	got := filterScenarios(all, []string{"c", "a"})
	if len(got) != 2 || got[0].name != "a" || got[1].name != "c" {
		t.Errorf("filterScenarios(all, [c a]) = %v, want [a c] in TABLE order", got)
	}
	if got := filterScenarios(all, []string{"zzz"}); len(got) != 0 {
		t.Errorf("filterScenarios(all, [zzz]) = %v, want empty; main aborts on that", got)
	}
}

func TestScenarioFilterZeroMatchAborts(t *testing.T) {
	all := []scenario{{name: "a"}, {name: "b"}, {name: "c"}}
	// A non-empty filter matching nothing yields the Step 2b abort error:
	// main prints it and exits nonzero before any setup.
	_, err := selectScenarios(all, []string{"no-such-scenario"})
	if err == nil {
		t.Fatal("selectScenarios returned no error for a zero-match filter; main would run a vacuous green")
	}
	for _, want := range []string{"no-such-scenario", "a", "b", "c"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not contain %q", err.Error(), want)
		}
	}
	// The same holds for an empty roster with a filter naming anything.
	if _, err := selectScenarios(nil, []string{"x"}); err == nil {
		t.Error("selectScenarios returned no error for a filter against an empty roster")
	}
	// Empty filter and matching filters select normally.
	got, err := selectScenarios(all, nil)
	if err != nil || len(got) != 3 {
		t.Errorf("selectScenarios(all, nil) = (%v, %v); want all three, no error", got, err)
	}
	got, err = selectScenarios(all, []string{"c", "a"})
	if err != nil || len(got) != 2 || got[0].name != "a" || got[1].name != "c" {
		t.Errorf("selectScenarios(all, [c a]) = (%v, %v); want [a c], no error", got, err)
	}
}

func TestMissingConfigAbortLineIsEmitted(t *testing.T) {
	// F1 regression: a defer-only drain loses this line, because os.Exit skips
	// defers. The test proves the print-then-stop pair main Step 3 uses.
	tee, err := startStdoutTee()
	if err != nil {
		t.Fatalf("startStdoutTee failed: %v", err)
	}
	defer func() { _ = tee.stop() }()
	fmt.Printf("FAIL load-config: %v\n", missingConfigError("/nonexistent/agent.yaml"))
	captured := tee.stop()
	text := string(captured)
	for _, want := range []string{"load-config", "/nonexistent/agent.yaml", "--config-path", "GRAPHTEST_CONFIG"} {
		if !strings.Contains(text, want) {
			t.Errorf("captured stdout %q does not contain %q", text, want)
		}
	}
	if again := tee.stop(); !bytes.Equal(captured, again) {
		t.Errorf("second stop() returned different bytes: %q vs %q", text, string(again))
	}
}

func TestStdoutTeeStopIsIdempotent(t *testing.T) {
	real := os.Stdout
	tee, err := startStdoutTee()
	if err != nil {
		t.Fatalf("startStdoutTee failed: %v", err)
	}
	defer func() { _ = tee.stop() }()
	fmt.Print("tee-check 42\n")
	first := tee.stop()
	if !bytes.Contains(first, []byte("tee-check 42")) {
		t.Errorf("captured bytes %q do not contain the printed line", string(first))
	}
	if os.Stdout != real {
		t.Error("stop() did not restore os.Stdout")
	}
	second := tee.stop()
	if !bytes.Equal(first, second) {
		t.Errorf("second stop() returned different bytes: %q vs %q", string(first), string(second))
	}
}

// TestHooksFailSafeOnBareRun pins the frozen hooks on a bare run. NO HOOK STUB
// REMAINS: every hook is implemented, and each still refuses an uninitialized
// lifecycle with a non-nil error, so a run that skipped its setup steps can
// never print RESULT outcome=passed. The refusal is the hooks' own entry guard
// (a missing configuration path, a nil effective configuration, an absent
// evidence run directory), not a not-implemented placeholder. The behavior of
// each filled hook is pinned by its owning task's tests.
func TestHooksFailSafeOnBareRun(t *testing.T) {
	r := &run{}
	ctx := context.TODO()
	hooks := []struct {
		name string
		err  error
	}{
		{"loadAndOverrideConfig", loadAndOverrideConfig(ctx, r)},
		{"preflight", preflight(ctx, r)},
		{"writeEvidence", writeEvidence(ctx, r)},
	}
	for _, h := range hooks {
		if h.err == nil {
			t.Errorf("hook %s returned nil on a bare run; every hook must refuse an uninitialized lifecycle so no run can accidentally print RESULT outcome=passed", h.name)
		}
	}
	// The filled TASK-006 hook is a no-op on a bare run: preflight aborted
	// before assembly left no stack, so this hook owns nothing. Step 9 always
	// runs teardown, and the cleanup registered at Step 5 is then the only
	// tmpbolt remover. A non-nil error here would print a FAIL line on every
	// pre-assembly abort.
	if err := teardown(ctx, &run{}); err != nil {
		t.Errorf("teardown on a run with no stack returned %v; preflight aborted before assembly, so the hook owns nothing and must be a no-op", err)
	}
}

// TestCheckExtractionModeScope pins the corpus-scope gate: the combined mode is
// refused everywhere except the english selection, and every other mode value,
// including the omitted one, never triggers the gate. Here the empty value and
// separate are indistinguishable, so the omitted key's resolution to separate
// is pinned by TestExtractionModeProvenance instead.
func TestCheckExtractionModeScope(t *testing.T) {
	tests := []struct {
		name      string
		mode      string
		selection string
		wantErr   bool
	}{
		{name: "combined mode with the original corpus is rejected", mode: "combined_english", selection: "original", wantErr: true},
		{name: "combined mode with the english corpus passes", mode: "combined_english", selection: "english", wantErr: false},
		{name: "separate mode with the original corpus passes", mode: "separate", selection: "original", wantErr: false},
		{name: "omitted mode with the original corpus resolves to separate and passes", mode: "", selection: "original", wantErr: false},
		{name: "omitted mode with the english corpus resolves to separate and passes", mode: "", selection: "english", wantErr: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := &config.GraphMemoryConfig{SingleEpisodeExtraction: tt.mode}
			err := checkExtractionModeScope(g, tt.selection)
			if !tt.wantErr {
				if err != nil {
					t.Fatalf("checkExtractionModeScope(mode %q, selection %q) = %v; want nil", tt.mode, tt.selection, err)
				}
				return
			}
			if err == nil {
				t.Fatalf("checkExtractionModeScope accepted mode %q with selection %q; want a rejection", tt.mode, tt.selection)
			}
			for _, want := range []string{tt.mode, tt.selection, "--corpus english", "single_episode_extraction: separate"} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error %q does not name %q", err.Error(), want)
				}
			}
		})
	}
}

// TestExtractionModeProvenance pins the effective-mode provenance: the raw
// config value is recorded through the resolver (so an omitted key records
// separate) and the report renders an extraction-mode line.
func TestExtractionModeProvenance(t *testing.T) {
	combined := buildConfigProvenance(&config.Config{
		GraphMemory: config.GraphMemoryConfig{SingleEpisodeExtraction: "combined_english"},
	}, nil, "fp")
	if combined.EffectiveExtractionMode != "combined_english" {
		t.Errorf("EffectiveExtractionMode = %q, want combined_english", combined.EffectiveExtractionMode)
	}
	omitted := buildConfigProvenance(&config.Config{}, nil, "fp")
	if omitted.EffectiveExtractionMode != "separate" {
		t.Errorf("EffectiveExtractionMode = %q for an omitted key; the resolver must record separate", omitted.EffectiveExtractionMode)
	}
	var b strings.Builder
	renderProvenance(&b, provenance{Config: configProvenance{EffectiveExtractionMode: "combined_english"}})
	if want := "- extraction mode: combined_english\n"; !strings.Contains(b.String(), want) {
		t.Errorf("renderProvenance output does not contain %q, got:\n%s", want, b.String())
	}
}
