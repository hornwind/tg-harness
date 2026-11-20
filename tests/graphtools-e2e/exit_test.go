// TASK-014 exit-BEHAVIOR tests (approved erratum E14). This file owns
// TestDecideOutcome, TestPrintResultFailedCount, and the strict-gating table;
// contract-SHAPE tests live in main_test.go and the names are disjoint. The
// bodies under test are TASK-001's frozen decideOutcome/summarize/printResult
// (E16): this file exercises them and never edits them. Everything here is
// offline: no container, credentials, model, or network.
package main

import (
	"bytes"
	"fmt"
	"testing"
)

func TestDecideOutcome(t *testing.T) {
	tests := []struct {
		name        string
		summary     runSummary
		strict      bool
		wantOutcome Outcome
		wantExit    int
	}{
		{"clean run passes", runSummary{Total: 3}, false, OutcomePassed, 0},
		{"contract failure exits nonzero without strict", runSummary{Total: 3, ContractFailed: 1}, false, OutcomeContractFailure, 1},
		{"contract failure exits nonzero under strict", runSummary{Total: 3, ContractFailed: 1}, true, OutcomeContractFailure, 1},
		{"relevance flag exits zero by default", runSummary{Total: 3, RelevanceFlagged: 1}, false, OutcomePassed, 0},
		{"relevance flag exits nonzero under strict", runSummary{Total: 3, RelevanceFlagged: 1}, true, OutcomeRelevanceFailure, 1},
		{"multiple flags exit zero by default", runSummary{Total: 3, RelevanceFlagged: 2}, false, OutcomePassed, 0},
		{"multiple flags exit nonzero under strict", runSummary{Total: 3, RelevanceFlagged: 2}, true, OutcomeRelevanceFailure, 1},
		{"not-applicable never gates", runSummary{Total: 3, NotApplicable: 3}, true, OutcomePassed, 0},
		{"breaker keeps its distinct label", runSummary{Total: 3, Abort: abortIngestionInsufficient}, false, OutcomeIngestionInsufficient, 1},
		{"breaker outranks contract failure", runSummary{ContractFailed: 2, Abort: abortIngestionInsufficient}, false, OutcomeIngestionInsufficient, 1},
		{"contract outranks relevance under strict", runSummary{ContractFailed: 1, RelevanceFlagged: 1}, true, OutcomeContractFailure, 1},
		{"preflight abort exits nonzero", runSummary{Abort: abortPreflight}, false, OutcomePreflightAbort, 1},
		{"security outranks every other label", runSummary{ContractFailed: 2, RelevanceFlagged: 1, Abort: abortSecurity}, true, OutcomeSecurityFailure, 1},
		{"empty observation list passes", runSummary{}, false, OutcomePassed, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotOutcome, gotExit := decideOutcome(tt.summary, tt.strict)
			if gotOutcome != tt.wantOutcome || gotExit != tt.wantExit {
				t.Fatalf("decideOutcome(%+v, %v) = (%q, %d), want (%q, %d)",
					tt.summary, tt.strict, gotOutcome, gotExit, tt.wantOutcome, tt.wantExit)
			}
		})
	}
}

func TestExitCounterProjection(t *testing.T) {
	// The mixed set is appended through the frozen addObservation seam — the
	// only path scenario tasks use — so the counters are proven against real
	// observations, not a hand-built slice. The relevance misses and the
	// mutation rebuild finding are both VerdictFlagged: the pairing rule
	// forbids TierRelevance+VerdictFail, and there is no RelevanceFailed
	// counter for summarize to fill.
	r := &run{}
	mixed := []Observation{
		{Scenario: "contract-arg-validation", Tier: TierContract, Verdict: VerdictPass, Reason: "invalid arguments rejected"},
		{Scenario: "search-retrieval", Tier: TierContract, Verdict: VerdictFail, Reason: "search Call returned an error"},
		{Scenario: "search-retrieval", Tier: TierRelevance, Verdict: VerdictPass},
		{Scenario: "search-retrieval", Tier: TierRelevance, Verdict: VerdictFlagged, Reason: "A1 top-rank miss: expected-cluster row first seen at rank 3"},
		{Scenario: "mutate-episode-delete", Tier: TierRelevance, Verdict: VerdictFlagged, Reason: "incomplete-family state with survivors: stale-kept summary", Values: map[string]string{"survivors": "2"}},
		{Scenario: "search-query-divergence", Tier: TierContract, Verdict: VerdictNotApplicable, Reason: "filtered round"},
		{Scenario: "search-retrieval", Tier: TierRelevance, Verdict: VerdictNotApplicable, Reason: "no reranker: rescue check skipped"},
	}
	for _, o := range mixed {
		if err := r.addObservation(o); err != nil {
			t.Fatalf("addObservation(%q) = %v; the mixed projection set must pass the frozen seam validation", o.Scenario, err)
		}
	}
	s := summarize(r.observations, abortNone)
	want := runSummary{Total: 7, ContractFailed: 1, RelevanceFlagged: 2, NotApplicable: 2, Abort: abortNone}
	if s != want {
		t.Fatalf("summarize = %+v, want %+v; Total counts every observation, NotApplicable counts across tiers, and pass verdicts enter no counter", s, want)
	}
	if outcome, exit := decideOutcome(s, true); outcome != OutcomeContractFailure || exit != 1 {
		t.Errorf("decideOutcome(mixed, strict) = (%q, %d), want (contract-failure, 1); the contract failure dominates the two flags", outcome, exit)
	}

	// The three finding classes of the E22 adjudication, each projected from
	// its own observation through the seam.
	classes := []struct {
		name            string
		obs             Observation
		wantSummary     runSummary
		wantDefault     Outcome
		wantDefaultExit int
		wantStrict      Outcome
		wantStrictExit  int
	}{
		{
			// SEC-6 seam-error TEXT is recorded, not asserted: the finding
			// rides in Reason and the observation carries a non-gating
			// verdict, so it enters neither counter even under strict.
			name:            "seam error text is recorded content and never gates",
			obs:             Observation{Scenario: "contract-arg-validation", Tier: TierContract, Verdict: VerdictPass, Reason: "recorded, not asserted: the rejection error text omits the offending parameter"},
			wantSummary:     runSummary{Total: 1},
			wantDefault:     OutcomePassed,
			wantDefaultExit: 0,
			wantStrict:      OutcomePassed,
			wantStrictExit:  0,
		},
		{
			// A mutation rebuild finding is its OWN TierRelevance+
			// VerdictFlagged observation, counted in RelevanceFlagged and
			// gated exactly like an expectation miss.
			name:            "mutation rebuild finding is its own flagged observation",
			obs:             Observation{Scenario: "mutate-episode-delete", Tier: TierRelevance, Verdict: VerdictFlagged, Reason: "incomplete-family state with survivors: stale-kept summary", Values: map[string]string{"survivors": "2"}},
			wantSummary:     runSummary{Total: 1, RelevanceFlagged: 1},
			wantDefault:     OutcomePassed,
			wantDefaultExit: 0,
			wantStrict:      OutcomeRelevanceFailure,
			wantStrictExit:  1,
		},
		{
			// A search Call returning an error is itself a contract
			// data-flow failure and gates in both modes; only the finding
			// ABOUT its error text (the class above) stays non-gating.
			name:            "search call failure is a contract data-flow failure",
			obs:             Observation{Scenario: "search-retrieval", Tier: TierContract, Verdict: VerdictFail, Reason: "search Call returned an error"},
			wantSummary:     runSummary{Total: 1, ContractFailed: 1},
			wantDefault:     OutcomeContractFailure,
			wantDefaultExit: 1,
			wantStrict:      OutcomeContractFailure,
			wantStrictExit:  1,
		},
	}
	for _, tt := range classes {
		t.Run(tt.name, func(t *testing.T) {
			r := &run{}
			if err := r.addObservation(tt.obs); err != nil {
				t.Fatalf("addObservation(%q) = %v; the observation must pass the frozen seam validation", tt.obs.Scenario, err)
			}
			s := summarize(r.observations, abortNone)
			if s != tt.wantSummary {
				t.Fatalf("summarize = %+v, want %+v", s, tt.wantSummary)
			}
			outcome, exit := decideOutcome(s, false)
			if outcome != tt.wantDefault || exit != tt.wantDefaultExit {
				t.Errorf("decideOutcome(default) = (%q, %d), want (%q, %d)", outcome, exit, tt.wantDefault, tt.wantDefaultExit)
			}
			outcome, exit = decideOutcome(s, true)
			if outcome != tt.wantStrict || exit != tt.wantStrictExit {
				t.Errorf("decideOutcome(strict) = (%q, %d), want (%q, %d)", outcome, exit, tt.wantStrict, tt.wantStrictExit)
			}
		})
	}
}

func TestPrintResultFailedCount(t *testing.T) {
	// main_test.go's TestPrintResultKeyOrder already pins the byte-exact
	// lines for {Total:6, ContractFailed:1, RelevanceFlagged:2, NotApplicable:2}
	// in both modes; these rows cover the counts it leaves open. The invariant
	// under pin: failed= = ContractFailed + (RelevanceFlagged only when
	// strict), while relevance_flagged= always reports the full count, so a
	// default run never hides a relevance defect.
	tests := []struct {
		name     string
		outcome  Outcome
		summary  runSummary
		strict   bool
		wantLine string
	}{
		{
			name:     "flagged-only default run reports failed=0 with the full flag count",
			outcome:  OutcomePassed,
			summary:  runSummary{Total: 4, RelevanceFlagged: 2},
			strict:   false,
			wantLine: "RESULT outcome=passed failed=0 total=4 contract_failed=0 relevance_flagged=2 not_applicable=0\n",
		},
		{
			name:     "the same flags fold into failed under strict",
			outcome:  OutcomeRelevanceFailure,
			summary:  runSummary{Total: 4, RelevanceFlagged: 2},
			strict:   true,
			wantLine: "RESULT outcome=relevance-failure failed=2 total=4 contract_failed=0 relevance_flagged=2 not_applicable=0\n",
		},
		{
			name:     "contract-only failures count failed identically by default",
			outcome:  OutcomeContractFailure,
			summary:  runSummary{Total: 3, ContractFailed: 2},
			strict:   false,
			wantLine: "RESULT outcome=contract-failure failed=2 total=3 contract_failed=2 relevance_flagged=0 not_applicable=0\n",
		},
		{
			name:     "strict adds nothing when no relevance flag exists",
			outcome:  OutcomeContractFailure,
			summary:  runSummary{Total: 3, ContractFailed: 2},
			strict:   true,
			wantLine: "RESULT outcome=contract-failure failed=2 total=3 contract_failed=2 relevance_flagged=0 not_applicable=0\n",
		},
		{
			name:     "not-applicable-only run stays failed=0 even under strict",
			outcome:  OutcomePassed,
			summary:  runSummary{Total: 2, NotApplicable: 2},
			strict:   true,
			wantLine: "RESULT outcome=passed failed=0 total=2 contract_failed=0 relevance_flagged=0 not_applicable=2\n",
		},
		{
			name:     "breaker label keeps contract_failed for triage",
			outcome:  OutcomeIngestionInsufficient,
			summary:  runSummary{Total: 5, ContractFailed: 1, Abort: abortIngestionInsufficient},
			strict:   false,
			wantLine: "RESULT outcome=ingestion-insufficient failed=1 total=5 contract_failed=1 relevance_flagged=0 not_applicable=0\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var buf bytes.Buffer
			printResult(&buf, tt.outcome, tt.summary, tt.strict)
			if buf.String() != tt.wantLine {
				t.Fatalf("printResult line = %q, want %q", buf.String(), tt.wantLine)
			}
		})
	}
}

func TestExitPolicyMatchesTierClassification(t *testing.T) {
	// Consistency with TASK-012: for every CheckKind, a failed observation
	// projected through the frozen counters gates the exit exactly when
	// AffectsExit(TierOf(kind), strict) says so. verdict_test.go pins the
	// TierOf mapping itself; this is the wiring from classification to the
	// exit decision.
	kinds := []struct {
		kind CheckKind
		name string
	}{
		{CheckEnvelopeContract, "envelope-contract"},
		{CheckNonEmptyPerTool, "non-empty-per-tool"},
		{CheckNonEmptyUnion, "non-empty-union"},
		{CheckQueryDivergenceKind, "query-divergence"},
		{CheckTopRank, "top-rank"},
		{CheckOffTopicEmpty, "off-topic-empty"},
		{CheckCrossLangRescue, "cross-lang-rescue"},
		{CheckRowCluster, "row-cluster"},
		{CheckQueryEmptiness, "query-emptiness"},
	}
	for _, tt := range kinds {
		for _, strict := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/strict=%v", tt.name, strict), func(t *testing.T) {
				tier := TierOf(tt.kind)
				// The frozen pairing rule: a failed contract check is
				// VerdictFail; a failed relevance check is VerdictFlagged,
				// never VerdictFail.
				verdict := VerdictFail
				if tier == TierRelevance {
					verdict = VerdictFlagged
				}
				s := summarize([]Observation{{Scenario: "search-retrieval", Tier: tier, Verdict: verdict}}, abortNone)
				outcome, exit := decideOutcome(s, strict)
				gates := AffectsExit(tier, strict)
				if (exit != 0) != gates {
					t.Fatalf("decideOutcome exit = %d for %s (tier %s, strict %v), but AffectsExit(%s, %v) = %v; the exit policy and the tier classification disagree",
						exit, tt.name, tier, strict, tier, strict, gates)
				}
				wantOutcome := OutcomePassed
				if gates {
					wantOutcome = OutcomeContractFailure
					if tier == TierRelevance {
						wantOutcome = OutcomeRelevanceFailure
					}
				}
				if outcome != wantOutcome {
					t.Fatalf("decideOutcome outcome = %q, want %q for %s (tier %s, strict %v)",
						outcome, wantOutcome, tt.name, tier, strict)
				}
			})
		}
	}
}
