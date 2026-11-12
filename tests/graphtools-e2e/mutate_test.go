package main

// TASK-016: offline unit tests for the two pure decisions the mutation
// scenarios gate live runs on — the summary-refresh expectation derivation and
// the get_episodes limit window. Both are exactly the kind of logic that can
// silently turn a live run vacuously green if it drifts, so they are pinned
// here without a container, credentials, or a model.

import (
	"fmt"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory"
)

// TestPriorSummaryEmpty pins the exact emptiness test the survivor measurement
// and the anchor reads use. Production treats any non-empty stored summary —
// including a whitespace-only one — as the prior summary a survivor keeps, so a
// whitespace-only survivor is a kept-prior survivor and drives stale-kept.
// Trimming here would classify it as empty and demand the complete branch, and
// the correct live removal would then read as a contract failure.
func TestPriorSummaryEmpty(t *testing.T) {
	tests := []struct {
		name      string
		summary   string
		wantEmpty bool
	}{
		{name: "no summary at all is empty", summary: "", wantEmpty: true},
		{name: "a whitespace-only summary is not empty", summary: "   \n\t ", wantEmpty: false},
		{name: "a text summary is not empty", summary: "a stored summary", wantEmpty: false},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := priorSummaryEmpty(test.summary); got != test.wantEmpty {
				t.Errorf("priorSummaryEmpty(%q) = %t, want %t; the comparison must match production's strict non-empty test, never a trimmed one", test.summary, got, test.wantEmpty)
			}
		})
	}
}

// TestObserveDeletionWarnings pins the warning-entry branch split: the code is
// asserted only when an entry survived the byte budget, a complete refresh has
// nothing to assert, and a mismatched code is a contract failure. The
// observations are inspected on a bare run because the recorder is the only
// dependency.
func TestObserveDeletionWarnings(t *testing.T) {
	tests := []struct {
		name        string
		env         envelope.EpisodeDeletionEnvelope
		wantErr     bool
		wantVerdict Verdict
		wantCode    string
	}{
		{
			name:        "complete emits no warning entry",
			env:         envelope.EpisodeDeletionEnvelope{SummaryRefresh: string(graphmemory.SummaryRefreshComplete)},
			wantVerdict: VerdictNotApplicable,
		},
		{
			name: "stale-kept carries its derived code",
			env: envelope.EpisodeDeletionEnvelope{
				SummaryRefresh: string(graphmemory.SummaryRefreshStaleKept),
				Warnings:       []envelope.Warning{{Code: "summary-refresh-stale-kept"}},
			},
			wantVerdict: VerdictPass,
			wantCode:    "summary-refresh-stale-kept",
		},
		{
			name: "a clipped warning array is not asserted",
			env: envelope.EpisodeDeletionEnvelope{
				SummaryRefresh: string(graphmemory.SummaryRefreshStaleKept),
				Truncated:      true,
			},
			wantVerdict: VerdictNotApplicable,
		},
		{
			name: "a mismatched code is a contract failure",
			env: envelope.EpisodeDeletionEnvelope{
				SummaryRefresh: string(graphmemory.SummaryRefreshStaleKept),
				Warnings:       []envelope.Warning{{Code: "summary-refresh-complete"}},
			},
			wantErr: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			r := &run{}
			err := observeDeletionWarnings(r, "mutate-episode-delete", "kept", test.env)
			if test.wantErr {
				if err == nil {
					t.Fatalf("observeDeletionWarnings returned nil, want a contract failure")
				}
				if len(r.observations) != 0 {
					t.Fatalf("a failed warning assertion recorded %d observation(s), want none", len(r.observations))
				}
				return
			}
			if err != nil {
				t.Fatalf("observeDeletionWarnings returned %v, want nil", err)
			}
			if len(r.observations) != 1 {
				t.Fatalf("recorded %d observation(s), want exactly one", len(r.observations))
			}
			got := r.observations[0]
			if got.Tier != TierContract {
				t.Errorf("Tier = %q, want %q", got.Tier, TierContract)
			}
			if got.Verdict != test.wantVerdict {
				t.Errorf("Verdict = %q, want %q", got.Verdict, test.wantVerdict)
			}
			if test.wantCode != "" && got.Values["warning_code"] != test.wantCode {
				t.Errorf("Values[warning_code] = %q, want %q", got.Values["warning_code"], test.wantCode)
			}
		})
	}
}

// refusalProbeNode is a canonical UUID standing in for the node under test.
const refusalProbeNode = "123e4567-e89b-12d3-a456-426614174001"

// supportCauses are the two production support-refusal causes, verbatim.
const (
	factSupportedCause     = "at least one RELATES_TO fact relationship still touches it; delete those facts first and retry"
	episodeAttributedCause = "at least one stored episode still mentions it; delete the episodes that mention it first and retry, because a node is removed together with its last mentioning episode"
)

// nodeRemovalRefusal renders the production-shaped tool error: the tool's own
// wrapper, the node UUID, the engine's cause text, and the taxonomy's recovery
// line.
func nodeRemovalRefusal(nodeUUID, cause string) error {
	return fmt.Errorf(
		"delete_entity_node refused or failed without deleting node %s; the node was not removed. Cause: the entity node %s cannot be deleted because %s. The operation is invalid: fix the reported condition and retry",
		nodeUUID, nodeUUID, cause)
}

// TestAssertRefusalCause pins the refusal assertion both node-deletion blocks
// run. The blocks capture the tool error once and pass it here unchanged; an
// earlier shape re-bound the error inside an else-if chain, so the cause check
// evaluated a nil error and panicked on the first live refusal. This test
// drives the cause branch with a real error and the nil case, and fails on any
// panic.
func TestAssertRefusalCause(t *testing.T) {
	tests := []struct {
		name         string
		refusal      error
		recovery     string
		causeLabel   string
		causeToken   string
		wantErr      bool
		wantErrToken string
	}{
		{
			name:       "fact-supported refusal passes",
			refusal:    nodeRemovalRefusal(refusalProbeNode, factSupportedCause),
			recovery:   "delete those facts first and retry",
			causeLabel: "RELATES_TO support",
			causeToken: "RELATES_TO fact relationship",
			wantErr:    false,
		},
		{
			name:       "episode-attributed refusal passes",
			refusal:    nodeRemovalRefusal(refusalProbeNode, episodeAttributedCause),
			recovery:   "delete the episodes that mention it first and retry",
			causeLabel: "episode-mention",
			causeToken: "stored episode still mentions it",
			wantErr:    false,
		},
		{
			name:         "a refusal without the expected cause token fails without panicking",
			refusal:      nodeRemovalRefusal(refusalProbeNode, "of a different support condition; delete those facts first and retry"),
			recovery:     "delete those facts first and retry",
			causeLabel:   "RELATES_TO support",
			causeToken:   "RELATES_TO fact relationship",
			wantErr:      true,
			wantErrToken: "does not name the RELATES_TO support cause",
		},
		{
			name:         "a nil refusal fails without panicking",
			refusal:      nil,
			recovery:     "delete the episodes that mention it first and retry",
			causeLabel:   "episode-mention",
			causeToken:   "stored episode still mentions it",
			wantErr:      true,
			wantErrToken: "was expected to reject the call",
		},
		{
			name:         "a refusal naming another node fails",
			refusal:      nodeRemovalRefusal("123e4567-e89b-12d3-a456-426614174999", factSupportedCause),
			recovery:     "delete those facts first and retry",
			causeLabel:   "RELATES_TO support",
			causeToken:   "RELATES_TO fact relationship",
			wantErr:      true,
			wantErrToken: "missing its parameter or resource",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			defer func() {
				if recovered := recover(); recovered != nil {
					t.Fatalf("assertRefusalCause panicked: %v", recovered)
				}
			}()
			err := assertRefusalCause(test.refusal, refusalProbeNode, test.recovery, test.causeLabel, test.causeToken)
			if test.wantErr && err == nil {
				t.Fatalf("assertRefusalCause returned nil, want a rejection")
			}
			if !test.wantErr && err != nil {
				t.Fatalf("assertRefusalCause returned %v, want nil", err)
			}
			if test.wantErr && !strings.Contains(err.Error(), test.wantErrToken) {
				t.Fatalf("assertRefusalCause error %q does not contain %q", err.Error(), test.wantErrToken)
			}
		})
	}
}

func TestExpectedRefreshState(t *testing.T) {
	tests := []struct {
		name        string
		survivors   []survivorFacts
		wantState   string
		wantFinding bool
		wantFamily  string
	}{
		{
			name:        "no survivors is complete",
			survivors:   nil,
			wantState:   string(graphmemory.SummaryRefreshComplete),
			wantFinding: false,
			wantFamily:  string(graphmemory.SummaryRefreshIncompleteOrUnknown),
		},
		{
			name:        "one kept-prior survivor is stale-kept",
			survivors:   []survivorFacts{{RemainingMentioners: 0, PriorSummaryEmpty: false}},
			wantState:   string(graphmemory.SummaryRefreshStaleKept),
			wantFinding: false,
			wantFamily:  string(graphmemory.SummaryRefreshStaleAndIncomplete),
		},
		{
			name:        "one empty-prior survivor without mentioners is complete",
			survivors:   []survivorFacts{{RemainingMentioners: 0, PriorSummaryEmpty: true}},
			wantState:   string(graphmemory.SummaryRefreshComplete),
			wantFinding: false,
			wantFamily:  string(graphmemory.SummaryRefreshIncompleteOrUnknown),
		},
		{
			name: "kept-prior plus a rebuild leg is stale-kept and a finding",
			survivors: []survivorFacts{
				{RemainingMentioners: 0, PriorSummaryEmpty: false},
				{RemainingMentioners: 2, PriorSummaryEmpty: true},
			},
			wantState:   string(graphmemory.SummaryRefreshStaleKept),
			wantFinding: true,
			wantFamily:  string(graphmemory.SummaryRefreshStaleAndIncomplete),
		},
		{
			name:        "a rebuild leg without a kept prior is complete and a finding",
			survivors:   []survivorFacts{{RemainingMentioners: 1, PriorSummaryEmpty: false}},
			wantState:   string(graphmemory.SummaryRefreshComplete),
			wantFinding: true,
			wantFamily:  string(graphmemory.SummaryRefreshIncompleteOrUnknown),
		},
		{
			name: "two kept-prior survivors are stale-kept",
			survivors: []survivorFacts{
				{RemainingMentioners: 0, PriorSummaryEmpty: false},
				{RemainingMentioners: 0, PriorSummaryEmpty: false},
			},
			wantState:   string(graphmemory.SummaryRefreshStaleKept),
			wantFinding: false,
			wantFamily:  string(graphmemory.SummaryRefreshStaleAndIncomplete),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := expectedRefreshState(test.survivors)
			if got.Assertable != test.wantState {
				t.Errorf("Assertable = %q, want %q", got.Assertable, test.wantState)
			}
			if got.IncompleteIsFinding != test.wantFinding {
				t.Errorf("IncompleteIsFinding = %t, want %t", got.IncompleteIsFinding, test.wantFinding)
			}
			if family := got.incompleteFamilyState(); family != test.wantFamily {
				t.Errorf("incompleteFamilyState() = %q, want %q", family, test.wantFamily)
			}
			if test.wantFinding && test.wantFamily == got.Assertable {
				t.Errorf("the incomplete-family state %q is also the assertable state; the two branches could not be distinguished", test.wantFamily)
			}
		})
	}
}

func TestExpectedOutcomeForRefresh(t *testing.T) {
	tests := []struct {
		state string
		want  string
	}{
		{state: string(graphmemory.SummaryRefreshComplete), want: string(graphmemory.OutcomeCompleted)},
		{state: string(graphmemory.SummaryRefreshStaleKept), want: string(graphmemory.OutcomeCompletedWithWarning)},
		{state: string(graphmemory.SummaryRefreshStaleAndIncomplete), want: string(graphmemory.OutcomeCompletedWithWarning)},
		{state: string(graphmemory.SummaryRefreshIncompleteOrUnknown), want: string(graphmemory.OutcomeCompletedWithWarning)},
	}
	for _, test := range tests {
		if got := expectedOutcomeForRefresh(test.state); got != test.want {
			t.Errorf("expectedOutcomeForRefresh(%q) = %q, want %q", test.state, got, test.want)
		}
	}
}

func TestExpectedEpisodeWindow(t *testing.T) {
	tests := []struct {
		name          string
		present       int
		defaultLimit  int
		maxLimit      int
		requested     int
		wantCount     int
		wantTruncated bool
	}{
		{
			name:          "omitted limit uses the configured default",
			present:       4,
			defaultLimit:  10,
			maxLimit:      50,
			requested:     episodeLimitOmitted,
			wantCount:     4,
			wantTruncated: false,
		},
		{
			name:          "explicit one is honored below the cap",
			present:       4,
			defaultLimit:  10,
			maxLimit:      50,
			requested:     1,
			wantCount:     1,
			wantTruncated: false,
		},
		{
			name:          "a request at the cap is not truncated",
			present:       4,
			defaultLimit:  10,
			maxLimit:      50,
			requested:     50,
			wantCount:     4,
			wantTruncated: false,
		},
		{
			name:          "a request above the cap clamps and reports truncation",
			present:       4,
			defaultLimit:  10,
			maxLimit:      50,
			requested:     51,
			wantCount:     4,
			wantTruncated: true,
		},
		{
			name:          "the clamp bounds the count when the group is larger than the cap",
			present:       60,
			defaultLimit:  10,
			maxLimit:      50,
			requested:     51,
			wantCount:     50,
			wantTruncated: true,
		},
		{
			name:          "an empty group yields zero rows without truncation",
			present:       0,
			defaultLimit:  10,
			maxLimit:      50,
			requested:     episodeLimitOmitted,
			wantCount:     0,
			wantTruncated: false,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			count, truncated := expectedEpisodeWindow(test.present, test.defaultLimit, test.maxLimit, test.requested)
			if count != test.wantCount {
				t.Errorf("count = %d, want %d", count, test.wantCount)
			}
			if truncated != test.wantTruncated {
				t.Errorf("truncated = %t, want %t (the flag is the clamp observable, the count alone cannot prove it)", truncated, test.wantTruncated)
			}
		})
	}
}
