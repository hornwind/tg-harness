package graphmemory

import (
	"slices"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func TestDedupeExtractedEdgeTemporalIdentity(t *testing.T) {
	t.Parallel()
	january := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	february := january.AddDate(0, 1, 0)
	march := january.AddDate(0, 2, 0)
	withinFirstTenure := january.AddDate(0, 0, 10)
	const originalFact = "Marta is foreman of Peregrine"
	for _, tc := range []struct {
		name         string
		fact         string
		storedEnd    *time.Time
		incomingTime *time.Time
		incomingEnd  *time.Time
		verdict      string
		wantUUID     string
		wantEnd      *time.Time
	}{
		{
			name: "exact_fact_return_starts_distinct_tenure", fact: originalFact,
			storedEnd: &february, incomingTime: &march,
			verdict:  `{"duplicate_facts":[0],"contradicted_facts":[]}`,
			wantUUID: "edge-new",
		},
		{
			name: "llm_duplicate_cannot_reuse_disjoint_tenure", fact: "Marta serves as Peregrine's foreman",
			storedEnd: &february, incomingTime: &march,
			verdict:  `{"duplicate_facts":[0],"contradicted_facts":[]}`,
			wantUUID: "edge-new",
		},
		{
			name: "historical_replay_keeps_closed_tenure", fact: originalFact,
			storedEnd: &february, incomingTime: &withinFirstTenure,
			verdict:  `{"duplicate_facts":[],"contradicted_facts":[]}`,
			wantUUID: "edge-old", wantEnd: &february,
		},
		{
			name: "confirmation_keeps_active_tenure", fact: originalFact,
			incomingTime: &march,
			verdict:      `{"duplicate_facts":[],"contradicted_facts":[]}`,
			wantUUID:     "edge-old",
		},
		{
			name: "exact_fact_preserves_explicit_incoming_end", fact: originalFact,
			incomingTime: &january, incomingEnd: &february,
			verdict: `{"duplicate_facts":[0],"contradicted_facts":[]}`,
			wantEnd: &february,
		},
		{
			name: "llm_duplicate_preserves_explicit_incoming_end", fact: "Marta serves as Peregrine's foreman",
			incomingTime: &january, incomingEnd: &february,
			verdict: `{"duplicate_facts":[0],"contradicted_facts":[]}`,
			wantEnd: &february,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newScriptedEnv(t)
			env.llm.responses["EdgeDuplicate"] = tc.verdict
			old := models.EntityEdge{
				UUID: "edge-old", GroupID: testGroupID,
				SourceNodeUUID: "marta", TargetNodeUUID: "peregrine",
				Name: "IS_FOREMAN_OF", Fact: originalFact,
				Episodes: []string{"episode-old"}, ValidAt: &january, InvalidAt: tc.storedEnd,
			}
			incoming := models.EntityEdge{
				UUID: "edge-new", GroupID: testGroupID,
				SourceNodeUUID: "marta", TargetNodeUUID: "peregrine",
				Name: "IS_FOREMAN_OF", Fact: tc.fact,
				Episodes: []string{"episode-new"}, ValidAt: tc.incomingTime, InvalidAt: tc.incomingEnd,
			}
			outcome, err := env.g.dedupeExtractedEdge(t.Context(),
				models.EpisodicNode{UUID: "episode-new", GroupID: testGroupID, ValidAt: march},
				incoming, []models.EntityEdge{old}, nil)
			requireNoError(t, err)
			got := outcome.resolved
			if tc.wantUUID != "" && got.UUID != tc.wantUUID {
				t.Fatalf("resolved uuid = %q, want %q", got.UUID, tc.wantUUID)
			}
			if tc.wantEnd == nil {
				if got.InvalidAt != nil {
					t.Fatalf("resolved invalid_at = %v, want an open interval", got.InvalidAt)
				}
			} else if got.InvalidAt == nil || !got.InvalidAt.Equal(*tc.wantEnd) {
				t.Fatalf("resolved invalid_at = %v, want %v", got.InvalidAt, tc.wantEnd)
			}
			if !slices.Contains(got.Episodes, "episode-new") {
				t.Fatalf("resolved provenance = %v, want episode-new", got.Episodes)
			}
			if old.InvalidAt != tc.storedEnd || len(old.Episodes) != 1 {
				t.Fatalf("historical input was mutated: %+v", old)
			}
		})
	}
}

func TestDedupeExtractedEdgeReturningHolderCanCloseSuccessor(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	january := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	february := january.AddDate(0, 1, 0)
	march := january.AddDate(0, 2, 0)
	old := models.EntityEdge{
		UUID: "marta-first", GroupID: testGroupID,
		SourceNodeUUID: "marta", TargetNodeUUID: "peregrine",
		Name: "IS_FOREMAN_OF", Fact: "Marta is foreman of Peregrine",
		ValidAt: &january, InvalidAt: &february,
	}
	successor := models.EntityEdge{
		UUID: "dmitri", GroupID: testGroupID,
		SourceNodeUUID: "dmitri", TargetNodeUUID: "peregrine",
		Name: "IS_FOREMAN_OF", Fact: "Dmitri is foreman of Peregrine",
		ValidAt: &february,
	}
	incoming := old
	incoming.UUID = "marta-return"
	incoming.ValidAt = &march
	incoming.InvalidAt = nil
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[1]}`
	outcome, err := env.g.dedupeExtractedEdge(t.Context(),
		models.EpisodicNode{UUID: "episode-return", GroupID: testGroupID, ValidAt: march},
		incoming, []models.EntityEdge{old}, []models.EntityEdge{successor})
	requireNoError(t, err)
	if outcome.resolved.UUID != "marta-return" {
		t.Fatalf("return resolved to %q, want a distinct marta-return interval", outcome.resolved.UUID)
	}
	if outcome.earlyReturn {
		t.Fatal("returning holder bypassed contradiction processing")
	}
	resolved, invalidated := applyTemporalInvalidation(outcome.resolved, outcome.candidates, fixedNow)
	if resolved.InvalidAt != nil {
		t.Fatalf("return interval invalid_at = %v, want open", resolved.InvalidAt)
	}
	if len(invalidated) != 1 {
		t.Fatalf("invalidated = %v, want the successor closed", invalidated)
	}
	requireInvalidated(t, invalidated[0], "successor", "dmitri", march)
	if old.InvalidAt == nil || !old.InvalidAt.Equal(february) {
		t.Fatal("first tenure's historical end was changed")
	}
}
