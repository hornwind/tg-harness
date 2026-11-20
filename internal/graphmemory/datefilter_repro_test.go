package graphmemory

import (
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// The reproduction mirrors the acceptance fixture's unset-date row: one
// NOISE fact whose edge carries no ValidAt.
const (
	reproGroup = "datefilter-repro"
	reproFact  = "quasar beta entry"
)

// savedFactValidAt returns the temporal bound the harness store retained for
// the fact, or nil when the stored edge is undated.
func savedFactValidAt(t *testing.T, env *scriptedEnv, group, fact string) *time.Time {
	t.Helper()
	for _, edge := range env.store.savedEdges() {
		if edge.GroupID == group && edge.Fact == fact {
			return edge.ValidAt
		}
	}
	t.Fatalf("the triplet %q was not saved in group %q", fact, group)
	return nil
}

// storedEdgeValidAt writes one triplet exactly as the failing acceptance case
// does (no ValidAt on the edge), then reads the stored edge back and returns
// its temporal bound. A non-nil result means the "undated" row the acceptance
// case assumes never existed, so the date-filter failure is a fixture
// expectation and not a filter defect.
func storedEdgeValidAt(t *testing.T, env *scriptedEnv, group string) *time.Time {
	t.Helper()
	if _, err := env.g.AddTriplet(t.Context(),
		models.EntityNode{Name: "plain source", GroupID: group},
		models.EntityNode{Name: "plain target", GroupID: group},
		models.EntityEdge{GroupID: group, Name: "NOISE", Fact: reproFact},
		nil); err != nil {
		t.Fatalf("writing the unset-date triplet failed: %v", err)
	}
	return savedFactValidAt(t, env, group, reproFact)
}

// timestampCalls lists the timestamp-stage prompts the scripted model
// received.
func timestampCalls(env *scriptedEnv) []llmCall {
	var calls []llmCall
	for _, call := range env.llm.callList() {
		if call.Schema == "EdgeTimestamps" {
			calls = append(calls, call)
		}
	}
	return calls
}

// TestDirectTripletWithoutValidAtStaysUndated is the decisive reproduction
// for the acceptance date-filter subtests. It writes the fixture's beta fact
// through the production AddTriplet path with no ValidAt and reads the stored
// edge back. The model's timestamp answer is the variable under test, so the
// stage runs once scripted and once unscripted; a third shape with no
// reference time at all shows how the fixture can obtain a genuinely undated
// row from the same production path.
func TestDirectTripletWithoutValidAtStaysUndated(t *testing.T) {
	t.Parallel()

	t.Run("timestamp stage answers a date", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)

		stored := storedEdgeValidAt(t, env, reproGroup)

		if stored == nil {
			t.Fatal("valid_at = nil, want the scripted timestamp answer: the fixture's unset date survives only when the timestamp stage is silent")
		}
		want := time.Date(2026, time.February, 1, 0, 0, 0, 0, time.UTC)
		if !stored.Equal(want) {
			t.Fatalf("valid_at = %s, want the model's answer %s", stored.UTC(), want)
		}
		calls := timestampCalls(env)
		if len(calls) != 1 {
			t.Fatalf("timestamp-stage calls = %d, want 1: the direct triplet path asks the model for the missing date", len(calls))
		}
		if !strings.Contains(calls[0].User, reproFact) {
			t.Fatalf("the timestamp prompt never names the fact %q", reproFact)
		}
		if !strings.Contains(calls[0].User, "2026-03-01T12:00:00+00:00") {
			t.Fatal("the timestamp prompt carries no reference time from the synthetic episode, so the path could not date the row from the clock")
		}
	})

	t.Run("timestamp stage unscripted", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		delete(env.llm.responses, "EdgeTimestamps")

		stored := storedEdgeValidAt(t, env, reproGroup)

		if stored != nil {
			t.Fatalf("valid_at = %s, want nil: a failed timestamp call leaves the edge undated", stored.UTC())
		}
		if calls := timestampCalls(env); len(calls) != 1 {
			t.Fatalf("timestamp-stage calls = %d, want 1: the path must attempt the stage before skipping the date", len(calls))
		}
	})

	t.Run("caller episode without a reference time", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		episodeUUID, err := env.uuids.NewUUID()
		if err != nil {
			t.Fatalf("drawing the reference episode UUID failed: %v", err)
		}

		if _, err := env.g.AddTriplet(t.Context(),
			models.EntityNode{Name: "plain source", GroupID: reproGroup},
			models.EntityNode{Name: "plain target", GroupID: reproGroup},
			models.EntityEdge{GroupID: reproGroup, Name: "NOISE", Fact: reproFact},
			&models.EpisodicNode{UUID: episodeUUID, GroupID: reproGroup}); err != nil {
			t.Fatalf("writing the triplet with a reference-less episode failed: %v", err)
		}

		if stored := savedFactValidAt(t, env, reproGroup, reproFact); stored != nil {
			t.Fatalf("valid_at = %s, want nil: without a reference time the timestamp stage cannot date the row", stored.UTC())
		}
		if calls := timestampCalls(env); len(calls) != 0 {
			t.Fatalf("timestamp-stage calls = %d, want 0: with no reference time the stage is skipped", len(calls))
		}
	})
}
