package graphmemory

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Ingestion keeps the caller's reference-time offset verbatim in episode
// ValidAt and the derived edge reference times; only creation stamps are
// forced UTC.
var (
	refPlus3    = time.FixedZone("fixture-plus-3", 3*60*60)
	refMinus530 = time.FixedZone("fixture-minus-530", -(5*60+30)*60)
)

const (
	offsetPlus3  = 3 * 60 * 60
	offsetMinus5 = -(5*60 + 30) * 60
)

func TestAddEpisodeReferenceTimeOffsetPreserved(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	req := env.request()
	reference := time.Date(2026, 2, 1, 11, 30, 0, 123456000, refPlus3)
	req.ReferenceTime = &reference
	res, err := env.g.AddEpisode(t.Context(), req)
	requireNoError(t, err)

	if _, offset := res.Episode.ValidAt.Zone(); offset != offsetPlus3 {
		t.Fatalf("episode ValidAt = %s (offset %d), want the caller's +03:00 kept verbatim", res.Episode.ValidAt, offset)
	}
	if _, offset := res.Episode.CreatedAt.Zone(); offset != 0 {
		t.Fatalf("episode CreatedAt = %s (offset %d), want UTC", res.Episode.CreatedAt, offset)
	}
	if want := time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC); !res.Episode.CreatedAt.Equal(want) {
		t.Fatalf("episode CreatedAt = %s, want the fixed clock instant %s", res.Episode.CreatedAt, want)
	}
	stored, ok := env.store.getEpisode(res.Episode.UUID)
	if !ok {
		t.Fatal("episode was not stored")
	}
	if _, offset := stored.ValidAt.Zone(); offset != offsetPlus3 {
		t.Fatalf("stored episode ValidAt = %s (offset %d), want +03:00", stored.ValidAt, offset)
	}
	if len(res.Edges) == 0 {
		t.Fatal("corpus produced no edges to observe the derived reference time")
	}
	for _, edge := range res.Edges {
		if edge.ReferenceTime == nil {
			t.Fatalf("edge %s carries no reference time", edge.UUID)
		}
		if _, offset := edge.ReferenceTime.Zone(); offset != offsetPlus3 {
			t.Fatalf("edge %s reference time = %s (offset %d), want the episode's +03:00", edge.UUID, *edge.ReferenceTime, offset)
		}
	}

	// The single path hands the raw request reference to the prior-episode
	// window; the offset must survive there too.
	calls := env.queries.priorCallLog()
	if len(calls) != 1 {
		t.Fatalf("prior-episode queries = %d, want 1", len(calls))
	}
	if _, offset := calls[0].Reference.Zone(); offset != offsetPlus3 {
		t.Fatalf("prior-episode reference = %s (offset %d), want +03:00", calls[0].Reference, offset)
	}
}

func TestBulkAddEpisodesReferenceTimeOffsetPreserved(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	first := time.Date(2026, 1, 15, 10, 0, 0, 0, refPlus3)
	second := time.Date(2026, 1, 16, 10, 0, 0, 0, refMinus530)
	inputs := []BulkEpisodeInput{
		{Name: "episode-0", Content: "first content", Source: models.SourceMessage, SourceDescription: "fixture conversation", ReferenceTime: &first},
		{Name: "episode-1", Content: "second content", Source: models.SourceMessage, SourceDescription: "fixture conversation", ReferenceTime: &second},
	}
	res, err := env.g.BulkAddEpisodes(t.Context(), nil, inputs)
	requireNoError(t, err)

	wantOffsets := []int{offsetPlus3, offsetMinus5}
	fixedNow := time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)
	if len(res.Episodes) != 2 {
		t.Fatalf("episodes = %d, want 2", len(res.Episodes))
	}
	for i, want := range wantOffsets {
		if _, offset := res.Episodes[i].ValidAt.Zone(); offset != want {
			t.Fatalf("episode %d ValidAt = %s (offset %d), want the caller's offset kept verbatim", i, res.Episodes[i].ValidAt, offset)
		}
		if _, offset := res.Episodes[i].CreatedAt.Zone(); offset != 0 {
			t.Fatalf("episode %d CreatedAt = %s (offset %d), want UTC", i, res.Episodes[i].CreatedAt, offset)
		}
		if !res.Episodes[i].CreatedAt.Equal(fixedNow) {
			t.Fatalf("episode %d CreatedAt = %s, want the fixed clock instant %s", i, res.Episodes[i].CreatedAt, fixedNow)
		}
	}

	// Per-episode prior windows fan out concurrently, so assert the offset
	// multiset rather than arrival order.
	calls := env.queries.priorCallLog()
	if len(calls) != 2 {
		t.Fatalf("prior-episode queries = %d, want 2", len(calls))
	}
	seen := map[int]int{}
	for _, call := range calls {
		_, offset := call.Reference.Zone()
		seen[offset]++
	}
	for _, want := range wantOffsets {
		if seen[want] != 1 {
			t.Fatalf("prior-episode reference offsets = %v, want each of %v exactly once", seen, wantOffsets)
		}
	}

	// Derived edge reference times carry their episode's offset.
	if len(res.Edges) == 0 {
		t.Fatal("corpus produced no edges to observe the derived reference time")
	}
	for _, edge := range res.Edges {
		if edge.ReferenceTime == nil {
			t.Fatalf("edge %s carries no reference time", edge.UUID)
		}
		_, offset := edge.ReferenceTime.Zone()
		if offset != offsetPlus3 && offset != offsetMinus5 {
			t.Fatalf("edge %s reference time = %s (offset %d), want one of the episode offsets", edge.UUID, *edge.ReferenceTime, offset)
		}
	}
}
