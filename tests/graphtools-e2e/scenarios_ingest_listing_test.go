// Offline regression test for the episode listing scenario. The scenario must
// request an explicit window that covers every submitted episode: the listing
// seam returns the newest episodes first, capped at the requested limit, so a
// window smaller than the submitted count silently hides the oldest episode.
// A REAL GetEpisodesTool is driven through a fake read seam; no database,
// credentials, model, or network is involved.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/pkg/config"
)

// listedEpisode is one stored episode as the fake seam holds it, oldest
// first.
type listedEpisode struct {
	uuid string
	name string
	body string
}

// fakeListingLister satisfies graphtools.EpisodeLister. It mirrors the
// engine's documented listing window: newest first, at most the requested
// limit (or defaultLimit when the request omits the limit).
type fakeListingLister struct {
	oldestFirst  []listedEpisode
	defaultLimit int
	gotLimit     *int
	calls        int
}

func (f *fakeListingLister) ListEpisodes(_ context.Context, _ string, limit *int, _ *memory.EpisodeWindow) (string, error) {
	f.calls++
	f.gotLimit = limit
	window := f.defaultLimit
	if limit != nil {
		window = *limit
	}
	window = min(window, len(f.oldestFirst))
	env := envelope.EpisodeEnvelope{Results: make([]envelope.EpisodeResult, 0, window)}
	for i := len(f.oldestFirst) - 1; i >= len(f.oldestFirst)-window; i-- {
		row := f.oldestFirst[i]
		env.Results = append(env.Results, envelope.EpisodeResult{UUID: row.uuid, Name: row.name, Content: row.body})
	}
	raw, err := json.Marshal(env)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

// newListingRun builds a run state with the requested number of submitted
// episodes and a real get_episodes tool over the fake seam.
func newListingRun(t *testing.T, submitted int) (*run, *fakeListingLister) {
	t.Helper()
	const chatID int64 = 999000000001
	defaultLimit := 10
	if submitted > defaultLimit {
		t.Fatalf("the test fixture assumes %d <= the fake default limit %d", submitted, defaultLimit)
	}

	r := &run{
		opts:        options{ChatSelection: "primary"},
		fixture:     &fixture{RunChats: runChats{Primary: chatID}},
		envelopeLog: &envelopeSink{},
		ingest: &ingestionState{
			episodes: make(map[string]episodeRef, submitted),
			order:    make([]string, 0, submitted),
		},
	}
	lister := &fakeListingLister{defaultLimit: defaultLimit}
	for i := range submitted {
		topic := fmt.Sprintf("topic-%d", i)
		ep := episode{
			Topic: topic,
			Name:  "episode-" + topic,
			Body:  "body of " + topic,
		}
		id := fmt.Sprintf("uuid-%d", i)
		r.fixture.Episodes = append(r.fixture.Episodes, ep)
		r.ingest.order = append(r.ingest.order, id)
		r.ingest.episodes[id] = episodeRef{Topic: topic, Name: ep.Name}
		// Fixture order is submission order; the seam lists the newest last-
		// submitted episode first.
		lister.oldestFirst = append(lister.oldestFirst, listedEpisode{uuid: id, name: ep.Name, body: ep.Body})
	}

	limits := config.GraphMemoryToolLimitsConfig{
		MaxRawArgsBytes:           64 * 1024,
		MaxNameBytes:              256,
		MaxTextBytes:              32 * 1024,
		MaxSourceDescriptionBytes: 2 * 1024,
		MaxQueryBytes:             2 * 1024,
	}
	tool := graphtools.NewGetEpisodesTool(fakeLifecycle{}, lister, limits)
	r.stack = &stack{tools: &toolSet{byName: map[string]graphtools.Tool{tool.Name(): tool}}}
	return r, lister
}

// TestIngestEpisodesListingCoversEverySubmittedEpisode pins that the listing
// window is the submitted episode count for both corpus profiles: the
// original six and the English seven.
func TestIngestEpisodesListingCoversEverySubmittedEpisode(t *testing.T) {
	for _, submitted := range []int{6, 7} {
		t.Run(fmt.Sprintf("%d-submitted-episodes", submitted), func(t *testing.T) {
			r, lister := newListingRun(t, submitted)
			if err := runIngestEpisodesListing(t.Context(), r); err != nil {
				t.Fatalf("the listing scenario failed for %d submitted episodes: %v", submitted, err)
			}
			if lister.calls != 1 {
				t.Fatalf("get_episodes was called %d times, want once", lister.calls)
			}
			if lister.gotLimit == nil {
				t.Fatalf("get_episodes was called without an explicit limit; the listing scenario must pin the window to the submitted count")
			}
			if *lister.gotLimit != submitted {
				t.Fatalf("get_episodes limit = %d, want the %d submitted episodes", *lister.gotLimit, submitted)
			}
			if len(r.observations) != 1 {
				t.Fatalf("the scenario recorded %d observations, want one pass observation", len(r.observations))
			}
			got := r.observations[0]
			if got.Verdict != VerdictPass {
				t.Fatalf("the listing observation verdict = %q, want %q (reason: %s)", got.Verdict, VerdictPass, got.Reason)
			}
			if got.Values["count"] != fmt.Sprintf("%d", submitted) {
				t.Errorf("the listing observation count = %q, want %d", got.Values["count"], submitted)
			}
		})
	}
}
