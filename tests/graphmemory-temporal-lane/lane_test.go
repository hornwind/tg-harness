package temporallane

import (
	"context"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestTemporalLane is the lane's pinned runner: one subtest per configured
// provider. A provider without an endpoint is skipped by name, and the run
// report states that zero providers were exercised when none was reached, so
// an empty environment can never read as a pass over the filter shapes.
func TestTemporalLane(t *testing.T) {
	targets, err := selectedProviders()
	if err != nil {
		t.Fatalf("resolving the provider selection failed: %v", err)
	}
	source := newCorpus()
	runReport := &report{
		groupID:      "one isolated group per provider",
		gateRequired: laneGateRequired(),
		recipePin:    recipePin(len(source.fixtures)),
		fixtures:     source.names(),
	}
	for _, target := range targets {
		t.Run(target.name, func(t *testing.T) {
			endpoint := strings.TrimSpace(os.Getenv(target.endpointVar))
			if endpoint == "" {
				if laneGateRequired() {
					t.Fatalf("GRAPHMEMORY_TEMPORAL_LANE=1 requires an endpoint for provider %s in %s: without it the run would exercise no provider and still pass",
						target.name, target.endpointVar)
				}
				runReport.skip(target.name, fmt.Sprintf("%s is empty", target.endpointVar))
				t.Skipf("provider %s did not run: %s is empty, so no endpoint is configured for it",
					target.name, target.endpointVar)
			}
			runProvider(t, target, endpoint, source, runReport)
		})
	}
	if runReport.exercisedCount() == 0 {
		t.Logf("LANE RESULT: zero providers exercised; no filter shape was verified in this run")
	}
	rendered := runReport.render()
	t.Log(rendered)
	path, err := runReport.write(reportDir(t.TempDir()))
	if err != nil {
		t.Errorf("writing the run report failed: %v", err)
		return
	}
	t.Logf("run report written to %s", path)
}

// shape is one filter shape: a name for the report and the predicate inputs
// it submits.
type shape struct {
	name   string
	bounds bounds
}

// seededFact is one fixture's seeding outcome: the episode it created and the
// facts the engine reported back for it.
type seededFact struct {
	fixture     corpusFixture
	episodeUUID string
	edges       []models.EntityEdge
}

// runProvider seeds the corpus through one provider's real ingestion
// pipeline, reads the stored facts back, and compares every shape's admitted
// set with the reference predicate.
func runProvider(t *testing.T, target providerTarget, endpoint string, source *corpus, runReport *report) {
	t.Helper()
	ctx := t.Context()
	groupID := fmt.Sprintf("temporallane%d", time.Now().UnixNano())

	storage, err := openStorage(target.name, endpoint)
	if err != nil {
		t.Fatalf("opening %s storage failed: %v", target.name, err)
	}
	script := newScriptedLLM(source)
	engine, err := graphmemory.New(storage, script, deterministicEmbedder{}, deterministicCrossEncoder{}, graphmemory.Config{
		GroupID:                groupID,
		StoreRawEpisodeContent: true,
		Clock:                  newSequenceClock(laneClockEpoch),
	})
	if err != nil {
		_ = storage.Close()
		t.Fatalf("constructing the engine over %s storage failed: %v", target.name, err)
	}
	t.Cleanup(func() {
		// The lane owns exactly one isolated group, so removing it cannot
		// touch another run's data; the context outlives this test.
		cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), queryTimeout)
		defer cancel()
		if err := storage.DeleteGroup(cleanupCtx, groupID); err != nil {
			t.Logf("deleting lane group %q from %s failed: %v", groupID, target.name, err)
		}
		if err := storage.Close(); err != nil {
			t.Logf("closing %s storage failed: %v", target.name, err)
		}
	})

	providerReport := runReport.exercised(target.name, endpoint, groupID)
	recipe := pinnedRecipe(len(source.fixtures))

	seeds, err := seedCorpus(ctx, engine, source)
	if err != nil {
		t.Fatalf("seeding the corpus through the %s engine failed: %v", target.name, err)
	}
	assertWriteExpectations(t, seeds)

	captured := captureFacts(seeds)
	intervals, err := readIntervals(ctx, engine, groupID, captured, recipe)
	if err != nil {
		t.Fatalf("reading the stored facts back from %s failed: %v", target.name, err)
	}
	providerReport.edgeCount = len(intervals)
	providerReport.generates = script.callCounts()

	for _, candidate := range laneShapes(intervals) {
		actual, err := runShape(ctx, engine, groupID, recipe, candidate)
		if err != nil {
			t.Fatalf("shape %q on provider %s failed: %v", candidate.name, target.name, err)
		}
		expected := candidate.bounds.admittedSet(intervals)
		if len(expected) == 0 {
			t.Errorf("shape %q on provider %s expects no fact at all: an empty-set comparison cannot fail, so the corpus must carry a fact this shape admits",
				candidate.name, target.name)
		}
		equal := maps.Equal(expected, actual)
		providerReport.record(candidate.name, len(expected), len(actual), equal)
		if !equal {
			t.Errorf("shape %q on provider %s admitted the wrong fact set:\n  expected (%d): %v\n  actual   (%d): %v",
				candidate.name, target.name,
				len(expected), sortedKeys(expected),
				len(actual), sortedKeys(actual))
		}
	}
	assertOffsetEquivalence(t, ctx, engine, groupID, recipe)
}

// pinnedRecipe builds the permissive recipe every shape runs under: a clone
// of the builtin hybrid fusion with every score floor at zero and a limit
// above the corpus, so no floor and no final cut can drop a candidate and
// the admitted set is decided by the filter alone. The reranker stays the
// fusion pass on purpose: the edge executor implements no no-rerank branch, so
// a recipe naming no reranker answers every query with an empty set instead of
// an unfused one.
func pinnedRecipe(corpusSize int) *search.Recipe {
	recipe := search.EdgeHybridRRF.Clone()
	recipe.Name = "temporal-lane-permissive"
	recipe.MinScore = 0
	recipe.BM25MinScore = 0
	recipe.RerankerMinScore = 0
	recipe.Reranker = search.RerankerRRF
	recipe.Limit = 2 * corpusSize
	return recipe
}

// recipePin describes the pinned recipe for the run report, including why the
// reranker stays on: the edge executor implements no no-rerank branch, so a
// recipe naming no reranker answers every query with an empty set, while this
// fusion pass with a zero minimum keeps every candidate.
func recipePin(fixtureCount int) string {
	return fmt.Sprintf(
		"edge-hybrid-search-rrf clone, methods bm25+cosine_similarity, reranker rrf, limit %d (above the %d-fact corpus, one fact per fixture), min_score 0, bm25_min_score 0, reranker_min_score 0; the reranker stays on because the edge executor implements no no-rerank branch, so a recipe naming no reranker returns an empty set for every query, whereas fusion with a zero minimum drops no candidate",
		2*fixtureCount, fixtureCount)
}

// seedCorpus adds one episode per fixture and keeps every fact the engine
// reported for it. Facts are seeded one episode at a time so each call's
// outcome belongs to exactly one fixture.
func seedCorpus(ctx context.Context, engine *graphmemory.GraphMemory, source *corpus) ([]seededFact, error) {
	out := make([]seededFact, 0, len(source.fixtures))
	for _, fixture := range source.fixtures {
		result, err := engine.AddEpisode(ctx, graphmemory.AddEpisodeRequest{
			Name:          fmt.Sprintf("lane-episode-%s", fixture.name),
			Content:       fmt.Sprintf("deterministic lane fixture %s records one dated fact", fixture.marker),
			Source:        models.SourceText,
			ReferenceTime: new(fixture.referenceTime),
		})
		if err != nil {
			return nil, fmt.Errorf("fixture %q: %w", fixture.name, err)
		}
		out = append(out, seededFact{
			fixture:     fixture,
			episodeUUID: result.Episode.UUID,
			edges:       result.Edges,
		})
	}
	return out, nil
}

// captureFacts collects every fact the seeding calls reported, with the
// latest report winning: a fact that is invalidated or reused by a later
// episode is captured in its final written state.
func captureFacts(seeds []seededFact) map[string]models.EntityEdge {
	captured := make(map[string]models.EntityEdge)
	for _, seed := range seeds {
		for _, edge := range seed.edges {
			captured[edge.UUID] = edge
		}
	}
	return captured
}

// fixtureFactCounts renders how many facts each fixture reported, which makes
// a missing or reused fact identifiable from the failure message alone.
func fixtureFactCounts(seeds []seededFact) string {
	parts := make([]string, len(seeds))
	for i, seed := range seeds {
		parts[i] = fmt.Sprintf("%s=%d", seed.fixture.name, len(seed.edges))
	}
	return strings.Join(parts, ", ")
}

// seedByName resolves one fixture's seeding outcome.
func seedByName(t *testing.T, seeds []seededFact, name string) seededFact {
	t.Helper()
	for _, seed := range seeds {
		if seed.fixture.name == name {
			return seed
		}
	}
	t.Fatalf("the seeding outcome for fixture %q is missing: the corpus and the seeding loop disagree", name)
	return seededFact{}
}

// assertWriteExpectations pins the write-side behavior the fixtures are built
// around: deliberate nulls stay null, offset-equivalent instants normalize to
// one instant, a contradicted fact receives both an end and an expiry stamp,
// and a verbatim re-assertion after a closed interval is stored as a new open
// fact.
func assertWriteExpectations(t *testing.T, seeds []seededFact) {
	t.Helper()

	wantFacts := len(seeds) // every fixture creates one fact
	if got := len(captureFacts(seeds)); got != wantFacts {
		t.Errorf("the corpus produced %d stored facts, want %d (per fixture: %s): every fixture creates one fact; a re-assertion after a closed interval starts a new fact instead of reusing the ended one",
			got, wantFacts, fixtureFactCounts(seeds))
	}

	nullBounds := seedByName(t, seeds, "null-bounds")
	if len(nullBounds.edges) != 1 {
		t.Fatalf("the null-bounds fixture reported %d facts, want exactly 1", len(nullBounds.edges))
	}
	if edge := nullBounds.edges[0]; edge.ValidAt != nil || edge.InvalidAt != nil {
		t.Errorf("the null-bounds fixture stored validity bounds (%v, %v); the fixture exists to keep both empty",
			edge.ValidAt, edge.InvalidAt)
	}

	nullStart := seedByName(t, seeds, "null-valid-ended")
	if len(nullStart.edges) != 1 {
		t.Fatalf("the null-valid-ended fixture reported %d facts, want exactly 1", len(nullStart.edges))
	}
	if edge := nullStart.edges[0]; edge.ValidAt != nil {
		t.Errorf("the null-valid-ended fixture stored a validity start (%v) where it pins none", edge.ValidAt)
	} else if edge.InvalidAt == nil || !edge.InvalidAt.Equal(mustTime("2024-10-01T00:00:00Z")) {
		t.Errorf("the null-valid-ended fixture stored the validity end %v, want 2024-10-01T00:00:00Z", edge.InvalidAt)
	}

	zuluStart := seedByName(t, seeds, "offset-z")
	plusTwoStart := seedByName(t, seeds, "offset-plus-two")
	if len(zuluStart.edges) != 1 || len(plusTwoStart.edges) != 1 {
		t.Fatalf("the offset fixtures reported %d and %d facts, want exactly 1 each", len(zuluStart.edges), len(plusTwoStart.edges))
	}
	zulu, plusTwo := zuluStart.edges[0], plusTwoStart.edges[0]
	if zulu.ValidAt == nil || plusTwo.ValidAt == nil {
		t.Fatalf("the offset fixtures stored %v and %v as validity starts, want the pinned instant in both", zulu.ValidAt, plusTwo.ValidAt)
	}
	if !zulu.ValidAt.Equal(*plusTwo.ValidAt) {
		t.Errorf("the offset fixtures stored different instants (%v and %v) for the same pinned moment in different offsets: stored validity must be normalized",
			zulu.ValidAt, plusTwo.ValidAt)
	}

	assertRecurrence(t, seeds)
}

// assertRecurrence pins the recurrence behavior: the contradiction ends the
// stored fact, and the later re-assertion starts after that closed interval,
// so it is stored as a new open fact with its own provenance instead of
// reopening or reusing the ended interval.
func assertRecurrence(t *testing.T, seeds []seededFact) {
	t.Helper()
	base := seedByName(t, seeds, "recurrence-base")
	revision := seedByName(t, seeds, "recurrence-revision")
	reassert := seedByName(t, seeds, "recurrence-reassert")

	if len(base.edges) != 1 {
		t.Fatalf("the recurrence-base fixture reported %d facts, want exactly 1", len(base.edges))
	}
	baseFact := base.edges[0]
	baseStart := mustTime("2024-04-01T00:00:00Z")
	if baseFact.ValidAt == nil || !baseFact.ValidAt.Equal(baseStart) {
		t.Fatalf("the recurrence-base fixture stored the validity start %v, want %v", baseFact.ValidAt, baseStart)
	}

	invalidatedAt := slices.IndexFunc(revision.edges, func(edge models.EntityEdge) bool { return edge.UUID == baseFact.UUID })
	revisingAt := slices.IndexFunc(revision.edges, func(edge models.EntityEdge) bool { return edge.UUID != baseFact.UUID })
	if invalidatedAt < 0 || revisingAt < 0 {
		t.Fatalf("the revising episode reported %d facts; want the revising fact and the contradicted original", len(revision.edges))
	}
	invalidated := revision.edges[invalidatedAt]
	revisionEnd := mustTime("2024-08-01T00:00:00Z")
	if invalidated.InvalidAt == nil || !invalidated.InvalidAt.Equal(revisionEnd) {
		t.Errorf("the contradicted fact stored the validity end %v, want the superseding fact's start %v", invalidated.InvalidAt, revisionEnd)
	}
	if invalidated.ExpiredAt == nil {
		t.Errorf("the contradicted fact stored no expiry stamp: invalidation must record both the validity end and the processing expiry")
	}
	if invalidated.ValidAt == nil || !invalidated.ValidAt.Equal(baseStart) {
		t.Errorf("the contradicted fact's validity start changed to %v; invalidation must not re-date the interval it ends", invalidated.ValidAt)
	}

	reassertStart := mustTime("2024-11-01T00:00:00Z")
	if len(reassert.edges) != 1 {
		t.Fatalf("the re-assertion episode reported %d facts, want exactly the new fact", len(reassert.edges))
	}
	reasserted := reassert.edges[0]
	if reasserted.UUID == baseFact.UUID {
		t.Errorf("the re-assertion after the closed interval reused fact %s instead of creating a new fact", baseFact.UUID)
	}
	if reasserted.ValidAt == nil || !reasserted.ValidAt.Equal(reassertStart) {
		t.Errorf("the re-asserted fact's validity start is %v, want %v", reasserted.ValidAt, reassertStart)
	}
	if reasserted.InvalidAt != nil {
		t.Errorf("the re-asserted fact's validity end is %v, want none: an assertion after the closed interval stays open", reasserted.InvalidAt)
	}
	if reasserted.ExpiredAt != nil {
		t.Errorf("the re-asserted fact's expiry stamp is %v, want none", reasserted.ExpiredAt)
	}
	if !slices.Equal(reasserted.Episodes, []string{reassert.episodeUUID}) {
		t.Errorf("the re-asserted fact's provenance lists %v, want only the re-asserting episode %s",
			reasserted.Episodes, reassert.episodeUUID)
	}
	finalBase := captureFacts(seeds)[baseFact.UUID]
	if finalBase.InvalidAt == nil || !finalBase.InvalidAt.Equal(revisionEnd) {
		t.Errorf("the original fact's validity end after the re-assertion is %v, want the closed end %v: a later re-assertion must not reopen the ended interval",
			finalBase.InvalidAt, revisionEnd)
	}
}

// readIntervals reads every stored fact back through an unfiltered search and
// returns the reference state, which is built from the intervals the seeding
// calls reported and then required to match the stored copy field by field.
// A disagreement fails the run instead of letting the predicate judge values
// the reader never sees.
func readIntervals(ctx context.Context, engine *graphmemory.GraphMemory, groupID string, captured map[string]models.EntityEdge, recipe *search.Recipe) ([]storedInterval, error) {
	results, err := engine.Search(ctx, search.SearchInput{
		Query:    fixtureFact,
		GroupIDs: []string{groupID},
		Recipe:   recipe,
	})
	if err != nil {
		return nil, fmt.Errorf("the unfiltered read failed: %w", err)
	}
	intervals := make([]storedInterval, 0, len(results.Edges))
	for _, edge := range results.Edges {
		written, reported := captured[edge.UUID]
		if !reported {
			return nil, fmt.Errorf(
				"the store returned fact %s that no seeding call reported: the corpus accounting does not describe what was written", edge.UUID)
		}
		if err := sameStoredInterval(written, edge); err != nil {
			return nil, err
		}
		intervals = append(intervals, storedInterval{
			uuid:      written.UUID,
			validAt:   written.ValidAt,
			invalidAt: written.InvalidAt,
			createdAt: written.CreatedAt,
		})
	}
	if len(intervals) != len(captured) {
		return nil, fmt.Errorf(
			"the unfiltered read returned %d facts but the seeding calls reported %d: the search did not return the whole stored corpus, so an exact set comparison is unsound. Check the pinned recipe's limit, floors and methods, and that the query text matches every stored fact",
			len(intervals), len(captured))
	}
	return intervals, nil
}

// sameStoredInterval rejects a stored fact that disagrees with the state the
// write returned, which would mean the reference predicate is judging
// something other than what the reader sees.
func sameStoredInterval(written, stored models.EntityEdge) error {
	if !sameOptionalInstant(written.ValidAt, stored.ValidAt) {
		return fmt.Errorf("fact %s stored the validity start %v but the write reported %v", stored.UUID, stored.ValidAt, written.ValidAt)
	}
	if !sameOptionalInstant(written.InvalidAt, stored.InvalidAt) {
		return fmt.Errorf("fact %s stored the validity end %v but the write reported %v", stored.UUID, stored.InvalidAt, written.InvalidAt)
	}
	if !sameOptionalInstant(written.ExpiredAt, stored.ExpiredAt) {
		return fmt.Errorf("fact %s stored the expiry stamp %v but the write reported %v", stored.UUID, stored.ExpiredAt, written.ExpiredAt)
	}
	if !written.CreatedAt.Equal(stored.CreatedAt) {
		return fmt.Errorf("fact %s stored the creation stamp %v but the write reported %v", stored.UUID, stored.CreatedAt, written.CreatedAt)
	}
	return nil
}

// sameOptionalInstant compares two optional instants by value.
func sameOptionalInstant(written, stored *time.Time) bool {
	switch {
	case written == nil && stored == nil:
		return true
	case written == nil || stored == nil:
		return false
	default:
		return written.Equal(*stored)
	}
}

// laneShapes builds every shape this run submits: the unfiltered sanity shape,
// each bound and range on each temporal field, both half-open boundaries of
// the point-in-time shape, the point-in-time shape after the re-assertion, the
// creation-time boundaries derived from the stored facts, a combination across
// fields, and the offset-equivalent pair.
func laneShapes(intervals []storedInterval) []shape {
	validLower := mustTime("2024-03-01T00:00:00Z")
	validUpper := mustTime("2024-09-01T00:00:00Z")
	asOfInstant := mustTime("2024-06-15T12:00:00Z")
	afterReassertion := mustTime("2024-11-15T00:00:00Z")
	offsetZulu := mustTime("2024-05-01T10:00:00Z")
	offsetPlusTwo := mustTime("2024-05-01T12:00:00+02:00")

	created := make([]time.Time, len(intervals))
	for i, interval := range intervals {
		created[i] = interval.createdAt
	}
	earliestCreated := slices.MinFunc(created, time.Time.Compare)
	latestCreated := slices.MaxFunc(created, time.Time.Compare)
	micro := time.Microsecond

	return []shape{
		{name: "unfiltered"},
		{name: "valid_at_after", bounds: bounds{validAfter: new(validLower)}},
		{name: "valid_at_before", bounds: bounds{validBefore: new(validUpper)}},
		{name: "valid_at_range", bounds: bounds{validAfter: new(validLower), validBefore: new(validUpper)}},
		{name: "invalid_at_after", bounds: bounds{invalidAfter: new(asOfInstant)}},
		{name: "invalid_at_before", bounds: bounds{invalidBefore: new(asOfInstant)}},
		{name: "invalid_at_range", bounds: bounds{invalidAfter: new(validLower), invalidBefore: new(asOfInstant)}},
		{name: "as_of", bounds: bounds{asOf: new(asOfInstant)}},
		{name: "as_of_at_valid_lower", bounds: bounds{asOf: new(validLower)}},
		{name: "as_of_after_reassertion", bounds: bounds{asOf: new(afterReassertion)}},
		{name: "created_at_after_earliest", bounds: bounds{createdAfter: new(earliestCreated)}},
		{name: "created_at_after_earliest_microsecond", bounds: bounds{createdAfter: new(earliestCreated.Add(micro))}},
		{name: "created_at_before_latest", bounds: bounds{createdBefore: new(latestCreated)}},
		{name: "created_at_before_latest_microsecond", bounds: bounds{createdBefore: new(latestCreated.Add(-micro))}},
		{name: "created_at_range", bounds: bounds{createdAfter: new(earliestCreated), createdBefore: new(latestCreated)}},
		{name: "created_at_range_inner", bounds: bounds{
			createdAfter:  new(earliestCreated.Add(micro)),
			createdBefore: new(latestCreated.Add(-micro)),
		}},
		{name: "valid_at_after_with_invalid_at_before", bounds: bounds{
			validAfter:    new(validLower),
			invalidBefore: new(asOfInstant),
		}},
		{name: "valid_at_after_offset_zulu", bounds: bounds{validAfter: new(offsetZulu)}},
		{name: "valid_at_after_offset_plus_two", bounds: bounds{validAfter: new(offsetPlusTwo)}},
	}
}

// runShape submits one shape to the engine and returns the admitted fact set.
func runShape(ctx context.Context, engine *graphmemory.GraphMemory, groupID string, recipe *search.Recipe, candidate shape) (map[string]struct{}, error) {
	if err := candidate.bounds.validate(); err != nil {
		return nil, fmt.Errorf("shape %q is invalid: %w", candidate.name, err)
	}
	input := search.SearchInput{
		Query:    fixtureFact,
		GroupIDs: []string{groupID},
		Recipe:   recipe,
	}
	if candidate.bounds.anySet() {
		input.EdgeFilter = new(candidate.bounds.edgeFilter())
	}
	results, err := engine.Search(ctx, input)
	if err != nil {
		return nil, err
	}
	admitted := make(map[string]struct{}, len(results.Edges))
	for _, edge := range results.Edges {
		admitted[edge.UUID] = struct{}{}
	}
	return admitted, nil
}

// assertOffsetEquivalence asserts that the same instant written with two
// different offsets admits exactly the same facts, on the bound side.
func assertOffsetEquivalence(t *testing.T, ctx context.Context, engine *graphmemory.GraphMemory, groupID string, recipe *search.Recipe) {
	t.Helper()
	zuluSet, err := runShape(ctx, engine, groupID, recipe, shape{
		name:   "offset_equivalence_zulu",
		bounds: bounds{validAfter: new(mustTime("2024-05-01T10:00:00Z"))},
	})
	if err != nil {
		t.Fatalf("the offset-equivalence run in UTC failed: %v", err)
	}
	plusTwoSet, err := runShape(ctx, engine, groupID, recipe, shape{
		name:   "offset_equivalence_plus_two",
		bounds: bounds{validAfter: new(mustTime("2024-05-01T12:00:00+02:00"))},
	})
	if err != nil {
		t.Fatalf("the offset-equivalence run in +02:00 failed: %v", err)
	}
	if !maps.Equal(zuluSet, plusTwoSet) {
		t.Errorf("the same instant expressed with two offsets admitted different fact sets:\n  UTC bound:    %v\n  +02:00 bound: %v",
			sortedKeys(zuluSet), sortedKeys(plusTwoSet))
	}
}

// sortedKeys renders a fact set in a stable order for failure messages.
func sortedKeys(set map[string]struct{}) []string {
	return slices.Sorted(maps.Keys(set))
}
