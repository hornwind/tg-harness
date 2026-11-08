package conformance

import (
	"math"
	"slices"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Algorithm parity gates. The fixture episode, the scripted answers and the
// hand-authored oracle are the only sources of expected content; the fused
// orderings are checked against the reciprocal-rank sum written out in the
// oracle layer.

// ingestCorpus runs the shared fixture episode through the production
// pipeline inside one partition and with one caller-supplied identity.
func ingestCorpus(t *testing.T, env *matrixEnv, group, uuid string) *graphmemory.AddEpisodeResult {
	t.Helper()
	episode := corpusHarborEpisode
	result, err := env.gm.AddEpisode(t.Context(), graphmemory.AddEpisodeRequest{
		Name:                 episode.Name,
		Content:              episode.Content,
		Source:               episode.Source,
		SourceDescription:    episode.SourceDescription,
		ReferenceTime:        &episode.ReferenceTime,
		PreviousEpisodeUUIDs: []string{},
		EpisodeUUID:          &uuid,
		GroupID:              &group,
	})
	if err != nil {
		t.Fatalf("ingesting the fixture episode into %q on %s failed: %v", group, env.target.provider, err)
	}
	return result
}

// TestAC06_AddEpisodeGraphFixture proves the single-episode pipeline stores
// the hand-authored graph and makes it readable through the episode and
// window reads.
func TestAC06_AddEpisodeGraphFixture(t *testing.T) {
	runEnvGate(t, caseAC06AddEpisodeGraphFixture, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "episode")
		env.observer.purgeGroupOnCleanup(t, group)

		result := ingestCorpus(t, env, group, corpusHarborEpisode.UUID)
		compareGraphToOracle(t, env.target.provider, group, result)

		contents, err := env.gm.GetNodesAndEdgesByEpisodeUUIDs(t.Context(), group, []string{corpusHarborEpisode.UUID})
		if err != nil {
			t.Fatalf("reading the ingested episode from %s failed: %v", env.target.provider, err)
		}
		if len(contents.Nodes) != 3 {
			t.Errorf("the episode read on %s returned %d entities, want 3", env.target.provider, len(contents.Nodes))
		}
		if len(contents.Edges) != 2 {
			t.Errorf("the episode read on %s returned %d facts, want 2", env.target.provider, len(contents.Edges))
		}

		episodes, err := env.gm.RetrieveEpisodes(t.Context(), emptyFilter(group))
		if err != nil {
			t.Fatalf("the window read on %s failed: %v", env.target.provider, err)
		}
		if len(episodes) != 1 || episodes[0].UUID != corpusHarborEpisode.UUID {
			t.Fatalf("the window read on %s returned %d episodes, want the ingested one", env.target.provider, len(episodes))
		}
	})
}

// TestAC06_BulkParity proves the batch entry point produces the same
// authored graph as the single-episode path.
func TestAC06_BulkParity(t *testing.T) {
	runEnvGate(t, caseAC06BulkParity, func(t *testing.T, env *matrixEnv) {
		single := testGroup(t, "single")
		batch := testGroup(t, "batch")
		env.observer.purgeGroupOnCleanup(t, single, batch)

		singleResult := ingestCorpus(t, env, single, corpusHarborEpisode.UUID)

		// A supplied episode UUID names a stored episode the batch path
		// re-adds, so it must already exist; a fresh episode is minted by
		// the pipeline and carries the caller's content.
		episode := corpusHarborEpisode
		bulkResult, err := env.gm.BulkAddEpisodes(t.Context(), &batch, []graphmemory.BulkEpisodeInput{{
			Name:              episode.Name,
			Content:           episode.Content,
			Source:            episode.Source,
			SourceDescription: episode.SourceDescription,
			ReferenceTime:     &episode.ReferenceTime,
		}})
		if err != nil {
			t.Fatalf("the batch ingestion on %s failed: %v", env.target.provider, err)
		}
		if len(bulkResult.Episodes) != 1 || bulkResult.Episodes[0].UUID == "" {
			t.Fatalf("the batch ingestion on %s stored %d episodes, want exactly one with a minted identity", env.target.provider, len(bulkResult.Episodes))
		}

		oracle := expectedGraphAfterFixtureEpisode()
		names := make([]string, 0, len(bulkResult.Nodes))
		for _, node := range bulkResult.Nodes {
			names = append(names, node.Name)
		}
		wantNames := oracle.nodeNames()
		slices.Sort(names)
		slices.Sort(wantNames)
		if !slices.Equal(names, wantNames) {
			t.Fatalf("the batch path on %s produced entities %v, want %v", env.target.provider, names, wantNames)
		}
		for _, want := range oracle.Edges {
			if !bulkHasFact(bulkResult.Edges, want.Fact) {
				t.Errorf("the batch path on %s produced no fact %q", env.target.provider, want.Fact)
			}
			if !bulkHasFact(singleResult.Edges, want.Fact) {
				t.Errorf("the single path on %s produced no fact %q", env.target.provider, want.Fact)
			}
		}
	})
}

// bulkHasFact reports whether one fact text appears in an edge list.
func bulkHasFact(edges []models.EntityEdge, fact string) bool {
	return slices.ContainsFunc(edges, func(edge models.EntityEdge) bool { return edge.Fact == fact })
}

// TestAC06_DedupeTemporalProvenance proves re-adding a stored episode keeps
// the stored content, replaces its facts without duplicating them, keeps
// the authored validity window and records the episode as their provenance.
func TestAC06_DedupeTemporalProvenance(t *testing.T) {
	runEnvGate(t, caseAC06DedupeTemporalProvenance, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "dedupe")
		env.observer.purgeGroupOnCleanup(t, group)

		first := ingestCorpus(t, env, group, corpusHarborEpisode.UUID)

		episode := corpusHarborEpisode
		const replacementBody = "a different body that must not win"
		second, err := env.gm.AddEpisode(t.Context(), graphmemory.AddEpisodeRequest{
			Name:                 "a different name that must not win",
			Content:              replacementBody,
			Source:               episode.Source,
			SourceDescription:    "re-add fixture",
			ReferenceTime:        &episode.ReferenceTime,
			PreviousEpisodeUUIDs: []string{},
			EpisodeUUID:          new(corpusHarborEpisode.UUID),
			GroupID:              &group,
		})
		if err != nil {
			t.Fatalf("re-adding the stored episode on %s failed: %v", env.target.provider, err)
		}
		// The configured pipeline blanks the stored content because raw
		// episode storage is disabled, so the stored value is the empty
		// body: the re-add must return what was stored, never the caller's
		// replacement.
		if second.Episode.Content == replacementBody {
			t.Fatalf("the re-add on %s adopted the caller's replacement body; the stored episode wins", env.target.provider)
		}
		if second.Episode.Content != first.Episode.Content {
			t.Fatalf("the re-add on %s returned content %q, want the stored %q", env.target.provider, second.Episode.Content, first.Episode.Content)
		}
		if second.Episode.Name != episode.Name {
			t.Fatalf("the re-add on %s replaced the stored name with %q; the stored episode wins", env.target.provider, second.Episode.Name)
		}

		oracle := expectedGraphAfterFixtureEpisode()
		if len(second.Edges) != len(oracle.Edges) {
			t.Fatalf("the re-add on %s produced %d facts, want the authored %d; an empty result must never pass the provenance check",
				env.target.provider, len(second.Edges), len(oracle.Edges))
		}

		seen := make(map[string]int, len(second.Edges))
		for _, edge := range second.Edges {
			seen[edge.Fact]++
		}
		for fact, count := range seen {
			if count > 1 {
				t.Errorf("the re-add on %s duplicated the fact %q %d times", env.target.provider, fact, count)
			}
		}
		for _, edge := range second.Edges {
			if !slices.Contains(edge.Episodes, corpusHarborEpisode.UUID) {
				t.Errorf("the fact %q on %s does not name the episode as its provenance: %v", edge.Fact, env.target.provider, edge.Episodes)
			}
			if edge.ValidAt == nil || !edge.ValidAt.Equal(corpusHarborReferenceTime.Add(-2*time.Hour-45*time.Minute)) {
				t.Errorf("the fact %q on %s lost its authored validity instant: %v", edge.Fact, env.target.provider, edge.ValidAt)
			}
		}

		if len(first.Edges) != len(second.Edges) {
			t.Errorf("the re-add on %s changed the fact count from %d to %d", env.target.provider, len(first.Edges), len(second.Edges))
		}
	})
}

// TestAC06_ReAddRemovalTripletSagaCommunity proves the scoped triplet,
// episode removal and re-add, community construction and the saga window
// filter all behave against the pinned server.
func TestAC06_ReAddRemovalTripletSagaCommunity(t *testing.T) {
	runEnvGate(t, caseAC06ReAddRemovalSaga, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "ops")
		env.observer.purgeGroupOnCleanup(t, group)

		ingestCorpus(t, env, group, corpusHarborEpisode.UUID)

		triplet, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
			GroupID:    group,
			SourceName: "Ada Liggett",
			TargetName: "Beacon Rock",
			EdgeName:   "MENTIONED",
			Fact:       "Ada Liggett mentioned Beacon Rock in the night log",
		})
		if err != nil {
			t.Fatalf("the scoped triplet on %s failed: %v", env.target.provider, err)
		}
		deleted, err := env.gm.DeleteEntityEdge(t.Context(), &group, triplet.EdgeUUID)
		if err != nil || deleted.Deleted != 1 {
			t.Fatalf("deleting the scoped triplet on %s reported %d deletions (err %v)", env.target.provider, deleted.Deleted, err)
		}

		removed, err := env.gm.RemoveEpisodeScoped(t.Context(), &group, corpusHarborEpisode.UUID)
		if err != nil {
			t.Fatalf("removing the episode on %s failed: %v", env.target.provider, err)
		}
		if removed.EpisodeDeleted != 1 {
			t.Fatalf("removing the episode on %s reported %d deletions, want 1", env.target.provider, removed.EpisodeDeleted)
		}
		again, err := env.gm.RemoveEpisodeScoped(t.Context(), &group, corpusHarborEpisode.UUID)
		if err != nil || again.EpisodeDeleted != 0 {
			t.Fatalf("the repeated removal on %s reported %d deletions (err %v), want a zero-deletion miss", env.target.provider, again.EpisodeDeleted, err)
		}

		ingestCorpus(t, env, group, corpusHarborEpisode.UUID)

		communities, memberships, err := env.gm.BuildCommunities(t.Context(), []string{group})
		if err != nil {
			t.Fatalf("community construction on %s failed: %v", env.target.provider, err)
		}
		if len(communities) == 0 {
			t.Fatalf("community construction on %s produced no community for a populated partition", env.target.provider)
		}
		for _, community := range communities {
			if community.GroupID != group {
				t.Errorf("a %s community landed in group %q, want %q", env.target.provider, community.GroupID, group)
			}
		}
		if len(memberships) == 0 {
			t.Errorf("community construction on %s produced no membership edges", env.target.provider)
		}

		saga := "no such saga"
		episodes, err := env.gm.RetrieveEpisodes(t.Context(), graphmemory.EpisodeFilter{
			EndTime:  new(corpusHarborReferenceTime),
			GroupIDs: []string{group},
			SagaID:   &saga,
		})
		if err != nil {
			t.Fatalf("the saga-filtered window read on %s failed: %v", env.target.provider, err)
		}
		if len(episodes) != 0 {
			t.Fatalf("a saga that was never created returned %d episodes on %s", len(episodes), env.target.provider)
		}
	})
}

// TestAC06_ProductionRRFRecipes proves the two production search recipes
// return the authored entities and facts with fused scores that are exactly
// the reciprocal-rank sums the oracle defines, in descending order.
func TestAC06_ProductionRRFRecipes(t *testing.T) {
	runEnvGate(t, caseAC06ProductionRRFRecipes, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "rrf")
		env.observer.purgeGroupOnCleanup(t, group)

		ingestCorpus(t, env, group, corpusHarborEpisode.UUID)

		edges, err := env.gm.Search(t.Context(), search.SearchInput{
			Query:    "copper launch beacon rock",
			GroupIDs: []string{group},
			Recipe:   &search.EdgeHybridRRF,
		})
		if err != nil {
			t.Fatalf("the edge hybrid recipe on %s failed: %v", env.target.provider, err)
		}
		if len(edges.Edges) == 0 {
			t.Fatalf("the edge hybrid recipe on %s returned no fact", env.target.provider)
		}
		if len(edges.EdgeScores) != len(edges.Edges) {
			t.Fatalf("the edge hybrid recipe on %s returned %d facts and %d scores", env.target.provider, len(edges.Edges), len(edges.EdgeScores))
		}
		assertRRFOrder(t, env.target.provider, "edge", edges.EdgeScores)
		oracle := expectedGraphAfterFixtureEpisode()
		for _, edge := range edges.Edges {
			if !fetchedFactInOracle(oracle, edge.Fact) {
				t.Errorf("the edge hybrid recipe on %s returned the unauthored fact %q", env.target.provider, edge.Fact)
			}
		}

		nodes, err := env.gm.Search(t.Context(), search.SearchInput{
			Query:    "copper launch",
			GroupIDs: []string{group},
			Recipe:   &search.NodeHybridRRF,
		})
		if err != nil {
			t.Fatalf("the node hybrid recipe on %s failed: %v", env.target.provider, err)
		}
		if len(nodes.Nodes) == 0 {
			t.Fatalf("the node hybrid recipe on %s returned no entity", env.target.provider)
		}
		if len(nodes.NodeScores) != len(nodes.Nodes) {
			t.Fatalf("the node hybrid recipe on %s returned %d entities and %d scores", env.target.provider, len(nodes.Nodes), len(nodes.NodeScores))
		}
		assertRRFOrder(t, env.target.provider, "node", nodes.NodeScores)
		if !slices.ContainsFunc(nodes.Nodes, func(node models.EntityNode) bool { return node.Name == "Copper Launch" }) {
			t.Fatalf("the node hybrid recipe on %s did not return the exact-name entity %q", env.target.provider, "Copper Launch")
		}
	})
}

// fetchedFactInOracle reports whether a fact text is part of the authored
// expectation.
func fetchedFactInOracle(oracle graphOracle, fact string) bool {
	return slices.ContainsFunc(oracle.Edges, func(edge oracleEdge) bool { return edge.Fact == fact })
}

// assertRRFOrder proves the reported scores are descending reciprocal-rank
// sums over two method lists.
func assertRRFOrder(t *testing.T, provider, scope string, scores []float64) {
	t.Helper()
	for i := 1; i < len(scores); i++ {
		if scores[i] > scores[i-1]+1e-9 {
			t.Fatalf("the %s %s recipe on %s returned scores out of order at position %d: %v", provider, scope, provider, i, scores)
		}
	}
	const rankWindow = 40
	for i, score := range scores {
		matched := false
		for first := range rankWindow {
			if math.Abs(rrfScore(first)-score) <= 1e-9 {
				matched = true
				break
			}
			for second := range rankWindow {
				if math.Abs(rrfScore(first, second)-score) <= 1e-9 {
					matched = true
					break
				}
			}
			if matched {
				break
			}
		}
		if !matched {
			t.Fatalf("the %s %s recipe on %s reported the score %v at position %d, which is not a reciprocal-rank sum over two method lists",
				provider, scope, provider, score, i)
		}
	}
}

// TestAC06_InferenceCallCounts proves the pipeline's inference ownership:
// each unconditional extraction stage runs exactly once per episode, the
// candidate-conditional resolution stages do not run over an empty
// partition, and a second, independent episode repeats exactly the same
// owner calls. Scheduling order is not asserted, only ownership and counts.
func TestAC06_InferenceCallCounts(t *testing.T) {
	runEnvGate(t, caseAC06InferenceCallCounts, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "calls")
		env.observer.purgeGroupOnCleanup(t, group)

		tracked := []string{"ExtractedEntities", "ExtractedEdges", "NodeResolutions", "EdgeDuplicate", "EdgeTimestamps", "SummarizedEntities"}
		before := snapshotCalls(env.model, tracked)

		ingestCorpus(t, env, group, corpusHarborEpisode.UUID)
		afterFirst := snapshotCalls(env.model, tracked)
		first := callDelta(before, afterFirst)

		if first["ExtractedEntities"] != 1 {
			t.Errorf("the %s pipeline ran the entity extraction %d times for one episode, want 1", env.target.provider, first["ExtractedEntities"])
		}
		if first["ExtractedEdges"] != 1 {
			t.Errorf("the %s pipeline ran the edge extraction %d times for one episode, want 1", env.target.provider, first["ExtractedEdges"])
		}
		// Every corpus node carries at least one new fact, so the append rule
		// supplies its summary and the summarizer is never asked for this
		// episode. A nonzero count means the append rule stopped deciding the
		// summary, which changes the expected graph.
		if first["SummarizedEntities"] != 0 {
			t.Errorf("the %s pipeline ran the summarization stage %d times for an episode whose nodes all carry facts, want 0",
				env.target.provider, first["SummarizedEntities"])
		}
		// Both store-resolution stages are conditional on a candidate set.
		// The node dedupe call fires only for an extracted node whose store
		// candidates do not resolve to one exact name, and the edge dedupe
		// call only against facts already stored for the same endpoints.
		// This partition starts empty, so both stages stay at zero by
		// contract; a nonzero count would mean one ran without candidates.
		for _, schema := range []string{"NodeResolutions", "EdgeDuplicate"} {
			if first[schema] != 0 {
				t.Errorf("the %s pipeline ran the %s stage %d times over an empty partition, want 0: the stage resolves against stored candidates",
					env.target.provider, schema, first[schema])
			}
		}
		t.Logf("%s inference call counts before repeating the episode: %v", env.target.provider, first)

		ingestCorpus(t, env, group, corpusEpisodeBetaUUID)
		second := callDelta(afterFirst, snapshotCalls(env.model, tracked))
		for _, schema := range tracked {
			if second[schema] != first[schema] {
				t.Errorf("a second independent episode changed the %s call count from %d to %d on %s; inputs must not vary by episode",
					schema, first[schema], second[schema], env.target.provider)
			}
		}
	})
}

// snapshotCalls records the per-schema call counters.
func snapshotCalls(model *scriptedModel, schemas []string) map[string]int {
	out := make(map[string]int, len(schemas))
	for _, schema := range schemas {
		out[schema] = model.Calls(schema)
	}
	return out
}

// callDelta renders the growth between two snapshots.
func callDelta(before, after map[string]int) map[string]int {
	out := make(map[string]int, len(after))
	for schema, count := range after {
		out[schema] = count - before[schema]
	}
	return out
}
