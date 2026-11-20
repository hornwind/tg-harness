package conformance

import (
	"fmt"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Metamorphic gates. Each asserts an invariance rather than equality to a
// captured golden: the same query over the same partition keeps its answer
// while unrelated partitions change, a reused identity never aliases, and
// the insertion order of one corpus does not change which facts are
// reachable.

// edgeAnswer is one search result reduced to the values the invariance
// talks about.
type edgeAnswer struct {
	Fact  string
	Score float64
}

// searchEdges runs the production edge recipe and reduces its answer.
func searchEdges(t *testing.T, env *matrixEnv, group, query string) []edgeAnswer {
	t.Helper()
	results, err := env.gm.Search(t.Context(), search.SearchInput{
		Query:    query,
		GroupIDs: []string{group},
		Recipe:   &search.EdgeHybridRRF,
	})
	if err != nil {
		t.Fatalf("the edge recipe on %q in %q failed: %v", query, group, err)
	}
	return edgeAnswers(results.Edges, results.EdgeScores)
}

// edgeAnswers pairs each edge with its score.
func edgeAnswers(edges []models.EntityEdge, scores []float64) []edgeAnswer {
	out := make([]edgeAnswer, 0, len(edges))
	for i, edge := range edges {
		score := 0.0
		if i < len(scores) {
			score = scores[i]
		}
		out = append(out, edgeAnswer{Fact: edge.Fact, Score: score})
	}
	return out
}

// sortedFacts lists the distinct facts in an answer, in a stable order.
func sortedFacts(answers []edgeAnswer) []string {
	facts := make([]string, 0, len(answers))
	for _, answer := range answers {
		facts = append(facts, answer.Fact)
	}
	slices.Sort(facts)
	return slices.Compact(facts)
}

// TestMetamorphic_GroupIndependence proves writes in one partition never
// change an answer computed in another partition.
func TestMetamorphic_GroupIndependence(t *testing.T) {
	runEnvGate(t, caseG3GroupIndependence, func(t *testing.T, env *matrixEnv) {
		watched := testGroup(t, "watched")
		noise := testGroup(t, "noise")
		env.observer.purgeGroupOnCleanup(t, watched, noise)

		ingestCorpus(t, env, watched, corpusHarborEpisode.UUID)
		before := searchEdges(t, env, watched, "copper launch beacon rock")
		if len(before) == 0 {
			t.Fatalf("the watched partition on %s returned no fact before the unrelated writes", env.target.provider)
		}

		for i := range 4 {
			writeTriplet(t, env, noise,
				fmt.Sprintf("noise source %d", i),
				fmt.Sprintf("noise target %d", i),
				fmt.Sprintf("NOISE_%d", i))
		}
		writeTriplet(t, env, noise, "Ada Liggett", "Copper Launch", "NOISE_DUPLICATE_NAME")

		after := searchEdges(t, env, watched, "copper launch beacon rock")
		if !slices.Equal(before, after) {
			t.Fatalf("writes in an unrelated partition changed the %s answer: before %v, after %v", env.target.provider, before, after)
		}
	})
}

// TestMetamorphic_UUIDReuse proves one identity value written in two
// partitions stays two independent records, each reachable only in its own
// partition.
func TestMetamorphic_UUIDReuse(t *testing.T) {
	runEnvGate(t, caseG3UUIDReuse, func(t *testing.T, env *matrixEnv) {
		alpha := testGroup(t, "reusea")
		beta := testGroup(t, "reuseb")
		env.observer.purgeGroupOnCleanup(t, alpha, beta)

		const reused = "e11c0000-0000-4000-8000-000000000011"
		write := func(group, name string) {
			t.Helper()
			partner := fmt.Sprintf("%s partner", name)
			if _, err := env.gm.AddTriplet(t.Context(),
				models.EntityNode{UUID: reused, Name: name, GroupID: group},
				models.EntityNode{UUID: nodeUUID(partner), Name: partner, GroupID: group},
				models.EntityEdge{GroupID: group, Name: "REUSE", Fact: fmt.Sprintf("%s keeps watch alone", name),
					ValidAt: new(corpusHarborReferenceTime)},
				nil); err != nil {
				t.Fatalf("writing %q in %q on %s failed: %v", name, group, env.target.provider, err)
			}
		}
		write(alpha, "alpha watcher")
		write(beta, "beta watcher")

		for group, want := range map[string]string{alpha: "alpha watcher", beta: "beta watcher"} {
			stored, err := env.gm.GetNodesByUUIDs(t.Context(), group, []string{reused})
			if err != nil || len(stored) != 1 || stored[0].Name != want {
				t.Fatalf("the reused identity in %q on %s resolved to %v (err %v), want %q", group, env.target.provider, nodeNames(stored), err, want)
			}
		}

		// Unrelated writes in one partition leave the other's record intact.
		writeTriplet(t, env, alpha, "alpha noise source", "alpha noise target", "ALPHA_NOISE")
		stored, err := env.gm.GetNodesByUUIDs(t.Context(), beta, []string{reused})
		if err != nil || len(stored) != 1 || stored[0].Name != "beta watcher" {
			t.Fatalf("a write in another partition changed the reused identity on %s: %v (err %v)", env.target.provider, nodeNames(stored), err)
		}
	})
}

// TestMetamorphic_InsertionOrder proves the same facts inserted in the
// opposite order yield the same reachable set.
func TestMetamorphic_InsertionOrder(t *testing.T) {
	runEnvGate(t, caseG3InsertionOrder, func(t *testing.T, env *matrixEnv) {
		forward := testGroup(t, "forward")
		reverse := testGroup(t, "reverse")
		env.observer.purgeGroupOnCleanup(t, forward, reverse)

		facts := []struct{ source, target, relation string }{
			{source: "ordering pilot", target: "ordering beacon", relation: "ORDERING_FIRST"},
			{source: "ordering pilot", target: "ordering launch", relation: "ORDERING_SECOND"},
			{source: "ordering launch", target: "ordering beacon", relation: "ORDERING_THIRD"},
		}
		for _, fact := range facts {
			writeTriplet(t, env, forward, fact.source, fact.target, fact.relation)
		}
		for _, fact := range slices.Backward(facts) {
			writeTriplet(t, env, reverse, fact.source, fact.target, fact.relation)
		}

		forwardAnswer := sortedFacts(searchEdges(t, env, forward, "ordering"))
		reverseAnswer := sortedFacts(searchEdges(t, env, reverse, "ordering"))
		if !slices.Equal(forwardAnswer, reverseAnswer) {
			t.Fatalf("the same facts inserted in opposite orders returned different sets on %s: %v and %v",
				env.target.provider, forwardAnswer, reverseAnswer)
		}
		if len(forwardAnswer) != len(facts) {
			t.Fatalf("the ordering corpus returned %d of %d facts on %s", len(forwardAnswer), len(facts), env.target.provider)
		}
	})
}
