package bolt

import (
	"fmt"
	"testing"
)

// Independent-oracle fixtures for the Memgraph lexical adapters. Expected
// statements, match sets and orders below are hand-authored from the
// recorded query forms of the capability evidence and from the fixture
// graph described here; none of them was captured from the adapter's own
// output.
//
// Fixture graph, one partition per identifier:
//
//	partition "g1": ent-a-1..3, fact-a-1..3 sourced at ent-a-*, epi-a-1..2,
//	                com-a-1..2
//	partition "g2": the same shapes carrying the same query tokens, plus one
//	                entity UUID that also exists in g1 - after per-partition
//	                execution it appears once per partition, never deduplicated
//	                across partitions
//	reserved default partition "_": the rows the no-filter scope sees
//	explicit-empty partition: rows that never match any search input because
//	                no statement can name that partition
//	distractors: more rows than the server's confirmed internal candidate cap,
//	                all carrying the query tokens, all failing the scope filter

// memgraphFixturePartition is the explicit group partition the fixtures use.
var memgraphFixturePartition = SearchPartition{GroupID: "g1"}

// memgraphDistractorCount exceeds the confirmed internal candidate cap of the
// pinned server, so a statement that limits before filtering provably loses
// the filtered row.
const memgraphDistractorCount = 1100

// newMemgraphSearcher builds a searcher bound to one partition over a
// recording transport.
func newMemgraphSearcher(t *testing.T, partition SearchPartition, groups []string) (*MemgraphSearcher, *searchRecorder) {
	t.Helper()
	root, recorder := newSearchRoot(t)
	return &MemgraphSearcher{root: root, partition: partition, groups: groups}, recorder
}

// memgraphScopeCoverage maps each lexical scope to the test that pins its
// rendered form. The mapping holds the test function itself rather than its
// name: removing or renaming a builder test then breaks compilation instead
// of leaving a coverage check that can never fail.
var memgraphScopeCoverage = []struct {
	scope string
	test  func(*testing.T)
}{
	{scope: "entity", test: TestMemgraphEntityFulltextStatement},
	{scope: "fact", test: TestMemgraphFactFulltextStatement},
	{scope: "episode", test: TestMemgraphEpisodeFulltextStatement},
	{scope: "community", test: TestMemgraphCommunityFulltextStatement},
}

// lexicalDistractorFixture builds the truncation fixture: count distractors
// that all fail the scope filter and rank above one target that passes it.
func lexicalDistractorFixture(count int, target string) []fixtureCandidate {
	return buildDistractorFixture(count, target)
}

// buildDistractorFixture is the single construction of the truncation
// fixture, shared by both providers' fixture files.
func buildDistractorFixture(count int, target string) []fixtureCandidate {
	fixture := make([]fixtureCandidate, 0, count+1)
	for i := range count {
		fixture = append(fixture, fixtureCandidate{
			uuid:   fmt.Sprintf("distractor-%04d", i),
			score:  10 - float64(i)/1000,
			passes: false,
		})
	}
	return append(fixture, fixtureCandidate{uuid: target, score: 1, passes: true})
}

// TestMemgraphFixtureGraphInvariants pins the fixture itself: the distractor
// count exceeds the confirmed internal candidate cap, exactly one row passes
// the scope filter, and the fixture partition is a real explicit group.
func TestMemgraphFixtureGraphInvariants(t *testing.T) {
	t.Parallel()
	if memgraphDistractorCount <= 1000 {
		t.Fatalf("the fixture carries %d distractors, which does not exceed the internal cap", memgraphDistractorCount)
	}
	if memgraphFixturePartition.GroupID != "g1" {
		t.Fatalf("the fixture partition is %q", memgraphFixturePartition.GroupID)
	}
	fixture := lexicalDistractorFixture(memgraphDistractorCount, "ent-target")
	passing := 0
	for _, row := range fixture {
		if row.passes {
			passing++
		}
	}
	if passing != 1 {
		t.Fatalf("the fixture holds %d filter-passing rows, want one", passing)
	}
	last := fixture[len(fixture)-1]
	if last.uuid != "ent-target" || last.score >= fixture[0].score {
		t.Fatalf("the target does not rank below the distractors: %v", last)
	}
}
