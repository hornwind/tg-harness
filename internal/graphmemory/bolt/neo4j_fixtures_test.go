package bolt

import (
	"fmt"
	"testing"
)

// Independent-oracle fixtures for the Neo4j lexical adapters, mirroring the
// Memgraph fixture graph: one partition per identifier, distractors carrying
// the same tokens in another partition, and rows in the explicit-empty
// partition that no search input can reach.

// neo4jFixturePartition is the explicit group partition the fixtures use.
var neo4jFixturePartition = SearchPartition{GroupID: "g1"}

// neo4jDistractorCount exceeds the candidate volume the search surface
// produces, so a statement that limits before filtering provably loses the
// filtered row.
const neo4jDistractorCount = 1100

// newNeo4jSearcher builds a searcher bound to one partition over a recording
// transport.
func newNeo4jSearcher(t *testing.T, partition SearchPartition, groups []string) (*Neo4jSearcher, *searchRecorder) {
	t.Helper()
	root, recorder := newSearchRoot(t)
	return &Neo4jSearcher{root: root, partition: partition, groups: groups}, recorder
}

// neo4jScopeCoverage maps each lexical scope to the test that pins its
// rendered form. The mapping holds the test function itself rather than its
// name: removing or renaming a builder test then breaks compilation instead
// of leaving a coverage check that can never fail.
var neo4jScopeCoverage = []struct {
	scope string
	test  func(*testing.T)
}{
	{scope: "entity", test: TestNeo4jEntityFulltextStatement},
	{scope: "fact", test: TestNeo4jFactFulltextStatement},
	{scope: "episode", test: TestNeo4jEpisodeFulltextStatement},
	{scope: "community", test: TestNeo4jCommunityFulltextStatement},
}

// neo4jDistractorFixture builds the truncation fixture for this provider.
func neo4jDistractorFixture(count int, target string) []fixtureCandidate {
	return lexicalDistractorFixture(count, target)
}

// neo4jFixtureRow is one community projection row of the fixture graph.
func neo4jFixtureRow(uuid, name string) map[string]any {
	return map[string]any{
		"uuid":           uuid,
		"name":           name,
		"group_id":       "g1",
		"created_at":     "2026-01-01T00:00:00+00:00",
		"name_embedding": []float32{1, 0},
		"summary":        fmt.Sprintf("summary of %s", name),
	}
}

// TestNeo4jFixtureGraphInvariants pins the fixture itself and its agreement
// with the shared truncation fixture.
func TestNeo4jFixtureGraphInvariants(t *testing.T) {
	t.Parallel()
	if neo4jDistractorCount <= 1000 {
		t.Fatalf("the fixture carries %d distractors, which does not exceed the candidate window", neo4jDistractorCount)
	}
	if neo4jFixturePartition.GroupID != "g1" {
		t.Fatalf("the fixture partition is %q", neo4jFixturePartition.GroupID)
	}
	fixture := neo4jDistractorFixture(neo4jDistractorCount, "ent-target")
	if len(fixture) != neo4jDistractorCount+1 {
		t.Fatalf("the fixture holds %d rows", len(fixture))
	}
	if !fixture[len(fixture)-1].passes {
		t.Fatal("the target row does not pass the scope filter")
	}
	row := neo4jFixtureRow("com-a-1", "council")
	if row["uuid"] != "com-a-1" || row["summary"] != "summary of council" {
		t.Fatalf("the community fixture row is %v", row)
	}
}
