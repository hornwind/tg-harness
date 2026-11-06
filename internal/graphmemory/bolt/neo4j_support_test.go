package bolt

import (
	"strings"
	"testing"
)

// TestNeo4jEmbeddingLoadersSkipUnstoredVectors pins the loader contract and
// the statement scope.
func TestNeo4jEmbeddingLoadersSkipUnstoredVectors(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptRows(
		map[string]any{"uuid": "ent-a-1", "name_embedding": []float64{1, 0}},
		map[string]any{"uuid": "ent-a-2"},
	)
	vectors, err := searcher.NodeEmbeddingsByUUIDs(t.Context(), []string{"ent-a-1", "ent-a-2"})
	if err != nil {
		t.Fatalf("NodeEmbeddingsByUUIDs: %v", err)
	}
	if len(vectors) != 1 {
		t.Fatalf("vectors = %v, want only the stored one", vectors)
	}
	if !strings.Contains(recorder.last(t).cypher, "MATCH (n:Entity {group_id: $group_id})") {
		t.Fatalf("the loader statement is not partition and kind scoped:\n%s", recorder.last(t).cypher)
	}
	if empty, err := searcher.CommunityEmbeddingsByUUIDs(t.Context(), nil); err != nil || empty != nil {
		t.Fatalf("an empty UUID set returned %v, %v", empty, err)
	}
	if dispatched := recorder.count(); dispatched != 1 {
		t.Fatalf("%d statements were dispatched, want one", dispatched)
	}
}

// TestNeo4jRankByDistance pins the ranker's scoring contract.
func TestNeo4jRankByDistance(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptRows(map[string]any{"uuid": "ent-a-2", "score": int64(1)})
	ranked, err := searcher.RankByDistance(t.Context(), []string{"ent-a-1", "ent-a-2", "ent-a-3"}, "ent-a-1", 0)
	if err != nil {
		t.Fatalf("RankByDistance: %v", err)
	}
	wantOrder := []string{"ent-a-1", "ent-a-2", "ent-a-3"}
	wantScores := []float64{10, 1, 0}
	if len(ranked) != len(wantOrder) {
		t.Fatalf("ranked = %v", ranked)
	}
	for i := range ranked {
		if ranked[i].ID != wantOrder[i] || ranked[i].Score != wantScores[i] {
			t.Fatalf("ranked[%d] = %v, want %q at %v", i, ranked[i], wantOrder[i], wantScores[i])
		}
	}
	dispatched := recorder.last(t)
	for _, needle := range []string{"center:Entity {uuid: $center_uuid, group_id: $group_id}", "(n:Entity {uuid: node_uuid, group_id: $group_id})"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the distance statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}
	centerOnly, err := searcher.RankByDistance(t.Context(), []string{"ent-a-1"}, "ent-a-1", 0)
	if err != nil {
		t.Fatalf("RankByDistance: %v", err)
	}
	if len(centerOnly) != 1 || centerOnly[0].Score != 10 {
		t.Fatalf("the center alone ranked as %v", centerOnly)
	}
}

// TestNeo4jMentionCounts pins the counter's decoding and statement scope.
func TestNeo4jMentionCounts(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptRows(map[string]any{"uuid": "ent-a-1", "score": int64(2)})
	counts, err := searcher.MentionCounts(t.Context(), []string{"ent-a-1", "ent-a-2"})
	if err != nil {
		t.Fatalf("MentionCounts: %v", err)
	}
	if counts["ent-a-1"] != 2 {
		t.Fatalf("counts = %v", counts)
	}
	if _, present := counts["ent-a-2"]; present {
		t.Fatalf("an unmentioned node appears in the map: %v", counts)
	}
	dispatched := recorder.last(t)
	for _, needle := range []string{"episode:Episodic {group_id: $group_id}", "[r:MENTIONS {group_id: $group_id}]", "(n:Entity {uuid: node_uuid, group_id: $group_id})"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the mention statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}
}

// TestNeo4jCommunityReadsAreTypedAndScoped pins the neighbor and cluster reads.
func TestNeo4jCommunityReadsAreTypedAndScoped(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptRows(map[string]any{"uuid": "ent-a-2", "count": int64(2)})
	neighbors, err := searcher.NeighborsWithCounts(t.Context(), "ent-a-1")
	if err != nil {
		t.Fatalf("NeighborsWithCounts: %v", err)
	}
	if len(neighbors) != 1 || neighbors[0].EdgeCount != 2 {
		t.Fatalf("neighbors = %v", neighbors)
	}
	dispatched := recorder.last(t)
	for _, needle := range []string{"(n:Entity {uuid: $uuid, group_id: $group_id})", "[e:RELATES_TO {group_id: $group_id}]", "(m:Entity {group_id: $group_id})"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the neighbor statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}

	recorder.scriptRows(neo4jFixtureRow("com-a-1", "council"))
	membership, found, err := searcher.MembershipCommunity(t.Context(), "ent-a-1")
	if err != nil {
		t.Fatalf("MembershipCommunity: %v", err)
	}
	if !found || membership.UUID != "com-a-1" || membership.Summary != "summary of council" {
		t.Fatalf("membership = %v, %t", membership, found)
	}
	dispatched = recorder.last(t)
	for _, needle := range []string{"(c:Community {group_id: $group_id})", "[r:HAS_MEMBER {group_id: $group_id}]", "(n:Entity {uuid: $entity_uuid, group_id: $group_id})"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the membership statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}

	recorder.scriptRows(neo4jFixtureRow("com-a-2", "gamma"))
	communities, err := searcher.NeighborCommunities(t.Context(), "ent-a-1")
	if err != nil {
		t.Fatalf("NeighborCommunities: %v", err)
	}
	if len(communities) != 1 || communities[0].UUID != "com-a-2" {
		t.Fatalf("communities = %v", communities)
	}
	if _, err := searcher.NeighborsWithCounts(t.Context(), ""); err == nil {
		t.Fatal("an empty entity UUID was accepted")
	}
}

// TestNeo4jCommunityEndpointMatchIsLabeledOnly pins the endpoint match: both
// endpoints typed, and the unlabeled fallback form absent.
func TestNeo4jCommunityEndpointMatchIsLabeledOnly(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptRows(map[string]any{"community_uuid": "com-a-1", "entity_uuid": "ent-a-1"})
	matched, err := searcher.communityEndpointsMatch(t.Context(), "com-a-1", "ent-a-1")
	if err != nil {
		t.Fatalf("communityEndpointsMatch: %v", err)
	}
	if !matched {
		t.Fatal("the endpoint match reported an existing pair as absent")
	}
	dispatched := recorder.last(t)
	if !strings.Contains(dispatched.cypher, "(community:Community {uuid: $community_uuid, group_id: $group_id})") {
		t.Fatalf("the community endpoint is not typed and partitioned:\n%s", dispatched.cypher)
	}
	if !strings.Contains(dispatched.cypher, "(node:Entity {uuid: $entity_uuid, group_id: $group_id})") {
		t.Fatalf("the entity endpoint is not typed and partitioned:\n%s", dispatched.cypher)
	}
	if strings.Contains(dispatched.cypher, "(node {uuid:") {
		t.Fatalf("the unlabeled fallback form was rendered:\n%s", dispatched.cypher)
	}
	if _, err := searcher.communityEndpointsMatch(t.Context(), "com-a-1", ""); err == nil {
		t.Fatal("an empty entity UUID was accepted")
	}
}
