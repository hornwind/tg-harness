package bolt

import (
	"strings"
	"testing"
)

// TestMemgraphEmbeddingLoadersSkipUnstoredVectors pins the loader contract
// and the statement scope: rows without a stored vector drop out, and the
// statement carries the partition and the typed kind.
func TestMemgraphEmbeddingLoadersSkipUnstoredVectors(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(
		map[string]any{"uuid": "ent-a-1", "name_embedding": []float32{1, 0}},
		map[string]any{"uuid": "ent-a-2", "name_embedding": nil},
	)
	vectors, err := searcher.NodeEmbeddingsByUUIDs(t.Context(), []string{"ent-a-1", "ent-a-2"})
	if err != nil {
		t.Fatalf("NodeEmbeddingsByUUIDs: %v", err)
	}
	if len(vectors) != 1 {
		t.Fatalf("vectors = %v, want only the stored one", vectors)
	}
	dispatched := recorder.last(t)
	if !strings.Contains(dispatched.cypher, "MATCH (n:Entity {group_id: $group_id})") {
		t.Fatalf("the loader statement is not partition and kind scoped:\n%s", dispatched.cypher)
	}
	if dispatched.params["group_id"] != "g1" {
		t.Fatalf("the loader bound the partition %v", dispatched.params["group_id"])
	}
	empty, err := searcher.EdgeEmbeddingsByUUIDs(t.Context(), nil)
	if err != nil || empty != nil {
		t.Fatalf("an empty UUID set returned %v, %v", empty, err)
	}
	if dispatched := recorder.count(); dispatched != 1 {
		t.Fatalf("%d statements were dispatched, want one", dispatched)
	}
}

// TestMemgraphRankByDistance pins the ranker's existing scoring contract: the
// supplied center sits at the pinned pin distance, direct neighbors at
// distance one, everything unreached at infinite distance, and the score is
// the reciprocal with the minimum applied as a cutoff.
func TestMemgraphRankByDistance(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(map[string]any{"uuid": "ent-a-2", "score": int64(1)})
	ranked, err := searcher.RankByDistance(t.Context(), []string{"ent-a-1", "ent-a-2", "ent-a-3"}, "ent-a-1", 0)
	if err != nil {
		t.Fatalf("RankByDistance: %v", err)
	}
	if len(ranked) != 3 {
		t.Fatalf("ranked = %v, want three entries", ranked)
	}
	wantOrder := []string{"ent-a-1", "ent-a-2", "ent-a-3"}
	wantScores := []float64{10, 1, 0}
	for i := range ranked {
		if ranked[i].ID != wantOrder[i] || ranked[i].Score != wantScores[i] {
			t.Fatalf("ranked[%d] = %v, want %q at %v", i, ranked[i], wantOrder[i], wantScores[i])
		}
	}
	dispatched := recorder.last(t)
	for _, needle := range []string{"center:Entity", "(n:Entity", "[:RELATES_TO", "center.group_id = $group_id", "n.group_id = $group_id"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the distance statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}
	filtered, err := searcher.RankByDistance(t.Context(), []string{"ent-a-1", "ent-a-2", "ent-a-3"}, "ent-a-1", 1)
	if err != nil {
		t.Fatalf("RankByDistance: %v", err)
	}
	if len(filtered) != 2 {
		t.Fatalf("the minimum score kept %v", filtered)
	}
}

// TestMemgraphMentionCounts pins the counter: counts come from the rows and a
// node without a row counts as absent, which the executor reads as zero.
func TestMemgraphMentionCounts(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(map[string]any{"uuid": "ent-a-1", "score": int64(3)})
	counts, err := searcher.MentionCounts(t.Context(), []string{"ent-a-1", "ent-a-2"})
	if err != nil {
		t.Fatalf("MentionCounts: %v", err)
	}
	if counts["ent-a-1"] != 3 {
		t.Fatalf("counts = %v", counts)
	}
	if _, present := counts["ent-a-2"]; present {
		t.Fatalf("an unmentioned node appears in the map: %v", counts)
	}
	dispatched := recorder.last(t)
	for _, needle := range []string{"episode:Episodic", "[r:MENTIONS", "(n:Entity", "episode.group_id = $group_id", "n.group_id = $group_id"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the mention statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}
}

// TestMemgraphCommunityReadsAreTypedAndScoped pins the neighbor and cluster
// reads: every matched element carries its kind label and the partition.
func TestMemgraphCommunityReadsAreTypedAndScoped(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(
		map[string]any{"uuid": "ent-a-2", "count": int64(2)},
		map[string]any{"uuid": "ent-a-3", "count": int64(1)},
	)
	neighbors, err := searcher.NeighborsWithCounts(t.Context(), "ent-a-1")
	if err != nil {
		t.Fatalf("NeighborsWithCounts: %v", err)
	}
	if len(neighbors) != 2 || neighbors[0].NodeUUID != "ent-a-2" || neighbors[0].EdgeCount != 2 {
		t.Fatalf("neighbors = %v", neighbors)
	}
	dispatched := recorder.last(t)
	for _, needle := range []string{"(n:Entity {uuid: $uuid})", "[e:RELATES_TO {group_id: $group_id}]", "(m:Entity", "m.group_id = $group_id"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the neighbor statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}

	recorder.scriptRows(map[string]any{
		"uuid":           "com-a-1",
		"name":           "council",
		"group_id":       "g1",
		"created_at":     "2026-01-01T00:00:00+00:00",
		"name_embedding": []float32{1, 0},
		"summary":        "members",
	})
	membership, found, err := searcher.MembershipCommunity(t.Context(), "ent-a-1")
	if err != nil {
		t.Fatalf("MembershipCommunity: %v", err)
	}
	if !found || membership.UUID != "com-a-1" {
		t.Fatalf("membership = %v, %t", membership, found)
	}
	dispatched = recorder.last(t)
	for _, needle := range []string{"(c:Community)", "[r:HAS_MEMBER {group_id: $group_id}]", "(n:Entity {uuid: $entity_uuid})", "c.group_id = $group_id"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the membership statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}

	if _, err := searcher.NeighborCommunities(t.Context(), "ent-a-1"); err != nil {
		t.Fatalf("NeighborCommunities: %v", err)
	}
	dispatched = recorder.last(t)
	for _, needle := range []string{"(c:Community)", "(m:Entity)", "(n:Entity {uuid: $entity_uuid})"} {
		if !strings.Contains(dispatched.cypher, needle) {
			t.Fatalf("the neighbor-community statement lacks %q:\n%s", needle, dispatched.cypher)
		}
	}
}

// TestMemgraphCommunityEndpointMatchIsLabeledOnly pins the endpoint match:
// both endpoints resolve under their explicit kinds, and the unlabeled form
// that exists for the other backend's missing label-union syntax is not
// ported.
func TestMemgraphCommunityEndpointMatchIsLabeledOnly(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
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
	if _, err := searcher.communityEndpointsMatch(t.Context(), "", "ent-a-1"); err == nil {
		t.Fatal("an empty community UUID was accepted")
	}
}
