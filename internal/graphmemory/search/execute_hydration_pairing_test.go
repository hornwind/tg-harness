package search

import (
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// pairScript is one hydration-pairing run: the candidate UUIDs each
// retrieval method returns and the UUIDs hydration actually holds. A
// candidate that retrieval returned but hydration omits is the miss
// under test.
type pairScript struct {
	bm25    []string
	cosine  []string
	hydrate []string
}

// hydrationPairRun scripts one scope's retrieval with the script's
// method lists, hydrates exactly the scripted UUIDs and returns the
// scope's item UUIDs and scores as Entry produced them.
func hydrationPairRun(t *testing.T, scope Scope, s pairScript) ([]string, []float64) {
	t.Helper()
	env := newSearchEnv(t, defaultEmbedder())
	var in SearchInput
	switch scope {
	case ScopeEdge:
		env.edge.responses[MethodBM25] = candidatesOf(s.bm25...)
		env.edge.responses[MethodCosineSimilarity] = candidatesOf(s.cosine...)
		in = SearchInput{Query: "hydration", Recipe: &EdgeHybridRRF}
	case ScopeNode:
		env.node.responses[MethodBM25] = candidatesOf(s.bm25...)
		env.node.responses[MethodCosineSimilarity] = candidatesOf(s.cosine...)
		in = SearchInput{Query: "hydration", Recipe: &NodeHybridRRF}
	case ScopeEpisode:
		env.episode.response = candidatesOf(s.bm25...)
		in = SearchInput{Query: "hydration", Recipe: &Recipe{
			Name: "episode-rrf-pairing", Scope: ScopeEpisode, Methods: []Method{MethodBM25}, Reranker: RerankerRRF, Limit: 10,
		}}
	case ScopeCommunity:
		env.community.responses[MethodBM25] = candidatesOf(s.bm25...)
		env.community.responses[MethodCosineSimilarity] = candidatesOf(s.cosine...)
		in = SearchInput{Query: "hydration", Recipe: &CommunityHybridRRF}
	default:
		t.Fatalf("unscripted scope %s", scope)
	}
	for _, uuid := range s.hydrate {
		switch scope {
		case ScopeEdge:
			env.reader.edges[uuid] = models.EntityEdge{UUID: uuid, Fact: uuid}
		case ScopeNode:
			env.reader.nodes[uuid] = models.EntityNode{UUID: uuid, Name: uuid}
		case ScopeEpisode:
			env.reader.episodes[uuid] = models.EpisodicNode{UUID: uuid, Content: uuid}
		case ScopeCommunity:
			env.reader.communities[uuid] = models.CommunityNode{UUID: uuid, Name: uuid}
		}
	}
	res, err := Entry(t.Context(), env.deps, in)
	if err != nil {
		t.Fatalf("%s scope: %s", scope, err)
	}
	switch scope {
	case ScopeEdge:
		return edgeUUIDs(res.Edges), res.EdgeScores
	case ScopeNode:
		return nodeUUIDs(res.Nodes), res.NodeScores
	case ScopeEpisode:
		return episodeUUIDs(res.Episodes), res.EpisodeScores
	default:
		return communityUUIDs(res.Communities), res.CommunityScores
	}
}

func episodeUUIDs(episodes []models.EpisodicNode) []string {
	out := make([]string, len(episodes))
	for i, episode := range episodes {
		out[i] = episode.UUID
	}
	return out
}

func communityUUIDs(communities []models.CommunityNode) []string {
	out := make([]string, len(communities))
	for i, community := range communities {
		out[i] = community.UUID
	}
	return out
}

// filterPaired keeps the baseline entries whose UUID survived hydration,
// preserving order and each entry's own score - the oracle the executors
// must reproduce when hydration drops candidates.
func filterPaired(ids []string, scores []float64, hydrated []string) ([]string, []float64) {
	var outIDs []string
	var outScores []float64
	for i, id := range ids {
		if slices.Contains(hydrated, id) {
			outIDs = append(outIDs, id)
			outScores = append(outScores, scores[i])
		}
	}
	return outIDs, outScores
}

// pairedScoreOf returns the score aligned with uuid in the parallel
// lists, reporting whether the uuid was present.
func pairedScoreOf(nodes []models.EntityNode, scores []float64, uuid string) (float64, bool) {
	for i, node := range nodes {
		if node.UUID == uuid {
			if i < len(scores) {
				return scores[i], true
			}
			break
		}
	}
	return 0, false
}

// TestHydrationPairsScoresWithSurvivors pins the score pairing rule on
// every scope: a candidate whose hydration misses drops out WITH its own
// score, so survivor items never inherit a dropped candidate's score and
// the item and score lists stay positionally aligned and equal in
// length. The all-hydrated baseline is the oracle because the fused
// order across the two method lists is fusion output, not script order.
func TestHydrationPairsScoresWithSurvivors(t *testing.T) {
	t.Parallel()
	for _, scope := range []Scope{ScopeEdge, ScopeNode, ScopeEpisode, ScopeCommunity} {
		t.Run(scope.String(), func(t *testing.T) {
			t.Parallel()
			bm25 := []string{"hp-1", "hp-2", "hp-3"}
			cosine := []string{"hp-4"}
			if scope == ScopeEpisode {
				cosine = nil // episode search runs fulltext only
			}
			all := slices.Concat(bm25, cosine)
			baseIDs, baseScores := hydrationPairRun(t, scope, pairScript{bm25: bm25, cosine: cosine, hydrate: all})
			if len(baseIDs) != len(all) || len(baseScores) != len(all) {
				t.Fatalf("baseline returned %d items / %d scores, want %d of each", len(baseIDs), len(baseScores), len(all))
			}
			cases := []struct {
				name     string
				hydrated []string
			}{
				{"first candidate removed", []string{"hp-2", "hp-3", "hp-4"}},
				{"middle candidate removed", []string{"hp-1", "hp-3", "hp-4"}},
				{"all candidates removed", nil},
			}
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					ids, scores := hydrationPairRun(t, scope, pairScript{bm25: bm25, cosine: cosine, hydrate: tc.hydrated})
					if len(ids) != len(scores) {
						t.Fatalf("%d items carry %d scores, want aligned lists", len(ids), len(scores))
					}
					wantIDs, wantScores := filterPaired(baseIDs, baseScores, tc.hydrated)
					if !slices.Equal(ids, wantIDs) {
						t.Errorf("items = %v, want the survivors in baseline order %v", ids, wantIDs)
					}
					if !slices.Equal(scores, wantScores) {
						t.Errorf("scores = %v, want each survivor's OWN baseline score %v", scores, wantScores)
					}
				})
			}
		})
	}
}

// TestHydrationTwoCandidatesOnlySurvivorHydrates is the review's minimal
// shape per scope: two candidates where only the second hydrates. The
// survivor must come back exactly once carrying exactly its own score.
func TestHydrationTwoCandidatesOnlySurvivorHydrates(t *testing.T) {
	t.Parallel()
	for _, scope := range []Scope{ScopeEdge, ScopeNode, ScopeEpisode, ScopeCommunity} {
		t.Run(scope.String(), func(t *testing.T) {
			t.Parallel()
			bm25 := []string{"hp-r", "hp-s"}
			baseIDs, baseScores := hydrationPairRun(t, scope, pairScript{bm25: bm25, hydrate: bm25})
			if !slices.Equal(baseIDs, bm25) || len(baseScores) != 2 {
				t.Fatalf("baseline = %v / %v, want both candidates with scores", baseIDs, baseScores)
			}
			ids, scores := hydrationPairRun(t, scope, pairScript{bm25: bm25, hydrate: []string{"hp-s"}})
			if !slices.Equal(ids, []string{"hp-s"}) {
				t.Fatalf("items = %v, want only the survivor", ids)
			}
			if len(scores) != 1 || scores[0] != baseScores[1] {
				t.Errorf("scores = %v, want exactly the survivor's own baseline score %v", scores, baseScores[1])
			}
		})
	}
}

// TestHydrationPairingHoldsOnEveryReranker sweeps the node scope's
// rerankers with one hydration miss each: whatever stage orders the
// candidates, the surviving item must carry its own baseline score, not
// the removed candidate's.
func TestHydrationPairingHoldsOnEveryReranker(t *testing.T) {
	t.Parallel()
	// lambda 1 on MMR keeps the removed candidate above the reranker
	// minimum, so its drop happens at HYDRATION - the stage under test -
	// not inside the MMR stage itself.
	recipes := []*Recipe{
		{Name: "pair-rrf", Scope: ScopeNode, Methods: []Method{MethodBM25}, Reranker: RerankerRRF, Limit: 10},
		{Name: "pair-mmr", Scope: ScopeNode, Methods: []Method{MethodBM25}, Reranker: RerankerMMR, Limit: 10, MMRLambda: 1},
		{Name: "pair-cross-encoder", Scope: ScopeNode, Methods: []Method{MethodBM25}, Reranker: RerankerCrossEncoder, Limit: 10},
		{Name: "pair-episode-mentions", Scope: ScopeNode, Methods: []Method{MethodBM25}, Reranker: RerankerEpisodeMentions, Limit: 10},
		{Name: "pair-node-distance", Scope: ScopeNode, Methods: []Method{MethodBM25}, Reranker: RerankerNodeDistance, Limit: 10},
	}
	for _, recipe := range recipes {
		t.Run(recipe.Reranker.String(), func(t *testing.T) {
			t.Parallel()
			newEnv := func(t *testing.T, hydrateRemoved bool) *searchEnv {
				t.Helper()
				env := newSearchEnv(t, defaultEmbedder())
				env.node.responses[MethodBM25] = candidatesOf("rk-removed", "rk-survivor")
				env.reader.nodes["rk-survivor"] = models.EntityNode{UUID: "rk-survivor", Name: "survivor"}
				env.embeds.nodes["rk-survivor"] = []float64{1, 0}
				env.embeds.nodes["rk-removed"] = []float64{0, 1}
				env.reranker.scores["survivor"] = 1
				env.reranker.scores["removed"] = 0.25
				env.mentions.counts["rk-survivor"] = 2
				env.mentions.counts["rk-removed"] = 1
				env.distances.ranked = []utils.ScoredID{{ID: "rk-survivor", Score: 1}, {ID: "rk-removed", Score: 0.5}}
				if hydrateRemoved {
					env.reader.nodes["rk-removed"] = models.EntityNode{UUID: "rk-removed", Name: "removed"}
				}
				return env
			}
			in := SearchInput{Query: "rerankers", Recipe: recipe, CenterNodeUUID: strptr("center")}
			base, err := Entry(t.Context(), newEnv(t, true).deps, in)
			if err != nil {
				t.Fatal(err)
			}
			baseScore, ok := pairedScoreOf(base.Nodes, base.NodeScores, "rk-survivor")
			if !ok {
				t.Fatalf("baseline = %v / %v, want the survivor present", nodeUUIDs(base.Nodes), base.NodeScores)
			}
			res, err := Entry(t.Context(), newEnv(t, false).deps, in)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(nodeUUIDs(res.Nodes), []string{"rk-survivor"}) {
				t.Fatalf("nodes = %v, want only the survivor", nodeUUIDs(res.Nodes))
			}
			if len(res.NodeScores) != 1 || res.NodeScores[0] != baseScore {
				t.Errorf("scores = %v, want exactly the survivor's own baseline score %v", res.NodeScores, baseScore)
			}
		})
	}
}

// TestHydrationPairingAcrossGroupConcatenation proves the pairing holds
// through the multigraph merge: two groups each lose one of two
// candidates to a hydration miss, and the merged outcome concatenates
// per-group PAIRS - two items carrying exactly two scores.
func TestHydrationPairingAcrossGroupConcatenation(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("mg-removed", "mg-survivor")
	env.reader.nodes["mg-removed"] = models.EntityNode{UUID: "mg-removed", Name: "removed"}
	env.reader.nodes["mg-survivor"] = models.EntityNode{UUID: "mg-survivor", Name: "survivor"}
	base, err := Entry(t.Context(), env.deps, SearchInput{Query: "merge", Recipe: &NodeHybridRRF})
	if err != nil {
		t.Fatal(err)
	}
	if len(base.Nodes) != 2 || len(base.NodeScores) != 2 {
		t.Fatalf("baseline = %d nodes / %d scores, want 2 of each", len(base.Nodes), len(base.NodeScores))
	}
	delete(env.reader.nodes, "mg-removed")
	depsFor := func(*string) (Deps, error) { return env.deps, nil }
	res, err := EntryMultigraph(t.Context(), SearchInput{
		Query: "merge", Recipe: &NodeHybridRRF, GroupIDs: []string{"g1", "g2"},
	}, depsFor)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Nodes) != 2 || res.Nodes[0].UUID != "mg-survivor" || res.Nodes[1].UUID != "mg-survivor" {
		t.Fatalf("nodes = %v, want the survivor once per group", nodeUUIDs(res.Nodes))
	}
	if len(res.NodeScores) != 2 || res.NodeScores[0] != base.NodeScores[1] || res.NodeScores[1] != base.NodeScores[1] {
		t.Errorf("scores = %v, want each group's survivor carrying its own score %v", res.NodeScores, base.NodeScores[1])
	}
}

// TestEdgeNodeDistanceKeepsIndependentScoreTruncation pins the ONE
// documented exception to score pairing: on the edge node-distance path
// one score per ranked node lays out that node's whole edge group, so
// the two lists have different lengths by construction and truncate at
// the limit independently (search.py:454-470). Three group edges under
// two ranked nodes with limit 2: the entity list is cut by the limit
// while the score list sits at its natural two entries.
func TestEdgeNodeDistanceKeepsIndependentScoreTruncation(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.edge.responses[MethodBM25] = candidatesOf("ndq-1", "ndq-2", "ndq-3")
	env.reader.edges["ndq-1"] = models.EntityEdge{UUID: "ndq-1", Fact: "f1", SourceNodeUUID: "srcA"}
	env.reader.edges["ndq-2"] = models.EntityEdge{UUID: "ndq-2", Fact: "f2", SourceNodeUUID: "srcB"}
	env.reader.edges["ndq-3"] = models.EntityEdge{UUID: "ndq-3", Fact: "f3", SourceNodeUUID: "srcA"}
	env.distances.ranked = []utils.ScoredID{{ID: "srcB", Score: 1}, {ID: "srcA", Score: 0.5}}
	recipe := &Recipe{
		Name: "edge-node-distance-pairing", Scope: ScopeEdge,
		Methods: []Method{MethodBM25}, Reranker: RerankerNodeDistance, Limit: 2,
	}
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "quirk", Recipe: recipe, CenterNodeUUID: strptr("center")})
	if err != nil {
		t.Fatal(err)
	}
	// srcB ranks first so its edge leads; srcA's two edges follow, cut at
	// the limit while both node scores flow uncut.
	wantEdges := []string{"ndq-2", "ndq-1"}
	if !slices.Equal(edgeUUIDs(res.Edges), wantEdges) {
		t.Errorf("edges = %v, want %v", edgeUUIDs(res.Edges), wantEdges)
	}
	if !slices.Equal(res.EdgeScores, []float64{1, 0.5}) {
		t.Errorf("scores = %v, want both ranked node scores %v - the lists truncate independently on this path", res.EdgeScores, []float64{1, 0.5})
	}
}
