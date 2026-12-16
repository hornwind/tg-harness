package search

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// edgeCERecipe builds a BM25-only edge cross-encoder recipe so the tests
// control the seed order through one rank list.
func edgeCERecipe(limit int, minScore float64) *Recipe {
	return &Recipe{
		Name:             "edge-ce-budget",
		Scope:            ScopeEdge,
		Methods:          []Method{MethodBM25},
		Reranker:         RerankerCrossEncoder,
		Limit:            limit,
		RerankerMinScore: minScore,
	}
}

const (
	nodeCERecipeLimit    = 10
	nodeCERecipeMinScore = 0
)

// nodeCERecipe builds a BM25-only node cross-encoder recipe.
func nodeCERecipe() *Recipe {
	return &Recipe{
		Name:             "node-ce-budget",
		Scope:            ScopeNode,
		Methods:          []Method{MethodBM25},
		Reranker:         RerankerCrossEncoder,
		Limit:            nodeCERecipeLimit,
		RerankerMinScore: nodeCERecipeMinScore,
	}
}

// scriptedEdgeScore is the uniform reranker score scriptEdges assigns.
const scriptedEdgeScore = 0.9

// scriptEdges seeds n edges with the given fact texts in BM25 rank order
// and gives every fact the same reranker score.
func scriptEdges(env *searchEnv, facts []string) []string {
	uuids := make([]string, len(facts))
	candidates := make([]Candidate, len(facts))
	for i, fact := range facts {
		uuids[i] = fmt.Sprintf("edge-%02d", i)
		candidates[i] = Candidate{UUID: uuids[i]}
		env.reader.edges[uuids[i]] = models.EntityEdge{UUID: uuids[i], Fact: fact}
		env.reranker.scores[fact] = scriptedEdgeScore
	}
	env.edge.responses[MethodBM25] = candidates
	return uuids
}

// rerankedTexts returns the passages of the single reranker call.
func rerankedTexts(t *testing.T, env *searchEnv) []string {
	t.Helper()
	calls := env.reranker.allCalls()
	require.Len(t, calls, 1, "the cross-encoder stage must run exactly once")
	return calls[0].texts
}

// The RRF seed pool is fused with a zero minimum; the configured
// RerankerMinScore is a reranker-score floor applied AFTER reranking, not
// a seed filter on the 0..2 RRF scale. At floor 0.5 the old dual-unit use
// collapsed this six-candidate pool to two.
func TestEdgeCrossEncoderSeedFloorDecoupled(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	facts := []string{"fact one", "fact two", "fact three", "fact four", "fact five", "fact six"}
	scriptEdges(env, facts)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0.5)})
	require.NoError(t, err)
	assert.Len(t, res.Edges, 6, "floor 0.5 must not shrink the RRF-seeded pool")
	assert.Equal(t, facts, rerankedTexts(t, env), "every seeded candidate reaches the reranker in seed order")
}

// The floor still applies to reranker scores: candidates below it drop
// out after reranking, with their scores.
func TestEdgeCrossEncoderFloorAppliesPostRerank(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	facts := []string{"high one", "high two", "high three", "low one", "low two", "low three"}
	scriptEdges(env, facts)
	for _, fact := range []string{"low one", "low two", "low three"} {
		env.reranker.scores[fact] = 0.2
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0.5)})
	require.NoError(t, err)
	require.Len(t, res.Edges, 3)
	for _, edge := range res.Edges {
		assert.Contains(t, edge.Fact, "high")
	}
	for _, score := range res.EdgeScores {
		assert.Equal(t, 0.9, score)
	}
}

// Long documents admit fewer candidates under the rune budget. Five
// 1000-rune facts plus a 1-rune query leave room for exactly four.
func TestRerankDocumentsRuneBudgetAdmission(t *testing.T) {
	t.Parallel()
	documents := make([]string, 5)
	for i := range documents {
		documents[i] = fmt.Sprintf("%04d%s", i, strings.Repeat("a", 996))
	}
	admitted, dropped := admitRerankDocuments("q", documents, 5000)
	assert.Equal(t, documents[:4], admitted)
	assert.True(t, dropped)
}

// Short documents admit more candidates, up to the hard cap of 30.
func TestEdgeCrossEncoderHardCap(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	facts := make([]string, 35)
	for i := range facts {
		facts[i] = fmt.Sprintf("fact %02d", i)
	}
	scriptEdges(env, facts)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(40, 0)})
	require.NoError(t, err)
	assert.Equal(t, facts[:30], rerankedTexts(t, env), "the hard cap stops admission at 30 documents")
	assert.Len(t, res.Edges, 30)
}

// The always-at-least-one guarantee admits a single oversized top
// document even when it exceeds the whole budget: never an error, never
// an empty result.
func TestRerankDocumentsAlwaysAdmitsTopOversized(t *testing.T) {
	t.Parallel()
	oversized := strings.Repeat("b", 5000)
	admitted, dropped := admitRerankDocuments("q", []string{oversized, "small fact"}, 5000)
	assert.Equal(t, []string{oversized}, admitted)
	assert.True(t, dropped)
}

// Admission is PREFIX-STOP in seed order: the first candidate that would
// exceed the budget stops the window; a later smaller candidate is never
// skipped ahead to.
func TestRerankDocumentsPrefixStop(t *testing.T) {
	t.Parallel()
	documents := []string{strings.Repeat("c", 2000), strings.Repeat("d", 3000), strings.Repeat("e", 100)}
	admitted, dropped := admitRerankDocuments("q", documents, 5000)
	assert.Equal(t, documents[:1], admitted, "a smaller later document must not skip ahead")
	assert.True(t, dropped)
}

// Duplicate fact texts collapse before admission, retaining the last UUID.
func TestEdgeCrossEncoderDedupBeforeAdmission(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	shared := strings.Repeat("f", 2000)
	middle := strings.Repeat("g", 1400)
	tail := strings.Repeat("h", 2000)
	uuids := scriptEdges(env, []string{shared, shared, middle, tail})

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, []string{shared, middle, tail}, rerankedTexts(t, env))
	require.Len(t, res.Edges, 3)
	assert.Equal(t, []string{uuids[1], uuids[2], uuids[3]}, []string{res.Edges[0].UUID, res.Edges[1].UUID, res.Edges[2].UUID},
		"the shared text maps to the last UUID that carried it")
}

// The query's runes are counted once against the budget.
func TestRerankDocumentsQueryRunesCountedOnce(t *testing.T) {
	t.Parallel()
	documents := []string{strings.Repeat("i", 400), strings.Repeat("j", 200)}
	admitted, dropped := admitRerankDocuments(strings.Repeat("q", 4500), documents, 5000)
	assert.Equal(t, documents[:1], admitted)
	assert.True(t, dropped)
}

// The budget counts runes, not bytes: multibyte text must not shrink the
// window below its rune measure.
func TestRerankDocumentsCountsRunesNotBytes(t *testing.T) {
	t.Parallel()
	documents := []string{strings.Repeat("ж", 1000), strings.Repeat("з", 1000)}
	admitted, dropped := admitRerankDocuments("q", documents, 2500)
	assert.Equal(t, documents, admitted, "2000 runes fit although they encode as 4000 bytes")
	assert.False(t, dropped)
}

// Node rerank documents include nonblank summaries and retain name-only
// passages for nodes with missing or whitespace-only summaries.
func TestNodeCrossEncoderDocumentsNameSummary(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("n-1", "n-2", "n-3")
	env.reader.nodes["n-1"] = models.EntityNode{UUID: "n-1", Name: "Ada", Summary: "first entity"}
	env.reader.nodes["n-2"] = models.EntityNode{UUID: "n-2", Name: "Belle"}
	env.reader.nodes["n-3"] = models.EntityNode{UUID: "n-3", Name: "Cleo", Summary: "   "}
	for _, name := range []string{"Ada\nfirst entity", "Belle", "Cleo"} {
		env.reranker.scores[name] = 0.9
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe()})
	require.NoError(t, err)
	assert.Equal(t, []string{"Ada\nfirst entity", "Belle", "Cleo"}, rerankedTexts(t, env),
		"the documents include summaries only when they contain text")
	require.Len(t, res.Nodes, 3)
}

// Distinct summaries preserve same-name nodes, while identical complete
// documents retain the existing last-UUID mapping.
func TestNodeCrossEncoderDedupByDocument(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("n-1", "n-2", "n-3")
	env.reader.nodes["n-1"] = models.EntityNode{UUID: "n-1", Name: "Ada", Summary: "shared summary"}
	env.reader.nodes["n-2"] = models.EntityNode{UUID: "n-2", Name: "Ada", Summary: "different summary"}
	env.reader.nodes["n-3"] = models.EntityNode{UUID: "n-3", Name: "Ada", Summary: "shared summary"}
	env.reranker.scores["Ada\nshared summary"] = 0.8
	env.reranker.scores["Ada\ndifferent summary"] = 0.9

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe()})
	require.NoError(t, err)
	assert.Equal(t, []string{"Ada\nshared summary", "Ada\ndifferent summary"}, rerankedTexts(t, env))
	require.Len(t, res.Nodes, 2)
	assert.Equal(t, []string{"n-2", "n-3"}, nodeUUIDs(res.Nodes))
	assert.Equal(t, []float64{0.9, 0.8}, res.NodeScores)
}

// The node branch gains RRF seeding; the rerank window follows the
// fused order, not the first-seen candidate order.
func TestNodeCrossEncoderRRFSeeding(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("n-1", "n-2")
	env.node.responses[MethodCosineSimilarity] = candidatesOf("n-2", "n-3")
	for _, id := range []string{"n-1", "n-2", "n-3"} {
		env.reader.nodes[id] = models.EntityNode{UUID: id, Name: id}
		env.reranker.scores[id] = 0.9
	}
	recipe := nodeCERecipe()
	recipe.Methods = []Method{MethodBM25, MethodCosineSimilarity}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe})
	require.NoError(t, err)
	// Fused scores: n-2 = 0.5+1 = 1.5, n-1 = 1, n-3 = 0.5. Equal reranker
	// scores keep the seeded order through the stable sort.
	assert.Equal(t, []string{"n-2", "n-1", "n-3"}, rerankedTexts(t, env))
	require.Len(t, res.Nodes, 3)
	assert.Equal(t, []string{"n-2", "n-1", "n-3"}, nodeUUIDs(res.Nodes))
}

// With the rune budget disabled, long summaries do not restrict admission.
func TestNodeCrossEncoderLongSummaryAdmission(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	candidates := make([]Candidate, 5)
	for i := range candidates {
		id := fmt.Sprintf("n-%d", i)
		candidates[i] = Candidate{UUID: id}
		// Name, separator and summary form a 1000-rune document.
		name := fmt.Sprintf("n%03d", i)
		summary := strings.Repeat("ж", 995)
		env.reader.nodes[id] = models.EntityNode{UUID: id, Name: name, Summary: summary}
		env.reranker.scores[name+"\n"+summary] = 0.9
	}
	env.node.responses[MethodBM25] = candidates

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe()})
	require.NoError(t, err)
	texts := rerankedTexts(t, env)
	require.Len(t, texts, 5)
	assert.True(t, slices.IsSortedFunc(texts, func(a, b string) int { return strings.Compare(a, b) }),
		"the admitted prefix keeps seed order")
	assert.Len(t, res.Nodes, 5)
}

func TestRerankDocumentsUnicodeBudgetBoundary(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name       string
		queryRunes int
		wantCount  int
		wantDrop   bool
	}{
		{name: "exact budget", queryRunes: 1000, wantCount: 2},
		{name: "query pushes second document over", queryRunes: 1001, wantCount: 1, wantDrop: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			documents := []string{strings.Repeat("ж", 2000), strings.Repeat("я", 2000)}
			admitted, dropped := admitRerankDocuments(strings.Repeat("ю", tt.queryRunes), documents, 5000)
			assert.Equal(t, documents[:tt.wantCount], admitted)
			assert.Equal(t, tt.wantDrop, dropped)
		})
	}
}

func episodeCERecipe(limit int, minScore float64) *Recipe {
	return &Recipe{
		Name:             "episode-ce-floor",
		Scope:            ScopeEpisode,
		Methods:          []Method{MethodBM25},
		Reranker:         RerankerCrossEncoder,
		Limit:            limit,
		RerankerMinScore: minScore,
	}
}

func scriptEpisodes(env *searchEnv, ids, contents []string, scores []float64) {
	candidates := make([]Candidate, len(ids))
	for i, id := range ids {
		candidates[i] = Candidate{UUID: id}
		env.reader.episodes[id] = models.EpisodicNode{UUID: id, Content: contents[i]}
		env.reranker.scores[contents[i]] = scores[i]
	}
	env.episode.response = candidates
}

// The episode cross-encoder seeds RRF at zero and applies the configured
// floor only to cross-encoder scores: a positive floor above a seed score
// must not exclude the candidate before the reranker sees it.
func TestEpisodeCrossEncoderFloorAppliesToModelScores(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, failingEmbedder(t))
	ids := []string{"ep-0", "ep-1", "ep-2"}
	contents := []string{"passage zero", "passage one", "passage two"}
	scriptEpisodes(env, ids, contents, []float64{0.9, 0.9, 0.2})

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: episodeCERecipe(10, 0.75)})
	require.NoError(t, err)
	assert.Equal(t, contents, rerankedTexts(t, env), "every seeded passage reaches the reranker in RRF seed order")
	assert.Equal(t, []string{"ep-0", "ep-1"}, episodeUUIDs(res.Episodes))
	assert.Equal(t, []float64{0.9, 0.9}, res.EpisodeScores)
}

// A zero floor keeps zero-score model results, content dedup retains the
// last UUID, and passage order follows the RRF seed.
func TestEpisodeCrossEncoderSeedOrderDedupZeroFloor(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, failingEmbedder(t))
	ids := []string{"ep-0", "ep-1", "ep-2"}
	contents := []string{"duplicate content", "duplicate content", "other content"}
	scriptEpisodes(env, ids, contents, []float64{0.4, 0.4, 0.0})

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: episodeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, []string{"duplicate content", "other content"}, rerankedTexts(t, env))
	assert.Equal(t, []string{"ep-1", "ep-2"}, episodeUUIDs(res.Episodes))
	assert.Equal(t, []float64{0.4, 0.0}, res.EpisodeScores)
}

// Pure RRF keeps applying the recipe floor to fused reciprocal-rank scores.
func TestEpisodeRRFKeepsFusionFloor(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, failingEmbedder(t))
	ids := []string{"rrf-0", "rrf-1", "rrf-2"}
	scriptEpisodes(env, ids, ids, []float64{1, 1, 1})
	recipe := &Recipe{
		Name: "episode-rrf-floor", Scope: ScopeEpisode,
		Methods: []Method{MethodBM25}, Reranker: RerankerRRF,
		Limit: 10, RerankerMinScore: 0.75,
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe})
	require.NoError(t, err)
	assert.Equal(t, []string{"rrf-0"}, episodeUUIDs(res.Episodes))
	assert.Equal(t, []float64{1}, res.EpisodeScores)
}

// A combined recipe's top-level floor reaches the episode cross-encoder
// as a model-score floor, not a seed filter; its sub-recipe floor is
// ignored on the combined path.
func TestCombinedRecipeEpisodeCrossEncoderPostRerankFloor(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, failingEmbedder(t))
	ids := []string{"cep-0", "cep-1", "cep-2"}
	contents := []string{"combined zero", "combined one", "combined two"}
	scriptEpisodes(env, ids, contents, []float64{0.9, 0.9, 0.2})
	combined := &CombinedRecipe{
		Name: "combined-episode-ce-floor",
		Episode: &Recipe{
			Name: "combined-episode", Scope: ScopeEpisode,
			Methods: []Method{MethodBM25}, Reranker: RerankerCrossEncoder,
			Limit: 99, RerankerMinScore: 0,
		},
		Limit:            10,
		RerankerMinScore: 0.75,
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Combined: combined})
	require.NoError(t, err)
	assert.Equal(t, contents, rerankedTexts(t, env))
	assert.Equal(t, []string{"cep-0", "cep-1"}, episodeUUIDs(res.Episodes))
	assert.Equal(t, []float64{0.9, 0.9}, res.EpisodeScores)
}

func TestCrossEncoderZeroRuneBudget(t *testing.T) {
	t.Parallel()
	for _, count := range []int{2, 30, 31} {
		t.Run(fmt.Sprint(count), func(t *testing.T) {
			t.Parallel()
			env := newSearchEnv(t, defaultEmbedder())
			facts := make([]string, count)
			for i := range facts {
				facts[i] = fmt.Sprintf("%02d%s", i, strings.Repeat("ж", 6000))
			}
			scriptEdges(env, facts)
			res, err := Entry(t.Context(), env.deps, SearchInput{Query: strings.Repeat("ю", 6000), Recipe: edgeCERecipe(40, 0)})
			require.NoError(t, err)
			require.Equal(t, min(count, 30), len(rerankedTexts(t, env)))
			assert.Equal(t, count > 30, res.RerankTruncated)
		})
	}
}
