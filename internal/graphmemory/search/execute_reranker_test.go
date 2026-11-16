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
// 1000-rune facts plus a 1-rune query leave room for exactly three.
func TestEdgeCrossEncoderRuneBudgetAdmission(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	facts := make([]string, 5)
	for i := range facts {
		facts[i] = fmt.Sprintf("%04d%s", i, strings.Repeat("a", 996))
	}
	scriptEdges(env, facts)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, facts[:3], rerankedTexts(t, env), "the budget admits a prefix of the seed order")
	assert.Len(t, res.Edges, 3)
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
func TestEdgeCrossEncoderAlwaysAdmitsTopOversized(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	oversized := strings.Repeat("b", 5000)
	scriptEdges(env, []string{oversized, "small fact"})

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, []string{oversized}, rerankedTexts(t, env))
	require.Len(t, res.Edges, 1)
	assert.Equal(t, "edge-00", res.Edges[0].UUID)
}

// Admission is PREFIX-STOP in seed order: the first candidate that would
// exceed the budget stops the window; a later smaller candidate is never
// skipped ahead to.
func TestEdgeCrossEncoderPrefixStop(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	facts := []string{
		strings.Repeat("c", 2000),
		strings.Repeat("d", 2000),
		strings.Repeat("e", 100),
	}
	scriptEdges(env, facts)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, facts[:1], rerankedTexts(t, env), "the third document must not skip ahead of the budget-exceeding second")
	assert.Len(t, res.Edges, 1)
}

// Dedup precedes budget counting: duplicate fact texts collapse before
// runes are counted, so a repeated long fact does not consume the budget
// twice. The dedup keeps the LAST UUID for a shared text (pinned quirk).
func TestEdgeCrossEncoderDedupBeforeBudget(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	shared := strings.Repeat("f", 2000)
	middle := strings.Repeat("g", 1400)
	tail := strings.Repeat("h", 2000)
	uuids := scriptEdges(env, []string{shared, shared, middle, tail})

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, []string{shared, middle}, rerankedTexts(t, env),
		"the duplicate must not consume budget; the window stops before the third distinct fact")
	require.Len(t, res.Edges, 2)
	assert.Equal(t, []string{uuids[1], uuids[2]}, []string{res.Edges[0].UUID, res.Edges[1].UUID},
		"the shared text maps to the last UUID that carried it")
}

// The query's runes are counted once against the budget.
func TestEdgeCrossEncoderQueryRunesCountedOnce(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	facts := []string{strings.Repeat("i", 400), strings.Repeat("j", 200)}
	scriptEdges(env, facts)
	query := strings.Repeat("q", 3000)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: query, Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, facts[:1], rerankedTexts(t, env), "3000 query runes leave room for only the 400-rune fact")
	assert.Len(t, res.Edges, 1)
}

// The budget counts runes, not bytes: multibyte text must not shrink the
// window below its rune measure.
func TestEdgeCrossEncoderCountsRunesNotBytes(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	facts := []string{strings.Repeat("ж", 1000), strings.Repeat("з", 1000)}
	scriptEdges(env, facts)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, facts, rerankedTexts(t, env), "2000 runes fit the budget even though they encode as 4000 bytes")
	assert.Len(t, res.Edges, 2)
}

// Node rerank documents are the name alone: a summary, including a
// whitespace-only one, never reaches the cross-encoder.
func TestNodeCrossEncoderDocumentsNameSummary(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("n-1", "n-2", "n-3")
	env.reader.nodes["n-1"] = models.EntityNode{UUID: "n-1", Name: "Ada", Summary: "first entity"}
	env.reader.nodes["n-2"] = models.EntityNode{UUID: "n-2", Name: "Belle"}
	env.reader.nodes["n-3"] = models.EntityNode{UUID: "n-3", Name: "Cleo", Summary: "   "}
	for _, name := range []string{"Ada", "Belle", "Cleo"} {
		env.reranker.scores[name] = 0.9
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe()})
	require.NoError(t, err)
	assert.Equal(t, []string{"Ada", "Belle", "Cleo"}, rerankedTexts(t, env),
		"the documents are names only, never names joined with summaries")
	require.Len(t, res.Nodes, 3)
}

// Node documents dedup by the name alone, keeping the last UUID for a
// shared name; differing summaries do not make distinct documents.
func TestNodeCrossEncoderDedupByDocument(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("n-1", "n-2")
	env.reader.nodes["n-1"] = models.EntityNode{UUID: "n-1", Name: "Ada", Summary: "shared summary"}
	env.reader.nodes["n-2"] = models.EntityNode{UUID: "n-2", Name: "Ada", Summary: "different summary"}
	env.reranker.scores["Ada"] = 0.9

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe()})
	require.NoError(t, err)
	assert.Equal(t, []string{"Ada"}, rerankedTexts(t, env))
	require.Len(t, res.Nodes, 1)
	assert.Equal(t, "n-2", res.Nodes[0].UUID)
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

// The node branch applies the same rune budget to name-only documents.
func TestNodeCrossEncoderRuneBudgetAdmission(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	candidates := make([]Candidate, 5)
	for i := range candidates {
		id := fmt.Sprintf("n-%d", i)
		candidates[i] = Candidate{UUID: id}
		// A name-only document of 1000 runes.
		name := fmt.Sprintf("n%03d%s", i, strings.Repeat("s", 996))
		env.reader.nodes[id] = models.EntityNode{UUID: id, Name: name}
		env.reranker.scores[name] = 0.9
	}
	env.node.responses[MethodBM25] = candidates

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe()})
	require.NoError(t, err)
	texts := rerankedTexts(t, env)
	require.Len(t, texts, 3, "the budget admits three 1000-rune node documents")
	assert.True(t, slices.IsSortedFunc(texts, func(a, b string) int { return strings.Compare(a, b) }),
		"the admitted prefix keeps seed order")
	assert.Len(t, res.Nodes, 3)
}
