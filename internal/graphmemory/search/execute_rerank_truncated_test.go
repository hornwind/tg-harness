package search

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// RerankTruncated is engine-set. Budget or cap admission that drops
// candidates sets it; a reranker floor that filters a fully admitted
// window sets it; a window where every candidate fit and survived leaves
// it false.

func TestRerankTruncatedEdgeBudgetDrop(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	facts := make([]string, 5)
	for i := range facts {
		facts[i] = strings.Repeat(string(rune('a'+i)), 1000)
	}
	scriptEdges(env, facts, 0.9)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.True(t, res.RerankTruncated, "budget admission dropped candidates")
}

func TestRerankTruncatedEdgeFloorFilteredFullWindow(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	scriptEdges(env, []string{"keep me", "drop me"}, 0.9)
	env.reranker.scores["drop me"] = 0.1

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0.5)})
	require.NoError(t, err)
	require.Len(t, res.Edges, 1)
	assert.True(t, res.RerankTruncated, "the floor filtered a fully admitted window")
}

func TestRerankTruncatedEdgeAllFitAndSurvive(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	scriptEdges(env, []string{"fact one", "fact two"}, 0.9)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0.5)})
	require.NoError(t, err)
	require.Len(t, res.Edges, 2)
	assert.False(t, res.RerankTruncated, "every candidate fit and survived")
}

func TestRerankTruncatedEdgeOversizedTopSurvives(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	scriptEdges(env, []string{strings.Repeat("x", 5000)}, 0.9)

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	require.Len(t, res.Edges, 1)
	assert.False(t, res.RerankTruncated, "the only candidate was admitted and survived")
}

func TestRerankTruncatedNodeBudgetDrop(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	candidates := make([]Candidate, 5)
	for i := range candidates {
		id := string(rune('a' + i))
		candidates[i] = Candidate{UUID: id}
		name := id + strings.Repeat("s", 1000)
		env.reader.nodes[id] = models.EntityNode{UUID: id, Name: name}
		env.reranker.scores[name] = 0.9
	}
	env.node.responses[MethodBM25] = candidates

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.True(t, res.RerankTruncated, "node budget admission dropped candidates")
}

func TestRerankTruncatedNodeAllFitAndSurvive(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("n-1", "n-2")
	for _, id := range []string{"n-1", "n-2"} {
		env.reader.nodes[id] = models.EntityNode{UUID: id, Name: id}
		env.reranker.scores[id] = 0.9
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe(10, 0)})
	require.NoError(t, err)
	require.Len(t, res.Nodes, 2)
	assert.False(t, res.RerankTruncated)
}

// Without a cross-encoder recipe the flag stays false: the disabled path
// keeps its legacy count comparison in the shaper.
func TestRerankTruncatedFalseWithoutCrossEncoder(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.edge.responses[MethodBM25] = candidatesOf("e-1", "e-2")
	for _, id := range []string{"e-1", "e-2"} {
		env.reader.edges[id] = models.EntityEdge{UUID: id, Fact: id}
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &EdgeHybridRRF})
	require.NoError(t, err)
	assert.False(t, res.RerankTruncated)
}
