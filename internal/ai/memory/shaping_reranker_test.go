package memory

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/pkg/config"
)

// rerankerEnabledConfig returns the shipped search defaults with the
// derived enablement carrier set, as wiring does when a reranker resolved.
func rerankerEnabledConfig(minScore *float64) config.GraphMemorySearchConfig {
	cfg := shapingTestConfig()
	cfg.RerankerEnabled = true
	cfg.RerankerMinScore = minScore
	return cfg
}

// currentEdges builds n ranked edges that are current at any clock.
func currentEdges(n int) []models.EntityEdge {
	edges := make([]models.EntityEdge, n)
	for i := range edges {
		edges[i] = models.EntityEdge{
			UUID:           fmt.Sprintf("edge-%02d", i),
			Fact:           fmt.Sprintf("fact %02d", i),
			SourceNodeUUID: "src-uuid",
			TargetNodeUUID: "tgt-uuid",
		}
	}
	return edges
}

func TestSearchNodesRerankerRecipeSwap(t *testing.T) {
	clock := shapingClock()

	t.Run("enabled swaps reranker and maps the floor", func(t *testing.T) {
		cfg := rerankerEnabledConfig(new(0.001))
		cfg.NodeMinCosineScore = new(0.6)
		cfg.NodeMinBM25Score = 1.0
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		_, err := shaper.SearchNodes(t.Context(), "42", "who is ada")
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		recipe := port.searchInputs[0].Recipe
		require.NotNil(t, recipe)
		assert.Equal(t, search.RerankerCrossEncoder, recipe.Reranker)
		assert.Equal(t, 0.001, recipe.RerankerMinScore)
		// Methods, limit, and the cosine/BM25 floors are untouched.
		assert.Equal(t, []search.Method{search.MethodBM25, search.MethodCosineSimilarity}, recipe.Methods)
		assert.Equal(t, cfg.NodeCap, recipe.Limit)
		assert.Equal(t, 0.6, recipe.MinScore)
		assert.Equal(t, 1.0, recipe.BM25MinScore)
		// The package builtins stay unmodified.
		assert.Equal(t, search.RerankerRRF, search.NodeHybridRRF.Reranker)
		assert.Equal(t, search.RerankerRRF, search.EdgeHybridRRF.Reranker)
	})

	t.Run("enabled with omitted floor maps zero", func(t *testing.T) {
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, rerankerEnabledConfig(nil), func() time.Time { return clock }, nil)

		_, err := shaper.SearchNodes(t.Context(), "42", "q")
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		assert.Equal(t, search.RerankerCrossEncoder, port.searchInputs[0].Recipe.Reranker)
		assert.Equal(t, float64(0), port.searchInputs[0].Recipe.RerankerMinScore)
	})

	t.Run("disabled keeps the RRF recipe", func(t *testing.T) {
		cfg := shapingTestConfig()
		cfg.RerankerMinScore = new(0.001) // set but ignored while disabled
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		_, err := shaper.SearchNodes(t.Context(), "42", "q")
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		assert.Equal(t, search.RerankerRRF, port.searchInputs[0].Recipe.Reranker)
		assert.Equal(t, float64(0), port.searchInputs[0].Recipe.RerankerMinScore)
	})
}

func TestSearchFactsRerankerRecipeSwap(t *testing.T) {
	clock := shapingClock()

	t.Run("enabled swaps reranker and maps the floor", func(t *testing.T) {
		cfg := rerankerEnabledConfig(new(0.25))
		cfg.FactsMinCosineScore = new(0.6)
		cfg.FactsMinBM25Score = 1.0
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		_, err := shaper.SearchMemoryFacts(t.Context(), "42", "facts", nil)
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		recipe := port.searchInputs[0].Recipe
		require.NotNil(t, recipe)
		assert.Equal(t, search.RerankerCrossEncoder, recipe.Reranker)
		assert.Equal(t, 0.25, recipe.RerankerMinScore)
		assert.Equal(t, []search.Method{search.MethodBM25, search.MethodCosineSimilarity}, recipe.Methods)
		assert.Equal(t, cfg.FactsCap*cfg.OverfetchFactor, recipe.Limit)
		assert.Equal(t, 0.6, recipe.MinScore)
		assert.Equal(t, 1.0, recipe.BM25MinScore)
	})

	t.Run("disabled keeps the RRF recipe", func(t *testing.T) {
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, shapingTestConfig(), func() time.Time { return clock }, nil)

		_, err := shaper.SearchMemoryFacts(t.Context(), "42", "facts", nil)
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		assert.Equal(t, search.RerankerRRF, port.searchInputs[0].Recipe.Reranker)
		assert.Equal(t, float64(0), port.searchInputs[0].Recipe.RerankerMinScore)
	})
}

// TestSearchDisabledRerankerPathMatchesDefaultRecipe pins the disabled path
// at the composition seam: with the derived carrier unset, a configured
// reranker floor is ignored and each tool's recipe is the corresponding
// builtin RRF clone, differing only in the per-tool limit and any explicitly
// configured admission floors. Rerank composition stays inert; what still
// changes on this path (embedding document composition) is not observable in
// the search input.
func TestSearchDisabledRerankerPathMatchesDefaultRecipe(t *testing.T) {
	clock := shapingClock()
	cfg := shapingTestConfig()
	cfg.RerankerMinScore = new(0.001) // set but ignored while the carrier is unset
	wantMethods := []search.Method{search.MethodBM25, search.MethodCosineSimilarity}

	t.Run("node search", func(t *testing.T) {
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		_, err := shaper.SearchNodes(t.Context(), "42", "q")
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		recipe := port.searchInputs[0].Recipe
		require.NotNil(t, recipe)
		assert.Equal(t, "node-hybrid-search-rrf", recipe.Name)
		assert.Equal(t, search.ScopeNode, recipe.Scope)
		assert.Equal(t, wantMethods, recipe.Methods)
		assert.Equal(t, search.RerankerRRF, recipe.Reranker)
		assert.Equal(t, float64(0), recipe.RerankerMinScore)
		assert.Equal(t, cfg.NodeCap, recipe.Limit)
	})

	t.Run("fact search", func(t *testing.T) {
		port := &fakeSearchPort{}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		_, err := shaper.SearchMemoryFacts(t.Context(), "42", "q", nil)
		require.NoError(t, err)
		require.Len(t, port.searchInputs, 1)
		recipe := port.searchInputs[0].Recipe
		require.NotNil(t, recipe)
		assert.Equal(t, "edge-hybrid-search-rrf", recipe.Name)
		assert.Equal(t, search.ScopeEdge, recipe.Scope)
		assert.Equal(t, wantMethods, recipe.Methods)
		assert.Equal(t, search.RerankerRRF, recipe.Reranker)
		assert.Equal(t, float64(0), recipe.RerankerMinScore)
		assert.Equal(t, cfg.FactsCap*cfg.OverfetchFactor, recipe.Limit)
	})
}

// With the reranker enabled, scan_limited follows the engine-set
// RerankTruncated flag, not the legacy window-count comparison.
func TestSearchFactsScanLimitedUsesRerankTruncatedWhenEnabled(t *testing.T) {
	cfg := rerankerEnabledConfig(nil)
	clock := shapingClock()

	t.Run("truncated window with few survivors is scan limited", func(t *testing.T) {
		port := &fakeSearchPort{edges: currentEdges(2), rerankTruncated: true}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "42", "facts", nil)
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.True(t, env.ScanLimited, "the engine reported a truncated rerank window")
	})

	t.Run("all fit and survive is not scan limited even at full count", func(t *testing.T) {
		port := &fakeSearchPort{edges: currentEdges(cfg.FactsCap * cfg.OverfetchFactor), rerankTruncated: false}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "42", "facts", nil)
		require.NoError(t, err)
		env := decodeFacts(t, out)
		assert.False(t, env.ScanLimited, "a full count alone no longer implies scan limitation under rerank")
	})
}

// The disabled path keeps today's count comparison byte-identical: the
// engine flag is ignored entirely.
func TestSearchFactsScanLimitedLegacyWhenDisabled(t *testing.T) {
	cfg := shapingTestConfig()
	clock := shapingClock()

	t.Run("full window is scan limited", func(t *testing.T) {
		port := &fakeSearchPort{edges: currentEdges(cfg.FactsCap * cfg.OverfetchFactor)}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "42", "facts", nil)
		require.NoError(t, err)
		assert.True(t, decodeFacts(t, out).ScanLimited)
	})

	t.Run("below the window is not scan limited and the flag is ignored", func(t *testing.T) {
		port := &fakeSearchPort{edges: currentEdges(2), rerankTruncated: true}
		shaper := NewSearchShaper(port, cfg, func() time.Time { return clock }, nil)

		out, err := shaper.SearchMemoryFacts(t.Context(), "42", "facts", nil)
		require.NoError(t, err)
		assert.False(t, decodeFacts(t, out).ScanLimited, "the disabled path never reads RerankTruncated")
	})
}

// The observer binding is unaffected by the reranker swap.
func TestSearchRerankerKeepsObserverBinding(t *testing.T) {
	clock := shapingClock()
	var recorded []search.ScoreObservation
	recorder := func(_, _ string, observation search.ScoreObservation) {
		recorded = append(recorded, observation)
	}
	port := &fakeSearchPort{}
	shaper := NewSearchShaper(port, rerankerEnabledConfig(nil), func() time.Time { return clock }, recorder)

	_, err := shaper.SearchNodes(t.Context(), "42", "q")
	require.NoError(t, err)
	require.Len(t, port.searchInputs, 1)
	require.NotNil(t, port.searchInputs[0].Observer, "the enabled path still binds the observer")
	port.searchInputs[0].Observer(search.ScoreObservation{Method: search.MethodBM25, Count: 3})
	require.Len(t, recorded, 1)
	assert.Equal(t, 3, recorded[0].Count)
}
