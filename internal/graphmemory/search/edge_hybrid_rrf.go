// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

// EdgeHybridRRF is the ingestion-required edge recipe: BM25 fulltext plus
// cosine similarity, fused with RRF. The upstream recipe definition
// carries only the method set and reranker (search_config_recipes.py:
// 110-116); limit 10 = DEFAULT_SEARCH_LIMIT (search_config.py:26) and
// min score 0.6 = DEFAULT_MIN_SCORE (search_utils.py:65).
var EdgeHybridRRF = Recipe{
	Name:     "edge-hybrid-search-rrf",
	Scope:    ScopeEdge,
	Methods:  []Method{MethodBM25, MethodCosineSimilarity},
	Reranker: RerankerRRF,
	Limit:    10,
	MinScore: 0.6,
}
