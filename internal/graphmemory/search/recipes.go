// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

// The full pinned recipe set as immutable values: 16 total (EDGE x5,
// NODE x5, COMBINED x3, COMMUNITY x3). Limits and thresholds mirror the
// upstream configuration exactly - limit 10 is DEFAULT_SEARCH_LIMIT
// (search_config.py:26), the community cross-encoder override 3 and the
// explicit cross-encoder limits of 10 come from the recipe definitions
// themselves, and the similarity minimum 0.6 is DEFAULT_MIN_SCORE
// (search_utils.py:65). The exported values are shared by every caller:
// customize per call by cloning (Recipe.Clone / CombinedRecipe.Clone),
// never by mutating a builtin or a shallow copy of one. EDGE_HYBRID_SEARCH_RRF is NOT here: it is the
// value defined in edge_hybrid_rrf.go and is consumed directly (Go has
// no package-level var aliases; redeclaring it would create a second,
// divergent value).
var (
	CombinedHybridRRF = CombinedRecipe{
		Name: "combined-hybrid-search-rrf",
		Edge: &Recipe{
			Name:     "combined-hybrid-search-rrf-edge",
			Scope:    ScopeEdge,
			Methods:  []Method{MethodBM25, MethodCosineSimilarity},
			Reranker: RerankerRRF,
			MinScore: 0.6,
		},
		Node: &Recipe{
			Name:     "combined-hybrid-search-rrf-node",
			Scope:    ScopeNode,
			Methods:  []Method{MethodBM25, MethodCosineSimilarity},
			Reranker: RerankerRRF,
			MinScore: 0.6,
		},
		Episode: &Recipe{
			Name:     "combined-hybrid-search-rrf-episode",
			Scope:    ScopeEpisode,
			Methods:  []Method{MethodBM25},
			Reranker: RerankerRRF,
			MinScore: 0.6,
		},
		Community: &Recipe{
			Name:     "combined-hybrid-search-rrf-community",
			Scope:    ScopeCommunity,
			Methods:  []Method{MethodBM25, MethodCosineSimilarity},
			Reranker: RerankerRRF,
			MinScore: 0.6,
		},
		Limit:            10,
		RerankerMinScore: 0,
	}

	// CombinedHybridMMR overrides the MMR lambda to 1 on the edge, node
	// and community scopes while the episode scope stays on RRF with the
	// default lambda (search_config_recipes.py:56-78).
	CombinedHybridMMR = CombinedRecipe{
		Name: "combined-hybrid-search-mmr",
		Edge: &Recipe{
			Name:      "combined-hybrid-search-mmr-edge",
			Scope:     ScopeEdge,
			Methods:   []Method{MethodBM25, MethodCosineSimilarity},
			Reranker:  RerankerMMR,
			MinScore:  0.6,
			MMRLambda: 1,
		},
		Node: &Recipe{
			Name:      "combined-hybrid-search-mmr-node",
			Scope:     ScopeNode,
			Methods:   []Method{MethodBM25, MethodCosineSimilarity},
			Reranker:  RerankerMMR,
			MinScore:  0.6,
			MMRLambda: 1,
		},
		Episode: &Recipe{
			Name:     "combined-hybrid-search-mmr-episode",
			Scope:    ScopeEpisode,
			Methods:  []Method{MethodBM25},
			Reranker: RerankerRRF,
			MinScore: 0.6,
		},
		Community: &Recipe{
			Name:      "combined-hybrid-search-mmr-community",
			Scope:     ScopeCommunity,
			Methods:   []Method{MethodBM25, MethodCosineSimilarity},
			Reranker:  RerankerMMR,
			MinScore:  0.6,
			MMRLambda: 1,
		},
		Limit:            10,
		RerankerMinScore: 0,
	}

	// CombinedHybridCrossEncoder adds the breadth-first method to the
	// edge and node scopes; the episode scope reranks raw episode content
	// over fulltext alone and the community scope stays on its two
	// methods (search_config_recipes.py:81-108).
	CombinedHybridCrossEncoder = CombinedRecipe{
		Name: "combined-hybrid-search-cross-encoder",
		Edge: &Recipe{
			Name:     "combined-hybrid-search-cross-encoder-edge",
			Scope:    ScopeEdge,
			Methods:  []Method{MethodBM25, MethodCosineSimilarity, MethodBFS},
			Reranker: RerankerCrossEncoder,
			MinScore: 0.6,
		},
		Node: &Recipe{
			Name:     "combined-hybrid-search-cross-encoder-node",
			Scope:    ScopeNode,
			Methods:  []Method{MethodBM25, MethodCosineSimilarity, MethodBFS},
			Reranker: RerankerCrossEncoder,
			MinScore: 0.6,
		},
		Episode: &Recipe{
			Name:     "combined-hybrid-search-cross-encoder-episode",
			Scope:    ScopeEpisode,
			Methods:  []Method{MethodBM25},
			Reranker: RerankerCrossEncoder,
			MinScore: 0.6,
		},
		Community: &Recipe{
			Name:     "combined-hybrid-search-cross-encoder-community",
			Scope:    ScopeCommunity,
			Methods:  []Method{MethodBM25, MethodCosineSimilarity},
			Reranker: RerankerCrossEncoder,
			MinScore: 0.6,
		},
		Limit:            10,
		RerankerMinScore: 0,
	}

	EdgeHybridMMR = Recipe{
		Name:     "edge-hybrid-search-mmr",
		Scope:    ScopeEdge,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerMMR,
		Limit:    10,
		MinScore: 0.6,
	}

	EdgeNodeDistance = Recipe{
		Name:     "edge-hybrid-search-node-distance",
		Scope:    ScopeEdge,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerNodeDistance,
		Limit:    10,
		MinScore: 0.6,
	}

	EdgeEpisodeMentions = Recipe{
		Name:     "edge-hybrid-search-episode-mentions",
		Scope:    ScopeEdge,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerEpisodeMentions,
		Limit:    10,
		MinScore: 0.6,
	}

	// EdgeCrossEncoder carries the breadth-first method: without
	// caller-supplied origin UUIDs the executor runs one extra
	// breadth-first pass seeded from the gathered edges' source endpoints
	// (search.py:341-362).
	EdgeCrossEncoder = Recipe{
		Name:     "edge-hybrid-search-cross-encoder",
		Scope:    ScopeEdge,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity, MethodBFS},
		Reranker: RerankerCrossEncoder,
		Limit:    10,
		MinScore: 0.6,
	}

	NodeHybridRRF = Recipe{
		Name:     "node-hybrid-search-rrf",
		Scope:    ScopeNode,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerRRF,
		Limit:    10,
		MinScore: 0.6,
	}

	NodeHybridMMR = Recipe{
		Name:     "node-hybrid-search-mmr",
		Scope:    ScopeNode,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerMMR,
		Limit:    10,
		MinScore: 0.6,
	}

	NodeNodeDistance = Recipe{
		Name:     "node-hybrid-search-node-distance",
		Scope:    ScopeNode,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerNodeDistance,
		Limit:    10,
		MinScore: 0.6,
	}

	NodeEpisodeMentions = Recipe{
		Name:     "node-hybrid-search-episode-mentions",
		Scope:    ScopeNode,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerEpisodeMentions,
		Limit:    10,
		MinScore: 0.6,
	}

	NodeCrossEncoder = Recipe{
		Name:     "node-hybrid-search-cross-encoder",
		Scope:    ScopeNode,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity, MethodBFS},
		Reranker: RerankerCrossEncoder,
		Limit:    10,
		MinScore: 0.6,
	}

	CommunityHybridRRF = Recipe{
		Name:     "community-hybrid-search-rrf",
		Scope:    ScopeCommunity,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerRRF,
		Limit:    10,
		MinScore: 0.6,
	}

	CommunityHybridMMR = Recipe{
		Name:     "community-hybrid-search-mmr",
		Scope:    ScopeCommunity,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerMMR,
		Limit:    10,
		MinScore: 0.6,
	}

	// CommunityCrossEncoder is the one recipe whose limit is not the
	// default: the upstream definition pins 3
	// (search_config_recipes.py:217-223).
	CommunityCrossEncoder = Recipe{
		Name:     "community-hybrid-search-cross-encoder",
		Scope:    ScopeCommunity,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity},
		Reranker: RerankerCrossEncoder,
		Limit:    3,
		MinScore: 0.6,
	}
)
