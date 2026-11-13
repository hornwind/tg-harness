// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

import (
	"context"
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

const opRecipe = "edge-recipe"

// Recipe is an immutable search configuration value: execution never
// mutates a recipe, so callers may share one value across concurrent
// calls safely. A plain struct copy is SHALLOW - it aliases the Methods
// slice - so customizing a recipe means Clone followed by mutation of
// the clone; never mutate a package builtin directly or through a
// shallow copy, which would corrupt every other caller of the shared
// value. THIS file is the single definition of
// Recipe for FLAT recipes (one scope). Combined recipes carry per-scope
// sub-configurations upstream, which a flat struct cannot express; they
// use the CombinedRecipe type below, whose sub-recipes are flat Recipe
// values. The flat field set includes RerankerMinScore - upstream
// threads it as min_score into the fusion itself on the RRF and
// node-distance paths (search.py:383, :430-433) and inside the
// cross-encoder paths (search.py:404-409, :742-744); the pinned recipe
// value 0 makes it a no-op here, but fusion must thread the field, not
// assume inertness.
type Recipe struct {
	Name             string
	Scope            Scope // node | edge | community | combined
	Methods          []Method
	Reranker         RerankerKind
	Limit            int
	MinScore         float64 // normalized cosine floor applied provider-side
	BM25MinScore     float64 // provider score units, zero disables the lexical floor
	RerankerMinScore float64 // sigmoid probability floor, admitted at or above
	MMRLambda        float64 // 0 means default 0.5; combined MMR recipes set 1
}

// Clone returns a fully independent copy: the Methods slice is
// re-allocated, so later edits of the clone never reach the original.
// This is the supported customization path for the package's builtin
// recipes - clone one, then tune the clone per call site.
func (r *Recipe) Clone() *Recipe {
	clone := *r
	clone.Methods = slices.Clone(r.Methods)
	return &clone
}

// Scope is the graph kind a recipe searches.
type Scope uint8

const (
	ScopeNode Scope = iota
	ScopeEdge
	ScopeCommunity
	ScopeEpisode
	ScopeCombined
)

// String names the scope for error messages.
func (s Scope) String() string {
	switch s {
	case ScopeNode:
		return "node"
	case ScopeEdge:
		return "edge"
	case ScopeCommunity:
		return "community"
	case ScopeEpisode:
		return "episode"
	case ScopeCombined:
		return "combined"
	default:
		return fmt.Sprintf("Scope(%d)", uint8(s))
	}
}

// RerankerKind is the fusion pass a recipe applies over its methods'
// rank lists.
type RerankerKind uint8

const (
	RerankerNone RerankerKind = iota
	RerankerRRF
	RerankerMMR
	RerankerCrossEncoder
	RerankerEpisodeMentions // upstream EdgeReranker.episode_mentions: mention-count sort over bm25+cosine results (NOT a retrieval method)
	RerankerNodeDistance    // upstream node_distance: order by graph distance from a caller-supplied center node
)

// String names the reranker for error messages.
func (k RerankerKind) String() string {
	switch k {
	case RerankerNone:
		return "none"
	case RerankerRRF:
		return "rrf"
	case RerankerMMR:
		return "mmr"
	case RerankerCrossEncoder:
		return "cross_encoder"
	case RerankerEpisodeMentions:
		return "episode_mentions"
	case RerankerNodeDistance:
		return "node_distance"
	default:
		return fmt.Sprintf("RerankerKind(%d)", uint8(k))
	}
}

// CombinedRecipe is the per-scope configuration set of the combined
// recipes, the port of the upstream SearchConfig: up to four scope
// sub-recipes plus the top-level limit and reranker minimum that the
// upstream search() threads into EVERY scope executor (search.py:174-231).
// A nil sub-recipe means the scope is not searched and returns no results.
// The sub-recipes' own Limit and RerankerMinScore fields are ignored on
// the combined path - Limit and RerankerMinScore here are the single
// source of truth - while Methods, Reranker, MinScore and MMRLambda stay
// per-scope exactly as the upstream scope configs carry them (the
// combined MMR recipe sets lambda 1 on edge/node/community but leaves the
// episode scope on RRF with the default lambda).
type CombinedRecipe struct {
	Name             string
	Edge             *Recipe // ScopeEdge
	Node             *Recipe // ScopeNode
	Episode          *Recipe // ScopeEpisode
	Community        *Recipe // ScopeCommunity
	Limit            int
	RerankerMinScore float64
}

// Clone returns a fully independent copy: every non-nil sub-recipe is
// cloned too, so tuning a clone's scope configurations or its top-level
// fields never reaches the original. Nil sub-recipes stay nil - that
// scope stays unsearched.
func (c *CombinedRecipe) Clone() *CombinedRecipe {
	clone := *c
	clone.Edge = cloneChild(c.Edge)
	clone.Node = cloneChild(c.Node)
	clone.Episode = cloneChild(c.Episode)
	clone.Community = cloneChild(c.Community)
	return &clone
}

// cloneChild clones a combined recipe's sub-recipe, keeping a nil
// position nil.
func cloneChild(r *Recipe) *Recipe {
	if r == nil {
		return nil
	}
	return r.Clone()
}

// Run executes one edge recipe: per-method candidates at budget 2*limit,
// fusion by the reranker, UUID dedup, final limit. Order is deterministic.
// filter is the edge-scope filter (nil = no fields set, the
// HNSW-eligible shape): upstream ingestion edge-dedup runs this recipe
// TWICE - once with the endpoint-pair filter, once unfiltered - so the
// filtered call must work now, without later signature changes. Only the
// ScopeEdge + RerankerRRF path executes today; other scopes/rerankers
// land with the public recipe work.
func Run(ctx context.Context, s Searcher, r Recipe, q Query, filter *EdgeSearchFilter) ([]Candidate, error) {
	if r.Scope != ScopeEdge {
		return nil, grapherr.NewValidationError(opRecipe, fmt.Sprintf(
			"recipe %q searches the %s scope: only edge-scope recipes execute today; pass ScopeEdge (node, community and combined scopes land with the public recipe work)",
			r.Name, r.Scope,
		))
	}
	if r.Reranker != RerankerRRF {
		return nil, grapherr.NewValidationError(opRecipe, fmt.Sprintf(
			"recipe %q reranks with %s: only RRF fusion executes today; pass RerankerRRF (MMR, cross-encoder and episode-mentions land with the reranker work)",
			r.Name, r.Reranker,
		))
	}
	if err := validateRecipeLimit(opRecipe, r.Name, r.Limit); err != nil {
		return nil, err
	}
	// The method fan-out mirrors the upstream semaphore gather: results
	// land at their submission index (method order in the recipe), the
	// first chronological error fails the whole recipe once started
	// siblings finish, and at most min(len(Methods), 20) searcher calls
	// run concurrently - 2 for the pinned recipe.
	budget := 2 * r.Limit
	results, err := fanout.RunBounded(ctx, fanout.MaxCoroutinesDefault, len(r.Methods), func(ctx context.Context, i int) ([]Candidate, error) {
		method := r.Methods[i]
		return s.EdgeCandidates(ctx, method, q, budget, methodMinScore(r, method), filter)
	})
	if err != nil {
		return nil, err
	}
	filterBM25Candidates(r, results)
	rankLists := make([][]string, len(results))
	for i, candidates := range results {
		uuids := make([]string, len(candidates))
		for j, candidate := range candidates {
			uuids[j] = candidate.UUID
		}
		rankLists[i] = uuids
	}
	// Cross-method UUID dedup is implicit here: FuseRRF aggregates per
	// unique UUID with first-seen insertion order, so one fused entry
	// survives per edge no matter how many methods ranked it (the
	// edge_uuid_map guarantee upstream). Ties keep first-seen order; no
	// UUID-ascending final sort, which would diverge from upstream on
	// tied fused scores.
	fused := utils.FuseRRF(rankLists)
	out := make([]Candidate, 0, min(len(fused), r.Limit))
	for _, scored := range fused {
		// The reranker minimum threads into fusion exactly as upstream
		// rrf(min_score=...) does: fused scores below the threshold drop
		// out before the final limit is taken.
		if scored.Score < r.RerankerMinScore {
			continue
		}
		if len(out) == r.Limit {
			break
		}
		out = append(out, Candidate{UUID: scored.ID, Score: scored.Score})
	}
	return out, nil
}

// methodMinScore threads the recipe's score threshold to the method that
// uses one: similarity results are bounded by MinScore upstream
// (sim_min_score); fulltext and BFS carry no threshold and receive 0.
func methodMinScore(r Recipe, method Method) float64 {
	if method == MethodCosineSimilarity {
		return r.MinScore
	}
	return 0
}

// filterBM25Candidates applies the lexical floor before source scores are
// discarded. New slices preserve any storage-owned candidate windows.
func filterBM25Candidates(r Recipe, results [][]Candidate) {
	if r.BM25MinScore <= 0 {
		return
	}
	for i, method := range r.Methods {
		if method != MethodBM25 {
			continue
		}
		candidates := results[i]
		filtered := make([]Candidate, 0, len(candidates))
		for _, candidate := range candidates {
			if candidate.Score > r.BM25MinScore {
				filtered = append(filtered, candidate)
			}
		}
		results[i] = filtered
	}
}
