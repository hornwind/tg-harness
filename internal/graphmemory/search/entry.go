// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net"
	"net/url"
	"slices"
	"strings"
	"syscall"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opPublicSearch = "public-search"

// ScoreObservation is one retrieval channel's pre-fusion measurement of
// one search call.
//
// Count is the size of the post-limit candidate window the provider
// returned for the method, before rank reduction and fusion. Min and Max
// are meaningful only when Count is greater than zero; both are already on
// the reported scale, which CosineConverted names. HasThreshold reports
// whether an effective score floor applies to this channel: the cosine
// floor always applies because the provider receives it unconditionally
// and admission is strictly-greater (an omitted config floor inherits the
// builtin 0.6, and an explicit zero still filters the boundary score),
// while the BM25 floor is an engine-side filter that zero disables. The
// threshold value is deliberately not carried.
type ScoreObservation struct {
	Method          Method
	Count           int
	Min             float64
	Max             float64
	CosineConverted bool // Min and Max were converted from the provider's normalized scale to raw cosine
	HasThreshold    bool // an effective score floor applies to this channel

	// Candidates lists every candidate of this channel's provider window,
	// in window order; Count equals len(Candidates). Identity, method,
	// scores, and the admission verdict ride here - never names, facts,
	// summaries, query text, or vector content. Cosine rejects are not
	// observable at this boundary: the provider-side floor censored them
	// before the window was returned.
	Candidates []CandidateObservation
}

// CandidateObservation is one scored candidate's pre-fusion measurement,
// emitted at the provider-window boundary. For the cosine method every
// observed candidate already passed the provider-side floor (rejects are
// censored there, so they are not observable - a documented limit); BM25
// candidates are observed before the engine-side floor, so rejected
// candidates appear with Admitted false. UUID is an identity only; no
// content travels.
type CandidateObservation struct {
	Method    Method
	UUID      string
	Score     float64 // as the channel carried it: cosine on the provider's (1+cos)/2 scale; BM25 in provider units
	CosineRaw float64 // 2*Score-1; meaningful only when Method is cosine similarity
	Admitted  bool
}

// ScoreObserver receives one ScoreObservation per scoring channel of one
// search call. It is optional: a nil observer disables measurement and
// leaves the search output unchanged. One search may run its scopes under
// a bounded fan-out, so implementations must be safe for concurrent use.
type ScoreObserver func(observation ScoreObservation)

// SearchInput is one public search call. Exactly one of Recipe and
// Combined is supplied. Episode and community scopes take no filter
// input by contract - there are no fields for them here - and the
// per-scope filter types carry only the fields their scope applies.
type SearchInput struct {
	Query    string
	GroupIDs []string
	// Recipe is the flat single-scope recipe to run; nil when Combined
	// is set. Pointed at one of the shared recipe values or a Clone of
	// one; the entry never writes through the pointer.
	Recipe *Recipe
	// Combined is the per-scope recipe set to run; nil when Recipe is
	// set.
	Combined *CombinedRecipe
	// EntityTypes is the explicit entity-type option: entity types are
	// node labels in the graph model, so a non-empty list narrows the
	// node scope's candidates exactly like the node filter's label field,
	// merged with whatever NodeFilter carries. It is call input, not a
	// filter field.
	EntityTypes        []string
	CenterNodeUUID     *string  // required by the node-distance rerankers; absent fails that reranker
	BFSOriginNodeUUIDs []string // feeds the breadth-first method; absent triggers the expansion pass
	NodeFilter         *NodeSearchFilter
	EdgeFilter         *EdgeSearchFilter
	// Observer receives one measurement per retrieval channel of this
	// call. Optional: nil disables measurement and changes nothing.
	Observer ScoreObserver
}

// Entry executes one recipe search (the port of the upstream search()
// driver call): the blank-query short-circuit, the embedding policy, the
// group-scope binding, then the active scopes' executors gathered under
// the dependencies' fan-out bound.
func Entry(ctx context.Context, deps Deps, in SearchInput) (Results, error) {
	// Measurement travels with the call: the input's optional observer is
	// copied onto this search's dependency set, which every scope task
	// receives.
	deps.Observer = in.Observer
	if deps.Searchers == nil {
		return Results{}, grapherr.NewValidationError(opPublicSearch, "no scope searchers were supplied: Deps.Searchers must build the per-scope candidate searchers for the call's group scope")
	}
	for _, groupID := range in.GroupIDs {
		if err := models.ValidateGroupID(groupID); err != nil {
			return Results{}, err
		}
	}
	scopes, err := activeScopes(in)
	if err != nil {
		return Results{}, err
	}
	for _, recipe := range scopes {
		if err := validateFusionRecipe(recipe); err != nil {
			return Results{}, err
		}
	}
	// Blank and whitespace-only queries answer empty before any
	// embedding request or searcher binding (search.py:118-119).
	if strings.TrimSpace(in.Query) == "" {
		return Results{}, nil
	}
	vector, err := queryVector(ctx, deps, in.Query, scopes)
	if err != nil {
		return Results{}, err
	}
	groupIDs := normalizeSearchGroups(in.GroupIDs)
	bound, err := deps.Searchers.Searchers(groupIDs)
	if err != nil {
		return Results{}, err
	}
	nodeFilter := effectiveNodeFilter(in)
	q := Query{Text: in.Query, Embedding: vector, BFSOriginNodeUUIDs: in.BFSOriginNodeUUIDs}
	tasks, err := scopeTasks(deps, bound, scopes, q, in, nodeFilter)
	if err != nil {
		return Results{}, err
	}
	outcomes, err := fanout.RunBounded(ctx, deps.coroutines(), len(tasks), func(ctx context.Context, i int) (Results, error) {
		return tasks[i](ctx)
	})
	if err != nil {
		return Results{}, err
	}
	var merged Results
	for _, outcome := range outcomes {
		merged.extend(outcome)
	}
	return merged, nil
}

// activeScopes resolves the input's recipes into the effective flat
// recipes one scope executor each will run. Combined sub-recipes receive
// the combined value's limit and reranker minimum - the single source of
// truth on the combined path, mirroring how the upstream search() threads
// the top-level config into every scope executor.
func activeScopes(in SearchInput) ([]Recipe, error) {
	switch {
	case in.Recipe != nil && in.Combined != nil:
		return nil, grapherr.NewValidationError(opPublicSearch, "both a flat recipe and a combined recipe were supplied: pass exactly one of SearchInput.Recipe and SearchInput.Combined")
	case in.Recipe != nil:
		if in.Recipe.Scope == ScopeCombined {
			return nil, grapherr.NewValidationError(opPublicSearch, fmt.Sprintf(
				"recipe %q declares the combined scope but was passed as a flat recipe: combined searches need the per-scope sub-configurations, pass a CombinedRecipe value instead",
				in.Recipe.Name,
			))
		}
		if err := validateRecipeLimit(opPublicSearch, in.Recipe.Name, in.Recipe.Limit); err != nil {
			return nil, err
		}
		return []Recipe{*in.Recipe}, nil
	case in.Combined != nil:
		if err := validateRecipeLimit(opPublicSearch, in.Combined.Name, in.Combined.Limit); err != nil {
			return nil, err
		}
		positions := []struct {
			want Scope
			sub  *Recipe
		}{
			{ScopeEdge, in.Combined.Edge},
			{ScopeNode, in.Combined.Node},
			{ScopeEpisode, in.Combined.Episode},
			{ScopeCommunity, in.Combined.Community},
		}
		var out []Recipe
		for _, position := range positions {
			if position.sub == nil {
				continue
			}
			if position.sub.Scope != position.want {
				return nil, grapherr.NewValidationError(opPublicSearch, fmt.Sprintf(
					"combined recipe %q carries a %s-scope recipe in its %s position: every sub-recipe's Scope must match its position",
					in.Combined.Name, position.sub.Scope, position.want,
				))
			}
			effective := *position.sub
			effective.Limit = in.Combined.Limit
			effective.RerankerMinScore = in.Combined.RerankerMinScore
			out = append(out, effective)
		}
		return out, nil
	default:
		return nil, grapherr.NewValidationError(opPublicSearch, "no recipe was supplied: pass exactly one of SearchInput.Recipe and SearchInput.Combined")
	}
}

// validateRecipeLimit rejects a negative result limit before any
// dependency work runs: a negative limit reaches the per-scope
// truncations and the recipe-stage capacity computation as a negative
// slice bound or capacity, which panics inside the fan-out workers where
// no caller recovery can catch it. Zero stays valid: it answers an empty
// result by contract.
func validateRecipeLimit(op, name string, limit int) error {
	if limit < 0 {
		return grapherr.NewValidationError(op, fmt.Sprintf(
			"recipe %q carries the negative limit %d: a result limit counts results and cannot be negative; pass zero for an empty result or a positive count",
			name, limit,
		))
	}
	return nil
}

// classifySearchError normalizes a failure from an injected dependency
// seam (the embedder, the cross-encoder reranker) or an internal math
// helper into the error taxonomy every public search failure must carry:
// an already-classified error passes through with its kind intact, caller
// cancellation and deadline expiry become Canceled, connection-class
// causes become Transport, and everything unmatched wraps as Query with
// the cause preserved for errors.Is.
func classifySearchError(op string, err error) error {
	if err == nil {
		return nil
	}
	if _, classified := errors.AsType[*grapherr.Error](err); classified {
		return err
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return grapherr.NewCancelledError(op, err)
	}
	if isTransportCause(err) {
		return grapherr.NewTransportError(op, err)
	}
	return grapherr.QueryError(op, err)
}

// isTransportCause reports whether err carries a connection-class cause
// the caller may retry: the socket errors and the net/URL wrapping shapes
// an HTTP client produces when a request breaks mid-flight. It mirrors
// the embedder client's own body-failure classification, which stays
// private to that package.
func isTransportCause(err error) bool {
	var opErr *net.OpError
	var urlErr *url.Error
	return errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) ||
		errors.As(err, &opErr) ||
		errors.As(err, &urlErr)
}

// queryVector applies the embedding policy: one embedding request when
// any active scope consumes a vector - a cosine method or the MMR
// reranker - with the single-item newline replacement every
// single-create input applies; otherwise the zero query vector with NO
// embedding request at all (search.py:121-153). The zero vector carries
// the configured width when the call knows one, the shared default
// otherwise.
func queryVector(ctx context.Context, deps Deps, query string, scopes []Recipe) ([]float32, error) {
	needsVector := false
	for _, r := range scopes {
		if slices.Contains(r.Methods, MethodCosineSimilarity) || r.Reranker == RerankerMMR {
			needsVector = true
			break
		}
	}
	if !needsVector {
		return make([]float32, cmp.Or(deps.EmbeddingDimension, embedder.DefaultDimension)), nil
	}
	if deps.Embedder == nil {
		return nil, missingSeam("an embedder for the query vector", "the active recipes")
	}
	vectors, err := deps.Embedder.EmbedBatch(ctx, []string{embedder.PrepareSingle(query)})
	if err != nil {
		return nil, classifySearchError(opPublicSearch, err)
	}
	if len(vectors) != 1 {
		return nil, grapherr.NewValidationError(opPublicSearch, fmt.Sprintf(
			"the embedder returned %d vectors for one query text: exactly one query vector is required; check the embedder configuration",
			len(vectors),
		))
	}
	// The generated vector is checked against the configured width before
	// any scope dispatch: an injected embedder can declare a Dimension()
	// that agrees at composition time yet answer short, long or
	// non-finite, and a wrong-width query vector must fail here as a
	// local validation error instead of reaching vector-query dispatch.
	if deps.EmbeddingDimension > 0 {
		if err := embedder.CheckQuery(vectors[0], deps.EmbeddingDimension); err != nil {
			return nil, err
		}
	}
	return vectors[0], nil
}

// effectiveNodeFilter merges the entity-type option into the node
// filter's label set, building a fresh filter so the caller's value is
// never written.
func effectiveNodeFilter(in SearchInput) *NodeSearchFilter {
	if len(in.EntityTypes) == 0 {
		return in.NodeFilter
	}
	labels := in.EntityTypes
	if in.NodeFilter != nil && in.NodeFilter.NodeLabels != nil {
		labels = slices.Concat(labels, in.NodeFilter.NodeLabels)
	}
	return &NodeSearchFilter{NodeLabels: labels}
}

// scopeTasks binds each active scope to its executor. A nil searcher for
// an active scope is a validation error naming the scope.
func scopeTasks(deps Deps, bound ScopeSearcherSet, scopes []Recipe, q Query, in SearchInput, nodeFilter *NodeSearchFilter) ([]func(context.Context) (Results, error), error) {
	tasks := make([]func(context.Context) (Results, error), 0, len(scopes))
	for _, r := range scopes {
		switch r.Scope {
		case ScopeEdge:
			if bound.Edge == nil {
				return nil, missingSeam("an edge-scope searcher", r.Name)
			}
			tasks = append(tasks, func(ctx context.Context) (Results, error) {
				edges, scores, rerankTruncated, err := runEdges(ctx, deps, bound.Edge, r, q, in.EdgeFilter, in.CenterNodeUUID)
				if err != nil {
					return Results{}, err
				}
				return Results{Edges: edges, EdgeScores: scores, RerankTruncated: rerankTruncated}, nil
			})
		case ScopeNode:
			if bound.Node == nil {
				return nil, missingSeam("a node-scope searcher", r.Name)
			}
			tasks = append(tasks, func(ctx context.Context) (Results, error) {
				nodes, scores, rerankTruncated, err := runNodes(ctx, deps, bound.Node, r, q, nodeFilter, in.CenterNodeUUID)
				if err != nil {
					return Results{}, err
				}
				return Results{Nodes: nodes, NodeScores: scores, RerankTruncated: rerankTruncated}, nil
			})
		case ScopeEpisode:
			if bound.Episode == nil {
				return nil, missingSeam("an episode-scope searcher", r.Name)
			}
			tasks = append(tasks, func(ctx context.Context) (Results, error) {
				episodes, scores, err := runEpisodes(ctx, deps, bound.Episode, r, q)
				if err != nil {
					return Results{}, err
				}
				return Results{Episodes: episodes, EpisodeScores: scores}, nil
			})
		case ScopeCommunity:
			if bound.Community == nil {
				return nil, missingSeam("a community-scope searcher", r.Name)
			}
			tasks = append(tasks, func(ctx context.Context) (Results, error) {
				communities, scores, err := runCommunities(ctx, deps, bound.Community, r, q)
				if err != nil {
					return Results{}, err
				}
				return Results{Communities: communities, CommunityScores: scores}, nil
			})
		default:
			return nil, grapherr.NewValidationError(opPublicSearch, fmt.Sprintf(
				"recipe %q declares the unsupported scope %s: pass an edge, node, episode, community or combined recipe",
				r.Name, r.Scope,
			))
		}
	}
	return tasks, nil
}
