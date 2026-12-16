// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package utils

import (
	"cmp"
	"fmt"
	"slices"
	"strconv"

	"gonum.org/v1/gonum/floats"
)

// rrfRankConstant is the upstream reciprocal-rank constant; every fused list
// uses it and no configuration overrides it.
const rrfRankConstant = 1

// DefaultMMRLambda is the upstream MMR lambda default; the combined-recipe
// override to 1 lives in the recipe values, not here.
const DefaultMMRLambda = 0.5

// ScoredID pairs an identifier with its computed score.
type ScoredID struct {
	ID    string
	Score float64
}

// RRFScore returns the reciprocal-rank contribution of one list position:
// 1/(rank + rankConstant) with the constant 1 and a 0-based rank.
func RRFScore(rank int) float64 {
	return 1 / float64(rank+rrfRankConstant)
}

// FuseRRF combines per-method rank lists into one ordering, the rrf()
// function of graphiti_core/search/search_utils.py: every occurrence of an
// ID (including repeats within one list) adds its position score, ties break
// by first-seen order so results stay deterministic, and no minimum score or
// limit is applied here - the caller filters afterward.
func FuseRRF(rankLists [][]string) []ScoredID {
	index := make(map[string]int)
	var out []ScoredID
	for _, list := range rankLists {
		for pos, id := range list {
			s := RRFScore(pos)
			if i, ok := index[id]; ok {
				out[i].Score += s
			} else {
				index[id] = len(out)
				out = append(out, ScoredID{ID: id, Score: s})
			}
		}
	}
	slices.SortStableFunc(out, func(a, b ScoredID) int {
		return cmp.Compare(b.Score, a.Score)
	})
	return out
}

// CosineSimilarity computes the dot product over the product of the L2
// norms. Vectors of different lengths (an empty paired with a non-empty one
// included) are an error, matching the reference behavior of raising on
// mismatched shapes; two zero vectors - all-zero or empty - score 0 instead
// of dividing by zero. The similarity threshold used by search callers is a
// caller constant and is not applied here.
func CosineSimilarity(a, b []float64) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("cannot compute cosine similarity: vectors have different lengths %d and %d; embeddings must come from the same model", len(a), len(b))
	}
	normA := floats.Norm(a, 2)
	normB := floats.Norm(b, 2)
	if normA == 0 || normB == 0 {
		return 0, nil
	}
	return floats.Dot(a, b) / (normA * normB), nil
}

// L2Normalize returns a unit-length copy of v. A zero vector (empty or
// all-zero) is returned unchanged: its norm is 0 and dividing would produce
// NaN, so it stays a recognizable "no direction" vector. Division is applied
// element by element to mirror the reference implementation; scaling by the
// reciprocal would round differently in the low-order bits.
func L2Normalize(v []float64) []float64 {
	out := make([]float64, len(v))
	norm := floats.Norm(v, 2)
	if norm == 0 {
		copy(out, v)
		return out
	}
	for i, x := range v {
		out[i] = x / norm
	}
	return out
}

// MMRScore scores every candidate in one shot, the
// maximal_marginal_relevance function of graphiti_core/search/search_utils.py
// (not iterative selection): each candidate gets
// lambda*dot(query, c_i) + (lambda-1)*max_j sim(c_i, c_j), where candidates
// are L2-normalized, the query is not, and the max runs over the candidate's
// full pairwise-similarity row including the never-assigned zero diagonal,
// so the penalty base is max(0, similarity to the other candidates). A
// single stable sort by score descending follows; ties keep candidate
// insertion order. Each result's ID is the candidate's decimal index in
// candidates, which the caller maps back to its own identifiers. No limit or
// minimum score is applied here; the caller filters afterward.
func MMRScore(query []float64, candidates [][]float64, lambda float64) ([]ScoredID, error) {
	for i, c := range candidates {
		if len(c) != len(query) {
			return nil, fmt.Errorf("cannot score candidate %d: its length %d differs from the query vector length %d; embeddings must come from the same model", i, len(c), len(query))
		}
	}
	normed := make([][]float64, len(candidates))
	for i, c := range candidates {
		normed[i] = L2Normalize(c)
	}
	// maxSim starts at 0 for the never-assigned zero diagonal; similarities
	// are updated in both directions for each unordered pair. Comparisons
	// ignore NaN exactly as Gonum's floats.Max does.
	maxSim := make([]float64, len(candidates))
	for i := 1; i < len(candidates); i++ {
		for j := range i {
			s := floats.Dot(normed[i], normed[j])
			if s > maxSim[i] {
				maxSim[i] = s
			}
			if s > maxSim[j] {
				maxSim[j] = s
			}
		}
	}
	out := make([]ScoredID, len(candidates))
	for i := range candidates {
		out[i] = ScoredID{
			ID:    strconv.Itoa(i),
			Score: lambda*floats.Dot(query, normed[i]) + (lambda-1)*maxSim[i],
		}
	}
	slices.SortStableFunc(out, func(a, b ScoredID) int {
		return cmp.Compare(b.Score, a.Score)
	})
	return out, nil
}
