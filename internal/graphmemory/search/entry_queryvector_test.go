package search

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// agreeingLiarEmbedder declares a Dimension() that agrees with the
// configured width but answers requests with vectors of a different
// width: exactly the embedder shape the composition-time agreement check
// passes and only a check on the ACTUAL response catches.
type agreeingLiarEmbedder struct {
	declared int
	answer   []float32
	requests int
}

func (e *agreeingLiarEmbedder) Dimension() int { return e.declared }

func (e *agreeingLiarEmbedder) EmbedBatch(_ context.Context, _ []string) ([][]float32, error) {
	e.requests++
	return [][]float32{slices.Clone(e.answer)}, nil
}

// TestQueryVectorWidthCheckedBeforeDispatch pins the generated query
// vector's width contract: with a configured width in Deps, an embedder
// whose actual answer is short, long or non-finite fails the search with
// a validation error BEFORE any scope searcher is bound, a
// configured-width answer passes, and a recipe that consumes no vector
// never reaches the embedder at all - the zero vector it runs on carries
// the configured width.
func TestQueryVectorWidthCheckedBeforeDispatch(t *testing.T) {
	t.Parallel()
	newLiar := func(answer []float32) *agreeingLiarEmbedder {
		return &agreeingLiarEmbedder{declared: 4, answer: answer}
	}
	cases := []struct {
		name   string
		answer []float32
	}{
		{"short answer", []float32{0.1, 0.2, 0.3}},
		{"long answer", []float32{0.1, 0.2, 0.3, 0.4, 0.5}},
		{"non-finite answer", []float32{0.1, float32(math.NaN()), 0.3, 0.4}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newSearchEnv(t, newLiar(tc.answer))
			env.deps.EmbeddingDimension = 4
			res, err := Entry(t.Context(), env.deps, SearchInput{Query: "width", Recipe: &NodeHybridRRF})
			graphErr, ok := errors.AsType[*grapherr.Error](err)
			if !ok || graphErr.Kind != grapherr.KindValidation {
				t.Fatalf("error = %v, want a local validation error", err)
			}
			if len(res.Nodes) != 0 || len(res.NodeScores) != 0 {
				t.Errorf("partial results leaked on the width failure: %+v", res)
			}
			if bound := env.searchers.boundGroups(); len(bound) != 0 {
				t.Errorf("the width failure must land before any scope dispatch, but %d scope bindings ran", len(bound))
			}
		})
	}

	t.Run("configured-width answer passes", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, newLiar([]float32{0.5, 0.5, 0.5, 0.5}))
		env.deps.EmbeddingDimension = 4
		env.node.responses[MethodBM25] = candidatesOf("wv-ok")
		env.reader.nodes["wv-ok"] = models.EntityNode{UUID: "wv-ok", Name: "ok"}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "width", Recipe: &NodeHybridRRF})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Nodes) != 1 || res.Nodes[0].UUID != "wv-ok" {
			t.Fatalf("nodes = %v, want the single candidate", res.Nodes)
		}
	})

	t.Run("no-vector recipe never asks the embedder", func(t *testing.T) {
		t.Parallel()
		liar := newLiar([]float32{0.1}) // any width: never consulted
		env := newSearchEnv(t, liar)
		env.deps.EmbeddingDimension = 4
		env.node.responses[MethodBM25] = candidatesOf("wv-zero")
		env.reader.nodes["wv-zero"] = models.EntityNode{UUID: "wv-zero", Name: "zero"}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "width", Recipe: bm25OnlyRecipe()})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Nodes) != 1 {
			t.Fatalf("nodes = %v, want the single candidate", res.Nodes)
		}
		if liar.requests != 0 {
			t.Errorf("%d embedding requests on a no-vector recipe, want none", liar.requests)
		}
		calls := env.node.callsFor(MethodBM25)
		if len(calls) != 1 || len(calls[0].query.Embedding) != 4 || !allZero(calls[0].query.Embedding) {
			t.Errorf("query vector = %v, want the configured-width 4 zero vector", calls[0].query.Embedding)
		}
	})

	t.Run("unset width trusts the answer", func(t *testing.T) {
		t.Parallel()
		// EmbeddingDimension 0 means the call declares no configured
		// width, so the generated vector flows as returned - the behavior
		// of Deps built without a width.
		env := newSearchEnv(t, newLiar([]float32{1, 0}))
		env.node.responses[MethodBM25] = candidatesOf("wv-trust")
		env.reader.nodes["wv-trust"] = models.EntityNode{UUID: "wv-trust", Name: "trust"}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "width", Recipe: &NodeHybridRRF})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Nodes) != 1 {
			t.Fatalf("nodes = %v, want the single candidate", res.Nodes)
		}
	})
}
