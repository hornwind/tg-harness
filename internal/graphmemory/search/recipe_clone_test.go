package search

import (
	"slices"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// snapRecipe takes a deep snapshot of a recipe for later comparison:
// the Methods slice is copied, so a mutation of the original's method
// list cannot hide inside the snapshot's alias.
func snapRecipe(r *Recipe) *Recipe {
	if r == nil {
		return nil
	}
	s := *r
	s.Methods = slices.Clone(r.Methods)
	return &s
}

// snapCombined takes a deep snapshot of a combined recipe.
func snapCombined(c *CombinedRecipe) *CombinedRecipe {
	s := *c
	s.Edge = snapRecipe(c.Edge)
	s.Node = snapRecipe(c.Node)
	s.Episode = snapRecipe(c.Episode)
	s.Community = snapRecipe(c.Community)
	return &s
}

// recipeEquals compares recipes field by field, Methods element-wise.
func recipeEquals(a, b Recipe) bool {
	return a.Name == b.Name && a.Scope == b.Scope && slices.Equal(a.Methods, b.Methods) &&
		a.Reranker == b.Reranker && a.Limit == b.Limit && a.MinScore == b.MinScore &&
		a.RerankerMinScore == b.RerankerMinScore && a.MMRLambda == b.MMRLambda
}

func combinedEquals(a, b *CombinedRecipe) bool {
	if a.Name != b.Name || a.Limit != b.Limit || a.RerankerMinScore != b.RerankerMinScore {
		return false
	}
	pairs := [][2]*Recipe{{a.Edge, b.Edge}, {a.Node, b.Node}, {a.Episode, b.Episode}, {a.Community, b.Community}}
	for _, pair := range pairs {
		if (pair[0] == nil) != (pair[1] == nil) {
			return false
		}
		if pair[0] != nil && !recipeEquals(*pair[0], *pair[1]) {
			return false
		}
	}
	return true
}

// cloneFlatBuiltins lists every exported flat builtin so the clone
// contract is proven across the whole set, not one representative.
var cloneFlatBuiltins = []*Recipe{
	&EdgeHybridRRF, &EdgeHybridMMR, &EdgeNodeDistance, &EdgeEpisodeMentions, &EdgeCrossEncoder,
	&NodeHybridRRF, &NodeHybridMMR, &NodeNodeDistance, &NodeEpisodeMentions, &NodeCrossEncoder,
	&CommunityHybridRRF, &CommunityHybridMMR, &CommunityCrossEncoder,
}

// TestRecipeCloneIndependence pins the flat clone contract: a clone is
// an equal copy whose later mutation - the method list included - never
// reaches the canonical builtin or a second clone. A shallow struct copy
// would alias Methods and corrupt every other caller of the shared
// value.
func TestRecipeCloneIndependence(t *testing.T) {
	t.Parallel()
	for _, builtin := range cloneFlatBuiltins {
		t.Run(builtin.Name, func(t *testing.T) {
			t.Parallel()
			snapshot := snapRecipe(builtin)
			clone := builtin.Clone()
			if !recipeEquals(*clone, *snapshot) {
				t.Fatalf("clone = %+v, want an equal copy of %+v", *clone, *snapshot)
			}
			clone.Methods[0] = MethodBFS
			clone.Limit = 123
			clone.MinScore = 0.9
			if !recipeEquals(*builtin, *snapshot) {
				t.Errorf("mutating the clone reached the canonical builtin: %+v, want %+v", *builtin, *snapshot)
			}
			fresh := builtin.Clone()
			if !recipeEquals(*fresh, *snapshot) {
				t.Errorf("a second clone saw the first clone's edits: %+v, want %+v", *fresh, *snapshot)
			}
			if &clone.Methods[0] == &builtin.Methods[0] {
				t.Error("the clone's Methods still aliases the builtin's slice")
			}
		})
	}
}

// TestCombinedRecipeCloneIndependence pins the combined clone contract:
// every non-nil child is cloned too, so tuning a child's limit or method
// list through the clone never reaches the canonical builtin, a second
// clone, or the original child allocations. Nil children stay nil.
func TestCombinedRecipeCloneIndependence(t *testing.T) {
	t.Parallel()
	for _, builtin := range []*CombinedRecipe{&CombinedHybridRRF, &CombinedHybridMMR, &CombinedHybridCrossEncoder} {
		t.Run(builtin.Name, func(t *testing.T) {
			t.Parallel()
			snapshot := snapCombined(builtin)
			clone := builtin.Clone()
			if !combinedEquals(clone, snapshot) {
				t.Fatalf("clone diverges from the original: %+v vs %+v", *clone, *snapshot)
			}
			if clone.Node == builtin.Node || clone.Edge == builtin.Edge {
				t.Fatal("the clone's children alias the original child pointers")
			}
			clone.Limit = 7
			clone.RerankerMinScore = 0.5
			clone.Node.Limit = 9
			clone.Edge.Methods[0] = MethodBFS
			if !combinedEquals(builtin, snapshot) {
				t.Errorf("mutating the clone reached the canonical builtin: %+v, want the snapshot", *builtin)
			}
			fresh := builtin.Clone()
			if !combinedEquals(fresh, snapshot) {
				t.Errorf("a second clone saw the first clone's edits: %+v, want the snapshot", *fresh)
			}
		})
	}

	t.Run("nil children stay nil", func(t *testing.T) {
		t.Parallel()
		combined := &CombinedRecipe{
			Name: "edge-only-clone",
			Edge: &Recipe{Name: "sub", Scope: ScopeEdge, Methods: []Method{MethodBM25}, Reranker: RerankerRRF, Limit: 10},
		}
		clone := combined.Clone()
		if clone.Node != nil || clone.Episode != nil || clone.Community != nil {
			t.Fatalf("clone carried unexpected children: %+v", *clone)
		}
		clone.Edge.Limit = 3
		if combined.Edge.Limit != 10 {
			t.Errorf("the child clone aliases the original child: limit = %d, want 10", combined.Edge.Limit)
		}
	})
}

// TestCloneConcurrentCustomizedCalls runs customized searches over one
// shared environment: every goroutine clones the shared builtin, rewrites
// its method list element and limit, and runs it, while the canonical
// value must stay pristine - clone-then-mutate is what makes concurrent
// customized calls safe. Run under -race this catches any aliasing a
// shallow copy would introduce.
func TestCloneConcurrentCustomizedCalls(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.edge.responses[MethodBM25] = candidatesOf("cc-1", "cc-2", "cc-3")
	env.edge.responses[MethodCosineSimilarity] = candidatesOf("cc-4")
	for _, uuid := range []string{"cc-1", "cc-2", "cc-3", "cc-4"} {
		env.reader.edges[uuid] = models.EntityEdge{UUID: uuid, Fact: uuid, SourceNodeUUID: "src"}
	}
	snapshot := snapRecipe(&EdgeHybridRRF)
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			custom := EdgeHybridRRF.Clone()
			custom.Limit = 1 + i%3
			// element write first: the aliasing probe a shallow copy fails
			custom.Methods[0] = MethodCosineSimilarity
			// [cosine, cosine] over the one scripted similarity candidate
			// is a deterministic single fused edge whatever the limit
			res, err := Entry(t.Context(), env.deps, SearchInput{Query: "concurrent", Recipe: custom})
			if err != nil {
				t.Errorf("customized run %d: %s", i, err)
				return
			}
			if len(res.Edges) != 1 || res.Edges[0].UUID != "cc-4" {
				t.Errorf("customized run %d returned %v, want the single similarity candidate", i, edgeUUIDs(res.Edges))
			}
		})
	}
	wg.Wait()
	if !recipeEquals(EdgeHybridRRF, *snapshot) {
		t.Errorf("the canonical builtin changed under concurrent customized calls: %+v, want %+v", EdgeHybridRRF, *snapshot)
	}
}
