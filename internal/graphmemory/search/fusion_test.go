package search

import (
	"fmt"
	"math"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/stretchr/testify/require"
)

func testFusion(method FusionMethod) *FusionOptions {
	return &FusionOptions{Method: method, BM25Weight: 1, CosineWeight: 1, BM25Temperature: 1, CosineTemperature: 1, Normalization: "minmax", Power: 1}
}
func fusionRecipe(method FusionMethod) Recipe {
	r := *NodeHybridRRF.Clone()
	r.Fusion = testFusion(method)
	return r
}

func TestFusionFamilyMath(t *testing.T) {
	windows := [][]Candidate{{{UUID: "a", Score: 2}, {UUID: "b", Score: 0}}, {{UUID: "b", Score: 1}}}
	for _, tt := range []struct {
		method FusionMethod
		a, b   float64
	}{
		{FusionRRF, 1, 1.5},
		{FusionPower, 1, 1.5},
		{FusionExponential, 1, 1 + math.Exp(-1)},
		{FusionSoftmax, 0.5 / (1 + math.Exp(-2)), 0.5 + 0.5/(1+math.Exp(2))},
		{FusionLinear, 0.5, 0.5},
		{FusionSmoothRRF, 1 / (1 + 1/(1+math.Exp(2))), 1 + 1/(1+1/(1+math.Exp(-2)))},
	} {
		t.Run(string(tt.method), func(t *testing.T) {
			out, err := fuseCandidates(fusionRecipe(tt.method), windows, 0)
			require.NoError(t, err)
			require.Len(t, out, 2)
			scores := map[string]float64{}
			for _, x := range out {
				scores[x.ID] = x.Score
			}
			require.InDelta(t, tt.a, scores["a"], 1e-12)
			require.InDelta(t, tt.b, scores["b"], 1e-12)
		})
	}
}

func TestFusionLegacyParityAndClone(t *testing.T) {
	windows := [][]Candidate{{{UUID: "a", Score: 99}, {UUID: "a", Score: -4}, {UUID: "b"}}, {{UUID: "b"}, {UUID: "c"}}}
	recipe := fusionRecipe(FusionRRF)
	explicit, err := fuseCandidates(recipe, windows, 0)
	require.NoError(t, err)
	recipe.Fusion = nil
	legacy, err := fuseCandidates(recipe, windows, 0)
	require.NoError(t, err)
	require.Equal(t, legacy, explicit)
	recipe.Fusion = testFusion(FusionRRF)
	clone := recipe.Clone()
	clone.Fusion.BM25Weight = 0
	require.Equal(t, 1.0, recipe.Fusion.BM25Weight)
	combined := (&CombinedRecipe{Node: &recipe}).Clone()
	combined.Node.Fusion.Power = 3
	require.Equal(t, 1.0, recipe.Fusion.Power)
}

func TestFusionWeightsRanksAndTemperatures(t *testing.T) {
	windows := [][]Candidate{{{UUID: "a", Score: 3}, {UUID: "b", Score: 0}}, {{UUID: "b", Score: 1}, {UUID: "a", Score: 0}}}
	for _, method := range []FusionMethod{FusionRRF, FusionPower, FusionExponential, FusionSoftmax, FusionLinear, FusionSmoothRRF} {
		t.Run(string(method), func(t *testing.T) {
			r := fusionRecipe(method)
			r.Fusion.BM25Weight = 0
			r.Fusion.CosineWeight = 2
			out, err := fuseCandidates(r, windows, 0)
			require.NoError(t, err)
			require.Equal(t, "b", out[0].ID)
			r.Fusion.BM25Weight = 4
			r.Fusion.CosineWeight = 0
			out, err = fuseCandidates(r, windows, 0)
			require.NoError(t, err)
			require.Equal(t, "a", out[0].ID)
		})
	}
	r := fusionRecipe(FusionRRF)
	r.Fusion.RankConstant = 2
	r.Fusion.CosineWeight = 0
	out, err := fuseCandidates(r, windows, 0)
	require.NoError(t, err)
	require.InDelta(t, 1.0/3, out[0].Score, 1e-12)
	require.InDelta(t, 0.25, out[1].Score, 1e-12)
	r = fusionRecipe(FusionPower)
	r.Fusion.Power = 2
	r.Fusion.CosineWeight = 0
	out, err = fuseCandidates(r, windows, 0)
	require.NoError(t, err)
	require.InDelta(t, 0.25, out[1].Score, 1e-12)
	for _, method := range []FusionMethod{FusionSoftmax, FusionSmoothRRF, FusionExponential} {
		r = fusionRecipe(method)
		r.Fusion.CosineWeight = 0
		r.Fusion.BM25Temperature = 0.01
		cold, err := fuseCandidates(r, windows, 0)
		require.NoError(t, err)
		r.Fusion.BM25Temperature = 100
		warm, err := fuseCandidates(r, windows, 0)
		require.NoError(t, err)
		require.Greater(t, cold[0].Score-cold[1].Score, warm[0].Score-warm[1].Score)
	}
}

func TestFusionScoreDedupAndMissingChannels(t *testing.T) {
	windows := [][]Candidate{{{UUID: "a", Score: 0}, {UUID: "b", Score: 2}, {UUID: "a", Score: 3}}, nil}
	for _, method := range []FusionMethod{FusionSoftmax, FusionLinear, FusionSmoothRRF} {
		r := fusionRecipe(method)
		actual, err := fuseCandidates(r, windows, 0)
		require.NoError(t, err)
		expected, err := fuseCandidates(r, [][]Candidate{{{UUID: "a", Score: 3}, {UUID: "b", Score: 2}}, nil}, 0)
		require.NoError(t, err)
		require.Equal(t, expected, actual)
	}
	r := fusionRecipe(FusionSoftmax)
	out, err := fuseCandidates(r, [][]Candidate{{{UUID: "a", Score: -100}}, nil}, 0)
	require.NoError(t, err)
	require.Equal(t, 0.5, out[0].Score, "missing channel retains the configured denominator")
	r.Fusion.BM25Weight = 0
	out, err = fuseCandidates(r, [][]Candidate{{{UUID: "ignored", Score: math.NaN()}}, {{UUID: "b", Score: 1}, {UUID: "a", Score: 1}}}, 0)
	require.NoError(t, err)
	require.Len(t, out, 2)
	require.Equal(t, "b", out[0].ID, "zero-weight channel does not establish tie order")
}

func TestFusionEqualEmptyAndExtremeScores(t *testing.T) {
	for _, method := range []FusionMethod{FusionRRF, FusionPower, FusionExponential, FusionSoftmax, FusionLinear, FusionSmoothRRF} {
		t.Run(string(method), func(t *testing.T) {
			r := fusionRecipe(method)
			out, err := fuseCandidates(r, [][]Candidate{nil, nil}, 0)
			require.NoError(t, err)
			require.Empty(t, out)
			r.Fusion.BM25Temperature = math.SmallestNonzeroFloat64
			r.Fusion.CosineTemperature = math.MaxFloat64
			for _, window := range [][]Candidate{{{UUID: "a", Score: math.MaxFloat64}, {UUID: "b", Score: -math.MaxFloat64}}, {{UUID: "b", Score: 0}, {UUID: "a", Score: 0}}} {
				out, err = fuseCandidates(r, [][]Candidate{window, nil}, 0)
				require.NoError(t, err)
				for _, x := range out {
					require.True(t, finite(x.Score))
				}
			}
		})
	}
	r := fusionRecipe(FusionLinear)
	out, err := fuseCandidates(r, [][]Candidate{{{UUID: "b", Score: 0}, {UUID: "a", Score: 0}}, nil}, 0)
	require.NoError(t, err)
	require.Equal(t, "b", out[0].ID)
	require.Equal(t, 0.5, out[0].Score)
	r.Fusion.Normalization = "l2"
	out, err = fuseCandidates(r, [][]Candidate{{{UUID: "a", Score: 3}, {UUID: "b", Score: 4}}, nil}, 0)
	require.NoError(t, err)
	require.InDelta(t, 0.4, out[0].Score, 1e-12)
	out, err = fuseCandidates(r, [][]Candidate{{{UUID: "a", Score: 0}}, nil}, 0)
	require.NoError(t, err)
	require.Zero(t, out[0].Score)
	r.Fusion.BM25Weight = math.MaxFloat64
	r.Fusion.CosineWeight = math.MaxFloat64
	out, err = fuseCandidates(r, [][]Candidate{{{UUID: "a", Score: 1}}, {{UUID: "a", Score: 1}}}, 0)
	require.NoError(t, err)
	require.Equal(t, 1.0, out[0].Score)
}

func TestFusionInvalidOptionsAndScores(t *testing.T) {
	for _, mutate := range []func(*FusionOptions){
		func(o *FusionOptions) { o.Method = "other" }, func(o *FusionOptions) { o.Normalization = "other" },
		func(o *FusionOptions) { o.RankConstant = -1 }, func(o *FusionOptions) { o.RankConstant = math.Inf(1) },
		func(o *FusionOptions) { o.BM25Weight = -1 }, func(o *FusionOptions) { o.CosineWeight = math.NaN() },
		func(o *FusionOptions) { o.BM25Weight = 0; o.CosineWeight = 0 },
		func(o *FusionOptions) { o.Method = FusionPower; o.Power = 0 }, func(o *FusionOptions) { o.Method = FusionPower; o.Power = math.Inf(1) },
		func(o *FusionOptions) { o.Method = FusionSoftmax; o.BM25Temperature = 0 }, func(o *FusionOptions) { o.Method = FusionSmoothRRF; o.CosineTemperature = math.NaN() },
	} {
		o := testFusion(FusionRRF)
		mutate(o)
		require.Error(t, o.Validate())
	}
	for _, method := range []FusionMethod{FusionSoftmax, FusionLinear, FusionSmoothRRF} {
		for _, score := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
			_, err := fuseCandidates(fusionRecipe(method), [][]Candidate{{{UUID: "a", Score: score}}, nil}, 0)
			require.Error(t, err)
		}
	}
	r := fusionRecipe(FusionRRF)
	r.Fusion.BM25Weight = math.MaxFloat64
	r.Fusion.CosineWeight = math.MaxFloat64
	_, err := fuseCandidates(r, [][]Candidate{{{UUID: "a"}}, {{UUID: "a"}}}, 0)
	require.Error(t, err)
}

func TestFusionEntryNodeFactAndCEWindow(t *testing.T) {
	for _, builtin := range []*Recipe{&NodeHybridRRF, &EdgeHybridRRF} {
		t.Run(builtin.Scope.String(), func(t *testing.T) {
			env := newSearchEnv(t, defaultEmbedder())
			r := builtin.Clone()
			r.Fusion = testFusion(FusionLinear)
			r.Fusion.CosineWeight = 0
			candidates := []Candidate{{UUID: "a", Score: 0}, {UUID: "b", Score: 5}}
			env.node.responses[MethodBM25] = candidates
			env.edge.responses[MethodBM25] = candidates
			for _, id := range []string{"a", "b"} {
				env.reader.nodes[id] = models.EntityNode{UUID: id, Name: id}
				env.reader.edges[id] = models.EntityEdge{UUID: id, Fact: id}
			}
			res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: r})
			require.NoError(t, err)
			if r.Scope == ScopeNode {
				require.Equal(t, "b", res.Nodes[0].UUID)
			} else {
				require.Equal(t, "b", res.Edges[0].UUID)
			}
		})
	}
	for _, builtin := range []*Recipe{&NodeHybridRRF, &EdgeHybridRRF} {
		t.Run(builtin.Scope.String()+" CE window", func(t *testing.T) {
			env := newSearchEnv(t, defaultEmbedder())
			r := builtin.Clone()
			r.Limit = 40
			r.Reranker = RerankerCrossEncoder
			r.Fusion = testFusion(FusionLinear)
			r.Fusion.CosineWeight = 0
			for i := range 31 {
				id := fmt.Sprintf("n-%02d", i)
				candidate := Candidate{UUID: id, Score: float64(i)}
				env.node.responses[MethodBM25] = append(env.node.responses[MethodBM25], candidate)
				env.edge.responses[MethodBM25] = append(env.edge.responses[MethodBM25], candidate)
				env.reader.nodes[id] = models.EntityNode{UUID: id, Name: id}
				env.reader.edges[id] = models.EntityEdge{UUID: id, Fact: id}
				env.reranker.scores[id] = 0.9
			}
			res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: r})
			require.NoError(t, err)
			texts := rerankedTexts(t, env)
			require.Len(t, texts, 30)
			require.Equal(t, "n-30", texts[0])
			require.NotContains(t, texts, "n-00")
			require.True(t, res.RerankTruncated)
		})
	}

}

func TestFusionRejectedBeforeRetrieval(t *testing.T) {
	for _, mutate := range []func(*Recipe){
		func(r *Recipe) { r.Fusion.Method = "invalid" }, func(r *Recipe) { r.Methods = append(r.Methods, MethodBFS) },
		func(r *Recipe) { r.Scope = ScopeCommunity }, func(r *Recipe) { r.Scope = ScopeEpisode }, func(r *Recipe) { r.Reranker = RerankerMMR }, func(r *Recipe) { r.Reranker = RerankerEpisodeMentions },
	} {
		r := fusionRecipe(FusionRRF)
		mutate(&r)
		env := newSearchEnv(t, defaultEmbedder())
		_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &r})
		require.Error(t, err)
		require.Empty(t, env.node.callsFor(MethodBM25))
		require.Empty(t, env.edge.callsFor(MethodBM25))
	}
	env := newSearchEnv(t, defaultEmbedder())
	valid := fusionRecipe(FusionRRF)
	invalid := *EdgeHybridRRF.Clone()
	invalid.Fusion = testFusion(FusionRRF)
	invalid.Fusion.Power = math.NaN()
	invalid.Fusion.Method = FusionPower
	_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Combined: &CombinedRecipe{Node: &valid, Edge: &invalid, Limit: 10}})
	require.Error(t, err)
	require.Empty(t, env.node.callsFor(MethodBM25))
	fake := &fakeSearcher{responses: map[Method][]Candidate{}}
	_, err = Run(t.Context(), fake, invalid, Query{Text: "q"}, nil)
	require.Error(t, err)
}

func TestFusionExtremeDifferencesWithLargeTemperature(t *testing.T) {
	r := fusionRecipe(FusionSoftmax)
	r.Fusion.BM25Temperature = math.MaxFloat64
	r.Fusion.CosineWeight = 0
	window := []Candidate{{UUID: "a", Score: math.MaxFloat64}, {UUID: "b", Score: -math.MaxFloat64}}
	out, err := fuseCandidates(r, [][]Candidate{window, nil}, 0)
	require.NoError(t, err)
	require.InDelta(t, 1/(1+math.Exp(-2)), out[0].Score, 1e-12)
	r.Fusion.Method = FusionSmoothRRF
	out, err = fuseCandidates(r, [][]Candidate{window, nil}, 0)
	require.NoError(t, err)
	require.InDelta(t, 1/(1+1/(1+math.Exp(2))), out[0].Score, 1e-12)
}

func TestRunHonorsConfiguredFusion(t *testing.T) {
	fake := &fakeSearcher{responses: map[Method][]Candidate{MethodBM25: {{UUID: "a", Score: 0}, {UUID: "b", Score: 10}}}}
	r := EdgeHybridRRF.Clone()
	r.Fusion = testFusion(FusionLinear)
	r.Fusion.CosineWeight = 0
	out, err := Run(t.Context(), fake, *r, Query{Text: "q"}, nil)
	require.NoError(t, err)
	require.Equal(t, "b", out[0].UUID)
	require.Equal(t, 1.0, out[0].Score)
}
