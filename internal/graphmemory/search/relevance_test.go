package search

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/stretchr/testify/require"
)

func TestSearchBM25AdmissionBeforeFusion(t *testing.T) {
	for _, builtin := range []*Recipe{&NodeHybridRRF, &EdgeHybridRRF} {
		for _, tc := range []struct {
			name     string
			floor    float64
			semantic bool
			want     []string
		}{
			{name: "disabled", semantic: true, want: []string{"weak", "equal", "strong", "rescued", "semantic"}},
			{name: "strict floor", floor: 1, semantic: true, want: []string{"strong", "rescued", "semantic"}},
			{name: "vector channel survives", floor: 4, semantic: true, want: []string{"rescued", "semantic"}},
			{name: "all rejected", floor: 4},
		} {
			t.Run(builtin.Name+"/"+tc.name, func(t *testing.T) {
				env := newSearchEnv(t, defaultEmbedder())
				lexical := []Candidate{{UUID: "strong", Score: 2}, {UUID: "equal", Score: 1}, {UUID: "weak", Score: 0.5}, {UUID: "rescued", Score: 0.25}}
				var semantic []Candidate
				if tc.semantic {
					semantic = []Candidate{{UUID: "semantic", Score: 0.9}, {UUID: "rescued", Score: 0.8}}
				}
				env.node.responses[MethodBM25] = lexical
				env.edge.responses[MethodBM25] = lexical
				env.node.responses[MethodCosineSimilarity] = semantic
				env.edge.responses[MethodCosineSimilarity] = semantic
				for _, uuid := range []string{"weak", "equal", "strong", "rescued", "semantic"} {
					env.reader.nodes[uuid] = models.EntityNode{UUID: uuid, Name: uuid}
					env.reader.edges[uuid] = models.EntityEdge{UUID: uuid, Fact: uuid}
				}
				recipe := builtin.Clone()
				recipe.Limit = 5
				recipe.BM25MinScore = tc.floor
				log := &observationLog{}
				res, err := Entry(t.Context(), env.deps, SearchInput{Query: "query", Recipe: recipe, Observer: log.observe})
				require.NoError(t, err)
				var uuids []string
				for _, node := range res.Nodes {
					uuids = append(uuids, node.UUID)
				}
				for _, edge := range res.Edges {
					uuids = append(uuids, edge.UUID)
				}
				require.ElementsMatch(t, tc.want, uuids)
				observations := log.all()
				require.Len(t, observations, 2)
				require.Equal(t, 4, observations[0].Count)
				require.Equal(t, 0.25, observations[0].Min)
				require.Equal(t, tc.floor > 0, observations[0].HasThreshold)
				require.Equal(t, lexical, env.node.responses[MethodBM25])
				require.Equal(t, lexical, env.edge.responses[MethodBM25])
				require.Zero(t, builtin.BM25MinScore)
			})
		}
	}
}

func TestRunBM25AdmissionBeforeFusion(t *testing.T) {
	fake := &fakeSearcher{responses: map[Method][]Candidate{
		MethodBM25:             {{UUID: "strong", Score: 2}, {UUID: "equal", Score: 1}, {UUID: "weak", Score: 0.5}},
		MethodCosineSimilarity: {{UUID: "semantic", Score: 0.9}},
	}}
	recipe := EdgeHybridRRF.Clone()
	recipe.Limit = 2
	recipe.BM25MinScore = 1
	results, err := Run(t.Context(), fake, *recipe, Query{Text: "query", Embedding: testVector(4)}, nil)
	require.NoError(t, err)
	require.Equal(t, []Candidate{{UUID: "strong", Score: 1}, {UUID: "semantic", Score: 1}}, results)
}
