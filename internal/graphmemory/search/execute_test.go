package search

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// observationLog records channel measurements. One search may run its
// scopes concurrently, so appends are synchronized.
type observationLog struct {
	mu           sync.Mutex
	observations []ScoreObservation
}

func (l *observationLog) observe(observation ScoreObservation) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.observations = append(l.observations, observation)
}

func (l *observationLog) all() []ScoreObservation {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.observations)
}

// scored builds a candidate window carrying explicit provider scores, in
// the given order.
func scored(scores ...float64) []Candidate {
	out := make([]Candidate, len(scores))
	for i, score := range scores {
		out[i] = Candidate{UUID: fmt.Sprintf("cand-%02d", i), Score: score}
	}
	return out
}

// floorNodeSearcher models the provider's candidate admission: a
// similarity query returns only the candidates scoring strictly above the
// score floor, and never more than the requested limit.
type floorNodeSearcher struct {
	scores []float64
}

func (f *floorNodeSearcher) NodeCandidates(_ context.Context, _ Method, _ Query, limit int, minScore float64, _ *NodeSearchFilter) ([]Candidate, error) {
	var out []Candidate
	for i, score := range f.scores {
		if len(out) == limit {
			break
		}
		if score <= minScore {
			continue
		}
		out = append(out, Candidate{UUID: fmt.Sprintf("floor-%02d", i), Score: score})
	}
	return out, nil
}

// TestObservationReportedPerChannelBeforeFusion drives the node family
// with known cosine and lexical candidates and asserts the measurement
// fields a downstream recorder depends on.
func TestObservationReportedPerChannelBeforeFusion(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = scored(3.5, 1.25)
	env.node.responses[MethodCosineSimilarity] = scored(0.8, 0.6, 0.75)
	log := &observationLog{}

	_, err := Entry(t.Context(), env.deps, SearchInput{
		Query:    "q",
		Recipe:   &NodeHybridRRF,
		Observer: log.observe,
	})
	require.NoError(t, err)

	observations := log.all()
	require.Len(t, observations, 2)
	lexical, semantic := observations[0], observations[1]
	assert.Equal(t, MethodBM25, lexical.Method)
	assert.Equal(t, 2, lexical.Count)
	assert.Equal(t, 1.25, lexical.Min)
	assert.Equal(t, 3.5, lexical.Max)
	assert.False(t, lexical.CosineConverted)
	assert.False(t, lexical.HasThreshold)
	assert.Equal(t, MethodCosineSimilarity, semantic.Method)
	assert.Equal(t, 3, semantic.Count)
	assert.InDelta(t, 0.2, semantic.Min, 1e-9)
	assert.InDelta(t, 0.6, semantic.Max, 1e-9)
	assert.True(t, semantic.CosineConverted)
	assert.True(t, semantic.HasThreshold)
}

// TestObservationHasThresholdEffective proves threshold presence derives
// from each channel's actual floor mechanics rather than method identity:
// every recipe-reachable cosine floor filters the provider query (the
// inherited 0.6 and an explicit zero alike), while a BM25 floor reports
// presence only when positive, because zero disables the engine filter.
func TestObservationHasThresholdEffective(t *testing.T) {
	t.Parallel()
	inherited := NodeHybridRRF.Clone()

	explicitCosineZero := NodeHybridRRF.Clone()
	explicitCosineZero.MinScore = 0

	positiveBM25 := NodeHybridRRF.Clone()
	positiveBM25.BM25MinScore = 1.5

	explicitZeroBM25 := NodeHybridRRF.Clone()
	explicitZeroBM25.BM25MinScore = 0

	bothFloors := NodeHybridRRF.Clone()
	bothFloors.MinScore = 0.6
	bothFloors.BM25MinScore = 1.5

	for _, tc := range []struct {
		name   string
		recipe *Recipe
		method Method
		want   bool
	}{
		{name: "inherited default cosine", recipe: inherited, method: MethodCosineSimilarity, want: true},
		{name: "inherited default bm25", recipe: inherited, method: MethodBM25, want: false},
		{name: "explicit cosine zero", recipe: explicitCosineZero, method: MethodCosineSimilarity, want: true},
		{name: "positive bm25", recipe: positiveBM25, method: MethodBM25, want: true},
		{name: "explicit zero bm25", recipe: explicitZeroBM25, method: MethodBM25, want: false},
		{name: "both floors cosine", recipe: bothFloors, method: MethodCosineSimilarity, want: true},
		{name: "both floors bm25", recipe: bothFloors, method: MethodBM25, want: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newSearchEnv(t, defaultEmbedder())
			env.node.responses[MethodBM25] = scored(3.0, 0.5)
			env.node.responses[MethodCosineSimilarity] = scored(0.9, 0.8)
			log := &observationLog{}

			_, err := Entry(t.Context(), env.deps, SearchInput{Query: "query", Recipe: tc.recipe, Observer: log.observe})
			require.NoError(t, err)

			observations := log.all()
			require.Len(t, observations, 2)
			var observation *ScoreObservation
			for i := range observations {
				if observations[i].Method == tc.method {
					observation = &observations[i]
					break
				}
			}
			require.NotNil(t, observation)
			require.Equal(t, tc.want, observation.HasThreshold)
		})
	}
}

// TestObservationCountIsPostLimitWindow proves the count is the window the
// provider returned at the doubled budget, not the final result limit.
func TestObservationCountIsPostLimitWindow(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	recipe := NodeHybridRRF.Clone()
	recipe.Limit = 2
	env.node.responses[MethodBM25] = scored(9, 8, 7, 6)
	for _, candidate := range env.node.responses[MethodBM25] {
		env.reader.nodes[candidate.UUID] = models.EntityNode{UUID: candidate.UUID, Name: candidate.UUID}
	}
	log := &observationLog{}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe, Observer: log.observe})
	require.NoError(t, err)

	observations := log.all()
	require.Len(t, observations, 2)
	assert.Equal(t, MethodBM25, observations[0].Method)
	assert.Equal(t, 4, observations[0].Count)
	assert.Len(t, res.Nodes, 2)
	calls := env.node.callsFor(MethodBM25)
	require.Len(t, calls, 1)
	assert.Equal(t, 4, calls[0].limit)
}

// TestObservationEmittedForZeroCandidateChannels proves a search whose
// channels are all empty still reports before the empty-result return.
func TestObservationEmittedForZeroCandidateChannels(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	log := &observationLog{}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &NodeHybridRRF, Observer: log.observe})
	require.NoError(t, err)
	assert.Empty(t, res.Nodes)
	assert.Empty(t, res.Edges)

	observations := log.all()
	require.Len(t, observations, 2)
	assert.Equal(t, MethodBM25, observations[0].Method)
	assert.Equal(t, 0, observations[0].Count)
	assert.Equal(t, MethodCosineSimilarity, observations[1].Method)
	assert.Equal(t, 0, observations[1].Count)
}

// TestObservationCosineConversion proves the provider's normalized
// similarity is converted back to raw cosine before reporting.
func TestObservationCosineConversion(t *testing.T) {
	t.Parallel()
	recipe := &Recipe{
		Name:     "obs-cosine",
		Scope:    ScopeNode,
		Methods:  []Method{MethodCosineSimilarity},
		Reranker: RerankerRRF,
		Limit:    10,
		MinScore: 0.6,
	}
	cases := []struct {
		provider float64
		raw      float64
	}{
		{provider: 1.0, raw: 1.0},
		{provider: 0.6, raw: 0.2},
		{provider: 0.5, raw: 0.0},
		{provider: 0.0, raw: -1.0},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("provider_%.1f", tc.provider), func(t *testing.T) {
			t.Parallel()
			env := newSearchEnv(t, defaultEmbedder())
			env.node.responses[MethodCosineSimilarity] = scored(tc.provider)
			log := &observationLog{}

			_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe, Observer: log.observe})
			require.NoError(t, err)

			observations := log.all()
			require.Len(t, observations, 1)
			assert.InDelta(t, tc.raw, observations[0].Min, 1e-9)
			assert.InDelta(t, tc.raw, observations[0].Max, 1e-9)
			assert.True(t, observations[0].CosineConverted)
			assert.True(t, observations[0].HasThreshold)
		})
	}
}

// TestObservationLexicalScoreStaysRaw proves fulltext scores pass through
// unconverted and are labeled threshold-free.
func TestObservationLexicalScoreStaysRaw(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = scored(7.5, 2.25)
	log := &observationLog{}

	_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: bm25OnlyRecipe(), Observer: log.observe})
	require.NoError(t, err)

	observations := log.all()
	require.Len(t, observations, 1)
	assert.Equal(t, MethodBM25, observations[0].Method)
	assert.Equal(t, 2.25, observations[0].Min)
	assert.Equal(t, 7.5, observations[0].Max)
	assert.False(t, observations[0].CosineConverted)
	assert.False(t, observations[0].HasThreshold)
}

// TestObservationSkipsBreadthFirstChannel proves breadth-first is not a
// scoring channel: it reports nothing while the expansion still runs and
// its appended window is never indexed as a method's window.
func TestObservationSkipsBreadthFirstChannel(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	recipe := &Recipe{
		Name:     "obs-bfs",
		Scope:    ScopeNode,
		Methods:  []Method{MethodBM25, MethodCosineSimilarity, MethodBFS},
		Reranker: RerankerRRF,
		Limit:    10,
		MinScore: 0.6,
	}
	env.node.responses[MethodBM25] = scored(3.0)
	env.node.responses[MethodCosineSimilarity] = scored(0.9)
	log := &observationLog{}

	_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe, Observer: log.observe})
	require.NoError(t, err)

	observations := log.all()
	require.Len(t, observations, 2)
	for _, observation := range observations {
		assert.NotEqual(t, MethodBFS, observation.Method)
	}
	assert.Equal(t, MethodBM25, observations[0].Method)
	assert.Equal(t, MethodCosineSimilarity, observations[1].Method)
	// One call from the method fan-out plus one from the expansion pass.
	assert.Len(t, env.node.callsFor(MethodBFS), 2)
}

// TestNoObserverLeavesResultsUnchanged proves measurement is transparent:
// a nil observer changes nothing, and the recorder on the second call saw
// observations, so the comparison is not between two unmeasured searches.
func TestNoObserverLeavesResultsUnchanged(t *testing.T) {
	t.Parallel()
	script := func(env *searchEnv) {
		env.node.responses[MethodBM25] = scored(4.5, 2.0)
		env.node.responses[MethodCosineSimilarity] = scored(0.9, 0.7)
		env.reader.nodes["cand-00"] = models.EntityNode{UUID: "cand-00", Name: "first"}
		env.reader.nodes["cand-01"] = models.EntityNode{UUID: "cand-01", Name: "second"}
	}
	plainEnv := newSearchEnv(t, defaultEmbedder())
	script(plainEnv)
	observedEnv := newSearchEnv(t, defaultEmbedder())
	script(observedEnv)
	log := &observationLog{}

	nilResults, err := Entry(t.Context(), plainEnv.deps, SearchInput{Query: "q", Recipe: &NodeHybridRRF})
	require.NoError(t, err)
	observedResults, err := Entry(t.Context(), observedEnv.deps, SearchInput{Query: "q", Recipe: &NodeHybridRRF, Observer: log.observe})
	require.NoError(t, err)

	require.NotEmpty(t, nilResults.Nodes)
	assert.Equal(t, nilResults, observedResults)
	assert.Len(t, log.all(), 2)
}

// TestObservationReportedForFactFamily proves the fact family reports its
// channels in method order with the scripted window sizes.
func TestObservationReportedForFactFamily(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.edge.responses[MethodBM25] = scored(6.5, 4.0, 1.5)
	env.edge.responses[MethodCosineSimilarity] = scored(0.85)
	env.reader.edges["cand-00"] = models.EntityEdge{UUID: "cand-00", Fact: "a fact"}
	log := &observationLog{}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &EdgeHybridRRF, Observer: log.observe})
	require.NoError(t, err)

	observations := log.all()
	require.Len(t, observations, 2)
	assert.Equal(t, MethodBM25, observations[0].Method)
	assert.Equal(t, 3, observations[0].Count)
	assert.Equal(t, MethodCosineSimilarity, observations[1].Method)
	assert.Equal(t, 1, observations[1].Count)
	assert.Len(t, res.Edges, 1)
}

// TestObservationRespectsStrictProviderFloor drives a fake searcher that
// models the provider's admission predicate: only candidates scoring
// STRICTLY above the similarity floor are admitted, so a candidate exactly
// at the floor never reaches the search layer and cannot reach the
// observer. The ingestion similarity queries and the search-path admission
// points that censor this sample all apply that strict comparison
// (driver/search_ingest_similarity.go, driver/search_scopes.go,
// driver/search_searcher.go). The conversion cases above show the scaling
// math alone; they do not imply that an at-floor candidate survives
// admission.
func TestObservationRespectsStrictProviderFloor(t *testing.T) {
	t.Parallel()
	recipe := &Recipe{
		Name:     "obs-floor",
		Scope:    ScopeNode,
		Methods:  []Method{MethodCosineSimilarity},
		Reranker: RerankerRRF,
		Limit:    10,
		MinScore: 0.6,
	}

	t.Run("floor and below are excluded", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		env.deps.Searchers = &fakeScopeSearchers{set: ScopeSearcherSet{
			Node: &floorNodeSearcher{scores: []float64{0.5, 0.6, 0.65}},
		}}
		env.reader.nodes["floor-02"] = models.EntityNode{UUID: "floor-02", Name: "admitted"}
		log := &observationLog{}

		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe, Observer: log.observe})
		require.NoError(t, err)

		observations := log.all()
		require.Len(t, observations, 1)
		assert.Equal(t, 1, observations[0].Count)
		assert.InDelta(t, 0.3, observations[0].Min, 1e-9)
		assert.InDelta(t, 0.3, observations[0].Max, 1e-9)
		assert.Len(t, res.Nodes, 1)
	})

	t.Run("provider bound caps the window", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		scores := make([]float64, 0, 30)
		for i := range 30 {
			scores = append(scores, 0.7+float64(i)*0.01)
		}
		env.deps.Searchers = &fakeScopeSearchers{set: ScopeSearcherSet{
			Node: &floorNodeSearcher{scores: scores},
		}}
		capped := recipe.Clone()
		capped.Limit = 5
		log := &observationLog{}

		_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: capped, Observer: log.observe})
		require.NoError(t, err)

		observations := log.all()
		require.Len(t, observations, 1)
		assert.Equal(t, 10, observations[0].Count)
	})
}

// TestCandidateObservationsReportedPerCandidate proves each scoring channel
// reports its whole provider window in order, with the cosine leg admitted
// and the lexical leg carrying the engine-side admission verdict. The
// lexical floor is applied AFTER the observation, so a below-floor
// candidate is still reported.
func TestCandidateObservationsReportedPerCandidate(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	recipe := NodeHybridRRF.Clone()
	recipe.BM25MinScore = 1.0
	env.node.responses[MethodBM25] = scored(3.5, 0.5, 1.25)
	env.node.responses[MethodCosineSimilarity] = scored(0.8, 0.6)
	log := &observationLog{}

	_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe, Observer: log.observe})
	require.NoError(t, err)

	observations := log.all()
	require.Len(t, observations, 2)
	lexical, semantic := observations[0], observations[1]

	require.Len(t, lexical.Candidates, 3)
	assert.Equal(t, 3, lexical.Count)
	assert.Equal(t, "cand-00", lexical.Candidates[0].UUID)
	assert.Equal(t, "cand-01", lexical.Candidates[1].UUID)
	assert.Equal(t, "cand-02", lexical.Candidates[2].UUID)
	assert.True(t, lexical.Candidates[0].Admitted)
	assert.False(t, lexical.Candidates[1].Admitted)
	assert.True(t, lexical.Candidates[2].Admitted)
	for _, candidate := range lexical.Candidates {
		assert.Equal(t, MethodBM25, candidate.Method)
		assert.Zero(t, candidate.CosineRaw)
	}

	require.Len(t, semantic.Candidates, 2)
	assert.Equal(t, 2, semantic.Count)
	assert.True(t, semantic.Candidates[0].Admitted)
	assert.True(t, semantic.Candidates[1].Admitted)
	assert.InDelta(t, 0.6, semantic.Candidates[0].CosineRaw, 1e-9) // 2*0.8 - 1
	assert.InDelta(t, 0.2, semantic.Candidates[1].CosineRaw, 1e-9) // 2*0.6 - 1
}

// TestCandidateObservationCosineAdmittedOnlyLimit documents the censored
// rejects limit: the provider applies the cosine floor inside the query, so
// the observation boundary can only see the admitted set. The fake models
// that provider admission exactly.
func TestCandidateObservationCosineAdmittedOnlyLimit(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.deps.Searchers = &fakeScopeSearchers{set: ScopeSearcherSet{
		Node: &floorNodeSearcher{scores: []float64{0.5, 0.6, 0.65}},
	}}
	recipe := &Recipe{
		Name:     "obs-cosine-only",
		Scope:    ScopeNode,
		Methods:  []Method{MethodCosineSimilarity},
		Reranker: RerankerRRF,
		Limit:    10,
		MinScore: 0.6,
	}
	log := &observationLog{}

	_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe, Observer: log.observe})
	require.NoError(t, err)

	observations := log.all()
	require.Len(t, observations, 1)
	require.Len(t, observations[0].Candidates, 1)
	assert.Equal(t, "floor-02", observations[0].Candidates[0].UUID)
	assert.True(t, observations[0].Candidates[0].Admitted)
	assert.InDelta(t, 0.3, observations[0].Candidates[0].CosineRaw, 1e-9) // 2*0.65 - 1
}

// TestCandidateObservationCountMatchesChannel proves Count equals the
// candidate slice length and the slice preserves provider window order even
// when the final result limit is smaller. The zero-scored candidate pins the
// disabled-floor branch: a zero BM25 floor admits every candidate, including
// one exactly at zero.
func TestCandidateObservationCountMatchesChannel(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	recipe := NodeHybridRRF.Clone()
	recipe.Limit = 2
	env.node.responses[MethodBM25] = scored(9, 8, 7, 0)
	log := &observationLog{}

	_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe, Observer: log.observe})
	require.NoError(t, err)

	observations := log.all()
	require.Len(t, observations, 2)
	lexical := observations[0]
	assert.Equal(t, 4, lexical.Count)
	require.Len(t, lexical.Candidates, lexical.Count)
	for i, candidate := range lexical.Candidates {
		assert.Equal(t, fmt.Sprintf("cand-%02d", i), candidate.UUID)
		assert.True(t, candidate.Admitted, "a zero BM25 floor must admit every candidate")
	}
	assert.Zero(t, lexical.Candidates[3].Score)
}

// TestCandidateObservationCarriesNoContent feeds text and names through the
// fakes and asserts none of it reaches an observation: the only string
// fields are method names and candidate identities.
func TestCandidateObservationCarriesNoContent(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	const queryText = "secret query about bicycles"
	const leakedName = "Audit Leaked Name"
	env.node.responses[MethodBM25] = scored(3.5, 1.25)
	env.node.responses[MethodCosineSimilarity] = scored(0.8, 0.6)
	for _, method := range []Method{MethodBM25, MethodCosineSimilarity} {
		for _, candidate := range env.node.responses[method] {
			env.reader.nodes[candidate.UUID] = models.EntityNode{UUID: candidate.UUID, Name: leakedName}
		}
	}
	log := &observationLog{}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: queryText, Recipe: &NodeHybridRRF, Observer: log.observe})
	require.NoError(t, err)

	// The decoy name did traverse hydration, so its absence from the
	// observations below is a property of the observation type, not of an
	// unused fixture.
	require.NotEmpty(t, res.Nodes)
	for _, node := range res.Nodes {
		assert.Equal(t, leakedName, node.Name)
	}

	allowedMethods := map[string]bool{
		MethodBM25.String():             true,
		MethodCosineSimilarity.String(): true,
	}
	observations := log.all()
	require.Len(t, observations, 2)
	for _, observation := range observations {
		assert.True(t, allowedMethods[observation.Method.String()])
		for _, candidate := range observation.Candidates {
			assert.True(t, allowedMethods[candidate.Method.String()])
			assert.Regexp(t, `^cand-[0-9]{2}$`, candidate.UUID)
			assert.NotContains(t, candidate.UUID, queryText)
			assert.NotContains(t, candidate.UUID, leakedName)
			assert.NotContains(t, candidate.Method.String(), queryText)
			assert.NotContains(t, candidate.Method.String(), leakedName)
		}
	}
}

// A node rerank document is the name alone: summaries with content and
// whitespace-only summaries both produce exactly the name.
func TestNodeRerankDocumentIsNameOnly(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("n-1", "n-2", "n-3")
	env.reader.nodes["n-1"] = models.EntityNode{UUID: "n-1", Name: "Ada", Summary: "first entity"}
	env.reader.nodes["n-2"] = models.EntityNode{UUID: "n-2", Name: "Belle"}
	env.reader.nodes["n-3"] = models.EntityNode{UUID: "n-3", Name: "Cleo", Summary: "   "}
	for _, name := range []string{"Ada", "Belle", "Cleo"} {
		env.reranker.scores[name] = 0.9
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: nodeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, []string{"Ada", "Belle", "Cleo"}, rerankedTexts(t, env),
		"the cross-encoder receives names only, never summary text")
	require.Len(t, res.Nodes, 3)
	assert.Equal(t, []string{"n-1", "n-2", "n-3"}, nodeUUIDs(res.Nodes),
		"every reranked name maps back to its node UUID")
}

// A fact rerank document is the fact text exactly: endpoint identities and
// the relation name are not appended.
func TestFactRerankDocumentIsFactOnly(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.edge.responses[MethodBM25] = candidatesOf("e-1", "e-2")
	env.reader.edges["e-1"] = models.EntityEdge{
		UUID: "e-1", SourceNodeUUID: "n-1", TargetNodeUUID: "n-2", Name: "WROTE", Fact: "Ada wrote notes",
	}
	env.reader.edges["e-2"] = models.EntityEdge{
		UUID: "e-2", SourceNodeUUID: "n-2", TargetNodeUUID: "n-3", Name: "MET", Fact: "Ada met Belle",
	}
	for _, fact := range []string{"Ada wrote notes", "Ada met Belle"} {
		env.reranker.scores[fact] = 0.9
	}

	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: edgeCERecipe(10, 0)})
	require.NoError(t, err)
	assert.Equal(t, []string{"Ada wrote notes", "Ada met Belle"}, rerankedTexts(t, env),
		"the cross-encoder receives each fact text exactly, with no endpoints or relation name")
	require.Len(t, res.Edges, 2)
}
