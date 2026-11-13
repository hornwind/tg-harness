package search

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// fixtureScopeConfig is one scope config of the frozen recipe snapshot.
type fixtureScopeConfig struct {
	SearchMethods []string `json:"search_methods"`
	Reranker      string   `json:"reranker"`
	SimMinScore   float64  `json:"sim_min_score"`
	MMRLambda     float64  `json:"mmr_lambda"`
	BFSMaxDepth   int      `json:"bfs_max_depth"`
}

type fixtureConfig struct {
	Edge             *fixtureScopeConfig `json:"edge_config"`
	Node             *fixtureScopeConfig `json:"node_config"`
	Episode          *fixtureScopeConfig `json:"episode_config"`
	Community        *fixtureScopeConfig `json:"community_config"`
	Limit            int                 `json:"limit"`
	RerankerMinScore float64             `json:"reranker_min_score"`
}

type fixtureRecipe struct {
	Name   string        `json:"name"`
	Config fixtureConfig `json:"config"`
}

type recipesFixtureDoc struct {
	Recipes []fixtureRecipe `json:"recipes"`
}

func loadRecipesFixture(t *testing.T) recipesFixtureDoc {
	t.Helper()
	raw, err := os.ReadFile("../testdata/parity/recipes/recipes.json")
	if err != nil {
		t.Fatalf("read fixture: %s", err)
	}
	var doc recipesFixtureDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode fixture: %s", err)
	}
	return doc
}

var fixtureMethods = map[string]Method{
	"bm25":                 MethodBM25,
	"cosine_similarity":    MethodCosineSimilarity,
	"breadth_first_search": MethodBFS,
}

var fixtureRerankers = map[string]RerankerKind{
	"reciprocal_rank_fusion": RerankerRRF,
	"mmr":                    RerankerMMR,
	"cross_encoder":          RerankerCrossEncoder,
	"node_distance":          RerankerNodeDistance,
	"episode_mentions":       RerankerEpisodeMentions,
}

// flatRecipeVars names every flat public recipe value by its upstream
// singleton name, EDGE_HYBRID_SEARCH_RRF included even though its value
// lives in edge_hybrid_rrf.go.
func flatRecipeVars() map[string]Recipe {
	return map[string]Recipe{
		"EDGE_HYBRID_SEARCH_RRF":                EdgeHybridRRF,
		"EDGE_HYBRID_SEARCH_MMR":                EdgeHybridMMR,
		"EDGE_HYBRID_SEARCH_NODE_DISTANCE":      EdgeNodeDistance,
		"EDGE_HYBRID_SEARCH_EPISODE_MENTIONS":   EdgeEpisodeMentions,
		"EDGE_HYBRID_SEARCH_CROSS_ENCODER":      EdgeCrossEncoder,
		"NODE_HYBRID_SEARCH_RRF":                NodeHybridRRF,
		"NODE_HYBRID_SEARCH_MMR":                NodeHybridMMR,
		"NODE_HYBRID_SEARCH_NODE_DISTANCE":      NodeNodeDistance,
		"NODE_HYBRID_SEARCH_EPISODE_MENTIONS":   NodeEpisodeMentions,
		"NODE_HYBRID_SEARCH_CROSS_ENCODER":      NodeCrossEncoder,
		"COMMUNITY_HYBRID_SEARCH_RRF":           CommunityHybridRRF,
		"COMMUNITY_HYBRID_SEARCH_MMR":           CommunityHybridMMR,
		"COMMUNITY_HYBRID_SEARCH_CROSS_ENCODER": CommunityCrossEncoder,
	}
}

func combinedRecipeVars() map[string]CombinedRecipe {
	return map[string]CombinedRecipe{
		"COMBINED_HYBRID_SEARCH_RRF":           CombinedHybridRRF,
		"COMBINED_HYBRID_SEARCH_MMR":           CombinedHybridMMR,
		"COMBINED_HYBRID_SEARCH_CROSS_ENCODER": CombinedHybridCrossEncoder,
	}
}

// assertScopeConfig checks one recipe value against one frozen scope
// config: the method list in order, the reranker, the similarity minimum
// and the MMR lambda. The frozen lambda 0.5 (the default) maps to the Go
// zero value; only the explicit override 1 is carried as a non-zero
// field.
func assertScopeConfig(t *testing.T, got Recipe, want fixtureScopeConfig, context string) {
	t.Helper()
	if len(got.Methods) != len(want.SearchMethods) {
		t.Fatalf("%s: %d methods (%v), want %d (%v)", context, len(got.Methods), got.Methods, len(want.SearchMethods), want.SearchMethods)
	}
	for i, name := range want.SearchMethods {
		method, ok := fixtureMethods[name]
		if !ok {
			t.Fatalf("%s: fixture method %q has no mapping", context, name)
		}
		if got.Methods[i] != method {
			t.Errorf("%s: method %d = %v, want %v (%q)", context, i, got.Methods[i], method, name)
		}
	}
	reranker, ok := fixtureRerankers[want.Reranker]
	if !ok {
		t.Fatalf("%s: fixture reranker %q has no mapping", context, want.Reranker)
	}
	if got.Reranker != reranker {
		t.Errorf("%s: reranker = %v, want %v (%q)", context, got.Reranker, reranker, want.Reranker)
	}
	if got.MinScore != want.SimMinScore {
		t.Errorf("%s: sim min score = %v, want %v", context, got.MinScore, want.SimMinScore)
	}
	wantLambda := 0.0
	if want.MMRLambda == 1 {
		wantLambda = 1
	}
	if got.MMRLambda != wantLambda {
		t.Errorf("%s: MMR lambda = %v, want %v (the frozen %v: default 0.5 maps to the zero value, only 1 is explicit)", context, got.MMRLambda, wantLambda, want.MMRLambda)
	}
}

// TestRecipeTableMatchesFrozenFixtures walks the frozen recipe snapshot
// and checks every one of the 16 public values against it: each scope
// config the fixture carries is present with its exact method list,
// reranker, similarity minimum and MMR lambda, each null config is
// absent, and the shared limit and reranker minimum match.
func TestRecipeTableMatchesFrozenFixtures(t *testing.T) {
	t.Parallel()
	doc := loadRecipesFixture(t)
	flat := flatRecipeVars()
	combined := combinedRecipeVars()
	if len(doc.Recipes) != 16 {
		t.Fatalf("%d fixture recipes, want the pinned 16", len(doc.Recipes))
	}
	if len(flat) != 13 || len(combined) != 3 {
		t.Fatalf("public values: %d flat + %d combined, want 13 + 3", len(flat), len(combined))
	}
	for _, fixture := range doc.Recipes {
		t.Run(fixture.Name, func(t *testing.T) {
			t.Parallel()
			if recipe, ok := flat[fixture.Name]; ok {
				checkFlatRecipeScopes(t, recipe, fixture)
				if recipe.Limit != fixture.Config.Limit {
					t.Errorf("limit = %d, want the fixture %d", recipe.Limit, fixture.Config.Limit)
				}
				if recipe.RerankerMinScore != fixture.Config.RerankerMinScore {
					t.Errorf("reranker min score = %v, want the fixture %v", recipe.RerankerMinScore, fixture.Config.RerankerMinScore)
				}
				return
			}
			recipe, ok := combined[fixture.Name]
			if !ok {
				t.Fatalf("fixture recipe %q maps to no public value", fixture.Name)
			}
			checkCombinedRecipeScopes(t, recipe, fixture)
			if recipe.Limit != fixture.Config.Limit {
				t.Errorf("combined limit = %d, want the fixture %d", recipe.Limit, fixture.Config.Limit)
			}
			if recipe.RerankerMinScore != fixture.Config.RerankerMinScore {
				t.Errorf("combined reranker min score = %v, want the fixture %v", recipe.RerankerMinScore, fixture.Config.RerankerMinScore)
			}
		})
	}
}

// TestDefaultSearchRecipesAreRRFWithoutRerankerStage pins the permissive
// defaults both search tools clone: BM25 plus cosine fused by RRF, no
// cross-encoder stage, no reranker floor, and the normalized cosine default
// 0.6. A stage addition or a default change fails this pin; the frozen
// fixture table above checks the same values against the upstream snapshot.
func TestDefaultSearchRecipesAreRRFWithoutRerankerStage(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name   string
		recipe Recipe
	}{
		{"node_hybrid_rrf", NodeHybridRRF},
		{"edge_hybrid_rrf", EdgeHybridRRF},
	}
	wantMethods := []Method{MethodBM25, MethodCosineSimilarity}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if tc.recipe.Reranker != RerankerRRF {
				t.Errorf("reranker = %v, want RerankerRRF (fusion only, no cross-encoder stage by default)", tc.recipe.Reranker)
			}
			if tc.recipe.RerankerMinScore != 0 {
				t.Errorf("reranker min score = %v, want 0 (fusion threads no floor by default)", tc.recipe.RerankerMinScore)
			}
			if tc.recipe.MinScore != 0.6 {
				t.Errorf("min score = %v, want the normalized default 0.6", tc.recipe.MinScore)
			}
			if !slices.Equal(tc.recipe.Methods, wantMethods) {
				t.Errorf("methods = %v, want %v in order", tc.recipe.Methods, wantMethods)
			}
		})
	}
}

// checkFlatRecipeScopes asserts the exactly-one-scope shape of a flat
// recipe against the fixture's null pattern, then checks that one config.
func checkFlatRecipeScopes(t *testing.T, recipe Recipe, fixture fixtureRecipe) {
	t.Helper()
	positions := []struct {
		want Scope
		cfg  *fixtureScopeConfig
		name string
	}{
		{ScopeEdge, fixture.Config.Edge, "edge_config"},
		{ScopeNode, fixture.Config.Node, "node_config"},
		{ScopeEpisode, fixture.Config.Episode, "episode_config"},
		{ScopeCommunity, fixture.Config.Community, "community_config"},
	}
	var present []Scope
	for _, position := range positions {
		if position.cfg == nil {
			continue
		}
		present = append(present, position.want)
		if recipe.Scope != position.want {
			t.Fatalf("fixture carries %s but the recipe's scope is %v", position.name, recipe.Scope)
		}
		assertScopeConfig(t, recipe, *position.cfg, fixture.Name)
	}
	if len(present) != 1 {
		t.Fatalf("fixture carries %d scope configs (%v), want exactly one for a flat recipe", len(present), present)
	}
}

// checkCombinedRecipeScopes asserts the all-four-scopes shape of a
// combined recipe against the fixture, scope position by scope position.
func checkCombinedRecipeScopes(t *testing.T, recipe CombinedRecipe, fixture fixtureRecipe) {
	t.Helper()
	subs := []struct {
		sub  *Recipe
		cfg  *fixtureScopeConfig
		name string
	}{
		{recipe.Edge, fixture.Config.Edge, "edge_config"},
		{recipe.Node, fixture.Config.Node, "node_config"},
		{recipe.Episode, fixture.Config.Episode, "episode_config"},
		{recipe.Community, fixture.Config.Community, "community_config"},
	}
	for _, position := range subs {
		if position.cfg == nil {
			if position.sub != nil {
				t.Fatalf("fixture omits %s but the combined recipe carries a sub-recipe", position.name)
			}
			continue
		}
		if position.sub == nil {
			t.Fatalf("fixture carries %s but the combined recipe omits the scope", position.name)
		}
		assertScopeConfig(t, *position.sub, *position.cfg, fixture.Name+"/"+position.name)
		if position.sub.Scope == ScopeCombined {
			t.Errorf("%s: sub-recipe declares the combined scope", position.name)
		}
	}
}

// allRecipeRefs lists every public recipe value as an entry input, so
// snapshot-style tests can walk the full set.
func allRecipeRefs() []SearchInput {
	inputs := make([]SearchInput, 0, 16)
	for _, recipe := range flatRecipeVars() {
		r := recipe
		inputs = append(inputs, SearchInput{Query: "snapshot", Recipe: &r, CenterNodeUUID: strptr("n1"), BFSOriginNodeUUIDs: []string{"n1"}})
	}
	for _, recipe := range combinedRecipeVars() {
		c := recipe
		inputs = append(inputs, SearchInput{Query: "snapshot", Combined: &c, CenterNodeUUID: strptr("n1"), BFSOriginNodeUUIDs: []string{"n1"}})
	}
	return inputs
}

// snapshotRecipes marshals the shared values of all 16 recipes: the
// package-level values, not the copies allRecipeRefs built.
func snapshotRecipes(t *testing.T) []byte {
	t.Helper()
	snapshot := struct {
		Flat     map[string]Recipe         `json:"flat"`
		Combined map[string]CombinedRecipe `json:"combined"`
	}{flatRecipeVars(), combinedRecipeVars()}
	raw, err := json.Marshal(snapshot)
	if err != nil {
		t.Fatalf("marshal recipe snapshot: %s", err)
	}
	return raw
}

// TestRecipeValuesImmutable snapshots all 16 shared values, runs every
// recipe once end to end, then re-snapshots: the bytes must be equal -
// execution never writes back into a recipe value, so callers may share
// one value across concurrent calls.
func TestRecipeValuesImmutable(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	before := snapshotRecipes(t)
	for _, in := range allRecipeRefs() {
		if _, err := Entry(t.Context(), env.deps, in); err != nil {
			t.Fatalf("recipe %q failed to run: %s", recipeName(in), err)
		}
	}
	after := snapshotRecipes(t)
	if string(before) != string(after) {
		t.Error("a shared recipe value changed during execution: recipes are immutable values and execution must never write back")
	}
}

// TestCombinedMMRLambdaOverride1 pins the combined MMR recipe's lambda
// override: edge, node and community carry the explicit 1 while the
// episode scope stays on RRF with the default lambda.
func TestCombinedMMRLambdaOverride1(t *testing.T) {
	t.Parallel()
	subs := []struct {
		name string
		sub  *Recipe
	}{
		{"edge", CombinedHybridMMR.Edge},
		{"node", CombinedHybridMMR.Node},
		{"community", CombinedHybridMMR.Community},
	}
	for _, sub := range subs {
		if sub.sub.Reranker != RerankerMMR {
			t.Errorf("%s reranker = %v, want MMR", sub.name, sub.sub.Reranker)
		}
		if sub.sub.MMRLambda != 1 {
			t.Errorf("%s MMR lambda = %v, want the explicit override 1", sub.name, sub.sub.MMRLambda)
		}
	}
	if CombinedHybridMMR.Episode.Reranker != RerankerRRF {
		t.Errorf("episode reranker = %v, want RRF (the episode scope does not ride the MMR override)", CombinedHybridMMR.Episode.Reranker)
	}
	if CombinedHybridMMR.Episode.MMRLambda != 0 {
		t.Errorf("episode MMR lambda = %v, want the zero value (default 0.5, unused on RRF)", CombinedHybridMMR.Episode.MMRLambda)
	}

	// The override reaches execution: the combined run consults the
	// stored node vectors through the MMR stage and returns nodes.
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("lam-1", "lam-2")
	env.reader.nodes["lam-1"] = models.EntityNode{UUID: "lam-1", Name: "one"}
	env.reader.nodes["lam-2"] = models.EntityNode{UUID: "lam-2", Name: "two"}
	env.embeds.nodes["lam-1"] = []float64{1, 0}
	env.embeds.nodes["lam-2"] = []float64{1, 0}
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "lambda", Combined: &CombinedHybridMMR})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Nodes) != 2 {
		t.Fatalf("%d nodes returned, want both candidates ranked under the lambda override", len(res.Nodes))
	}
	if len(env.embeds.nodeLookups()) == 0 {
		t.Error("the node MMR stage never loaded stored vectors: the override did not reach execution")
	}
}

// TestCommunityCrossEncoderLimit3 pins the one non-default limit in the
// recipe table and proves it bounds the returned communities.
func TestCommunityCrossEncoderLimit3(t *testing.T) {
	t.Parallel()
	if CommunityCrossEncoder.Limit != 3 {
		t.Fatalf("community cross-encoder limit = %d, want the pinned 3", CommunityCrossEncoder.Limit)
	}
	env := newSearchEnv(t, defaultEmbedder())
	// five communities per method, ten unique names in total
	env.community.responses[MethodBM25] = candidatesOf("com-a1", "com-a2", "com-a3", "com-a4", "com-a5")
	env.community.responses[MethodCosineSimilarity] = candidatesOf("com-b1", "com-b2", "com-b3", "com-b4", "com-b5")
	for _, id := range []string{"com-a1", "com-a2", "com-a3", "com-a4", "com-a5", "com-b1", "com-b2", "com-b3", "com-b4", "com-b5"} {
		env.reader.communities[id] = models.CommunityNode{UUID: id, Name: id}
		env.reranker.scores[id] = 1
	}
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "communities", Recipe: &CommunityCrossEncoder})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Communities) != 3 {
		t.Errorf("%d communities returned, want the recipe limit 3", len(res.Communities))
	}
	// the community cross-encoder shape reranks ALL candidate names with
	// no RRF seeding and no budget truncation
	calls := env.reranker.allCalls()
	if len(calls) != 1 || len(calls[0].texts) != 10 {
		t.Errorf("reranker calls = %v, want one call over all 10 community names", calls)
	}
}

// TestCrossEncoderRecipeLimit10 pins the explicit limit-10 cross-encoder
// recipes (edge and node) against the doubled method budget: the
// candidate budget is 20 per method, but the final limit stays 10.
func TestCrossEncoderRecipeLimit10(t *testing.T) {
	t.Parallel()
	if EdgeCrossEncoder.Limit != 10 || NodeCrossEncoder.Limit != 10 {
		t.Fatalf("cross-encoder limits = %d / %d, want the pinned 10 / 10", EdgeCrossEncoder.Limit, NodeCrossEncoder.Limit)
	}
	t.Run("edge", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		var uuids []string
		for i := range 12 {
			uuids = append(uuids, fmt.Sprintf("edg-ce-%02d", i))
		}
		env.edge.responses[MethodBM25] = candidatesOf(uuids...)
		for _, id := range uuids {
			fact := fmt.Sprintf("fact %s", id)
			env.reader.edges[id] = models.EntityEdge{UUID: id, Fact: fact}
			env.reranker.scores[fact] = 1
		}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "edges", Recipe: &EdgeCrossEncoder, BFSOriginNodeUUIDs: []string{"n1"}})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Edges) != 10 {
			t.Errorf("%d edges returned, want the recipe limit 10", len(res.Edges))
		}
	})
	t.Run("node", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		var uuids []string
		for i := range 12 {
			uuids = append(uuids, fmt.Sprintf("nod-ce-%02d", i))
		}
		env.node.responses[MethodBM25] = candidatesOf(uuids...)
		for _, id := range uuids {
			env.reader.nodes[id] = models.EntityNode{UUID: id, Name: id}
			env.reranker.scores[id] = 1
		}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "nodes", Recipe: &NodeCrossEncoder, BFSOriginNodeUUIDs: []string{"n1"}})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Nodes) != 10 {
			t.Errorf("%d nodes returned, want the recipe limit 10", len(res.Nodes))
		}
		if calls := env.reranker.allCalls(); len(calls) != 1 || len(calls[0].texts) != 12 {
			t.Errorf("reranker saw %v passages, want all 12 candidate names (no seeding, no budget cut on the node shape)", calls)
		}
	})
}

// TestCombinedRecipesRunEpisodeScope proves every combined recipe
// executes its episode scope: all three carry an episode config, so all
// three return episode results.
func TestCombinedRecipesRunEpisodeScope(t *testing.T) {
	t.Parallel()
	for name, combined := range combinedRecipeVars() {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			env := newSearchEnv(t, defaultEmbedder())
			env.episode.response = candidatesOf("epi-1", "epi-2")
			env.reader.episodes["epi-1"] = models.EpisodicNode{UUID: "epi-1", Content: "first episode"}
			env.reader.episodes["epi-2"] = models.EpisodicNode{UUID: "epi-2", Content: "second episode"}
			env.reranker.scores["first episode"] = 1
			env.reranker.scores["second episode"] = 0.5
			value := combined
			res, err := Entry(t.Context(), env.deps, SearchInput{Query: "episodes", Combined: &value, CenterNodeUUID: strptr("n1"), BFSOriginNodeUUIDs: []string{"n1"}})
			if err != nil {
				t.Fatal(err)
			}
			if len(res.Episodes) != 2 {
				t.Fatalf("%d episodes returned, want both episode results", len(res.Episodes))
			}
			if res.Episodes[0].UUID != "epi-1" || res.Episodes[1].UUID != "epi-2" {
				t.Errorf("episode order = %v %v, want the retrieval order", res.Episodes[0].UUID, res.Episodes[1].UUID)
			}
			// the cross-encoder combined reranks the RAW episode content
			if combined.Episode.Reranker == RerankerCrossEncoder {
				last := env.reranker.allCalls()
				var sawContents bool
				for _, texts := range last {
					if slices.Equal(texts.texts, []string{"first episode", "second episode"}) {
						sawContents = true
					}
				}
				if !sawContents {
					t.Errorf("no reranker call ranked the raw episode contents, saw %v", last)
				}
			}
		})
	}
}
