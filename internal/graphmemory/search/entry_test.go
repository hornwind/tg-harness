package search

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

func strptr(s string) *string { return &s }

// recipeName names whichever recipe an input carries, for failure
// messages.
func recipeName(in SearchInput) string {
	switch {
	case in.Recipe != nil:
		return in.Recipe.Name
	case in.Combined != nil:
		return in.Combined.Name
	default:
		return ""
	}
}

// embedderFunc adapts a function to the Embedder contract.
type embedderFunc func(context.Context, []string) ([][]float32, error)

func (f embedderFunc) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	return f(ctx, texts)
}

// failingEmbedder fails the test on ANY embedding request.
func failingEmbedder(t *testing.T) embedder.Embedder {
	t.Helper()
	return embedderFunc(func(_ context.Context, texts []string) ([][]float32, error) {
		t.Errorf("the embedder was called with %d texts on a path that must embed nothing", len(texts))
		return nil, errors.New("unexpected embedding request")
	})
}

// fakeEmbedder records every batch and answers one fixed vector.
type fakeEmbedder struct {
	mu      sync.Mutex
	batches [][]string
	vector  []float32
}

func (f *fakeEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.batches = append(f.batches, slices.Clone(texts))
	return [][]float32{slices.Clone(f.vector)}, nil
}

func (f *fakeEmbedder) batchCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.batches)
}

func (f *fakeEmbedder) batch(i int) []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.batches[i]
}

// defaultEmbedder carries a 2-wide query vector matching the 2-wide
// stored vectors the tests script for the MMR stages.
func defaultEmbedder() *fakeEmbedder {
	return &fakeEmbedder{vector: []float32{1, 0}}
}

// nodeCall records one NodeCandidates invocation.
type nodeCall struct {
	method   Method
	query    Query
	limit    int
	minScore float64
	filter   *NodeSearchFilter
}

type fakeNodeSearcher struct {
	mu        sync.Mutex
	calls     []nodeCall
	responses map[Method][]Candidate
}

func (f *fakeNodeSearcher) NodeCandidates(_ context.Context, method Method, q Query, limit int, minScore float64, filter *NodeSearchFilter) ([]Candidate, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, nodeCall{method: method, query: q, limit: limit, minScore: minScore, filter: filter})
	return slices.Clone(f.responses[method]), nil
}

func (f *fakeNodeSearcher) callsFor(method Method) []nodeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []nodeCall
	for _, call := range f.calls {
		if call.method == method {
			out = append(out, call)
		}
	}
	return out
}

type communityCall struct {
	method   Method
	query    Query
	limit    int
	minScore float64
}

type fakeCommunitySearcher struct {
	mu        sync.Mutex
	calls     []communityCall
	responses map[Method][]Candidate
}

func (f *fakeCommunitySearcher) CommunityCandidates(_ context.Context, method Method, q Query, limit int, minScore float64) ([]Candidate, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, communityCall{method: method, query: q, limit: limit, minScore: minScore})
	return slices.Clone(f.responses[method]), nil
}

type episodeCall struct {
	query Query
	limit int
}

type fakeEpisodeSearcher struct {
	mu       sync.Mutex
	calls    []episodeCall
	response []Candidate
}

func (f *fakeEpisodeSearcher) EpisodeCandidates(_ context.Context, q Query, limit int) ([]Candidate, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, episodeCall{query: q, limit: limit})
	return slices.Clone(f.response), nil
}

// fakeEntityReader answers hydration lookups from maps, returning the
// found entities in the requested UUID order.
type fakeEntityReader struct {
	mu          sync.Mutex
	edges       map[string]models.EntityEdge
	nodes       map[string]models.EntityNode
	communities map[string]models.CommunityNode
	episodes    map[string]models.EpisodicNode
}

func (r *fakeEntityReader) EdgesByUUIDs(_ context.Context, uuids []string) ([]models.EntityEdge, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return lookupEntities(uuids, func(uuid string) (models.EntityEdge, bool) {
		edge, ok := r.edges[uuid]
		return edge, ok
	}), nil
}

func (r *fakeEntityReader) NodesByUUIDs(_ context.Context, uuids []string) ([]models.EntityNode, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return lookupEntities(uuids, func(uuid string) (models.EntityNode, bool) {
		node, ok := r.nodes[uuid]
		return node, ok
	}), nil
}

func (r *fakeEntityReader) CommunitiesByUUIDs(_ context.Context, uuids []string) ([]models.CommunityNode, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return lookupEntities(uuids, func(uuid string) (models.CommunityNode, bool) {
		community, ok := r.communities[uuid]
		return community, ok
	}), nil
}

func (r *fakeEntityReader) EpisodesByUUIDs(_ context.Context, uuids []string) ([]models.EpisodicNode, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return lookupEntities(uuids, func(uuid string) (models.EpisodicNode, bool) {
		episode, ok := r.episodes[uuid]
		return episode, ok
	}), nil
}

// lookupEntities returns the found entities in the requested UUID order.
func lookupEntities[T any](uuids []string, fetch func(string) (T, bool)) []T {
	out := make([]T, 0, len(uuids))
	for _, uuid := range uuids {
		if entity, ok := fetch(uuid); ok {
			out = append(out, entity)
		}
	}
	return out
}

// fakeEmbeddingReader answers vector lookups from per-scope maps and
// records which UUID lists were requested.
type fakeEmbeddingReader struct {
	mu          sync.Mutex
	edges       map[string][]float64
	nodes       map[string][]float64
	communities map[string][]float64
	nodeCalls   [][]string
}

func (r *fakeEmbeddingReader) EdgeEmbeddingsByUUIDs(_ context.Context, uuids []string) (map[string][]float64, error) {
	return r.copy(r.edges), nil
}

func (r *fakeEmbeddingReader) NodeEmbeddingsByUUIDs(_ context.Context, uuids []string) (map[string][]float64, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.nodeCalls = append(r.nodeCalls, slices.Clone(uuids))
	return r.copy(r.nodes), nil
}

func (r *fakeEmbeddingReader) CommunityEmbeddingsByUUIDs(_ context.Context, uuids []string) (map[string][]float64, error) {
	return r.copy(r.communities), nil
}

// copy must be called with the mutex held or on an unshared map.
func (r *fakeEmbeddingReader) copy(source map[string][]float64) map[string][]float64 {
	out := make(map[string][]float64, len(source))
	for uuid, vector := range source {
		out[uuid] = vector
	}
	return out
}

func (r *fakeEmbeddingReader) nodeLookups() [][]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.nodeCalls)
}

type distanceCall struct {
	nodeUUIDs []string
	center    string
	minScore  float64
}

type fakeDistanceRanker struct {
	mu     sync.Mutex
	ranked []utils.ScoredID
	calls  []distanceCall
}

func (f *fakeDistanceRanker) RankByDistance(_ context.Context, nodeUUIDs []string, centerNodeUUID string, minScore float64) ([]utils.ScoredID, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, distanceCall{nodeUUIDs: slices.Clone(nodeUUIDs), center: centerNodeUUID, minScore: minScore})
	return slices.Clone(f.ranked), nil
}

func (f *fakeDistanceRanker) allCalls() []distanceCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.calls)
}

type fakeMentionCounter struct {
	mu     sync.Mutex
	counts map[string]int
	calls  [][]string
}

func (f *fakeMentionCounter) MentionCounts(_ context.Context, nodeUUIDs []string) (map[string]int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, slices.Clone(nodeUUIDs))
	return mapsClone(f.counts), nil
}

func mapsClone(source map[string]int) map[string]int {
	out := make(map[string]int, len(source))
	for k, v := range source {
		out[k] = v
	}
	return out
}

type ceCall struct {
	query string
	texts []string
}

// fakeCrossEncoder scores passages from a scripted map (unscripted
// passages score 0) and returns them sorted descending, stable on input
// order, mirroring the reranker contract.
type fakeCrossEncoder struct {
	mu     sync.Mutex
	calls  []ceCall
	scores map[string]float64
}

func (f *fakeCrossEncoder) Rerank(_ context.Context, query string, texts []string) ([]crossencoder.ScoredIndex, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, ceCall{query: query, texts: slices.Clone(texts)})
	out := make([]crossencoder.ScoredIndex, len(texts))
	for i, text := range texts {
		out[i] = crossencoder.ScoredIndex{Index: i, Score: f.scores[text]}
	}
	slices.SortStableFunc(out, func(a, b crossencoder.ScoredIndex) int { return cmp.Compare(b.Score, a.Score) })
	return out, nil
}

func (f *fakeCrossEncoder) allCalls() []ceCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.calls)
}

type fakeScopeSearchers struct {
	mu     sync.Mutex
	groups [][]string
	set    ScopeSearcherSet
}

func (f *fakeScopeSearchers) Searchers(groupIDs []string) (ScopeSearcherSet, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.groups = append(f.groups, slices.Clone(groupIDs))
	return f.set, nil
}

func (f *fakeScopeSearchers) boundGroups() [][]string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.groups)
}

// searchEnv wires the full fake dependency set. Tests script responses
// on the exposed fakes and may swap the searcher set for filtering ones.
type searchEnv struct {
	deps      Deps
	edge      *fakeSearcher
	node      *fakeNodeSearcher
	community *fakeCommunitySearcher
	episode   *fakeEpisodeSearcher
	reader    *fakeEntityReader
	embeds    *fakeEmbeddingReader
	distances *fakeDistanceRanker
	mentions  *fakeMentionCounter
	reranker  *fakeCrossEncoder
	embed     *fakeEmbedder
	searchers *fakeScopeSearchers
}

func newSearchEnv(t *testing.T, embed embedder.Embedder) *searchEnv {
	t.Helper()
	env := &searchEnv{
		edge:      &fakeSearcher{responses: map[Method][]Candidate{}},
		node:      &fakeNodeSearcher{responses: map[Method][]Candidate{}},
		community: &fakeCommunitySearcher{responses: map[Method][]Candidate{}},
		episode:   &fakeEpisodeSearcher{},
		reader: &fakeEntityReader{
			edges:       map[string]models.EntityEdge{},
			nodes:       map[string]models.EntityNode{},
			communities: map[string]models.CommunityNode{},
			episodes:    map[string]models.EpisodicNode{},
		},
		embeds: &fakeEmbeddingReader{
			edges:       map[string][]float64{},
			nodes:       map[string][]float64{},
			communities: map[string][]float64{},
		},
		distances: &fakeDistanceRanker{},
		mentions:  &fakeMentionCounter{counts: map[string]int{}},
		reranker:  &fakeCrossEncoder{scores: map[string]float64{}},
	}
	if fake, ok := embed.(*fakeEmbedder); ok {
		env.embed = fake
	}
	env.searchers = &fakeScopeSearchers{set: ScopeSearcherSet{
		Edge:      env.edge,
		Node:      env.node,
		Community: env.community,
		Episode:   env.episode,
	}}
	env.deps = Deps{
		Searchers:  env.searchers,
		Reader:     env.reader,
		Embeddings: env.embeds,
		Distances:  env.distances,
		Mentions:   env.mentions,
		Embedder:   embed,
		Reranker:   env.reranker,
	}
	return env
}

// TestBlankQueryShortCircuitsBeforeEmbedding proves the empty and
// whitespace-only query rule: empty results come back before ANY
// embedding request and before the searchers are even bound.
func TestBlankQueryShortCircuitsBeforeEmbedding(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, failingEmbedder(t))
	for _, query := range []string{"", "   ", "\t\n "} {
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: query, Recipe: &NodeHybridRRF})
		if err != nil {
			t.Fatalf("query %q: %s", query, err)
		}
		if len(res.Nodes) != 0 || len(res.Edges) != 0 || len(res.Episodes) != 0 || len(res.Communities) != 0 {
			t.Errorf("query %q must return empty results, got %+v", query, res)
		}
		if len(res.NodeScores) != 0 || len(res.EdgeScores) != 0 {
			t.Errorf("query %q must return no scores, got %+v", query, res)
		}
	}
	if groups := env.searchers.boundGroups(); len(groups) != 0 {
		t.Errorf("the searchers were bound %d times on blank queries, want zero", len(groups))
	}
}

// bm25OnlyRecipe builds a recipe no vector consumer touches: fulltext
// alone with plain RRF, the shape that must take the zero-vector path.
func bm25OnlyRecipe() *Recipe {
	return &Recipe{Name: "bm25-only", Scope: ScopeNode, Methods: []Method{MethodBM25}, Reranker: RerankerRRF, Limit: 10}
}

// TestZeroVectorOnlyWhenNoVectorConsumer proves the embedding policy's
// other arm: with no cosine method and no MMR reranker anywhere, NO
// embedding request happens at all and the query vector handed to the
// methods is the all-zero default-dimension vector.
func TestZeroVectorOnlyWhenNoVectorConsumer(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, failingEmbedder(t))
	env.node.responses[MethodBM25] = candidatesOf("zn-1")
	env.reader.nodes["zn-1"] = models.EntityNode{UUID: "zn-1", Name: "zero"}
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "anything", Recipe: bm25OnlyRecipe()})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Nodes) != 1 || res.Nodes[0].UUID != "zn-1" {
		t.Fatalf("nodes = %v, want the single candidate", res.Nodes)
	}
	calls := env.node.callsFor(MethodBM25)
	if len(calls) != 1 {
		t.Fatalf("%d bm25 calls, want 1", len(calls))
	}
	want := make([]float32, embedder.DefaultDimension)
	if !slices.Equal(calls[0].query.Embedding, want) {
		t.Errorf("bm25 query vector length %d all-zero=%v, want the zero vector of length %d",
			len(calls[0].query.Embedding), allZero(calls[0].query.Embedding), embedder.DefaultDimension)
	}
}

func allZero(vector []float32) bool {
	for _, x := range vector {
		if x != 0 {
			return false
		}
	}
	return true
}

// TestQueryEmbeddedWhenCosineOrMMR proves the embed-once policy: a cosine
// method triggers exactly one embedding request, an MMR reranker triggers
// one even with no cosine method, both together still embed exactly once,
// and the embedded text is the query with newlines replaced by spaces.
func TestQueryEmbeddedWhenCosineOrMMR(t *testing.T) {
	t.Parallel()
	mmrOnly := &Recipe{Name: "mmr-over-fulltext", Scope: ScopeNode, Methods: []Method{MethodBM25}, Reranker: RerankerMMR, Limit: 10, MinScore: 0.6}
	cases := []struct {
		name   string
		recipe *Recipe
	}{
		{"cosine method", &NodeHybridRRF},
		{"mmr reranker without cosine", mmrOnly},
		{"cosine and mmr together", &NodeHybridMMR},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newSearchEnv(t, defaultEmbedder())
			if _, err := Entry(t.Context(), env.deps, SearchInput{Query: "alpha\nbeta", Recipe: tc.recipe}); err != nil {
				t.Fatal(err)
			}
			if count := env.embed.batchCount(); count != 1 {
				t.Fatalf("%d embedding requests, want exactly one", count)
			}
			if batch := env.embed.batch(0); !slices.Equal(batch, []string{"alpha beta"}) {
				t.Errorf("embedded texts = %v, want the newline-replaced query", batch)
			}
		})
	}
}

// TestGroupScopeNormalization pins the group rule at this layer: the
// empty list and the singleton [""] both bind the default graph (the
// searcher provider sees no group IDs), any other list passes through.
func TestGroupScopeNormalization(t *testing.T) {
	t.Parallel()
	for _, groups := range [][]string{nil, {}, {""}} {
		env := newSearchEnv(t, failingEmbedder(t))
		if _, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: bm25OnlyRecipe(), GroupIDs: groups}); err != nil {
			t.Fatal(err)
		}
		bound := env.searchers.boundGroups()
		if len(bound) != 1 {
			t.Fatalf("groups %v: %d bindings, want 1", groups, len(bound))
		}
		if bound[0] != nil {
			t.Errorf("groups %v bound %v, want the nil default-graph scope", groups, bound[0])
		}
	}
	env := newSearchEnv(t, failingEmbedder(t))
	if _, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: bm25OnlyRecipe(), GroupIDs: []string{"grp1"}}); err != nil {
		t.Fatal(err)
	}
	bound := env.searchers.boundGroups()
	if len(bound) != 1 || !slices.Equal(bound[0], []string{"grp1"}) {
		t.Errorf("group list bound as %v, want [grp1] verbatim", bound)
	}
}

// TestEdgeCrossEncoderAddsBFS pins the edge breadth-first expansion: the
// cross-encoder recipe carries the method, and when the caller supplies
// no origin UUIDs the executor runs ONE extra breadth-first pass seeded
// by every gathered edge's source endpoint, duplicates included. With
// origins supplied, only the method's own pass runs.
func TestEdgeCrossEncoderAddsBFS(t *testing.T) {
	t.Parallel()
	newEnv := func(t *testing.T) *searchEnv {
		t.Helper()
		env := newSearchEnv(t, defaultEmbedder())
		env.edge.responses[MethodBM25] = candidatesOf("ec-1", "ec-2")
		env.edge.responses[MethodCosineSimilarity] = candidatesOf("ec-3")
		env.edge.responses[MethodBFS] = candidatesOf("ec-bfs")
		env.reader.edges["ec-1"] = models.EntityEdge{UUID: "ec-1", Fact: "one", SourceNodeUUID: "src-1"}
		env.reader.edges["ec-2"] = models.EntityEdge{UUID: "ec-2", Fact: "two", SourceNodeUUID: "src-2"}
		env.reader.edges["ec-3"] = models.EntityEdge{UUID: "ec-3", Fact: "three", SourceNodeUUID: "src-1"}
		env.reader.edges["ec-bfs"] = models.EntityEdge{UUID: "ec-bfs", Fact: "expanded", SourceNodeUUID: "src-9"}
		for _, fact := range []string{"one", "two", "three", "expanded"} {
			env.reranker.scores[fact] = 1
		}
		return env
	}

	t.Run("expansion without origins", func(t *testing.T) {
		t.Parallel()
		env := newEnv(t)
		env.searchers.set.Edge = originAwareEdgeBFS{env.edge}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "edges", Recipe: &EdgeCrossEncoder})
		if err != nil {
			t.Fatal(err)
		}
		bfsCalls := env.edge.callsFor(MethodBFS)
		if len(bfsCalls) != 2 {
			t.Fatalf("%d breadth-first calls, want 2 (the method pass plus the expansion)", len(bfsCalls))
		}
		if origins := bfsCalls[0].query.BFSOriginNodeUUIDs; origins != nil {
			t.Errorf("method pass origins = %v, want nil (none supplied)", origins)
		}
		want := []string{"src-1", "src-2", "src-1"} // flattened result order, duplicates kept
		if !slices.Equal(bfsCalls[1].query.BFSOriginNodeUUIDs, want) {
			t.Errorf("expansion origins = %v, want %v", bfsCalls[1].query.BFSOriginNodeUUIDs, want)
		}
		var sawExpanded bool
		for _, edge := range res.Edges {
			if edge.UUID == "ec-bfs" {
				sawExpanded = true
			}
		}
		if !sawExpanded {
			t.Errorf("the expansion result never reached the ranking: %v", res.Edges)
		}
	})

	t.Run("origins supplied skip the expansion", func(t *testing.T) {
		t.Parallel()
		env := newEnv(t)
		env.searchers.set.Edge = originAwareEdgeBFS{env.edge}
		if _, err := Entry(t.Context(), env.deps, SearchInput{Query: "edges", Recipe: &EdgeCrossEncoder, BFSOriginNodeUUIDs: []string{"src-1"}}); err != nil {
			t.Fatal(err)
		}
		bfsCalls := env.edge.callsFor(MethodBFS)
		if len(bfsCalls) != 1 {
			t.Fatalf("%d breadth-first calls, want only the method pass", len(bfsCalls))
		}
		if !slices.Equal(bfsCalls[0].query.BFSOriginNodeUUIDs, []string{"src-1"}) {
			t.Errorf("method pass origins = %v, want the caller's", bfsCalls[0].query.BFSOriginNodeUUIDs)
		}
	})
}

// TestNodeCrossEncoderAddsBFS pins the node breadth-first expansion: with
// no origins supplied, the gathered node UUIDs themselves seed the extra
// pass.
func TestNodeCrossEncoderAddsBFS(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.node.responses[MethodBM25] = candidatesOf("nc-1", "nc-2")
	env.node.responses[MethodBFS] = candidatesOf("nc-bfs")
	for _, id := range []string{"nc-1", "nc-2", "nc-bfs"} {
		env.reader.nodes[id] = models.EntityNode{UUID: id, Name: id}
		env.reranker.scores[id] = 1
	}
	env.searchers.set.Node = originAwareNodeBFS{env.node}
	if _, err := Entry(t.Context(), env.deps, SearchInput{Query: "nodes", Recipe: &NodeCrossEncoder}); err != nil {
		t.Fatal(err)
	}
	bfsCalls := env.node.callsFor(MethodBFS)
	if len(bfsCalls) != 2 {
		t.Fatalf("%d breadth-first calls, want 2 (the method pass plus the expansion)", len(bfsCalls))
	}
	if origins := bfsCalls[0].query.BFSOriginNodeUUIDs; origins != nil {
		t.Errorf("method pass origins = %v, want nil", origins)
	}
	if want := []string{"nc-1", "nc-2"}; !slices.Equal(bfsCalls[1].query.BFSOriginNodeUUIDs, want) {
		t.Errorf("expansion origins = %v, want the gathered node UUIDs %v", bfsCalls[1].query.BFSOriginNodeUUIDs, want)
	}
}

// TestNodeDistanceWithoutCenterNodeFails pins the node-distance input
// contract: without a center node the reranker fails the WHOLE recipe on
// both scopes that offer it, with no partial results.
func TestNodeDistanceWithoutCenterNodeFails(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name  string
		setup func(*searchEnv)
	}{
		{"edge", func(env *searchEnv) {
			env.edge.responses[MethodBM25] = candidatesOf("nd-e1")
			env.reader.edges["nd-e1"] = models.EntityEdge{UUID: "nd-e1", Fact: "fact", SourceNodeUUID: "nd-s1"}
		}},
		{"node", func(env *searchEnv) {
			env.node.responses[MethodBM25] = candidatesOf("nd-n1")
			env.reader.nodes["nd-n1"] = models.EntityNode{UUID: "nd-n1", Name: "node"}
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newSearchEnv(t, defaultEmbedder())
			tc.setup(env)
			recipe := &EdgeNodeDistance
			if tc.name == "node" {
				recipe = &NodeNodeDistance
			}
			res, err := Entry(t.Context(), env.deps, SearchInput{
				Query:  "distance",
				Recipe: recipe,
			})
			if err == nil {
				t.Fatal("a node-distance recipe without a center node must fail")
			}
			graphErr, ok := errors.AsType[*grapherr.Error](err)
			if !ok || graphErr.Kind != grapherr.KindValidation {
				t.Fatalf("error = %v, want a validation error", err)
			}
			if !strings.Contains(graphErr.Detail, "center") {
				t.Errorf("error detail %q must tell the caller to pass the center node", graphErr.Detail)
			}
			if len(res.Edges) != 0 || len(res.Nodes) != 0 {
				t.Errorf("partial results leaked on the failure path: %+v", res)
			}
		})
	}

	// the contract holds with zero candidates too: the missing center
	// fails the recipe before any retrieval
	env := newSearchEnv(t, defaultEmbedder())
	if _, err := Entry(t.Context(), env.deps, SearchInput{Query: "distance", Recipe: &EdgeNodeDistance}); err == nil {
		t.Error("a node-distance recipe without a center node must fail even when no candidates exist")
	}
}

// TestNodeDistanceOrdersByCenter proves the seeded order flows through
// the distance ranker: the edge scope lays edges out by their source
// endpoints' ranked order, the node scope returns the ranked order
// directly.
func TestNodeDistanceOrdersByCenter(t *testing.T) {
	t.Parallel()
	t.Run("node", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		env.node.responses[MethodBM25] = candidatesOf("dn-1", "dn-2", "dn-3")
		for _, id := range []string{"dn-1", "dn-2", "dn-3"} {
			env.reader.nodes[id] = models.EntityNode{UUID: id, Name: id}
		}
		env.distances.ranked = []utils.ScoredID{{ID: "dn-3", Score: 1}, {ID: "dn-1", Score: 0.5}}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &NodeNodeDistance, CenterNodeUUID: strptr("center")})
		if err != nil {
			t.Fatal(err)
		}
		want := []string{"dn-3", "dn-1"}
		if !slices.Equal(nodeUUIDs(res.Nodes), want) {
			t.Errorf("node order = %v, want the ranked order %v", nodeUUIDs(res.Nodes), want)
		}
		if !slices.Equal(res.NodeScores, []float64{1, 0.5}) {
			t.Errorf("node scores = %v, want the distance scores", res.NodeScores)
		}
		calls := env.distances.allCalls()
		if len(calls) != 1 || !slices.Equal(calls[0].nodeUUIDs, []string{"dn-1", "dn-2", "dn-3"}) || calls[0].center != "center" {
			t.Errorf("distance call = %v, want the fused seed order and the center", calls)
		}
	})
	t.Run("edge", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		env.edge.responses[MethodBM25] = candidatesOf("de-1", "de-2", "de-3")
		env.reader.edges["de-1"] = models.EntityEdge{UUID: "de-1", Fact: "f1", SourceNodeUUID: "srcA"}
		env.reader.edges["de-2"] = models.EntityEdge{UUID: "de-2", Fact: "f2", SourceNodeUUID: "srcB"}
		env.reader.edges["de-3"] = models.EntityEdge{UUID: "de-3", Fact: "f3", SourceNodeUUID: "srcA"}
		env.distances.ranked = []utils.ScoredID{{ID: "srcB", Score: 1}, {ID: "srcA", Score: 0.5}}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &EdgeNodeDistance, CenterNodeUUID: strptr("center")})
		if err != nil {
			t.Fatal(err)
		}
		// srcB ranks first so its edge leads; srcA's two edges follow in
		// fused order
		want := []string{"de-2", "de-1", "de-3"}
		if !slices.Equal(edgeUUIDs(res.Edges), want) {
			t.Errorf("edge order = %v, want %v", edgeUUIDs(res.Edges), want)
		}
	})
}

func nodeUUIDs(nodes []models.EntityNode) []string {
	out := make([]string, len(nodes))
	for i, node := range nodes {
		out[i] = node.UUID
	}
	return out
}

func edgeUUIDs(edges []models.EntityEdge) []string {
	out := make([]string, len(edges))
	for i, edge := range edges {
		out[i] = edge.UUID
	}
	return out
}

// TestRRFBeforeEpisodeMentionSorting pins the episode-mentions reranker's
// two-step shape: RRF fuses first (the fused scores are the returned
// score list), then the entities are stably re-sorted by episode
// attribution count descending - the score list keeps the FUSED order,
// mirroring the upstream executor, which sorts only the entity list.
// The sort runs over the WHOLE fused list before the final limit, so a
// mention leader ranked past the limit still surfaces.
func TestRRFBeforeEpisodeMentionSorting(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.edge.responses[MethodBM25] = candidatesOf("em-1", "em-2", "em-3")
	env.reader.edges["em-1"] = models.EntityEdge{UUID: "em-1", Fact: "one", Episodes: []string{"ep-a"}}
	env.reader.edges["em-2"] = models.EntityEdge{UUID: "em-2", Fact: "two", Episodes: []string{"ep-a", "ep-b", "ep-c"}}
	env.reader.edges["em-3"] = models.EntityEdge{UUID: "em-3", Fact: "three", Episodes: []string{"ep-a", "ep-b"}}
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "mentions", Recipe: &EdgeEpisodeMentions})
	if err != nil {
		t.Fatal(err)
	}
	wantOrder := []string{"em-2", "em-3", "em-1"} // 3, 2, 1 episodes
	if !slices.Equal(edgeUUIDs(res.Edges), wantOrder) {
		t.Errorf("edge order = %v, want mention-sorted %v", edgeUUIDs(res.Edges), wantOrder)
	}
	wantScores := []float64{utils.RRFScore(0), utils.RRFScore(1), utils.RRFScore(2)}
	if !slices.Equal(res.EdgeScores, wantScores) {
		t.Errorf("scores = %v, want the fused scores in fused order %v (the sort touches only the entities)", res.EdgeScores, wantScores)
	}

	// the sort runs before the limit: a 12-candidate single list with the
	// mention leader at fused position 12 must still take first place
	// inside the limit of 10.
	var ids []string
	for i := range 12 {
		id := fmt.Sprintf("emx-%02d", i)
		ids = append(ids, id)
		edge := models.EntityEdge{UUID: id, Fact: id}
		if id == "emx-11" {
			edge.Episodes = []string{"p1", "p2", "p3", "p4"}
		}
		env.reader.edges[id] = edge
	}
	env.edge.responses[MethodBM25] = candidatesOf(ids...)
	res, err = Entry(t.Context(), env.deps, SearchInput{Query: "mentions", Recipe: &EdgeEpisodeMentions})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Edges) != 10 {
		t.Fatalf("%d edges, want the limit 10", len(res.Edges))
	}
	if res.Edges[0].UUID != "emx-11" {
		t.Errorf("first edge = %s, want emx-11 (most mentions, promoted from fused position 12 by the pre-limit sort)", res.Edges[0].UUID)
	}
}

// TestEdgeFactDedupUUIDOmissionQuirk pins the upstream cross-encoder
// dedup quirk: two edges sharing one fact text collapse to a single
// passage - the LAST one in seeded order - and the other edge's UUID
// becomes unreachable, because the passage map keys on the fact text
// alone, never on the UUID.
func TestEdgeFactDedupUUIDOmissionQuirk(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	env.edge.responses[MethodBM25] = candidatesOf("dup-1", "dup-2")
	env.reader.edges["dup-1"] = models.EntityEdge{UUID: "dup-1", Fact: "identical fact", SourceNodeUUID: "s1"}
	env.reader.edges["dup-2"] = models.EntityEdge{UUID: "dup-2", Fact: "identical fact", SourceNodeUUID: "s2"}
	env.reranker.scores["identical fact"] = 1
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "dedup", Recipe: &EdgeCrossEncoder, BFSOriginNodeUUIDs: []string{"s1"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Edges) != 1 {
		t.Fatalf("%d edges returned, want the fact-deduped single survivor, got %v", len(res.Edges), edgeUUIDs(res.Edges))
	}
	if res.Edges[0].UUID != "dup-2" {
		t.Errorf("survivor = %s, want dup-2 (the LAST edge carrying the fact in seeded order)", res.Edges[0].UUID)
	}
	if calls := env.reranker.allCalls(); len(calls) != 1 || len(calls[0].texts) != 1 {
		t.Errorf("reranker saw %v, want exactly one passage for the shared fact", calls)
	}
}

// TestEpisodeCrossEncoderTruncatesToLimit pins the episode cross-encoder
// asymmetry: its RRF seed truncates to the FINAL limit, not the doubled
// method budget the edge shape uses, so the reranker never sees more
// passages than the limit even when retrieval returned more.
func TestEpisodeCrossEncoderTruncatesToLimit(t *testing.T) {
	t.Parallel()
	recipe := &Recipe{Name: "episode-ce", Scope: ScopeEpisode, Methods: []Method{MethodBM25}, Reranker: RerankerCrossEncoder, Limit: 10}
	env := newSearchEnv(t, failingEmbedder(t)) // episode fulltext consumes no vector
	var ids []string
	for i := range 12 {
		id := fmt.Sprintf("epi-ce-%02d", i)
		ids = append(ids, id)
		content := fmt.Sprintf("content %02d", i)
		env.reader.episodes[id] = models.EpisodicNode{UUID: id, Content: content}
		env.reranker.scores[content] = 1
	}
	env.episode.response = candidatesOf(ids...)
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "episodes", Recipe: recipe})
	if err != nil {
		t.Fatal(err)
	}
	calls := env.reranker.allCalls()
	if len(calls) != 1 {
		t.Fatalf("%d reranker calls, want 1", len(calls))
	}
	if len(calls[0].texts) != 10 {
		t.Errorf("reranker saw %d passages, want exactly the limit 10 (the episode seed cuts at the limit, not 2*limit)", len(calls[0].texts))
	}
	if len(res.Episodes) != 10 {
		t.Errorf("%d episodes returned, want the limit 10", len(res.Episodes))
	}
}

// TestEpisodeMentionsWithoutAttributionStillFlows pins the no-attribution
// edge case on both scopes: zero mention counts never remove candidates,
// they only rank them last, and the recipe still fills its final limit.
func TestEpisodeMentionsWithoutAttributionStillFlows(t *testing.T) {
	t.Parallel()
	t.Run("edge", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		env.edge.responses[MethodBM25] = candidatesOf("na-1", "na-2")
		env.reader.edges["na-1"] = models.EntityEdge{UUID: "na-1", Fact: "one"}
		env.reader.edges["na-2"] = models.EntityEdge{UUID: "na-2", Fact: "two"}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "mentions", Recipe: &EdgeEpisodeMentions})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(edgeUUIDs(res.Edges), []string{"na-1", "na-2"}) {
			t.Errorf("edges = %v, want both candidates in fused order (zero attribution drops nothing)", edgeUUIDs(res.Edges))
		}
	})
	t.Run("node", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		env.node.responses[MethodBM25] = candidatesOf("nn-1", "nn-2")
		env.reader.nodes["nn-1"] = models.EntityNode{UUID: "nn-1", Name: "one"}
		env.reader.nodes["nn-2"] = models.EntityNode{UUID: "nn-2", Name: "two"}
		// the mention counter stays empty: every node counts zero
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "mentions", Recipe: &NodeEpisodeMentions})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(nodeUUIDs(res.Nodes), []string{"nn-1", "nn-2"}) {
			t.Errorf("nodes = %v, want both in fused order at zero mentions", nodeUUIDs(res.Nodes))
		}
		if !slices.Equal(res.NodeScores, []float64{0, 0}) {
			t.Errorf("scores = %v, want the zero mention counts", res.NodeScores)
		}
	})
}

// TestMMRZeroCandidatesSkipsStages pins the empty-candidate MMR path:
// no stored-vector load, no reranker call, empty result - and the query
// still embedded once, because the MMR reranker consumes a vector.
func TestMMRZeroCandidatesSkipsStages(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "empty", Recipe: &EdgeHybridMMR})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Edges) != 0 {
		t.Errorf("edges = %v, want empty", res.Edges)
	}
	if env.embed.batchCount() != 1 {
		t.Errorf("%d embedding requests, want the one the MMR reranker needs", env.embed.batchCount())
	}
}

// TestCrossEncoderEmptyPassagesMakesNoCall pins the empty-passage
// cross-encoder path: with no candidates the reranker is never called.
func TestCrossEncoderEmptyPassagesMakesNoCall(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "empty", Recipe: &EdgeCrossEncoder, BFSOriginNodeUUIDs: []string{"n1"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Edges) != 0 {
		t.Errorf("edges = %v, want empty", res.Edges)
	}
	if calls := env.reranker.allCalls(); len(calls) != 0 {
		t.Errorf("reranker calls = %v, want none", calls)
	}
}

// TestSearcherErrorFailsWholeSearch pins the failure rule: one method's
// error fails the whole search with no partial results.
func TestSearcherErrorFailsWholeSearch(t *testing.T) {
	t.Parallel()
	boom := errors.New("falkordb refused the fulltext query: the index is missing; build indices before searching")
	env := newSearchEnv(t, defaultEmbedder())
	env.edge.errs = map[Method]error{MethodBM25: boom}
	res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &EdgeHybridRRF})
	if err == nil || !errors.Is(err, boom) {
		t.Fatalf("error = %v, want the searcher failure verbatim", err)
	}
	if len(res.Edges) != 0 || len(res.Nodes) != 0 {
		t.Errorf("partial results on failure: %+v", res)
	}
}

// nodeCorpusEntry is one node of the filter-application corpus.
type nodeCorpusEntry struct {
	uuid   string
	labels []string
}

// filteringNodeSearcher applies the node filter's label field to its
// corpus, mirroring the label-alternation semantics the node statements
// render: a candidate survives when it carries any listed label.
type filteringNodeSearcher struct {
	mu     sync.Mutex
	corpus []nodeCorpusEntry
}

func (f *filteringNodeSearcher) NodeCandidates(_ context.Context, method Method, q Query, limit int, minScore float64, filter *NodeSearchFilter) ([]Candidate, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []Candidate
	for _, entry := range f.corpus {
		if filter == nil || filter.NodeLabels == nil || labelsIntersect(entry.labels, filter.NodeLabels) {
			out = append(out, Candidate{UUID: entry.uuid})
		}
	}
	return out, nil
}

func labelsIntersect(have, want []string) bool {
	for _, label := range want {
		if slices.Contains(have, label) {
			return true
		}
	}
	return false
}

// originAwareEdgeBFS makes the scripted edge fake behave like the real
// seam on the breadth-first method: the call is received and recorded,
// but no origins means no results, so the method's own pass contributes
// nothing when the caller supplied none (the expansion pass supplies
// origins and hits the scripted response).
type originAwareEdgeBFS struct {
	*fakeSearcher
}

func (f originAwareEdgeBFS) EdgeCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64, filter *EdgeSearchFilter) ([]Candidate, error) {
	if method == MethodBFS && len(q.BFSOriginNodeUUIDs) == 0 {
		_, _ = f.fakeSearcher.EdgeCandidates(ctx, method, q, limit, minScore, filter)
		return nil, nil
	}
	return f.fakeSearcher.EdgeCandidates(ctx, method, q, limit, minScore, filter)
}

// originAwareNodeBFS is the node-scope sibling of originAwareEdgeBFS.
type originAwareNodeBFS struct {
	*fakeNodeSearcher
}

func (f originAwareNodeBFS) NodeCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64, filter *NodeSearchFilter) ([]Candidate, error) {
	if method == MethodBFS && len(q.BFSOriginNodeUUIDs) == 0 {
		_, _ = f.fakeNodeSearcher.NodeCandidates(ctx, method, q, limit, minScore, filter)
		return nil, nil
	}
	return f.fakeNodeSearcher.NodeCandidates(ctx, method, q, limit, minScore, filter)
}

// TestNodeFilterEveryFieldApplied proves the node filter surface at
// behavior time: the scope's one field (the label list) changes the
// candidate set when set, and every retrieval method receives it.
func TestNodeFilterEveryFieldApplied(t *testing.T) {
	t.Parallel()
	newFake := func() *filteringNodeSearcher {
		return &filteringNodeSearcher{corpus: []nodeCorpusEntry{
			{uuid: "nf-alpha", labels: []string{"Alpha"}},
			{uuid: "nf-beta", labels: []string{"Beta"}},
			{uuid: "nf-none"},
		}}
	}
	run := func(t *testing.T, fake *filteringNodeSearcher, filter *NodeSearchFilter) []string {
		t.Helper()
		env := newSearchEnv(t, defaultEmbedder())
		env.searchers.set.Node = fake
		for _, entry := range fake.corpus {
			env.reader.nodes[entry.uuid] = models.EntityNode{UUID: entry.uuid, Name: entry.uuid}
		}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "labels", Recipe: &NodeHybridRRF, NodeFilter: filter})
		if err != nil {
			t.Fatal(err)
		}
		return nodeUUIDs(res.Nodes)
	}

	baseline := run(t, newFake(), nil)
	if !slices.Equal(baseline, []string{"nf-alpha", "nf-beta", "nf-none"}) {
		t.Fatalf("no-filter baseline = %v, want the whole corpus", baseline)
	}

	t.Run("node labels", func(t *testing.T) {
		t.Parallel()
		got := run(t, newFake(), &NodeSearchFilter{NodeLabels: []string{"Alpha"}})
		if !slices.Equal(got, []string{"nf-alpha"}) {
			t.Errorf("labels [Alpha] kept %v, want only nf-alpha (the field must narrow the candidate set)", got)
		}
		if slices.Equal(got, baseline) {
			t.Error("the label field did not change the candidate set")
		}
	})

	// the entity-type option rides the same label surface: it narrows the
	// node candidates exactly like the filter's field, and the two merge.
	t.Run("entity types option", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		fake := newFake()
		env.searchers.set.Node = fake
		for _, entry := range fake.corpus {
			env.reader.nodes[entry.uuid] = models.EntityNode{UUID: entry.uuid, Name: entry.uuid}
		}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "labels", Recipe: &NodeHybridRRF, EntityTypes: []string{"Beta"}})
		if err != nil {
			t.Fatal(err)
		}
		if got := nodeUUIDs(res.Nodes); !slices.Equal(got, []string{"nf-beta"}) {
			t.Errorf("entity types [Beta] kept %v, want only nf-beta", got)
		}
		res, err = Entry(t.Context(), env.deps, SearchInput{Query: "labels", Recipe: &NodeHybridRRF, EntityTypes: []string{"Alpha"}, NodeFilter: &NodeSearchFilter{NodeLabels: []string{"Beta"}}})
		if err != nil {
			t.Fatal(err)
		}
		if got := nodeUUIDs(res.Nodes); !slices.Equal(got, []string{"nf-alpha", "nf-beta"}) {
			t.Errorf("merged option + filter kept %v, want both labels", got)
		}
	})
}

// edgeCorpusEntry is one edge of the filter-application corpus, carrying
// every attribute the edge filter's fields scope on.
type edgeCorpusEntry struct {
	uuid         string
	edgeType     string
	source       string
	target       string
	sourceLabels []string
	targetLabels []string
	validAt      *time.Time
	invalidAt    *time.Time
	createdAt    *time.Time
	expiredAt    *time.Time
}

// filteringEdgeSearcher applies every edge filter field jointly, each
// with the semantics its statement renders.
type filteringEdgeSearcher struct {
	mu     sync.Mutex
	corpus []edgeCorpusEntry
}

func (f *filteringEdgeSearcher) EdgeCandidates(_ context.Context, method Method, q Query, limit int, minScore float64, filter *EdgeSearchFilter) ([]Candidate, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []Candidate
	for _, entry := range f.corpus {
		if edgeMatches(entry, filter) {
			out = append(out, Candidate{UUID: entry.uuid})
		}
	}
	return out, nil
}

func edgeMatches(entry edgeCorpusEntry, filter *EdgeSearchFilter) bool {
	if filter == nil {
		return true
	}
	if filter.EdgeTypes != nil && !slices.Contains(filter.EdgeTypes, entry.edgeType) {
		return false
	}
	if filter.EdgeUUIDs != nil && !slices.Contains(filter.EdgeUUIDs, entry.uuid) {
		return false
	}
	if filter.EdgeSourceNodeUUIDs != nil && !slices.Contains(filter.EdgeSourceNodeUUIDs, entry.source) {
		return false
	}
	if filter.EdgeTargetNodeUUIDs != nil && !slices.Contains(filter.EdgeTargetNodeUUIDs, entry.target) {
		return false
	}
	// the endpoint label alternation binds BOTH endpoints
	if filter.NodeLabels != nil &&
		(!labelsIntersect(entry.sourceLabels, filter.NodeLabels) || !labelsIntersect(entry.targetLabels, filter.NodeLabels)) {
		return false
	}
	if !dateFieldsMatch(entry, filter) {
		return false
	}
	return true
}

func dateFieldsMatch(entry edgeCorpusEntry, filter *EdgeSearchFilter) bool {
	fields := []struct {
		groups [][]DateFilter
		value  *time.Time
	}{
		{filter.ValidAt, entry.validAt},
		{filter.InvalidAt, entry.invalidAt},
		{filter.CreatedAt, entry.createdAt},
		{filter.ExpiredAt, entry.expiredAt},
	}
	for _, field := range fields {
		if field.groups == nil {
			continue
		}
		var groupOK bool
		for _, group := range field.groups {
			all := true
			for _, df := range group {
				if !dateMatches(field.value, df) {
					all = false
					break
				}
			}
			if all {
				groupOK = true
				break
			}
		}
		if !groupOK {
			return false
		}
	}
	return true
}

func dateMatches(value *time.Time, df DateFilter) bool {
	switch df.Op {
	case DateIsNull:
		return value == nil
	case DateIsNotNull:
		return value != nil
	}
	if value == nil || df.Date == nil {
		return false
	}
	switch df.Op {
	case DateEq:
		return value.Equal(*df.Date)
	case DateNeq:
		return !value.Equal(*df.Date)
	case DateGt:
		return value.After(*df.Date)
	case DateLt:
		return value.Before(*df.Date)
	case DateGte:
		return !value.Before(*df.Date)
	case DateLte:
		return !value.After(*df.Date)
	}
	return false
}

func timeAt(date string) *time.Time {
	t, err := time.Parse(time.RFC3339, date)
	if err != nil {
		panic(err)
	}
	return &t
}

// TestEdgeFilterEveryFieldApplied proves the edge filter surface at
// behavior time: EVERY field of the filter type, flipped alone, changes
// the candidate set - no exposed field is silently ignored.
func TestEdgeFilterEveryFieldApplied(t *testing.T) {
	t.Parallel()
	newFake := func() *filteringEdgeSearcher {
		return &filteringEdgeSearcher{corpus: []edgeCorpusEntry{
			{
				uuid: "ef-keep", edgeType: "WORKS_AT", source: "src-1", target: "tgt-1",
				sourceLabels: []string{"Alpha"}, targetLabels: []string{"Alpha"},
				validAt:   timeAt("2024-01-01T00:00:00Z"),
				createdAt: timeAt("2024-01-02T00:00:00Z"),
				expiredAt: timeAt("2024-01-03T00:00:00Z"),
			},
			{
				uuid: "ef-drop", edgeType: "USES", source: "src-2", target: "tgt-2",
				sourceLabels: []string{"Beta"}, targetLabels: []string{"Beta"},
				validAt:   timeAt("2024-06-01T00:00:00Z"),
				invalidAt: timeAt("2024-05-05T00:00:00Z"),
				createdAt: timeAt("2024-12-01T00:00:00Z"),
			},
		}}
	}
	run := func(t *testing.T, filter *EdgeSearchFilter) []string {
		t.Helper()
		env := newSearchEnv(t, defaultEmbedder())
		fake := newFake()
		env.searchers.set.Edge = fake
		for _, id := range []string{"ef-keep", "ef-drop"} {
			env.reader.edges[id] = models.EntityEdge{UUID: id, Fact: id, SourceNodeUUID: "src-1"}
		}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "filter", Recipe: &EdgeHybridRRF, EdgeFilter: filter})
		if err != nil {
			t.Fatal(err)
		}
		return edgeUUIDs(res.Edges)
	}

	baseline := run(t, nil)
	if !slices.Equal(baseline, []string{"ef-keep", "ef-drop"}) {
		t.Fatalf("no-filter baseline = %v, want the whole corpus", baseline)
	}

	cases := []struct {
		name   string
		filter *EdgeSearchFilter
		want   []string
	}{
		{"edge types", &EdgeSearchFilter{EdgeTypes: []string{"WORKS_AT"}}, []string{"ef-keep"}},
		{"edge uuids", &EdgeSearchFilter{EdgeUUIDs: []string{"ef-drop"}}, []string{"ef-drop"}},
		{"edge source node uuids", &EdgeSearchFilter{EdgeSourceNodeUUIDs: []string{"src-1"}}, []string{"ef-keep"}},
		{"edge target node uuids", &EdgeSearchFilter{EdgeTargetNodeUUIDs: []string{"tgt-2"}}, []string{"ef-drop"}},
		{"endpoint node labels", &EdgeSearchFilter{NodeLabels: []string{"Alpha"}}, []string{"ef-keep"}},
		{"valid at", &EdgeSearchFilter{ValidAt: [][]DateFilter{{{Date: timeAt("2024-01-01T00:00:00Z"), Op: DateEq}}}}, []string{"ef-keep"}},
		{"invalid at", &EdgeSearchFilter{InvalidAt: [][]DateFilter{{{Op: DateIsNull}}}}, []string{"ef-keep"}},
		{"created at", &EdgeSearchFilter{CreatedAt: [][]DateFilter{{{Date: timeAt("2024-01-03T00:00:00Z"), Op: DateLt}}}}, []string{"ef-keep"}},
		{"expired at", &EdgeSearchFilter{ExpiredAt: [][]DateFilter{{{Op: DateIsNotNull}}}}, []string{"ef-keep"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := run(t, tc.filter)
			if !slices.Equal(got, tc.want) {
				t.Errorf("kept %v, want %v", got, tc.want)
			}
			if slices.Equal(got, baseline) {
				t.Error("the field did not change the candidate set: it is not applied")
			}
		})
	}
}

// A negative result limit on either recipe shape is rejected up front as
// a validation error: it would otherwise reach the per-scope truncations
// and the recipe-stage capacity computation as a negative slice bound or
// capacity, panicking inside a fan-out worker. The rejection happens
// before ANY dependency work - no embedding request, no scope binding,
// no searcher call. Zero stays benign: it answers an empty result.
func TestNegativeRecipeLimitsRejectedBeforeDependencyWork(t *testing.T) {
	t.Parallel()

	t.Run("flat limit", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, failingEmbedder(t))
		recipe := NodeHybridRRF.Clone()
		recipe.Limit = -1
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe})
		graphErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || graphErr.Kind != grapherr.KindValidation {
			t.Fatalf("error = %v, want a validation error", err)
		}
		if !strings.Contains(graphErr.Detail, "limit") {
			t.Errorf("error detail %q must name the rejected limit", graphErr.Detail)
		}
		if len(res.Nodes) != 0 {
			t.Errorf("partial results leaked: %+v", res)
		}
		if bound := env.searchers.boundGroups(); len(bound) != 0 {
			t.Errorf("no scope binding may run before the limit check, got %d", len(bound))
		}
		if calls := env.node.callsFor(MethodBM25); len(calls) != 0 {
			t.Errorf("no searcher call may run before the limit check, got %d", len(calls))
		}
	})

	t.Run("combined limit", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, failingEmbedder(t))
		combined := CombinedHybridRRF.Clone()
		combined.Limit = -1
		_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Combined: combined})
		graphErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || graphErr.Kind != grapherr.KindValidation {
			t.Fatalf("error = %v, want a validation error", err)
		}
		if bound := env.searchers.boundGroups(); len(bound) != 0 {
			t.Errorf("no scope binding may run before the limit check, got %d", len(bound))
		}
	})

	t.Run("combined limit overrides sub-recipe limits", func(t *testing.T) {
		t.Parallel()
		// A negative limit on a combined sub-recipe is inert: the combined
		// value is the single source of truth on that path, so the search
		// runs normally under the combined limit.
		env := newSearchEnv(t, defaultEmbedder())
		combined := CombinedHybridRRF.Clone()
		if combined.Node != nil {
			combined.Node.Limit = -1
		}
		env.node.responses[MethodBM25] = candidatesOf("cl-ok")
		env.reader.nodes["cl-ok"] = models.EntityNode{UUID: "cl-ok", Name: "ok"}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Combined: combined})
		if err != nil {
			t.Fatalf("the combined limit must override the sub-recipe limits: %v", err)
		}
		if !slices.Equal(nodeUUIDs(res.Nodes), []string{"cl-ok"}) {
			t.Fatalf("nodes = %v, want the combined search to run", nodeUUIDs(res.Nodes))
		}
	})

	t.Run("zero limit answers empty", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, failingEmbedder(t))
		recipe := bm25OnlyRecipe()
		recipe.Limit = 0
		env.node.responses[MethodBM25] = candidatesOf("zl-1", "zl-2")
		env.reader.nodes["zl-1"] = models.EntityNode{UUID: "zl-1", Name: "one"}
		env.reader.nodes["zl-2"] = models.EntityNode{UUID: "zl-2", Name: "two"}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe})
		if err != nil {
			t.Fatalf("zero limit is valid, not an error: %v", err)
		}
		if len(res.Nodes) != 0 || len(res.NodeScores) != 0 {
			t.Fatalf("zero limit must answer empty, got %+v", res)
		}
	})
}
