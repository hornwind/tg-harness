package search

import (
	"context"
	"errors"
	"math"
	"net"
	"net/url"
	"slices"
	"syscall"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// A reranker failure fails the whole recipe: the cross-encoder stage's
// error surfaces verbatim and no partial results leak. The empty-passage
// counterpart (no reranker call at all) is pinned in entry_test.
func TestCrossEncoderErrorFailsRecipe(t *testing.T) {
	t.Parallel()
	env := newSearchEnv(t, defaultEmbedder())
	sentinel := errors.New("reranker endpoint returned HTTP 503")
	env.deps.Reranker = failingReranker{err: sentinel}

	env.edge.responses[MethodBM25] = candidatesOf("ce-1", "ce-2")
	for _, id := range []string{"ce-1", "ce-2"} {
		env.reader.edges[id] = models.EntityEdge{UUID: id, Fact: id, Episodes: []string{"e"}}
	}
	recipe := &Recipe{Name: "ce-outage", Scope: ScopeEdge, Methods: []Method{MethodBM25}, Reranker: RerankerCrossEncoder, Limit: 10}

	results, err := Entry(t.Context(), env.deps, SearchInput{Query: "reranker outage", Recipe: recipe})
	if !errors.Is(err, sentinel) {
		t.Fatalf("error = %v, want the reranker failure verbatim", err)
	}
	if len(results.Edges) != 0 || len(results.EdgeScores) != 0 {
		t.Fatalf("partial results leaked on the reranker failure: %+v", results)
	}
}

// failingReranker fails every call with the scripted error, the shape a
// dead or erroring rerank endpoint produces.
type failingReranker struct {
	err error
}

func (f failingReranker) Rerank(_ context.Context, _ string, _ []string) ([]crossencoder.ScoredIndex, error) {
	return nil, f.err
}

// An injected embedder's failures must reach the caller inside the error
// taxonomy with the cause preserved: a plain native error wraps as Query
// (errors.Is still matches the sentinel), caller cancellation becomes
// Canceled, a connection-class cause becomes Transport, and an error the
// embedder already classified passes through with its kind intact. Every
// failure lands before any scope searcher is bound.
func TestInjectedEmbedderFailuresClassified(t *testing.T) {
	t.Parallel()
	embed := func(fn func(context.Context) error) embedderFunc {
		return func(ctx context.Context, _ []string) ([][]float32, error) {
			return nil, fn(ctx)
		}
	}
	wantKind := func(t *testing.T, err error, kind grapherr.Kind) *grapherr.Error {
		t.Helper()
		graphErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || graphErr.Kind != kind {
			t.Fatalf("error = %v, want a classified %v failure", err, kind)
		}
		return graphErr
	}

	t.Run("plain error wraps as query", func(t *testing.T) {
		t.Parallel()
		sentinel := errors.New("native provider failed")
		env := newSearchEnv(t, embed(func(context.Context) error { return sentinel }))
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &NodeHybridRRF})
		if !errors.Is(err, sentinel) {
			t.Fatalf("error = %v, want the native sentinel preserved for errors.Is", err)
		}
		_ = wantKind(t, err, grapherr.KindQuery)
		if len(res.Nodes) != 0 {
			t.Errorf("partial results leaked: %+v", res)
		}
		if bound := env.searchers.boundGroups(); len(bound) != 0 {
			t.Errorf("the failure must land before any scope dispatch, but %d scope bindings ran", len(bound))
		}
	})

	t.Run("cancellation becomes canceled", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, embed(func(ctx context.Context) error { return ctx.Err() }))
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err := Entry(ctx, env.deps, SearchInput{Query: "q", Recipe: &NodeHybridRRF})
		_ = wantKind(t, err, grapherr.KindCancelled)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("error = %v, want the context cause preserved", err)
		}
	})

	t.Run("transport cause becomes transport", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, embed(func(context.Context) error {
			return &url.Error{Op: "Post", URL: "http://embeddings.local/v1/embeddings", Err: &net.OpError{Op: "write", Err: syscall.EPIPE}}
		}))
		_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &NodeHybridRRF})
		_ = wantKind(t, err, grapherr.KindTransport)
		if !errors.Is(err, syscall.EPIPE) {
			t.Fatalf("error = %v, want the broken-pipe cause preserved", err)
		}
	})

	t.Run("already classified passes through", func(t *testing.T) {
		t.Parallel()
		cause := errors.New("connection reset by peer")
		env := newSearchEnv(t, embed(func(context.Context) error {
			return grapherr.NewTransportError("embed-batch", cause)
		}))
		_, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: &NodeHybridRRF})
		_ = wantKind(t, err, grapherr.KindTransport)
		if !errors.Is(err, cause) {
			t.Fatalf("error = %v, want the embedder's own cause preserved", err)
		}
	})
}

// A reranker's plain native failure also arrives classified: the public
// entry returns it as a Query failure carrying the sentinel, not the raw
// error (the verbatim-errors.Is half is pinned in the test above this
// file's reranker test).
func TestRerankerFailureClassifiedAsQuery(t *testing.T) {
	t.Parallel()
	sentinel := errors.New("rerank endpoint unreachable")
	env := newSearchEnv(t, defaultEmbedder())
	env.deps.Reranker = failingReranker{err: sentinel}
	env.edge.responses[MethodBM25] = candidatesOf("ce-classified")
	env.reader.edges["ce-classified"] = models.EntityEdge{UUID: "ce-classified", Fact: "fact"}
	recipe := &Recipe{Name: "ce-classify", Scope: ScopeEdge, Methods: []Method{MethodBM25}, Reranker: RerankerCrossEncoder, Limit: 10}

	_, err := Entry(t.Context(), env.deps, SearchInput{Query: "rerank", Recipe: recipe})
	if !errors.Is(err, sentinel) {
		t.Fatalf("error = %v, want the reranker sentinel preserved", err)
	}
	graphErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || graphErr.Kind != grapherr.KindQuery {
		t.Fatalf("error = %v, want a classified query failure", err)
	}
}

// Stored MMR candidate vectors are validated before the scoring math: a
// NaN or either infinity fails the whole search with Validation (NaN
// bypasses the minimum-score gate and would surface as a successful
// score), and a width disagreeing with the configured dimension - or,
// with none configured, the query vector's width - fails the same way.
// Valid vectors keep scoring finite and a candidate without any stored
// vector drops out of the ranking instead of failing the call.
func TestMMRStoredVectorsValidatedBeforeScoring(t *testing.T) {
	t.Parallel()
	recipe := &Recipe{Name: "mmr-stored", Scope: ScopeNode, Methods: []Method{MethodBM25}, Reranker: RerankerMMR, Limit: 10}
	run := func(t *testing.T, env *searchEnv, vector []float64) (Results, error) {
		t.Helper()
		env.node.responses[MethodBM25] = candidatesOf("mv-bad")
		env.embeds.nodes["mv-bad"] = vector
		env.reader.nodes["mv-bad"] = models.EntityNode{UUID: "mv-bad", Name: "bad"}
		return Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe})
	}
	for name, vector := range map[string][]float64{
		"nan":                {math.NaN(), 0},
		"positive infinity":  {math.Inf(1), 0},
		"negative infinity":  {math.Inf(-1), 0},
		"short":              {1},
		"long against query": {1, 0, 0},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			env := newSearchEnv(t, defaultEmbedder()) // query [1,0]: no configured width, so the query bounds it
			res, err := run(t, env, vector)
			graphErr, ok := errors.AsType[*grapherr.Error](err)
			if !ok || graphErr.Kind != grapherr.KindValidation {
				t.Fatalf("error = %v, want a validation error", err)
			}
			if len(res.Nodes) != 0 || len(res.NodeScores) != 0 {
				t.Errorf("partial results leaked on the stored-vector failure: %+v", res)
			}
		})
	}

	t.Run("configured dimension bounds the width", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, embedderFunc(func(context.Context, []string) ([][]float32, error) {
			return [][]float32{{0.5, 0.5, 0.5, 0.5}}, nil
		}))
		env.deps.EmbeddingDimension = 4
		_, err := run(t, env, []float64{1, 0}) // finite but width 2 against the configured 4
		graphErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || graphErr.Kind != grapherr.KindValidation {
			t.Fatalf("error = %v, want a validation error against the configured width", err)
		}
	})

	t.Run("valid vectors score finite", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		env.node.responses[MethodBM25] = candidatesOf("mv-1", "mv-2")
		env.embeds.nodes["mv-1"] = []float64{1, 0}
		env.embeds.nodes["mv-2"] = []float64{0, 1}
		env.reader.nodes["mv-1"] = models.EntityNode{UUID: "mv-1", Name: "one"}
		env.reader.nodes["mv-2"] = models.EntityNode{UUID: "mv-2", Name: "two"}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe})
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Nodes) != 2 || len(res.NodeScores) != 2 {
			t.Fatalf("nodes = %v scores = %v, want both valid candidates", res.Nodes, res.NodeScores)
		}
		for _, score := range res.NodeScores {
			if math.IsNaN(score) || math.IsInf(score, 0) {
				t.Fatalf("scores = %v, want finite values only", res.NodeScores)
			}
		}
	})

	t.Run("absent vector drops its candidate only", func(t *testing.T) {
		t.Parallel()
		env := newSearchEnv(t, defaultEmbedder())
		env.node.responses[MethodBM25] = candidatesOf("mv-have", "mv-missing")
		env.embeds.nodes["mv-have"] = []float64{1, 0}
		env.reader.nodes["mv-have"] = models.EntityNode{UUID: "mv-have", Name: "have"}
		env.reader.nodes["mv-missing"] = models.EntityNode{UUID: "mv-missing", Name: "missing"}
		res, err := Entry(t.Context(), env.deps, SearchInput{Query: "q", Recipe: recipe})
		if err != nil {
			t.Fatalf("a candidate without a stored vector must drop out, not fail the call: %v", err)
		}
		if !slices.Equal(nodeUUIDs(res.Nodes), []string{"mv-have"}) {
			t.Fatalf("nodes = %v, want only the candidate carrying a vector", nodeUUIDs(res.Nodes))
		}
	})
}
