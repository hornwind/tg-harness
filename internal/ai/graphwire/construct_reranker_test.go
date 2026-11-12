package graphwire

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
)

// stubReranker is an inert CrossEncoder proving identity of the injected
// client; no search runs in these construction tests.
type stubReranker struct{}

func (stubReranker) Rerank(context.Context, string, []string) ([]crossencoder.ScoredIndex, error) {
	return nil, nil
}

// The resolved reranker client travels through ConstructParams and
// becomes the ce argument of graphmemory.New unchanged.
func TestBuildPassesRerankerThroughParams(t *testing.T) {
	var ceArg crossencoder.CrossEncoder
	withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
		return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
			ceArg = ce
			return orig(backend, gen, emb, ce, cfg)
		}
	})

	f := newBuildFixture(t)
	injected := stubReranker{}
	f.params.Reranker = injected

	gm, _, err := BuildGraphMemory(f.params)
	require.NoError(t, err)
	require.NotNil(t, gm)
	t.Cleanup(func() { _ = gm.Close() })

	assert.Equal(t, injected, ceArg, "the injected reranker must reach graphmemory.New as the ce argument")
}
