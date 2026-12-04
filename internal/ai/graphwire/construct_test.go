package graphwire

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// buildSeq uniquifies registry names across tests: backend registration on
// the shared singleton rejects duplicates, and every fixture needs its own.
var buildSeq atomic.Int32

// buildFixture assembles fresh dependencies for one construction test: an
// offline-constructed backend registered in the real registry, an embedder
// registry with one 1024-dimensional entry, a small real pool, and an
// enabled config pointing at 127.0.0.1:1, where nothing listens (the
// driver root is lazy, so construction never dials).
type buildFixture struct {
	params      ConstructParams
	backendName string
	embedName   string
	embRegistry *embedders.Registry
	pool        *agentpool.AgentPool
}

func newBuildFixture(t *testing.T) *buildFixture {
	t.Helper()
	seq := buildSeq.Add(1)
	backendName := fmt.Sprintf("graphwire-build-%d", seq)
	embedName := fmt.Sprintf("graphwire-embed-%d", seq)

	gen, err := openai.New(
		openai.WithToken("test-token"),
		openai.WithModel("test-model"),
		openai.WithBaseURL("http://127.0.0.1:1/v1"),
	)
	require.NoError(t, err)
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(
		backendName,
		config.ModelConfig{Name: backendName, URL: "http://127.0.0.1:1", JSONSchemaResponseFormat: true},
		true,
		models.ModelPurposeChat,
		gen,
	))

	embRegistry := embedders.NewRegistry()
	require.NoError(t, embRegistry.Register(embedders.Entry{
		Name:       embedName,
		BaseURL:    "http://127.0.0.1:1/v1",
		APIKey:     "test-token",
		Model:      "text-embedding-test",
		Dimensions: 1024,
		Timeout:    5 * time.Second,
	}))

	pool := agentpool.New(
		agentpool.WithNonBlocking(true),
		agentpool.WithMaxWorkers(1),
		agentpool.WithQueueSize(1),
	)
	t.Cleanup(pool.StopAndWait)

	cfg := config.Config{
		GraphMemory: config.GraphMemoryConfig{
			Enabled:         true,
			Addr:            "127.0.0.1:1",
			ConnectTimeout:  "5s",
			ReadTimeout:     "30s",
			WriteTimeout:    "30s",
			QueryTimeout:    "60s",
			VectorDimension: 1024,
			LLMBackends:     config.GraphMemoryBackends{Default: backendName, Small: backendName},
			EmbedderName:    embedName,
		},
	}
	return &buildFixture{
		params: ConstructParams{
			Config:    &cfg,
			Registry:  core.GetBackendRegistry(),
			Pool:      pool,
			Embedders: embRegistry,
		},
		backendName: backendName,
		embedName:   embedName,
		embRegistry: embRegistry,
		pool:        pool,
	}
}

// doneAgent is the trivial completing agent proving the borrowed pool
// still accepts work after Build and gm.Close.
type doneAgent struct{}

func (doneAgent) Execute(_ context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	return &llms.ContentResponse{}, nil
}

// graphMemoryCtor is the newGraphMemory seam's signature.
type graphMemoryCtor = func(graphmemory.Storage, llm.LLMClient, embedder.Embedder, crossencoder.CrossEncoder, graphmemory.Config) (*graphmemory.GraphMemory, error)

// withGraphMemorySeam swaps the newGraphMemory seam for wrap and restores
// the original when the test ends.
func withGraphMemorySeam(t *testing.T, wrap func(orig graphMemoryCtor) graphMemoryCtor) {
	t.Helper()
	orig := newGraphMemory
	newGraphMemory = wrap(orig)
	t.Cleanup(func() { newGraphMemory = orig })
}

func TestBuildRejectsDisabledAndNil(t *testing.T) {
	f := newBuildFixture(t)

	t.Run("disabled config names the fix", func(t *testing.T) {
		disabledCfg := *f.params.Config
		disabledCfg.GraphMemory.Enabled = false
		p := f.params
		p.Config = &disabledCfg

		gm, _, err := BuildGraphMemory(p)
		require.Error(t, err)
		assert.Nil(t, gm)
		assert.Contains(t, err.Error(), "graph_memory.enabled: true")
		assert.Contains(t, err.Error(), "do not call this helper")
	})

	cases := []struct {
		name   string
		mutate func(p *ConstructParams)
		want   string
	}{
		{
			name:   "nil config",
			mutate: func(p *ConstructParams) { p.Config = nil },
			want:   "Config is nil",
		},
		{
			name:   "nil registry",
			mutate: func(p *ConstructParams) { p.Registry = nil },
			want:   "Registry is nil",
		},
		{
			name:   "nil pool",
			mutate: func(p *ConstructParams) { p.Pool = nil },
			want:   "Pool is nil",
		},
		{
			name:   "nil embedders",
			mutate: func(p *ConstructParams) { p.Embedders = nil },
			want:   "Embedders is nil",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := f.params
			tc.mutate(&p)

			gm, _, err := BuildGraphMemory(p)
			require.Error(t, err)
			assert.Nil(t, gm)
			assert.Contains(t, err.Error(), tc.want)
			ge, ok := errors.AsType[*grapherr.Error](err)
			require.True(t, ok)
			assert.Equal(t, grapherr.KindValidation, ge.Kind)
		})
	}
}

func TestBuildFailsClosedOnMissingRuntimeDeps(t *testing.T) {
	f := newBuildFixture(t)

	t.Run("config-valid tier name never registered", func(t *testing.T) {
		// Simulates a FillRegistry skip: the name passes config
		// validation but no backend exists at runtime.
		cfg := *f.params.Config
		cfg.GraphMemory.LLMBackends = config.GraphMemoryBackends{
			Default: "graphwire-build-skipped",
			Small:   f.backendName,
		}
		p := f.params
		p.Config = &cfg

		gm, _, err := BuildGraphMemory(p)
		require.Error(t, err)
		assert.Nil(t, gm)
		assert.Contains(t, err.Error(), "graphwire-build-skipped")
		assert.Contains(t, err.Error(), "llm_backends.default")
	})

	t.Run("embedder name missing from registry", func(t *testing.T) {
		cfg := *f.params.Config
		cfg.GraphMemory.EmbedderName = "graphwire-embed-missing"
		p := f.params
		p.Config = &cfg

		gm, _, err := BuildGraphMemory(p)
		require.Error(t, err)
		assert.Nil(t, gm)
		assert.Contains(t, err.Error(), "graphwire-embed-missing")
	})

	t.Run("dimension mismatch names both values", func(t *testing.T) {
		narrow := fmt.Sprintf("%s-768", f.embedName)
		require.NoError(t, f.embRegistry.Register(embedders.Entry{
			Name:       narrow,
			BaseURL:    "http://127.0.0.1:1/v1",
			APIKey:     "test-token",
			Model:      "text-embedding-test",
			Dimensions: 768,
			Timeout:    5 * time.Second,
		}))
		cfg := *f.params.Config
		cfg.GraphMemory.EmbedderName = narrow
		p := f.params
		p.Config = &cfg

		gm, _, err := BuildGraphMemory(p)
		require.Error(t, err)
		assert.Nil(t, gm)
		assert.Contains(t, err.Error(), "dimension mismatch")
		assert.Contains(t, err.Error(), "768")
		assert.Contains(t, err.Error(), "1024")
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindValidation, ge.Kind)
	})
}

func TestBuildClosesStorageOnLateFailure(t *testing.T) {
	// No public input can fail steps 6-8 after steps 1-5 pass, so the
	// seam is the only workable trigger for a late failure.
	withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
		return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
			return nil, grapherr.NewValidationError(opBuild, "forced assembly failure")
		}
	})
	origClose := closeStorage
	var closes atomic.Int32
	closeStorage = func(s graphmemory.Storage) error {
		closes.Add(1)
		return origClose(s)
	}
	t.Cleanup(func() { closeStorage = origClose })

	f := newBuildFixture(t)
	gm, _, err := BuildGraphMemory(f.params)
	require.Error(t, err)
	assert.Nil(t, gm)
	assert.EqualValues(t, 1, closes.Load())
}

func TestBuildOwnershipContract(t *testing.T) {
	origClose := closeStorage
	var closes atomic.Int32
	closeStorage = func(s graphmemory.Storage) error {
		closes.Add(1)
		return origClose(s)
	}
	t.Cleanup(func() { closeStorage = origClose })

	f := newBuildFixture(t)
	f.params.Logger = logging.GetLogger()

	gm, _, err := BuildGraphMemory(f.params)
	require.NoError(t, err)
	require.NotNil(t, gm)
	// Success never closes the root: only the caller's Close may.
	assert.EqualValues(t, 0, closes.Load())

	// The caller owns the root and closes it through gm.Close.
	require.NoError(t, gm.Close())

	// The pool is borrowed, never stopped: it still accepts and
	// completes work after Build and gm.Close.
	history := []llms.MessageContent{}
	_, err = f.pool.SubmitSync(t.Context(), &agentpool.AgentTask{
		Agent:   doneAgent{},
		History: &history,
	})
	require.NoError(t, err)

	// The embedder registry is borrowed and untouched.
	_, err = f.embRegistry.Get(f.embedName)
	require.NoError(t, err)
}

func TestBuildNoNetwork(t *testing.T) {
	// Every leg ends at an address where nothing listens: success alone
	// proves construction is lazy (a dialing client would block to timeout,
	// and first use would fail).
	for _, tc := range []struct {
		name     string
		provider string
		boltURI  string
		want     string
	}{
		{"falkordb", config.GraphMemoryBackendFalkorDB, "", falkorGraphNamespace},
		{"memgraph", config.GraphMemoryBackendMemgraph, "bolt://127.0.0.1:1", config.GraphMemoryBackendMemgraph},
		{"neo4j", config.GraphMemoryBackendNeo4j, "bolt://127.0.0.1:1", config.GraphMemoryBackendNeo4j},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newBuildFixture(t)
			p := withBackend(f.params, tc.provider)
			if tc.boltURI != "" {
				cfg := *p.Config
				cfg.GraphMemory.Bolt = config.GraphMemoryBoltConfig{URI: tc.boltURI}
				p.Config = &cfg
			}

			gm, target, err := BuildGraphMemory(p)
			require.NoError(t, err)
			require.NotNil(t, gm)
			t.Cleanup(func() { _ = gm.Close() })
			assert.Equal(t, tc.want, target.Database)
		})
	}
}

func TestBuildNilCrossEncoderRecipes(t *testing.T) {
	logger := logging.GetLogger()
	var ceArg crossencoder.CrossEncoder
	var cfgArg graphmemory.Config
	withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
		return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
			ceArg = ce
			cfgArg = cfg
			return orig(backend, gen, emb, ce, cfg)
		}
	})

	f := newBuildFixture(t)
	f.params.Logger = logger

	gm, _, err := BuildGraphMemory(f.params)
	require.NoError(t, err)
	require.NotNil(t, gm) // proves the seam ran and captured real arguments
	t.Cleanup(func() { _ = gm.Close() })

	// Decision 7 pin: no cross-encoder is constructed; recipes that need
	// one (RerankerCrossEncoder) are unavailable to this GraphMemory.
	assert.Nil(t, ceArg)
	// The logger passes straight through with no adapter or discard.
	assert.Same(t, logger, cfgArg.Logger)
}

func TestBuildEnablesRawEpisodeContentStorage(t *testing.T) {
	var (
		captured graphmemory.Config
		called   bool
	)
	withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
		return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
			captured = cfg
			called = true
			return orig(backend, gen, emb, ce, cfg)
		}
	})

	f := newBuildFixture(t)
	gm, _, err := BuildGraphMemory(f.params)
	require.NoError(t, err)
	require.NotNil(t, gm)
	t.Cleanup(func() { _ = gm.Close() })

	require.True(t, called, "the assembly step did not run, so the captured config is not the production input")
	assert.True(t, captured.StoreRawEpisodeContent,
		"production construction must enable raw episode content storage: a summary rebuild reads stored episode bodies")
}

// TestBuildCarriesExtractionMode proves the effective host extraction mode
// reaches the core Config through the host resolver: the fixture default
// carries separate, and an explicit combined_english carries through.
func TestBuildCarriesExtractionMode(t *testing.T) {
	captureConfig := func(t *testing.T, mutateHost func(*config.GraphMemoryConfig)) graphmemory.Config {
		t.Helper()
		var captured graphmemory.Config
		withGraphMemorySeam(t, func(orig graphMemoryCtor) graphMemoryCtor {
			return func(backend graphmemory.Storage, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg graphmemory.Config) (*graphmemory.GraphMemory, error) {
				captured = cfg
				return orig(backend, gen, emb, ce, cfg)
			}
		})
		f := newBuildFixture(t)
		if mutateHost != nil {
			cfg := *f.params.Config
			mutateHost(&cfg.GraphMemory)
			f.params.Config = &cfg
		}
		gm, _, err := BuildGraphMemory(f.params)
		require.NoError(t, err)
		require.NotNil(t, gm)
		t.Cleanup(func() { _ = gm.Close() })
		return captured
	}

	t.Run("fixture config carries separate", func(t *testing.T) {
		captured := captureConfig(t, nil)
		assert.Equal(t, graphmemory.ExtractionModeSeparate, captured.SingleEpisodeExtraction)
	})

	t.Run("host combined_english carries through", func(t *testing.T) {
		captured := captureConfig(t, func(g *config.GraphMemoryConfig) {
			g.SingleEpisodeExtraction = config.GraphMemoryExtractionCombinedEnglish
		})
		assert.Equal(t, graphmemory.ExtractionModeCombinedEnglish, captured.SingleEpisodeExtraction)
	})
}
