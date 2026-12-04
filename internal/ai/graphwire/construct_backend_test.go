package graphwire

import (
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// countingFactory is a table replacement that records how often the
// selection step reached it. It optionally answers with a canned error or
// with a storage value, so one type serves the selection, the failure and
// the close-once criteria.
type countingFactory struct {
	calls    atomic.Int32
	err      error
	newStore func() graphmemory.Storage
	provider string
}

func (c *countingFactory) factory(_ storageSettings) (graphmemory.Storage, StorageTarget, error) {
	c.calls.Add(1)
	if c.err != nil {
		return nil, StorageTarget{}, c.err
	}
	target := StorageTarget{Provider: c.provider}
	if c.newStore != nil {
		return c.newStore(), target, nil
	}
	return nil, target, nil
}

// storageCounters holds one counting fake per provider.
type storageCounters struct {
	falkor   *countingFactory
	memgraph *countingFactory
	neo4j    *countingFactory
}

func (c *storageCounters) calls() (falkor, memgraph, neo4j int32) {
	return c.falkor.calls.Load(), c.memgraph.calls.Load(), c.neo4j.calls.Load()
}

// installCountingFactories replaces the whole provider table for one test
// and restores it afterwards. The table is package-global state, so every
// test that swaps it stays serial.
func installCountingFactories(t *testing.T) *storageCounters {
	t.Helper()
	orig := storageFactories
	c := &storageCounters{
		falkor:   &countingFactory{provider: config.GraphMemoryBackendFalkorDB},
		memgraph: &countingFactory{provider: config.GraphMemoryBackendMemgraph},
		neo4j:    &countingFactory{provider: config.GraphMemoryBackendNeo4j},
	}
	storageFactories = map[string]storageFactory{
		config.GraphMemoryBackendFalkorDB: c.falkor.factory,
		config.GraphMemoryBackendMemgraph: c.memgraph.factory,
		config.GraphMemoryBackendNeo4j:    c.neo4j.factory,
	}
	t.Cleanup(func() { storageFactories = orig })
	return c
}

// countingStorage counts Close calls over a real boundary value: the
// embedded interface supplies the per-scope surface this package cannot
// implement itself.
type countingStorage struct {
	graphmemory.Storage
	closes atomic.Int32
}

func (c *countingStorage) Close() error {
	c.closes.Add(1)
	return c.Storage.Close()
}

// lazyFalkorStorage builds a real boundary value over a root that never
// dials: 127.0.0.1:1 accepts nothing, and the root is lazy.
func lazyFalkorStorage(t *testing.T) graphmemory.Storage {
	t.Helper()
	root, err := driver.New(driver.Config{
		Addr:            "127.0.0.1:1",
		VectorDimension: 1024,
		Metric:          storageMetricCosine,
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	})
	require.NoError(t, err)
	t.Cleanup(func() { _ = root.Close() })
	storage, err := graphmemory.NewFalkorStorage(root)
	require.NoError(t, err)
	return storage
}

// withDummyGraphMemory replaces the assembly step so selection tests reach
// the provider table without constructing real model adapters.
func withDummyGraphMemory(t *testing.T) *atomic.Int32 {
	t.Helper()
	var calls atomic.Int32
	withGraphMemorySeam(t, func(graphMemoryCtor) graphMemoryCtor {
		return func(graphmemory.Storage, llm.LLMClient, embedder.Embedder, crossencoder.CrossEncoder, graphmemory.Config) (*graphmemory.GraphMemory, error) {
			calls.Add(1)
			return &graphmemory.GraphMemory{}, nil
		}
	})
	return &calls
}

// withBackend returns the fixture params with one provider selected.
func withBackend(p ConstructParams, provider string) ConstructParams {
	cfg := *p.Config
	cfg.GraphMemory.DatabaseBackend = provider
	p.Config = &cfg
	return p
}

func TestStorageSelectionMatrix(t *testing.T) {
	// The factory table is package-global: this test must not run in
	// parallel with any other table swap.
	for _, tc := range []struct {
		name     string
		provider string
		want     func(falkor, memgraph, neo4j int32) bool
	}{
		{"explicit falkordb selects only falkordb", config.GraphMemoryBackendFalkorDB, func(f, m, n int32) bool { return f == 1 && m == 0 && n == 0 }},
		{"explicit memgraph selects only memgraph", config.GraphMemoryBackendMemgraph, func(f, m, n int32) bool { return f == 0 && m == 1 && n == 0 }},
		{"explicit neo4j selects only neo4j", config.GraphMemoryBackendNeo4j, func(f, m, n int32) bool { return f == 0 && m == 0 && n == 1 }},
		{"the legacy empty value resolves to falkordb", "", func(f, m, n int32) bool { return f == 1 && m == 0 && n == 0 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			counters := installCountingFactories(t)
			assemblyCalls := withDummyGraphMemory(t)
			f := newBuildFixture(t)

			// Every fake answers with a real boundary value, so the
			// assembly step receives one whichever provider is selected;
			// the call counters, not the returned values, are the proof.
			for _, fake := range []*countingFactory{counters.falkor, counters.memgraph, counters.neo4j} {
				fake.newStore = func() graphmemory.Storage { return lazyFalkorStorage(t) }
			}

			gm, target, err := BuildGraphMemory(withBackend(f.params, tc.provider))
			require.NoError(t, err)
			require.NotNil(t, gm)
			assert.EqualValues(t, 1, assemblyCalls.Load())

			falkor, memgraph, neo4j := counters.calls()
			if !tc.want(falkor, memgraph, neo4j) {
				t.Fatalf("factory calls falkor=%d memgraph=%d neo4j=%d, want only the selected provider", falkor, memgraph, neo4j)
			}
			wantProvider := tc.provider
			if wantProvider == "" {
				wantProvider = config.GraphMemoryBackendFalkorDB
			}
			assert.Equal(t, wantProvider, target.Provider)
		})
	}
}

func TestStorageSelectionUnknownProviderFailsExplicitly(t *testing.T) {
	counters := installCountingFactories(t)
	assemblyCalls := withDummyGraphMemory(t)
	f := newBuildFixture(t)

	_, _, err := BuildGraphMemory(withBackend(f.params, "Postgres"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Postgres")
	assert.Contains(t, err.Error(), "not a supported provider")
	graphErr, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindValidation, graphErr.Kind)

	falkor, memgraph, neo4j := counters.calls()
	assert.Zero(t, falkor)
	assert.Zero(t, memgraph)
	assert.Zero(t, neo4j)
	assert.Zero(t, assemblyCalls.Load(), "an unknown provider must not reach the assembly step")
}

func TestStorageNoFallbackOnUnavailableBackend(t *testing.T) {
	counters := installCountingFactories(t)
	assemblyCalls := withDummyGraphMemory(t)
	counters.memgraph.err = errors.New("dial tcp 127.0.0.1:7687: connection refused")

	f := newBuildFixture(t)
	cfg := *f.params.Config
	cfg.GraphMemory.DatabaseBackend = config.GraphMemoryBackendMemgraph
	cfg.GraphMemory.Bolt = config.GraphMemoryBoltConfig{
		URI:      "bolt://127.0.0.1:7687",
		Username: "graph-user",
		Password: "s3cret-credential",
	}
	p := f.params
	p.Config = &cfg

	gm, _, err := BuildGraphMemory(p)
	require.Error(t, err)
	assert.Nil(t, gm)

	graphErr, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindValidation, graphErr.Kind)
	assert.Contains(t, err.Error(), config.GraphMemoryBackendMemgraph)
	assert.Contains(t, err.Error(), "no other provider was tried")
	// Redaction duty at this boundary: the configured secret never reaches
	// the error text.
	assert.NotContains(t, err.Error(), "s3cret-credential")
	assert.NotContains(t, err.Error(), "graph-user")

	falkor, memgraph, neo4j := counters.calls()
	assert.Zero(t, falkor, "a failing memgraph selection must never fall back to falkordb")
	assert.EqualValues(t, 1, memgraph)
	assert.Zero(t, neo4j, "a failing memgraph selection must never fall back to neo4j")
	assert.Zero(t, assemblyCalls.Load(), "no GraphMemory may be constructed when the selected backend fails")
}

func TestStorageDisabledConstructsNothing(t *testing.T) {
	counters := installCountingFactories(t)
	assemblyCalls := withDummyGraphMemory(t)
	f := newBuildFixture(t)

	cfg := *f.params.Config
	cfg.GraphMemory.Enabled = false
	cfg.GraphMemory.DatabaseBackend = config.GraphMemoryBackendMemgraph
	cfg.GraphMemory.Bolt = config.GraphMemoryBoltConfig{
		URI:      "bolt://127.0.0.1:7687",
		Username: "graph-user",
		Password: "s3cret-credential",
	}
	p := f.params
	p.Config = &cfg

	gm, target, err := BuildGraphMemory(p)
	require.Error(t, err)
	assert.Nil(t, gm)
	assert.Equal(t, StorageTarget{}, target)
	assert.Contains(t, err.Error(), "graph_memory.enabled: true")

	falkor, memgraph, neo4j := counters.calls()
	assert.Zero(t, falkor)
	assert.Zero(t, memgraph)
	assert.Zero(t, neo4j)
	assert.Zero(t, assemblyCalls.Load())
}

func TestDimensionMismatchRejectedBeforeConstruction(t *testing.T) {
	counters := installCountingFactories(t)
	assemblyCalls := withDummyGraphMemory(t)
	f := newBuildFixture(t)

	cfg := *f.params.Config
	// The fixture's embedder entry declares 1024 dimensions; the config
	// pins 512, so both sides of the agreement are mismatched values.
	cfg.GraphMemory.VectorDimension = 512
	p := f.params
	p.Config = &cfg

	_, _, err := BuildGraphMemory(p)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "dimension mismatch")
	assert.Contains(t, err.Error(), "512")
	assert.Contains(t, err.Error(), "1024")

	falkor, memgraph, neo4j := counters.calls()
	assert.Zero(t, falkor)
	assert.Zero(t, memgraph)
	assert.Zero(t, neo4j)
	assert.Zero(t, assemblyCalls.Load())
}

func TestFalkorLegacyPathUnchanged(t *testing.T) {
	f := newBuildFixture(t)
	legacy := *f.params.Config

	var captured driver.Config
	var called atomic.Int32
	origRoot := newFalkorRoot
	newFalkorRoot = func(cfg driver.Config) (*driver.Root, error) {
		called.Add(1)
		captured = cfg
		return origRoot(cfg)
	}
	t.Cleanup(func() { newFalkorRoot = origRoot })

	gm, target, err := BuildGraphMemory(f.params)
	require.NoError(t, err)
	require.NotNil(t, gm)
	t.Cleanup(func() { _ = gm.Close() })
	assert.EqualValues(t, 1, called.Load())

	// Field-by-field pin of the legacy FalkorDB mapping: every value the
	// unchanged configuration carries reaches the driver verbatim, and the
	// metric is the pinned constant rather than the configured string.
	assert.Equal(t, legacy.GraphMemory.Addr, captured.Addr)
	assert.Equal(t, legacy.GraphMemory.Username, captured.Username)
	assert.Equal(t, legacy.GraphMemory.Password, captured.Password)
	assert.Equal(t, legacy.GraphMemory.VectorDimension, captured.VectorDimension)
	assert.Equal(t, storageMetricCosine, captured.Metric)
	assert.Equal(t, "cosine", captured.Metric)
	assert.Equal(t, 5*time.Second, captured.ConnectTimeout)
	assert.Equal(t, 30*time.Second, captured.ReadTimeout)
	assert.Equal(t, 30*time.Second, captured.WriteTimeout)
	assert.Equal(t, 60*time.Second, captured.QueryTimeout)

	assert.Equal(t, config.GraphMemoryBackendFalkorDB, target.Provider)
	assert.Equal(t, legacy.GraphMemory.Addr, target.Endpoint)
	assert.Equal(t, falkorGraphNamespace, target.Database)
	assert.Equal(t, routingSchemeFalkorGraphKeys, target.Routing)
}

func TestStorageTargetIdentity(t *testing.T) {
	for _, tc := range []struct {
		name        string
		provider    string
		addr        string
		bolt        config.GraphMemoryBoltConfig
		wantProv    string
		wantTarget  string
		wantRouting string
		wantDB      string
	}{
		{
			name:        "falkordb carries the graph-key namespace",
			provider:    config.GraphMemoryBackendFalkorDB,
			addr:        "falkor.internal:6379",
			wantProv:    config.GraphMemoryBackendFalkorDB,
			wantTarget:  "falkor.internal:6379",
			wantRouting: routingSchemeFalkorGraphKeys,
			wantDB:      falkorGraphNamespace,
		},
		{
			name:     "memgraph resolves the default database and sanitizes the endpoint",
			provider: config.GraphMemoryBackendMemgraph,
			bolt: config.GraphMemoryBoltConfig{
				URI:      "bolt://graph.internal:7687?database=other",
				Username: "graph-user",
				Password: "s3cret-credential",
			},
			wantProv:    config.GraphMemoryBackendMemgraph,
			wantTarget:  "bolt://graph.internal:7687",
			wantRouting: routingSchemeBoltPartitions,
			wantDB:      config.GraphMemoryBackendMemgraph,
		},
		{
			name:     "neo4j honors the configured database name",
			provider: config.GraphMemoryBackendNeo4j,
			bolt: config.GraphMemoryBoltConfig{
				URI:      "bolt+s://graph.internal:7687",
				Database: "memory",
			},
			wantProv:    config.GraphMemoryBackendNeo4j,
			wantTarget:  "bolt+s://graph.internal:7687",
			wantRouting: routingSchemeBoltPartitions,
			wantDB:      "memory",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newBuildFixture(t)
			cfg := *f.params.Config
			cfg.GraphMemory.DatabaseBackend = tc.provider
			cfg.GraphMemory.Addr = tc.addr
			cfg.GraphMemory.Bolt = tc.bolt
			p := f.params
			p.Config = &cfg

			gm, target, err := BuildGraphMemory(p)
			require.NoError(t, err)
			require.NotNil(t, gm)
			t.Cleanup(func() { _ = gm.Close() })

			assert.Equal(t, tc.wantProv, target.Provider)
			assert.Equal(t, tc.wantTarget, target.Endpoint)
			assert.Equal(t, tc.wantDB, target.Database)
			assert.Equal(t, tc.wantRouting, target.Routing)
			// Credential-free by construction: the identity never carries a
			// userinfo component, a query string or a configured secret.
			assert.NotContains(t, target.Endpoint, "@")
			assert.NotContains(t, target.Endpoint, "?")
			assert.NotContains(t, target.Endpoint, "s3cret")
			assert.NotContains(t, target.Database, "s3cret")
			assert.NotContains(t, target.Provider, "s3cret")
			assert.NotContains(t, target.Routing, "s3cret")
		})
	}
}

func TestSanitizedBoltTargetRedaction(t *testing.T) {
	for _, tc := range []struct {
		name string
		uri  string
		want string
	}{
		{"plain bolt uri", "bolt://graph.internal:7687", "bolt://graph.internal:7687"},
		{"userinfo is dropped", "bolt://user:secret@graph.internal:7687", "bolt://graph.internal:7687"},
		{"query string is dropped", "bolt://graph.internal:7687?database=neo4j&retry=3", "bolt://graph.internal:7687"},
		{"userinfo and query are dropped together", "bolt://user:secret@graph.internal:7687?database=neo4j", "bolt://graph.internal:7687"},
		{"tls scheme is preserved", "bolt+s://graph.internal:7687", "bolt+s://graph.internal:7687"},
		{"a hostless uri renders empty", "not-a-uri", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := sanitizedBoltTarget(tc.uri)
			assert.Equal(t, tc.want, got)
			assert.NotContains(t, got, "secret")
			assert.NotContains(t, got, "?")
		})
	}
}

func TestGraphMemoryCloseInvokesStorageCloseOnce(t *testing.T) {
	counters := installCountingFactories(t)
	var counted *countingStorage
	counters.falkor.newStore = func() graphmemory.Storage {
		counted = &countingStorage{Storage: lazyFalkorStorage(t)}
		return counted
	}

	f := newBuildFixture(t)
	gm, _, err := BuildGraphMemory(f.params)
	require.NoError(t, err)
	require.NotNil(t, gm)

	require.NoError(t, gm.Close())
	require.NoError(t, gm.Close())
	require.NotNil(t, counted)
	assert.EqualValues(t, 1, counted.closes.Load(), "Close must reach the storage exactly once")
}
