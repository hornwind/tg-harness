// Package temporallane is a deterministic verification lane for the graph
// memory engine's temporal fact filters. It seeds facts through the real
// ingestion pipeline with a scripted generation client, a deterministic
// embedder and a deterministic cross-encoder, then issues fact searches with
// every documented filter shape and compares the admitted fact set against an
// in-memory reference predicate. No model is called and no extraction is
// left to chance, so the lane can assert exact set equality rather than a
// ranked sample.
//
// The lane is inert by default: a provider without an endpoint in the
// environment is skipped by name, and a run that exercises no provider says
// so in its report instead of passing quietly. Set GRAPHMEMORY_TEMPORAL_LANE=1
// to demand that every selected provider has an endpoint; a missing one then
// fails the run rather than skipping.
//
// Environment contract:
//
//	GRAPHMEMORY_TEMPORAL_LANE=1   require every selected provider endpoint
//	GRAPHMEMORY_PROVIDERS         comma-separated provider names; default all
//	GRAPHMEMORY_TEST_ADDR         FalkorDB address (host:port)
//	GRAPHMEMORY_MEMGRAPH_URI      Memgraph Bolt URI
//	GRAPHMEMORY_NEO4J_URI         Neo4j Bolt URI
//	GRAPHMEMORY_LANE_REPORT_DIR   directory for the per-run report file
package temporallane

import (
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/bolt"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

const (
	envLaneGate   = "GRAPHMEMORY_TEMPORAL_LANE"
	envProviders  = "GRAPHMEMORY_PROVIDERS"
	envReportDir  = "GRAPHMEMORY_LANE_REPORT_DIR"
	storageMetric = "cosine"
)

// The provider names the lane knows, in the roster order the report and the
// run accounting use.
const (
	providerFalkorDB = "falkordb"
	providerMemgraph = "memgraph"
	providerNeo4j    = "neo4j"
)

// vectorDimension is the width every stored and query vector carries in this
// lane. It is small on purpose: the deterministic embedder only has to be
// reproducible, and a narrow vector keeps the provider work trivial.
const vectorDimension = 4

// Provider timeouts bound every network step the lane takes. They are
// generous relative to the tiny corpus so a slow first index build does not
// fail a run that would otherwise pass.
const (
	connectTimeout = 10 * time.Second
	readTimeout    = 30 * time.Second
	writeTimeout   = 30 * time.Second
	queryTimeout   = 60 * time.Second
)

// providerTarget names one provider and the environment variable carrying
// its endpoint.
type providerTarget struct {
	name        string
	endpointVar string
}

var providerRoster = []providerTarget{
	{name: providerFalkorDB, endpointVar: "GRAPHMEMORY_TEST_ADDR"},
	{name: providerMemgraph, endpointVar: "GRAPHMEMORY_MEMGRAPH_URI"},
	{name: providerNeo4j, endpointVar: "GRAPHMEMORY_NEO4J_URI"},
}

// laneGateRequired reports whether this run must exercise every selected
// provider instead of skipping the ones without an endpoint.
func laneGateRequired() bool { return os.Getenv(envLaneGate) == "1" }

// selectedProviders returns the providers this run may touch, kept in roster
// order. An unknown name is a configuration error: a run covering fewer
// providers than asked would read exactly like a pass.
func selectedProviders() ([]providerTarget, error) {
	selection := strings.TrimSpace(os.Getenv(envProviders))
	if selection == "" {
		return providerRoster, nil
	}
	var out []providerTarget
	for name := range strings.SplitSeq(selection, ",") {
		name = strings.TrimSpace(name)
		if name == "" {
			continue
		}
		target, found := providerByName(name)
		if !found {
			return nil, fmt.Errorf(
				"GRAPHMEMORY_PROVIDERS names %q, which is not a lane provider: use exactly %s",
				name, providerList())
		}
		out = append(out, target)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf(
			"GRAPHMEMORY_PROVIDERS is set but lists no provider: use exactly %s", providerList())
	}
	return out, nil
}

// providerByName resolves one roster entry.
func providerByName(name string) (providerTarget, bool) {
	for _, target := range providerRoster {
		if target.name == name {
			return target, true
		}
	}
	return providerTarget{}, false
}

// providerList renders the roster for error messages.
func providerList() string {
	names := make([]string, len(providerRoster))
	for i, target := range providerRoster {
		names[i] = target.name
	}
	return strings.Join(names, ", ")
}

// openStorage builds the engine's storage boundary for one provider. The
// returned value owns its transport, so the caller closes it exactly once.
func openStorage(name, endpoint string) (graphmemory.Storage, error) {
	switch name {
	case providerFalkorDB:
		return openFalkorStorage(endpoint)
	case providerMemgraph, providerNeo4j:
		return openBoltStorage(name, endpoint)
	default:
		return nil, fmt.Errorf("provider %q has no storage constructor in this lane", name)
	}
}

// openFalkorStorage constructs the FalkorDB root and wraps it as the
// engine's storage boundary.
func openFalkorStorage(endpoint string) (graphmemory.Storage, error) {
	root, err := driver.New(driver.Config{
		Addr:            endpoint,
		VectorDimension: vectorDimension,
		Metric:          storageMetric,
		ConnectTimeout:  connectTimeout,
		ReadTimeout:     readTimeout,
		WriteTimeout:    writeTimeout,
		QueryTimeout:    queryTimeout,
	})
	if err != nil {
		return nil, fmt.Errorf("the FalkorDB driver rejected the endpoint %q: %w", endpoint, err)
	}
	storage, err := graphmemory.NewFalkorStorage(root)
	if err != nil {
		_ = root.Close()
		return nil, fmt.Errorf("wrapping the FalkorDB driver as engine storage failed: %w", err)
	}
	return storage, nil
}

// openBoltStorage constructs one Bolt provider's transport, scope searchers
// and provider-specific pipeline constructor, then wraps them as the
// engine's storage boundary.
func openBoltStorage(name, endpoint string) (graphmemory.Storage, error) {
	cfg := bolt.Config{
		URI:             endpoint,
		VectorDimension: vectorDimension,
		Metric:          storageMetric,
		ConnectTimeout:  connectTimeout,
		QueryTimeout:    queryTimeout,
	}
	var (
		root      *bolt.Root
		searchers search.ScopeSearchers
		err       error
	)
	if name == providerMemgraph {
		root, err = bolt.NewMemgraph(cfg)
	} else {
		root, err = bolt.NewNeo4j(cfg)
	}
	if err != nil {
		return nil, fmt.Errorf("the %s transport rejected the endpoint %q: %w", name, endpoint, err)
	}
	if name == providerMemgraph {
		searchers, err = bolt.NewMemgraphScopeSearchers(root)
	} else {
		searchers, err = bolt.NewNeo4jScopeSearchers(root)
	}
	if err != nil {
		_ = root.Close()
		return nil, fmt.Errorf("the %s scope searchers rejected the transport root: %w", name, err)
	}
	parts := graphmemory.BoltStorageParts{
		Root:      root,
		Store:     bolt.NewStore(root),
		Searchers: searchers,
	}
	if name == providerMemgraph {
		parts.MemgraphQueries = bolt.NewMemgraphPipelineQueries
	} else {
		parts.Neo4jQueries = bolt.NewNeo4jPipelineQueries
	}
	storage, err := graphmemory.NewBoltStorage(parts)
	if err != nil {
		_ = root.Close()
		return nil, fmt.Errorf("wrapping the %s transport as engine storage failed: %w", name, err)
	}
	return storage, nil
}

// reportDir returns the directory the per-run report is written to.
func reportDir(fallback string) string {
	if dir := strings.TrimSpace(os.Getenv(envReportDir)); dir != "" {
		return dir
	}
	return fallback
}
