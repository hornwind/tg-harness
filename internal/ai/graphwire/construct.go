package graphwire

import (
	"fmt"
	"net/url"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/bolt"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const opBuild = "graphwire-build"

// storageMetricCosine is the only metric the graphmemory config surface
// accepts. The configured metric string is validated as empty or "cosine"
// and is never forwarded to storage; every provider leg pins this value.
const storageMetricCosine = "cosine"

// The group-routing schemes, versioned for the durable binding identity:
// FalkorDB routes groups to per-group graph keys, while the Bolt providers
// partition one logical database by the group_id property value.
const (
	routingSchemeFalkorGraphKeys = "falkordb-graph-keys.v1"
	routingSchemeBoltPartitions  = "bolt-group-partitions.v1"
)

// falkorGraphNamespace is the namespace marker of the FalkorDB target
// identity: groups live as per-group graph keys on one server, so there is
// no database name to record.
const falkorGraphNamespace = "graph-keys"

// StorageTarget identifies the configured storage destination of this
// service instance for the durable journal binding: the provider, a
// credential-free endpoint form, the resolved database or graph namespace,
// and the group-routing scheme. It carries no secrets and no timeouts.
type StorageTarget struct {
	Provider string
	Endpoint string
	Database string
	Routing  string
}

// timeoutSet carries the graphmemory duration strings parsed once per
// construction. Read and write timeouts bound the FalkorDB socket only;
// the Bolt providers bound dialing and statements through the connect and
// query timeouts plus caller contexts.
type timeoutSet struct {
	connect time.Duration
	read    time.Duration
	write   time.Duration
	query   time.Duration
}

// storageSettings is the resolved, provider-agnostic construction input.
type storageSettings struct {
	config   *config.GraphMemoryConfig
	timeouts timeoutSet
	logger   *logging.Logger
}

// storageFactory builds one provider's storage boundary value and target
// identity. The table entries are vars so construction tests can substitute
// counting or failing fakes; production installs the real constructors.
type storageFactory func(storageSettings) (graphmemory.Storage, StorageTarget, error)

// storageFactories is the provider selection table. There is no default
// entry and no fallback entry: an unknown provider fails explicitly in
// buildStorage and never selects another provider.
var storageFactories = map[string]storageFactory{
	config.GraphMemoryBackendFalkorDB: newFalkorStorage,
	config.GraphMemoryBackendMemgraph: newMemgraphStorage,
	config.GraphMemoryBackendNeo4j:    newNeo4jStorage,
}

// Test seams: the construction tests wrap newGraphMemory to force a
// failure of the final assembly step after the storage backend exists, wrap
// closeStorage to count backend closes, and wrap newFalkorRoot to capture
// the driver config the FalkorDB leg builds. Production paths call the
// vars, which default to the real functions.
var (
	newGraphMemory = graphmemory.New
	newFalkorRoot  = driver.New
	closeStorage   = func(s graphmemory.Storage) error { return s.Close() }
)

// ConstructParams are the borrowed dependencies plus loaded config.
type ConstructParams struct {
	Config    *config.Config            // GraphMemory + Embedders + Models sections used
	Registry  *core.BackendRegistry     // actual runtime registry (read-only)
	Pool      *agentpool.AgentPool      // existing pool (borrowed, never stopped)
	Embedders *embedders.Registry       // explicitly initialized registry
	Reranker  crossencoder.CrossEncoder // resolved reranker client (borrowed, never closed); nil disables cross-encoder reranking
	Logger    *logging.Logger           // passed through to graphmemory.Config.Logger; nil resolves to logging.GetLogger() inside graphmemory.New
}

// BuildGraphMemory assembles a fully-injected GraphMemory over the storage
// provider the configuration selects. It rejects disabled config and any
// invalid/missing runtime dependency, constructs exactly one lazy storage
// backend, closes that backend if later construction fails, and returns the
// GraphMemory together with the target identity a durable journal binding
// records. The GraphMemory owns the backend: the CALLER must call Close.
// Injected backends, embedders, the pool, and their transports are
// borrowed and are never stopped or closed here. No network request occurs
// during successful construction.
func BuildGraphMemory(p ConstructParams) (*graphmemory.GraphMemory, StorageTarget, error) {
	// Step 1: fail fast on absent inputs and a disabled section. The
	// disabled rejection fires before any provider is consulted, so a
	// disabled section constructs nothing for every backend selection.
	if p.Config == nil {
		return nil, StorageTarget{}, grapherr.NewValidationError(opBuild, "Config is nil: pass the loaded configuration so the graphmemory section can be resolved")
	}
	if p.Registry == nil {
		return nil, StorageTarget{}, grapherr.NewValidationError(opBuild, "Registry is nil: pass the backend registry so the graphmemory tier names can resolve their backends at runtime")
	}
	if p.Pool == nil {
		return nil, StorageTarget{}, grapherr.NewValidationError(opBuild, "Pool is nil: pass the shared AgentPool so every graphmemory model attempt runs as a single-shot pool task")
	}
	if p.Embedders == nil {
		return nil, StorageTarget{}, grapherr.NewValidationError(opBuild, "Embedders is nil: pass the initialized embedder registry so graph_memory.embedder_name can resolve")
	}
	g := p.Config.GetGraphMemoryConfig()
	if !g.Enabled {
		return nil, StorageTarget{}, grapherr.NewValidationError(opBuild, "explicit construction requires graph_memory.enabled: true; enable the section in config or do not call this helper")
	}

	// The entity-type list is validated before anything is constructed so a
	// malformed section fails here, before the storage backend and the model
	// adapters exist and need closing.
	if err := ValidateEntityTypes(g.EntityTypes.Custom, g.EntityTypes.Excluded, g.EntityTypes.MaxNameBytes, g.EntityTypes.MaxDescriptionBytes); err != nil {
		return nil, StorageTarget{}, err // validator errors are already actionable Validation failures
	}

	// Step 2: re-resolve runtime dependencies. Config validation is
	// structural: a config-valid tier name whose backend construction was
	// skipped at fill time fails HERE, not at load.
	for _, tier := range []struct{ field, name string }{
		{"llm_backends.default", g.LLMBackends.Default},
		{"llm_backends.small", g.LLMBackends.Small},
	} {
		if _, err := p.Registry.GetBackend(tier.name); err != nil {
			return nil, StorageTarget{}, grapherr.NewValidationErrorWithCause(opBuild, fmt.Sprintf(
				"graph_memory.%s %q is not registered in the runtime backend registry (backend construction may have been skipped at fill time); registered backends: %v; register the backend or fix the graph_memory tier configuration",
				tier.field, tier.name, p.Registry.ListBackends()), err)
		}
	}
	registered, err := p.Embedders.Get(g.EmbedderName)
	if err != nil {
		return nil, StorageTarget{}, grapherr.NewValidationErrorWithCause(opBuild, fmt.Sprintf(
			"graph_memory.embedder_name %q is not registered in the runtime embedder registry; fix the reference or initialize the embedders registry with this entry",
			g.EmbedderName), err)
	}

	// Step 3: dimension gate before anything heavy is constructed. A nil
	// Logger skips the audit record; the Validation error is the outcome
	// either way.
	if registered.Entry.Dimensions != g.VectorDimension {
		if p.Logger != nil {
			p.Logger.
				WithString("component", "graphwire").
				WithString("embedder", g.EmbedderName).
				WithInt("embedder_dimensions", registered.Entry.Dimensions).
				WithInt("vector_dimension", g.VectorDimension).
				Error("graph memory construction rejected: embedder dimensions do not match graph_memory.vector_dimension")
		}
		return nil, StorageTarget{}, grapherr.NewValidationError(opBuild, fmt.Sprintf(
			"dimension mismatch: embedder %q serves %d-dimensional vectors but graph_memory.vector_dimension is %d; set vector_dimension to the embedder's dimensions",
			g.EmbedderName, registered.Entry.Dimensions, g.VectorDimension))
	}

	// Step 4: parse the timeouts again (belt and braces; config validation
	// guarantees parseability when enabled). Positivity is each provider
	// constructor's own check in the next step.
	var timeouts timeoutSet
	for _, slot := range []struct {
		field string
		value string
		dst   *time.Duration
	}{
		{"connect_timeout", g.ConnectTimeout, &timeouts.connect},
		{"read_timeout", g.ReadTimeout, &timeouts.read},
		{"write_timeout", g.WriteTimeout, &timeouts.write},
		{"query_timeout", g.QueryTimeout, &timeouts.query},
	} {
		d, err := time.ParseDuration(slot.value)
		if err != nil {
			return nil, StorageTarget{}, grapherr.NewValidationErrorWithCause(opBuild, fmt.Sprintf(
				"graph_memory.%s %q is not a valid duration; use a duration string like \"30s\" or \"1m\"",
				slot.field, slot.value), err)
		}
		*slot.dst = d
	}

	// Step 5: lazy, offline storage backend for the selected provider.
	// Every failure path below owns the backend and must close it before
	// returning.
	backend, target, err := buildStorage(storageSettings{config: g, timeouts: timeouts, logger: p.Logger})
	if err != nil {
		return nil, StorageTarget{}, err
	}

	// Step 6: LLM adapter over the registry and the shared pool.
	llmClient, err := NewLLMAdapter(LLMAdapterConfig{
		Registry: p.Registry,
		Pool:     p.Pool,
		Backends: map[llm.Tier]string{
			llm.TierDefault: g.LLMBackends.Default,
			llm.TierSmall:   g.LLMBackends.Small,
		},
		LanguageInstruction: g.LanguageInstruction,
		Logger:              p.Logger,
	})
	if err != nil {
		_ = closeStorage(backend) // the adapter error is the primary failure
		return nil, StorageTarget{}, err
	}

	// Step 7: pure construction; this variant cannot fail.
	embClient := NewEmbedderAdapter(registered, WithEmbedderLogger(p.Logger))

	// Step 8: final assembly with the resolved cross-encoder (nil when
	// reranking is disabled); the logger passes straight through and nil
	// resolves inside graphmemory.New. Configured entity types carry empty
	// attribute sets and their descriptions ride a separate map the
	// extraction prompt renders.
	customTypes := make(map[string][]models.FieldDescriptor, len(g.EntityTypes.Custom))
	customDescriptions := make(map[string]string, len(g.EntityTypes.Custom))
	for _, entry := range g.EntityTypes.Custom {
		customTypes[entry.Name] = nil
		customDescriptions[entry.Name] = entry.Description
	}
	// Production retains raw episode bodies unconditionally. No
	// configuration key enables it and the engine flag stays internal: a
	// summary rebuild after an episode removal reads stored bodies, so an
	// episode whose body was never stored cannot be rebuilt.
	//
	// Accepted consequences: every new episode persists its caller-supplied
	// text in the same store that already holds extracted entities and
	// facts, prior-context extraction prompts grow because they now include
	// stored bodies, and the database grows accordingly. Deleting an episode
	// removes its row.
	//
	// Legacy rows are not backfilled, and re-adding one does not restore its
	// content: a remaining set that still holds a blank body keeps its prior
	// summary and reports an incomplete refresh, and the set becomes
	// rebuildable only after its episodes are re-created. Reverting this
	// setting stops new raw writes but does not erase bodies already
	// stored, so a rollback leaves the stored episode text in place.
	gm, err := newGraphMemory(backend, llmClient, embClient, p.Reranker, graphmemory.Config{
		Logger:                       p.Logger,
		StoreRawEpisodeContent:       true,
		SingleEpisodeExtraction:      graphmemory.ExtractionMode(g.ResolvedSingleEpisodeExtraction()),
		ExcludedEntityTypes:          g.EntityTypes.Excluded,
		CustomEntityTypes:            customTypes,
		CustomEntityTypeDescriptions: customDescriptions,
	})
	if err != nil {
		_ = closeStorage(backend)
		return nil, StorageTarget{}, err
	}

	// The selected provider, its credential-free endpoint, the resolved
	// database or graph namespace, and the routing scheme are recorded once
	// per construction: they identify the destination a durable journal
	// binding pins. Nothing is written here.
	if p.Logger != nil {
		p.Logger.
			WithString("component", "graphwire").
			WithString("provider", target.Provider).
			WithString("endpoint", target.Endpoint).
			WithString("database", target.Database).
			WithString("routing", target.Routing).
			WithString("stage", "constructed (lazy; readiness deferred to first use)").
			Info("graphmemory storage selected")
	}
	return gm, target, nil
}

// buildStorage resolves the configured provider and constructs exactly one
// storage backend. An unknown provider fails explicitly; a failing
// constructor's error is wrapped with the provider name and no other
// provider is ever constructed as a substitute.
func buildStorage(s storageSettings) (graphmemory.Storage, StorageTarget, error) {
	provider := s.config.ResolvedDatabaseBackend()
	factory, ok := storageFactories[provider]
	if !ok {
		return nil, StorageTarget{}, grapherr.NewValidationError(opBuild, fmt.Sprintf(
			"graph_memory.database_backend %q is not a supported provider; use exactly \"falkordb\", \"memgraph\", or \"neo4j\", or leave it unset for \"falkordb\"",
			provider))
	}
	backend, target, err := factory(s)
	if err != nil {
		return nil, StorageTarget{}, grapherr.NewValidationErrorWithCause(opBuild, fmt.Sprintf(
			"constructing the %s storage backend failed; no other provider was tried. Check the graphmemory connection settings for this provider",
			provider), err)
	}
	return backend, target, nil
}

// newFalkorStorage constructs the FalkorDB root and wraps it as the storage
// boundary. The driver config mapping is pinned: an unchanged legacy
// configuration produces the identical literal this path has always built.
func newFalkorStorage(s storageSettings) (graphmemory.Storage, StorageTarget, error) {
	root, err := newFalkorRoot(driver.Config{
		Addr:            s.config.Addr,
		Username:        s.config.Username,
		Password:        s.config.Password,
		VectorDimension: s.config.VectorDimension,
		Metric:          storageMetricCosine,
		ConnectTimeout:  s.timeouts.connect,
		ReadTimeout:     s.timeouts.read,
		WriteTimeout:    s.timeouts.write,
		QueryTimeout:    s.timeouts.query,
	})
	if err != nil {
		return nil, StorageTarget{}, err // driver.New errors are already actionable Validation failures
	}
	backend, err := graphmemory.NewFalkorStorage(root)
	if err != nil {
		_ = root.Close()
		return nil, StorageTarget{}, err
	}
	return backend, StorageTarget{
		Provider: config.GraphMemoryBackendFalkorDB,
		Endpoint: s.config.Addr,
		Database: falkorGraphNamespace,
		Routing:  routingSchemeFalkorGraphKeys,
	}, nil
}

// newMemgraphStorage builds the Memgraph storage backend.
func newMemgraphStorage(s storageSettings) (graphmemory.Storage, StorageTarget, error) {
	cfg := boltConfig(s)
	root, err := bolt.NewMemgraph(cfg)
	if err != nil {
		return nil, StorageTarget{}, err
	}
	searchers, err := bolt.NewMemgraphScopeSearchers(root)
	if err != nil {
		_ = root.Close()
		return nil, StorageTarget{}, err
	}
	return newBoltStorage(s, config.GraphMemoryBackendMemgraph, root, searchers)
}

// newNeo4jStorage builds the Neo4j storage backend. It is a separate
// provider selection, never a configuration of the Memgraph one.
func newNeo4jStorage(s storageSettings) (graphmemory.Storage, StorageTarget, error) {
	cfg := boltConfig(s)
	root, err := bolt.NewNeo4j(cfg)
	if err != nil {
		return nil, StorageTarget{}, err
	}
	searchers, err := bolt.NewNeo4jScopeSearchers(root)
	if err != nil {
		_ = root.Close()
		return nil, StorageTarget{}, err
	}
	return newBoltStorage(s, config.GraphMemoryBackendNeo4j, root, searchers)
}

// boltConfig maps the loaded section onto the Bolt transport configuration.
// Read and write timeouts are deliberately absent: they bound the FalkorDB
// socket only, while Bolt bounds dialing and statements through the connect
// and query timeouts plus caller contexts.
func boltConfig(s storageSettings) bolt.Config {
	return bolt.Config{
		URI:             s.config.Bolt.URI,
		Database:        s.config.Bolt.Database,
		Username:        s.config.Bolt.Username,
		Password:        s.config.Bolt.Password,
		VectorDimension: s.config.VectorDimension,
		Metric:          storageMetricCosine,
		ConnectTimeout:  s.timeouts.connect,
		QueryTimeout:    s.timeouts.query,
	}
}

// newBoltStorage assembles the boundary over the transport root and the
// provider's scope-searcher factory. The database name resolves inside the
// transport (empty means the provider's own default) and is read back for
// the target identity; it travels to sessions as a driver option, never
// into query text.
func newBoltStorage(
	s storageSettings,
	provider string,
	root *bolt.Root,
	searchers search.ScopeSearchers,
) (graphmemory.Storage, StorageTarget, error) {
	parts := graphmemory.BoltStorageParts{
		Root:      root,
		Store:     bolt.NewStore(root),
		Searchers: searchers,
	}
	if provider == config.GraphMemoryBackendMemgraph {
		parts.MemgraphQueries = bolt.NewMemgraphPipelineQueries
	} else {
		parts.Neo4jQueries = bolt.NewNeo4jPipelineQueries
	}
	backend, err := graphmemory.NewBoltStorage(parts)
	if err != nil {
		_ = root.Close()
		return nil, StorageTarget{}, err
	}
	return backend, StorageTarget{
		Provider: provider,
		Endpoint: sanitizedBoltTarget(s.config.Bolt.URI),
		Database: root.Database(),
		Routing:  routingSchemeBoltPartitions,
	}, nil
}

// sanitizedBoltTarget renders the credential-free form of a configured
// Bolt URI: scheme and host (with port) only. Userinfo and the query
// string never survive into logs, errors or the target identity.
func sanitizedBoltTarget(uri string) string {
	parsed, err := url.Parse(uri)
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return ""
	}
	return fmt.Sprintf("%s://%s", parsed.Scheme, parsed.Host)
}
