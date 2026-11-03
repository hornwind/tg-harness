package graphwire

import (
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const opBuild = "graphwire-build"

// driverMetricCosine is the only metric the v1 config surface and the
// driver's vector index DDL allow.
const driverMetricCosine = "cosine"

// Test seams: the construction tests wrap newGraphMemory to force a
// failure of the final assembly step after the root exists, and wrap
// closeRoot to count root closes. Production paths call the vars, which
// default to the real functions.
var (
	newGraphMemory = graphmemory.New
	closeRoot      = (*driver.Root).Close
)

// ConstructParams are the borrowed dependencies plus loaded config.
type ConstructParams struct {
	Config    *config.Config        // GraphMemory + Embedders + Models sections used
	Registry  *core.BackendRegistry // actual runtime registry (read-only)
	Pool      *agentpool.AgentPool  // existing pool (borrowed, never stopped)
	Embedders *embedders.Registry   // explicitly initialized registry
	Logger    *logging.Logger       // passed through to graphmemory.Config.Logger; nil resolves to logging.GetLogger() inside graphmemory.New
}

// BuildGraphMemory assembles a fully-injected GraphMemory. It rejects
// disabled config and any invalid/missing runtime dependency, creates
// only a lazy driver root and the GraphMemory, closes the root if later
// construction fails, and returns a GraphMemory that owns the root: the
// CALLER must call Close. Injected backends, embedders, the pool, and
// their transports are borrowed and are never stopped or closed here.
// No network request occurs during successful construction.
func BuildGraphMemory(p ConstructParams) (*graphmemory.GraphMemory, error) {
	// Step 1: fail fast on absent inputs and a disabled section.
	if p.Config == nil {
		return nil, grapherr.NewValidationError(opBuild, "Config is nil: pass the loaded configuration so the graphmemory section can be resolved")
	}
	if p.Registry == nil {
		return nil, grapherr.NewValidationError(opBuild, "Registry is nil: pass the backend registry so the graphmemory tier names can resolve their backends at runtime")
	}
	if p.Pool == nil {
		return nil, grapherr.NewValidationError(opBuild, "Pool is nil: pass the shared AgentPool so every graphmemory model attempt runs as a single-shot pool task")
	}
	if p.Embedders == nil {
		return nil, grapherr.NewValidationError(opBuild, "Embedders is nil: pass the initialized embedder registry so graphmemory.embedder_name can resolve")
	}
	g := p.Config.GetGraphMemoryConfig()
	if !g.Enabled {
		return nil, grapherr.NewValidationError(opBuild, "explicit construction requires graphmemory.enabled: true; enable the section in config or do not call this helper")
	}

	// The entity-type list is validated before anything is constructed so a
	// malformed section fails here, before the driver root and the model
	// adapters exist and need closing.
	if err := ValidateEntityTypes(g.EntityTypes.Custom, g.EntityTypes.Excluded, g.EntityTypes.MaxNameBytes, g.EntityTypes.MaxDescriptionBytes); err != nil {
		return nil, err // validator errors are already actionable Validation failures
	}

	// Step 2: re-resolve runtime dependencies. Config validation is
	// structural: a config-valid tier name whose backend construction was
	// skipped at fill time fails HERE, not at load.
	for _, tier := range []struct{ field, name string }{
		{"backends.default", g.Backends.Default},
		{"backends.small", g.Backends.Small},
	} {
		if _, err := p.Registry.GetBackend(tier.name); err != nil {
			return nil, grapherr.NewValidationErrorWithCause(opBuild, fmt.Sprintf(
				"graphmemory.%s %q is not registered in the runtime backend registry (backend construction may have been skipped at fill time); registered backends: %v; register the backend or fix the graphmemory tier configuration",
				tier.field, tier.name, p.Registry.ListBackends()), err)
		}
	}
	registered, err := p.Embedders.Get(g.EmbedderName)
	if err != nil {
		return nil, grapherr.NewValidationErrorWithCause(opBuild, fmt.Sprintf(
			"graphmemory.embedder_name %q is not registered in the runtime embedder registry; fix the reference or initialize the embedders registry with this entry",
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
				Error("graphmemory construction rejected: embedder dimensions do not match graphmemory.vector_dimension")
		}
		return nil, grapherr.NewValidationError(opBuild, fmt.Sprintf(
			"dimension mismatch: embedder %q serves %d-dimensional vectors but graphmemory.vector_dimension is %d; set vector_dimension to the embedder's dimensions",
			g.EmbedderName, registered.Entry.Dimensions, g.VectorDimension))
	}

	// Step 4: parse the driver timeouts again (belt and braces; config
	// validation guarantees parseability when enabled). Positivity is the
	// driver's own construction check in the next step.
	var parsed [4]time.Duration
	for i, t := range []struct{ field, value string }{
		{"connect_timeout", g.ConnectTimeout},
		{"read_timeout", g.ReadTimeout},
		{"write_timeout", g.WriteTimeout},
		{"query_timeout", g.QueryTimeout},
	} {
		d, err := time.ParseDuration(t.value)
		if err != nil {
			return nil, grapherr.NewValidationErrorWithCause(opBuild, fmt.Sprintf(
				"graphmemory.%s %q is not a valid duration; use a duration string like \"30s\" or \"1m\"",
				t.field, t.value), err)
		}
		parsed[i] = d
	}

	// Step 5: lazy, offline driver root. Every failure path below owns the
	// root and must close it before returning.
	root, err := driver.New(driver.Config{
		Addr:            g.Addr,
		Username:        g.Username,
		Password:        g.Password,
		VectorDimension: g.VectorDimension,
		Metric:          driverMetricCosine,
		ConnectTimeout:  parsed[0],
		ReadTimeout:     parsed[1],
		WriteTimeout:    parsed[2],
		QueryTimeout:    parsed[3],
	})
	if err != nil {
		return nil, err // driver.New errors are already actionable Validation failures
	}

	// Step 6: LLM adapter over the registry and the shared pool.
	llmClient, err := NewLLMAdapter(LLMAdapterConfig{
		Registry: p.Registry,
		Pool:     p.Pool,
		Backends: map[llm.Tier]string{
			llm.TierDefault: g.Backends.Default,
			llm.TierSmall:   g.Backends.Small,
		},
		LanguageInstruction: g.LanguageInstruction,
		Logger:              p.Logger,
	})
	if err != nil {
		_ = closeRoot(root) // the adapter error is the primary failure
		return nil, err
	}

	// Step 7: pure construction; this variant cannot fail.
	embClient := NewEmbedderAdapter(registered, WithEmbedderLogger(p.Logger))

	// Step 8: final assembly with a nil cross-encoder (Decision 7); the
	// logger passes straight through and nil resolves inside graphmemory.New.
	// Configured entity types carry empty attribute sets and their
	// descriptions ride a separate map the extraction prompt renders.
	customTypes := make(map[string][]models.FieldDescriptor, len(g.EntityTypes.Custom))
	customDescriptions := make(map[string]string, len(g.EntityTypes.Custom))
	for _, entry := range g.EntityTypes.Custom {
		customTypes[entry.Name] = nil
		customDescriptions[entry.Name] = entry.Description
	}
	gm, err := newGraphMemory(root, llmClient, embClient, nil, graphmemory.Config{
		Logger:                       p.Logger,
		ExcludedEntityTypes:          g.EntityTypes.Excluded,
		CustomEntityTypes:            customTypes,
		CustomEntityTypeDescriptions: customDescriptions,
	})
	if err != nil {
		_ = closeRoot(root)
		return nil, err
	}
	return gm, nil
}
