package tgrouter

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/ai/graphwire"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/ai/rerankers"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// graphMemoryHandle is the router-facing slice of the memory service: it
// can be started (local journal scan plus scheduler start), closed
// (ordered owned-resource shutdown), and handed to the graph-tool
// registration helper. *memory.Service satisfies it; tests substitute a
// recording fake.
type graphMemoryHandle interface {
	Start(ctx context.Context) error
	Close() error
}

// graphMemoryDeps are the overridable wiring steps, gate included so tests
// can drive both gate values without touching the config singleton. All
// concrete construction (embedders, GraphMemory, service) lives inside the
// production closures, so the unit-testable part is the sequence between
// the steps and no test needs a real engine, backend, or LLM.
type graphMemoryDeps struct {
	enabled            func() bool
	buildService       func(ctx context.Context, repo *bboltstor.Repository) (graphMemoryHandle, error)
	start              func(ctx context.Context, h graphMemoryHandle) error
	register           func(executor *tools.ToolExecutor, h graphMemoryHandle) error
	publishUserContext func()
}

// The concrete service satisfies the handle; the service and one shaper
// value satisfy the registration helper's seams.
var (
	_ graphMemoryHandle              = (*memory.Service)(nil)
	_ graphtools.ToolLifecycle       = (*memory.Service)(nil)
	_ graphtools.EdgeDeleter         = (*memory.Service)(nil)
	_ graphtools.NodeDeleter         = (*memory.Service)(nil)
	_ graphtools.TripletAdder        = (*memory.Service)(nil)
	_ graphtools.EpisodeEntityReader = (*memory.Service)(nil)
	_ memory.EpisodeSubmitter        = (*memory.Service)(nil)
	_ graphtools.NodeSearcher        = (*memory.SearchShaper)(nil)
	_ graphtools.FactSearcher        = (*memory.SearchShaper)(nil)
	_ graphtools.EpisodeLister       = (*memory.SearchShaper)(nil)
)

// wireGraphMemory constructs and registers the graph-memory service when
// graph_memory.enabled is true. The message handler must already exist: the
// service is constructed after the handler has built its tool executor and
// initialized its current tools, and the graph tools are registered
// into the executor's live registry before any consumer (cron, consumers,
// tool-catalog snapshots) can read that registry. When the feature is
// disabled, nothing is constructed, scanned, registered, or written: a nil
// handle and a nil error are returned and existing journal data is left
// untouched. On failure, everything this function constructed is closed
// before the error is returned; the startup policy for that error belongs
// to the caller.
func (o *routerOptions) wireGraphMemory(ctx context.Context, executor *tools.ToolExecutor, repo *bboltstor.Repository) (graphMemoryHandle, error) {
	if handler := msghandler.GetMessageHandler(); handler != nil {
		handler.SetUserContextReader(nil)
	}
	return wireGraphMemoryWith(ctx, executor, repo, graphMemoryProductionDeps(
		config.GetConfig(), core.GetBackendRegistry(), agentpool.GetManager().Pool()))
}

// wireGraphMemoryWith runs the wiring sequence against injectable steps:
// gate, build the service, start it, register the tools. Any failure after
// a successful build closes the handle and withdraws whatever graph-tool
// registrations landed, so no owned resource or dead tool crosses the
// function boundary in an error state. The duplicate-owner rejection from
// service construction is returned unchanged.
func wireGraphMemoryWith(ctx context.Context, executor *tools.ToolExecutor, repo *bboltstor.Repository, deps graphMemoryDeps) (graphMemoryHandle, error) {
	// The gate must fire before BuildGraphMemory is ever called: the
	// constructor rejects a disabled section, so a future refactor removing
	// this check fails loudly instead of silently constructing.
	if !deps.enabled() {
		logging.GetLogger().
			WithString("component", "graphmemory").
			Info("graph memory disabled: no service, tools, embedders, or journal scan started; existing journal data preserved untouched")
		return nil, nil //nolint:nilnil // a nil handle with a nil error is the disabled path's contract
	}
	if executor == nil {
		return nil, errors.New("graph memory is enabled but the message handler has no tool executor; the graph tools cannot be registered, fix the tool executor initialization or disable graph_memory.enabled")
	}
	h, err := deps.buildService(ctx, repo)
	if err != nil {
		return nil, err
	}
	if err := deps.start(ctx, h); err != nil {
		_ = h.Close()
		return nil, fmt.Errorf("failed to start graph memory service: %w", err)
	}
	if err := deps.register(executor, h); err != nil {
		// The registration helper registers eagerly one tool at a time and
		// does not roll back, so a failure can leave some graph tools live
		// in the executor over a service this branch is about to close:
		// withdraw the graph tool names first (absent ones are the
		// never-registered case), then close the handle.
		unregisterGraphTools(executor)
		_ = h.Close()
		return nil, fmt.Errorf("failed to register graph memory tools: %w", err)
	}
	if deps.publishUserContext != nil {
		deps.publishUserContext()
	}
	logging.GetLogger().
		WithString("component", "graphmemory").
		Info("graph memory service started and graph tools registered")
	return h, nil
}

// unregisterGraphTools withdraws the graph-tool registrations after a
// failed wiring, so a degraded startup never leaves dead graph tools in the
// executor's live registry (the registration helper registers eagerly and
// does not roll back). Absent names are the expected partial-registration
// case and are ignored; any other removal failure is logged and the loop
// continues, because one stuck name must not abort the remaining undo.
// Unrelated tools are never named here.
func unregisterGraphTools(executor *tools.ToolExecutor) {
	log := logging.GetLogger().WithString("component", "graphmemory")
	for _, name := range graphtools.ToolNames() {
		if err := executor.RemoveTool(name); err != nil && !errors.Is(err, tools.ErrToolNotFound) {
			log.WithString("tool", name).WithError(err).
				Warn("failed to withdraw graph tool after startup failure")
		}
	}
}

// closeGraphMemory closes the router-owned graph-memory service, if one was
// constructed. The service Close stops new admissions, drains active tool
// callers and engine workers within the configured grace, and closes the
// owned GraphMemory itself; borrowed resources (backend registry, embedders,
// agent pool, the bbolt repository) stay open. Run registers this as a
// defer after the repository-open defer, so deferred calls run in reverse
// order and the service always closes strictly before the bbolt repository
// — never bbolt while a service goroutine may still write it. Nil-safe and
// idempotent: the first call nils the field, later calls return.
func (o *routerOptions) closeGraphMemory() {
	if o.graphMemory == nil {
		return
	}
	if handler := msghandler.GetMessageHandler(); handler != nil {
		handler.SetUserContextReader(nil)
	}
	h := o.graphMemory
	o.graphMemory = nil
	if err := h.Close(); err != nil {
		logging.GetLogger().
			WithString("component", "graphmemory").
			WithError(err).
			Warn("graph memory service close returned error")
	}
}

// graphMemoryStartupDecision applies the startup policy for a graph
// memory wiring failure: log the mandated Error line and continue without
// graph memory (nil), never propagate. Owned graph resources were already
// closed inside the wiring and unrelated tools remain registered in the
// executor, so aborting Run would tear down a working bot over an
// optional feature (the cron degradation precedent). Run aborts only on a
// non-nil return, which this policy never produces.
func graphMemoryStartupDecision(err error) error {
	if err == nil {
		return nil
	}
	logging.GetLogger().
		WithString("component", "graphmemory").
		WithString("stage", "startup").
		WithError(err).
		Error("Graph memory startup failed - continuing without graph memory tools")
	return nil
}

// graphMemoryProductionDeps adapts the real construction steps into the
// injectable shape. Every borrowed dependency (config, backend registry,
// agent pool) is referenced, never closed. The embedder registry has no
// other production initializer, so it is built here on the enabled path
// only; the disabled path never constructs it.
func graphMemoryProductionDeps(cfg *config.Config, registry *core.BackendRegistry, pool *agentpool.AgentPool) graphMemoryDeps {
	componentLog := logging.GetLogger().WithString("component", "graphmemory")
	// buildService stores the service and the shaper it built so the
	// register step, which runs strictly after a successful build, can bind
	// them into the registration helper without re-deriving them from the
	// handle interface.
	var (
		svc         *memory.Service
		shaper      *memory.SearchShaper
		userContext *memory.UserContextReader
	)
	return graphMemoryDeps{
		enabled: func() bool { return cfg.GetGraphMemoryConfig().Enabled },
		buildService: func(ctx context.Context, repo *bboltstor.Repository) (graphMemoryHandle, error) {
			g := cfg.GetGraphMemoryConfig()
			timing, err := parseJournalTiming(g.Journal)
			if err != nil {
				return nil, err
			}
			// Step 1: the embedder registry is the first constructed
			// resource; its error returns with nothing to close.
			embedderRegistry, err := embedders.InitFromConfig(cfg.Embedders)
			if err != nil {
				return nil, err
			}
			// Step 1b: the reranker registry mirrors the embedder one.
			// The resolved client (nil when disabled) is injected through
			// graphwire params; an unknown reference fails construction.
			rerankerRegistry, err := rerankers.InitFromConfig(cfg.Rerankers)
			if err != nil {
				return nil, err
			}
			reranker, err := resolveReranker(g, rerankerRegistry, componentLog)
			if err != nil {
				return nil, err
			}
			// Step 2: graphwire closes the storage backend it constructed
			// on internal failure, so a BuildGraphMemory error never leaks
			// one here. The target identity is consumed by the durable
			// journal binding.
			gm, target, err := graphwire.BuildGraphMemory(graphwire.ConstructParams{
				Config:    cfg,
				Registry:  registry,
				Pool:      pool,
				Embedders: embedderRegistry,
				Reranker:  reranker,
				Logger:    componentLog,
			})
			if err != nil {
				return nil, err
			}
			if g.UserContext.Enabled {
				userContext, err = memory.NewUserContextReader(gm, g.UserContext, g.Search.FactsMinCosineScore)
				if err != nil {
					_ = gm.Close()
					return nil, fmt.Errorf("failed to construct graph user context reader: %w", err)
				}
			}
			enginePort := memory.NewEngineAdapter(gm)
			// Step 3: the service may reject a duplicate repository owner
			// before creating anything else; the engine is then the only
			// constructed owned resource and must close before the
			// rejection passes through unchanged.
			svc, err = memory.NewService(
				enginePort,
				repo,
				bboltstor.JournalAdmissionLimits{
					PerChatLimit:  g.Journal.PerChatLimit,
					GlobalLimit:   g.Journal.GlobalLimit,
					MaxEntryBytes: g.Journal.MaxEntryBytes,
				},
				memory.SchedulerConfig{
					WorkerConcurrency: g.Journal.WorkerConcurrency,
					RetryBase:         timing.retryBase,
					RetryCap:          timing.retryCap,
					MaxAttempts:       g.Journal.MaxAttempts,
					JobTimeout:        timing.jobTimeout,
				},
				memory.ServiceOptions{
					Repo:           repo,
					EngineCloser:   gm,
					DrainGrace:     timing.drainGrace,
					JournalMetrics: cfg.Metrics.Enabled,
					// The journal namespace is durably bound to the
					// destination graphwire actually constructed; the
					// identity is copied field by field so this package
					// never imports the composition root.
					Target: memory.TargetIdentity{
						Provider: target.Provider,
						Endpoint: target.Endpoint,
						Database: target.Database,
						Routing:  target.Routing,
					},
				},
			)
			if err != nil {
				_ = gm.Close()
				return nil, err
			}
			// One shaper value binds as all three read seams; the budget
			// and caps come straight from the validated config section.
			// The derived enablement carrier is set here only, and only
			// when a reranker actually resolved - config decoding can
			// never set it. Measurement rides the search call: the
			// observer is built here, where the constructed backend's
			// provider name is known.
			searchCfg := g.Search
			searchCfg.RerankerEnabled = reranker != nil
			shaper = memory.NewSearchShaper(enginePort, searchCfg, nil, memory.NewScoreLogObserver(target.Provider))
			componentLog.WithString("stage", "service-built").Info("graph memory service constructed")
			return svc, nil
		},
		start: func(ctx context.Context, h graphMemoryHandle) error {
			// Start runs the bounded journal scan and launches the
			// scheduler; no engine or LLM call runs on this path.
			return h.Start(ctx)
		},
		register: func(executor *tools.ToolExecutor, _ graphMemoryHandle) error {
			g := cfg.GetGraphMemoryConfig()
			return graphtools.RegisterTools(
				func(tool graphtools.Tool) error { return executor.RegisterTool(tool) },
				graphtools.Deps{
					// The service Submit is the admission contract: an
					// in-flight add_memory joins the close drain set and
					// a locally blocked chat is refused before the
					// journal admission transaction.
					Submitter:           svc,
					Lifecycle:           svc,
					NodeSearcher:        shaper,
					FactSearcher:        shaper,
					EpisodeLister:       shaper,
					EpisodeEntityReader: svc,
					EdgeDeleter:         svc,
					NodeDeleter:         svc,
					EpisodeDeleter:      svc,
					TripletAdder:        svc,
					Limits:              g.Tools,
					EpisodeLimits: graphtools.EpisodeLimits{
						Default: g.Search.EpisodesDefaultLimit,
						Max:     g.Search.EpisodesMaxLimit,
					},
					ResultCaps: graphtools.ResultCaps{
						NodeCap:           g.Search.NodeCap,
						FactsCap:          g.Search.FactsCap,
						ResultBudgetBytes: g.Search.ResultBudgetBytes,
					},
				},
			)
		},
		publishUserContext: func() {
			if handler := msghandler.GetMessageHandler(); handler != nil {
				// Assign an untyped nil when disabled; a typed nil reader
				// stored in an interface would still appear available.
				if userContext == nil {
					handler.SetUserContextReader(nil)
				} else {
					handler.SetUserContextReader(userContext)
				}
			}
		},
	}
}

// resolveReranker resolves the optional cross-encoder reference against
// the initialized reranker registry. An empty name returns a nil client
// (today's disabled behavior) and warns when a reranker floor is
// configured without a reranker to apply it. A nonempty name must
// resolve; the failure is a startup construction error. Enablement is
// recorded once with identity fields only - never content.
func resolveReranker(g *config.GraphMemoryConfig, registry *rerankers.Registry, log *logging.Logger) (crossencoder.CrossEncoder, error) {
	if g.RerankerName == "" {
		if g.Search.RerankerMinScore != nil {
			log.WithFloat64("reranker_min_score", *g.Search.RerankerMinScore).
				Warn("graph_memory.search.reranker_min_score is set but graph_memory.reranker_name is empty; the floor is ignored")
		}
		return nil, nil //nolint:nilnil // a nil client with a nil error is the disabled reranker's contract
	}
	registered, err := registry.Get(g.RerankerName)
	if err != nil {
		return nil, fmt.Errorf("graph memory reranker resolution failed: %w", err)
	}
	log.WithString("reranker", g.RerankerName).
		WithString("protocol", cmp.Or(registered.Entry.Protocol, config.RerankerProtocolTEI)).
		Info("graph memory cross-encoder reranker enabled")
	return registered.Client, nil
}

// journalTiming carries the journal duration settings parsed from their
// config string form; the field names keep their config roles.
type journalTiming struct {
	retryBase  time.Duration
	retryCap   time.Duration
	jobTimeout time.Duration
	drainGrace time.Duration
}

// parseJournalTiming parses the four journal duration strings. A validated
// enabled config always parses; the error is the guard for configurations
// reaching the wiring without that validation.
func parseJournalTiming(j config.GraphMemoryJournalConfig) (journalTiming, error) {
	var t journalTiming
	for _, d := range []struct {
		field string
		value string
		out   *time.Duration
	}{
		{"journal.retry_base", j.RetryBase, &t.retryBase},
		{"journal.retry_cap", j.RetryCap, &t.retryCap},
		{"journal.job_timeout", j.JobTimeout, &t.jobTimeout},
		{"journal.drain_grace", j.DrainGrace, &t.drainGrace},
	} {
		parsed, err := time.ParseDuration(d.value)
		if err != nil {
			return journalTiming{}, fmt.Errorf(
				"graph_memory.%s %q is not a valid duration; fix the journal configuration or disable graph_memory.enabled",
				d.field, d.value)
		}
		*d.out = parsed
	}
	return t, nil
}
