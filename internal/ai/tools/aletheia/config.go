package aletheia

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

const (
	logComponent          = "aletheia"
	backendFailureLog     = "aletheia role backend validation failed"
	solverFailureLog      = "aletheia solver execution failed"
	stageBuildToolsets    = "build_toolsets"
	stageConstruct        = "construct_solver"
	stageSolve            = "solve"
	stageVerify           = "verify"
	categoryInvalidName   = "invalid_backend_name"
	categoryNotRegistered = "backend_not_registered"
	categoryMissingModel  = "missing_model_client"
	categoryInvalidCap    = "invalid_capacity"
)

// solverSettings is the immutable snapshot of tool settings used to build one
// solver per job.
type solverSettings struct {
	enabled           bool
	maxSteps          int
	validationRetries *int
	timeout           time.Duration
	generatorBackend  string
	verifierBackend   string
	reviserBackend    string
	instructions      string
	generatorPrompt   solver.RolePrompt
	verifierPrompt    solver.RolePrompt
	reviserPrompt     solver.RolePrompt
}

// Dependencies holds the construction inputs supplied by the tool executor.
// Config, Source, Registry, Pool, Compaction, and Sink are all required or
// validated by NewTool/newSolverFactory; Sink must be non-nil.
type Dependencies struct {
	Config     config.AletheiaConfig
	Source     ToolSource
	Registry   *core.BackendRegistry
	Pool       *agentpool.AgentPool
	Compaction config.CompactionConfig
	Sink       DeliverySink
}

// roleBackends holds the resolved generator backend and optional verifier and
// reviser overrides. A nil override inherits the generator base.
type roleBackends struct {
	generator        *core.Backend
	verifierOverride *core.Backend
	reviserOverride  *core.Backend
}

func (b roleBackends) verifier() *core.Backend {
	if b.verifierOverride != nil {
		return b.verifierOverride
	}
	return b.generator
}

func (b roleBackends) reviser() *core.Backend {
	if b.reviserOverride != nil {
		return b.reviserOverride
	}
	return b.generator
}

// solverFactory holds constructor-validated settings and dependencies. It is
// immutable after construction and builds a fresh solver for every job.
type solverFactory struct {
	settings   solverSettings
	backends   roleBackends
	registry   *core.BackendRegistry
	pool       *agentpool.AgentPool
	compaction config.CompactionConfig
	tools      ToolSource
}

// solverPlan is the testable mapping of settings and per-job toolsets onto
// solver options.
type solverPlan struct {
	maxSteps          int
	instructions      string
	generatorPrompt   solver.RolePrompt
	verifierPrompt    solver.RolePrompt
	reviserPrompt     solver.RolePrompt
	generatorTools    solver.Toolset
	verifierTools     solver.Toolset
	reviserTools      solver.Toolset
	verifierBackend   *core.Backend
	reviserBackend    *core.Backend
	validationRetries *int
}

// solverAPI is the Solve/Verify surface used by dispatch so mode selection can
// be tested without model calls.
type solverAPI interface {
	Solve(ctx context.Context, req solver.Request, opts ...graph.RunOption) (solver.Result, error)
	Verify(ctx context.Context, req solver.Request, opts ...graph.RunOption) (solver.Result, error)
}

// newSolverSettings snapshots cfg. Timeout is parsed once; optional retries
// keep absent (nil) distinct from an explicit zero.
func newSolverSettings(cfg config.AletheiaConfig) (solverSettings, error) {
	timeout, err := cfg.GetTimeout()
	if err != nil {
		return solverSettings{}, fmt.Errorf(
			"aletheia.timeout %q is invalid: %w; set a positive duration such as \"40m\"",
			cfg.Timeout, err,
		)
	}
	if timeout <= 0 {
		return solverSettings{}, fmt.Errorf(
			"aletheia.timeout must be positive, got %q; set a positive duration such as \"40m\"",
			cfg.Timeout,
		)
	}
	var retries *int
	if cfg.ValidationRetries != nil {
		retries = new(*cfg.ValidationRetries)
	}
	return solverSettings{
		enabled:           cfg.Enabled,
		maxSteps:          cfg.MaxSteps,
		validationRetries: retries,
		timeout:           timeout,
		generatorBackend:  cfg.GeneratorBackend,
		verifierBackend:   cfg.VerifierBackend,
		reviserBackend:    cfg.ReviserBackend,
		instructions:      cfg.Instructions,
		generatorPrompt: solver.RolePrompt{
			Base:         cfg.GeneratorPrompt.Base,
			Instructions: cfg.GeneratorPrompt.Instructions,
		},
		verifierPrompt: solver.RolePrompt{
			Base:         cfg.VerifierPrompt.Base,
			Instructions: cfg.VerifierPrompt.Instructions,
		},
		reviserPrompt: solver.RolePrompt{
			Base:         cfg.ReviserPrompt.Base,
			Instructions: cfg.ReviserPrompt.Instructions,
		},
	}, nil
}

// newSolverFactory validates constructor-time dependencies, resolves role
// backends, and checks static compaction capacity. It does not construct a
// solver or inspect the compaction archive directory.
func newSolverFactory(
	cfg config.AletheiaConfig,
	registry *core.BackendRegistry,
	pool *agentpool.AgentPool,
	compaction config.CompactionConfig,
	tools ToolSource,
) (*solverFactory, error) {
	switch {
	case registry == nil:
		return nil, errors.New("aletheia tool requires a backend registry; pass the shared backend registry in Dependencies.Registry")
	case pool == nil:
		return nil, errors.New("aletheia tool requires a shared agent pool; pass the shared agent pool in Dependencies.Pool")
	case tools == nil:
		return nil, errors.New("aletheia tool requires an explicit tool source; pass the live registry view in Dependencies.Source")
	}
	settings, err := newSolverSettings(cfg)
	if err != nil {
		return nil, err
	}
	backends, err := resolveRoleBackends(settings, registry, compaction)
	if err != nil {
		return nil, err
	}
	return &solverFactory{
		settings:   settings,
		backends:   backends,
		registry:   registry,
		pool:       pool,
		compaction: compaction,
		tools:      tools,
	}, nil
}

// NewTool constructs the aletheia tool with its per-instance job owner. It
// validates constructor-time settings and dependencies, failing startup on an
// actionable configuration error. A nil sink is rejected before any owner or
// job state is created.
func NewTool(deps Dependencies) (*Tool, error) {
	if deps.Sink == nil {
		return nil, errors.New(
			"aletheia tool requires a delivery sink; pass NewQueueSink(queuepool.GetQueuePool())",
		)
	}
	if _, err := newSolverSettings(deps.Config); err != nil {
		return nil, err
	}
	factory, err := newSolverFactory(
		deps.Config,
		deps.Registry,
		deps.Pool,
		deps.Compaction,
		deps.Source,
	)
	if err != nil {
		return nil, err
	}
	owner, err := newJobOwner(jobOwnerOptions{
		Timeout: factory.jobTimeout(),
		Run:     factory.run,
		Deliver: func(outcome jobOutcome, gate deliveryGate) {
			deliverOutcome(outcome, gate, deps.Sink)
		},
	})
	if err != nil {
		return nil, err
	}
	return newTool(owner), nil
}

// resolveRoleBackends resolves the generator literal name and optional
// verifier/reviser overrides, validates each effective backend, and checks
// capacity with the supplied compaction ratios and reserve.
func resolveRoleBackends(
	settings solverSettings,
	registry *core.BackendRegistry,
	compaction config.CompactionConfig,
) (roleBackends, error) {
	if strings.TrimSpace(settings.generatorBackend) == "" {
		logBackendValidationFailure("generator", settings.generatorBackend, categoryInvalidName)
		return roleBackends{}, fmt.Errorf(
			"aletheia.generator_backend must name a registered backend, got %q; set aletheia.generator_backend to a registered backend name such as \"default\"",
			settings.generatorBackend,
		)
	}
	generator, err := resolveRoleBackend("generator", "aletheia.generator_backend", settings.generatorBackend, registry, compaction)
	if err != nil {
		return roleBackends{}, err
	}

	var verifierOverride *core.Backend
	if strings.TrimSpace(settings.verifierBackend) != "" {
		verifierOverride, err = resolveRoleBackend("verifier", "aletheia.verifier_backend", settings.verifierBackend, registry, compaction)
		if err != nil {
			return roleBackends{}, err
		}
	}

	var reviserOverride *core.Backend
	if strings.TrimSpace(settings.reviserBackend) != "" {
		reviserOverride, err = resolveRoleBackend("reviser", "aletheia.reviser_backend", settings.reviserBackend, registry, compaction)
		if err != nil {
			return roleBackends{}, err
		}
	}

	return roleBackends{
		generator:        generator,
		verifierOverride: verifierOverride,
		reviserOverride:  reviserOverride,
	}, nil
}

// resolveRoleBackend resolves one literal backend name, validates the backend
// is usable, and checks its compaction capacity.
func resolveRoleBackend(
	role, configKey, name string,
	registry *core.BackendRegistry,
	compaction config.CompactionConfig,
) (*core.Backend, error) {
	backend, err := registry.GetBackend(name)
	if err != nil {
		logBackendValidationFailure(role, name, categoryNotRegistered)
		return nil, fmt.Errorf(
			"aletheia: %s backend %q is not registered: %w; set %s to a registered backend name from models",
			role, name, err, configKey,
		)
	}
	if err := validateRoleBackend(role, name, configKey, backend); err != nil {
		return nil, err
	}
	if err := validateRoleCapacity(role, configKey, backend, compaction); err != nil {
		return nil, err
	}
	return backend, nil
}

// validateRoleBackend rejects nil backends, blank registry names, and
// backends without a concrete model client.
func validateRoleBackend(role, configuredName, configKey string, backend *core.Backend) error {
	if backend == nil {
		logBackendValidationFailure(role, configuredName, categoryInvalidName)
		return fmt.Errorf(
			"aletheia: %s backend %q has no registered backend instance; set %s to a registered backend name from models",
			role, configuredName, configKey,
		)
	}
	resolvedName := backend.GetName()
	if strings.TrimSpace(resolvedName) == "" {
		logBackendValidationFailure(role, configuredName, categoryInvalidName)
		return fmt.Errorf(
			"aletheia: %s backend %q has a blank registry name; register the backend under a non-blank name in models and set %s to it",
			role, configuredName, configKey,
		)
	}
	if backend.GetLLM() == nil {
		logBackendValidationFailure(role, resolvedName, categoryMissingModel)
		return fmt.Errorf(
			"aletheia: %s backend %q has no model client; check the models entry for url, model, and api_key, then set %s to a usable backend",
			role, resolvedName, configKey,
		)
	}
	return nil
}

// validateRoleCapacity checks static compaction capacity for one role backend
// with the supplied compaction ratios and reserve.
func validateRoleCapacity(
	role, configKey string,
	backend *core.Backend,
	compaction config.CompactionConfig,
) error {
	name := backend.GetName()
	_, err := sessioncompact.ComputeLimits(sessioncompact.LimitInput{
		Backend:           name,
		ContextTokens:     backend.GetContextLength(),
		TargetRatio:       compaction.TargetRatio,
		TriggerRatio:      compaction.TriggerRatio,
		GenerationReserve: compaction.GenerationReserve,
		MaxTokensHint:     max(0, backend.GetMaxTokens()),
	}, nil)
	if err != nil {
		logBackendValidationFailure(role, name, categoryInvalidCap)
		return fmt.Errorf(
			"aletheia: %s backend %q has invalid compaction capacity: %w; check models[].context_length and models[].max_tokens for that backend and the orchestrator.compaction target_ratio, trigger_ratio, and generation_reserve settings, then set %s to a usable backend",
			role, name, err, configKey,
		)
	}
	return nil
}

// jobTimeout reports the configured per-job deadline.
func (f *solverFactory) jobTimeout() time.Duration {
	return f.settings.timeout
}

// plan maps settings, resolved overrides, and one job's toolsets onto the
// values passed to solver options.
func (f *solverFactory) plan(
	generatorTools, verifierTools, reviserTools solver.Toolset,
) solverPlan {
	return solverPlan{
		maxSteps:          f.settings.maxSteps,
		instructions:      f.settings.instructions,
		generatorPrompt:   f.settings.generatorPrompt,
		verifierPrompt:    f.settings.verifierPrompt,
		reviserPrompt:     f.settings.reviserPrompt,
		generatorTools:    generatorTools,
		verifierTools:     verifierTools,
		reviserTools:      reviserTools,
		verifierBackend:   f.backends.verifierOverride,
		reviserBackend:    f.backends.reviserOverride,
		validationRetries: f.settings.validationRetries,
	}
}

// options converts a plan into solver options in a fixed order.
func (p solverPlan) options() []solver.Option {
	opts := []solver.Option{
		solver.WithGraphOptions(graph.WithDefaultMaxSteps(p.maxSteps)),
		solver.WithGeneratorTools(p.generatorTools),
		solver.WithVerifierTools(p.verifierTools),
		solver.WithReviserTools(p.reviserTools),
		solver.WithInstructions(p.instructions),
		solver.WithGeneratorPrompt(p.generatorPrompt),
		solver.WithVerifierPrompt(p.verifierPrompt),
		solver.WithReviserPrompt(p.reviserPrompt),
	}
	if p.verifierBackend != nil {
		opts = append(opts, solver.WithVerifierBackend(p.verifierBackend))
	}
	if p.reviserBackend != nil {
		opts = append(opts, solver.WithReviserBackend(p.reviserBackend))
	}
	if p.validationRetries != nil {
		opts = append(opts, solver.WithMaxValidationRetries(*p.validationRetries))
	}
	return opts
}

// buildSolver constructs a fresh solver from the factory dependencies and the
// plan for one job.
func (f *solverFactory) buildSolver(plan solverPlan) (*solver.Solver, error) {
	return solver.New(solver.Dependencies{
		Backend:    f.backends.generator,
		Registry:   f.registry,
		Pool:       f.pool,
		Compaction: f.compaction,
	}, plan.options()...)
}

// mapRequest maps a validated tool input to a solver request. Blank candidate
// text is treated as absent; non-blank content is preserved verbatim.
func mapRequest(req toolRequest) solver.Request {
	mapped := solver.Request{
		Problem:  req.Problem,
		Context:  req.Context,
		Criteria: req.Criteria,
	}
	if strings.TrimSpace(req.Candidate) != "" {
		mapped.Candidate = &solver.Candidate{Content: req.Candidate}
	}
	return mapped
}

// invokeSolver dispatches to Verify when verify is true and Solve otherwise.
func invokeSolver(
	ctx context.Context,
	sv solverAPI,
	req solver.Request,
	verify bool,
) (solver.Result, error) {
	if verify {
		return sv.Verify(ctx, req)
	}
	return sv.Solve(ctx, req)
}

// run builds a fresh solver for one job, maps the validated input, and calls
// Solve or Verify synchronously on the caller's goroutine. The mode is already
// validated by the tool shell; run only tests whether it is verify. Errors are
// returned unchanged and logged with safe fields. Its signature matches the
// job runner.
func (f *solverFactory) run(ctx context.Context, req toolRequest) (solver.Result, error) {
	modeName := req.Mode.String()
	tools, err := buildRoleToolsets(f.tools, resolvedRoleBackends{
		generator: f.backends.generator,
		verifier:  f.backends.verifier(),
		reviser:   f.backends.reviser(),
	})
	if err != nil {
		f.logTechnicalFailure(ctx, stageBuildToolsets, modeName, err)
		return solver.Result{}, err
	}
	plan := f.plan(tools.generator, tools.verifier, tools.reviser)
	sv, err := f.buildSolver(plan)
	if err != nil {
		f.logTechnicalFailure(ctx, stageConstruct, modeName, err)
		return solver.Result{}, err
	}
	verify := req.Mode == modeVerify
	stage := stageSolve
	if verify {
		stage = stageVerify
	}
	result, err := invokeSolver(ctx, sv, mapRequest(req), verify)
	if err != nil {
		f.logTechnicalFailure(ctx, stage, modeName, err)
		return result, err
	}
	return result, nil
}

// logBackendValidationFailure records a safe, structured backend failure
// without raw error text or configuration content.
func logBackendValidationFailure(role, backend, category string) {
	logger := logging.GetLogger()
	if logger == nil || logger.SugaredLogger == nil {
		return
	}
	logger.WithString("component", logComponent).
		WithString("role", role).
		WithString("backend", backend).
		WithString("error_category", category).
		Error(backendFailureLog)
}

// logTechnicalFailure records a safe, structured per-job solver failure
// without prompts, candidates, tool payloads, archive paths, or raw errors.
func (f *solverFactory) logTechnicalFailure(ctx context.Context, stage, mode string, err error) {
	logger := logging.GetLogger()
	if logger == nil || logger.SugaredLogger == nil {
		return
	}
	entry := logger.WithString("component", logComponent).
		WithString("stage", stage).
		WithString("mode", mode).
		WithString("error_category", lightweight.SafeErrorCategory(err))
	if ctx != nil {
		if requestID, ok := requeststate.GetRequestIDFromContext(ctx); ok {
			entry = entry.WithString("request_id", requestID)
			if chatID, ok := requeststate.GetChatIDFromRequestID(requestID); ok {
				entry = entry.WithInt64("chat_id", chatID)
			}
		}
	}
	entry.Error(solverFailureLog)
}
