package aletheia

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

type fakeToolSource struct{}

func (fakeToolSource) ListTools() []string { return nil }

func (fakeToolSource) GetTool(name string) (RoleTool, error) {
	return nil, fmt.Errorf("tool %q is not available in the empty test source", name)
}

type stubDeliverySink struct{}

func (stubDeliverySink) Offer(int64, *models.Carriage) error { return nil }

type fakeSolverAPI struct {
	solveCalls  int
	verifyCalls int
	lastRequest solver.Request
	result      solver.Result
	err         error
}

func (f *fakeSolverAPI) Solve(_ context.Context, req solver.Request, _ ...graph.RunOption) (solver.Result, error) {
	f.solveCalls++
	f.lastRequest = req
	return f.result, f.err
}

func (f *fakeSolverAPI) Verify(_ context.Context, req solver.Request, _ ...graph.RunOption) (solver.Result, error) {
	f.verifyCalls++
	f.lastRequest = req
	return f.result, f.err
}

func testModelConfig(name string) config.ModelConfig {
	return config.ModelConfig{
		Name:          name,
		URL:           "http://127.0.0.1:0/v1",
		APIKey:        "test-key",
		Model:         "test-model",
		Purpose:       models.ModelPurposeChat,
		ContextLength: 20000,
		MaxTokens:     500,
	}
}

func registerTestBackend(t *testing.T, registry *core.BackendRegistry, name string, mutate func(*config.ModelConfig)) *core.Backend {
	t.Helper()
	cfg := testModelConfig(name)
	if mutate != nil {
		mutate(&cfg)
	}
	client, err := openai.New(
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
	)
	require.NoError(t, err)
	require.NoError(t, registry.RegisterBackend(name, cfg, true, cfg.Purpose, client))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

func registerTestBackendWithoutClient(t *testing.T, registry *core.BackendRegistry, name string) *core.Backend {
	t.Helper()
	cfg := testModelConfig(name)
	require.NoError(t, registry.RegisterBackend(name, cfg, true, cfg.Purpose, nil))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

func newTestRegistry(t *testing.T, names ...string) *core.BackendRegistry {
	t.Helper()
	registry := &core.BackendRegistry{}
	for _, name := range names {
		registerTestBackend(t, registry, name, nil)
	}
	return registry
}

func newTestPool(t *testing.T) *agentpool.AgentPool {
	t.Helper()
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	t.Cleanup(pool.StopAndWait)
	return pool
}

func validCompaction(t *testing.T) config.CompactionConfig {
	t.Helper()
	return config.CompactionConfig{
		TargetRatio:       0.5,
		TriggerRatio:      0.75,
		GenerationReserve: 200,
		ArchiveDir:        t.TempDir(),
	}
}

func validAletheiaConfig() config.AletheiaConfig {
	return config.AletheiaConfig{
		Enabled:          true,
		MaxSteps:         10,
		Timeout:          "15m",
		GeneratorBackend: "gen",
		Instructions:     "shared instructions",
		GeneratorPrompt:  config.AletheiaPromptConfig{Base: "generator base", Instructions: "generator instructions"},
		VerifierPrompt:   config.AletheiaPromptConfig{Base: "verifier base", Instructions: "verifier instructions"},
		ReviserPrompt:    config.AletheiaPromptConfig{Base: "reviser base", Instructions: "reviser instructions"},
	}
}

func captureConfigLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	debugCore, logs := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = zap.New(debugCore).Sugar()
	t.Cleanup(func() {
		logger.SugaredLogger = original
	})
	return logs
}

func aletheiaLogEntries(logs *observer.ObservedLogs) []observer.LoggedEntry {
	var entries []observer.LoggedEntry
	for _, entry := range logs.All() {
		if entry.ContextMap()["component"] == logComponent {
			entries = append(entries, entry)
		}
	}
	return entries
}

func requireConfigSolverFailureEntry(t *testing.T, logs *observer.ObservedLogs) observer.LoggedEntry {
	t.Helper()
	entries := aletheiaLogEntries(logs)
	require.Len(t, entries, 1)
	assert.Equal(t, solverFailureLog, entries[0].Message)
	assert.Equal(t, zapcore.ErrorLevel, entries[0].Level)
	return entries[0]
}

func assertLogRecordsExclude(t *testing.T, logs *observer.ObservedLogs, markers ...string) {
	t.Helper()
	for _, entry := range logs.All() {
		rendered := fmt.Sprintf("%s %v", entry.Message, entry.ContextMap())
		for _, marker := range markers {
			assert.NotContains(t, rendered, marker)
		}
	}
}

func configToolset(toolName string) solver.Toolset {
	return solver.Toolset{
		Tools: []llms.Tool{{
			Type: "function",
			Function: &llms.FunctionDefinition{
				Name:        toolName,
				Description: "test tool",
				Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
			},
		}},
		Executor: &restrictedExecutor{tools: map[string]RoleTool{}},
	}
}

func TestNewSolverSettings_MapsConfig(t *testing.T) {
	cfg := validAletheiaConfig()
	cfg.Enabled = false
	cfg.ValidationRetries = new(3)
	cfg.VerifierBackend = "ver"
	cfg.ReviserBackend = "rev"

	settings, err := newSolverSettings(cfg)
	require.NoError(t, err)
	assert.False(t, settings.enabled)
	assert.Equal(t, 10, settings.maxSteps)
	require.NotNil(t, settings.validationRetries)
	assert.Equal(t, 3, *settings.validationRetries)
	assert.Equal(t, 15*time.Minute, settings.timeout)
	assert.Equal(t, "gen", settings.generatorBackend)
	assert.Equal(t, "ver", settings.verifierBackend)
	assert.Equal(t, "rev", settings.reviserBackend)
	assert.Equal(t, "shared instructions", settings.instructions)
	assert.Equal(t, solver.RolePrompt{Base: "generator base", Instructions: "generator instructions"}, settings.generatorPrompt)
	assert.Equal(t, solver.RolePrompt{Base: "verifier base", Instructions: "verifier instructions"}, settings.verifierPrompt)
	assert.Equal(t, solver.RolePrompt{Base: "reviser base", Instructions: "reviser instructions"}, settings.reviserPrompt)

	t.Run("independent copy", func(t *testing.T) {
		snapshot, err := newSolverSettings(cfg)
		require.NoError(t, err)
		*cfg.ValidationRetries = 9
		cfg.MaxSteps = 99
		cfg.Instructions = "changed instructions"
		cfg.GeneratorBackend = "changed-gen"
		cfg.GeneratorPrompt.Base = "changed base"
		cfg.VerifierPrompt.Instructions = "changed instructions"
		assert.Equal(t, 3, *snapshot.validationRetries)
		assert.Equal(t, 10, snapshot.maxSteps)
		assert.Equal(t, "shared instructions", snapshot.instructions)
		assert.Equal(t, "gen", snapshot.generatorBackend)
		assert.Equal(t, "generator base", snapshot.generatorPrompt.Base)
		assert.Equal(t, "verifier instructions", snapshot.verifierPrompt.Instructions)
	})

	t.Run("retries absent and explicit zero", func(t *testing.T) {
		cfg := validAletheiaConfig()
		settings, err := newSolverSettings(cfg)
		require.NoError(t, err)
		assert.Nil(t, settings.validationRetries)

		cfg.ValidationRetries = new(0)
		settings, err = newSolverSettings(cfg)
		require.NoError(t, err)
		require.NotNil(t, settings.validationRetries)
		assert.Equal(t, 0, *settings.validationRetries)
	})

	t.Run("timeout errors", func(t *testing.T) {
		for _, timeout := range []string{"", "   ", "not-a-duration", "0s", "-5m"} {
			cfg := validAletheiaConfig()
			cfg.Timeout = timeout
			_, err := newSolverSettings(cfg)
			require.Error(t, err, timeout)
			assert.Contains(t, err.Error(), "aletheia.timeout", timeout)
		}
	})
}

func TestNewSolverFactory_ResolvesBackends(t *testing.T) {
	t.Run("blank overrides inherit generator", func(t *testing.T) {
		registry := newTestRegistry(t, "gen")
		generator, err := registry.GetBackend("gen")
		require.NoError(t, err)
		factory, err := newSolverFactory(validAletheiaConfig(), registry, newTestPool(t), validCompaction(t), fakeToolSource{})
		require.NoError(t, err)
		assert.Same(t, generator, factory.backends.generator)
		assert.Nil(t, factory.backends.verifierOverride)
		assert.Nil(t, factory.backends.reviserOverride)
		assert.Same(t, generator, factory.backends.verifier())
		assert.Same(t, generator, factory.backends.reviser())
		assert.Equal(t, 15*time.Minute, factory.jobTimeout())
	})

	t.Run("non-empty overrides resolve literally", func(t *testing.T) {
		registry := newTestRegistry(t, "gen", "ver", "rev")
		verifier, err := registry.GetBackend("ver")
		require.NoError(t, err)
		reviser, err := registry.GetBackend("rev")
		require.NoError(t, err)
		cfg := validAletheiaConfig()
		cfg.VerifierBackend = "ver"
		cfg.ReviserBackend = "rev"
		factory, err := newSolverFactory(cfg, registry, newTestPool(t), validCompaction(t), fakeToolSource{})
		require.NoError(t, err)
		assert.Same(t, verifier, factory.backends.verifierOverride)
		assert.Same(t, reviser, factory.backends.reviserOverride)
		assert.Same(t, verifier, factory.backends.verifier())
		assert.Same(t, reviser, factory.backends.reviser())
	})

	t.Run("whitespace overrides inherit without lookup", func(t *testing.T) {
		logs := captureConfigLogs(t)
		registry := newTestRegistry(t, "gen")
		generator, err := registry.GetBackend("gen")
		require.NoError(t, err)
		cfg := validAletheiaConfig()
		cfg.VerifierBackend = "   "
		cfg.ReviserBackend = "\t"
		factory, err := newSolverFactory(cfg, registry, newTestPool(t), validCompaction(t), fakeToolSource{})
		require.NoError(t, err)
		assert.Nil(t, factory.backends.verifierOverride)
		assert.Nil(t, factory.backends.reviserOverride)
		assert.Same(t, generator, factory.backends.verifier())
		assert.Same(t, generator, factory.backends.reviser())
		assert.Empty(t, aletheiaLogEntries(logs))
	})

	t.Run("generator name resolves literally despite matching purpose", func(t *testing.T) {
		registry := newTestRegistry(t)
		other := registerTestBackend(t, registry, "other", func(cfg *config.ModelConfig) {
			cfg.Purpose = models.ModelPurposeChat
		})
		generator := registerTestBackend(t, registry, "gen", func(cfg *config.ModelConfig) {
			cfg.Purpose = models.ModelPurposeChat
		})
		factory, err := newSolverFactory(validAletheiaConfig(), registry, newTestPool(t), validCompaction(t), fakeToolSource{})
		require.NoError(t, err)
		assert.Same(t, generator, factory.backends.generator)
		assert.NotSame(t, other, factory.backends.generator)
	})
}

func TestNewSolverFactory_BackendErrors(t *testing.T) {
	cases := []struct {
		name     string
		setup    func(t *testing.T) (*core.BackendRegistry, config.AletheiaConfig)
		wantRole string
		wantName string
		wantKey  string
		wantCat  string
	}{
		{
			name: "empty generator",
			setup: func(t *testing.T) (*core.BackendRegistry, config.AletheiaConfig) {
				cfg := validAletheiaConfig()
				cfg.GeneratorBackend = ""
				return newTestRegistry(t, "gen"), cfg
			},
			wantRole: "generator",
			wantName: "",
			wantKey:  "aletheia.generator_backend",
			wantCat:  "invalid_backend_name",
		},
		{
			name: "whitespace generator",
			setup: func(t *testing.T) (*core.BackendRegistry, config.AletheiaConfig) {
				cfg := validAletheiaConfig()
				cfg.GeneratorBackend = "   "
				return newTestRegistry(t, "gen"), cfg
			},
			wantRole: "generator",
			wantName: "   ",
			wantKey:  "aletheia.generator_backend",
			wantCat:  "invalid_backend_name",
		},
		{
			name: "unknown generator",
			setup: func(t *testing.T) (*core.BackendRegistry, config.AletheiaConfig) {
				cfg := validAletheiaConfig()
				cfg.GeneratorBackend = "missing-gen"
				return newTestRegistry(t, "gen"), cfg
			},
			wantRole: "generator",
			wantName: "missing-gen",
			wantKey:  "aletheia.generator_backend",
			wantCat:  "backend_not_registered",
		},
		{
			name: "unknown verifier",
			setup: func(t *testing.T) (*core.BackendRegistry, config.AletheiaConfig) {
				cfg := validAletheiaConfig()
				cfg.VerifierBackend = "missing-ver"
				return newTestRegistry(t, "gen"), cfg
			},
			wantRole: "verifier",
			wantName: "missing-ver",
			wantKey:  "aletheia.verifier_backend",
			wantCat:  "backend_not_registered",
		},
		{
			name: "unknown reviser",
			setup: func(t *testing.T) (*core.BackendRegistry, config.AletheiaConfig) {
				cfg := validAletheiaConfig()
				cfg.ReviserBackend = "missing-rev"
				return newTestRegistry(t, "gen"), cfg
			},
			wantRole: "reviser",
			wantName: "missing-rev",
			wantKey:  "aletheia.reviser_backend",
			wantCat:  "backend_not_registered",
		},
		{
			name: "generator without model client",
			setup: func(t *testing.T) (*core.BackendRegistry, config.AletheiaConfig) {
				registry := &core.BackendRegistry{}
				registerTestBackendWithoutClient(t, registry, "nil-llm")
				cfg := validAletheiaConfig()
				cfg.GeneratorBackend = "nil-llm"
				return registry, cfg
			},
			wantRole: "generator",
			wantName: "nil-llm",
			wantKey:  "aletheia.generator_backend",
			wantCat:  "missing_model_client",
		},
		{
			name: "verifier override without model client",
			setup: func(t *testing.T) (*core.BackendRegistry, config.AletheiaConfig) {
				registry := &core.BackendRegistry{}
				registerTestBackendWithoutClient(t, registry, "nil-llm")
				registerTestBackend(t, registry, "gen", nil)
				cfg := validAletheiaConfig()
				cfg.VerifierBackend = "nil-llm"
				return registry, cfg
			},
			wantRole: "verifier",
			wantName: "nil-llm",
			wantKey:  "aletheia.verifier_backend",
			wantCat:  "missing_model_client",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			logs := captureConfigLogs(t)
			registry, cfg := tc.setup(t)
			factory, err := newSolverFactory(cfg, registry, newTestPool(t), validCompaction(t), fakeToolSource{})
			assert.Nil(t, factory)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantRole)
			assert.Contains(t, err.Error(), tc.wantKey)
			if tc.wantName != "" {
				assert.Contains(t, err.Error(), tc.wantName)
			}

			entries := aletheiaLogEntries(logs)
			require.Len(t, entries, 1)
			entry := entries[0]
			assert.Equal(t, zapcore.ErrorLevel, entry.Level)
			assert.Equal(t, backendFailureLog, entry.Message)
			assert.Equal(t, map[string]any{
				"component":      "aletheia",
				"role":           tc.wantRole,
				"backend":        tc.wantName,
				"error_category": tc.wantCat,
			}, entry.ContextMap())
		})
	}

	t.Run("nil dependencies", func(t *testing.T) {
		cfg := validAletheiaConfig()
		registry := newTestRegistry(t, "gen")
		pool := newTestPool(t)
		compaction := validCompaction(t)

		_, err := newSolverFactory(cfg, nil, pool, compaction, fakeToolSource{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "backend registry")

		_, err = newSolverFactory(cfg, registry, nil, compaction, fakeToolSource{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "agent pool")

		_, err = newSolverFactory(cfg, registry, pool, compaction, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "tool source")
	})
}

func TestNewSolverFactory_Capacity(t *testing.T) {
	t.Run("valid backends succeed", func(t *testing.T) {
		registry := newTestRegistry(t, "gen", "ver")
		cfg := validAletheiaConfig()
		cfg.VerifierBackend = "ver"
		factory, err := newSolverFactory(cfg, registry, newTestPool(t), validCompaction(t), fakeToolSource{})
		require.NoError(t, err)
		assert.NotNil(t, factory)
	})

	cases := []struct {
		name     string
		setup    func(t *testing.T) (*core.BackendRegistry, config.CompactionConfig)
		cfg      func(*config.AletheiaConfig)
		wantRole string
		wantName string
	}{
		{
			name: "verifier override zero context length",
			setup: func(t *testing.T) (*core.BackendRegistry, config.CompactionConfig) {
				registry := newTestRegistry(t, "gen")
				registerTestBackend(t, registry, "ver", func(cfg *config.ModelConfig) { cfg.ContextLength = 0 })
				return registry, validCompaction(t)
			},
			cfg:      func(cfg *config.AletheiaConfig) { cfg.VerifierBackend = "ver" },
			wantRole: "verifier",
			wantName: "ver",
		},
		{
			name: "generator zero context length",
			setup: func(t *testing.T) (*core.BackendRegistry, config.CompactionConfig) {
				registry := &core.BackendRegistry{}
				registerTestBackend(t, registry, "gen", func(cfg *config.ModelConfig) { cfg.ContextLength = 0 })
				return registry, validCompaction(t)
			},
			cfg:      func(*config.AletheiaConfig) {},
			wantRole: "generator",
			wantName: "gen",
		},
		{
			name: "explicit reserve exceeds soft target",
			setup: func(t *testing.T) (*core.BackendRegistry, config.CompactionConfig) {
				compaction := validCompaction(t)
				compaction.GenerationReserve = 19000
				return newTestRegistry(t, "gen"), compaction
			},
			cfg:      func(*config.AletheiaConfig) {},
			wantRole: "generator",
			wantName: "gen",
		},
		{
			name: "zero compaction ratios",
			setup: func(t *testing.T) (*core.BackendRegistry, config.CompactionConfig) {
				return newTestRegistry(t, "gen"), config.CompactionConfig{}
			},
			cfg:      func(*config.AletheiaConfig) {},
			wantRole: "generator",
			wantName: "gen",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			logs := captureConfigLogs(t)
			registry, compaction := tc.setup(t)
			cfg := validAletheiaConfig()
			tc.cfg(&cfg)
			factory, err := newSolverFactory(cfg, registry, newTestPool(t), compaction, fakeToolSource{})
			assert.Nil(t, factory)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantRole)
			assert.Contains(t, err.Error(), tc.wantName)
			assert.Contains(t, err.Error(), "models[].context_length")
			assert.Contains(t, err.Error(), "orchestrator.compaction")

			entries := aletheiaLogEntries(logs)
			require.Len(t, entries, 1)
			entry := entries[0]
			assert.Equal(t, zapcore.ErrorLevel, entry.Level)
			assert.Equal(t, backendFailureLog, entry.Message)
			assert.Equal(t, map[string]any{
				"component":      "aletheia",
				"role":           tc.wantRole,
				"backend":        tc.wantName,
				"error_category": "invalid_capacity",
			}, entry.ContextMap())
		})
	}
}

func TestNewSolverFactory_CompactionFlagsIndependent(t *testing.T) {
	archiveDir := t.TempDir()
	variants := []struct {
		name       string
		compaction config.CompactionConfig
	}{
		{
			name: "both flags disabled",
			compaction: config.CompactionConfig{
				Enabled:           false,
				LeafEnabled:       false,
				TargetRatio:       0.5,
				TriggerRatio:      0.75,
				GenerationReserve: 200,
				ArchiveDir:        archiveDir,
				CleanupPrompt:     "custom cleanup",
			},
		},
		{
			name: "enabled without leaf",
			compaction: config.CompactionConfig{
				Enabled:           true,
				LeafEnabled:       false,
				TargetRatio:       0.5,
				TriggerRatio:      0.75,
				GenerationReserve: 200,
				ArchiveDir:        archiveDir,
			},
		},
		{
			name: "leaf enabled without enabled",
			compaction: config.CompactionConfig{
				Enabled:           false,
				LeafEnabled:       true,
				TargetRatio:       0.5,
				TriggerRatio:      0.75,
				GenerationReserve: 200,
				ArchiveDir:        archiveDir,
			},
		},
		{
			name: "blank archive dir",
			compaction: config.CompactionConfig{
				TargetRatio:       0.5,
				TriggerRatio:      0.75,
				GenerationReserve: 200,
			},
		},
	}

	for _, tc := range variants {
		t.Run(tc.name, func(t *testing.T) {
			factory, err := newSolverFactory(
				validAletheiaConfig(),
				newTestRegistry(t, "gen"),
				newTestPool(t),
				tc.compaction,
				fakeToolSource{},
			)
			require.NoError(t, err)
			assert.Equal(t, tc.compaction, factory.compaction)
		})
	}
}

func TestSolverPlan_OptionsMapping(t *testing.T) {
	registry := newTestRegistry(t, "gen", "ver", "rev")
	verifier, err := registry.GetBackend("ver")
	require.NoError(t, err)
	reviser, err := registry.GetBackend("rev")
	require.NoError(t, err)

	cfg := validAletheiaConfig()
	cfg.MaxSteps = 7
	cfg.VerifierBackend = "ver"
	cfg.ReviserBackend = "rev"
	factory, err := newSolverFactory(cfg, registry, newTestPool(t), validCompaction(t), fakeToolSource{})
	require.NoError(t, err)

	generatorTools := configToolset("generator_tool")
	verifierTools := configToolset("verifier_tool")
	reviserTools := configToolset("reviser_tool")

	plan := factory.plan(generatorTools, verifierTools, reviserTools)
	assert.Equal(t, 7, plan.maxSteps)
	assert.Equal(t, "shared instructions", plan.instructions)
	assert.Equal(t, solver.RolePrompt{Base: "generator base", Instructions: "generator instructions"}, plan.generatorPrompt)
	assert.Equal(t, solver.RolePrompt{Base: "verifier base", Instructions: "verifier instructions"}, plan.verifierPrompt)
	assert.Equal(t, solver.RolePrompt{Base: "reviser base", Instructions: "reviser instructions"}, plan.reviserPrompt)
	assert.Equal(t, generatorTools, plan.generatorTools)
	assert.Equal(t, verifierTools, plan.verifierTools)
	assert.Equal(t, reviserTools, plan.reviserTools)
	assert.Same(t, verifier, plan.verifierBackend)
	assert.Same(t, reviser, plan.reviserBackend)
	assert.Nil(t, plan.validationRetries)

	assert.Len(t, plan.options(), 10)
	sv, err := factory.buildSolver(plan)
	require.NoError(t, err)
	require.NotNil(t, sv)

	cases := []struct {
		name        string
		overrides   bool
		retries     *int
		wantOptions int
	}{
		{name: "inherited without retries", overrides: false, retries: nil, wantOptions: 8},
		{name: "inherited with explicit zero retries", overrides: false, retries: new(0), wantOptions: 9},
		{name: "overrides without retries", overrides: true, retries: nil, wantOptions: 10},
		{name: "overrides with explicit zero retries", overrides: true, retries: new(0), wantOptions: 11},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := validAletheiaConfig()
			cfg.ValidationRetries = tc.retries
			if tc.overrides {
				cfg.VerifierBackend = "ver"
				cfg.ReviserBackend = "rev"
			}
			factory, err := newSolverFactory(
				cfg,
				newTestRegistry(t, "gen", "ver", "rev"),
				newTestPool(t),
				validCompaction(t),
				fakeToolSource{},
			)
			require.NoError(t, err)

			plan := factory.plan(solver.Toolset{}, solver.Toolset{}, solver.Toolset{})
			if tc.overrides {
				require.NotNil(t, plan.verifierBackend)
				require.NotNil(t, plan.reviserBackend)
			} else {
				assert.Nil(t, plan.verifierBackend)
				assert.Nil(t, plan.reviserBackend)
			}
			if tc.retries == nil {
				assert.Nil(t, plan.validationRetries)
			} else {
				require.NotNil(t, plan.validationRetries)
				assert.Equal(t, 0, *plan.validationRetries)
			}
			assert.Len(t, plan.options(), tc.wantOptions)

			sv, err := factory.buildSolver(plan)
			require.NoError(t, err)
			require.NotNil(t, sv)
		})
	}
}

func TestSolverFactory_BuildSolverRejectsInvalidSettings(t *testing.T) {
	cases := []struct {
		name         string
		mutate       func(*config.AletheiaConfig)
		blankArchive bool
		wantErrPart  string
	}{
		{
			name:        "zero max steps",
			mutate:      func(cfg *config.AletheiaConfig) { cfg.MaxSteps = 0 },
			wantErrPart: "step limit must be positive",
		},
		{
			name:        "negative validation retries",
			mutate:      func(cfg *config.AletheiaConfig) { cfg.ValidationRetries = new(-1) },
			wantErrPart: "validation retries must be nonnegative",
		},
		{
			name:        "whitespace generator prompt base",
			mutate:      func(cfg *config.AletheiaConfig) { cfg.GeneratorPrompt.Base = "   " },
			wantErrPart: "prompt base",
		},
		{
			name:        "whitespace verifier prompt base",
			mutate:      func(cfg *config.AletheiaConfig) { cfg.VerifierPrompt.Base = " \t" },
			wantErrPart: "prompt base",
		},
		{
			name:         "blank archive dir",
			mutate:       func(*config.AletheiaConfig) {},
			blankArchive: true,
			wantErrPart:  "compaction archive directory",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := validAletheiaConfig()
			tc.mutate(&cfg)
			compaction := validCompaction(t)
			if tc.blankArchive {
				compaction.ArchiveDir = ""
			}
			factory, err := newSolverFactory(cfg, newTestRegistry(t, "gen"), newTestPool(t), compaction, fakeToolSource{})
			require.NoError(t, err)

			sv, err := factory.buildSolver(factory.plan(solver.Toolset{}, solver.Toolset{}, solver.Toolset{}))
			assert.Nil(t, sv)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErrPart)
		})
	}

	t.Run("valid settings build", func(t *testing.T) {
		for _, tc := range []struct {
			name    string
			retries *int
		}{
			{name: "absent retries", retries: nil},
			{name: "explicit zero retries", retries: new(0)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				cfg := validAletheiaConfig()
				cfg.ValidationRetries = tc.retries
				factory, err := newSolverFactory(cfg, newTestRegistry(t, "gen"), newTestPool(t), validCompaction(t), fakeToolSource{})
				require.NoError(t, err)
				sv, err := factory.buildSolver(factory.plan(solver.Toolset{}, solver.Toolset{}, solver.Toolset{}))
				require.NoError(t, err)
				require.NotNil(t, sv)
			})
		}
	})
}

func TestMapRequest(t *testing.T) {
	cases := []struct {
		name          string
		req           toolRequest
		wantCandidate *solver.Candidate
	}{
		{
			name:          "empty candidate",
			req:           toolRequest{ChatID: 42, Problem: "p", Context: "c", Criteria: "k", Candidate: "", Mode: modeSolve},
			wantCandidate: nil,
		},
		{
			name:          "whitespace candidate",
			req:           toolRequest{ChatID: 42, Problem: "p", Context: "c", Criteria: "k", Candidate: "   ", Mode: modeVerify},
			wantCandidate: nil,
		},
		{
			name:          "verbatim candidate",
			req:           toolRequest{ChatID: 42, Problem: "p", Context: "c", Criteria: "k", Candidate: "  draft text  ", Mode: modeSolve},
			wantCandidate: &solver.Candidate{Content: "  draft text  "},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mapped := mapRequest(tc.req)
			assert.Equal(t, tc.req.Problem, mapped.Problem)
			assert.Equal(t, tc.req.Context, mapped.Context)
			assert.Equal(t, tc.req.Criteria, mapped.Criteria)
			assert.Equal(t, tc.wantCandidate, mapped.Candidate)
		})
	}
}

func TestInvokeSolver_DispatchesByMode(t *testing.T) {
	sentinelErr := errors.New("MODEL-FAILURE-SENTINEL")
	withoutCandidate := solver.Request{Problem: "p", Context: "c", Criteria: "k"}
	withCandidate := solver.Request{Problem: "p", Context: "c", Criteria: "k", Candidate: &solver.Candidate{Content: "draft"}}

	cases := []struct {
		name       string
		verify     bool
		req        solver.Request
		result     solver.Result
		err        error
		wantSolve  int
		wantVerify int
	}{
		{
			name:       "solve without candidate",
			verify:     false,
			req:        withoutCandidate,
			result:     solver.Result{Status: solver.Approved},
			wantSolve:  1,
			wantVerify: 0,
		},
		{
			name:       "solve with candidate",
			verify:     false,
			req:        withCandidate,
			result:     solver.Result{Status: solver.Approved},
			wantSolve:  1,
			wantVerify: 0,
		},
		{
			name:       "verify with candidate",
			verify:     true,
			req:        withCandidate,
			result:     solver.Result{Status: solver.Rejected},
			wantSolve:  0,
			wantVerify: 1,
		},
		{
			name:       "fake error returned unchanged",
			verify:     false,
			req:        withoutCandidate,
			err:        sentinelErr,
			wantSolve:  1,
			wantVerify: 0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fake := &fakeSolverAPI{result: tc.result, err: tc.err}
			gotResult, err := invokeSolver(t.Context(), fake, tc.req, tc.verify)

			assert.Equal(t, tc.wantSolve, fake.solveCalls)
			assert.Equal(t, tc.wantVerify, fake.verifyCalls)
			assert.Equal(t, tc.req, fake.lastRequest)
			if tc.req.Candidate != nil {
				require.NotNil(t, fake.lastRequest.Candidate)
				assert.Equal(t, tc.req.Candidate.Content, fake.lastRequest.Candidate.Content)
			}

			if tc.err != nil {
				require.Error(t, err)
				assert.Equal(t, tc.err, err)
				assert.Empty(t, string(gotResult.Status))
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.result, gotResult)
		})
	}
}

func TestNewTool(t *testing.T) {
	t.Run("nil sink rejected", func(t *testing.T) {
		cfg := validAletheiaConfig()
		tool, err := NewTool(Dependencies{Config: cfg})
		assert.Nil(t, tool)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "delivery sink")
		assert.Contains(t, err.Error(), "NewQueueSink")
	})

	t.Run("valid dependencies construct tool", func(t *testing.T) {
		tool, err := NewTool(Dependencies{
			Config:     validAletheiaConfig(),
			Source:     fakeToolSource{},
			Registry:   newTestRegistry(t, "gen"),
			Pool:       newTestPool(t),
			Compaction: validCompaction(t),
			Sink:       stubDeliverySink{},
		})
		require.NoError(t, err)
		require.NotNil(t, tool)
		owner, ok := tool.admitter.(*jobOwner)
		require.True(t, ok)
		assert.Equal(t, 15*time.Minute, owner.timeout)
		require.NoError(t, tool.Shutdown(t.Context()))
	})

	t.Run("invalid backend propagates", func(t *testing.T) {
		cfg := validAletheiaConfig()
		cfg.GeneratorBackend = "missing-gen"
		tool, err := NewTool(Dependencies{
			Config:     cfg,
			Source:     fakeToolSource{},
			Registry:   newTestRegistry(t, "gen"),
			Pool:       newTestPool(t),
			Compaction: validCompaction(t),
			Sink:       stubDeliverySink{},
		})
		assert.Nil(t, tool)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "generator")
		assert.Contains(t, err.Error(), "missing-gen")
		assert.Contains(t, err.Error(), "aletheia.generator_backend")
	})

	t.Run("invalid capacity propagates", func(t *testing.T) {
		registry := newTestRegistry(t, "gen")
		registerTestBackend(t, registry, "bad", func(cfg *config.ModelConfig) { cfg.ContextLength = 0 })
		cfg := validAletheiaConfig()
		cfg.VerifierBackend = "bad"
		tool, err := NewTool(Dependencies{
			Config:     cfg,
			Source:     fakeToolSource{},
			Registry:   registry,
			Pool:       newTestPool(t),
			Compaction: validCompaction(t),
			Sink:       stubDeliverySink{},
		})
		assert.Nil(t, tool)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "verifier")
		assert.Contains(t, err.Error(), "bad")
		assert.Contains(t, err.Error(), "models[].context_length")
		assert.Contains(t, err.Error(), "orchestrator.compaction")
	})

	t.Run("invalid timeout propagates", func(t *testing.T) {
		cfg := validAletheiaConfig()
		cfg.Timeout = ""
		tool, err := NewTool(Dependencies{Config: cfg, Sink: stubDeliverySink{}})
		assert.Nil(t, tool)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "aletheia.timeout")
	})
}

func TestSolverFactory_RunLogsTechnicalError(t *testing.T) {
	t.Run("construct solver with blank archive dir", func(t *testing.T) {
		compaction := validCompaction(t)
		compaction.ArchiveDir = ""
		logs := captureConfigLogs(t)
		factory, err := newSolverFactory(
			validAletheiaConfig(),
			newTestRegistry(t, "gen"),
			newTestPool(t),
			compaction,
			fakeToolSource{},
		)
		require.NoError(t, err)

		requestID := requeststate.GenerateRequestID(42)
		ctx := requeststate.SetRequestIDInContext(t.Context(), requestID)
		result, runErr := factory.run(ctx, toolRequest{
			Problem:   "PROBLEM-MARKER",
			Candidate: "CANDIDATE-MARKER",
			Mode:      modeVerify,
		})
		require.Error(t, runErr)
		assert.Empty(t, string(result.Status))

		entry := requireConfigSolverFailureEntry(t, logs)
		fields := entry.ContextMap()
		assert.Equal(t, map[string]any{
			"component":      "aletheia",
			"stage":          "construct_solver",
			"mode":           "verify",
			"error_category": "execution_error",
			"request_id":     requestID,
			"chat_id":        int64(42),
		}, fields)
		assert.Contains(t, runErr.Error(), "compaction archive directory")
		assertLogRecordsExclude(t, logs, "PROBLEM-MARKER", "CANDIDATE-MARKER", "compaction archive directory", "required")
	})

	t.Run("build toolsets", func(t *testing.T) {
		logs := captureConfigLogs(t)
		factory, err := newSolverFactory(
			validAletheiaConfig(),
			newTestRegistry(t, "gen"),
			newTestPool(t),
			validCompaction(t),
			fakeToolSource{},
		)
		require.NoError(t, err)
		factory.tools = nil

		requestID := requeststate.GenerateRequestID(7)
		ctx := requeststate.SetRequestIDInContext(t.Context(), requestID)
		result, runErr := factory.run(ctx, toolRequest{Problem: "PROBLEM-MARKER", Mode: modeSolve})
		require.Error(t, runErr)
		assert.Empty(t, string(result.Status))

		entry := requireConfigSolverFailureEntry(t, logs)
		fields := entry.ContextMap()
		assert.Equal(t, "build_toolsets", fields["stage"])
		assert.Equal(t, "solve", fields["mode"])
		assert.Equal(t, "execution_error", fields["error_category"])
		assert.Equal(t, requestID, fields["request_id"])
		assert.Equal(t, int64(7), fields["chat_id"])
		assertLogRecordsExclude(t, logs, "PROBLEM-MARKER", "tool source")
	})

	t.Run("solve", func(t *testing.T) {
		logs := captureConfigLogs(t)
		factory, err := newSolverFactory(
			validAletheiaConfig(),
			newTestRegistry(t, "gen"),
			newTestPool(t),
			validCompaction(t),
			fakeToolSource{},
		)
		require.NoError(t, err)

		requestID := requeststate.GenerateRequestID(11)
		ctx, cancel := context.WithCancel(requeststate.SetRequestIDInContext(t.Context(), requestID))
		cancel()
		result, runErr := factory.run(ctx, toolRequest{Problem: "PROBLEM-MARKER", Mode: modeSolve})
		require.Error(t, runErr)
		assert.Empty(t, string(result.Status))

		entry := requireConfigSolverFailureEntry(t, logs)
		fields := entry.ContextMap()
		assert.Equal(t, "solve", fields["stage"])
		assert.Equal(t, "solve", fields["mode"])
		assert.Equal(t, "cancellation", fields["error_category"])
		assert.Equal(t, requestID, fields["request_id"])
		assert.Equal(t, int64(11), fields["chat_id"])
		assertLogRecordsExclude(t, logs, "PROBLEM-MARKER", "context canceled")
	})

	t.Run("verify", func(t *testing.T) {
		logs := captureConfigLogs(t)
		factory, err := newSolverFactory(
			validAletheiaConfig(),
			newTestRegistry(t, "gen"),
			newTestPool(t),
			validCompaction(t),
			fakeToolSource{},
		)
		require.NoError(t, err)

		requestID := requeststate.GenerateRequestID(13)
		ctx, cancel := context.WithCancel(requeststate.SetRequestIDInContext(t.Context(), requestID))
		cancel()
		result, runErr := factory.run(ctx, toolRequest{
			Problem:   "PROBLEM-MARKER",
			Candidate: "CANDIDATE-MARKER",
			Mode:      modeVerify,
		})
		require.Error(t, runErr)
		assert.Empty(t, string(result.Status))

		entry := requireConfigSolverFailureEntry(t, logs)
		fields := entry.ContextMap()
		assert.Equal(t, "verify", fields["stage"])
		assert.Equal(t, "verify", fields["mode"])
		assert.Equal(t, "cancellation", fields["error_category"])
		assert.Equal(t, requestID, fields["request_id"])
		assert.Equal(t, int64(13), fields["chat_id"])
		assertLogRecordsExclude(t, logs, "PROBLEM-MARKER", "CANDIDATE-MARKER", "context canceled")
	})
}
