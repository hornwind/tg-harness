package aletheia

import (
	"context"
	"fmt"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

var testBackendSeq atomic.Int64

func uniqueBackendName() string {
	return fmt.Sprintf("aletheia-test-%d", testBackendSeq.Add(1))
}

func registerBackend(t *testing.T, name string, contextLength, maxTokens int, available, withLLM bool) *core.Backend {
	t.Helper()
	cfg := config.ModelConfig{
		Name:          name,
		Model:         "test-model",
		URL:           "http://127.0.0.1:0/v1",
		APIKey:        "test",
		ContextLength: contextLength,
		MaxTokens:     maxTokens,
	}
	var client *openai.LLM
	if withLLM {
		var err error
		client, err = openai.New(
			openai.WithToken("test"),
			openai.WithModel("test-model"),
			openai.WithBaseURL("http://127.0.0.1:0/v1"),
		)
		if err != nil {
			t.Fatalf("create offline model client: %v", err)
		}
	}
	registry := core.GetBackendRegistry()
	if err := registry.RegisterBackend(name, cfg, available, models.ModelPurposeDefault, client); err != nil {
		t.Fatalf("register backend %q: %v", name, err)
	}
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })
	backend, err := registry.GetBackend(name)
	if err != nil {
		t.Fatalf("get backend %q: %v", name, err)
	}
	return backend
}

func registerTestBackend(t *testing.T) *core.Backend {
	t.Helper()
	return registerBackend(t, uniqueBackendName(), 20000, 1000, true, true)
}

func registerSizedBackend(t *testing.T, contextLength, maxTokens int, available bool) *core.Backend {
	t.Helper()
	return registerBackend(t, uniqueBackendName(), contextLength, maxTokens, available, true)
}

func registerClientlessBackend(t *testing.T) *core.Backend {
	t.Helper()
	return registerBackend(t, uniqueBackendName(), 20000, 0, true, false)
}

type testEnv struct {
	deps       Dependencies
	backend    *core.Backend
	registry   *core.BackendRegistry
	pool       *agentpool.AgentPool
	compaction config.CompactionConfig
}

func newTestEnv(t *testing.T) testEnv {
	t.Helper()
	backend := registerTestBackend(t)
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	t.Cleanup(pool.StopAndWait)
	compaction := config.CompactionConfig{
		Enabled:           false,
		LeafEnabled:       false,
		TargetRatio:       0.5,
		TriggerRatio:      0.75,
		GenerationReserve: 1000,
		ArchiveDir:        t.TempDir(),
	}
	deps := Dependencies{
		Backend:    backend,
		Registry:   core.GetBackendRegistry(),
		Pool:       pool,
		Compaction: compaction,
	}
	return testEnv{
		deps:       deps,
		backend:    backend,
		registry:   deps.Registry,
		pool:       pool,
		compaction: compaction,
	}
}

func assertRoleBackends(t *testing.T, s *Solver, wantGen, wantVer, wantRev *core.Backend) {
	t.Helper()
	roles := []struct {
		id      roleID
		backend *core.Backend
	}{
		{roleGenerator, wantGen},
		{roleVerifier, wantVer},
		{roleReviser, wantRev},
	}
	for _, role := range roles {
		got, err := s.cfg.forRole(role.id)
		if err != nil {
			t.Fatalf("forRole %s: %v", role.id, err)
		}
		if got.backend != role.backend {
			t.Errorf("%s backend = %p, want %p", role.id, got.backend, role.backend)
		}
	}
}

type roleConfigSnapshot struct {
	backend   *core.Backend
	prompt    RolePrompt
	catalog   string
	toolNames []string
	executor  any
}

type solverConfigSnapshot struct {
	retries             int
	instructions        string
	graphOptionPointers []uintptr
	generator           roleConfigSnapshot
	verifier            roleConfigSnapshot
	reviser             roleConfigSnapshot
}

func snapshotRole(role resolvedRole) roleConfigSnapshot {
	names := make([]string, len(role.tools.Tools))
	for i, tool := range role.tools.Tools {
		names[i] = tool.Function.Name
	}
	return roleConfigSnapshot{
		backend:   role.backend,
		prompt:    role.prompt,
		catalog:   role.tools.Catalog,
		toolNames: names,
		executor:  role.tools.Executor,
	}
}

func takeSolverSnapshot(s *Solver) solverConfigSnapshot {
	pointers := make([]uintptr, len(s.cfg.graphOptions))
	for i, opt := range s.cfg.graphOptions {
		if opt != nil {
			pointers[i] = reflect.ValueOf(opt).Pointer()
		}
	}
	return solverConfigSnapshot{
		retries:             s.cfg.maxValidationRetries,
		instructions:        s.cfg.instructions,
		graphOptionPointers: pointers,
		generator:           snapshotRole(s.cfg.generator),
		verifier:            snapshotRole(s.cfg.verifier),
		reviser:             snapshotRole(s.cfg.reviser),
	}
}

func assertZeroResult(t *testing.T, res Result) {
	t.Helper()
	if res.Status != "" || res.Candidate != nil || res.Verification != nil ||
		res.Explanation != "" || res.Steps != 0 || res.Usage != (Usage{}) || res.ObserverErrors != nil {
		t.Fatalf("expected zero Result, got %+v", res)
	}
}

func TestDependencyValidation(t *testing.T) {
	env := newTestEnv(t)

	modifyCompaction := func(deps Dependencies, mutate func(*config.CompactionConfig)) Dependencies {
		mutate(&deps.Compaction)
		return deps
	}
	withBackend := func(deps Dependencies, backend *core.Backend) Dependencies {
		deps.Backend = backend
		return deps
	}

	type depSetup struct {
		deps     Dependencies
		opts     []Option
		wantErr  bool
		checkErr func(t *testing.T, err error)
		check    func(t *testing.T, s *Solver)
	}
	type depCase struct {
		name  string
		build func(t *testing.T, env testEnv) depSetup
	}

	compactionErrCase := func(name string, mutate func(*config.CompactionConfig)) depCase {
		return depCase{
			name: name,
			build: func(*testing.T, testEnv) depSetup {
				return depSetup{
					deps:    modifyCompaction(env.deps, mutate),
					wantErr: true,
				}
			},
		}
	}

	cases := []depCase{
		{
			name: "missing base backend",
			build: func(*testing.T, testEnv) depSetup {
				return depSetup{deps: withBackend(env.deps, nil), wantErr: true}
			},
		},
		{
			name: "missing registry",
			build: func(*testing.T, testEnv) depSetup {
				deps := env.deps
				deps.Registry = nil
				return depSetup{deps: deps, wantErr: true}
			},
		},
		{
			name: "missing pool",
			build: func(*testing.T, testEnv) depSetup {
				deps := env.deps
				deps.Pool = nil
				return depSetup{deps: deps, wantErr: true}
			},
		},
		{
			name: "base backend without model client",
			build: func(t *testing.T, _ testEnv) depSetup {
				clientless := registerClientlessBackend(t)
				return depSetup{
					deps:    withBackend(env.deps, clientless),
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "base backend") || !strings.Contains(err.Error(), "model client") {
							t.Errorf("error = %v, want base backend model client error", err)
						}
					},
				}
			},
		},
		{
			name: "unavailable backend accepted",
			build: func(t *testing.T, _ testEnv) depSetup {
				unavailable := registerSizedBackend(t, 20000, 1000, false)
				deps := withBackend(env.deps, unavailable)
				return depSetup{
					deps: deps,
					check: func(t *testing.T, s *Solver) {
						assertRoleBackends(t, s, unavailable, unavailable, unavailable)
						if unavailable.IsAvailable() {
							t.Error("setup backend unexpectedly available")
						}
					},
				}
			},
		},
		{
			name: "base backend blank name",
			build: func(*testing.T, testEnv) depSetup {
				return depSetup{
					deps:    withBackend(env.deps, &core.Backend{}),
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "base backend") || !strings.Contains(err.Error(), "blank") {
							t.Errorf("error = %v, want blank base backend error", err)
						}
					},
				}
			},
		},
		{
			name: "context length zero",
			build: func(t *testing.T, _ testEnv) depSetup {
				backend := registerSizedBackend(t, 0, 1000, true)
				return depSetup{
					deps:    withBackend(env.deps, backend),
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "context length must be positive") {
							t.Errorf("error = %v, want context length error", err)
						}
					},
				}
			},
		},
		{
			name: "context length one",
			build: func(t *testing.T, _ testEnv) depSetup {
				backend := registerSizedBackend(t, 1, 1000, true)
				return depSetup{
					deps:    withBackend(env.deps, backend),
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "generator") || !strings.Contains(err.Error(), backend.GetName()) {
							t.Errorf("error = %v, want generator and backend name", err)
						}
					},
				}
			},
		},
		compactionErrCase("target ratio zero", func(c *config.CompactionConfig) { c.TargetRatio = 0 }),
		compactionErrCase("target ratio one", func(c *config.CompactionConfig) { c.TargetRatio = 1 }),
		compactionErrCase("target ratio above one", func(c *config.CompactionConfig) { c.TargetRatio = 1.2 }),
		compactionErrCase("trigger ratio zero", func(c *config.CompactionConfig) { c.TriggerRatio = 0 }),
		compactionErrCase("trigger ratio one", func(c *config.CompactionConfig) { c.TriggerRatio = 1 }),
		compactionErrCase("trigger ratio above one", func(c *config.CompactionConfig) { c.TriggerRatio = 1.5 }),
		compactionErrCase("target equals trigger", func(c *config.CompactionConfig) {
			c.TargetRatio = 0.75
			c.TriggerRatio = 0.75
		}),
		compactionErrCase("target above trigger", func(c *config.CompactionConfig) {
			c.TargetRatio = 0.8
			c.TriggerRatio = 0.7
		}),
		compactionErrCase("target ratio NaN", func(c *config.CompactionConfig) { c.TargetRatio = math.NaN() }),
		compactionErrCase("trigger ratio NaN", func(c *config.CompactionConfig) { c.TriggerRatio = math.NaN() }),
		compactionErrCase("target ratio Inf", func(c *config.CompactionConfig) { c.TargetRatio = math.Inf(1) }),
		compactionErrCase("trigger ratio Inf", func(c *config.CompactionConfig) { c.TriggerRatio = math.Inf(-1) }),
		compactionErrCase("negative generation reserve", func(c *config.CompactionConfig) { c.GenerationReserve = -1 }),
		compactionErrCase("explicit reserve too large", func(c *config.CompactionConfig) { c.GenerationReserve = 15000 }),
		{
			name: "automatic reserve correction accepted",
			build: func(t *testing.T, _ testEnv) depSetup {
				backend := registerSizedBackend(t, 20000, 15000, true)
				deps := withBackend(env.deps, backend)
				deps.Compaction.GenerationReserve = 0
				return depSetup{
					deps: deps,
					check: func(t *testing.T, s *Solver) {
						assertRoleBackends(t, s, backend, backend, backend)
					},
				}
			},
		},
		{
			name: "blank archive directory",
			build: func(*testing.T, testEnv) depSetup {
				deps := modifyCompaction(env.deps, func(c *config.CompactionConfig) { c.ArchiveDir = "" })
				return depSetup{
					deps:    deps,
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "archive") {
							t.Errorf("error = %v, want archive error", err)
						}
					},
				}
			},
		},
		{
			name: "whitespace archive directory",
			build: func(*testing.T, testEnv) depSetup {
				deps := modifyCompaction(env.deps, func(c *config.CompactionConfig) { c.ArchiveDir = " \t\n " })
				return depSetup{
					deps:    deps,
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "archive") {
							t.Errorf("error = %v, want archive error", err)
						}
					},
				}
			},
		},
		{
			name: "compaction flags false false accepted",
			build: func(*testing.T, testEnv) depSetup {
				deps := modifyCompaction(env.deps, func(c *config.CompactionConfig) {
					c.Enabled = false
					c.LeafEnabled = false
				})
				return depSetup{
					deps:  deps,
					check: func(t *testing.T, s *Solver) { assertRoleBackends(t, s, env.backend, env.backend, env.backend) },
				}
			},
		},
		{
			name: "compaction enabled flag accepted",
			build: func(*testing.T, testEnv) depSetup {
				deps := modifyCompaction(env.deps, func(c *config.CompactionConfig) { c.Enabled = true })
				return depSetup{deps: deps}
			},
		},
		{
			name: "compaction leaf flag accepted",
			build: func(*testing.T, testEnv) depSetup {
				deps := modifyCompaction(env.deps, func(c *config.CompactionConfig) { c.LeafEnabled = true })
				return depSetup{deps: deps}
			},
		},
		{
			name: "compaction both flags accepted",
			build: func(*testing.T, testEnv) depSetup {
				deps := modifyCompaction(env.deps, func(c *config.CompactionConfig) {
					c.Enabled = true
					c.LeafEnabled = true
				})
				return depSetup{deps: deps}
			},
		},
		{
			name: "omitted overrides inherit base backend",
			build: func(*testing.T, testEnv) depSetup {
				return depSetup{
					deps:  env.deps,
					check: func(t *testing.T, s *Solver) { assertRoleBackends(t, s, env.backend, env.backend, env.backend) },
				}
			},
		},
		{
			name: "verifier and reviser overrides",
			build: func(t *testing.T, _ testEnv) depSetup {
				verifier := registerTestBackend(t)
				reviser := registerTestBackend(t)
				return depSetup{
					deps: env.deps,
					opts: []Option{WithVerifierBackend(verifier), WithReviserBackend(reviser)},
					check: func(t *testing.T, s *Solver) {
						assertRoleBackends(t, s, env.backend, verifier, reviser)
					},
				}
			},
		},
		{
			name: "all role overrides use supplied pointers",
			build: func(t *testing.T, _ testEnv) depSetup {
				generator := registerTestBackend(t)
				verifier := registerTestBackend(t)
				reviser := registerTestBackend(t)
				return depSetup{
					deps: env.deps,
					opts: []Option{
						WithGeneratorBackend(generator),
						WithVerifierBackend(verifier),
						WithReviserBackend(reviser),
					},
					check: func(t *testing.T, s *Solver) {
						assertRoleBackends(t, s, generator, verifier, reviser)
					},
				}
			},
		},
		{
			name: "override with small context names role and backend",
			build: func(t *testing.T, _ testEnv) depSetup {
				small := registerSizedBackend(t, 1, 1000, true)
				return depSetup{
					deps:    env.deps,
					opts:    []Option{WithVerifierBackend(small)},
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "verifier") || !strings.Contains(err.Error(), small.GetName()) {
							t.Errorf("error = %v, want verifier and backend name", err)
						}
					},
				}
			},
		},
		{
			name: "override with nil model client rejected",
			build: func(t *testing.T, _ testEnv) depSetup {
				clientless := registerClientlessBackend(t)
				return depSetup{
					deps:    env.deps,
					opts:    []Option{WithReviserBackend(clientless)},
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "reviser") || !strings.Contains(err.Error(), "model client") {
							t.Errorf("error = %v, want reviser model client error", err)
						}
					},
				}
			},
		},
		{
			name: "explicit nil generator override rejected",
			build: func(*testing.T, testEnv) depSetup {
				return depSetup{
					deps:    env.deps,
					opts:    []Option{WithGeneratorBackend(nil)},
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "generator") || !strings.Contains(err.Error(), "nil") {
							t.Errorf("error = %v, want generator nil override error", err)
						}
					},
				}
			},
		},
		{
			name: "explicit nil verifier override rejected",
			build: func(*testing.T, testEnv) depSetup {
				return depSetup{
					deps:    env.deps,
					opts:    []Option{WithVerifierBackend(nil)},
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "verifier") || !strings.Contains(err.Error(), "nil") {
							t.Errorf("error = %v, want verifier nil override error", err)
						}
					},
				}
			},
		},
		{
			name: "explicit nil reviser override rejected",
			build: func(*testing.T, testEnv) depSetup {
				return depSetup{
					deps:    env.deps,
					opts:    []Option{WithReviserBackend(nil)},
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "reviser") || !strings.Contains(err.Error(), "nil") {
							t.Errorf("error = %v, want reviser nil override error", err)
						}
					},
				}
			},
		},
		{
			name: "invalid base rejected when all roles override",
			build: func(t *testing.T, _ testEnv) depSetup {
				clientless := registerClientlessBackend(t)
				generator := registerTestBackend(t)
				verifier := registerTestBackend(t)
				reviser := registerTestBackend(t)
				return depSetup{
					deps: withBackend(env.deps, clientless),
					opts: []Option{
						WithGeneratorBackend(generator),
						WithVerifierBackend(verifier),
						WithReviserBackend(reviser),
					},
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "base backend") {
							t.Errorf("error = %v, want base backend error", err)
						}
					},
				}
			},
		},
		{
			name: "blank base rejected when all roles override",
			build: func(t *testing.T, _ testEnv) depSetup {
				generator := registerTestBackend(t)
				verifier := registerTestBackend(t)
				reviser := registerTestBackend(t)
				return depSetup{
					deps: withBackend(env.deps, &core.Backend{}),
					opts: []Option{
						WithGeneratorBackend(generator),
						WithVerifierBackend(verifier),
						WithReviserBackend(reviser),
					},
					wantErr: true,
					checkErr: func(t *testing.T, err error) {
						if !strings.Contains(err.Error(), "base backend") || !strings.Contains(err.Error(), "blank") {
							t.Errorf("error = %v, want blank base backend error", err)
						}
					},
				}
			},
		},
		{
			name: "zero compaction config rejected",
			build: func(*testing.T, testEnv) depSetup {
				deps := env.deps
				deps.Compaction = config.CompactionConfig{}
				return depSetup{deps: deps, wantErr: true}
			},
		},
		{
			name: "compaction config without ratios rejected",
			build: func(t *testing.T, _ testEnv) depSetup {
				deps := env.deps
				deps.Compaction = config.CompactionConfig{ArchiveDir: t.TempDir()}
				return depSetup{deps: deps, wantErr: true}
			},
		},
		{
			name: "relative archive directory accepted",
			build: func(*testing.T, testEnv) depSetup {
				deps := modifyCompaction(env.deps, func(c *config.CompactionConfig) { c.ArchiveDir = "relative/archive" })
				return depSetup{
					deps: deps,
					check: func(t *testing.T, s *Solver) {
						if s.deps.Compaction.ArchiveDir != "relative/archive" {
							t.Errorf("archive dir = %q, want relative/archive", s.deps.Compaction.ArchiveDir)
						}
					},
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			setup := tc.build(t, env)
			solver, err := New(setup.deps, setup.opts...)
			if setup.wantErr {
				if err == nil {
					t.Fatal("New accepted invalid dependencies")
				}
				if setup.checkErr != nil {
					setup.checkErr(t, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			if setup.check != nil {
				setup.check(t, solver)
			}
		})
	}
}

func TestValidateBackend(t *testing.T) {
	env := newTestEnv(t)
	clientless := registerClientlessBackend(t)
	cases := []struct {
		name    string
		backend *core.Backend
		wantErr bool
		wantMsg string
	}{
		{"nil backend", nil, true, "nil"},
		{"blank name", &core.Backend{}, true, "name"},
		{"nil model client", clientless, true, "model client"},
		{"valid backend", env.backend, false, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateBackend(tc.backend)
			if tc.wantErr {
				if err == nil {
					t.Fatal("validateBackend accepted invalid backend")
				}
				if !strings.Contains(err.Error(), tc.wantMsg) {
					t.Errorf("error = %v, want substring %q", err, tc.wantMsg)
				}
				return
			}
			if err != nil {
				t.Fatalf("validateBackend: %v", err)
			}
		})
	}
}

func TestNewAndEntryPointsHaveNoSideEffects(t *testing.T) {
	env := newTestEnv(t)
	unrelated := registerTestBackend(t)
	defaultBackend := registerBackend(t, "default", 20000, 1000, true, true)
	originalCompaction := env.deps.Compaction
	archiveDir := env.compaction.ArchiveDir

	registryBefore := env.registry.OrderedBackends()
	healthBefore := env.backend.GetHealthStatus()
	lastCheckBefore := env.backend.GetLastHealthCheck()
	availableBefore := env.backend.IsAvailable()
	failuresBefore := env.backend.GetConsecutiveFailures()
	poolBefore := env.pool.Stats()

	if entries, err := os.ReadDir(env.compaction.ArchiveDir); err != nil || len(entries) != 0 {
		t.Fatalf("archive dir before New: entries=%d err=%v", len(entries), err)
	}

	solver, err := New(env.deps)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	assertRoleBackends(t, solver, env.backend, env.backend, env.backend)
	if solver.cfg.generator.backend == unrelated || solver.cfg.generator.backend == defaultBackend {
		t.Fatal("solver used an unrelated registry backend")
	}
	if solver.deps.Compaction != originalCompaction {
		t.Error("solver compaction config differs from supplied value")
	}

	assertNoSideEffects := func(label string) {
		t.Helper()
		if after := env.registry.OrderedBackends(); !slices.Equal(after, registryBefore) {
			t.Errorf("%s: registry entries changed", label)
		}
		if after := env.backend.GetHealthStatus(); after != healthBefore {
			t.Errorf("%s: health status changed from %+v to %+v", label, healthBefore, after)
		}
		if after := env.backend.GetLastHealthCheck(); !after.Equal(lastCheckBefore) {
			t.Errorf("%s: last health check changed", label)
		}
		if after := env.backend.IsAvailable(); after != availableBefore {
			t.Errorf("%s: availability changed", label)
		}
		if after := env.backend.GetConsecutiveFailures(); after != failuresBefore {
			t.Errorf("%s: consecutive failures changed", label)
		}
		if after := env.pool.Stats(); after != poolBefore {
			t.Errorf("%s: pool stats changed from %+v to %+v", label, poolBefore, after)
		}
		if entries, err := os.ReadDir(archiveDir); err != nil || len(entries) != 0 {
			t.Errorf("%s: archive dir entries=%d err=%v", label, len(entries), err)
		}
	}
	assertNoSideEffects("after New")

	env.deps.Compaction.ArchiveDir = "mutated"
	env.compaction.ArchiveDir = "mutated"
	if solver.deps.Compaction != originalCompaction {
		t.Error("solver compaction config changed after caller mutation")
	}

	cfgBefore := takeSolverSnapshot(solver)
	invalidReq := Request{Problem: " \t\n "}
	var nilCtx context.Context
	if res, err := solver.Solve(nilCtx, Request{Problem: "solve"}); err == nil {
		t.Error("Solve nil context returned nil error")
	} else {
		assertZeroResult(t, res)
	}
	if res, err := solver.Verify(t.Context(), invalidReq); err == nil {
		t.Error("Verify blank problem returned nil error")
	} else {
		assertZeroResult(t, res)
	}
	if res, err := solver.Solve(t.Context(), Request{Problem: "p", Candidate: &Candidate{Content: "  "}}); err == nil {
		t.Error("Solve blank candidate returned nil error")
	} else {
		assertZeroResult(t, res)
	}
	if res, err := solver.Verify(t.Context(), Request{Problem: "p"}); err == nil {
		t.Error("Verify missing candidate returned nil error")
	} else {
		assertZeroResult(t, res)
	}
	if after := takeSolverSnapshot(solver); !reflect.DeepEqual(cfgBefore, after) {
		t.Error("solver configuration changed after invalid entry calls")
	}
	assertNoSideEffects("after invalid entry calls")
}

func complexTextRequest() Request {
	return Request{
		Problem:   "  Solve x^2 + y^2 = z^2\n\twith {\"a\": 1} and func f() { return 1 }\n",
		Context:   "\n  context: [1, 2, 3]\n\t",
		Criteria:  "{\n  \"strict\": true\n}\n",
		Candidate: &Candidate{Content: "  candidate: [1, 2, 3]\n"},
	}
}

func TestValidateRequest(t *testing.T) {
	ctx := t.Context()

	type requestCase struct {
		name       string
		ctx        context.Context
		req        Request
		verifyOnly bool
		wantErr    bool
		check      func(t *testing.T, got Request, req Request)
	}

	checkExact := func(t *testing.T, got Request, req Request) {
		t.Helper()
		if got.Problem != req.Problem || got.Context != req.Context || got.Criteria != req.Criteria {
			t.Errorf("text fields changed: got %+v, want %+v", got, req)
		}
		if req.Candidate == nil {
			if got.Candidate != nil {
				t.Errorf("candidate = %+v, want nil", got.Candidate)
			}
			return
		}
		if got.Candidate == nil || got.Candidate.Content != req.Candidate.Content {
			t.Errorf("candidate = %+v, want content %q", got.Candidate, req.Candidate.Content)
		}
	}

	cases := []requestCase{
		{"nil context solve", nil, Request{Problem: "p"}, false, true, nil},
		{"nil context verify", nil, Request{Problem: "p", Candidate: &Candidate{Content: "a"}}, true, true, nil},
		{"blank problem solve", ctx, Request{Problem: ""}, false, true, nil},
		{"whitespace problem solve", ctx, Request{Problem: " \n\t "}, false, true, nil},
		{"blank problem verify", ctx, Request{Problem: "", Candidate: &Candidate{Content: "a"}}, true, true, nil},
		{"whitespace problem verify", ctx, Request{Problem: "  ", Candidate: &Candidate{Content: "a"}}, true, true, nil},
		{"solve nil candidate", ctx, Request{Problem: "p"}, false, false, checkExact},
		{"solve blank candidate", ctx, Request{Problem: "p", Candidate: &Candidate{Content: ""}}, false, true, nil},
		{"solve whitespace candidate", ctx, Request{Problem: "p", Candidate: &Candidate{Content: " \n\t "}}, false, true, nil},
		{"verify nil candidate", ctx, Request{Problem: "p"}, true, true, nil},
		{"verify blank candidate", ctx, Request{Problem: "p", Candidate: &Candidate{Content: ""}}, true, true, nil},
		{"verify whitespace candidate", ctx, Request{Problem: "p", Candidate: &Candidate{Content: " \n\t "}}, true, true, nil},
		{"solve valid candidate", ctx, Request{Problem: "p", Context: "ctx", Criteria: "crit", Candidate: &Candidate{Content: "answer"}}, false, false, checkExact},
		{"verify valid candidate", ctx, Request{Problem: "p", Context: "ctx", Criteria: "crit", Candidate: &Candidate{Content: "answer"}}, true, false, checkExact},
		{"optional context and criteria empty", ctx, Request{Problem: "p", Context: "", Criteria: ""}, false, false, checkExact},
		{"whitespace context and criteria preserved", ctx, Request{Problem: "p", Context: "  ", Criteria: "\n", Candidate: &Candidate{Content: "a"}}, true, false, checkExact},
		{"complex text preserved solve", ctx, complexTextRequest(), false, false, checkExact},
		{"complex text preserved verify", ctx, complexTextRequest(), true, false, checkExact},
		{"candidate surrounding whitespace preserved", ctx, Request{Problem: "p", Candidate: &Candidate{Content: "  answer  \n"}}, true, false, checkExact},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := validateRequest(tc.ctx, tc.req, tc.verifyOnly)
			if tc.wantErr {
				if err == nil {
					t.Fatal("validateRequest accepted invalid request")
				}
				if !reflect.DeepEqual(got, Request{}) {
					t.Errorf("error returned non-zero Request: %+v", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("validateRequest: %v", err)
			}
			if tc.req.Candidate != nil {
				if got.Candidate == nil {
					t.Fatal("candidate was dropped")
				}
				if got.Candidate == tc.req.Candidate {
					t.Fatal("candidate pointer was aliased")
				}
			}
			if tc.check != nil {
				tc.check(t, got, tc.req)
			}
		})
	}
}

func TestValidateRequestCopiesCandidate(t *testing.T) {
	original := &Candidate{Content: "  answer  \n"}
	req := Request{Problem: "p", Context: "ctx", Criteria: "crit", Candidate: original}
	got, err := validateRequest(t.Context(), req, true)
	if err != nil {
		t.Fatalf("validateRequest: %v", err)
	}
	if original.Content != "  answer  \n" {
		t.Fatalf("validateRequest mutated caller candidate: %q", original.Content)
	}
	if got.Candidate == original {
		t.Fatal("returned candidate aliases caller pointer")
	}
	original.Content = "mutated"
	if got.Candidate.Content != "  answer  \n" {
		t.Fatalf("returned candidate changed after caller mutation: %q", got.Candidate.Content)
	}
}

func TestEntryPointsValidateBeforeWork(t *testing.T) {
	env := newTestEnv(t)
	solver, err := New(env.deps)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	cfgBefore := takeSolverSnapshot(solver)
	healthBefore := env.backend.GetHealthStatus()
	poolBefore := env.pool.Stats()

	validCandidate := &Candidate{Content: "answer"}
	validReq := Request{Problem: "solve", Candidate: validCandidate}
	generateReq := Request{Problem: "generate"}
	ctx := t.Context()
	var nilCtx context.Context

	type entryCase struct {
		name string
		call func(t *testing.T) (Result, error)
	}
	cases := []entryCase{
		{"solve nil context", func(*testing.T) (Result, error) { return solver.Solve(nilCtx, generateReq) }},
		{"verify nil context", func(*testing.T) (Result, error) { return solver.Verify(nilCtx, validReq) }},
		{"solve blank problem", func(*testing.T) (Result, error) { return solver.Solve(ctx, Request{}) }},
		{"solve whitespace problem", func(*testing.T) (Result, error) { return solver.Solve(ctx, Request{Problem: " \t\n "}) }},
		{"verify blank problem", func(*testing.T) (Result, error) { return solver.Verify(ctx, Request{Candidate: validCandidate}) }},
		{"verify whitespace problem", func(*testing.T) (Result, error) {
			return solver.Verify(ctx, Request{Problem: "  ", Candidate: validCandidate})
		}},
		{"solve blank candidate", func(*testing.T) (Result, error) {
			return solver.Solve(ctx, Request{Problem: "p", Candidate: &Candidate{Content: ""}})
		}},
		{"solve whitespace candidate", func(*testing.T) (Result, error) {
			return solver.Solve(ctx, Request{Problem: "p", Candidate: &Candidate{Content: " \n\t "}})
		}},
		{"verify nil candidate", func(*testing.T) (Result, error) { return solver.Verify(ctx, Request{Problem: "p"}) }},
		{"verify blank candidate", func(*testing.T) (Result, error) {
			return solver.Verify(ctx, Request{Problem: "p", Candidate: &Candidate{Content: ""}})
		}},
		{"verify whitespace candidate", func(*testing.T) (Result, error) {
			return solver.Verify(ctx, Request{Problem: "p", Candidate: &Candidate{Content: " \n\t "}})
		}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, err := tc.call(t)
			assertZeroResult(t, res)
			if err == nil {
				t.Fatal("invalid input returned nil error")
			}
			if after := takeSolverSnapshot(solver); !reflect.DeepEqual(cfgBefore, after) {
				t.Error("solver configuration changed after invalid entry call")
			}
		})
	}

	if after := takeSolverSnapshot(solver); !reflect.DeepEqual(cfgBefore, after) {
		t.Error("solver configuration changed after repeated entry calls")
	}
	if after := env.backend.GetHealthStatus(); after != healthBefore {
		t.Errorf("health status changed after entry calls: %+v -> %+v", healthBefore, after)
	}
	if after := env.pool.Stats(); after != poolBefore {
		t.Errorf("pool stats changed after entry calls: %+v -> %+v", poolBefore, after)
	}
	if entries, err := os.ReadDir(env.compaction.ArchiveDir); err != nil || len(entries) != 0 {
		t.Errorf("archive dir entries=%d err=%v, want empty", len(entries), err)
	}
}
