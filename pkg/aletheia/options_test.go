package aletheia

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/big"
	"reflect"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

type stubExecutor struct {
	calls atomic.Int64
}

func (e *stubExecutor) ProcessToolCall(context.Context, llms.ToolCall) (interface{}, error) {
	e.calls.Add(1)
	return "ok", nil
}

func simpleTool(name string) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: fmt.Sprintf("tool %s", name),
			Parameters:  map[string]any{"type": "object"},
		},
	}
}

func toolNames(tools []llms.Tool) []string {
	names := make([]string, len(tools))
	for i, tool := range tools {
		names[i] = tool.Function.Name
	}
	return names
}

func TestOptionsOrderingAndDefaults(t *testing.T) {
	env := newTestEnv(t)
	if got := defaultSettings().maxValidationRetries; got != 2 {
		t.Fatalf("defaultSettings().maxValidationRetries = %d, want 2", got)
	}

	b1 := registerTestBackend(t)
	b2 := registerTestBackend(t)
	small := registerSizedBackend(t, 1, 1000, true)
	sentinel := errors.New("option failure")
	failing := func(*settings) error { return sentinel }

	cases := []struct {
		name     string
		opts     []Option
		wantErr  bool
		checkErr func(t *testing.T, err error)
		check    func(t *testing.T, s *Solver)
	}{
		{
			name: "no options uses defaults",
			check: func(t *testing.T, s *Solver) {
				if s.cfg.maxValidationRetries != 2 {
					t.Errorf("maxValidationRetries = %d, want 2", s.cfg.maxValidationRetries)
				}
				if len(s.cfg.graphOptions) != 0 {
					t.Errorf("graphOptions length = %d, want 0", len(s.cfg.graphOptions))
				}
				if s.cfg.instructions != "" {
					t.Errorf("instructions = %q, want empty", s.cfg.instructions)
				}
			},
		},
		{
			name: "zero retries accepted",
			opts: []Option{WithMaxValidationRetries(0)},
			check: func(t *testing.T, s *Solver) {
				if s.cfg.maxValidationRetries != 0 {
					t.Errorf("maxValidationRetries = %d, want 0", s.cfg.maxValidationRetries)
				}
			},
		},
		{
			name: "last retries wins",
			opts: []Option{WithMaxValidationRetries(3), WithMaxValidationRetries(1)},
			check: func(t *testing.T, s *Solver) {
				if s.cfg.maxValidationRetries != 1 {
					t.Errorf("maxValidationRetries = %d, want 1", s.cfg.maxValidationRetries)
				}
			},
		},
		{
			name:    "negative retries rejected",
			opts:    []Option{WithMaxValidationRetries(-1)},
			wantErr: true,
		},
		{
			name:    "negative final retries rejected",
			opts:    []Option{WithMaxValidationRetries(2), WithMaxValidationRetries(-3)},
			wantErr: true,
		},
		{
			name:    "nil option rejected",
			opts:    []Option{WithMaxValidationRetries(1), nil},
			wantErr: true,
		},
		{
			name:    "option error preserves identity",
			opts:    []Option{WithMaxValidationRetries(1), failing},
			wantErr: true,
			checkErr: func(t *testing.T, err error) {
				if !errors.Is(err, sentinel) {
					t.Errorf("error %v does not wrap sentinel", err)
				}
			},
		},
		{
			name: "instructions last wins",
			opts: []Option{WithInstructions("a"), WithInstructions("b")},
			check: func(t *testing.T, s *Solver) {
				if s.cfg.instructions != "b" {
					t.Errorf("instructions = %q, want b", s.cfg.instructions)
				}
			},
		},
		{
			name: "instructions cleared by last value",
			opts: []Option{WithInstructions("a"), WithInstructions("")},
			check: func(t *testing.T, s *Solver) {
				if s.cfg.instructions != "" {
					t.Errorf("instructions = %q, want empty", s.cfg.instructions)
				}
			},
		},
		{
			name: "role prompts last wins",
			opts: []Option{
				WithGeneratorPrompt(RolePrompt{Base: "base-a", Instructions: "inst-a"}),
				WithGeneratorPrompt(RolePrompt{Base: "base-b", Instructions: "inst-b"}),
				WithVerifierPrompt(RolePrompt{Base: "verify-base", Instructions: "verify-inst"}),
				WithReviserPrompt(RolePrompt{Base: "revise-base", Instructions: "revise-inst"}),
			},
			check: func(t *testing.T, s *Solver) {
				gen, err := s.cfg.forRole(roleGenerator)
				if err != nil {
					t.Fatalf("forRole generator: %v", err)
				}
				if gen.prompt != (RolePrompt{Base: "base-b", Instructions: "inst-b"}) {
					t.Errorf("generator prompt = %+v", gen.prompt)
				}
				ver, err := s.cfg.forRole(roleVerifier)
				if err != nil {
					t.Fatalf("forRole verifier: %v", err)
				}
				if ver.prompt != (RolePrompt{Base: "verify-base", Instructions: "verify-inst"}) {
					t.Errorf("verifier prompt = %+v", ver.prompt)
				}
				rev, err := s.cfg.forRole(roleReviser)
				if err != nil {
					t.Fatalf("forRole reviser: %v", err)
				}
				if rev.prompt != (RolePrompt{Base: "revise-base", Instructions: "revise-inst"}) {
					t.Errorf("reviser prompt = %+v", rev.prompt)
				}
			},
		},
		{
			name: "backend override last wins",
			opts: []Option{WithVerifierBackend(b1), WithVerifierBackend(b2)},
			check: func(t *testing.T, s *Solver) {
				ver, err := s.cfg.forRole(roleVerifier)
				if err != nil {
					t.Fatalf("forRole verifier: %v", err)
				}
				if ver.backend != b2 {
					t.Errorf("verifier backend = %p, want %p", ver.backend, b2)
				}
				gen, err := s.cfg.forRole(roleGenerator)
				if err != nil {
					t.Fatalf("forRole generator: %v", err)
				}
				if gen.backend != env.backend {
					t.Errorf("generator backend = %p, want base %p", gen.backend, env.backend)
				}
			},
		},
		{
			name: "nil then valid backend override succeeds",
			opts: []Option{WithVerifierBackend(nil), WithVerifierBackend(b1)},
			check: func(t *testing.T, s *Solver) {
				ver, err := s.cfg.forRole(roleVerifier)
				if err != nil {
					t.Fatalf("forRole verifier: %v", err)
				}
				if ver.backend != b1 {
					t.Errorf("verifier backend = %p, want %p", ver.backend, b1)
				}
			},
		},
		{
			name:    "valid then nil backend override fails",
			opts:    []Option{WithVerifierBackend(b1), WithVerifierBackend(nil)},
			wantErr: true,
		},
		{
			name: "invalid backend override superseded by valid",
			opts: []Option{WithVerifierBackend(small), WithVerifierBackend(b2)},
			check: func(t *testing.T, s *Solver) {
				ver, err := s.cfg.forRole(roleVerifier)
				if err != nil {
					t.Fatalf("forRole verifier: %v", err)
				}
				if ver.backend != b2 {
					t.Errorf("verifier backend = %p, want %p", ver.backend, b2)
				}
			},
		},
		{
			name: "toolset last wins",
			opts: []Option{
				WithGeneratorTools(Toolset{Tools: []llms.Tool{simpleTool("first")}, Executor: &stubExecutor{}}),
				WithGeneratorTools(Toolset{Tools: []llms.Tool{simpleTool("second")}, Executor: &stubExecutor{}}),
			},
			check: func(t *testing.T, s *Solver) {
				gen, err := s.cfg.forRole(roleGenerator)
				if err != nil {
					t.Fatalf("forRole generator: %v", err)
				}
				if got := toolNames(gen.tools.Tools); !slices.Equal(got, []string{"second"}) {
					t.Errorf("generator tools = %v, want [second]", got)
				}
			},
		},
		{
			name: "malformed then valid toolset succeeds",
			opts: []Option{
				WithReviserTools(Toolset{Tools: []llms.Tool{simpleTool("bad")}}),
				WithReviserTools(Toolset{Tools: []llms.Tool{simpleTool("good")}, Executor: &stubExecutor{}}),
			},
			check: func(t *testing.T, s *Solver) {
				rev, err := s.cfg.forRole(roleReviser)
				if err != nil {
					t.Fatalf("forRole reviser: %v", err)
				}
				if got := toolNames(rev.tools.Tools); !slices.Equal(got, []string{"good"}) {
					t.Errorf("reviser tools = %v, want [good]", got)
				}
				if rev.tools.Executor == nil {
					t.Error("reviser executor was dropped")
				}
			},
		},
		{
			name: "valid then malformed toolset fails",
			opts: []Option{
				WithReviserTools(Toolset{Tools: []llms.Tool{simpleTool("good")}, Executor: &stubExecutor{}}),
				WithReviserTools(Toolset{Tools: []llms.Tool{simpleTool("bad")}}),
			},
			wantErr: true,
		},
		{
			name: "empty graph options accepted",
			opts: []Option{WithGraphOptions()},
			check: func(t *testing.T, s *Solver) {
				if len(s.cfg.graphOptions) != 0 {
					t.Errorf("graphOptions length = %d, want 0", len(s.cfg.graphOptions))
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			solver, err := New(env.deps, tc.opts...)
			if tc.wantErr {
				if err == nil {
					t.Fatal("New accepted invalid options")
				}
				if tc.checkErr != nil {
					tc.checkErr(t, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			if tc.check != nil {
				tc.check(t, solver)
			}
		})
	}

	t.Run("forRole unknown ID returns error", func(t *testing.T) {
		solver, err := New(env.deps)
		if err != nil {
			t.Fatalf("New: %v", err)
		}
		if _, err := solver.cfg.forRole(roleID("unknown")); err == nil {
			t.Fatal("forRole accepted unknown role")
		}
	})
}

type graphEventRecorder struct {
	entries []string
}

func (r *graphEventRecorder) observer(label string) graph.Observer {
	return func(_ context.Context, event graph.Event) {
		r.entries = append(r.entries, fmt.Sprintf("%s:%s:%s", label, event.Kind, event.Node))
	}
}

func compileGraphWithOptions(t *testing.T, opts []graph.CompileOption) *graph.Graph[struct{}] {
	t.Helper()
	builder := graph.NewBuilder[struct{}](graph.WithName("aletheia-options-test"))
	builder.AddNode("node", func(_ context.Context, state struct{}) (struct{}, error) {
		return state, nil
	})
	builder.AddEdge(graph.Start, "node")
	builder.AddEdge("node", graph.End)
	compiled, err := builder.Compile(opts...)
	if err != nil {
		t.Fatalf("compile test graph: %v", err)
	}
	return compiled
}

func expectedGraphEvents(labels []string) []string {
	events := []struct {
		kind graph.EventKind
		node graph.NodeID
	}{
		{graph.RunStarted, ""},
		{graph.Transition, graph.Start},
		{graph.NodeStarted, "node"},
		{graph.NodeFinished, "node"},
		{graph.Transition, "node"},
		{graph.RunFinished, "node"},
	}
	var want []string
	for _, event := range events {
		for _, label := range labels {
			want = append(want, fmt.Sprintf("%s:%s:%s", label, event.kind, event.node))
		}
	}
	return want
}

func TestGraphCompileOptionsAccumulateInOrder(t *testing.T) {
	env := newTestEnv(t)
	recorder := &graphEventRecorder{}
	obsA := recorder.observer("A")
	obsB := recorder.observer("B")

	solver, err := New(env.deps,
		WithGraphOptions(graph.WithDefaultObserver(obsA)),
		WithGraphOptions(graph.WithDefaultObserver(obsB), graph.WithDefaultObserver(obsA)),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if len(recorder.entries) != 0 {
		t.Fatalf("construction executed graph observers: %v", recorder.entries)
	}
	if len(solver.cfg.graphOptions) != 3 {
		t.Fatalf("graphOptions length = %d, want 3", len(solver.cfg.graphOptions))
	}

	compiled := compileGraphWithOptions(t, solver.cfg.graphOptions)
	if len(recorder.entries) != 0 {
		t.Fatalf("compilation executed graph observers: %v", recorder.entries)
	}
	if _, err := compiled.Run(t.Context(), struct{}{}); err != nil {
		t.Fatalf("run test graph: %v", err)
	}
	if want := expectedGraphEvents([]string{"A", "B", "A"}); !slices.Equal(recorder.entries, want) {
		t.Fatalf("observer entries = %v, want %v", recorder.entries, want)
	}
}

func TestGraphCompileOptionsCopyCallerSlice(t *testing.T) {
	env := newTestEnv(t)
	recA := &graphEventRecorder{}
	recB := &graphEventRecorder{}
	optA := graph.WithDefaultObserver(recA.observer("A"))
	optB := graph.WithDefaultObserver(recB.observer("B"))

	caller := []graph.CompileOption{optA}
	captured := WithGraphOptions(caller...)
	caller[0] = optB

	solver, err := New(env.deps, captured)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	compiled := compileGraphWithOptions(t, solver.cfg.graphOptions)
	if _, err := compiled.Run(t.Context(), struct{}{}); err != nil {
		t.Fatalf("run test graph: %v", err)
	}
	if want := expectedGraphEvents([]string{"A"}); !slices.Equal(recA.entries, want) {
		t.Fatalf("observer A entries = %v, want %v", recA.entries, want)
	}
	if len(recB.entries) != 0 {
		t.Fatalf("observer B entries = %v, want none", recB.entries)
	}
}

func TestGraphCompileOptionsReuseAcrossSolvers(t *testing.T) {
	env := newTestEnv(t)
	recA := &graphEventRecorder{}
	recB := &graphEventRecorder{}
	shared := WithGraphOptions(graph.WithDefaultObserver(recA.observer("A")))

	first, err := New(env.deps, shared)
	if err != nil {
		t.Fatalf("New first: %v", err)
	}
	second, err := New(env.deps, shared)
	if err != nil {
		t.Fatalf("New second: %v", err)
	}
	if len(first.cfg.graphOptions) != 1 || len(second.cfg.graphOptions) != 1 {
		t.Fatalf("graphOptions lengths = %d/%d, want 1/1", len(first.cfg.graphOptions), len(second.cfg.graphOptions))
	}
	if &first.cfg.graphOptions[0] == &second.cfg.graphOptions[0] {
		t.Fatal("solvers share graph option backing array")
	}

	first.cfg.graphOptions[0] = graph.WithDefaultObserver(recB.observer("B"))
	firstGraph := compileGraphWithOptions(t, first.cfg.graphOptions)
	secondGraph := compileGraphWithOptions(t, second.cfg.graphOptions)
	if _, err := firstGraph.Run(t.Context(), struct{}{}); err != nil {
		t.Fatalf("run first graph: %v", err)
	}
	if _, err := secondGraph.Run(t.Context(), struct{}{}); err != nil {
		t.Fatalf("run second graph: %v", err)
	}
	if _, err := secondGraph.Run(t.Context(), struct{}{}); err != nil {
		t.Fatalf("rerun second graph: %v", err)
	}

	if want := expectedGraphEvents([]string{"B"}); !slices.Equal(recB.entries, want) {
		t.Fatalf("observer B entries = %v, want %v", recB.entries, want)
	}
	wantA := append(expectedGraphEvents([]string{"A"}), expectedGraphEvents([]string{"A"})...)
	if !slices.Equal(recA.entries, wantA) {
		t.Fatalf("observer A entries = %v, want %v", recA.entries, wantA)
	}
}

func TestGraphCompileOptionsRejectInvalid(t *testing.T) {
	env := newTestEnv(t)
	cases := []struct {
		name string
		opt  Option
	}{
		{"nil compile option", WithGraphOptions(nil)},
		{"zero default steps", WithGraphOptions(graph.WithDefaultMaxSteps(0))},
		{"negative default steps", WithGraphOptions(graph.WithDefaultMaxSteps(-1))},
		{"nil default observer", WithGraphOptions(graph.WithDefaultObserver(nil))},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(env.deps, tc.opt)
			if err == nil {
				t.Fatal("New accepted invalid graph option")
			}
			compErr, ok := errors.AsType[*graph.CompilationError](err)
			if !ok {
				t.Fatalf("error %v does not wrap *graph.CompilationError", err)
			}
			if compErr == nil {
				t.Fatal("errors.AsType returned nil compilation error")
			}
		})
	}
}

func TestToolsetValidation(t *testing.T) {
	env := newTestEnv(t)

	type toolsetCase struct {
		name    string
		build   func(t *testing.T) (Toolset, *atomic.Int64)
		wantErr bool
		check   func(t *testing.T, frozen Toolset)
	}

	assertAbsent := func(t *testing.T, frozen Toolset) {
		t.Helper()
		if frozen.Tools != nil || frozen.Executor != nil || frozen.Catalog != "" {
			t.Errorf("frozen toolset = %+v, want absent", frozen)
		}
	}

	cases := []toolsetCase{
		{
			name:  "zero toolset",
			build: func(*testing.T) (Toolset, *atomic.Int64) { return Toolset{}, nil },
			check: assertAbsent,
		},
		{
			name: "empty tools drop executor",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Executor: exec}, &exec.calls
			},
			check: assertAbsent,
		},
		{
			name: "empty tools with whitespace catalog normalize absent",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Executor: exec, Catalog: " \t\n "}, &exec.calls
			},
			check: assertAbsent,
		},
		{
			name: "empty tools with catalog rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				return Toolset{Catalog: "catalog"}, nil
			},
			wantErr: true,
		},
		{
			name: "empty tools with executor and catalog rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Executor: exec, Catalog: "catalog"}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "tools with nil executor rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				return Toolset{Tools: []llms.Tool{simpleTool("alpha")}}, nil
			},
			wantErr: true,
		},
		{
			name: "tools with typed nil executor rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				var typedNil *stubExecutor
				return Toolset{Tools: []llms.Tool{simpleTool("alpha")}, Executor: typedNil}, nil
			},
			wantErr: true,
		},
		{
			name: "tool with nil function rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{{Type: "function"}}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "tool type function accepted",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("alpha")}, Executor: exec}, &exec.calls
			},
			check: func(t *testing.T, frozen Toolset) {
				if len(frozen.Tools) != 1 || frozen.Tools[0].Type != "function" {
					t.Errorf("frozen tools = %+v", frozen.Tools)
				}
			},
		},
		{
			name: "tool type empty rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				tool := simpleTool("alpha")
				tool.Type = ""
				return Toolset{Tools: []llms.Tool{tool}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "tool type tool rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				tool := simpleTool("alpha")
				tool.Type = "tool"
				return Toolset{Tools: []llms.Tool{tool}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "tool type unknown rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				tool := simpleTool("alpha")
				tool.Type = "custom"
				return Toolset{Tools: []llms.Tool{tool}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "blank tool name rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("")}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "whitespace-only tool name rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("   \t")}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "surrounding whitespace tool name rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool(" alpha ")}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "internal whitespace tool name rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("al pha")}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "duplicate exact name rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("dup"), simpleTool("dup")}, Executor: exec}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "tools without catalog preserve order",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("zeta"), simpleTool("alpha"), simpleTool("middle")}, Executor: exec}, &exec.calls
			},
			check: func(t *testing.T, frozen Toolset) {
				if got := toolNames(frozen.Tools); !slices.Equal(got, []string{"zeta", "alpha", "middle"}) {
					t.Errorf("tool order = %v", got)
				}
				if frozen.Catalog != "" {
					t.Errorf("catalog = %q, want empty", frozen.Catalog)
				}
			},
		},
		{
			name: "catalog without discovery tool rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("alpha")}, Executor: exec, Catalog: "catalog"}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "catalog with similar tool name rejected",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("search_tools_extra")}, Executor: exec, Catalog: "catalog"}, &exec.calls
			},
			wantErr: true,
		},
		{
			name: "catalog with search_tools accepted",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("search_tools")}, Executor: exec, Catalog: "  catalog text\n"}, &exec.calls
			},
			check: func(t *testing.T, frozen Toolset) {
				if frozen.Catalog != "  catalog text\n" {
					t.Errorf("catalog = %q, want verbatim", frozen.Catalog)
				}
				if got := toolNames(frozen.Tools); !slices.Equal(got, []string{"search_tools"}) {
					t.Errorf("tools = %v", got)
				}
			},
		},
		{
			name: "catalog with call_tool accepted",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("call_tool")}, Executor: exec, Catalog: "catalog"}, &exec.calls
			},
			check: func(t *testing.T, frozen Toolset) {
				if frozen.Catalog != "catalog" {
					t.Errorf("catalog = %q, want catalog", frozen.Catalog)
				}
			},
		},
		{
			name: "catalog with both discovery tools accepted",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("call_tool"), simpleTool("search_tools")}, Executor: exec, Catalog: "catalog"}, &exec.calls
			},
			check: func(t *testing.T, frozen Toolset) {
				if got := toolNames(frozen.Tools); !slices.Equal(got, []string{"call_tool", "search_tools"}) {
					t.Errorf("tools = %v", got)
				}
			},
		},
		{
			name: "catalog with discovery tool after other tools accepted",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("alpha"), simpleTool("search_tools")}, Executor: exec, Catalog: "catalog"}, &exec.calls
			},
			check: func(t *testing.T, frozen Toolset) {
				if got := toolNames(frozen.Tools); !slices.Equal(got, []string{"alpha", "search_tools"}) {
					t.Errorf("tools = %v", got)
				}
			},
		},
		{
			name: "whitespace-only catalog with tools normalized empty",
			build: func(*testing.T) (Toolset, *atomic.Int64) {
				exec := &stubExecutor{}
				return Toolset{Tools: []llms.Tool{simpleTool("alpha")}, Executor: exec, Catalog: " \t\n "}, &exec.calls
			},
			check: func(t *testing.T, frozen Toolset) {
				if frozen.Catalog != "" {
					t.Errorf("catalog = %q, want empty", frozen.Catalog)
				}
				if got := toolNames(frozen.Tools); !slices.Equal(got, []string{"alpha"}) {
					t.Errorf("tools = %v", got)
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw, calls := tc.build(t)
			solver, err := New(env.deps, WithGeneratorTools(raw))
			if calls != nil && calls.Load() != 0 {
				t.Errorf("executor called %d times during validation", calls.Load())
			}
			if tc.wantErr {
				if err == nil {
					t.Fatal("New accepted malformed toolset")
				}
				return
			}
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			frozen := solver.cfg.generator.tools
			if len(raw.Tools) > 0 && raw.Executor != nil {
				if frozen.Executor != raw.Executor {
					t.Error("frozen toolset did not preserve executor identity")
				}
				if cap(frozen.Tools) != len(frozen.Tools) {
					t.Errorf("frozen tool slice capacity = %d, want %d", cap(frozen.Tools), len(frozen.Tools))
				}
			}
			if tc.check != nil {
				tc.check(t, frozen)
			}
		})
	}
}

func parameterFixture() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"small":    int(42),
			"bigInt":   int64(9007199254740993),
			"wideUint": uint64(18446744073709551615),
			"ratio":    float64(1.25),
			"smallF":   float32(0.5),
			"count8":   int8(-7),
			"number":   json.Number("12345678901234567890"),
			"enabled":  true,
			"text":     "value",
			"items": []any{
				map[string]any{"nested": "keep"},
				[]string{"a", "b"},
				int8(-7),
				json.RawMessage(`[1, 2, 3]`),
			},
			"tags":   []string{"x", "y"},
			"labels": map[string]string{"k": "v"},
			"raw":    json.RawMessage(`{"nested": 9007199254740993}`),
			"bytes":  []byte{1, 2, 3},
			"rawMap": map[string]json.RawMessage{"entry": json.RawMessage(`{"ok":true}`)},
			"extra":  map[string]int{"one": 1},
			"list":   []int{4, 5},
			"arr":    [2]int{6, 7},
		},
		"required": []string{"small", "bigInt"},
	}
}

func fixtureTool(name string) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: "calculate",
			Parameters:  parameterFixture(),
			Strict:      true,
		},
	}
}

func TestFrozenToolsetDeepCopyAndRoleIsolation(t *testing.T) {
	env := newTestEnv(t)
	exec := &stubExecutor{}
	callerTools := []llms.Tool{fixtureTool("calc"), fixtureTool("lookup")}
	callerToolset := Toolset{Tools: callerTools, Executor: exec}
	want := []llms.Tool{fixtureTool("calc"), fixtureTool("lookup")}

	genOpt := WithGeneratorTools(callerToolset)
	verOpt := WithVerifierTools(callerToolset)
	first, err := New(env.deps, genOpt, verOpt)
	if err != nil {
		t.Fatalf("New first: %v", err)
	}
	second, err := New(env.deps, genOpt, verOpt)
	if err != nil {
		t.Fatalf("New second: %v", err)
	}

	if !reflect.DeepEqual(callerTools, want) {
		t.Fatal("New mutated caller-owned tools")
	}
	if !reflect.DeepEqual(callerToolset.Tools, want) {
		t.Fatal("New mutated caller-owned toolset slice")
	}

	genTools := first.cfg.generator.tools.Tools
	verTools := first.cfg.verifier.tools.Tools
	secondGenTools := second.cfg.generator.tools.Tools
	wantJSON, err := json.Marshal(want)
	if err != nil {
		t.Fatal(err)
	}
	checkSnapshot := func(tools []llms.Tool) {
		t.Helper()
		got, err := json.Marshal(tools)
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != string(wantJSON) {
			t.Fatalf("tool snapshot changed: %s, want %s", got, wantJSON)
		}
	}

	roleTools := map[string][]llms.Tool{
		"generator": genTools,
		"verifier":  verTools,
		"second":    secondGenTools,
	}
	for name, tools := range roleTools {
		checkSnapshot(tools)
		if cap(tools) != len(tools) {
			t.Errorf("%s tool capacity = %d, want length %d", name, cap(tools), len(tools))
		}
	}
	if &genTools[0] == &verTools[0] {
		t.Fatal("generator and verifier share tool backing array")
	}
	if &genTools[0] == &secondGenTools[0] {
		t.Fatal("solver instances share tool backing array")
	}

	if first.cfg.generator.backend != env.backend || first.cfg.verifier.backend != env.backend || first.cfg.reviser.backend != env.backend {
		t.Error("default role backends do not use the base backend")
	}
	if first.cfg.generator.tools.Executor != exec || first.cfg.verifier.tools.Executor != exec || second.cfg.generator.tools.Executor != exec {
		t.Error("executor identity was not preserved across roles and solvers")
	}
	if first.deps.Pool != env.pool {
		t.Error("solver did not preserve pool identity")
	}
	if first.deps.Registry != env.registry {
		t.Error("solver did not preserve registry identity")
	}
	if first.deps.Compaction != env.compaction {
		t.Error("solver did not preserve compaction config")
	}

	genTools[0].Function.Name = "changed"
	genTools[0].Function.Description = "changed"
	genTools[0].Function.Parameters.(json.RawMessage)[0] = 'X'
	checkSnapshot(verTools)
	checkSnapshot(secondGenTools)
	if !reflect.DeepEqual(callerTools, want) {
		t.Fatal("mutating frozen tools changed caller input")
	}

	callerParams := callerTools[0].Function.Parameters.(map[string]any)
	callerProps := callerParams["properties"].(map[string]any)
	callerProps["bigInt"] = int64(0)
	callerProps["tags"].([]string)[0] = "mutated"
	callerProps["labels"].(map[string]string)["k"] = "mutated"
	callerProps["raw"].(json.RawMessage)[0] = 'X'
	callerProps["bytes"].([]byte)[0] = 9
	callerProps["items"].([]any)[0].(map[string]any)["nested"] = "mutated"
	callerProps["rawMap"].(map[string]json.RawMessage)["entry"][0] = 'Y'
	callerProps["extra"].(map[string]int)["one"] = 99
	callerProps["list"].([]int)[0] = 99
	callerParams["required"].([]string)[0] = "mutated"
	callerTools[0].Function.Name = "mutated"
	callerTools[0].Function.Description = "mutated"
	callerTools[0].Function.Strict = false
	callerTools[1] = llms.Tool{}

	checkSnapshot(verTools)
	checkSnapshot(secondGenTools)
}

func TestInvalidToolParameters(t *testing.T) {
	env := newTestEnv(t)
	cycle := map[string]any{}
	cycle["self"] = cycle
	for name, params := range map[string]any{
		"unsupported":  func() {},
		"invalid JSON": json.RawMessage("{"),
		"array":        []int{1},
		"cycle":        cycle,
	} {
		t.Run(name, func(t *testing.T) {
			tool := simpleTool("lookup")
			tool.Function.Parameters = params
			if _, err := New(env.deps, WithGeneratorTools(Toolset{Tools: []llms.Tool{tool}, Executor: &stubExecutor{}})); err == nil {
				t.Fatal("New accepted invalid parameters")
			}
		})
	}
}

func TestFrozenNumericLimit(t *testing.T) {
	env := newTestEnv(t)
	limit := big.NewInt(9007199254740993)
	tool := simpleTool("lookup")
	tool.Function.Parameters = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"x": map[string]any{"type": "integer", "maximum": limit},
		},
	}
	solver, err := New(env.deps, WithGeneratorTools(Toolset{Tools: []llms.Tool{tool}, Executor: &stubExecutor{}}))
	if err != nil {
		t.Fatal(err)
	}
	limit.SetInt64(8)
	got, err := json.Marshal(solver.cfg.generator.tools.Tools[0].Function.Parameters)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != `{"properties":{"x":{"maximum":9007199254740993,"type":"integer"}},"type":"object"}` {
		t.Fatalf("frozen schema changed: %s", got)
	}
}
