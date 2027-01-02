package aletheia_test

import (
	"context"
	"reflect"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

var (
	_ func(aletheia.Dependencies, ...aletheia.Option) (*aletheia.Solver, error)                              = aletheia.New
	_ func(*aletheia.Solver, context.Context, aletheia.Request, ...graph.RunOption) (aletheia.Result, error) = (*aletheia.Solver).Solve
	_ func(*aletheia.Solver, context.Context, aletheia.Request, ...graph.RunOption) (aletheia.Result, error) = (*aletheia.Solver).Verify

	_ func(...graph.CompileOption) aletheia.Option = aletheia.WithGraphOptions
	_ func(int) aletheia.Option                    = aletheia.WithMaxValidationRetries
	_ func(*core.Backend) aletheia.Option          = aletheia.WithGeneratorBackend
	_ func(*core.Backend) aletheia.Option          = aletheia.WithVerifierBackend
	_ func(*core.Backend) aletheia.Option          = aletheia.WithReviserBackend
	_ func(aletheia.Toolset) aletheia.Option       = aletheia.WithGeneratorTools
	_ func(aletheia.Toolset) aletheia.Option       = aletheia.WithVerifierTools
	_ func(aletheia.Toolset) aletheia.Option       = aletheia.WithReviserTools
	_ func(string) aletheia.Option                 = aletheia.WithInstructions
	_ func(aletheia.RolePrompt) aletheia.Option    = aletheia.WithGeneratorPrompt
	_ func(aletheia.RolePrompt) aletheia.Option    = aletheia.WithVerifierPrompt
	_ func(aletheia.RolePrompt) aletheia.Option    = aletheia.WithReviserPrompt
)

type fieldShape struct {
	name string
	typ  reflect.Type
}

func assertStructFields(t *testing.T, typ reflect.Type, want []fieldShape) {
	t.Helper()
	if typ.Kind() != reflect.Struct {
		t.Fatalf("%s is not a struct", typ)
	}
	if typ.NumField() != len(want) {
		got := make([]string, typ.NumField())
		for i := 0; i < typ.NumField(); i++ {
			got[i] = typ.Field(i).Name
		}
		t.Fatalf("%s has fields %v, want %d fields", typ, got, len(want))
	}
	for i, w := range want {
		field := typ.Field(i)
		if field.PkgPath != "" {
			t.Errorf("%s field %s is unexported", typ, field.Name)
		}
		if field.Name != w.name || field.Type != w.typ {
			t.Errorf("%s field %d = %s %s, want %s %s", typ, i, field.Name, field.Type, w.name, w.typ)
		}
	}
}

func TestPublicContractShape(t *testing.T) {
	t.Run("Verdict constants", func(t *testing.T) {
		cases := []struct {
			name string
			got  aletheia.Verdict
			want string
		}{
			{"Approve", aletheia.Approve, "approve"},
			{"Revise", aletheia.Revise, "revise"},
			{"Restart", aletheia.Restart, "restart"},
			{"InconclusiveVerdict", aletheia.InconclusiveVerdict, "inconclusive"},
		}
		for _, tc := range cases {
			if string(tc.got) != tc.want {
				t.Errorf("%s = %q, want %q", tc.name, string(tc.got), tc.want)
			}
		}
		if got := reflect.TypeOf(aletheia.Approve).Name(); got != "Verdict" {
			t.Errorf("Approve type = %s, want Verdict", got)
		}
	})

	t.Run("Status constants", func(t *testing.T) {
		cases := []struct {
			name string
			got  aletheia.Status
			want string
		}{
			{"Approved", aletheia.Approved, "approved"},
			{"Rejected", aletheia.Rejected, "rejected"},
			{"Unsolved", aletheia.Unsolved, "unsolved"},
			{"Inconclusive", aletheia.Inconclusive, "inconclusive"},
			{"Exhausted", aletheia.Exhausted, "exhausted"},
		}
		var zero aletheia.Status
		for _, tc := range cases {
			if string(tc.got) != tc.want {
				t.Errorf("%s = %q, want %q", tc.name, string(tc.got), tc.want)
			}
			if zero == tc.got {
				t.Errorf("zero Status equals %s", tc.name)
			}
		}
		if got := reflect.TypeOf(aletheia.Approved).Name(); got != "Status" {
			t.Errorf("Approved type = %s, want Status", got)
		}
		if reflect.TypeOf(aletheia.Approve) == reflect.TypeOf(aletheia.Approved) {
			t.Error("Verdict and Status are the same type")
		}
	})

	t.Run("struct fields", func(t *testing.T) {
		assertStructFields(t, reflect.TypeFor[aletheia.Dependencies](), []fieldShape{
			{"Backend", reflect.TypeFor[*core.Backend]()},
			{"Registry", reflect.TypeFor[*core.BackendRegistry]()},
			{"Pool", reflect.TypeFor[*agentpool.AgentPool]()},
			{"Compaction", reflect.TypeFor[config.CompactionConfig]()},
		})
		assertStructFields(t, reflect.TypeFor[aletheia.Toolset](), []fieldShape{
			{"Tools", reflect.TypeFor[[]llms.Tool]()},
			{"Executor", reflect.TypeFor[lightweight.ToolExecutor]()},
			{"Catalog", reflect.TypeFor[string]()},
		})
		assertStructFields(t, reflect.TypeFor[aletheia.Request](), []fieldShape{
			{"Problem", reflect.TypeFor[string]()},
			{"Context", reflect.TypeFor[string]()},
			{"Criteria", reflect.TypeFor[string]()},
			{"Candidate", reflect.TypeFor[*aletheia.Candidate]()},
		})
		assertStructFields(t, reflect.TypeFor[aletheia.Candidate](), []fieldShape{
			{"Content", reflect.TypeFor[string]()},
		})
		assertStructFields(t, reflect.TypeFor[aletheia.Verification](), []fieldShape{
			{"Verdict", reflect.TypeFor[aletheia.Verdict]()},
			{"Feedback", reflect.TypeFor[string]()},
		})
		assertStructFields(t, reflect.TypeFor[aletheia.Usage](), []fieldShape{
			{"Generator", reflect.TypeFor[lightweight.TokenUsage]()},
			{"Verifier", reflect.TypeFor[lightweight.TokenUsage]()},
			{"Reviser", reflect.TypeFor[lightweight.TokenUsage]()},
			{"Compaction", reflect.TypeFor[lightweight.TokenUsage]()},
		})
		assertStructFields(t, reflect.TypeFor[aletheia.Result](), []fieldShape{
			{"Status", reflect.TypeFor[aletheia.Status]()},
			{"Candidate", reflect.TypeFor[*aletheia.Candidate]()},
			{"Verification", reflect.TypeFor[*aletheia.Verification]()},
			{"Explanation", reflect.TypeFor[string]()},
			{"Steps", reflect.TypeFor[int]()},
			{"Usage", reflect.TypeFor[aletheia.Usage]()},
			{"ObserverErrors", reflect.TypeFor[[]error]()},
		})
		assertStructFields(t, reflect.TypeFor[aletheia.RolePrompt](), []fieldShape{
			{"Base", reflect.TypeFor[string]()},
			{"Instructions", reflect.TypeFor[string]()},
		})
	})

	t.Run("Solver surface", func(t *testing.T) {
		ptr := reflect.TypeFor[*aletheia.Solver]()
		if ptr.NumMethod() != 2 {
			names := make([]string, ptr.NumMethod())
			for i := 0; i < ptr.NumMethod(); i++ {
				names[i] = ptr.Method(i).Name
			}
			t.Fatalf("Solver has methods %v, want exactly Solve and Verify", names)
		}
		if got := []string{ptr.Method(0).Name, ptr.Method(1).Name}; got[0] != "Solve" || got[1] != "Verify" {
			t.Errorf("Solver methods = %v, want [Solve Verify]", got)
		}
		elem := ptr.Elem()
		if elem.Kind() != reflect.Struct {
			t.Fatalf("Solver kind = %s, want struct", elem.Kind())
		}
		for i := 0; i < elem.NumField(); i++ {
			field := elem.Field(i)
			if field.PkgPath == "" {
				t.Errorf("Solver has exported field %s", field.Name)
			}
		}
	})
}

func TestPublicConstructorsRejectMissingDependencies(t *testing.T) {
	opts := []aletheia.Option{
		aletheia.WithGraphOptions(),
		aletheia.WithMaxValidationRetries(0),
		aletheia.WithGeneratorBackend(nil),
		aletheia.WithVerifierBackend(nil),
		aletheia.WithReviserBackend(nil),
		aletheia.WithGeneratorTools(aletheia.Toolset{}),
		aletheia.WithVerifierTools(aletheia.Toolset{}),
		aletheia.WithReviserTools(aletheia.Toolset{}),
		aletheia.WithInstructions(""),
		aletheia.WithGeneratorPrompt(aletheia.RolePrompt{}),
		aletheia.WithVerifierPrompt(aletheia.RolePrompt{}),
		aletheia.WithReviserPrompt(aletheia.RolePrompt{}),
	}
	if _, err := aletheia.New(aletheia.Dependencies{}, opts...); err == nil {
		t.Fatal("New accepted missing dependencies")
	}
}
