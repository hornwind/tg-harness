package graph_test

import (
	"context"
	"errors"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/graph"
)

func increment(_ context.Context, state int) (int, error) { return state + 1, nil }

func compile[S any](t testing.TB, builder *graph.Builder[S], options ...graph.CompileOption) *graph.Graph[S] {
	t.Helper()
	workflow, err := builder.Compile(options...)
	if err != nil {
		t.Fatal(err)
	}
	return workflow
}

func TestBuilderSnapshotsAndRepair(t *testing.T) {
	b := graph.NewBuilder[int](graph.WithName("unused"), graph.WithName("workflow"))
	branches := map[bool]graph.Branch{true: {To: "work", Label: "  tâche  "}}
	graph.AddConditionalEdges(b, graph.Start, func(int) (bool, error) { return true, nil }, branches)
	b.AddEdge("work", graph.End)
	delete(branches, true)
	branches[false] = graph.Branch{To: "missing", Label: "changed"}
	if workflow, err := b.Compile(); workflow != nil || err == nil {
		t.Fatalf("compile with unresolved endpoint = %v, %v", workflow, err)
	}

	b.AddNode("work", increment, graph.WithLabel("unused"), graph.WithLabel("Work"))
	first := compile(t, b)
	expected := graph.Topology{
		Name: "workflow",
		Nodes: []graph.NodeInfo{
			{ID: graph.End, Label: string(graph.End)},
			{ID: graph.Start, Label: string(graph.Start)},
			{ID: "work", Label: "Work"},
		},
		Edges: []graph.Edge{
			{From: graph.Start, To: "work", Label: "  tâche  ", Conditional: true},
			{From: "work", To: graph.End},
		},
	}
	slices.SortFunc(expected.Nodes, func(a, b graph.NodeInfo) int { return strings.Compare(string(a.ID), string(b.ID)) })
	slices.SortFunc(expected.Edges, func(a, b graph.Edge) int { return strings.Compare(string(a.From), string(b.From)) })
	if got := first.Topology(); !reflect.DeepEqual(got, expected) {
		t.Fatalf("topology = %+v, want %+v", got, expected)
	}
	copyOfTopology := first.Topology()
	copyOfTopology.Nodes[0].Label = "changed"
	copyOfTopology.Edges[0].To = "missing"

	b.RemoveNode("work")
	if workflow, err := b.Compile(); workflow != nil || err == nil {
		t.Fatalf("compile after removal = %v, %v", workflow, err)
	}
	b.AddNode("work", func(_ context.Context, state int) (int, error) { return state * 2, nil }, graph.WithLabel("unused"), graph.WithLabel(""))
	b.AddEdge("work", graph.End)
	second := compile(t, b)
	for _, node := range second.Topology().Nodes {
		if node.ID == "work" && node.Label != "" {
			t.Fatalf("explicit empty label = %q", node.Label)
		}
	}
	b.RemoveNode("work")
	b.RemoveTransition(graph.Start)
	b.AddEdge(graph.Start, graph.End)
	third := compile(t, b)

	for _, test := range []struct {
		workflow *graph.Graph[int]
		state    int
		steps    int
	}{{first, 4, 1}, {second, 6, 1}, {third, 3, 0}} {
		got, err := test.workflow.Run(t.Context(), 3)
		if err != nil || got.State != test.state || got.Steps != test.steps {
			t.Fatalf("snapshot run = %+v, %v", got, err)
		}
	}
	if got := first.Topology(); !reflect.DeepEqual(got, expected) {
		t.Fatalf("topology after edits = %+v, want %+v", got, expected)
	}
}

type opaqueKey struct {
	value   int
	formats *int
}

func (key opaqueKey) String() string {
	*key.formats++
	return "private key formatting"
}

func TestBuilderStickyOperationErrors(t *testing.T) {
	b := graph.NewBuilder[int](nil)
	b.AddNode("", increment)
	b.AddNode(graph.Start, increment)
	b.AddNode(graph.End, increment)
	b.AddNode("nil-node", nil)
	b.AddNode("nil-option", increment, nil)
	b.RemoveNode("absent-node")
	b.RemoveTransition("absent-transition")
	b.AddNode("work", increment)
	b.AddNode("work", increment)
	b.AddEdge(graph.Start, "work")
	b.AddEdge(graph.Start, graph.End)
	b.AddEdge("work", graph.Start)
	b.AddEdge(graph.End, "work")
	graph.AddConditionalEdges[int, bool](b, "work", nil, map[bool]graph.Branch{
		true: {To: graph.End, Label: "exit"},
	})
	boolRoute := func(int) (bool, error) { return true, nil }
	graph.AddConditionalEdges(b, "work", boolRoute, nil)
	graph.AddConditionalEdges(b, "work", boolRoute, map[bool]graph.Branch{
		true: {To: graph.End, Label: " \t"},
	})
	graph.AddConditionalEdges(b, "work", boolRoute, map[bool]graph.Branch{
		true:  {To: graph.End, Label: "duplicate"},
		false: {To: graph.End, Label: "duplicate"},
	})
	graph.AddConditionalEdges(b, "work", func(int) (float64, error) { return math.NaN(), nil }, map[float64]graph.Branch{
		math.NaN(): {To: graph.End, Label: "nan"},
	})
	type key struct{ Number [1]float64 }
	graph.AddConditionalEdges(b, "work", func(int) (key, error) { return key{}, nil }, map[key]graph.Branch{
		{Number: [1]float64{math.NaN()}}: {To: graph.End, Label: "nested nan"},
	})
	b.AddEdge("work", graph.End)

	workflow, err := b.Compile()
	if workflow != nil || err == nil {
		t.Fatalf("invalid operations compiled: %v, %v", workflow, err)
	}
	joined, ok := err.(interface{ Unwrap() []error })
	if !ok || len(joined.Unwrap()) < 16 {
		t.Fatalf("expected joined operation diagnostics, got %v", err)
	}
	for _, issue := range joined.Unwrap() {
		if _, ok := errors.AsType[*graph.CompilationError](issue); !ok {
			t.Fatalf("untyped compilation diagnostic: %T, %v", issue, issue)
		}
	}
	b.RemoveTransition(graph.Start)
	b.AddEdge(graph.Start, "work")
	if workflow, again := b.Compile(); workflow != nil || again == nil || again.Error() != err.Error() {
		t.Fatalf("operation errors changed after repair: %v, %v vs %v", workflow, again, err)
	}
}

func TestTopologyRejectsUnreachableAndClosedCycle(t *testing.T) {
	var zero graph.Builder[int]
	if workflow, err := zero.Compile(); workflow != nil || err == nil {
		t.Fatalf("zero builder compiled: %v, %v", workflow, err)
	}
	b := graph.NewBuilder[int]()
	if _, err := b.Compile(); err == nil {
		t.Fatal("empty definition compiled")
	}
	b.AddNode("isolated", increment)
	b.AddNode("cycle-a", increment)
	b.AddNode("cycle-b", increment)
	b.AddEdge("isolated", graph.End)
	b.AddEdge("cycle-a", "cycle-b")
	b.AddEdge("cycle-b", "cycle-a")
	formats, routeCalls := 0, 0
	graph.AddConditionalEdges(b, graph.Start, func(int) (opaqueKey, error) {
		routeCalls++
		return opaqueKey{0, &formats}, nil
	}, map[opaqueKey]graph.Branch{
		{0, &formats}: {To: graph.End, Label: "exit"},
		{1, &formats}: {To: "cycle-a", Label: "cycle"},
		{2, &formats}: {To: "missing-a", Label: "Missing A"},
		{3, &formats}: {To: "missing-b", Label: "Missing B"},
	})
	var previous string
	for range 10 {
		workflow, err := b.Compile()
		if workflow != nil || err == nil {
			t.Fatalf("invalid topology compiled: %v, %v", workflow, err)
		}
		diagnostics := err.Error()
		for _, required := range []string{"isolated", "cycle-a", "cycle-b", "missing-a", "Missing A", "missing-b", "Missing B"} {
			if !strings.Contains(diagnostics, required) {
				t.Errorf("missing %q in %v", required, err)
			}
		}
		if previous != "" && diagnostics != previous {
			t.Fatalf("unstable diagnostics: %q, then %q", previous, diagnostics)
		}
		previous = diagnostics
	}
	if formats != 0 || routeCalls != 0 {
		t.Fatalf("key formatting calls = %d, router calls = %d", formats, routeCalls)
	}

	b.RemoveNode("isolated")
	b.RemoveTransition(graph.Start)
	b.AddEdge(graph.Start, "cycle-a")
	b.RemoveTransition("cycle-b")
	b.AddEdge("cycle-b", graph.End)
	compile(t, b)
}

func TestComparableBranchKeys(t *testing.T) {
	type key struct{ Value any }
	t.Run("composite", func(t *testing.T) {
		b := graph.NewBuilder[int]()
		formats := 0
		opaque := opaqueKey{1, &formats}
		graph.AddConditionalEdges(b, graph.Start, func(int) (key, error) {
			return key{opaque}, nil
		}, map[key]graph.Branch{
			{opaque}: {To: graph.End, Label: "exit"},
		})
		if _, err := compile(t, b).Run(t.Context(), 17); err != nil {
			t.Fatal(err)
		}
		if formats != 0 {
			t.Fatalf("keys formatted %d times", formats)
		}
	})
	var unknown string
	for _, test := range []struct {
		name   string
		value  any
		label  string
		unsafe bool
	}{
		{name: "nil key", label: "nil"},
		{name: "case-sensitive label", value: 1, label: "Nil"},
		{name: "unregistered key", value: 2},
		{name: "slice", value: []string{"private slice"}, unsafe: true},
		{name: "slice nested in struct", value: key{[]string{"private slice"}}, unsafe: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			b := graph.NewBuilder[int]()
			graph.AddConditionalEdges(b, graph.Start, func(int) (any, error) {
				return test.value, nil
			}, map[any]graph.Branch{
				nil: {To: graph.End, Label: "nil"},
				1:   {To: graph.End, Label: "Nil"},
			})
			workflow := compile(t, b)
			if edges := workflow.Topology().Edges; len(edges) != 2 || edges[0].Label != "Nil" || edges[1].Label != "nil" {
				t.Fatalf("edges = %+v, want both branches sorted by label", edges)
			}
			var transitions []string
			result, err := workflow.Run(t.Context(), 17, graph.WithObserver(func(_ context.Context, ev graph.Event) {
				if ev.Kind == graph.Transition {
					transitions = append(transitions, ev.Label)
				}
			}))
			if result.State != 17 || result.Steps != 0 || result.LastNode != "" {
				t.Fatalf("unexpected result: %+v", result)
			}
			if test.label != "" {
				if err != nil || len(transitions) != 1 || transitions[0] != test.label {
					t.Fatalf("transition labels = %v, error = %v", transitions, err)
				}
				return
			}
			checkExecutionError(t, err, graph.Start, graph.PhaseRouting, 0, graph.ErrUnknownBranch)
			if !test.unsafe {
				unknown = err.Error()
			} else if err.Error() == unknown || strings.Contains(err.Error(), "private slice") {
				t.Fatalf("unsafe key diagnostic = %v", err)
			}
			if len(transitions) != 0 {
				t.Fatalf("failed routing emitted transitions: %v", transitions)
			}
		})
	}
}
