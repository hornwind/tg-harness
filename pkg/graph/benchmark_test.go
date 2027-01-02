package graph_test

import (
	"context"
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/pkg/graph"
)

func FuzzGraph(f *testing.F) {
	f.Add([]byte{1, 0, 2})
	f.Add([]byte{0, 2, 0, 1, 0, 2, 1, 2, 0})
	f.Add([]byte{0, 1, 0, 1, 0, 1, 2, 1, 1})
	f.Add([]byte{3, 0, 0, 4, 1, 0, 5, 2, 1, 6, 2, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 96 {
			data = data[:96]
		}
		ids := [...]graph.NodeID{graph.Start, "a", graph.End, "b", "c", "d", ""}
		b := graph.NewBuilder[int]()
		for len(data) >= 3 {
			op, from, to := data[0], ids[int(data[1])%len(ids)], ids[int(data[2])%len(ids)]
			data = data[3:]
			switch op % 7 {
			case 0:
				b.AddNode(from, increment)
			case 1:
				b.AddEdge(from, to)
			case 2:
				graph.AddConditionalEdges(b, from, func(value int) (bool, error) {
					return value%2 == 0, nil
				}, map[bool]graph.Branch{
					true:  {To: to, Label: "even"},
					false: {To: graph.End, Label: "odd"},
				})
			case 3:
				b.AddNode(from, nil)
			case 4:
				b.RemoveNode(from)
			case 5:
				b.RemoveTransition(from)
			case 6:
				graph.AddConditionalEdges[int, bool](b, from, nil, nil)
			}
		}
		workflow, err := b.Compile()
		if err != nil {
			if workflow != nil {
				t.Fatal("invalid definitions produced a compiled graph")
			}
			return
		}
		const limit = 8
		got, err := workflow.Run(t.Context(), 0, graph.WithMaxSteps(limit))
		if got.Steps < 0 || got.Steps > limit || got.State != got.Steps || (got.LastNode == "") != (got.Steps == 0) {
			t.Fatalf("inconsistent result: %+v, %v", got, err)
		}
		if err != nil {
			execution, ok := err.(*graph.ExecutionError)
			if !ok || execution.Phase != graph.PhaseAdmission || execution.Step != limit+1 || got.Steps != limit {
				t.Fatalf("unexpected error: %v, result %+v", err, got)
			}
		}
	})
}

func BenchmarkCompile(b *testing.B) {
	for _, size := range []int{10, 100, 1000} {
		b.Run(fmt.Sprint(size), func(b *testing.B) {
			builder := linearDefinition(size)
			b.ReportAllocs()
			for b.Loop() {
				if _, err := builder.Compile(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func linearDefinition(size int) *graph.Builder[int] {
	builder := graph.NewBuilder[int]()
	from := graph.Start
	for i := range size {
		to := graph.NodeID(fmt.Sprintf("node-%d", i))
		builder.AddEdge(from, to)
		builder.AddNode(to, increment)
		from = to
	}
	builder.AddEdge(from, graph.End)
	return builder
}

func BenchmarkRun(b *testing.B) {
	const steps = 100
	b.Run("linear", func(b *testing.B) {
		workflow := compile(b, linearDefinition(steps))
		benchmarkRun(b, workflow, nil)
	})
	b.Run("conditional", func(b *testing.B) {
		builder := graph.NewBuilder[int]()
		builder.AddEdge(graph.Start, "work")
		builder.AddNode("work", increment)
		graph.AddConditionalEdges(builder, "work", func(state int) (bool, error) {
			return state < steps, nil
		}, map[bool]graph.Branch{
			true:  {To: "work", Label: "continue"},
			false: {To: graph.End, Label: "done"},
		})
		benchmarkRun(b, compile(b, builder), nil)
	})
	b.Run("observer", func(b *testing.B) {
		benchmarkRun(b, compile(b, linearDefinition(steps)), []graph.RunOption{
			graph.WithObserver(func(context.Context, graph.Event) {}),
		})
	})
	b.Run("parallel", func(b *testing.B) {
		workflow := compile(b, linearDefinition(steps))
		ctx := b.Context()
		b.ReportAllocs()
		b.ResetTimer()
		b.RunParallel(func(pb *testing.PB) {
			for pb.Next() {
				if _, err := workflow.Run(ctx, 0); err != nil {
					b.Error(err)
				}
			}
		})
	})
}

func benchmarkRun(b *testing.B, workflow *graph.Graph[int], options []graph.RunOption) {
	b.Helper()
	ctx := b.Context()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := workflow.Run(ctx, 0, options...); err != nil {
			b.Fatal(err)
		}
	}
}
