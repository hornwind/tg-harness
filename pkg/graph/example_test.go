package graph_test

import (
	"context"
	"errors"
	"fmt"

	"github.com/hornwind/tg-harness/pkg/graph"
)

func Example_linear() {
	b := graph.NewBuilder[int]()
	b.AddEdge(graph.Start, "add")
	b.AddNode("add", func(_ context.Context, state int) (int, error) { return state + 2, nil })
	b.AddEdge("add", graph.End)
	workflow, err := b.Compile()
	if err != nil {
		fmt.Println(err)
		return
	}
	result, err := workflow.Run(context.Background(), 3)
	fmt.Println(result.State, result.Steps, err)
	// Output: 5 1 <nil>
}

func Example_conditional() {
	b := graph.NewBuilder[int]()
	b.AddNode("count", func(_ context.Context, state int) (int, error) { return state + 1, nil })
	b.AddEdge("count", graph.End)
	graph.AddConditionalEdges(b, graph.Start, func(state int) (bool, error) {
		return state == 0, nil
	}, map[bool]graph.Branch{
		true:  {To: "count", Label: "Needs counting"},
		false: {To: graph.End, Label: "Already counted"},
	})
	workflow, err := b.Compile()
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, initial := range []int{0, 7} {
		result, err := workflow.Run(context.Background(), initial)
		fmt.Println(result.State, result.Steps, err)
	}
	// Output:
	// 1 1 <nil>
	// 7 0 <nil>
}

func Example_cyclic() {
	b := graph.NewBuilder[int]()
	b.AddEdge(graph.Start, "count")
	b.AddNode("count", func(_ context.Context, state int) (int, error) { return state + 1, nil })
	graph.AddConditionalEdges(b, "count", func(state int) (bool, error) {
		return state < 3, nil
	}, map[bool]graph.Branch{
		true:  {To: "count", Label: "Count again"},
		false: {To: graph.End, Label: "Done"},
	})
	workflow, err := b.Compile()
	if err != nil {
		fmt.Println(err)
		return
	}
	result, err := workflow.Run(context.Background(), 0, graph.WithMaxSteps(3))
	fmt.Println(result.State, result.Steps, err)
	// Output: 3 3 <nil>
}

func Example_observed() {
	b := graph.NewBuilder[int]()
	b.AddEdge(graph.Start, "count")
	b.AddNode("count", func(_ context.Context, state int) (int, error) { return state + 1, nil }, graph.WithLabel("Count"))
	b.AddEdge("count", graph.End)
	workflow, err := b.Compile()
	if err != nil {
		fmt.Println(err)
		return
	}
	_, err = workflow.Run(context.Background(), 0, graph.WithObserver(func(_ context.Context, ev graph.Event) {
		if ev.Kind == graph.NodeFinished {
			fmt.Println(ev.Step, ev.NodeLabel)
		}
	}))
	fmt.Println(err)
	// Output:
	// 1 Count
	// <nil>
}

func Example_errorHandling() {
	unavailable := errors.New("unavailable")
	b := graph.NewBuilder[int]()
	b.AddEdge(graph.Start, "load")
	b.AddNode("load", func(context.Context, int) (int, error) { return 0, unavailable })
	b.AddEdge("load", graph.End)
	workflow, err := b.Compile()
	if err != nil {
		fmt.Println(err)
		return
	}
	result, err := workflow.Run(context.Background(), 7)
	if execution, ok := errors.AsType[*graph.ExecutionError](err); ok && errors.Is(err, unavailable) {
		fmt.Println(execution.Node, execution.Step, result.State)
	}
	// Output: load 1 7
}
