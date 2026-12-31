package graph_test

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/graph"
)

func checkExecutionError(t *testing.T, err error, node graph.NodeID, phase graph.Phase, step int, cause error) {
	t.Helper()
	got, ok := errors.AsType[*graph.ExecutionError](err)
	if !ok || got.Node != node || got.Phase != phase || got.Step != step || !errors.Is(err, cause) {
		t.Fatalf("execution error = %#v (%v), want node %q, phase %v, step %d, cause %v", got, err, node, phase, step, cause)
	}
}

func TestStateAcceptance(t *testing.T) {
	b := graph.NewBuilder[[]int]()
	input := []int{3}
	cause := errors.New("node failed")
	b.AddEdge(graph.Start, "accept")
	b.AddNode("accept", func(_ context.Context, state []int) ([]int, error) {
		state = slices.Clone(state)
		state[0] = 4
		return state, nil
	})
	b.AddEdge("accept", "reject")
	calls := 0
	b.AddNode("reject", func(_ context.Context, state []int) ([]int, error) {
		calls++
		state = slices.Clone(state)
		state[0] = 5
		return state, cause
	})
	b.AddEdge("reject", graph.End)
	got, err := compile(t, b).Run(t.Context(), input)
	checkExecutionError(t, err, "reject", graph.PhaseNode, 2, cause)
	if !slices.Equal(input, []int{3}) || !slices.Equal(got.State, []int{4}) || got.Steps != 2 || got.LastNode != "reject" || calls != 1 {
		t.Fatalf("input = %v, result = %+v, failing calls = %d", input, got, calls)
	}
}

func TestStepLimits(t *testing.T) {
	b := graph.NewBuilder[int]()
	b.AddEdge(graph.Start, "work")
	b.AddNode("work", increment)
	graph.AddConditionalEdges(b, "work", func(state int) (bool, error) { return state == 0, nil }, map[bool]graph.Branch{
		true:  {To: graph.End, Label: "done"},
		false: {To: "work", Label: "continue"},
	})
	if graph.DefaultMaxSteps != 100 {
		t.Fatalf("default max steps = %d", graph.DefaultMaxSteps)
	}
	for _, options := range [][]graph.CompileOption{
		{nil},
		{graph.WithDefaultObserver(nil)},
		{graph.WithDefaultMaxSteps(0), graph.WithDefaultMaxSteps(4)},
		{graph.WithDefaultMaxSteps(-1)},
		{graph.CompileOption(graph.WithUnlimitedSteps()), graph.WithDefaultMaxSteps(4)},
	} {
		if workflow, err := b.Compile(options...); workflow != nil || err == nil {
			t.Fatalf("invalid compile options accepted: %v, %v", workflow, err)
		}
	}
	standard := compile(t, b)
	custom := compile(t, b, graph.WithDefaultMaxSteps(2), graph.WithDefaultMaxSteps(3))
	for _, test := range []struct {
		name      string
		workflow  *graph.Graph[int]
		options   []graph.RunOption
		initial   int
		steps     int
		exhausted bool
	}{
		{name: "default", workflow: standard, initial: -101, steps: 100, exhausted: true},
		{name: "exact last step", workflow: custom, initial: -3, steps: 3},
		{name: "compiled limit", workflow: custom, initial: -4, steps: 3, exhausted: true},
		{name: "run override", workflow: custom, options: []graph.RunOption{graph.WithMaxSteps(1), graph.WithMaxSteps(4)}, initial: -4, steps: 4},
		{name: "unlimited overrides limit", workflow: custom, options: []graph.RunOption{graph.WithMaxSteps(1), graph.WithUnlimitedSteps()}, initial: -102, steps: 102},
		{name: "limit overrides unlimited", workflow: custom, options: []graph.RunOption{graph.WithUnlimitedSteps(), graph.WithMaxSteps(1)}, initial: -2, steps: 1, exhausted: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, err := test.workflow.Run(t.Context(), test.initial, test.options...)
			if test.exhausted {
				checkExecutionError(t, err, "work", graph.PhaseAdmission, test.steps+1, graph.ErrMaxStepsExceeded)
			} else if err != nil {
				t.Fatal(err)
			}
			if got.State != test.initial+test.steps || got.Steps != test.steps || got.LastNode != "work" {
				t.Fatalf("result = %+v", got)
			}
		})
	}
	for _, options := range [][]graph.RunOption{
		{nil},
		{graph.WithObserver(nil)},
		{graph.WithMaxSteps(-1)},
		{graph.WithMaxSteps(0), graph.WithUnlimitedSteps()},
	} {
		notified := false
		options = append([]graph.RunOption{graph.WithObserver(func(context.Context, graph.Event) { notified = true })}, options...)
		got, err := custom.Run(t.Context(), -3, options...)
		if err == nil || got.State != -3 || got.Steps != 0 || got.LastNode != "" || notified {
			t.Fatalf("invalid options run = %+v, %v, notified = %t", got, err, notified)
		}
	}
}

func TestUnlimitedLoopCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	const cancelAt = graph.DefaultMaxSteps + 1
	b := graph.NewBuilder[int]()
	b.AddEdge(graph.Start, "work")
	b.AddNode("work", func(_ context.Context, state int) (int, error) {
		state++
		if state == cancelAt {
			cancel()
		}
		return state, nil
	})
	graph.AddConditionalEdges(b, "work", func(state int) (bool, error) { return state > cancelAt, nil }, map[bool]graph.Branch{
		true:  {To: graph.End, Label: "done"},
		false: {To: "work", Label: "continue"},
	})
	got, err := compile(t, b).Run(ctx, 0, graph.WithUnlimitedSteps())
	if err != context.Canceled || got.State != cancelAt || got.Steps != cancelAt || got.LastNode != "work" {
		t.Fatalf("run = %+v, %v", got, err)
	}
}

func TestCancellationBoundaries(t *testing.T) {
	for _, test := range []struct {
		name  string
		at    graph.EventKind
		where graph.NodeID
		want  []graph.EventKind
		steps int
	}{
		{"pre-canceled", graph.RunStarted, "", []graph.EventKind{graph.RunStarted, graph.RunFinished}, 0},
		{"before node admission", graph.Transition, "work", []graph.EventKind{graph.RunStarted, graph.Transition, graph.RunFinished}, 0},
		{"after node admission", graph.NodeStarted, "", []graph.EventKind{graph.RunStarted, graph.Transition, graph.NodeStarted, graph.NodeFinished, graph.RunFinished}, 1},
		{"during node", graph.NodeFinished, "", []graph.EventKind{graph.RunStarted, graph.Transition, graph.NodeStarted, graph.NodeFinished, graph.RunFinished}, 1},
		{"before accepting end", graph.Transition, graph.End, []graph.EventKind{graph.RunStarted, graph.Transition, graph.NodeStarted, graph.NodeFinished, graph.Transition, graph.RunFinished}, 1},
		{"during final notification", graph.RunFinished, "", []graph.EventKind{graph.RunStarted, graph.Transition, graph.NodeStarted, graph.NodeFinished, graph.Transition, graph.RunFinished}, 1},
	} {
		t.Run(test.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if test.at == graph.RunStarted {
				cancel()
			}
			b := graph.NewBuilder[int](graph.WithName("lifecycle"))
			b.AddEdge(graph.Start, "work")
			calls := 0
			b.AddNode("work", func(nodeCtx context.Context, state int) (int, error) {
				calls++
				if nodeCtx != ctx || (test.at == graph.NodeStarted && nodeCtx.Err() != context.Canceled) {
					t.Errorf("node context = %v; cancellation = %v", nodeCtx, nodeCtx.Err())
				}
				if test.at == graph.NodeFinished {
					cancel()
				}
				return state + 1, nil
			}, graph.WithLabel("Work"))
			b.AddEdge("work", graph.End)
			var events []graph.Event
			got, err := compile(t, b).Run(ctx, 10, graph.WithUnlimitedSteps(), graph.WithObserver(func(observerCtx context.Context, ev graph.Event) {
				if observerCtx != ctx || ev.GraphName != "lifecycle" {
					t.Errorf("observer context = %v, graph name = %q", observerCtx, ev.GraphName)
				}
				events = append(events, ev)
				if ev.Kind == test.at && test.at != graph.NodeFinished && (test.where == "" || ev.Next == test.where) {
					cancel()
				}
			}))
			wantErr := context.Canceled
			if test.at == graph.RunFinished {
				wantErr = nil
			}
			var wantLast graph.NodeID
			if test.steps > 0 {
				wantLast = "work"
			}
			if err != wantErr || got.State != 10+test.steps || got.Steps != test.steps || got.LastNode != wantLast || calls != test.steps || got.ObserverErrors != nil {
				t.Fatalf("run = %+v, %v; node calls = %d", got, err, calls)
			}
			var kinds []graph.EventKind
			for _, ev := range events {
				kinds = append(kinds, ev.Kind)
			}
			if !slices.Equal(kinds, test.want) {
				t.Fatalf("events = %v, want %v", kinds, test.want)
			}
			first := graph.Event{Kind: graph.RunStarted, GraphName: "lifecycle"}
			if !reflect.DeepEqual(events[0], first) {
				t.Errorf("first event = %+v, want %+v", events[0], first)
			}
			last := events[len(events)-1]
			if last.Err != wantErr || last.Step != test.steps || last.Node != wantLast || last.Duration < 0 || got.Duration < last.Duration {
				t.Errorf("final event = %+v, duration = %s", last, got.Duration)
			}
			for _, ev := range events {
				if ev.Kind == graph.NodeStarted || ev.Kind == graph.NodeFinished {
					if ev.Node != "work" || ev.NodeLabel != "Work" || ev.Step != 1 || ev.Err != nil || ev.Next != "" || ev.Label != "" || ev.Duration < 0 {
						t.Errorf("node event = %+v", ev)
					}
				}
			}
		})
	}
}

func TestCallbackFailureDuringCancellation(t *testing.T) {
	for _, routeFails := range []bool{false, true} {
		t.Run(map[bool]string{false: "node", true: "router"}[routeFails], func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			b := graph.NewBuilder[int]()
			node, phase, step := graph.NodeID("work"), graph.PhaseNode, 1
			if routeFails {
				node, phase, step = graph.Start, graph.PhaseRouting, 0
				graph.AddConditionalEdges(b, graph.Start, func(int) (bool, error) {
					cancel()
					return true, context.Canceled
				}, map[bool]graph.Branch{true: {To: graph.End, Label: "done"}})
			} else {
				b.AddEdge(graph.Start, "work")
				b.AddNode("work", func(context.Context, int) (int, error) {
					cancel()
					return 99, context.Canceled
				})
				b.AddEdge("work", graph.End)
			}
			got, err := compile(t, b).Run(ctx, 17)
			checkExecutionError(t, err, node, phase, step, context.Canceled)
			if got.State != 17 || got.Steps != step {
				t.Fatalf("run = %+v", got)
			}
		})
	}
}

func TestCallbackPanics(t *testing.T) {
	const private = "private panic payload"
	for _, test := range []struct {
		name  string
		route bool
		value any
	}{{"node", false, private}, {"router", true, private}, {"nil panic", false, nil}} {
		t.Run(test.name, func(t *testing.T) {
			routePanics := test.route
			b := graph.NewBuilder[int]()
			b.AddEdge(graph.Start, "work")
			b.AddNode("work", func(_ context.Context, state int) (int, error) {
				if !routePanics {
					panic(test.value)
				}
				return state + 1, nil
			})
			if routePanics {
				graph.AddConditionalEdges(b, "work", func(int) (bool, error) {
					panic(test.value)
				}, map[bool]graph.Branch{true: {To: graph.End, Label: "done"}})
			} else {
				b.AddEdge("work", graph.End)
			}
			var events []graph.Event
			got, err := compile(t, b).Run(t.Context(), 17, graph.WithObserver(func(_ context.Context, ev graph.Event) {
				events = append(events, ev)
			}))
			panicErr, ok := errors.AsType[*graph.PanicError](err)
			if !ok || (test.value != nil && panicErr.Value != test.value) || len(panicErr.Stack) == 0 || strings.Contains(err.Error(), private) || strings.Contains(panicErr.Error(), private) {
				t.Fatalf("panic error did not preserve private diagnostics safely: %v", err)
			}
			wantState, phase := 17, graph.PhaseNode
			if routePanics {
				wantState, phase = 18, graph.PhaseRouting
			}
			checkExecutionError(t, err, "work", phase, 1, panicErr)
			if got.State != wantState || got.Steps != 1 || got.LastNode != "work" {
				t.Fatalf("result = %+v", got)
			}
			wantKinds := []graph.EventKind{graph.RunStarted, graph.Transition, graph.NodeStarted, graph.NodeFinished, graph.RunFinished}
			if !slices.EqualFunc(events, wantKinds, func(ev graph.Event, kind graph.EventKind) bool { return ev.Kind == kind }) || events[4].Err != err {
				t.Fatalf("panic lifecycle = %+v", events)
			}
			if routePanics && events[3].Err != nil || !routePanics && !errors.Is(events[3].Err, panicErr) {
				t.Fatalf("node outcome = %v", events[3].Err)
			}
		})
	}
}

func TestObserverIsolation(t *testing.T) {
	b := graph.NewBuilder[int]()
	b.AddEdge(graph.Start, "work")
	b.AddNode("work", increment)
	b.AddEdge("work", graph.End)

	type observerLog struct {
		calls []int
		panic bool
	}
	type logKey struct{}
	repeated := func(ctx context.Context, _ graph.Event) {
		log := ctx.Value(logKey{}).(*observerLog)
		log.calls = append(log.calls, 0)
		if log.panic {
			panic("compiled observer")
		}
	}
	workflow := compile(t, b, graph.WithDefaultObserver(repeated), graph.WithDefaultObserver(repeated))
	check := func(t *testing.T, panics bool) {
		t.Helper()
		log := &observerLog{panic: panics}
		ctx := context.WithValue(t.Context(), logKey{}, log)
		snapshot := workflow.Topology()
		snapshot.Nodes[0].Label = "mutated"
		got, err := workflow.Run(ctx, 17, graph.WithObserver(func(_ context.Context, ev graph.Event) {
			log.calls = append(log.calls, 2)
			if panics && ev.Kind == graph.RunFinished {
				panic("final observer")
			}
		}), graph.WithObserver(func(context.Context, graph.Event) {
			log.calls = append(log.calls, 3)
		}))
		if err != nil || got.State != 18 || got.Steps != 1 || workflow.Topology().Nodes[0].Label == "mutated" {
			t.Fatalf("result = %+v, %v", got, err)
		}
		wantCalls := []int{0, 0, 2, 3}
		for range 5 {
			if !panics {
				wantCalls = append(wantCalls, 0, 0)
			}
			wantCalls = append(wantCalls, 2, 3)
		}
		if !slices.Equal(log.calls, wantCalls) {
			t.Fatalf("notifications = %v, want %v", log.calls, wantCalls)
		}
		if !panics {
			if got.ObserverErrors != nil {
				t.Fatalf("observer errors = %v", got.ObserverErrors)
			}
			return
		}
		if len(got.ObserverErrors) != 3 {
			t.Fatalf("observer errors = %v", got.ObserverErrors)
		}
		for i, diagnostic := range got.ObserverErrors {
			wantKind := graph.RunStarted
			if i == 2 {
				wantKind = graph.RunFinished
			}
			observerErr, ok := errors.AsType[*graph.ObserverError](diagnostic)
			panicErr, unwrapped := errors.AsType[*graph.PanicError](diagnostic)
			if !ok || observerErr.Index != i || observerErr.Kind != wantKind || !unwrapped || len(panicErr.Stack) == 0 || strings.Contains(diagnostic.Error(), panicErr.Value.(string)) {
				t.Errorf("observer diagnostic %d: %v (%#v)", i, diagnostic, observerErr)
			}
		}
	}
	t.Run("concurrent", func(t *testing.T) {
		for i := range 12 {
			t.Run("", func(t *testing.T) {
				t.Parallel()
				check(t, i%2 == 0)
			})
		}
	})
	check(t, false)
}
