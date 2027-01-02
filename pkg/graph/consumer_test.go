package graph_test

import (
	"context"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/pkg/graph"
)

func TestAletheiaWorkflow(t *testing.T) {
	type verdict int
	const (
		approved verdict = iota
		exhausted
		improve
		restart
	)
	type state struct {
		candidate int
		script    []verdict
		checks    int
		outcome   verdict
	}
	b := graph.NewBuilder[state](graph.WithName("aletheia"))
	b.AddNode("generate", func(_ context.Context, current state) (state, error) {
		current.candidate = 1
		return current, nil
	}, graph.WithLabel("Solution generator"))
	b.AddNode("verify", func(_ context.Context, current state) (state, error) {
		current.outcome = current.script[current.checks]
		current.checks++
		if current.outcome != approved && current.checks == len(current.script) {
			current.outcome = exhausted
		}
		return current, nil
	}, graph.WithLabel("Independent verifier"))
	b.AddNode("revise", func(_ context.Context, current state) (state, error) {
		current.candidate++
		return current, nil
	}, graph.WithLabel("Solution reviser"))
	graph.AddConditionalEdges(b, graph.Start, func(current state) (bool, error) {
		return current.candidate > 0, nil
	}, map[bool]graph.Branch{
		true:  {To: "verify", Label: "Existing solution"},
		false: {To: "generate", Label: "New problem"},
	})
	b.AddEdge("generate", "verify")
	b.AddEdge("revise", "verify")
	graph.AddConditionalEdges(b, "verify", func(current state) (verdict, error) {
		return current.outcome, nil
	}, map[verdict]graph.Branch{
		approved:  {To: graph.End, Label: "Approved"},
		exhausted: {To: graph.End, Label: "Attempts exhausted"},
		improve:   {To: "revise", Label: "Needs revision"},
		restart:   {To: "generate", Label: "Critical flaw"},
	})
	workflow := compile(t, b)
	for _, test := range []struct {
		name      string
		candidate int
		script    []verdict
		limit     int
		want      state
		nodes     []graph.NodeID
		labels    []string
	}{
		{
			name: "supplied solution approved", candidate: 7, script: []verdict{approved}, limit: 1,
			want: state{candidate: 7, checks: 1, outcome: approved}, nodes: []graph.NodeID{"verify"},
			labels: []string{"Existing solution", "Approved"},
		},
		{
			name: "revision and restart before final approval", script: []verdict{improve, restart, approved}, limit: 6,
			want: state{candidate: 1, checks: 3, outcome: approved}, nodes: []graph.NodeID{"generate", "verify", "revise", "verify", "generate", "verify"},
			labels: []string{"New problem", "Needs revision", "Critical flaw", "Approved"},
		},
		{
			name: "normal exhaustion", candidate: 7, script: []verdict{improve, restart}, limit: 3,
			want: state{candidate: 8, checks: 2, outcome: exhausted}, nodes: []graph.NodeID{"verify", "revise", "verify"},
			labels: []string{"Existing solution", "Needs revision", "Attempts exhausted"},
		},
		{
			name: "technical budget too small", script: []verdict{improve, approved}, limit: 2,
			want: state{candidate: 1, checks: 1, outcome: improve}, nodes: []graph.NodeID{"generate", "verify"},
			labels: []string{"New problem", "Needs revision"},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			var nodes []graph.NodeID
			var labels []string
			got, err := workflow.Run(t.Context(), state{candidate: test.candidate, script: test.script}, graph.WithMaxSteps(test.limit), graph.WithObserver(func(_ context.Context, ev graph.Event) {
				if ev.Kind == graph.NodeStarted {
					nodes = append(nodes, ev.Node)
				}
				if ev.Kind == graph.Transition && ev.Label != "" {
					labels = append(labels, ev.Label)
				}
			}))
			if test.want.outcome == improve {
				checkExecutionError(t, err, "revise", graph.PhaseAdmission, test.limit+1, graph.ErrMaxStepsExceeded)
			} else if err != nil {
				t.Fatal(err)
			}
			if got.State.candidate != test.want.candidate || got.State.checks != test.want.checks || got.State.outcome != test.want.outcome ||
				got.Steps != len(nodes) || !slices.Equal(nodes, test.nodes) || !slices.Equal(labels, test.labels) {
				t.Fatalf("result = %+v, nodes = %v, labels = %v", got, nodes, labels)
			}
		})
	}
}
