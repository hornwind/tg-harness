package aletheia

import (
	"fmt"

	"github.com/hornwind/tg-harness/pkg/graph"
)

const (
	nodeGenerator graph.NodeID = "generator"
	nodeVerifier  graph.NodeID = "verifier"
	nodeReviser   graph.NodeID = "reviser"
)

var startBranches = map[route]graph.Branch{
	routeStartGenerator: {To: nodeGenerator, Label: "start_generator"},
	routeStartVerifier:  {To: nodeVerifier, Label: "start_verifier"},
}

var generatorBranches = map[route]graph.Branch{
	routePropose:  {To: nodeVerifier, Label: "propose"},
	routeUnsolved: {To: graph.End, Label: "unsolved"},
}

var verifierBranches = map[route]graph.Branch{
	routeApprove:       {To: graph.End, Label: "approve"},
	routeRevise:        {To: nodeReviser, Label: "revise"},
	routeRestart:       {To: nodeGenerator, Label: "restart"},
	routeInconclusive:  {To: graph.End, Label: "inconclusive"},
	routeRejectRevise:  {To: graph.End, Label: "reject_revise"},
	routeRejectRestart: {To: graph.End, Label: "reject_restart"},
}

var reviserBranches = map[route]graph.Branch{
	routePropose: {To: nodeVerifier, Label: "propose"},
	routeRestart: {To: nodeGenerator, Label: "restart"},
}

func selectRoute(s runState) (route, error) {
	if !s.next.valid() {
		return "", fmt.Errorf("aletheia: unknown internal route %q", s.next)
	}
	return s.next, nil
}

// roleNodes supplies the three node functions. Production code passes the
// Solver's role methods; tests pass scripted nodes.
type roleNodes struct {
	generator graph.Node[runState]
	verifier  graph.Node[runState]
	reviser   graph.Node[runState]
}

// buildGraph defines the exact solver topology and compiles it with the
// collected compile options. Call once at construction.
func buildGraph(nodes roleNodes, opts ...graph.CompileOption) (*graph.Graph[runState], error) {
	builder := graph.NewBuilder[runState](graph.WithName("aletheia"))
	builder.AddNode(nodeGenerator, nodes.generator)
	builder.AddNode(nodeVerifier, nodes.verifier)
	builder.AddNode(nodeReviser, nodes.reviser)
	graph.AddConditionalEdges(builder, graph.Start, selectRoute, startBranches)
	graph.AddConditionalEdges(builder, nodeGenerator, selectRoute, generatorBranches)
	graph.AddConditionalEdges(builder, nodeVerifier, selectRoute, verifierBranches)
	graph.AddConditionalEdges(builder, nodeReviser, selectRoute, reviserBranches)
	return builder.Compile(opts...)
}
