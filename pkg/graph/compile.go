package graph

import (
	"errors"
	"maps"
	"slices"
)

// Graph is an immutable execution plan returned by Builder.Compile.
type Graph[S any] struct {
	name     string
	nodes    map[NodeID]node[S]
	routes   map[NodeID]transition[S]
	defaults settings
}

// Topology describes a graph without callbacks or router keys.
type Topology struct {
	Name  string
	Nodes []NodeInfo
	Edges []Edge
}

// NodeInfo includes the effective display label.
type NodeInfo struct {
	ID    NodeID
	Label string
}

// Edge represents a single destination. Unconditional edges have an empty label.
type Edge struct {
	From, To    NodeID
	Conditional bool
	Label       string
}

// Topology returns an independent snapshot ordered by ID, then branch label and destination.
func (g *Graph[S]) Topology() Topology {
	t := Topology{Name: g.name, Nodes: make([]NodeInfo, 0, len(g.nodes))}
	for _, id := range slices.Sorted(maps.Keys(g.nodes)) {
		t.Nodes = append(t.Nodes, NodeInfo{ID: id, Label: g.nodes[id].label})
		route := g.routes[id]
		for _, branch := range route.branches {
			t.Edges = append(t.Edges, Edge{From: id, To: branch.To, Conditional: route.selectBranch != nil, Label: branch.Label})
		}
	}
	return t
}

// Compile validates all definitions and snapshots the current graph.
// Repair missing references on this builder. Invalid operations require a fresh builder.
func (b *Builder[S]) Compile(opts ...CompileOption) (*Graph[S], error) {
	var problems []error
	for _, problem := range b.problems {
		problems = append(problems, &problem)
	}
	defaults := settings{limit: DefaultMaxSteps}
	for _, opt := range opts {
		if err := apply(&defaults, opt); err != nil {
			problems = append(problems, &CompilationError{Operation: "compile", Reason: err.Error()})
		} else if defaults.limit == 0 {
			problems = append(problems, &CompilationError{Operation: "compile", Reason: "unlimited steps require a run option"})
			defaults.limit = DefaultMaxSteps
		}
	}
	problems = append(problems, b.validate()...)
	if len(problems) > 0 {
		return nil, errors.Join(problems...)
	}
	return &Graph[S]{name: b.name, nodes: maps.Clone(b.nodes), routes: maps.Clone(b.routes), defaults: defaults}, nil
}

func (b *Builder[S]) validate() []error {
	var problems []error
	report := func(id NodeID, branch Branch, reason string) {
		problems = append(problems, &CompilationError{Operation: "validate", Node: id, To: branch.To, Label: branch.Label, Reason: reason})
	}
	if b.nodes == nil {
		report(Start, Branch{}, "uninitialized builder: use NewBuilder")
		return problems
	}
	forward := make(map[NodeID][]NodeID)
	reverse := make(map[NodeID][]NodeID)
	for _, from := range slices.Sorted(maps.Keys(b.routes)) {
		_, exists := b.nodes[from]
		if !exists {
			report(from, Branch{}, "unknown source")
		}
		for _, branch := range b.routes[from].branches {
			if _, ok := b.nodes[branch.To]; !ok {
				report(from, branch, "unknown destination")
				continue
			}
			if exists {
				forward[from] = append(forward[from], branch.To)
				reverse[branch.To] = append(reverse[branch.To], from)
			}
		}
	}
	entered, exits := reachable(Start, forward), reachable(End, reverse)
	for _, id := range slices.Sorted(maps.Keys(b.nodes)) {
		if _, ok := b.routes[id]; id != End && !ok {
			report(id, Branch{}, "missing outgoing transition")
		}
		if !entered[id] {
			report(id, Branch{}, "unreachable from start")
		}
		if !exits[id] {
			report(id, Branch{}, "no path to end")
		}
	}
	return problems
}

func reachable(root NodeID, edges map[NodeID][]NodeID) map[NodeID]bool {
	seen := map[NodeID]bool{root: true}
	queue := []NodeID{root}
	for len(queue) > 0 {
		id := queue[0]
		queue = queue[1:]
		for _, next := range edges[id] {
			if !seen[next] {
				seen[next] = true
				queue = append(queue, next)
			}
		}
	}
	return seen
}
