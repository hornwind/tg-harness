// Package graph compiles typed workflows for synchronous, sequential execution.
// A compiled Graph supports concurrent runs. Callers must isolate mutable state
// and synchronize shared callback dependencies. Builders require serial access.
package graph

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
)

// NodeID identifies a node within a graph.
type NodeID string

const (
	Start NodeID = "start"
	End   NodeID = "end"
)

// Node returns the next state. Copy shared reference fields before modifying
// them: rejecting a return value cannot undo mutations or external effects.
type Node[S any] func(context.Context, S) (S, error)

// Router selects a declared branch using only the accepted state, without side effects.
type Router[S any, K comparable] func(S) (K, error)

// Branch describes one outcome. Labels must be unique within a router.
type Branch struct {
	To    NodeID
	Label string
}

type node[S any] struct {
	label string
	call  Node[S]
}

type transition[S any] struct {
	branches     []Branch
	selectBranch func(S) (Branch, error)
}

// Builder records definitions and retains invalid operation diagnostics.
// Create one with NewBuilder. Compile checks references and reachability anew.
type Builder[S any] struct {
	name     string
	nodes    map[NodeID]node[S]
	routes   map[NodeID]transition[S]
	problems []CompilationError
}

// NewBuilder creates a builder with reserved virtual endpoints.
func NewBuilder[S any](opts ...BuilderOption) *Builder[S] {
	b := &Builder[S]{
		nodes:  map[NodeID]node[S]{Start: {label: string(Start)}, End: {label: string(End)}},
		routes: make(map[NodeID]transition[S]),
	}
	for _, opt := range opts {
		if opt == nil {
			b.reject("new builder", "", "nil option")
			continue
		}
		b.name = opt()
	}
	return b
}

func (b *Builder[S]) reject(op string, id NodeID, reason string) {
	b.problems = append(b.problems, CompilationError{Operation: op, Node: id, Reason: reason})
}

// AddNode registers one ordinary node. Transitions may be declared first.
func (b *Builder[S]) AddNode(id NodeID, fn Node[S], opts ...NodeOption) {
	const op = "add node"
	before := len(b.problems)
	if id == "" {
		b.reject(op, id, "empty node ID")
	}
	if _, ok := b.nodes[id]; ok {
		b.reject(op, id, "duplicate or reserved node")
	}
	if fn == nil {
		b.reject(op, id, "nil node")
	}
	label := string(id)
	for _, opt := range opts {
		if opt == nil {
			b.reject(op, id, "nil option")
			continue
		}
		label = opt()
	}
	if len(b.problems) == before {
		b.nodes[id] = node[S]{label: label, call: fn}
	}
}

// AddEdge defines the sole unconditional transition from a source.
func (b *Builder[S]) AddEdge(from, to NodeID) {
	b.register(from, transition[S]{branches: []Branch{{To: to}}}, nil)
}

// AddConditionalEdges copies the table and binds a typed router to its source.
func AddConditionalEdges[S any, K comparable](b *Builder[S], from NodeID, route Router[S, K], branches map[K]Branch) {
	table := maps.Clone(branches)
	var problems []CompilationError
	if route == nil {
		problems = append(problems, CompilationError{Reason: "nil router"})
	}
	for key, branch := range table {
		if key != key {
			problems = append(problems, CompilationError{To: branch.To, Label: branch.Label, Reason: "non-reflexive branch key"})
		}
	}
	b.register(from, transition[S]{
		branches: slices.Collect(maps.Values(table)),
		selectBranch: func(s S) (Branch, error) {
			key, err := invoke(func() (K, error) { return route(s) })
			if err != nil {
				return Branch{}, err
			}
			if v := reflect.ValueOf(key); v.IsValid() && !v.Comparable() {
				return Branch{}, fmt.Errorf("%w: uncomparable router result", ErrUnknownBranch)
			}
			branch, ok := table[key]
			if !ok {
				return Branch{}, ErrUnknownBranch
			}
			return branch, nil
		},
	}, problems)
}

func (b *Builder[S]) register(from NodeID, t transition[S], problems []CompilationError) {
	if from == "" || from == End {
		problems = append(problems, CompilationError{Reason: "invalid transition source"})
	}
	if _, ok := b.routes[from]; ok {
		problems = append(problems, CompilationError{Reason: "duplicate outgoing transition"})
	}
	if len(t.branches) == 0 {
		problems = append(problems, CompilationError{Reason: "empty branch table"})
	}
	slices.SortFunc(t.branches, func(a, c Branch) int { return cmp.Or(cmp.Compare(a.Label, c.Label), cmp.Compare(a.To, c.To)) })
	for i, branch := range t.branches {
		add := func(reason string) {
			problems = append(problems, CompilationError{To: branch.To, Label: branch.Label, Reason: reason})
		}
		if branch.To == "" || branch.To == Start {
			add("invalid transition destination")
		}
		if t.selectBranch != nil {
			if strings.TrimSpace(branch.Label) == "" {
				add("empty branch label")
			}
			if i > 0 && branch.Label == t.branches[i-1].Label {
				add("duplicate branch label")
			}
		}
	}
	if len(problems) == 0 {
		b.routes[from] = t
		return
	}
	slices.SortFunc(problems, func(a, c CompilationError) int {
		return cmp.Or(cmp.Compare(a.Label, c.Label), cmp.Compare(a.To, c.To), cmp.Compare(a.Reason, c.Reason))
	})
	for _, p := range problems {
		p.Node = from
		p.Operation = "add transition"
		b.problems = append(b.problems, p)
	}
}

// RemoveNode removes the node and its outgoing definition, leaving incoming references.
func (b *Builder[S]) RemoveNode(id NodeID) {
	if _, ok := b.nodes[id]; !ok || id == Start || id == End {
		b.reject("remove node", id, "missing or reserved node")
		return
	}
	delete(b.nodes, id)
	delete(b.routes, id)
}

// RemoveTransition removes the entire outgoing definition, including all branches.
func (b *Builder[S]) RemoveTransition(from NodeID) {
	if _, ok := b.routes[from]; !ok {
		b.reject("remove transition", from, "missing transition")
		return
	}
	delete(b.routes, from)
}
