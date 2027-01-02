package graph

import (
	"context"
	"runtime/debug"
	"slices"
	"time"
)

// EventKind identifies a synchronous lifecycle notification.
type EventKind string

const (
	RunStarted   EventKind = "run_started"
	NodeStarted  EventKind = "node_started"
	NodeFinished EventKind = "node_finished"
	Transition   EventKind = "transition"
	RunFinished  EventKind = "run_finished"
)

// Event describes a run boundary. For Transition, Node is the source,
// Next is the selected destination and Label is the static branch label.
type Event struct {
	Kind      EventKind
	GraphName string
	Node      NodeID
	NodeLabel string
	Next      NodeID
	Label     string
	Step      int
	Duration  time.Duration
	Err       error
}

// Observer receives events in registration order. A panic disables only
// this registration until the end of the run. Treat shared errors as read-only.
type Observer func(context.Context, Event)

// Result includes the last accepted state even on failure. Steps counts
// actual invocations. Duration includes the final observer notifications.
type Result[S any] struct {
	State          S
	Steps          int
	LastNode       NodeID
	Duration       time.Duration
	ObserverErrors []error
}

// A completed flag also distinguishes panic(nil) under GODEBUG=panicnil=1.
func invoke[T any](call func() (T, error)) (value T, err error) {
	completed := false
	defer func() {
		if !completed {
			err = &PanicError{Value: recover(), Stack: debug.Stack()}
		}
	}()
	value, err = call()
	completed = true
	return value, err
}

// Run executes one path on the calling goroutine. Cancellation is cooperative.
// A node admitted before NodeStarted runs once even if an observer cancels.
// Cancellation before accepting End returns ctx.Err with the accepted state.
func (g *Graph[S]) Run(ctx context.Context, initial S, opts ...RunOption) (Result[S], error) {
	started := time.Now()
	result := Result[S]{State: initial}
	config := g.defaults
	config.observers = slices.Clone(config.observers)
	for _, opt := range opts {
		if err := apply(&config, opt); err != nil {
			result.Duration = time.Since(started)
			return result, err
		}
	}
	emit := func(event Event) {
		event.GraphName = g.name
		event.Step = result.Steps
		event.NodeLabel = g.nodes[event.Node].label
		for i, fn := range config.observers {
			if fn == nil {
				continue
			}
			_, err := invoke(func() (struct{}, error) {
				fn(ctx, event)
				return struct{}{}, nil
			})
			if err != nil {
				config.observers[i] = nil
				result.ObserverErrors = append(result.ObserverErrors, &ObserverError{Index: i, Kind: event.Kind, Err: err})
			}
		}
	}
	emit(Event{Kind: RunStarted})
	err := g.execute(ctx, &result, config.limit, emit)
	emit(Event{Kind: RunFinished, Node: result.LastNode, Duration: time.Since(started), Err: err})
	result.Duration = time.Since(started)
	return result, err
}

func (g *Graph[S]) execute(ctx context.Context, r *Result[S], limit int, emit func(Event)) error {
	for from := Start; ; from = r.LastNode {
		if err := ctx.Err(); err != nil {
			return err
		}
		route := g.routes[from]
		var branch Branch
		if route.selectBranch == nil {
			branch = route.branches[0]
		} else {
			selected, err := route.selectBranch(r.State)
			if err != nil {
				return &ExecutionError{Node: from, Phase: PhaseRouting, Step: r.Steps, Err: err}
			}
			branch = selected
		}
		emit(Event{Kind: Transition, Node: from, Next: branch.To, Label: branch.Label})
		if err := ctx.Err(); err != nil {
			return err
		}
		id := branch.To
		if id == End {
			return nil
		}
		if limit > 0 && r.Steps >= limit {
			return &ExecutionError{Node: id, Phase: PhaseAdmission, Step: r.Steps + 1, Err: ErrMaxStepsExceeded}
		}
		r.Steps++
		r.LastNode = id
		emit(Event{Kind: NodeStarted, Node: id})
		start := time.Now()
		fn := g.nodes[id].call
		next, err := invoke(func() (S, error) { return fn(ctx, r.State) })
		elapsed := time.Since(start)
		if err == nil {
			r.State = next
		} else {
			err = &ExecutionError{Node: id, Phase: PhaseNode, Step: r.Steps, Err: err}
		}
		emit(Event{Kind: NodeFinished, Node: id, Duration: elapsed, Err: err})
		if err != nil {
			return err
		}
	}
}
