package graph

import (
	"errors"
	"fmt"
	"strings"
)

var (
	ErrMaxStepsExceeded = errors.New("maximum steps exceeded")
	ErrUnknownBranch    = errors.New("unknown routing branch")
)

// CompilationError identifies one rejected operation or topology invariant.
type CompilationError struct {
	Operation     string
	Node, To      NodeID
	Label, Reason string
}

func (e *CompilationError) Error() string {
	var where strings.Builder
	where.WriteString(e.Operation)
	if e.Node != "" {
		fmt.Fprintf(&where, " %q", e.Node)
	}
	if e.Label != "" {
		fmt.Fprintf(&where, " branch %q", e.Label)
	}
	if e.To != "" {
		fmt.Fprintf(&where, " to %q", e.To)
	}
	where.WriteString(": ")
	where.WriteString(e.Reason)
	return where.String()
}

// Phase identifies the operation that failed.
type Phase string

const (
	PhaseAdmission Phase = "admission"
	PhaseNode      Phase = "node"
	PhaseRouting   Phase = "routing"
)

// ExecutionError attributes a failure to a node or transition source.
// A denied admission reports the attempted step, without counting it in Result.
type ExecutionError struct {
	Node  NodeID
	Phase Phase
	Step  int
	Err   error
}

func (e *ExecutionError) Error() string {
	return fmt.Sprintf("%s %q at step %d: %v", e.Phase, e.Node, e.Step, e.Err)
}

func (e *ExecutionError) Unwrap() error { return e.Err }

// ObserverError identifies a failed registration by its original zero-based index.
type ObserverError struct {
	Kind  EventKind
	Index int
	Err   error
}

func (e *ObserverError) Error() string {
	return fmt.Sprintf("observer %d on %s: %v", e.Index, e.Kind, e.Err)
}

func (e *ObserverError) Unwrap() error { return e.Err }

// PanicError keeps potentially sensitive diagnostics out of the error text.
type PanicError struct {
	Value any
	Stack []byte
}

func (*PanicError) Error() string { return "graph callback panicked" }
