package graph

import "errors"

// DefaultMaxSteps is the per-run node budget when no override is supplied.
const DefaultMaxSteps = 100

// BuilderOption sets graph metadata.
type BuilderOption func() string

// NodeOption configures a node's display label.
type NodeOption func() string

// WithName sets the graph name used in events and topology.
func WithName(name string) BuilderOption { return func() string { return name } }

// WithLabel overrides the node ID used as its display label.
func WithLabel(label string) NodeOption { return func() string { return label } }

type settings struct {
	limit     int
	observers []Observer
}

// CompileOption sets defaults for all runs of a graph.
type CompileOption func(*settings) error

// RunOption configures only the current run.
type RunOption func(*settings) error

func apply(s *settings, opt func(*settings) error) error {
	if opt == nil {
		return errors.New("nil option")
	}
	return opt(s)
}

func limitSteps(n int) func(*settings) error {
	return func(s *settings) error {
		if n <= 0 {
			return errors.New("step limit must be positive")
		}
		s.limit = n
		return nil
	}
}

func observe(fn Observer) func(*settings) error {
	return func(s *settings) error {
		if fn == nil {
			return errors.New("nil observer")
		}
		s.observers = append(s.observers, fn)
		return nil
	}
}

// WithDefaultMaxSteps sets a positive default budget.
func WithDefaultMaxSteps(n int) CompileOption { return limitSteps(n) }

// WithMaxSteps overrides the default with a positive budget.
func WithMaxSteps(n int) RunOption { return limitSteps(n) }

// WithUnlimitedSteps disables budget enforcement but retains step counting.
func WithUnlimitedSteps() RunOption { return func(s *settings) error { s.limit = 0; return nil } }

// WithDefaultObserver appends an observer to the compiled defaults.
func WithDefaultObserver(fn Observer) CompileOption { return observe(fn) }

// WithObserver appends an observer after the compiled defaults.
func WithObserver(fn Observer) RunOption { return observe(fn) }
