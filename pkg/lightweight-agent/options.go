package agent

import (
	"context"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// CompactionHook may rewrite the in-memory history before the next LLM call.
// Returning an error wrapping ErrCompactionStorm aborts the tool loop; any
// other error is logged and swallowed (fail-open).
type CompactionHook func(ctx context.Context, history *[]llms.MessageContent, generationInfo map[string]any) error

// Options configures the agent behavior
type Options struct {
	MaxIterations  int             // 0 = unlimited, default 25
	Logger         *logging.Logger // Optional logger
	CompactionHook CompactionHook  // Optional hook invoked before each tool-loop GenerateContent; nil = disabled

	// ParallelToolSubstrings marks tool calls as safe for concurrent
	// execution within one round. A call whose lowercased name contains any
	// (lowercased) substring runs concurrently with the other matching
	// calls of the same round; all other calls run inline in original
	// order. Empty or nil means every call runs sequentially.
	ParallelToolSubstrings []string

	// ContextCapacity is the context window of this agent's generation
	// backend, in tokens. Zero (the default) or negative disables
	// percentage checking and automatic status injection while the
	// context_status tool itself stays callable.
	ContextCapacity int64

	singleGeneration bool
}

// Option is a functional option
type Option func(*Options)

// WithSingleGeneration leaves tool execution, history updates and context-status ownership to the caller.
func WithSingleGeneration() Option {
	return func(o *Options) { o.singleGeneration = true }
}

// WithMaxIterations sets the maximum tool calling iterations
func WithMaxIterations(n int) Option {
	return func(o *Options) {
		o.MaxIterations = n
	}
}

// WithCompactionHook registers a compaction hook invoked before each
// GenerateContent in the tool loop. Passing nil disables the hook.
func WithCompactionHook(h CompactionHook) Option {
	return func(o *Options) {
		o.CompactionHook = h
	}
}

// WithParallelToolSubstrings enables concurrent execution of tool calls
// whose lowercased name contains any of the given (lowercased) substrings,
// within a single tool-call round. Passing an empty or nil slice keeps the
// fully sequential behavior.
func WithParallelToolSubstrings(substrings []string) Option {
	return func(o *Options) {
		o.ParallelToolSubstrings = substrings
	}
}

// WithContextCapacity sets the resolved context capacity of the generation
// backend this agent runs on. Zero (the default) keeps percentage checking
// disabled; the context_status tool remains callable either way.
func WithContextCapacity(capacity int64) Option {
	return func(o *Options) {
		o.ContextCapacity = capacity
	}
}

// WithLogger sets a custom logger
func WithLogger(l *logging.Logger) Option {
	return func(o *Options) {
		o.Logger = l
	}
}

// defaultOptions returns the default configuration
func defaultOptions() Options {
	return Options{
		MaxIterations: 256,
	}
}

// apply applies all options to the default configuration
func (o *Options) apply(opts ...Option) {
	for _, opt := range opts {
		opt(o)
	}
}
