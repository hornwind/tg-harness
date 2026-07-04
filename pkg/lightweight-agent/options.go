package agent

import (
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Options configures the agent behavior
type Options struct {
	MaxIterations int             // 0 = unlimited, default 25
	Logger        *logging.Logger // Optional logger
}

// Option is a functional option
type Option func(*Options)

// WithMaxIterations sets the maximum tool calling iterations
func WithMaxIterations(n int) Option {
	return func(o *Options) {
		o.MaxIterations = n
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
