package agent

// Options configures the agent behavior
type Options struct {
	MaxIterations int    // 0 = unlimited, default 256
	Logger        Logger // Optional logger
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
func WithLogger(l Logger) Option {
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

// Logger interface for optional logging
type Logger interface {
	Debug(args ...interface{})
	Error(args ...interface{})
}
